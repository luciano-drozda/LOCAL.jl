"""JAX versions of the benchmark kernels, same math and same array layouts as the STADE kernels.

Every function takes a dict `a` (the kernel's argument names, flat numpy/JAX arrays and Python ints)
and returns a dict of every array the kernel writes (intermediates included, flat). That is what the
parity check compares. The benchmark variants (jit, scan, checkpoint, fused attention) are built on top
of these functions in the driver; they are written here in the form a JAX user would write them:
whole-array operations, roll for periodic neighbors, each face flux computed once and shifted.
"""
import os
import numpy as np
import jax
import jax.numpy as jnp
from jax import lax

# BENCH_DTYPE=float32 runs the kernels in single precision with x64 off, the way a JAX user runs them. The default is float64 with x64 on.
DTYPE = os.environ.get("BENCH_DTYPE", "float64")
if DTYPE not in ("float32", "float64"):
    raise SystemExit("BENCH_DTYPE must be float32 or float64, got " + DTYPE)
jax.config.update("jax_enable_x64", DTYPE == "float64")


# mpnn_gather: the default form (2026-12-25) takes the receiver of each edge as an input and tells segment_sum that the receivers are sorted.
# JAX_DST_INPUT=0 builds the receivers inside the function. JAX_SORTED=0 drops the sorted flag. Both at 0 give the form of the benchmarks up to 2026-12-25 (config Jo).
MPNN_DST_INPUT = os.environ.get("JAX_DST_INPUT", "1") != "0"
MPNN_SORTED = os.environ.get("JAX_SORTED", "1") != "0"


def extra_inputs(kernel, args):
    """Adds to the arrays of a case the inputs that only the JAX form of a kernel takes. Every loader of a case calls it (host, numpy)."""
    if kernel == "mpnn_gather" and MPNN_DST_INPUT:
        # receiver of each edge (0-based). rowptr is a CSR row pointer, so the receivers are sorted.
        args["dst"] = np.repeat(np.arange(args["nn"], dtype=np.int64), np.diff(args["rowptr"]))
    return args


def _nb(u, axis):  # (west/south neighbor, east/north neighbor) of every cell, periodic
    return jnp.roll(u, 1, axis), jnp.roll(u, -1, axis)


# ---------------------------------------------------------------- finite differences
def heat3d_step_core(u):
    s = 0.0
    for ax in range(3):
        lo, hi = _nb(u, ax)
        s = s + lo + hi
    return u + 0.1 * (s - 6.0 * u)


def heat3d_step(a):
    n = int(a["n"])
    u = jnp.asarray(a["u"]).reshape(n, n, n)
    return {"un": heat3d_step_core(u).reshape(-1)}


def heat3d_multi(a):
    n, npairs = int(a["n"]), int(a["npairs"])
    u = jnp.asarray(a["u"]).reshape(n, n, n)
    v = u
    for _ in range(npairs):
        v = heat3d_step_core(u)
        u = heat3d_step_core(v)
    return {"u": u.reshape(-1), "v": v.reshape(-1)}


def heat1d_multi(a):
    # time loop inside the kernel: 2 * nsteps three-point steps, ping-pong between u and v; boundaries fixed
    n, nsteps = int(a["n"]), int(a["nsteps"])
    u = jnp.asarray(a["u"])
    v = jnp.asarray(a["v"]).at[0].set(u[0]).at[n - 1].set(u[n - 1])
    for _ in range(nsteps):
        v = v.at[1:-1].set(u[1:-1] + 0.25 * (u[:-2] - 2.0 * u[1:-1] + u[2:]))
        u = u.at[1:-1].set(v[1:-1] + 0.25 * (v[:-2] - 2.0 * v[1:-1] + v[2:]))
    return {"u": u, "v": v}


def _burgers_uv(u, v):  # one step of burgers2d_step on (n, n) fields
    upos, uneg, vpos, vneg = jnp.maximum(u, 0.0), jnp.minimum(u, 0.0), jnp.maximum(v, 0.0), jnp.minimum(v, 0.0)

    def upd(f):
        fw, fe = _nb(f, 1)
        fs, fn = _nb(f, 0)
        return f - 0.1 * (upos * (f - fw) + uneg * (fe - f) + vpos * (f - fs) + vneg * (fn - f)) + 0.05 * (fw + fe + fs + fn - 4.0 * f)

    return upd(u), upd(v)


def burgers2d_multi(a):
    # 2 * npairs steps. The carry holds (u, v) only: the scratch fields un, vn of the STADE kernel are not outputs here.
    # JAX_CKPT: none (the scan saves what it needs), step (jax.checkpoint on each pair), nested (segments of JAX_CKPT_K checkpointed pairs, checkpointed)
    n, npairs = int(a["n"]), int(a["npairs"])
    mode = os.environ.get("JAX_CKPT", "none")
    u, v = (jnp.asarray(a[k]).reshape(n, n) for k in ("u", "v"))

    def pair(c, _):
        return _burgers_uv(*_burgers_uv(*c)), None

    def run(body, c, length):
        return jax.lax.scan(body, c, None, length=length)[0]

    ck = lambda f: jax.checkpoint(f, prevent_cse=False)
    if mode == "none":
        u, v = run(pair, (u, v), npairs)
    elif mode == "step":
        u, v = run(ck(pair), (u, v), npairs)
    elif mode == "nested":
        k = int(os.environ["JAX_CKPT_K"])

        def seg(c, _):
            return run(ck(pair), c, k), None

        c = run(ck(seg), (u, v), npairs // k)
        if npairs % k:
            c = ck(lambda c: run(ck(pair), c, npairs % k))(c)
        u, v = c
    else:
        raise ValueError("JAX_CKPT must be none, step or nested, got " + mode)
    return {"u": u.reshape(-1), "v": v.reshape(-1)}


def wave2d_step(a):
    n = int(a["n"])
    um, u, c2 = (jnp.asarray(a[k]).reshape(n, n) for k in ("um", "u", "c2"))
    lap = sum(sum(_nb(u, ax)) for ax in range(2)) - 4.0 * u
    return {"up": (2.0 * u - um + c2 * lap).reshape(-1)}


def burgers2d_step(a):
    n = int(a["n"])
    u, v = (jnp.asarray(a[k]).reshape(n, n) for k in ("u", "v"))
    upos, uneg, vpos, vneg = jnp.maximum(u, 0.0), jnp.minimum(u, 0.0), jnp.maximum(v, 0.0), jnp.minimum(v, 0.0)

    def upd(f):
        fw, fe = _nb(f, 1)
        fs, fn = _nb(f, 0)
        adv = upos * (f - fw) + uneg * (fe - f) + vpos * (f - fs) + vneg * (fn - f)
        return f - 0.1 * adv + 0.05 * (fw + fe + fs + fn - 4.0 * f)

    return {"un": upd(u).reshape(-1), "vn": upd(v).reshape(-1)}


# ---------------------------------------------------------------- finite volumes
def _hll(hL, nL, tL, hR, nR, tR):
    unL, unR = nL / hL, nR / hR
    cL, cR = jnp.sqrt(9.81 * hL), jnp.sqrt(9.81 * hR)
    sL = jnp.minimum(jnp.minimum(unL - cL, unR - cR), 0.0)
    sR = jnp.maximum(jnp.maximum(unL + cL, unR + cR), 0.0)
    iw = 1.0 / (sR - sL)
    f1L, f1R = nL * unL + 4.905 * hL * hL, nR * unR + 4.905 * hR * hR
    f2L, f2R = tL * unL, tR * unR
    sLR = sL * sR
    return ((sR * nL - sL * nR + sLR * (hR - hL)) * iw,
            (sR * f1L - sL * f1R + sLR * (nR - nL)) * iw,
            (sR * f2L - sL * f2R + sLR * (tR - tL)) * iw)


def swe2d_step(a):
    n = int(a["n"])
    h, hu, hv = (jnp.asarray(a[k]).reshape(n, n) for k in ("h", "hu", "hv"))
    # x faces (east face of each cell), y faces (north face)
    Fe = _hll(h, hu, hv, jnp.roll(h, -1, 1), jnp.roll(hu, -1, 1), jnp.roll(hv, -1, 1))
    Fh_x, Fhu_x, Fhv_x = Fe
    Gn = _hll(h, hv, hu, jnp.roll(h, -1, 0), jnp.roll(hv, -1, 0), jnp.roll(hu, -1, 0))
    Gh_y, Ghv_y, Ghu_y = Gn
    def net(Fx, Gy):
        return jnp.roll(Fx, 1, 1), jnp.roll(Gy, 1, 0)
    out = {}
    for name, q, Fx, Gy in (("hn", h, Fh_x, Gh_y), ("hun", hu, Fhu_x, Ghu_y), ("hvn", hv, Fhv_x, Ghv_y)):
        Fw, Gs = net(Fx, Gy)
        out[name] = (q - 0.1 * (Fx - Fw + Gy - Gs)).reshape(-1)
    return out


def _minmod(x, y):
    return 0.5 * (jnp.sign(x) + jnp.sign(y)) * jnp.minimum(jnp.abs(x), jnp.abs(y))


def _euler_flux(UL, UR, axis):
    def side(U):
        r, mx, my, E = U
        un, ut = (mx, my) if axis == 1 else (my, mx)
        u = un / r
        p = 0.4 * (E - 0.5 * (mx * mx + my * my) / r)
        c = jnp.sqrt(1.4 * p / r)
        F = {"mass": un, "norm": un * u + p, "tan": ut * u, "en": (E + p) * u}
        return u, c, F
    uL, cL, FL = side(UL)
    uR, cR, FR = side(UR)
    sp = jnp.maximum(jnp.abs(uL) + cL, jnp.abs(uR) + cR)
    names = ("mass", "norm", "tan", "en") if axis == 1 else ("mass", "tan", "norm", "en")
    return [0.5 * (FL[nm] + FR[nm]) - 0.5 * sp * (UR[q] - UL[q]) for q, nm in enumerate(names)]


def euler2d_step(a):
    n = int(a["n"])
    U = [jnp.asarray(a[k]).reshape(n, n) for k in ("rho", "mx", "my", "ener")]
    res = [0.0] * 4
    for axis in (1, 0):
        L, R = [], []
        for q in U:
            lo, hi = _nb(q, axis)
            s = _minmod(q - lo, hi - q)              # limited slope of every cell
            L.append(q + 0.5 * s)                      # state at the high face of the cell
            R.append(jnp.roll(q - 0.5 * s, -1, axis))  # state at the low face of the next cell
        G = _euler_flux(L, R, axis)                    # flux through the high face of every cell
        for i in range(4):
            res[i] = res[i] + G[i] - jnp.roll(G[i], 1, axis)
    return {nm: (U[i] - 0.1 * res[i]).reshape(-1) for i, nm in enumerate(("rhon", "mxn", "myn", "enern"))}


def _euler3_flux(UL, UR, axis):
    # fields r, mx, my, mz, E; axis 2 = x, 1 = y, 0 = z (x is the fastest index of the flat array)
    iq = {2: 1, 1: 2, 0: 3}[axis]
    tq = [q for q in (1, 2, 3) if q != iq]
    def side(U):
        r, E = U[0], U[4]
        mn = U[iq]
        u = mn / r
        p = 0.4 * (E - 0.5 * (U[1] * U[1] + U[2] * U[2] + U[3] * U[3]) / r)
        c = jnp.sqrt(1.4 * p / r)
        return u, c, {iq: mn * u + p, tq[0]: U[tq[0]] * u, tq[1]: U[tq[1]] * u, 4: (E + p) * u}
    uL, cL, FL = side(UL)
    uR, cR, FR = side(UR)
    sp = jnp.maximum(jnp.abs(uL) + cL, jnp.abs(uR) + cR)
    G = [0.5 * (UL[iq] + UR[iq]) - 0.5 * sp * (UR[0] - UL[0])]
    for q in (1, 2, 3, 4):
        G.append(0.5 * (FL[q] + FR[q]) - 0.5 * sp * (UR[q] - UL[q]))
    return G


def euler3d_step(a):
    n = int(a["n"])
    U = [jnp.asarray(a[k]).reshape(n, n, n) for k in ("rho", "mx", "my", "mz", "ener")]
    res = [0.0] * 5
    for axis in (2, 1, 0):
        L, R = [], []
        for q in U:
            lo, hi = _nb(q, axis)
            s = _minmod(q - lo, hi - q)
            L.append(q + 0.5 * s)
            R.append(jnp.roll(q - 0.5 * s, -1, axis))
        G = _euler3_flux(L, R, axis)
        for i in range(5):
            res[i] = res[i] + G[i] - jnp.roll(G[i], 1, axis)
    return {nm: (U[i] - 0.08 * res[i]).reshape(-1) for i, nm in enumerate(("rhon", "mxn", "myn", "mzn", "enern"))}


def ufv_scatter_step(a):
    phi, vel = jnp.asarray(a["phi"]), jnp.asarray(a["vel"])
    e1, e2 = jnp.asarray(a["e1"]) - 1, jnp.asarray(a["e2"]) - 1
    nc = int(a["nc"])
    f = vel * 0.5 * (phi[e1] + phi[e2]) + 0.5 * (phi[e1] - phi[e2])
    rhs = jnp.zeros(nc).at[e1].add(f).at[e2].add(-f)
    return {"rhs": rhs, "phin": phi - 0.1 * rhs}


def ufv_gather_step(a):
    nc, deg = int(a["nc"]), int(a["deg"])
    phi = jnp.asarray(a["phi"])
    velc = jnp.asarray(a["velc"]).reshape(nc, deg)
    nbr = jnp.asarray(a["nbr"]).reshape(nc, deg) - 1
    pj = phi[nbr]
    acc = jnp.sum(velc * 0.5 * (phi[:, None] + pj) + 0.5 * (phi[:, None] - pj), axis=1)
    return {"phin": phi - 0.1 * acc}


# ---------------------------------------------------------------- networks
def mlp3(a):
    n0, n1, n2, n3 = (int(a[k]) for k in ("n0", "n1", "n2", "n3"))
    x = jnp.asarray(a["x"])
    h1 = jnp.tanh(x @ jnp.asarray(a["w1"]).reshape(n0, n1) + a["b1"])
    h2 = jnp.tanh(h1 @ jnp.asarray(a["w2"]).reshape(n1, n2) + a["b2"])
    y = h2 @ jnp.asarray(a["w3"]).reshape(n2, n3) + a["b3"]
    return {"h1": h1, "h2": h2, "y": y}


def mlp3_push(a):
    n0, n1, n2, n3 = (int(a[k]) for k in ("n0", "n1", "n2", "n3"))
    x = jnp.asarray(a["x"])
    z1 = x @ jnp.asarray(a["w1"]).reshape(n0, n1) + a["b1"]
    a1 = jnp.tanh(z1)
    z2 = a1 @ jnp.asarray(a["w2"]).reshape(n1, n2) + a["b2"]
    a2 = jnp.tanh(z2)
    y = a2 @ jnp.asarray(a["w3"]).reshape(n2, n3) + a["b3"]
    return {"z1": z1, "a1": a1, "z2": z2, "a2": a2, "y": y}


def fm_loss(a):
    # flow-matching loss of kernels/nn/fm_loss.jl. The scratch arrays feat, h1, h2, h3 are outputs, like h1 and h2 of mlp3. The loss array is read (the kernel adds to it).
    nb, n_h, n_f = (int(a[k]) for k in ("nb", "n_h", "n_f"))
    d_in = 2 + 2 * n_f
    silu = lambda s: s / (1.0 + jnp.exp(-s))
    x0 = jnp.asarray(a["x0"]).reshape(nb, 2); x1 = jnp.asarray(a["x1"]).reshape(nb, 2); tt = jnp.asarray(a["tt"]); freq = jnp.asarray(a["freq"])
    xt = (1.0 - tt)[:, None] * x0 + tt[:, None] * x1
    ang = tt[:, None] * freq[None, :]
    feat = jnp.concatenate([xt, jnp.sin(ang), jnp.cos(ang)], axis=1)
    h1 = silu(feat @ jnp.asarray(a["w1"]).reshape(n_h, d_in).T + a["b1"])
    h2 = silu(h1 @ jnp.asarray(a["w2"]).reshape(n_h, n_h).T + a["b2"])
    h3 = jnp.tanh(h2 @ jnp.asarray(a["w3"]).reshape(n_h, n_h).T + a["b3"])
    v = h3 @ jnp.asarray(a["w4"]).reshape(2, n_h).T + a["b4"]
    r = v - (x1 - x0)
    loss = jnp.asarray(a["loss"]) + a["scale"] * jnp.sum(r * r)
    return {"loss": loss, "feat": feat.reshape(-1), "h1": h1.reshape(-1), "h2": h2.reshape(-1), "h3": h3.reshape(-1)}


def mpnn_gather(a):
    nn, nf, nm = (int(a[k]) for k in ("nn", "nf", "nm"))
    src = jnp.asarray(a["src"]) - 1
    E = src.shape[0]
    if MPNN_DST_INPUT:
        dst = jnp.asarray(a["dst"])                                  # receiver of each edge, from extra_inputs
    else:
        rowptr = jnp.asarray(a["rowptr"])
        indeg = rowptr[1:] - rowptr[:-1]
        dst = jnp.repeat(jnp.arange(nn), indeg, total_repeat_length=E)   # receiver of each edge
    h = jnp.asarray(a["h"]).reshape(nn, nf)
    asrc = h @ jnp.asarray(a["wsrc"]).reshape(nf, nm)
    adst = h @ jnp.asarray(a["wdst"]).reshape(nf, nm)
    msg = jax.nn.relu(asrc[src] + adst[dst] + a["bmsg"] + jnp.asarray(a["ef"]).reshape(E, 4) @ jnp.asarray(a["wedge"]).reshape(4, nm))
    agg = jax.ops.segment_sum(msg, dst, num_segments=nn, indices_are_sorted=MPNN_SORTED)   # the edges are sorted by receiver
    hout = jax.nn.relu(h @ jnp.asarray(a["wuh"]).reshape(nf, nf) + agg @ jnp.asarray(a["wua"]).reshape(nm, nf) + a["bupd"])
    return {"asrc": asrc.reshape(-1), "adst": adst.reshape(-1), "agg": agg.reshape(-1), "hout": hout.reshape(-1)}


def _ln(x, gam, bet):
    mu = x.mean(-1)
    var = ((x - mu[:, None]) ** 2).mean(-1)
    rs = 1.0 / jnp.sqrt(var + 1e-5)
    return mu, rs, (x - mu[:, None]) * rs[:, None] * gam + bet


def transformer_block(a):
    T, d, nh, dff = (int(a[k]) for k in ("tt", "d", "nh", "dff"))
    dh = d // nh
    x = jnp.asarray(a["x"]).reshape(T, d)
    mu1, rs1, xn1 = _ln(x, a["gam1"], a["bet1"])
    qkv = xn1 @ jnp.asarray(a["wqkv"]).reshape(d, 3 * d) + a["bqkv"]
    q = qkv[:, :d].reshape(T, nh, dh)
    k = qkv[:, d:2 * d].reshape(T, nh, dh)
    v = qkv[:, 2 * d:].reshape(T, nh, dh)
    sc = jnp.exp(jnp.einsum("thc,uhc->htu", q, k) / jnp.sqrt(dh * 1.0))
    den = sc.sum(-1)
    att = (jnp.einsum("htu,uhc->thc", sc, v) / den.T[:, :, None]).reshape(T, d)
    x2 = x + att @ jnp.asarray(a["wo"]).reshape(d, d) + a["bo"]
    mu2, rs2, xn2 = _ln(x2, a["gam2"], a["bet2"])
    z = xn2 @ jnp.asarray(a["w1"]).reshape(d, dff) + a["bf1"]
    hmid = 0.5 * z * (1.0 + jnp.tanh(0.7978845608028654 * (z + 0.044715 * z ** 3)))
    y = x2 + hmid @ jnp.asarray(a["w2"]).reshape(dff, d) + a["bf2"]
    f = lambda t: t.reshape(-1)
    return {"mu1": mu1, "rs1": rs1, "xn1": f(xn1), "qkv": f(qkv), "sc": f(sc), "den": f(den), "att": f(att), "x2": f(x2),
            "mu2": mu2, "rs2": rs2, "xn2": f(xn2), "hmid": f(hmid), "y": f(y)}


def unet2(a):
    q, c0, c, co = (int(a[k]) for k in ("q", "c0", "c", "co"))
    n = 4 * q
    c2, c4 = 2 * c, 4 * c
    wts, bs = jnp.asarray(a["wts"]), jnp.asarray(a["bs"])
    # same offsets as the kernel
    cins = [c0, c, c, c2, c2, c4, c4 + c2, c2, c2 + c, c]
    couts = [c, c, c2, c2, c4, c4, c2, c2, c, c]
    wo, bo = [], []
    w_at = b_at = 0
    for ci, cout in zip(cins, couts):
        wo.append(w_at); bo.append(b_at)
        w_at += 9 * ci * cout; b_at += cout
    wo.append(w_at); bo.append(b_at)

    def conv(x, i, relu=True):                       # x: (cin, H, H)
        cin, cout = cins[i], couts[i]
        w = wts[wo[i]:wo[i] + 9 * cin * cout].reshape(cout, cin, 3, 3)
        xp = jnp.pad(x, ((0, 0), (1, 1), (1, 1)), mode="edge")
        y = lax.conv_general_dilated(xp[None], w, (1, 1), "VALID", dimension_numbers=("NCHW", "OIHW", "NCHW"))[0]
        y = y + bs[bo[i]:bo[i] + cout][:, None, None]
        return jax.nn.relu(y) if relu else y

    pool = lambda t: t.reshape(t.shape[0], t.shape[1] // 2, 2, t.shape[2] // 2, 2).mean((2, 4))
    up = lambda t: jnp.repeat(jnp.repeat(t, 2, axis=1), 2, axis=2)
    img = jnp.asarray(a["img"]).reshape(c0, n, n)
    ea1 = conv(img, 0); ea2 = conv(ea1, 1); pl1 = pool(ea2)
    eb1 = conv(pl1, 2); eb2 = conv(eb1, 3); pl2 = pool(eb2)
    bn1 = conv(pl2, 4); bn2 = conv(bn1, 5)
    da1 = conv(jnp.concatenate([up(bn2), eb2], 0), 6); da2 = conv(da1, 7)
    fa1 = conv(jnp.concatenate([up(da2), ea2], 0), 8); fa2 = conv(fa1, 9)
    wf = wts[wo[10]:wo[10] + c * co].reshape(co, c)
    outp = jnp.einsum("oc,cyx->oyx", wf, fa2) + bs[bo[10]:bo[10] + co][:, None, None]
    f = lambda t: t.reshape(-1)
    return {k: f(v) for k, v in dict(ea1=ea1, ea2=ea2, pl1=pl1, eb1=eb1, eb2=eb2, pl2=pl2, bn1=bn1, bn2=bn2,
                                     da1=da1, da2=da2, fa1=fa1, fa2=fa2, outp=outp).items()}


def conv3x3(a):
    """One 3x3 layer with replicate padding, bias and relu. The Winograd kernel conv3x3w has the same JAX function: the extra STADE arrays (uu, vv, mm) are not read."""
    n, cin, cout = (int(a[k]) for k in ("n", "cin", "cout"))
    x = jnp.asarray(a["x"]).reshape(cin, n, n)
    w = jnp.asarray(a["wt"]).reshape(cout, cin, 3, 3)
    xp = jnp.pad(x, ((0, 0), (1, 1), (1, 1)), mode="edge")
    y = lax.conv_general_dilated(xp[None], w, (1, 1), "VALID", dimension_numbers=("NCHW", "OIHW", "NCHW"))[0]
    y = jax.nn.relu(y + jnp.asarray(a["bs"])[:, None, None])
    return {"y": y.reshape(-1)}


# ---------------------------------------------------------------- multigrid
MG_NLEV = 8


def _mg_nb(x):  # sum of the four neighbours of every interior point of the padded grid x
    return x[1:-1, :-2] + x[1:-1, 2:] + x[:-2, 1:-1] + x[2:, 1:-1]


def _mg_smooth(src, f, hh):  # weighted Jacobi, omega = 0.8: interior of the new iterate
    return 0.2 * src[1:-1, 1:-1] + 0.2 * (_mg_nb(src) + hh * f[1:-1, 1:-1])


def _mg_resid(u, f, hh):  # interior of the residual f - A u
    return f[1:-1, 1:-1] - (4.0 * u[1:-1, 1:-1] - _mg_nb(u)) / hh


def _mg_restrict(rp):  # full weighting of the padded grid rp: interior of the next coarser grid
    nc = (rp.shape[0] - 3) // 2
    S = lambda dy, dx: rp[2 + dy:2 * nc + 1 + dy:2, 2 + dx:2 * nc + 1 + dx:2]
    return 0.0625 * (S(-1, -1) + S(-1, 1) + S(1, -1) + S(1, 1)) + 0.125 * (S(-1, 0) + S(1, 0) + S(0, -1) + S(0, 1)) + 0.25 * S(0, 0)


def _mg_up1(c):  # linear interpolation along axis 0 of a padded array (m + 2 rows, zero frame) to 2m + 1 rows
    m = c.shape[0] - 2
    odd = 0.5 * (c[:-1] + c[1:])
    pair = jnp.stack([odd[:-1], c[1:-1]], axis=1).reshape((2 * m,) + c.shape[1:])
    return jnp.concatenate([pair, odd[-1:]], axis=0)


def _mg_prolong(uc):  # bilinear prolongation of a padded coarse grid: interior of the next finer grid
    return _mg_up1(_mg_up1(uc).T).T


def mg2d_poisson(a):
    nf, ncyc, npre, npost, ncs = (int(a[k]) for k in ("nf", "ncyc", "npre", "npost", "ncs"))
    n = [nf]
    for _ in range(MG_NLEV - 1):
        n.append((n[-1] - 1) // 2)
    ld = [x + 2 for x in n]
    off = [0]
    for l in range(MG_NLEV - 1):
        off.append(off[-1] + ld[l] * ld[l])
    h1 = 1.0 / (nf + 1)
    hh = [h1 * h1 * 4.0 ** l for l in range(MG_NLEV)]
    split = lambda x: [jnp.asarray(x)[off[l]:off[l] + ld[l] ** 2].reshape(ld[l], ld[l]) for l in range(MG_NLEV)]
    u, f, r, t = split(a["u"]), split(a["f"]), split(a["r"]), split(a["t"])
    # the kernel writes the interior of a grid and leaves the frame as it is: every write below is an update of the interior
    put = lambda x, v: x.at[1:-1, 1:-1].set(v)

    def pairs(l, count):  # relaxation pairs u -> t -> u
        for _ in range(count):
            t[l] = put(t[l], _mg_smooth(u[l], f[l], hh[l]))
            u[l] = put(u[l], _mg_smooth(t[l], f[l], hh[l]))

    for _ in range(ncyc):
        for l in range(MG_NLEV - 1):  # down leg
            if l > 0:
                u[l] = put(u[l], 0.0)
            pairs(l, npre)
            r[l] = put(r[l], _mg_resid(u[l], f[l], hh[l]))
            f[l + 1] = put(f[l + 1], _mg_restrict(r[l]))
        u[MG_NLEV - 1] = put(u[MG_NLEV - 1], 0.0)  # coarsest grid
        pairs(MG_NLEV - 1, ncs)
        for l in range(MG_NLEV - 2, -1, -1):  # up leg
            t[l] = put(t[l], u[l][1:-1, 1:-1] + _mg_prolong(u[l + 1]))
            u[l] = put(u[l], _mg_smooth(t[l], f[l], hh[l]))
            pairs(l, npost)
    res = _mg_resid(u[0], f[0], hh[0])
    r[0] = put(r[0], res)
    cat = lambda xs: jnp.concatenate([x.reshape(-1) for x in xs])
    return {"u": cat(u), "f": cat(f), "r": cat(r), "t": cat(t), "nrm": jnp.sum(res * res)[None]}


FUNCS = {f.__name__: f for f in (heat3d_step, heat3d_multi, heat1d_multi, wave2d_step, burgers2d_step, burgers2d_multi, swe2d_step, euler2d_step, euler3d_step,
                                 ufv_scatter_step, ufv_gather_step, mlp3, mlp3_push, fm_loss, mpnn_gather, transformer_block, unet2, conv3x3, mg2d_poisson)}
# the same computation as burgers2d_multi, written without local floats for STADE's GPU stage
FUNCS["burgers2d_multi_inline"] = burgers2d_multi
FUNCS["conv3x3w"] = conv3x3
