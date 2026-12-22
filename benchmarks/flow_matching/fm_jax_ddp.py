"""fm_jax_ddp.py: data-parallel training step of the flow-matching model in JAX (float64) on several devices of one process (Part A of ../PLAN_scaling_and_enzyme.md).
   python fm_jax_ddp.py PHASE N_H NB_LOCAL NB_STRONG NDEV [BLOCK ROUNDS LEAK]
PHASE is check, mem or time. The step is the one of fm_jax_train.py on P devices: every device draws its own batch, computes the gradient of the weights, the gradients are summed
with jax.lax.psum, and Adam updates the replicated weights. scale = 1 / (2 * global batch), so the sum is the mean.
  check  gradient of the P-device step against one device on the same global batch (relative to the largest entry).
  mem    memory of one case (one process for each case, as the protocol of ../stade_vs_jax/PROCEDURE.md asks): mode weak (NB_LOCAL per device) or strong (NB_STRONG / P per device) for P = NDEV.
         The environment variable DDP_MODE (weak or strong) selects the mode. Readings of every device: driver (nvidia-smi, MB), XLA live bytes and peak, resident footprint, live bytes after
         10 and after LEAK steps (check M2), control M1 (100 MB more on device 0).
  time   P = 1 and P = NDEV, weak and strong, in rotating blocks of BLOCK steps (ROUNDS rounds): the median, the minimum and the blocks of the time per step. Also the parts: the step without
         the psum is not separable in one jit function, so the job reports the time of the psum alone (a jit function of the gradient pytree) and of the gradient alone on one device.
Prints one JSON line. Needs fm_jax_train.py in the same folder."""
import json, os, subprocess, sys, time
import numpy as np
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
import jax, jax.numpy as jnp
from jax.sharding import Mesh, PartitionSpec as PS
jax.config.update("jax_enable_x64", True)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fm_jax_train as T


def driver_mb(i):
    # the memory in use on GPU i, from the driver (nvidia-smi reports MiB: multiply by 1.048576 to get MB)
    try:
        o = subprocess.run(["nvidia-smi", "-i", str(i), "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=30).stdout.split()
        return float(o[0]) * 1.048576
    except Exception:
        return None


def stats(d):
    st = d.memory_stats() or {}
    return {"live": st.get("bytes_in_use", 0) / 1e6, "peak": st.get("peak_bytes_in_use", 0) / 1e6, "pool": st.get("pool_bytes", 0) / 1e6}


def make_step(devs, nb_local, nb_global, n_h, steps):
    """One jitted step on the devices in devs. Returns (step function, initial state builder)."""
    P = len(devs)
    mesh = Mesh(np.array(devs), ("d",))
    scale = 1.0 / (2 * nb_global)

    def loss(Pm, x0, x1, tt):
        xt = (1.0 - tt)[:, None] * x0 + tt[:, None] * x1
        r = T.velocity(Pm, xt, tt, n_h) - (x1 - x0)
        return scale * jnp.sum(r * r)

    def local(Pm, m, v, key, step):
        k = key[0]
        k, sub = jax.random.split(k)
        x0, x1, tt = T.draw(sub, nb_local)
        l, g = jax.value_and_grad(loss)(Pm, x0, x1, tt)
        if P > 1:
            g = jax.lax.psum(g, "d"); l = jax.lax.psum(l, "d")
        lr = 2e-3 * (1.0 - 0.95 * (step - 1.0) / steps)
        c1 = 1.0 - 0.9 ** step; c2 = 1.0 - 0.999 ** step
        m = {n: 0.9 * m[n] + 0.1 * g[n] for n in Pm}
        v = {n: 0.999 * v[n] + 0.001 * g[n] * g[n] for n in Pm}
        Pm = {n: Pm[n] - lr * (m[n] / c1) / (jnp.sqrt(v[n] / c2) + 1e-8) for n in Pm}
        return Pm, m, v, k[None], l

    rep = PS()
    # check_vma=False: with the check on, the gradient of a replicated parameter is already summed over the devices (the transpose of the broadcast), and the explicit psum would count it twice
    smap = lambda f, **kw: jax.shard_map(f, mesh=mesh, check_vma=False, **kw)
    fn = jax.jit(smap(local, in_specs=(rep, rep, rep, PS("d"), rep), out_specs=(rep, rep, rep, PS("d"), rep)))

    def grad_fn(Pm, key):
        # the gradient alone (psum included), for the check
        def g_local(Pm, key):
            k, sub = jax.random.split(key[0])
            x0, x1, tt = T.draw(sub, nb_local)
            l, g = jax.value_and_grad(loss)(Pm, x0, x1, tt)
            if P > 1:
                g = jax.lax.psum(g, "d"); l = jax.lax.psum(l, "d")
            return g, l
        return jax.jit(smap(g_local, in_specs=(rep, PS("d")), out_specs=(rep, rep)))(Pm, key)

    def init(seed=1):
        rng = np.random.default_rng(seed)
        Pm = {k: jnp.asarray(v) for k, v in T.init_params(rng, n_h).items()}
        z = {k: jnp.zeros_like(v) for k, v in Pm.items()}
        keys = jax.random.split(jax.random.PRNGKey(seed), P)
        return Pm, z, {k: jnp.zeros_like(v) for k, v in Pm.items()}, keys
    return fn, grad_fn, init


def run_block(fn, state, steps0, n):
    Pm, m, v, key = state
    for s in range(n):
        Pm, m, v, key, l = fn(Pm, m, v, key, jnp.float64(steps0 + s))
    jax.block_until_ready(Pm)
    return (Pm, m, v, key), l


def phase_check(n_h, nbl, ndev):
    devs = jax.devices()[:ndev]
    nbg = nbl * ndev
    res = {"phase": "check", "n_h": n_h, "ndev": ndev, "nb_local": nbl}
    # the same global batch on one device: draw each device's batch with its own key and concatenate
    fnP, gradP, initP = make_step(devs, nbl, nbg, n_h, 10)
    Pm, m, v, keys = initP()
    gP, lP = gradP(Pm, keys)
    # reference: one device, the batches of the P keys, summed
    ref_g = None; ref_l = 0.0
    scale = 1.0 / (2 * nbg)
    for i in range(ndev):
        k, sub = jax.random.split(keys[i])
        x0, x1, tt = T.draw(sub, nbl)
        def loss(Pm_):
            xt = (1.0 - tt)[:, None] * x0 + tt[:, None] * x1
            r = T.velocity(Pm_, xt, tt, n_h) - (x1 - x0)
            return scale * jnp.sum(r * r)
        l, g = jax.value_and_grad(loss)(Pm)
        ref_l += float(l)
        ref_g = g if ref_g is None else {n: ref_g[n] + g[n] for n in g}
    err = {n: float(np.max(np.abs(np.asarray(gP[n]) - np.asarray(ref_g[n]))) / max(np.max(np.abs(np.asarray(ref_g[n]))), 1e-300)) for n in gP}
    res["rel_err"] = err; res["max_rel_err"] = max(err.values()); res["loss_err"] = abs(float(lP) - ref_l) / max(abs(ref_l), 1e-300)
    return res


def phase_mem(n_h, nbl, nbs, ndev, leak):
    mode = os.environ.get("DDP_MODE", "weak")
    P = ndev; nb_local = nbl if mode == "weak" else nbs // P; nb_global = nb_local * P
    devs = jax.devices()[:P]
    res = {"phase": "mem", "mode": mode, "n_h": n_h, "ndev": P, "nb_local": nb_local, "nb_global": nb_global, "jax": jax.__version__, "xla_flags": os.environ.get("XLA_FLAGS", "")}
    for d in devs: jax.block_until_ready(jax.device_put(jnp.zeros(1), d) + 1.0)
    mem0 = [driver_mb(i) for i in range(P)]; st0 = [stats(d) for d in devs]
    res["mem0_driver_mb"] = mem0
    steps = max(leak, 10)
    fn, grad_fn, init = make_step(devs, nb_local, nb_global, n_h, steps)
    state = init(); jax.block_until_ready(state)
    st1 = [stats(d) for d in devs]
    res["live_setup_mb"] = [st1[i]["live"] - st0[i]["live"] for i in range(P)]
    try:
        ma = fn.lower(*state, jnp.float64(1.0)).compile().memory_analysis()
        res["output_mb"] = ma.output_size_in_bytes / 1e6; res["temp_mb"] = ma.temp_size_in_bytes / 1e6
        res["footprint_mb"] = [res["live_setup_mb"][i] + res["output_mb"] + res["temp_mb"] for i in range(P)]   # the analysis is the one of one device
    except Exception as ex:
        res["memory_analysis_error"] = str(ex)[:300]
    state, l = run_block(fn, state, 1, 4)
    st2 = [stats(d) for d in devs]
    res["peak_mb"] = [st2[i]["peak"] - st0[i]["live"] for i in range(P)]; res["live_after_mb"] = [st2[i]["live"] - st0[i]["live"] for i in range(P)]
    res["driver_after_mb"] = [None if driver_mb(i) is None or mem0[i] is None else driver_mb(i) - mem0[i] for i in range(P)]
    state, l = run_block(fn, state, 5, 6); res["live_10_mb"] = [stats(d)["live"] - st0[i]["live"] for i, d in enumerate(devs)]
    state, l = run_block(fn, state, 11, steps - 10); res["live_leak_mb"] = [stats(d)["live"] - st0[i]["live"] for i, d in enumerate(devs)]; res["leak_steps"] = steps
    res["loss_finite"] = bool(np.isfinite(float(l)))
    a = stats(devs[0])["live"]; d0 = driver_mb(0)
    dummy = jax.device_put(jnp.zeros(12_500_000, dtype=jnp.float64), devs[0]); jax.block_until_ready(dummy)
    res["m1_live_growth_mb"] = stats(devs[0])["live"] - a; res["m1_driver_growth_mb"] = None if d0 is None else driver_mb(0) - d0
    return res


def phase_time(n_h, nbl, nbs, ndev, block, rounds):
    res = {"phase": "time", "n_h": n_h, "ndev": ndev, "block": block, "rounds": rounds, "jax": jax.__version__, "devices": [str(d) for d in jax.devices()], "modes": []}
    for mode in ("weak", "strong"):
        cfgs = {}
        for P in sorted({1, ndev}):
            nb_local = nbl if mode == "weak" else nbs // P; nb_global = nb_local * P
            fn, _, init = make_step(jax.devices()[:P], nb_local, nb_global, n_h, block * rounds * 10)
            st = init(); st, _ = run_block(fn, st, 1, 3)   # compile and warm up
            cfgs[P] = [fn, st, nb_local, nb_global]
        names = sorted(cfgs); times = {P: [] for P in names}; pos = {P: [] for P in names}
        for r in range(rounds):
            order = [names[(r + i) % len(names)] for i in range(len(names))]
            for p, P in enumerate(order):
                fn, st, _, _ = cfgs[P]
                t0 = time.perf_counter(); st, _ = run_block(fn, st, 100, block); dt = time.perf_counter() - t0
                cfgs[P][1] = st; times[P].append(1000 * dt / block); pos[P].append(p)
        res["modes"].append({"mode": mode, "nb_local": {str(P): cfgs[P][2] for P in names}, "nb_global": {str(P): cfgs[P][3] for P in names},
                             "blocks_ms_per_step": {str(P): times[P] for P in names}, "positions": {str(P): pos[P] for P in names}})
    return res


def main():
    phase, n_h, nbl, nbs, ndev = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
    block = int(sys.argv[6]) if len(sys.argv) > 6 else 500; rounds = int(sys.argv[7]) if len(sys.argv) > 7 else 10; leak = int(sys.argv[8]) if len(sys.argv) > 8 else 200
    if ndev > len(jax.devices()):
        print(json.dumps({"phase": phase, "error": "need %d devices, have %d" % (ndev, len(jax.devices()))})); return
    out = {"check": lambda: phase_check(n_h, nbl, ndev), "mem": lambda: phase_mem(n_h, nbl, nbs, ndev, leak), "time": lambda: phase_time(n_h, nbl, nbs, ndev, block, rounds)}[phase]()
    print(json.dumps(out))


if __name__ == "__main__":
    main()
