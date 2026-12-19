"""fm_jax.py: the flow-matching loss of fm_loss.jl in JAX (float64) and the time of its gradient on one GPU.
   python fm_jax.py INDIR OUTDIR NB:NH:NF [NB:NH:NF ...]
INDIR holds the binary inputs (Float64, little endian) of the FIRST case: x0 x1 tt freq w1 b1 w2 b2 w3 b3 w4 b4.
The other cases use inputs drawn with numpy (the times do not depend on the values).
OUTDIR receives the gradients of the first case (all 12 inputs, same names, suffix .grad.bin) and prints one JSON line.
Timer: host clock around one call and block_until_ready (the protocol of ../stade_vs_jax/PROCEDURE.md): 5 warm-up calls, 30 timed calls, median."""
import json, os, sys, time
import numpy as np
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
import jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)

NAMES = ["x0", "x1", "tt", "freq", "w1", "b1", "w2", "b2", "w3", "b3", "w4", "b4"]


def make_loss(nb, n_h, n_f):
    d_in = 2 + 2 * n_f
    scale = 1.0 / (2 * nb)

    def silu(s):
        return s / (1.0 + jnp.exp(-s))

    def loss(x0, x1, tt, freq, w1, b1, w2, b2, w3, b3, w4, b4):
        X0 = x0.reshape(nb, 2); X1 = x1.reshape(nb, 2)
        xt = (1.0 - tt)[:, None] * X0 + tt[:, None] * X1
        ang = tt[:, None] * freq[None, :]
        feat = jnp.concatenate([xt, jnp.sin(ang), jnp.cos(ang)], axis=1)
        h = silu(feat @ w1.reshape(n_h, d_in).T + b1)
        h = silu(h @ w2.reshape(n_h, n_h).T + b2)
        h = jnp.tanh(h @ w3.reshape(n_h, n_h).T + b3)
        v = h @ w4.reshape(2, n_h).T + b4
        r = v - (X1 - X0)
        return scale * jnp.sum(r * r)
    return loss


def inputs_random(nb, n_h, n_f, seed):
    rng = np.random.default_rng(seed)
    d_in = 2 + 2 * n_f
    P = [rng.standard_normal(2 * nb), rng.standard_normal(2 * nb), rng.random(nb), 2 * np.pi * np.arange(1, n_f + 1, dtype=np.float64),
         rng.standard_normal(n_h * d_in) / np.sqrt(d_in), 0.3 * rng.standard_normal(n_h), rng.standard_normal(n_h * n_h) / np.sqrt(n_h), 0.3 * rng.standard_normal(n_h),
         rng.standard_normal(n_h * n_h) / np.sqrt(n_h), 0.3 * rng.standard_normal(n_h), rng.standard_normal(2 * n_h) / np.sqrt(n_h), 0.3 * rng.standard_normal(2)]
    return P


def timed(f, args, warm=5, reps=30):
    for _ in range(warm):
        jax.block_until_ready(f(*args))
    ts = []
    for _ in range(reps):
        t = time.perf_counter()
        jax.block_until_ready(f(*args))
        ts.append(1000 * (time.perf_counter() - t))
    a = np.sort(ts)
    return {"median_ms": float(np.median(a)), "min_ms": float(a[0]), "q1_ms": float(np.percentile(a, 25)), "q3_ms": float(np.percentile(a, 75)), "n": len(a)}


def main():
    indir, outdir = sys.argv[1], sys.argv[2]
    cases = [tuple(int(v) for v in s.split(":")) for s in sys.argv[3:]]
    res = {"jax": jax.__version__, "devices": [str(d) for d in jax.devices()], "cases": []}
    for ci, (nb, n_h, n_f) in enumerate(cases):
        loss = make_loss(nb, n_h, n_f)
        if ci == 0:
            P = [np.fromfile(os.path.join(indir, n + ".bin"), dtype=np.float64) for n in NAMES]
        else:
            P = inputs_random(nb, n_h, n_f, ci)
        args = [jnp.asarray(p) for p in P]
        f_loss = jax.jit(loss)
        f_all = jax.jit(jax.grad(loss, argnums=tuple(range(12))))
        f_w = jax.jit(jax.grad(loss, argnums=tuple(range(4, 12))))
        r = {"nb": nb, "n_h": n_h, "n_f": n_f, "loss": float(f_loss(*args))}
        r["primal"] = timed(f_loss, args)
        r["grad_all"] = timed(f_all, args)
        r["grad_weights"] = timed(f_w, args)
        if ci == 0:
            for n, g in zip(NAMES, f_all(*args)):
                np.asarray(g, dtype=np.float64).tofile(os.path.join(outdir, n + ".grad.bin"))
        res["cases"].append(r)
        del args, f_loss, f_all, f_w
    print(json.dumps(res))


main()
