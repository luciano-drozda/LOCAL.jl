"""fm_jax_train.py: trains the flow-matching model of fm_loss.jl in JAX (float64) on 8 Gaussians on a ring, the same task as make_train_job.jl (job TR1).
   python fm_jax_train.py NB N_H STEPS SEED [SEED ...]
Same model (3 hidden layers SiLU, SiLU, tanh, 8 time frequencies), same data, same Adam formulas and learning-rate schedule (2e-3 falling linearly to 1e-4 over STEPS), same sampler (100 Euler steps, 16384 points)
and the same metrics as the STADE job. The step is one jax.jit function: it draws the batch, computes the gradient of the weights and does the Adam update.
The initial weights have the same distribution as in the STADE job (numpy draws, not the same numbers). Prints one JSON line."""
import json, os, sys, time
import numpy as np
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
import jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)

N_F = 8
RING = 2.0
SIGMA = 0.1
FREQ = 2.0 * np.pi * np.arange(1, N_F + 1, dtype=np.float64)
NAMES = ["w1", "b1", "w2", "b2", "w3", "b3", "w4", "b4"]


def init_params(rng, n_h):
    d_in = 2 + 2 * N_F
    return {"w1": rng.standard_normal(n_h * d_in) / np.sqrt(d_in), "b1": np.zeros(n_h), "w2": rng.standard_normal(n_h * n_h) / np.sqrt(n_h), "b2": np.zeros(n_h),
            "w3": rng.standard_normal(n_h * n_h) / np.sqrt(n_h), "b3": np.zeros(n_h), "w4": 0.1 * rng.standard_normal(2 * n_h) / np.sqrt(n_h), "b4": np.zeros(2)}


def velocity(P, xt, t, n_h):
    d_in = 2 + 2 * N_F
    ang = t[:, None] * FREQ[None, :]
    feat = jnp.concatenate([xt, jnp.sin(ang), jnp.cos(ang)], axis=1)
    silu = lambda s: s / (1.0 + jnp.exp(-s))
    h = silu(feat @ P["w1"].reshape(n_h, d_in).T + P["b1"])
    h = silu(h @ P["w2"].reshape(n_h, n_h).T + P["b2"])
    h = jnp.tanh(h @ P["w3"].reshape(n_h, n_h).T + P["b3"])
    return h @ P["w4"].reshape(2, n_h).T + P["b4"]


def draw(key, nb):
    k1, k2, k3, k4 = jax.random.split(key, 4)
    x0 = jax.random.normal(k1, (nb, 2))
    tt = jax.random.uniform(k2, (nb,))
    ang = (2.0 * jnp.pi / 8.0) * jnp.floor(jax.random.uniform(k3, (nb,)) * 8.0)
    x1 = jnp.stack([RING * jnp.cos(ang), RING * jnp.sin(ang)], axis=1) + SIGMA * jax.random.normal(k4, (nb, 2))
    return x0, x1, tt


def make_fns(nb, n_h, steps):
    scale = 1.0 / (2 * nb)

    def loss(P, x0, x1, tt):
        xt = (1.0 - tt)[:, None] * x0 + tt[:, None] * x1
        r = velocity(P, xt, tt, n_h) - (x1 - x0)
        return scale * jnp.sum(r * r)

    @jax.jit
    def train_step(P, m, v, key, step):
        key, sub = jax.random.split(key)
        x0, x1, tt = draw(sub, nb)
        l, g = jax.value_and_grad(loss)(P, x0, x1, tt)
        lr = 2e-3 * (1.0 - 0.95 * (step - 1.0) / steps)
        c1 = 1.0 - 0.9 ** step
        c2 = 1.0 - 0.999 ** step
        m = {k: 0.9 * m[k] + 0.1 * g[k] for k in P}
        v = {k: 0.999 * v[k] + 0.001 * g[k] * g[k] for k in P}
        P = {k: P[k] - lr * (m[k] / c1) / (jnp.sqrt(v[k] / c2) + 1e-8) for k in P}
        return P, m, v, key, l

    grad_only = jax.jit(lambda P, x0, x1, tt: jax.value_and_grad(loss)(P, x0, x1, tt))
    return train_step, grad_only


def metrics(xh):
    xh = np.asarray(xh).reshape(-1, 2)
    centers = np.array([[RING * np.cos(2 * np.pi * m / 8), RING * np.sin(2 * np.pi * m / 8)] for m in range(8)])
    dist = np.linalg.norm(xh[:, None, :] - centers[None, :, :], axis=2)
    d = dist.min(axis=1); m = dist.argmin(axis=1)
    shares = np.bincount(m, minlength=8) / len(m)
    fin = lambda x: float(x) if np.isfinite(x) else -1.0
    return {"fraction_within_0.3": float(np.mean(d < 0.3)), "mean_distance_to_mode": fin(np.mean(d)), "min_mode_share": float(shares.min()), "max_mode_share": float(shares.max()), "finite": bool(np.all(np.isfinite(xh)))}


def sample(P, n_h, key, ns=16384, nsteps=100):
    @jax.jit
    def step(x, t0, dt):
        return x + dt * velocity(P, x, jnp.full((ns,), t0), n_h)
    x = jax.random.normal(key, (ns, 2))
    dt = 1.0 / nsteps
    for s in range(nsteps):
        x = step(x, s * dt, dt)
    return np.asarray(x)


def median_ms(f, warm=5, reps=30):
    for _ in range(warm):
        jax.block_until_ready(f())
    ts = []
    for _ in range(reps):
        t = time.perf_counter(); jax.block_until_ready(f()); ts.append(1000 * (time.perf_counter() - t))
    return float(np.median(ts))


def main():
    nb, n_h, steps = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
    seeds = [int(s) for s in sys.argv[4:]]
    train_step, grad_only = make_fns(nb, n_h, steps)
    res = {"jax": jax.__version__, "devices": [str(d) for d in jax.devices()], "nb": nb, "n_h": n_h, "steps": steps, "runs": []}
    dkey = jax.random.PRNGKey(1000)
    dx0, dx1, dtt = draw(dkey, 16384)
    res["metrics_data"] = metrics(dx1)
    for seed in seeds:
        rng = np.random.default_rng(seed)
        P0 = {k: jnp.asarray(v) for k, v in init_params(rng, n_h).items()}
        zeros = {k: jnp.zeros_like(v) for k, v in P0.items()}
        key = jax.random.PRNGKey(seed)
        # warm-up: compile, then start again from the initial state
        out = train_step(P0, zeros, zeros, key, jnp.float64(1.0)); jax.block_until_ready(out)
        P, m, v = P0, zeros, zeros
        curve = []; lvals = []
        t = time.perf_counter()
        for step in range(1, steps + 1):
            P, m, v, key, l = train_step(P, m, v, key, jnp.float64(step))
            if step == 1 or step % 500 == 0:
                lvals.append((step, l))
        jax.block_until_ready(P)
        elapsed = time.perf_counter() - t
        for step, l in lvals:
            lf = float(l); curve.append({"step": step, "loss": lf if np.isfinite(lf) else -1.0})
        run = {"seed": seed, "train_seconds": elapsed, "ms_per_step": 1000 * elapsed / steps, "loss_curve": curve}
        run["metrics_untrained"] = metrics(sample(P0, n_h, jax.random.PRNGKey(5000 + seed)))
        run["metrics_trained"] = metrics(sample(P, n_h, jax.random.PRNGKey(5000 + seed)))
        if seed == seeds[0]:
            x0, x1, tt = draw(jax.random.PRNGKey(77), nb)
            run["grad_only_ms"] = median_ms(lambda: grad_only(P, x0, x1, tt))
            run["draw_only_ms"] = median_ms(lambda: draw(jax.random.PRNGKey(78), nb))
        res["runs"].append(run)
    print(json.dumps(res))


if __name__ == "__main__":
    main()
