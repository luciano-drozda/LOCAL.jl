"""fm_mem_step.py: GPU memory of one JAX training step of the flow-matching model (phase mem_step of benchmark_plan_scaling_and_enzyme.md, protocol of ../stade_vs_jax/PROCEDURE.md section 4).
   python fm_mem_step.py NB N_H LEAK_STEPS LABEL
It builds the state of fm_jax_train.py (weights, Adam moments, key), runs the first step (compile), then 3 steps, and reads the memory.
Readings: the driver reading (nvidia-smi, MB), the XLA live bytes and peak (memory_stats), the resident footprint of the compiled step (the live bytes before the first call
plus the output bytes plus the temporary bytes of memory_analysis), and the live bytes after 10 and after LEAK_STEPS steps (check M2).
Control M1: after all readings it allocates 100 MB on the device and reads the live bytes and the driver reading again. Both must grow.
LABEL names the run (for example J or Ja0). Run it with XLA_FLAGS=--xla_gpu_autotune_level=0 for the label Ja0. Prints one JSON line.
Needs fm_jax_train.py in the same folder."""
import json, os, subprocess, sys
import numpy as np
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
import jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fm_jax_train as T


def driver_mb():
    # the memory in use on the GPU, from the driver (nvidia-smi reports MiB: multiply by 1.048576 to get MB)
    try:
        o = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=30).stdout.split()
        return float(o[0]) * 1.048576
    except Exception:
        return None


def stats():
    st = jax.devices()[0].memory_stats() or {}
    return {"bytes_in_use_mb": st.get("bytes_in_use", 0) / 1e6, "peak_mb": st.get("peak_bytes_in_use", 0) / 1e6, "pool_mb": st.get("pool_bytes", 0) / 1e6}


def sub(a, b):
    return None if (a is None or b is None) else a - b


def main():
    nb, n_h, leak_steps, label = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    res = {"label": label, "jax": jax.__version__, "devices": [str(d) for d in jax.devices()], "nb": nb, "n_h": n_h, "xla_flags": os.environ.get("XLA_FLAGS", "")}
    # step 1: mem0 after a first small device operation (it starts the runtime)
    jax.block_until_ready(jnp.zeros(1) + 1.0)
    mem0 = driver_mb(); st0 = stats()
    res["mem0_driver_mb"] = mem0; res["live0_mb"] = st0["bytes_in_use_mb"]
    # step 2: the state on the device (weights, Adam moments, key). The batch is drawn inside the step.
    train_step, _ = T.make_fns(nb, n_h, max(leak_steps, 10))
    rng = np.random.default_rng(1)
    P = {k: jnp.asarray(v) for k, v in T.init_params(rng, n_h).items()}
    m = {k: jnp.zeros_like(v) for k, v in P.items()}; v = {k: jnp.zeros_like(x) for k, x in P.items()}
    key = jax.random.PRNGKey(1)
    jax.block_until_ready((P, m, v, key))
    st1 = stats()
    res["live_setup_mb"] = st1["bytes_in_use_mb"] - st0["bytes_in_use_mb"]
    res["driver_setup_mb"] = sub(driver_mb(), mem0)
    # the compiled step: output and temporary bytes (the footprint has no compile scratch)
    try:
        ma = train_step.lower(P, m, v, key, jnp.float64(1.0)).compile().memory_analysis()
        res["output_mb"] = ma.output_size_in_bytes / 1e6; res["temp_mb"] = ma.temp_size_in_bytes / 1e6
        res["footprint_mb"] = res["live_setup_mb"] + res["output_mb"] + res["temp_mb"]
    except Exception as ex:
        res["memory_analysis_error"] = str(ex)[:300]
    # step 3: the first call (compile), then 3 calls
    P, m, v, key, l = train_step(P, m, v, key, jnp.float64(1.0)); jax.block_until_ready(P)
    for s in range(2, 5):
        P, m, v, key, l = train_step(P, m, v, key, jnp.float64(s))
    jax.block_until_ready(P)
    st2 = stats()
    res["peak_mb"] = st2["peak_mb"] - st0["bytes_in_use_mb"]            # the peak of the process minus the live bytes at mem0 (includes compile scratch)
    res["live_after_mb"] = st2["bytes_in_use_mb"] - st0["bytes_in_use_mb"]
    res["pool_mb"] = st2["pool_mb"]
    res["driver_after_mb"] = sub(driver_mb(), mem0)
    # check M2: live bytes after 10 and after leak_steps steps
    for s in range(5, 11):
        P, m, v, key, l = train_step(P, m, v, key, jnp.float64(s))
    jax.block_until_ready(P); res["live_10_mb"] = stats()["bytes_in_use_mb"] - st0["bytes_in_use_mb"]
    for s in range(11, leak_steps + 1):
        P, m, v, key, l = train_step(P, m, v, key, jnp.float64(s))
    jax.block_until_ready(P); res["live_leak_mb"] = stats()["bytes_in_use_mb"] - st0["bytes_in_use_mb"]; res["leak_steps"] = leak_steps
    res["loss_finite"] = bool(np.isfinite(float(l)))
    # control M1: 100 MB more on the device
    a = stats()["bytes_in_use_mb"]; d = driver_mb()
    dummy = jnp.zeros(12_500_000, dtype=jnp.float64); jax.block_until_ready(dummy)
    res["m1_live_growth_mb"] = stats()["bytes_in_use_mb"] - a; res["m1_driver_growth_mb"] = sub(driver_mb(), d)
    print(json.dumps(res))


if __name__ == "__main__":
    main()
