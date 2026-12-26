"""Measures one benchmark case in JAX (jit): runtime or memory of the primal or of the adjoint (primal plus vector-Jacobian product).
   python time_fw.py --case CASEDIR --roles SMALLCASEDIR [--phase time|mem_primal|mem_adjoint] [--warmup 5 --reps 30]
CASEDIR holds meta.json and the input binaries (tools/dump_inputs.jl).
SMALLCASEDIR is the small case of the same kernel: its meta.json gives the outputs (deps) and the differentiated arrays (indeps),
the same roles that STADE uses. Prints one JSON line. Run one case and one phase per process.
Phases:
  time        timed calls of the primal and of the adjoint (host clock around one call and block_until_ready). No memory reading.
  mem_primal  only the inputs are on the device. First call, 3 calls, memory reading. No timing.
  mem_adjoint the inputs and the cotangents are on the device. First call, 3 calls, memory reading. No timing.
  prof_primal, prof_adjoint  First call, 2 warm-up calls, then 3 calls between cuProfilerStart and cuProfilerStop (through the CUDA driver library),
              so that nsys or ncu with a capture range = profiler API records only these calls. No timing, no memory reading.
  diag_primal, diag_adjoint  Compile ahead of time and read the compiled program (convolution algorithms, workspace, memory_analysis), the memory
              statistics at four stages, and the time of the compiled program (jax_diag.py). Set XLA_FLAGS for a variant."""
import argparse, gc, json, os, platform, subprocess, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
# BENCH_DTYPE=float32 (read by jax_ref.py too) runs the case in single precision. The input files stay Float64 and are cast when they are loaded.
DT = np.float32 if os.environ.get("BENCH_DTYPE", "float64") == "float32" else np.float64


def load_case(d):
    meta = json.load(open(os.path.join(d, "meta.json")))
    args = {}
    for e in meta["args"]:
        n = e["name"]
        if e["kind"] == "scalar":
            args[n] = e["value"]
        else:
            a = np.fromfile(os.path.join(d, n + ".in.bin"), dtype=np.float64 if e["kind"] == "float" else np.int64)
            args[n] = a.astype(DT) if e["kind"] == "float" else a
    from jax_ref import extra_inputs      # imported here: jax_ref imports jax
    return meta, extra_inputs(meta["kernel"], args)


def stats(ts):
    a = np.sort(np.asarray(ts))
    return {"median": float(np.median(a)), "q1": float(np.percentile(a, 25)), "q3": float(np.percentile(a, 75)),
            "min": float(a[0]), "max": float(a[-1]), "n": int(len(a))}


def smi_mb():
    # device memory in use, from the driver via nvidia-smi (MiB -> MB); the same quantity STADE reads with cuMemGetInfo
    try:
        o = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], timeout=20).decode().split()[0]
        return float(o) * 1.048576
    except Exception:
        return None


def smi_driver():
    try:
        return subprocess.check_output(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], timeout=20).decode().split()[0]
    except Exception:
        return None


THR_NCALLS = 30   # calls in one throughput repetition (the same value as THR_NCALLS of gpu/runner_body.jl)
THR_NREP = 7      # repetitions of a throughput phase
PROF_WARM = 30    # warm-up calls before the profiler range (the same value as PROF_WARM of gpu/runner_body.jl); 2 before 2026-12-01


def prof_api():
    # start and stop functions of the CUDA profiler range. They do nothing if the driver library is absent (a CPU test).
    try:
        import ctypes
        cu = ctypes.CDLL("libcuda.so.1")
        return (lambda: cu.cuProfilerStart()), (lambda: cu.cuProfilerStop())
    except OSError:
        return (lambda: None), (lambda: None)


def _sub(a, b):
    return None if a is None or b is None else a - b


def versions(jax):
    import jaxlib
    d = {"jax": jax.__version__, "jaxlib": jaxlib.__version__, "python": platform.python_version(), "numpy": np.__version__,
         "driver": smi_driver(), "kit_hash": os.environ.get("KIT_HASH", ""), "stade_commit": os.environ.get("STADE_COMMIT", "")}
    try:
        d["platform_version"] = jax.devices()[0].client.platform_version.replace("\n", " ")[:200]
    except Exception:
        d["platform_version"] = None
    return d


def unread_names(f, scal, host):
    """Names of the arrays that the function f never reads. The case files hold every array of the STADE kernel, the output buffers included.
    The JAX function makes its own outputs, so an output buffer that it does not read is dead weight on the device (found 2026-11-29)."""
    import jax
    sds = {k: jax.ShapeDtypeStruct(v.shape, v.dtype) for k, v in host.items()}
    jp = jax.make_jaxpr(lambda A: f({**scal, **A}))(sds).jaxpr
    names = sorted(sds)                                  # a dict is flattened in key order
    if len(names) != len(jp.invars):
        raise RuntimeError("jaxpr has %d inputs for %d arrays" % (len(jp.invars), len(names)))
    lit = lambda v: hasattr(v, "val")                    # a Literal has a value, a Var has not
    used = {v for e in jp.eqns for v in e.invars if not lit(v)} | {v for v in jp.outvars if not lit(v)}
    return [n for n, v in zip(names, jp.invars) if v not in used]


def run_jax(meta, args, roles, warmup, reps, phase):
    import jax, jax.numpy as jnp
    from jax_ref import FUNCS
    f = FUNCS[meta["kernel"]]
    jax.block_until_ready(jnp.zeros(1) + 1)       # context and runtime start-up
    mem0 = smi_mb()
    # an array that the function never reads stays off the device (it would count as memory that JAX does not need).
    # The time phase does the same since 2026-11-29, so that it holds the same arrays as the memory phases (the call time does not depend on an array that is not read).
    dead = []
    if phase.startswith(("mem", "diag", "time")) and not os.environ.get("JAX_KEEP_UNREAD"):
        dead = unread_names(f, {k: v for k, v in args.items() if not isinstance(v, np.ndarray)}, {k: v for k, v in args.items() if isinstance(v, np.ndarray)})
    dev = {k: (jax.ShapeDtypeStruct(v.shape, v.dtype) if k in dead else jax.device_put(v) if isinstance(v, np.ndarray) else v) for k, v in args.items()}
    jax.block_until_ready([v for v in dev.values() if isinstance(v, jax.Array)])
    # the differentiated arrays: the independents of the role file that the function reads (the role file also lists the output buffers, which JAX does not read)
    keys = [k for k in roles["indeps"] if k in args and k not in dead and isinstance(args[k], np.ndarray) and args[k].dtype == DT]
    scal = {k: v for k, v in dev.items() if not isinstance(v, jax.Array)}
    arrs = {k: v for k, v in dev.items() if isinstance(v, jax.Array)}
    # output shapes without running the function (an eager probe would grow the allocator's high-water mark)
    shp = jax.eval_shape(lambda A: f({**scal, **A}), arrs)
    # a run in the wrong precision stops: every float array (inputs and outputs) must have the dtype of the run
    wrong = [k for k, v in list(arrs.items()) + list(shp.items()) if np.issubdtype(v.dtype, np.floating) and v.dtype != DT]
    if wrong:
        raise RuntimeError("dtype of %s is not %s" % (wrong, np.dtype(DT).name))
    outk = [k for k in roles["deps"] if k in shp]
    xs = tuple(dev[k] for k in keys)

    def outs(xs):
        a = dict(dev); a.update(zip(keys, xs))
        r = f(a)
        return tuple(r[k] for k in outk)

    res = {"phase": phase, "dtype": np.dtype(DT).name, "x64": bool(jax.config.jax_enable_x64),
           "matmul_precision": str(jax.config.jax_default_matmul_precision), "outputs": outk, "differentiated": keys, "versions": versions(jax),
           "input_mb": sum(v.nbytes for v in args.values() if isinstance(v, np.ndarray)) / 1e6,
           "unread_names": dead, "unread_mb": sum(args[k].nbytes for k in dead) / 1e6}
    memph = phase in ("mem_primal", "mem_adjoint")
    if memph:
        res["mem_context_mb"] = mem0
        res["mem_inputs_mb"] = _sub(smi_mb(), mem0)
    primal = jax.jit(outs)
    adjoint = jax.jit(lambda xs, cot: jax.vjp(outs, xs)[1](cot)[0])
    cot = None
    if phase in ("time", "mem_adjoint", "prof_adjoint", "thr_adjoint", "diag_adjoint"):
        rng = np.random.default_rng(7)
        oshapes = [shp[k].shape for k in outk]
        cot = tuple(jax.device_put(rng.standard_normal(int(np.prod(sh))).astype(DT)).reshape(sh) for sh in oshapes)
        jax.block_until_ready(cot)
    if phase == "mem_adjoint":
        res["mem_setup_mb"] = _sub(smi_mb(), mem0)
    todo = {"time": (("primal", primal, (xs,)), ("adjoint", adjoint, (xs, cot))),
            "mem_primal": (("primal", primal, (xs,)),),
            "mem_adjoint": (("adjoint", adjoint, (xs, cot)),),
            "prof_primal": (("primal", primal, (xs,)),),
            "prof_adjoint": (("adjoint", adjoint, (xs, cot)),),
            "thr_primal": (("primal", primal, (xs,)),),
            "thr_adjoint": (("adjoint", adjoint, (xs, cot)),),
            "diag_primal": (("primal", primal, (xs,)),),
            "diag_adjoint": (("adjoint", adjoint, (xs, cot)),)}[phase]
    for name, fn, a in todo:
        if phase.startswith("diag"):
            import jax_diag
            short = os.environ.get("BENCH_ADAPT") == "1"   # the footprint is what the study reads here, so 3 timed calls are enough
            res.update(jax_diag.run(jax, fn, a, name, reps=3 if short else reps, warmup=0 if short else warmup))
            continue
        t0 = time.perf_counter(); r = fn(*a); jax.block_until_ready(r); first = time.perf_counter() - t0
        if name == "primal":
            # norms of the outputs: the check of a float32 run against a float64 run on the same inputs
            res["out_norm"] = {k: float(np.linalg.norm(np.asarray(x, dtype=np.float64))) for k, x in zip(outk, r)}
        if name == "adjoint":
            g = [np.asarray(x) for x in r]
            res["grad_norm"] = {k: float(np.linalg.norm(x.astype(np.float64))) for k, x in zip(keys, g)}
            res["grad_finite"] = bool(all(np.isfinite(x).all() for x in g))
            del g
        r = None   # the first result must not stay on the device during the memory calls
        if phase == "time":
            nwarm, nrep = warmup, reps
            if os.environ.get("BENCH_ADAPT") == "1":      # a slow call: 1 warm-up and 5 timed calls, as the STADE runner does
                t0 = time.perf_counter(); jax.block_until_ready(fn(*a))
                if time.perf_counter() - t0 > 5:
                    nwarm, nrep = 0, 5
            for _ in range(nwarm):
                jax.block_until_ready(fn(*a))
            ts = []
            for _ in range(nrep):
                t0 = time.perf_counter(); jax.block_until_ready(fn(*a)); ts.append(time.perf_counter() - t0)
            res[name] = stats(ts); res[name]["first_call_s"] = first
        elif phase.startswith("thr"):
            # throughput: THR_NREP repetitions of THR_NCALLS calls one after the other, one synchronization at the end of each repetition.
            # The result is the time of one call. No reset between the calls (the use in a loop). Same counts as the STADE runner (gpu/runner_body.jl).
            for _ in range(4):
                fn(*a)
            jax.block_until_ready(fn(*a))
            ts = []
            for _ in range(THR_NREP):
                t0 = time.perf_counter()
                for _ in range(THR_NCALLS):
                    r = fn(*a)
                jax.block_until_ready(r); ts.append((time.perf_counter() - t0) / THR_NCALLS)
            res["throughput"] = stats(ts); res["calls_per_repetition"] = THR_NCALLS; res["first_call_s"] = first
        elif phase.startswith("prof"):
            for _ in range(PROF_WARM):
                jax.block_until_ready(fn(*a))
            start, stop = prof_api(); ts = []
            start()
            for _ in range(3):
                t0 = time.perf_counter(); jax.block_until_ready(fn(*a)); ts.append(time.perf_counter() - t0)
            stop()
            res["prof_calls_s"] = ts; res["first_call_s"] = first
        else:
            for _ in range(3):
                jax.block_until_ready(fn(*a))
            gc.collect()
            res["mem_peak_%s_mb" % name] = _sub(smi_mb(), mem0)
            res["first_%s_call_s" % name] = first
    if memph:
        st = jax.devices()[0].memory_stats() or {}
        res["peak_mb"] = st.get("peak_bytes_in_use", 0) / 1e6
        res["pool_mb"] = st.get("pool_bytes", 0) / 1e6
        res["bytes_limit_mb"] = st.get("bytes_limit", 0) / 1e6   # what the allocator may use: XLA_PYTHON_CLIENT_MEM_FRACTION of the device (default 0.75)
    res["device"] = str(jax.devices()[0])
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--case", required=True); p.add_argument("--roles", required=True)
    p.add_argument("--phase", default="time", choices=["time", "mem_primal", "mem_adjoint", "prof_primal", "prof_adjoint", "thr_primal", "thr_adjoint", "diag_primal", "diag_adjoint"])
    p.add_argument("--warmup", type=int, default=5); p.add_argument("--reps", type=int, default=30)
    o = p.parse_args()
    meta, args = load_case(o.case)
    rm = json.load(open(os.path.join(o.roles, "meta.json")))
    roles = {"deps": rm["deps"], "indeps": rm["indeps"]}
    out = {"framework": "jax", "variant": "jit", "kernel": meta["kernel"], "size": meta["size"], "phase": o.phase}
    try:
        out.update(run_jax(meta, args, roles, o.warmup, o.reps, o.phase))
        out["ok"] = True
    except Exception as e:
        out["ok"] = False; out["error"] = f"{type(e).__name__}: {str(e)[:300]}"
    print(json.dumps(out))


if __name__ == "__main__":
    main()
