"""JAX diagnostics for one benchmark case. Called by time_fw.py for the phases diag_primal and diag_adjoint.
Purpose: find why JAX is faster and uses more memory in float32 than in float64 (results/plan_2026-11-29/JAX_F32_CAUSES.md).
run(jax, fn, args, name, reps, warmup) compiles the jitted function ahead of time (lower().compile()), reads the compiled program and
runs it. It returns a dict with:
  mem_stage       memory_stats() of the device at four stages: inputs, after_compile, after_first_call, after_3_calls (bytes)
  analysis        compiled.memory_analysis(): argument, output, temp, generated code and alias bytes of the program
  convs           one entry for each convolution of the compiled program: custom-call target, result shape, dtype, workspace bytes
                  (the u8 part of the result), the algorithm fields of the backend config, the window and the dimension labels
  custom_calls    count of each custom-call target in the compiled program
  n_fusions, n_convolution_ops   counts in the compiled text (the CPU has convolution ops and no custom-call)
  compile_s, first_call_s, time   seconds of the compile, of the first call, and statistics of the timed calls (host clock, device synchronization)
  xla_flags       the value of XLA_FLAGS
The memory stages are cumulative for the process: run one case, one program and one XLA_FLAGS value in each process."""
import os, re, time
import numpy as np


def _mstats(jax):
    st = jax.devices()[0].memory_stats() or {}
    return {k: st.get(k) for k in ("bytes_in_use", "peak_bytes_in_use", "pool_bytes", "largest_alloc_size", "num_allocs")}


def _convs(txt):
    out = []
    for line in txt.splitlines():
        if "custom-call(" not in line or "conv" not in line.lower():
            continue
        t = re.search(r'custom_call_target="([^"]+)"', line)
        if not t or "conv" not in t.group(1).lower():
            continue
        shape = re.search(r"=\s*(.+?)\s+custom-call\(", line)
        shape = shape.group(1) if shape else ""
        bc = re.search(r"backend_config=(\{.*)$", line)
        bc = bc.group(1) if bc else ""
        e = {"target": t.group(1), "result": shape[:200],
             "dtype": ",".join(sorted(set(re.findall(r"\b(f16|bf16|f32|f64)\[", shape)))),
             "workspace_bytes": sum(int(x) for x in re.findall(r"u8\[(\d+)\]", shape)),
             "window": (re.search(r"window=(\{[^}]*\})", line) or [None, ""])[1], "dim_labels": (re.search(r"dim_labels=(\S+?),", line) or [None, ""])[1],
             "backend_config": bc[:900]}
        for key in ("algo_id", "math_type", "workspace_size", "is_cudnn_frontend", "conv_result_scale"):
            m = re.search(r'"%s"\s*:\s*"?([^",}]+)' % key, bc)
            if m:
                e[key] = m.group(1)
        out.append(e)
    return out


def run(jax, fn, a, name, reps=20, warmup=3):
    r = {"xla_flags": os.environ.get("XLA_FLAGS", ""), "mem_stage": {"inputs": _mstats(jax)}}
    t0 = time.perf_counter()
    low = fn.lower(*a)
    comp = low.compile()
    r["compile_s"] = time.perf_counter() - t0
    r["mem_stage"]["after_compile"] = _mstats(jax)
    try:
        ma = comp.memory_analysis()
        r["analysis"] = {k: getattr(ma, k, None) for k in ("argument_size_in_bytes", "output_size_in_bytes", "temp_size_in_bytes",
                                                          "generated_code_size_in_bytes", "alias_size_in_bytes")}
    except Exception as ex:   # the CPU client may not give an analysis
        r["analysis"] = {"error": "%s: %s" % (type(ex).__name__, str(ex)[:200])}
    txt = comp.as_text()
    r["convs"] = _convs(txt)
    tg = {}
    for m in re.finditer(r'custom_call_target="([^"]+)"', txt):
        tg[m.group(1)] = tg.get(m.group(1), 0) + 1
    r["custom_calls"] = tg
    r["n_fusions"] = len(re.findall(r"=\s*\S+\s+fusion\(", txt))
    r["n_convolution_ops"] = len(re.findall(r"\sconvolution\(", txt))
    r["hlo_chars"] = len(txt)
    t0 = time.perf_counter(); out = comp(*a); jax.block_until_ready(out); r["first_call_s"] = time.perf_counter() - t0
    out = None
    r["mem_stage"]["after_first_call"] = _mstats(jax)
    for _ in range(max(0, 3 - 1)):
        jax.block_until_ready(comp(*a))
    r["mem_stage"]["after_3_calls"] = _mstats(jax)
    for _ in range(warmup):
        jax.block_until_ready(comp(*a))
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter(); jax.block_until_ready(comp(*a)); ts.append(time.perf_counter() - t0)
    s = np.sort(np.asarray(ts))
    r["time"] = {"median": float(np.median(s)), "q1": float(np.percentile(s, 25)), "q3": float(np.percentile(s, 75)), "min": float(s[0]), "max": float(s[-1]), "n": int(len(s))}
    r["program"] = name
    return r
