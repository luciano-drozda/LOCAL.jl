"""Builds mg2d_f32_measurements_store_move.h5 from job ZL2 (STADE T with the store move, config Tz, and JAX in one job).
Usage: python3 make_h5_store_move_job.py ZL2_result.json MG1_result.json OUT.h5     (run it in the repository, it imports ../cluster/span_report.py)
Same layout as make_h5.py of results/mg2d_2026-12-01, with one job (ZL2) for every reading and fw stade_Tz in place of stade_T. See round_2026-12-01/PROTOCOL.md section 8.
  /runtime/ZL2/<fw>/<size>/<program>/<events|wall|throughput>   /gpu_timeline/ZL2/...   /memory/stade_Tz/...   /memory/jax_J32/...   /meta
STADE memory: the primal live peak comes from config Tz (its primal code is the code of T). The adjoint live peak comes from config Tz.
JAX memory: peak_mb and driver_peak_mb come from ZL2. footprint_mb needs the compile analysis of the phase diag_*, which ZL2 did not run. It comes from MG1 (same JAX program, same inputs, same JAX version, checked)."""
import json, os, sys, h5py
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(H, "..", "cluster"))
import span_report as SR
ZL2, MG1, OUT = sys.argv[1:4]; CFG = "Tz"
MB = 1e6; SZ = ["bench_n511", "bench_n1023", "bench_n2047"]
SF = f"stade_{CFG}"
f = h5py.File(OUT, "w")
def put(path, d, n=None):
    g = f.require_group(path)
    for k, v in d.items(): g[k] = float(v)
    if n is not None: g.attrs["n"] = int(n)
STAT = ("median", "q1", "q3", "min", "max")
for job in ("ZL2",):
    for r in json.load(open(ZL2))["runs"]:
        x = r["result"] or {}; fw = SF if r["fw"] == "stade" else "jax_J32"
        if r["phase"] == "time":
            if r["fw"] == "stade":
                if r["config"] != CFG: continue
                for q in x["results"]:
                    if q["size"] not in SZ: continue
                    for prog in ("primal", "adjoint"):
                        for rd, key in (("events", prog), ("wall", prog + "_wall")):
                            put(f"runtime/{job}/{fw}/{q['size']}/{prog}/{rd}", {k: q[key][k] for k in STAT}, q[key]["n"])
            elif r["size"] in SZ:
                for prog in ("primal", "adjoint"): put(f"runtime/{job}/{fw}/{r['size']}/{prog}/wall", {k: x[prog][k] for k in STAT}, x[prog]["n"])
        elif r["phase"].startswith("thr_") and job == "ZL2":
            prog = r["phase"][4:]; q = [u for u in (x.get("results") or [x]) if u.get("throughput")][0]
            put(f"runtime/{job}/{fw}/{r['size']}/{prog}/throughput", {k: q["throughput"][k] for k in STAT}, q["throughput"]["n"])
            f[f"runtime/{job}/{fw}/{r['size']}/{prog}/throughput"].attrs["calls_per_repetition"] = int(q["calls_per_repetition"])
        elif r["phase"].startswith("prof_") and job == "ZL2":
            prog = "primal" if "primal" in r["phase"] else "adjoint"; a = SR.analyse(x["trace_csv"])
            g = f.require_group(f"gpu_timeline/{job}/{fw}/{r['size']}/{prog}")
            g["span_s"] = a["span_s"]; g["busy_s"] = a["busy_s"]; g["span_median_s"] = a["span_median_s"]; g["busy_median_s"] = a["busy_median_s"]
            g["operations_per_call"] = a["operations_per_call"]; g["trace_csv"] = x["trace_csv"]
            g.attrs["capture"] = str(x.get("capture")); g.attrs["sm_clock_busy_median_mhz"] = str((r.get("gpu") or {}).get("sm_clock_busy_median"))
# memory, job ZL2. The launcher of the generated code allocates no array (the assert below), so the live peak is the sum of the live arrays after the setup. Both phases run config Tz.
for r in json.load(open(ZL2))["runs"]:
    res = r["result"]
    if r["fw"] == "stade" and r["phase"] in ("mem_primal", "mem_adjoint") and r["config"] == CFG:
        prog = r["phase"][4:]
        for x in res["results"]:
            if x["size"] not in SZ: continue
            assert x[f"alloc_{prog}_call_mb"] == 0.0, "the launcher allocates"
            g = f"memory/{SF}/{x['size']}/{prog}"
            put(g, {"live_peak_mb": x[f"peak_exact_{prog}_mb"], "sum_of_allocations_mb": x[f"peak_exact_{prog}_mb"], "driver_peak_mb": x[f"mem_peak_{prog}_mb"], "inputs_mb": x["mem_inputs_mb"]})
            if prog == "adjoint": put(g, {"live_setup_mb": x["live_setup_mb"]})
    if r["fw"] == "jax" and r["size"] in SZ and r["phase"] != "time":
        prog = r["phase"].split("_")[1]; g = f"memory/jax_J32/{r['size']}/{prog}"
        if r["phase"].startswith("mem_"): put(g, {"peak_mb": res["peak_mb"], "driver_peak_mb": res[f"mem_peak_{prog}_mb"], "unread_mb": res["unread_mb"]})
for r in json.load(open(MG1))["runs"]:
    if r["fw"] == "jax" and r["size"] in SZ and r["phase"].startswith("diag_"):
        res = r["result"]; prog = r["phase"].split("_")[1]; an = res["analysis"]; r0 = res["mem_stage"]["inputs"]["peak_bytes_in_use"]
        put(f"memory/jax_J32/{r['size']}/{prog}", {"footprint_mb": (r0 + an["output_size_in_bytes"] + an["temp_size_in_bytes"]) / MB})
m = f.require_group("meta")
for k, v in dict(
    device="Tesla V100-PCIE-16GB (node krakengpu1, one job at a time)", precision="Float32 (STADE and JAX)",
    stade_fw=SF, runtime_job="ZL2", memory_fw=SF,
    stade_commit="c224326 (kit of 2026-12-07). Generated code: STADE v0.8.13, config T, after tools/patch_zero_last.py",
    stade_config=f"T with store move (config Tz): keep_push_pop=false, fuse_ii_loops=true, primal_outputs=false, fresh_gradient=true, Float32 (batched cuBLAS and keep-forward do not apply: the kernel has no matrix product)",
    stade_runtime="Julia 1.11.9, CUDA.jl 6.3.1, driver 12.4.0", jax_runtime="JAX 0.12.0, jaxlib 0.12.0, Python 3.12.7, NumPy 2.5.4, driver 550.90.12, jax_enable_x64 off",
    jobs="ZL2 (time, nsys profile, throughput and memory of STADE T with the store move and of JAX; the JAX footprint is from job MG1 of 2026-12-01, phase diag)", date="2026-12-07",
    kernel="mg2d_poisson: geometric multigrid, 2D Poisson, 8 grids, 3 V(2,3) cycles, 16 relaxation pairs on the coarsest grid, sizes 511, 1023, 2047 interior points per direction",
    events="STADE: CUDA events around one call", wall="host clock around one call, with a device synchronization (JAX: block_until_ready)",
    throughput="time of one call, from 30 calls one after the other with one synchronization at the end; no reset between the calls",
    span_s="nsys: last end minus first start of the operations of one call (3 calls per run, 30 warm-up calls before the range)",
    busy_s="nsys: length of the union of the operation intervals of one call",
    live_peak_mb="STADE: live bytes of the setup (inputs, gradient buffers, stacks) plus the largest number of bytes of temporary arrays that one call holds; the call allocates none",
    sum_of_allocations_mb="STADE: live setup plus the sum of all allocations of one call; the same number as live_peak_mb here",
    footprint_mb="JAX: peak of the process before the first call, plus output bytes and temporary bytes of the compiled program (memory_analysis)",
    peak_mb="JAX: peak_bytes_in_use after 3 calls; includes scratch memory of the compile").items():
    m.attrs[k] = v
f.close(); print("wrote", OUT)
