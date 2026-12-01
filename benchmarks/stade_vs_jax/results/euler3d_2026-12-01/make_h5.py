"""Builds euler3d_f32_measurements.h5 from the result files of this folder (jobs EU3, EU2 and EU1).
Usage: python3 make_h5.py CONFIG OUT.h5     (run it in the repository, it imports ../../cluster/span_report.py)
       CONFIG is the STADE config of the figure (T).
Units: seconds for time, megabytes of 1e6 bytes for memory.
Layout:
  /runtime/<job>/<fw>/<size>/<program>/<reading>/{median,q1,q3,min,max}   attribute n
      job: EU3 (all readings, same GPU state: the figure) | EU2 (the same readings, sizes 128, 192, 256) | EU1 (events and wall only, sizes 128, 192, 256)
      fw: stade_T | jax_J32      program: primal | adjoint
      reading: events (STADE only: CUDA events) | wall (host clock with device synchronization) | throughput (30 calls one after the other, one synchronization)
  /gpu_timeline/<job>/<fw>/<size>/<program>/   from the nsys trace of 3 calls:  span_s[3], busy_s[3], span_median_s, busy_median_s, operations_per_call, trace_csv (text)
  /memory/stade_T/<size>/<program>/{live_peak_mb, sum_of_allocations_mb, driver_peak_mb, inputs_mb, [live_setup_mb: adjoint only]}
  /memory/jax_J32/<size>/<program>/{footprint_mb, peak_mb, driver_peak_mb, unread_mb}
  /meta  attributes"""
import json, os, sys, h5py
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(H, "..", "..", "cluster"))
import span_report as SR
CFG = sys.argv[1]; OUT = sys.argv[2]
MB = 1e6; SZ = ["bench_n128", "bench_n192", "bench_n224", "bench_n256"]
SF = f"stade_{CFG}"
f = h5py.File(OUT, "w")
def put(path, d, n=None):
    g = f.require_group(path)
    for k, v in d.items():
        if k in g: del g[k]
        g[k] = float(v)
    if n is not None: g.attrs["n"] = int(n)
STAT = ("median", "q1", "q3", "min", "max")
for job in ("EU3", "EU2", "EU1"):
    for r in json.load(open(f"{H}/{job}_result.json"))["runs"]:
        x = r["result"] or {}; fw = SF if r["fw"] == "stade" else "jax_J32"
        if r["phase"] == "time":
            if r["fw"] == "stade":
                if r["config"] != CFG: continue
                for q in x["results"]:
                    if q["size"] not in SZ: continue
                    for prog in ("primal", "adjoint"):
                        for rd, key in (("events", prog), ("wall", prog + "_wall")):
                            put(f"runtime/{job}/{fw}/{q['size']}/{prog}/{rd}", {k: q[key][k] for k in STAT}, q[key]["n"])
            elif r["size"] in SZ and x.get("ok", True):   # JAX runs out of memory in the time phase at n256: no entry
                for prog in ("primal", "adjoint"): put(f"runtime/{job}/{fw}/{r['size']}/{prog}/wall", {k: x[prog][k] for k in STAT}, x[prog]["n"])
        elif r["phase"].startswith("thr_") and job in ("EU3", "EU2"):
            prog = r["phase"][4:]; q = [u for u in (x.get("results") or [x]) if u.get("throughput")][0]
            put(f"runtime/{job}/{fw}/{r['size']}/{prog}/throughput", {k: q["throughput"][k] for k in STAT}, q["throughput"]["n"])
            f[f"runtime/{job}/{fw}/{r['size']}/{prog}/throughput"].attrs["calls_per_repetition"] = int(q["calls_per_repetition"])
        elif r["phase"].startswith("prof_") and job in ("EU3", "EU2"):
            prog = "primal" if "primal" in r["phase"] else "adjoint"; a = SR.analyse(x["trace_csv"])
            g = f.require_group(f"gpu_timeline/{job}/{fw}/{r['size']}/{prog}")
            g["span_s"] = a["span_s"]; g["busy_s"] = a["busy_s"]; g["span_median_s"] = a["span_median_s"]; g["busy_median_s"] = a["busy_median_s"]
            g["operations_per_call"] = a["operations_per_call"]; g["trace_csv"] = x["trace_csv"]
            g.attrs["capture"] = str(x.get("capture")); g.attrs["sm_clock_busy_median_mhz"] = str((r.get("gpu") or {}).get("sm_clock_busy_median"))
# memory, jobs EU1 (sizes 128, 192, 256) and EU3 (sizes 128, 192, 224; STADE also 256); a later job replaces an earlier one. The launcher of the generated code allocates no array (tools/alloc_scan.py), so the live peak is the sum of the live arrays after the setup.
# The primal code of config S and config T is the same, so the primal memory is from config S. The adjoint memory of S and T is the same (checked in the table of EU3.md).
for r in [q for jb in ("EU1", "EU3") for q in json.load(open(f"{H}/{jb}_result.json"))["runs"]]:
    res = r["result"]
    if r["fw"] == "stade" and r["phase"] in ("mem_primal", "mem_adjoint") and r["config"] == ("S" if r["phase"] == "mem_primal" else CFG):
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
        elif r["phase"].startswith("diag_"):
            an = res["analysis"]; r0 = res["mem_stage"]["inputs"]["peak_bytes_in_use"]
            put(g, {"footprint_mb": (r0 + an["output_size_in_bytes"] + an["temp_size_in_bytes"]) / MB})
m = f.require_group("meta")
for k, v in dict(
    device="Tesla V100-PCIE-16GB (node krakengpu1, one job at a time)", precision="Float32 (STADE and JAX)",
    stade_fw=SF, runtime_job="EU3", memory_fw=SF,
    stade_commit="0d7d5fa588ab9917dbe30d25b9b342d22b2578fb (kit v0.8.23; EU1 and EU2: d69c057), STADE v0.8.13 sources (e5a7cb2)",
    stade_config=f"{CFG}: keep_push_pop=false, fuse_ii_loops=true, primal_outputs=false, fresh_gradient=true, Float32 (batched cuBLAS and keep-forward do not apply: the kernel has no matrix product)",
    stade_runtime="Julia 1.11.9, CUDA.jl 6.3.1, driver 12.4.0", jax_runtime="JAX 0.12.0, jaxlib 0.12.0, Python 3.12.7, NumPy 2.5.4, driver 550.90.12, jax_enable_x64 off",
    jobs="EU3 (Slurm 2106707: time, nsys, throughput, memory; the figure), EU2 (Slurm 2106705: time, nsys, throughput), EU1 (Slurm 2106699: time and memory)", date="2026-12-01",
    kernel="euler3d_step: one time step of the 3D compressible Euler equations (MUSCL, minmod, Rusanov, periodic, 5 fields), sizes 128^3, 192^3, 256^3 cells",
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
