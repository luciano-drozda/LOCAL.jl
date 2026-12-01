"""Builds transformer_f32_measurements.h5 from the result files of the jobs F32B1 (time) and F32M1 (memory) of this folder.
Usage: python3 make_h5.py OUT.h5
Layout (units: seconds for time, megabytes of 1e6 bytes for memory):
  /time/<framework>/<size>/<program>/<timer>/{median,q1,q3,min,max}  and attribute n.   framework: stade_Y, jax_J32.  program: primal, adjoint.
       timer: events (STADE only, CUDA events), wall (host clock with device synchronization; the only JAX timer).
  /memory/stade_Y/<size>/<program>/{live_peak_mb, sum_of_allocations_mb, live_setup_mb, driver_peak_mb, inputs_mb}
  /memory/jax_J32/<size>/<program>/{footprint_mb, peak_mb, driver_peak_mb, unread_mb}
  /meta  attributes: device, precision, versions, jobs, dates, definitions."""
import json, os, sys, h5py
H = os.path.dirname(os.path.abspath(__file__)); MB = 1e6
B = json.load(open(f"{H}/F32B1_result.json")); M = json.load(open(f"{H}/F32M1_result.json"))
SZ = ["bench_d512_T512", "bench_d1024_T1024", "bench_d2048_T1024"]
f = h5py.File(sys.argv[1], "w")
def put(path, d, n=None):
    g = f.require_group(path)
    for k, v in d.items(): g[k] = float(v)
    if n is not None: g.attrs["n"] = int(n)
for r in B["runs"]:
    res = r["result"]
    if r["fw"] == "stade" and r["config"] == "Y" and r["phase"] == "time":
        for x in res["results"]:
            if x["size"] not in SZ: continue
            for prog in ("primal", "adjoint"):
                for timer, key in (("events", prog), ("wall", prog + "_wall")):
                    s = x[key]; put(f"time/stade_Y/{x['size']}/{prog}/{timer}", {k: s[k] for k in ("median", "q1", "q3", "min", "max")}, s["n"])
    if r["fw"] == "jax" and r["phase"] == "time" and r["size"] in SZ:
        for prog in ("primal", "adjoint"):
            s = res[prog]; put(f"time/jax_J32/{r['size']}/{prog}/wall", {k: s[k] for k in ("median", "q1", "q3", "min", "max")}, s["n"])
foot = {}
for r in M["runs"]:
    res = r["result"]
    if r["fw"] == "stade" and r["config"] in ("Y", "K") and r["phase"] in ("mem_primal", "mem_adjoint"):
        prog = r["phase"][4:]
        for x in res["results"]:
            if x["size"] not in SZ: continue
            g = f"memory/stade_Y/{x['size']}/{prog}"
            if r["config"] == "Y":
                put(g, {"sum_of_allocations_mb": x[f"peak_exact_{prog}_mb"], "driver_peak_mb": x[f"mem_peak_{prog}_mb"], "inputs_mb": x["mem_inputs_mb"]})
                if prog == "adjoint": put(g, {"live_setup_mb": x["live_setup_mb"]})
            else:
                put(g, {"live_peak_mb": x[f"peak_live_{prog}_mb"]})
    if r["fw"] == "jax" and r["size"] in SZ:
        prog = r["phase"].split("_")[1]; g = f"memory/jax_J32/{r['size']}/{prog}"
        if r["phase"].startswith("mem_"):
            put(g, {"peak_mb": res["peak_mb"], "driver_peak_mb": res[f"mem_peak_{prog}_mb"], "unread_mb": res["unread_mb"]})
        else:
            an = res["analysis"]; r0 = res["mem_stage"]["inputs"]["peak_bytes_in_use"]
            put(g, {"footprint_mb": (r0 + an["output_size_in_bytes"] + an["temp_size_in_bytes"]) / MB})
m = f.require_group("meta")
for k, v in dict(
    device="Tesla V100-PCIE-16GB (node krakengpu1, one job at a time)", precision="Float32 (STADE and JAX)",
    stade_commit="e5a7cb262c2a26a71f996b2ec6f5c0140e229b65 (v0.8.13, clean tree)", stade_config="Y: keep_push_pop=false, fuse_ii_loops=true, primal_outputs=false, fresh_gradient=true, keep-forward, batched cuBLAS, Float32",
    stade_runtime="Julia 1.11.9, CUDA.jl 6.3.1, driver 12.4.0", jax_runtime="JAX 0.12.0, jaxlib 0.12.0, Python 3.12.7, NumPy 2.5.4, driver 550.90.12, jax_enable_x64 off",
    jobs="F32B1 (Slurm 2106110, time), F32M1 (Slurm 2106315, memory)", date="2026-12-01",
    kernel="transformer_block, batch size 1, no mask, sizes d (model width) x T (sequence length)",
    live_peak_mb="STADE: live bytes of the setup plus the largest number of bytes of temporary arrays that one call holds at one time (frees subtracted)",
    sum_of_allocations_mb="STADE: live setup plus the sum of all allocations of one call (frees not subtracted); an upper bound",
    footprint_mb="JAX: peak of the process before the first call, plus output bytes and temporary bytes of the compiled program (memory_analysis)",
    peak_mb="JAX: peak_bytes_in_use after 3 calls, default autotuning; includes scratch memory of the compile", ).items():
    m.attrs[k] = v
f.close(); print("wrote", sys.argv[1])
