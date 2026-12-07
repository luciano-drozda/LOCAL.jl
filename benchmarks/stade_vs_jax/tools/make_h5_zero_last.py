#!/usr/bin/env python3
"""Builds mg2d_f32_measurements_store_move.h5: the h5 file of the round of 2026-12-01 plus the job ZL1 (STADE T and T with the store move).
Usage: python3 make_h5_zero_last.py ATTACHED.h5 ZL1_result.json OUT.h5
Group /runtime/ZL1/<fw>/<size>/<program>/<reading>/{median,q1,q3,min,max,run_medians}, attribute n = 30 calls per run, 3 runs.
  fw: stade_T (control) | stade_Tz (T with the store move, tools/patch_zero_last.py)    reading: wall | events
  median = median of the 3 run medians. min and max = smallest and largest run median. q1 and q3 = quartiles of the run medians (3 values).
The groups /runtime/MG1, /runtime/MG2, /gpu_timeline and /memory are copies of the attached file. There is no memory number for stade_Tz (not measured)."""
import collections, json, statistics as st, sys
import h5py, numpy as np

src, res, out = sys.argv[1:4]
j = json.load(open(res))
D = collections.defaultdict(list)
for r in j["runs"]:
    if r["phase"] != "time" or not r.get("result"): continue
    for x in r["result"]["results"]: D[(r["config"], x["size"])].append(x)
SIZES = ("bench_n511", "bench_n1023", "bench_n2047")
KEY = {("primal", "wall"): "primal_wall", ("adjoint", "wall"): "adjoint_wall", ("primal", "events"): "primal", ("adjoint", "events"): "adjoint"}
with h5py.File(src, "r") as a, h5py.File(out, "w") as o:
    for k in a: a.copy(k, o)
    for k, v in a.attrs.items(): o.attrs[k] = v
    for k, v in a["meta"].attrs.items(): o["meta"].attrs[k] = v
    for cfg in ("T", "Tz"):
        for s in SIZES:
            runs = D[(cfg, s)]
            assert len(runs) == 3, (cfg, s, len(runs))
            for (prog, rd), key in KEY.items():
                m = np.array([x[key]["median"] for x in runs])
                g = o.create_group(f"runtime/ZL1/stade_{cfg}/{s}/{prog}/{rd}")
                g.attrs["n"] = 30
                for name, val in (("median", np.median(m)), ("q1", np.percentile(m, 25)), ("q3", np.percentile(m, 75)), ("min", m.min()), ("max", m.max())): g[name] = float(val)
                g["run_medians"] = m
            for x in runs:
                assert x["elements_changed"] == runs[0]["elements_changed"]
            o[f"runtime/ZL1/stade_{cfg}/{s}"].attrs["elements_changed"] = runs[0]["elements_changed"]
    mt = o["meta"]
    mt.attrs["store_move_job"] = "ZL1 (Slurm %s, node %s): 12 runs, T, Tz, L, Lz three times each, in that order. Tz = T after tools/patch_zero_last.py (59 stores moved)." % (j["slurm_job"], j["host"])
    mt.attrs["store_move_readings"] = "wall = host clock, median of 30 calls per run (field adjoint_wall, primal_wall). events = CUDA events (field adjoint, primal). Median of the 3 run medians."
    mt.attrs["store_move_memory"] = "Not measured for stade_Tz. The memory group holds the numbers of stade_T of the round of 2026-12-01."
print("wrote", out)
