#!/usr/bin/env python3
"""Tables of NOTE.md from the three job results in this folder. Usage: python3 report.py"""
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
FILES = ["MPSD_job2141144.json", "MPSD2_job2141223.json", "MPSD4_job2141265.json"]
SIZES = ["bench_1e5", "bench_1e6"]
R = {}      # (fw, config, size, phase) -> list of (file, result)
for name in FILES:
    with open(os.path.join(HERE, name)) as f:
        job = json.load(f)
    job = job.get("result", job)
    for run in job["runs"]:
        q = run.get("result")
        if run["status"] or run["exit"] != 0 or not q or q.get("ok") is False:
            continue
        # another user's process (12 GB) computed on the GPU during some runs: a STADE time run with this memory reading is not valid
        if run["fw"] == "stade" and run["phase"] == "time" and run["gpu"]["mem_used_max_mib"] > 12000:
            print(f"excluded (other process on the GPU): {name} stade {run['config']} time")
            continue
        R.setdefault((run["fw"], run["config"], run["size"], run["phase"]), []).append((name, q))


def mean(v):
    return sum(v) / len(v)


def num(v, nd=0):
    return "-" if v is None else f"{v:.{nd}f}"


def jax_mem(cfg, size, prog):
    """peak with default autotuning, resident footprint, peak with autotune off (MB)"""
    m, d, d0 = (R.get(("jax", c, size, p)) for c, p in ((cfg, "mem_" + prog), (cfg, "diag_" + prog), (cfg + "a0", "diag_" + prog)))
    peak = m[0][1]["peak_mb"] if m else None
    foot = None
    if d:
        q = d[0][1]
        a = q["analysis"]
        foot = (q["mem_stage"]["inputs"]["peak_bytes_in_use"] + a["output_size_in_bytes"] + a["temp_size_in_bytes"]) / 1e6
    off = d0[0][1]["mem_stage"]["after_3_calls"]["peak_bytes_in_use"] / 1e6 if d0 else None
    return peak, foot, off


print("\nJAX time (mean of two runs, ms) and first call (s)")
print("| size | config | primal | adjoint | first primal call | first adjoint call |")
for size in SIZES:
    for cfg in ["J", "Js", "Jd", "Jb"]:
        v = [q for _, q in R[("jax", cfg, size, "time")]]
        print(f"| {size} | {cfg} | {num(mean([q['primal']['median'] for q in v]) * 1e3, 3)} | {num(mean([q['adjoint']['median'] for q in v]) * 1e3, 3)} | "
              f"{num(mean([q['primal']['first_call_s'] for q in v]), 1)} | {num(mean([q['adjoint']['first_call_s'] for q in v]), 1)} |")

print("\nJAX memory (MB): peak / footprint / peak with autotune off")
for size in SIZES:
    for cfg in ["J", "Js", "Jd", "Jb"]:
        for prog in ["primal", "adjoint"]:
            print(f"| {size} | {cfg} | {prog} | " + " | ".join(num(v) for v in jax_mem(cfg, size, prog)) + " |")

print("\nSTADE (host clock with device synchronization, ms; exact peak, MB)")
for (fw, cfg, _, phase), v in sorted(R.items()):
    if fw != "stade":
        continue
    for name, q in v:
        for y in q["results"]:
            if y["size"] == "tiny":
                continue
            if phase == "time":
                print(f"| {name} | {cfg} | {y['size']} | primal {y['primal_wall']['median'] * 1e3:.3f} | adjoint {y['adjoint_wall']['median'] * 1e3:.3f} |")
            elif phase == "mem_adjoint":
                print(f"| {name} | {cfg} | {y['size']} | adjoint memory {y['peak_exact_adjoint_mb']:.1f} (allocated in the call {y['alloc_adjoint_call_mb']:.1f}) |")
            else:
                print(f"| {name} | {cfg} | {y['size']} | primal memory {y['peak_exact_primal_mb']:.1f} |")

# the four JAX forms must give the same gradient
for size in SIZES:
    g = [q["grad_norm"] for cfg in ["J", "Js", "Jd", "Jb"] for _, q in R[("jax", cfg, size, "time")]]
    worst = max(abs(x[k] - g[0][k]) / abs(g[0][k]) for x in g for k in g[0])
    print(f"\n{size}: largest relative difference of a gradient norm between the JAX forms: {worst:.1e}")
