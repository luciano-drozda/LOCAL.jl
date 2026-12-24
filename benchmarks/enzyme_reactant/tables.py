#!/usr/bin/env python3
"""Prints the tables of README.md from the result files in results/. Run: python3 tables.py"""
import json, os
from collections import defaultdict
here = os.path.dirname(os.path.abspath(__file__))
FILES = ["LOOP_V100.json", "DENSE_V100.json", "EDENSE_V100.json", "DIAG_V100.json", "UNR_V100.json", "SF_V100.json", "SF3_V100.json"]
# the file that gives the numbers of one (kernel, size, variant); later files only add variants that are missing
runs = defaultdict(list)
for name in FILES:
    path = os.path.join(here, "results", name)
    if not os.path.isfile(path):
        continue
    d = json.load(open(path)); d = d.get("output", d)
    new = defaultdict(list)
    for r in d["runs"]:
        v = r["variant"]
        new[(r["kernel"], r["size"], v)].append(r)
    for k, rs in new.items():
        if k not in runs:
            runs[k] = rs

def times(k):
    return [r["result"]["time"]["median_ms"] for r in runs.get(k, []) if "time" in r.get("result", {})]

def field(k, name):
    return [r["result"][name] for r in runs.get(k, []) if name in r.get("result", {})]

def failure(k):
    for r in runs.get(k, []):
        e = r.get("result", {}).get("error") or r.get("error") or ""
        if "RESOURCE_EXHAUSTED" in e:
            return "out of memory"
        if "ILLEGAL_ADDRESS" in e:
            return "crash (1)"
        if e:
            return "failed"
    return "-"

def fmt(t):
    return "%.3g ms" % t if t < 1000 else "%.3g s" % (t / 1000)

def cell(k):
    t = times(k)
    return fmt(sum(t) / len(t)) if t else failure(k)

ITEMS = [("mpnn_gather", "bench_1e5", "1e5 nodes"), ("mpnn_gather", "bench_1e6", "1e6 nodes"),
         ("mg2d_poisson", "bench_n511", "n = 511"), ("mg2d_poisson", "bench_n1023", "n = 1023"), ("mg2d_poisson", "bench_n2047", "n = 2047"),
         ("mlp3", "bench_3M", "3M"), ("mlp3", "bench_13M", "13M"), ("mlp3", "bench_79M", "79M"),
         ("transformer_block", "bench_d512_T512", "d = 512"), ("transformer_block", "bench_d1024_T1024", "d = 1024"), ("transformer_block", "bench_d2048_T1024", "d = 2048")]
COLS = ["STADE_C", "STADE_A", "Enzyme", "Enzyme_storefree", "Reactant"]

def table(head, rows):
    print("| " + " | ".join(head) + " |")
    print("|" + "---|" * len(head))
    for r in rows:
        print("| " + " | ".join(r) + " |")
    print()

print("## Gradient time")
table(["Kernel", "Size", "STADE C", "STADE A", "Enzyme direct", "Enzyme store-free", "Reactant"],
      [[k, lab] + [cell((k, s, v)) for v in COLS] for k, s, lab in ITEMS])
print("## Ratio to the faster STADE configuration")
rows = []
for k, s, lab in ITEMS:
    base = min(sum(times((k, s, v))) / len(times((k, s, v))) for v in ("STADE_C", "STADE_A") if times((k, s, v)))
    r = [k, lab]
    for v in ("Enzyme", "Enzyme_storefree", "Reactant"):
        t = times((k, s, v))
        r.append("%.3g" % (sum(t) / len(t) / base) if t else failure((k, s, v)))
    rows.append(r)
table(["Kernel", "Size", "Enzyme direct", "Enzyme store-free", "Reactant"], rows)
print("## Time before the first result (first call; for Reactant, compile and first call)")
rows = []
for k, s, lab in ITEMS:
    r = [k, lab]
    for v in ("STADE_C", "Enzyme", "Enzyme_storefree", "Reactant"):
        first = field((k, s, v), "first_call_s"); comp = field((k, s, v), "compile_s")
        r.append("%.0f s" % (first[0] + (comp[0] if comp else 0)) if first else failure((k, s, v)))
    rows.append(r)
table(["Kernel", "Size", "STADE C", "Enzyme direct", "Enzyme store-free", "Reactant"], rows)
print("## GPU memory (MB)")
rows = []
for k, s, lab in ITEMS:
    r = [k, lab]
    for v in ("STADE_C", "STADE_A", "Enzyme", "Enzyme_storefree", "Reactant"):
        m = field((k, s, v), "mem")
        r.append("%.0f" % m[0].get("driver_used_mb", m[0].get("peak_mb")) if m else failure((k, s, v)))
    rows.append(r)
table(["Kernel", "Size", "STADE C", "STADE A", "Enzyme direct", "Enzyme store-free", "Reactant (XLA peak)"], rows)
print("## Largest gradient difference from STADE C, over all runs")
worst = defaultdict(float)
for name in FILES:
    path = os.path.join(here, "results", name)
    if not os.path.isfile(path):
        continue
    d = json.load(open(path)); d = d.get("output", d)
    for r in d["runs"]:
        if "max_rel_err_vs_stade" in r.get("result", {}):
            worst[r["variant"]] = max(worst[r["variant"]], r["result"]["max_rel_err_vs_stade"])
table(["Variant", "Difference"], [[v, "%.1e" % worst[v]] for v in sorted(worst)])
print("## STADE C: primal time, gradient/primal ratio, central difference")
rows = []
for k, s, lab in ITEMS:
    p = [x["median_ms"] for x in field((k, s, "STADE_C"), "primal_time")]
    fd = field((k, s, "STADE_C"), "central_difference_rel_err")
    if p and times((k, s, "STADE_C")):
        pm = sum(p) / len(p)
        a = times((k, s, "STADE_A"))
        rows.append([k, lab, fmt(pm), "%.1f" % (sum(times((k, s, "STADE_C"))) / len(times((k, s, "STADE_C"))) / pm),
                     "%.1f" % (sum(a) / len(a) / pm) if a else "-", "%.1e" % max(fd) if fd else "-"])
table(["Kernel", "Size", "Primal", "C / primal", "A / primal", "Central difference"], rows)
print("## Spread: largest (q3 - q1) / median and largest difference between the two rounds")
rows = []
for v in COLS:
    iqr, diff = [], []
    for k, s, lab in ITEMS:
        rs = [r["result"]["time"] for r in runs.get((k, s, v), []) if "time" in r.get("result", {})]
        iqr += [(x["q3_ms"] - x["q1_ms"]) / x["median_ms"] for x in rs]
        if len(rs) == 2:
            diff.append(abs(rs[0]["median_ms"] - rs[1]["median_ms"]) / min(rs[0]["median_ms"], rs[1]["median_ms"]))
    rows.append([v, "%.1f %%" % (100 * max(iqr)) if iqr else "-", "%.1f %%" % (100 * max(diff)) if diff else "-"])
table(["Variant", "IQR", "Rounds"], rows)
print("## mpnn_gather: time of each step of the Enzyme ports, one call per step (ms)")
STEPS = ["projections", "messages", "adjoint of update", "adjoint of messages", "adjoint of projections"]
rows, seen = [], set()
for name in ("DIAG_V100.json", "UNR_V100.json", "SF_V100.json"):
    path = os.path.join(here, "results", name)
    if not os.path.isfile(path):
        continue
    d = json.load(open(path)); d = d.get("output", d)
    for k, s, lab in ITEMS[:2]:
        for v in ("Enzyme", "Enzyme_tuned", "Enzyme_unrolled", "Enzyme_storefree"):
            rs = [r["result"] for r in d["runs"] if (r["kernel"], r["size"], r["variant"]) == (k, s, v) and "per_loop_ms" in r.get("result", {})]
            if rs and (lab, v) not in seen:
                seen.add((lab, v))
                rows.append([lab, v] + ["%.3g" % (sum(x["ms"] for r in rs for x in r["per_loop_ms"] if x["loop"] == n) / len(rs)) for n in STEPS] +
                            [fmt(sum(r["time"]["median_ms"] for r in rs) / len(rs))])
table(["Size", "Port"] + STEPS + ["Gradient"], sorted(rows, key=lambda r: ITEMS[0][2] != r[0]))
print("## Processes that the job stopped at the time limit, in all result files")
rows = []
for name in FILES:
    path = os.path.join(here, "results", name)
    if not os.path.isfile(path):
        continue
    d = json.load(open(path)); d = d.get("output", d)
    for r in d["runs"]:
        if r.get("term_signal") in ("9", 9) or "killed" in str(r.get("error", "")):
            rows.append([name, r["kernel"], r["size"], r["variant"], str(r["round"])])
table(["Result file", "Kernel", "Size", "Variant", "Round"], rows)
