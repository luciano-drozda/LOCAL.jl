"""Tables of the solver test of the zero store (patch_zero_last.py).
Usage: python3 report_zero_last.py RESULT.json [pairs]   pairs default: Tz:T,Lz:L (patched:control)
Prints, for each size, the adjoint time of every run, the median of the run medians, the gain of the patched copy, and whether the gradient matches."""
import json, statistics as st, sys, collections
j = json.load(open(sys.argv[1]))
pairs = [p.split(":") for p in (sys.argv[2] if len(sys.argv) > 2 else "Tz:T,Lz:L").split(",")]
D = collections.defaultdict(list)
for r in j["runs"]:
    if r["phase"] != "time" or not r.get("result"): continue
    for x in r["result"]["results"]:
        D[(r["config"], x["size"])].append(x)
order = ("tiny", "bench_n511", "bench_n1023", "bench_n2047")
sizes = sorted({s for _, s in D}, key=lambda s: order.index(s) if s in order else 9)
def ms(c, s, key="adjoint"): return [1e3 * x[key]["median"] for x in D[(c, s)]]
print("adjoint time per call, ms (run medians; median of runs)")
for s in sizes:
    for c in sorted({c for c, ss in D if ss == s}):
        v = ms(c, s); print("%-5s %-6s %s  -> %.3f" % (s, c, " ".join("%.3f" % x for x in v), st.median(v)))
print("\ngain of the patched copy (control median / patched median)")
for pc, cc in pairs:
    for s in sizes:
        if (pc, s) in D and (cc, s) in D:
            a, b = st.median(ms(cc, s)), st.median(ms(pc, s)); print("%s vs %s %-6s %.3f -> %.3f ms  x%.3f" % (pc, cc, s, a, b, a / b))
print("\ngradient: relative difference of sum(g^2) between runs. GPU atomics add in a changing order, so two runs of one script differ a little.")
def rel(a, b): a, b = float(a), float(b); return abs(a - b) / abs(b)
for pc, cc in pairs:
    for s in sizes:
        if (pc, s) in D and (cc, s) in D:
            C, P = D[(cc, s)], D[(pc, s)]
            cross = max(rel(x["grad_sq_str"], C[0]["grad_sq_str"]) for x in P)
            ctl = max(rel(x["grad_sq_str"], C[0]["grad_sq_str"]) for x in C[1:]) if len(C) > 1 else float("nan")
            print("%s vs %s %-11s control run to run %.1e   patched vs control %.1e   elements_changed %s / %s" % (pc, cc, s, ctl, cross, P[0]["elements_changed"], C[0]["elements_changed"]))
