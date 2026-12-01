#!/usr/bin/env python3
"""Test of cluster/span_report.py on made-up traces (no GPU). Sabotage: a copy of the script without a check must make the matching case fail."""
import importlib.util, os, re, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__)); SRC = os.path.join(HERE, "..", "cluster", "span_report.py")
H = "Start (ns),Duration (ns),GrdX,Name\n"
def trace(calls):   # calls: list of lists of (start, dur, name)
    return H + "".join(f'{s},{d},1,"{n}"\n' for c in calls for s, d, n in c)
def call(t0, ops): return [(t0 + o, d, n) for o, d, n in ops]
OPS = [(0, 1000, "k1"), (1500, 2000, "k2"), (4000, 500, "[CUDA memset]"), (4200, 1000, "k3")]   # k3 overlaps the memset
good = trace([call(0, OPS), call(100000, OPS), call(200000, OPS)])
def load(path):
    spec = importlib.util.spec_from_file_location("sr", path); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
def cases(m):
    out = {}
    r = m.analyse(good)
    # span = 5200 ns, busy = union: [0,1000] + [1500,3500] + [4000,5200] = 4200 ns
    out["values"] = abs(r["span_median_s"] - 5200e-9) < 1e-15 and abs(r["busy_median_s"] - 4200e-9) < 1e-15 and r["operations_per_call"] == 4
    def fails(txt):
        try: m.analyse(txt); return False
        except ValueError: return True
    # nine operations of three equal calls and one more row at the end: only the count check can catch this one
    out["count not multiple of 3"] = fails(trace([call(0, OPS[:3]), call(100000, OPS[:3]), call(200000, OPS[:3]), [(300000, 10, "k1")]]))
    out["other operations in a call"] = fails(trace([call(0, OPS), call(100000, OPS), call(200000, OPS[:3] + [(4200, 1000, "k9")])]))
    # a long kernel of call 1 runs over the start of call 2; the groups hold the same operations, so only the overlap check can catch this one
    LONG = [(0, 100000, "long"), (10, 10, "short")]
    out["calls overlap"] = fails(trace([call(0, LONG), call(50, LONG), call(100, LONG)]))
    out["empty"] = fails(H)
    out["cut by the packer"] = fails(trace([call(0, OPS * 1000)] * 3)) if False else fails(H + "".join(f'{i * 10},5,1,"k"\n' for i in range(3000)))
    return out
ok = True
res = cases(load(SRC))
for k, v in res.items(): print(("ok  " if v else "BAD ") + k); ok &= v
# sabotage: remove each check in turn from a copy; the case of that check must fail
src = open(SRC).read()
SAB = {"count not multiple of 3": ('    if n % ncalls: raise ValueError(f"{n} rows cannot be split into {ncalls} equal calls")\n', ""),
       "other operations in a call": ('        if sorted(x[2] for x in g) != ref: raise ValueError(f"call {i + 1} holds other operations than call 1")\n', "        pass\n"),
       "calls overlap": ('        if max(s + d for s, d, _ in a) > min(s for s, _, _ in b): raise ValueError("two calls overlap in time")\n', "        pass\n"),
       "cut by the packer": ('    if n + 1 >= limit: raise ValueError(f"the trace has {n} rows, the packer keeps at most {limit - 1}: it may be cut")\n', "")}
for k, (a, b) in SAB.items():
    assert src.count(a) == 1, k
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "span_report.py"); open(p, "w").write(src.replace(a, b))
        try: c = cases(load(p))
        except Exception as e: c = {k: False}   # a crash instead of a clean ValueError also counts as caught
    caught = not c.get(k, False)
    print(("ok  " if caught else "BAD ") + f"sabotage '{k}' is caught"); ok &= caught
sys.exit(0 if ok else 1)
