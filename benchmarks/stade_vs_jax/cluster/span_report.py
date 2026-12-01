#!/usr/bin/env python3
"""GPU span and GPU busy time of each call, from the nsys launch trace of the profile phases of one job result.
Usage: python3 span_report.py RESULT.json [RESULT.json ...] [--out FILE.json]
A profile run records 3 calls (cuProfilerStart ... cuProfilerStop). Between two calls the host waits for the device. The range holds nothing else
(STADE: use the phases prof_primal_nr and prof_adjoint_nr, which do not reset the inputs inside the range. JAX: prof_primal and prof_adjoint).
The trace (`trace_csv` of the result, one row for each kernel, copy and set operation, with start and duration in ns) is split into 3 calls of equal row count.
Checks (the script stops on a failure, it never guesses):
  1. the row count is a multiple of 3 and below the limit of rows that prof_pack.jl keeps (3000)
  2. the 3 groups hold the same operations (same multiset of names)
  3. the groups do not overlap in time (the end of one is before the start of the next)
Per call: span = last end - first start. busy = length of the union of the intervals (concurrent kernels count once). Both in seconds.
The result of one run is the median over its 3 calls."""
import csv, io, json, statistics, sys

LIMIT = 3000


def parse_trace(txt):
    """Rows (start_ns, duration_ns, name) of a trace_csv text, sorted by start."""
    r = list(csv.reader(io.StringIO(txt)))
    if not r: raise ValueError("empty trace")
    h = r[0]; i0, i1, i2 = h.index("Start (ns)"), h.index("Duration (ns)"), h.index("Name")
    rows = [(float(x[i0]), float(x[i1]), x[i2]) for x in r[1:] if len(x) > i2 and x[i0].replace(".", "").isdigit()]
    return sorted(rows)


def split_calls(rows, ncalls=3, limit=LIMIT):
    n = len(rows)
    if n == 0: raise ValueError("no operation in the trace")
    if n + 1 >= limit: raise ValueError(f"the trace has {n} rows, the packer keeps at most {limit - 1}: it may be cut")
    if n % ncalls: raise ValueError(f"{n} rows cannot be split into {ncalls} equal calls")
    k = n // ncalls; groups = [rows[i * k:(i + 1) * k] for i in range(ncalls)]
    ref = sorted(g[2] for g in groups[0])
    for i, g in enumerate(groups[1:], 1):
        if sorted(x[2] for x in g) != ref: raise ValueError(f"call {i + 1} holds other operations than call 1")
    for a, b in zip(groups, groups[1:]):
        if max(s + d for s, d, _ in a) > min(s for s, _, _ in b): raise ValueError("two calls overlap in time")
    return groups


def span_busy(group):
    t0 = min(s for s, _, _ in group); t1 = max(s + d for s, d, _ in group)
    busy = 0.0; cur0 = cur1 = None
    for s, d, _ in sorted(group):
        if cur1 is None or s > cur1:
            if cur1 is not None: busy += cur1 - cur0
            cur0, cur1 = s, s + d
        else: cur1 = max(cur1, s + d)
    busy += cur1 - cur0
    return (t1 - t0) * 1e-9, busy * 1e-9


def analyse(trace_csv):
    groups = split_calls(parse_trace(trace_csv))
    sb = [span_busy(g) for g in groups]
    return {"operations_per_call": len(groups[0]), "span_s": [x[0] for x in sb], "busy_s": [x[1] for x in sb],
            "span_median_s": statistics.median(x[0] for x in sb), "busy_median_s": statistics.median(x[1] for x in sb)}


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]; out = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else None
    if out: args.remove(out)
    res = {}
    for p in args:
        for r in json.loads(open(p).read().strip().splitlines()[-1])["runs"]:
            if not r["phase"].startswith("prof_") or r["phase"].startswith("ncu") or not r.get("result") or not r["result"].get("trace_csv"): continue
            prog = "primal" if "primal" in r["phase"] else "adjoint"
            key = f"{r['fw']}/{r['config']}/{r['kernel']}/{r['size']}/{prog}"
            try:
                res[key] = analyse(r["result"]["trace_csv"]); res[key]["capture"] = r["result"].get("capture")
            except ValueError as e:
                res[key] = {"error": str(e)}
    for k, v in sorted(res.items()):
        print(k, v.get("error") or f"ops/call={v['operations_per_call']} span={v['span_median_s'] * 1e3:.4f} ms busy={v['busy_median_s'] * 1e3:.4f} ms capture={v['capture']}")
    if out: json.dump(res, open(out, "w"), indent=1)
    return 1 if any("error" in v for v in res.values()) else 0


if __name__ == "__main__":
    sys.exit(main())
