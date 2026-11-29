"""Compares the configs of a tile or keep-forward job (config C is the reference).
Usage: python3 tile_report.py RESULT.json [OUT.md]
For every kernel and size: the median primal and adjoint time of each config in ms, the ratio to config C, and the largest relative
difference of the three gradient checksums (sum, sum of absolute values, sum of squares) against config C."""
import json, sys
j = json.load(open(sys.argv[1])); runs = [r for r in j["runs"] if isinstance(r.get("result"), dict)]
tab = {}
for r in runs:
    for x in r["result"].get("results", []):
        if x.get("size") == "tiny" or "primal" not in x: continue
        tab.setdefault((r["kernel"], x["size"]), {})[r["config"]] = x
def rel(a, b):
    try: return max(abs(float(a[k]) - float(b[k])) / max(abs(float(b[k])), 1e-300) for k in ("grad_sum_str", "grad_abs_str", "grad_sq_str"))
    except Exception: return float("nan")
out = ["| kernel | size | config | primal ms | x C | adjoint ms | x C | checksum rel. diff to C | grad_relerr |", "|---|---|---|---:|---:|---:|---:|---:|---:|"]
for (k, s), d in sorted(tab.items()):
    c = d.get("C")
    for cfg in sorted(d, key=lambda z: (z != "C", z)):
        x = d[cfg]; p = x["primal"]["median"] * 1e3; a = x["adjoint"]["median"] * 1e3
        pc = c["primal"]["median"] * 1e3 if c else float("nan"); ac = c["adjoint"]["median"] * 1e3 if c else float("nan")
        out.append(f'| {k} | {s} | {cfg} | {p:.3f} | {p / pc:.3f} | {a:.3f} | {a / ac:.3f} | {rel(x, c) if c and cfg != "C" else 0:.1e} | {x.get("grad_relerr")} |')
txt = "\n".join(out); print(txt)
if len(sys.argv) > 2: open(sys.argv[2], "w").write(txt + "\n")
