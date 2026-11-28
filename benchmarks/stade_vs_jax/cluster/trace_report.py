"""Report of the launch traces (nsys cuda_gpu_trace) of a profile job (Step 1 of PLAN_transformer_adjoint_unet2_primal.md).
Usage: python3 trace_report.py --results FILE --out OUTDIR
Reads the field result.trace_csv of every nsys run. Each run records 3 calls between cuProfilerStart and cuProfilerStop.
The rows are cut into 3 equal parts, one for each call (checked: the three parts must have the same sequence of kernel names). The report uses the
middle call. For each run it writes the launch list, the sum of the kernel durations, the span (first start to last end), the idle time (span minus sum)
and the time for each kernel family. For the transformer adjoint of STADE it maps the 21 large launches, in order, to the products of results/plan_2026-11-28/STEP0.md.
Writes OUTDIR/TRACE.md and OUTDIR/trace_rows.json."""
import argparse, csv, io, json, os, re, sys

# the products of the adjoint function of transformer_block at d1024_T1024, in launch order: label, GFLOP (STEP0.md)
T_PRODUCTS = [("F1 qkv", 6.44), ("F2 scores", 2.15), ("F3 att", 2.15), ("F4 wo", 2.15), ("F5 s=w1.xn2", 8.59), ("F6 w2", 8.59),
              ("A1 w2 dhmid", 8.59), ("A2 w2 dw2", 8.59), ("A3 s AGAIN", 8.59), ("A4 w1 dxn2", 8.59), ("A5 w1 dw1", 8.59), ("A6 wo datt", 2.15),
              ("A7 wo dwo", 2.15), ("A8 att-type AGAIN", 2.15), ("A9 17_t1", 2.15), ("A10 17_t2", 2.15), ("A11 scores-type AGAIN", 2.15),
              ("A12 19_t1", 2.15), ("A13 19_t2", 2.15), ("A14 qkv dxn1", 6.44), ("A15 qkv dwqkv", 6.44)]


def family(name):
    n = name
    if n.startswith("[CUDA"): return "memop"
    if "gpu_fill_kernel" in n[:60]: return "fill"
    if re.search(r"implicit_convolve|cudnn|conv", n, re.I) and "cuda_kernel_" not in n: return "conv"
    if re.search(r"volta_|sm70_|cutlass|cublas|gemm", n, re.I) and "cuda_kernel_" not in n: return "gemm"
    if "cuda_kernel_" in n:
        base = re.sub(r"\(.*", "", n)
        if re.search(r"_(n16|n32|m16|m32|g32)_t\d?_?$", base): return "twin_small"
        if re.search(r"_(f_t|t|t1|t2)_?$", base): return "twin_64"
        return "plain"
    return "other"


def parse(txt):
    rows = []
    for r in csv.DictReader(io.StringIO(txt or "")):
        try:
            rows.append(dict(start=float(r["Start (ns)"]), dur=float(r["Duration (ns)"]), name=r["Name"],
                             grid="x".join(r.get(k, "") for k in ("GrdX", "GrdY", "GrdZ")), block="x".join(r.get(k, "") for k in ("BlkX", "BlkY", "BlkZ")),
                             reg=r.get("Reg/Trd", ""), smem=r.get("DymSMem (MB)", "")))
        except (KeyError, ValueError): pass
    rows.sort(key=lambda r: r["start"])
    return rows


def middle_call(rows):
    n = len(rows)
    if n == 0 or n % 3: return None, f"{n} rows, not a multiple of 3"
    k = n // 3
    parts = [rows[i * k:(i + 1) * k] for i in range(3)]
    sig = [[r["name"] for r in p] for p in parts]
    same = sig[0] == sig[1] == sig[2]
    return parts[1], ("" if same else "the 3 calls have different kernel sequences (middle call used)")


def summarize(call):
    kern = [r for r in call if family(r["name"]) != "memop"]
    while kern and family(kern[0]["name"]) == "fill": kern = kern[1:]
    while kern and family(kern[-1]["name"]) == "fill": kern = kern[:-1]
    tot = sum(r["dur"] for r in kern)
    span = (max(r["start"] + r["dur"] for r in kern) - min(r["start"] for r in kern)) if kern else 0
    fam = {}
    for r in kern:
        f = family(r["name"]); a = fam.setdefault(f, [0, 0.0]); a[0] += 1; a[1] += r["dur"]
    return dict(n=len(kern), sum_ms=tot / 1e6, span_ms=span / 1e6, idle_ms=(span - tot) / 1e6, fam={k: (v[0], v[1] / 1e6) for k, v in fam.items()})


def short(n, w=64):
    n = re.sub(r"\(.*", "", n); n = n.replace("void ", "").replace("cuda_kernel_", "k:")
    return n if len(n) <= w else n[:w - 3] + "..."


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--results", nargs="+", required=True); ap.add_argument("--out", required=True); o = ap.parse_args()
    os.makedirs(o.out, exist_ok=True)
    runs = []
    for f in o.results:
        runs += json.load(open(f)).get("runs", [])
    md = ["# Launch traces (nsys cuda_gpu_trace)", "", "Middle call of 3. Times in ms per call unless marked. span and idle use the kernel rows only (the memory copies of the reset are left out). idle = span - sum of kernel durations.", ""]
    rows_out = []; summ = []
    for r in runs:
        x = r.get("result") or {}
        if not isinstance(x, dict) or not x.get("trace_csv"): continue
        rows = parse(x["trace_csv"]); call, warn = middle_call(rows)
        label = f'{r["fw"]} {r["config"]} {r["kernel"]} {r["size"]} {r["phase"]}'
        if call is None:
            md.append(f"## {label}\n\nNo usable trace: {warn}\n"); continue
        s = summarize(call); s["label"] = label; summ.append(s)
        rows_out.append(dict(label=label, summary=s, warn=warn, launches=call))
    md += ["## Summary", "", "| run | launches | kernel sum (ms) | span (ms) | idle (ms) | idle % of span | families (count: ms) |", "|---|---:|---:|---:|---:|---:|---|"]
    for s in summ:
        fams = ", ".join(f"{k} {v[0]}: {v[1]:.3f}" for k, v in sorted(s["fam"].items(), key=lambda kv: -kv[1][1]))
        md.append(f'| {s["label"]} | {s["n"]} | {s["sum_ms"]:.3f} | {s["span_ms"]:.3f} | {s["idle_ms"]:.3f} | {100 * s["idle_ms"] / s["span_ms"] if s["span_ms"] else 0:.1f} | {fams} |')
    md.append("")
    for ro in rows_out:
        md += [f'## {ro["label"]}', ""]
        if ro["warn"]: md += [f'Warning: {ro["warn"]}', ""]
        call = [r for r in ro["launches"] if family(r["name"]) != "memop"]
        while call and family(call[0]["name"]) == "fill": call = call[1:]
        t0 = call[0]["start"]
        large = [r for r in call if family(r["name"]) in ("gemm", "twin_64", "twin_small", "conv")] if "transformer_block" in ro["label"] and ro["label"].startswith("stade") else []
        label_of = {}
        prods = [p for p in T_PRODUCTS if not (ro["label"].startswith("stade A") and p[0].startswith("F6"))]   # config A does not compute the primal output w2
        if large and len(large) == len(prods):
            for r, (lab, gf) in zip(large, prods): label_of[id(r)] = (lab, gf)
        elif large:
            md += [f"Note: {len(large)} large launches, expected {len(prods)}: no product labels.", ""]
        md += ["| # | start (us) | dur (us) | family | grid | block | product | TFLOP/s | kernel |", "|---:|---:|---:|---|---|---|---|---:|---|"]
        for i, r in enumerate(call):
            lab, gf = label_of.get(id(r), ("", None))
            tf = f'{gf / (r["dur"] / 1e9) / 1e3:.2f}' if gf else ""
            md.append(f'| {i} | {(r["start"] - t0) / 1e3:.1f} | {r["dur"] / 1e3:.1f} | {family(r["name"])} | {r["grid"]} | {r["block"]} | {lab} | {tf} | {short(r["name"]).replace("|", "/")} |')
        md.append("")
    open(os.path.join(o.out, "TRACE.md"), "w").write("\n".join(md))
    json.dump(rows_out, open(os.path.join(o.out, "trace_rows.json"), "w"))
    print("wrote", os.path.join(o.out, "TRACE.md"), len(rows_out), "runs")


if __name__ == "__main__":
    main()
