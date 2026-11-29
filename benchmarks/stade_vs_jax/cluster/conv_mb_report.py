#!/usr/bin/env python3
"""Tables of the unet2 convolution micro-benchmark (work/convmb): forced twins, im2col + cuBLAS, Step 1 reference.
Usage: conv_mb_report.py RESULT.json [UNET2_LAYERS.md]"""
import json, re, sys

res = json.load(open(sys.argv[1]))
layers_md = sys.argv[2] if len(sys.argv) > 2 else "results/plan_2026-11-28/UNET2_LAYERS.md"

# Step 1 per-layer rows: {(c, layer): (chain kernel, stade_us, jax_us)} and the other kernels
step1, other = {}, {}
size = None
for line in open(layers_md):
    m = re.match(r"## bench_c(\d+)_n(\d+)", line)
    if m:
        size = int(m.group(1)); continue
    m = re.match(r"\| (\d+) [^|]*\| [\d.]+ \| (\w+) \| [^|]*\| \d+ \| ([\d.]+) \| [\d.]+ \| ([\d.]+) \|", line)
    if m and size:
        step1[(size, int(m.group(1)))] = (m.group(2), float(m.group(3)), float(m.group(4)))
    m = re.match(r"\| other kernels[^|]*\|[^|]*\|[^|]*\|[^|]*\|[^|]*\| ([\d.]+) \|[^|]*\| ([\d.]+) \|", line)
    if m and size:
        other[size] = (float(m.group(1)), float(m.group(2)))

def med(r, k):
    v = r["us"].get(k)
    return v["median"] if isinstance(v, dict) else None

rows = {}
for r in res:
    if "error" in r: continue
    rows[(r["c"], r["layer"])] = r

def chain_name(k):  # "m16_t" -> "twin_m16", "t" -> "twin_t"
    return "plain" if k == "plain" else "twin_" + (k[:-2] if k.endswith("_t") and k != "t" else "t")

out = []
out.append("## Gate: the forced chain twin against Step 1 (same kernel, same layer)\n")
out.append("| size | layer | chain kernel | Step 1 (us) | forced (us) | forced / Step 1 | forced, L2 flushed (us) | flushed / Step 1 |\n|---|---:|---|---:|---:|---:|---:|---:|")
for (c, L), r in sorted(rows.items()):
    s = step1.get((c, L))
    if not s: continue
    f = med(r, chain_name(s[0]))
    if f is None: continue
    cold = r.get("cold_us", {}).get(chain_name(s[0]))
    out.append(f"| c{c} | {L} | {s[0]} | {s[1]:.1f} | {f:.1f} | {f / s[1]:.2f} | " + (f"{cold:.1f} | {cold / s[1]:.2f} |" if cold else "- | - |"))

out.append("\n## Per layer (us, median of 5 rounds of 20 launches)\n")
out.append("| size | layer | GFLOP | Step 1 chain | JAX | best forced | best twin | gemm alone | unfold | im2col total | im2col / best forced | im2col / JAX |\n|---|---:|---:|---|---:|---:|---|---:|---:|---:|---:|---:|")
tot = {}
for (c, L), r in sorted(rows.items()):
    s = step1.get((c, L))
    forced = {k: med(r, k) for k in r["us"] if (k.startswith("twin_") or k == "plain") and med(r, k)}
    bk = min(forced, key=forced.get)
    gem = [med(r, k) for k in ("gemm_full", "gemm_chunks", "gemm_batched") if med(r, k)]
    gem = min(gem) if gem else None
    unf = med(r, "im2col_unfold2")
    tots = [med(r, k) for k in ("im2col_total", "im2col_total_batched") if med(r, k)]
    tt = min(tots) if tots else None
    t = tot.setdefault(c, dict(step1=0.0, jax=0.0, best=0.0, im=0.0, imbest=0.0, n=0, chainf=0.0, chainbest=0.0))
    if s:
        t["step1"] += s[1]; t["jax"] += s[2]
        cf = med(r, chain_name(s[0]))
        t["chainf"] += cf if cf else forced[bk]
    t["best"] += forced[bk]
    if tt is not None:
        t["im"] += tt; t["imbest"] += min(tt, forced[bk]); t["n"] += 1
        cf = med(r, chain_name(s[0])) if s else None
        t["chainbest"] += min(tt, cf if cf else forced[bk])
    out.append(f"| c{c} | {L} | {r['gflop']:.3f} | " + (f"{s[0]} {s[1]:.1f}" if s else "-") + f" | " + (f"{s[2]:.1f}" if s else "-")
               + f" | {forced[bk]:.1f} | {bk.replace('twin_', '')} | " + (f"{gem:.1f}" if gem else "-") + " | " + (f"{unf:.1f}" if unf else "-")
               + " | " + (f"{tt:.1f}" if tt else "-") + " | " + (f"{tt / forced[bk]:.2f}" if tt else "-") + " | " + (f"{tt / s[2]:.2f}" if (tt and s) else "-") + " |")

out.append("\n## Sum over the 10 layers (us). Forced values are in the micro-benchmark, so compare them with each other. The other kernels of Step 1 are added: pools and the 1 x 1 layer for STADE, 16 kernels for JAX.\n")
out.append("| size | Step 1 chain | Step 1 JAX | chain twins forced | best forced twin of each layer | im2col for every layer | chain twin or im2col, the faster for each layer | best-of / chain forced | im2col / chain forced |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|")
for c, t in sorted(tot.items()):
    o = other.get(c, (0.0, 0.0))
    ch = t["step1"] + o[0]; jx = t["jax"] + o[1]
    cf = t["chainf"] + o[0]
    out.append(f"| c{c} | {ch:.0f} | {jx:.0f} | {cf:.0f} | {t['best'] + o[0]:.0f} | {t['im'] + o[0]:.0f} | {t['chainbest'] + o[0]:.0f} | {(t['chainbest'] + o[0]) / cf:.2f} | {(t['im'] + o[0]) / cf:.2f} |")

out.append("\n## The same tile engine on a dense product of the same shape (no gather), us\n")
out.append("The dense kernel has the same loops without the window gather: C(P x M) = U(P x K) * W(K x M). Tiles with 64 rows need M of 64 or more. cuBLAS is one strided-batched call.\n")
out.append("| size | layer | M | P | K | tile | convolution twin | dense twin | convolution / dense | dense TFLOP/s | cuBLAS TFLOP/s |\n|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|")
for (c, L), r in sorted(rows.items()):
    gb = med(r, "gemm_batched") or med(r, "gemm_full")
    for t in ("n16", "n32", "t"):
        a, d = med(r, "twin_" + t), med(r, "dense_" + t)
        if a and d:
            out.append(f"| c{c} | {L} | {r['M']} | {r['P']} | {r['K']} | {t} | {a:.0f} | {d:.0f} | {a / d:.2f} | {r['gflop'] / d * 1e3:.2f} | " + (f"{r['gflop'] / gb * 1e3:.2f} |" if gb else "- |"))

out.append("\n## Errors against the plain kernel (largest relative error of any variant) and failed variants\n")
bad = []
for (c, L), r in sorted(rows.items()):
    errs = [v for v in r["relerr"].values() if isinstance(v, float)]
    strs = {k: v for k, v in r["relerr"].items() if isinstance(v, str)}
    out.append(f"- c{c} layer {L}: largest {max(errs):.1e}" + (f"; failed: {strs}" if strs else "") + (f"; skipped: {[k for k in r if k.startswith('skipped')]}" if any(k.startswith('skipped') for k in r) else "") + (f"; errors: { {k:v for k,v in r.items() if k.startswith('error_')} }" if any(k.startswith('error_') for k in r) else ""))
print("\n".join(out))
