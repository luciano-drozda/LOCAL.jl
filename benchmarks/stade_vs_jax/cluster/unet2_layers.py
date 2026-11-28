"""Per-layer table of the unet2 primal: STADE kernels against JAX convolution kernels, from the traces of a profile job (trace_report.py input).
Usage: python3 unet2_layers.py --results FILE --out FILE.md
The layer of a STADE kernel follows the order of the launches (kernels 1, 2, 4, 5, 7, 8, 9, 10, 11, 12 are the ten convolutions, 3 and 6 the pools, 13 the 1 x 1 layer).
The layer of a JAX kernel follows the order of the ten convolution kernels. The JAX kernels that are not convolutions are summed apart.
GFLOP = 2 M N K for the shapes of kernels/nn/unet2.jl (c0 = 3, co = 3, n = 4 q)."""
import argparse, json, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import trace_report as T

def layers(c, n, co=3, c0=3):
    n2, n4 = n // 2, n // 4
    L = [("c0->c @n", 2 * c * c0 * 9 * n * n), ("c->c @n", 2 * c * c * 9 * n * n), ("c->2c @n/2", 2 * 2 * c * c * 9 * n2 * n2), ("2c->2c @n/2", 2 * (2 * c) ** 2 * 9 * n2 * n2),
         ("2c->4c @n/4", 2 * 4 * c * 2 * c * 9 * n4 * n4), ("4c->4c @n/4", 2 * (4 * c) ** 2 * 9 * n4 * n4), ("(4c+2c)->2c @n/2", 2 * 2 * c * 6 * c * 9 * n2 * n2),
         ("2c->2c @n/2", 2 * (2 * c) ** 2 * 9 * n2 * n2), ("(2c+c)->c @n", 2 * c * 3 * c * 9 * n * n), ("c->c @n", 2 * c * c * 9 * n * n)]
    return [(a, b / 1e9) for a, b in L]

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--results", required=True); ap.add_argument("--out", required=True); o = ap.parse_args()
    runs = json.load(open(o.results))["runs"]
    sz = {"bench_c16_n256": (16, 256), "bench_c32_n128": (32, 128), "bench_c64_n64": (64, 64), "bench_c128_n32": (128, 32)}
    md = ["# unet2 primal: STADE kernels against JAX convolution kernels (middle of 3 calls)", "",
          "Times in us. TFLOP/s = GFLOP / time. The ratio is STADE time / JAX convolution time. JAX also runs 15 other kernels (padding, pools, bias), summed in the last rows.", ""]
    tot = []
    for size, (c, n) in sz.items():
        got = {}
        for r in runs:
            if r["kernel"] == "unet2" and r["size"] == size and r["phase"] == "prof_primal" and isinstance(r.get("result"), dict) and r["result"].get("trace_csv"):
                call, _ = T.middle_call(T.parse(r["result"]["trace_csv"]))
                if call: got[r["fw"]] = [x for x in call if T.family(x["name"]) not in ("memop", "fill")]
        if "stade" not in got or "jax" not in got: continue
        st = got["stade"]; jx = got["jax"]
        sk = {}
        for x in st:
            m = re.match(r"cuda_kernel_unet2_(\d+)_?([a-z0-9_]*?)_?\(", x["name"])
            if m: sk[int(m.group(1))] = (m.group(2) or "plain", x)
        jc = [x for x in jx if T.family(x["name"]) == "conv"]
        L = layers(c, n)
        md += [f"## {size}", "", "| layer | GFLOP | STADE kernel | grid | regs | STADE us | STADE TFLOP/s | JAX us | JAX TFLOP/s | ratio |", "|---|---:|---|---|---:|---:|---:|---:|---:|---:|"]
        ids = [1, 2, 4, 5, 7, 8, 9, 10, 11, 12]
        ssum = jsum = 0
        for i, (nm, gf) in enumerate(L):
            v, x = sk.get(ids[i], ("?", None)); j = jc[i] if i < len(jc) else None
            if x is None or j is None: continue
            su, ju = x["dur"] / 1e3, j["dur"] / 1e3; ssum += su; jsum += ju
            md.append(f'| {i + 1} {nm} | {gf:.3f} | {v} | {x["grid"]} | {x["reg"]} | {su:.1f} | {gf / (su / 1e6) / 1e3:.2f} | {ju:.1f} | {gf / (ju / 1e6) / 1e3:.2f} | {su / ju:.2f} |')
        s_other = sum(x["dur"] for x in st) / 1e3 - ssum; j_other = sum(x["dur"] for x in jx) / 1e3 - jsum
        md.append(f"| 10 convolutions | {sum(g for _, g in L):.3f} | | | | {ssum:.1f} | | {jsum:.1f} | | {ssum / jsum:.2f} |")
        md.append(f"| other kernels (STADE: 2 pools + 1 x 1 layer, JAX: {len(jx) - len(jc)} kernels) | | | | | {s_other:.1f} | | {j_other:.1f} | | |")
        md.append(f"| all kernels | | | | | {ssum + s_other:.1f} | | {jsum + j_other:.1f} | | {(ssum + s_other) / (jsum + j_other):.2f} |")
        md.append("")
        tot.append((size, ssum + s_other, jsum + j_other, ssum, jsum))
    open(o.out, "w").write("\n".join(md))
    print("wrote", o.out)
main()
