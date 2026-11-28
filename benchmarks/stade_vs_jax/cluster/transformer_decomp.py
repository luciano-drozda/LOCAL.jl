"""Splits the kernel time of the transformer_block adjoint (traces of a profile job) into groups, for STADE C, STADE A and JAX.
Usage: python3 transformer_decomp.py --results FILE
Groups (STADE): dense cuBLAS products, the dense product that the adjoint computes again (A3), tiled attention products, the two attention-type products
that the adjoint computes again (A8, A11), the zero-fills of the scratch arrays of the three repeated products, the forward product F6 (w2), the other kernels.
Groups (JAX): dense products (grid z of 1 to 5), batched attention products (grid z or y of 16), other kernels. Times in us."""
import argparse, json, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import trace_report as T

def call_of(r):
    call, _ = T.middle_call(T.parse(r["result"]["trace_csv"]))
    k = [x for x in call if T.family(x["name"]) != "memop"]
    while k and T.family(k[0]["name"]) == "fill": k = k[1:]
    return k

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--results", required=True); o = ap.parse_args()
    runs = json.load(open(o.results))["runs"]
    out = {}
    for r in runs:
        if r["kernel"] != "transformer_block": continue
        k = call_of(r); tot = sum(x["dur"] for x in k) / 1e3
        if r["fw"] == "stade":
            prods = [p for p in T.T_PRODUCTS if r["config"] == "C" or not p[0].startswith("F6")]
            large = [x for x in k if T.family(x["name"]) in ("gemm", "twin_64", "twin_small")]
            assert len(large) == len(prods), (r["config"], len(large), len(prods))
            g = dict(dense=0, dense_again=0, attn=0, attn_again=0, fills_again=0, f6=0, other=0)
            lab = {id(x): p[0] for x, p in zip(large, prods)}
            idx_again = [i for i, x in enumerate(k) if lab.get(id(x), "").endswith("AGAIN")]
            for i, x in enumerate(k):
                d = x["dur"] / 1e3; n = lab.get(id(x))
                if n is None:
                    # a fill that runs just before a repeated product (within 3 launches) belongs to the repeat
                    if T.family(x["name"]) == "fill" and any(0 < j - i <= 3 for j in idx_again): g["fills_again"] += d
                    else: g["other"] += d
                elif n.startswith("F6"): g["f6"] += d
                elif n.endswith("AGAIN"): g["attn_again" if T.family(x["name"]) != "gemm" else "dense_again"] += d
                elif T.family(x["name"]) == "gemm": g["dense"] += d
                else: g["attn"] += d
            out[f'STADE {r["config"]}'] = (tot, g)
        else:
            g = dict(dense=0, attn=0, other=0)
            for x in k:
                d = x["dur"] / 1e3
                if T.family(x["name"]) == "gemm" and "gemv" not in x["name"] and "gemmSN" not in x["name"]:
                    g["attn" if re.search(r"x16x16$", x["grid"]) else "dense"] += d
                else: g["other"] += d
            out["JAX"] = (tot, g)
    print("| group | STADE C (us) | STADE A (us) | JAX (us) |\n|---|---:|---:|---:|")
    for name, key in [("kernel sum", None), ("dense products, once each", "dense"), ("dense product again (A3)", "dense_again"), ("forward w2 product (F6)", "f6"),
                      ("attention products, once each", "attn"), ("attention-type products again (A8, A11)", "attn_again"), ("zero-fills of the three repeats", "fills_again"), ("other kernels", "other")]:
        row = []
        for c in ("STADE C", "STADE A", "JAX"):
            t, g = out[c]; row.append(f"{t:.0f}" if key is None else (f"{g[key]:.0f}" if key in g else "-"))
        print(f"| {name} | " + " | ".join(row) + " |")
if __name__ == "__main__":
    main()
