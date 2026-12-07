"""Tables of the level-1 micro-benchmark job (driver_l1.jl).
Usage: python3 report_l1.py L1M1_result.json OUT.md
The result file is the output of the poller. The last JSON line of the script is in its `stdout` or it is the result itself."""
import json, sys
raw = json.load(open(sys.argv[1]))
def find(d):
    if isinstance(d, dict) and "sizes" in d: return d
    if isinstance(d, dict):
        for k in ("result", "output"):
            if k in d:
                r = find(d[k])
                if r: return r
        if isinstance(d.get("stdout"), str):
            for l in reversed(d["stdout"].splitlines()):
                if l.startswith("{"):
                    try: return find(json.loads(l))
                    except Exception: pass
    return None
d = find(raw); assert d, "no result found"
W = [f"Device: {d['device']}. Julia {d['julia']}, CUDA.jl {d['cuda_jl']}, driver {d['driver']}, runtime {d['runtime']}.\n"]
order = ["g0_generated_T256", "g0c_generated_const_T256", "g2_compact_1d_T256", "g2c_compact_1d_const_T256", "g3_compact_2d_T256", "g3c_compact_2d_const_T256",
         "r2_floor_two_in_one_out_T256", "r5_floor_5point_2d_T256",
         "f0_generated_T256", "f0c_generated_const_T256", "f2_compact_1d_T256", "f2c_compact_1d_const_T256", "f3_compact_2d_T256", "f3c_compact_2d_const_T256", "r0_generated_T256"]
for key, title in (("time_chain", "Time of one launch in a loop of launches (median, µs)"), ("time_one", "Time of one launch after a reset of the arrays (median, µs)")):
    W.append(f"## {title}, 256 threads per block\n")
    W.append("| Variant | " + " | ".join(f"n{s['n']}" for s in d["sizes"]) + " |\n|---|" + "---:|" * len(d["sizes"]))
    for f in order:
        W.append(f"| {f[:-5]} | " + " | ".join(f"{s['forms'][f][key]['median_us']:.1f}" if f in s["forms"] else "-" for s in d["sizes"]) + " |")
    W.append("")
W.append("## Block size (time_chain median, µs)\n")
W.append("| Variant | " + " | ".join(f"n{s['n']} T{T}" for s in d["sizes"] for T in (128, 256, 512)) + " |\n|---|" + "---:|" * (3 * len(d["sizes"])))
for base in ("g0_generated", "g0c_generated_const", "g3_compact_2d", "g3c_compact_2d_const", "f0_generated", "f0c_generated_const", "f3c_compact_2d_const"):
    W.append(f"| {base} | " + " | ".join(f"{s['forms'][base + '_T%d' % T]['time_chain']['median_us']:.1f}" if base + "_T%d" % T in s["forms"] else "-" for s in d["sizes"] for T in (128, 256, 512)) + " |")
W.append("\n## Error\n")
W.append("| Variant | n | error (relative L1) |\n|---|---|---:|")
for s in d["sizes"]:
    for f in order:
        v = s["forms"].get(f)
        if not v: continue
        e = [v[k] for k in ("relL1_tb_vs_float64", "relL1_ub_vs_oracle", "relL1_fb_vs_oracle") if k in v]
        if e: W.append(f"| {f} | {s['n']} | {max(e):.1e} |")
open(sys.argv[2], "w").write("\n".join(W) + "\n")
print("\n".join(W))
