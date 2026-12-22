"""fm_ddp_compare.py: STADE (make_ddp_job.jl) against JAX (make_jax_ddp_job.jl) on the two GPUs of one A30 node.
   python3 fm_ddp_compare.py STADE_RESULT.json JAX_RESULT.json [--out FILE.md]
STADE group P2n = ranks 0 and 1 of one node. JAX uses shard_map over the two GPUs of one process. The step of STADE has draw, reset, adjoint, Allreduce and Adam. The step of JAX has the same work in one compiled function."""
import json, statistics as st, sys
a = sys.argv[1:]
S = json.load(open(a[0])); J = json.load(open(a[1]))
outp = a[a.index("--out") + 1] if "--out" in a else None
L = []; P = L.append
P("# STADE and JAX on two A30 GPUs of one node\n")
P("## Time per step (ms, median of the rotating blocks)\n")
P("| mode | width | STADE 1 GPU | STADE 2 GPUs | JAX 1 GPU | JAX 2 GPUs | STADE efficiency | JAX efficiency | STADE 2 GPUs / JAX 2 GPUs |")
P("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
js = {(t["n_h"], m["mode"]): {k: st.median(v) for k, v in m["blocks_ms_per_step"].items()} for t in J["time"] for m in t["modes"]}
for blk in S["time"]:
    r0 = [r for r in blk if r["rank"] == 0][0]
    sm = {g: st.median(v) for g, v in r0["blocks_ms_per_step"].items()}
    j = js[(r0["n_h"], r0["mode"])]
    e = lambda x1, x2: x1 / x2 / (1 if r0["mode"] == "weak" else 2)
    P(f"| {r0['mode']} | {r0['n_h']} | {sm['P1']:.3f} | {sm['P2n']:.3f} | {j['1']:.3f} | {j['2']:.3f} | {e(sm['P1'], sm['P2n']):.3f} | {e(j['1'], j['2']):.3f} | {sm['P2n']/j['2']:.2f} |")
P("\nEfficiency of the weak mode = time of one GPU / time of two GPUs. Efficiency of the strong mode = speedup / 2.\n")
P("## Memory of one GPU, weak mode, two GPUs (MB)\n")
P("| width | STADE live setup | STADE exact, old (setup + one step) | JAX peak | JAX footprint | JAX peak, autotune off | STADE / JAX peak | STADE / JAX footprint |")
P("|---:|---:|---:|---:|---:|---:|---:|---:|")
mem = [r for blk in S["mem"] for r in blk if "setup_live_mb" in r and r["rank"] == 0 and r["mode"] == "weak" and r["group"] == "P2n"]
for r in mem:
    w = r["n_h"]
    jj = {m["label"]: m["result"] for m in J["mem"] if m["result"]["mode"] == "weak" and m["result"]["n_h"] == w and m["result"]["ndev"] == 2}
    old = r["setup_live_mb"] + r["alloc_step_mb"]
    pk, fp, a0 = max(jj["J"]["peak_mb"]), max(jj["J"]["footprint_mb"]), max(jj["Ja0"]["peak_mb"])
    P(f"| {w} | {r['setup_live_mb']:.1f} | {old:.1f} | {pk:.1f} | {fp:.1f} | {a0:.1f} | {old/pk:.2f} | {old/fp:.2f} |")
P("\nThe JAX live setup of the second device reads 0.0 in these jobs (the replicated parameters reach it at the first call). The JAX peak holds the scratch space of the compiler. Name the reading with every ratio. The STADE reading is an upper bound (rule R11).\n")
t = "\n".join(L)
if outp: open(outp, "w").write(t + "\n")
print(t)
