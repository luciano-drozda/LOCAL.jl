"""Plots of the Float32 transformer_block: STADE (config Y) against JAX (J32), time and memory, on the V100.
Usage: python3 make_plots.py    (reads F32B1_result.json and F32M1_result.json of this folder, writes the PNG file and the table PLOT_DATA.md)
Time: median of 30 calls, STADE time over JAX time. Memory: STADE live peak (config K, which is config Y with tracked frees) over the JAX resident footprint
(PROCEDURE.md sections 4.2 and 4.6, rules R3 and R11)."""
import json, os, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
H = os.path.dirname(os.path.abspath(__file__)); MB = 1e6
SZ = ["bench_d512_T512", "bench_d1024_T1024", "bench_d2048_T1024"]; LAB = ["d = 512\nT = 512", "d = 1024\nT = 1024", "d = 2048\nT = 1024"]
B = json.load(open(f"{H}/F32B1_result.json"))["runs"]; M = json.load(open(f"{H}/F32M1_result.json"))["runs"]
t = {}
for r in B:
    res = r["result"]
    if r["fw"] == "stade" and r["config"] == "Y" and r["phase"] == "time":
        for x in res["results"]: t[("S", x["size"])] = (x["primal"]["median"], x["adjoint"]["median"])
    if r["fw"] == "jax": t[("J", r["size"])] = (res["primal"]["median"], res["adjoint"]["median"])
st, jp, jf = {}, {}, {}
for r in M:
    res = r["result"]
    if r["fw"] == "stade" and r["config"] == "K":
        for x in res["results"]:
            st[(r["phase"], x["size"])] = x["peak_live_primal_mb" if r["phase"] == "mem_primal" else "peak_live_adjoint_mb"]
    if r["fw"] == "jax":
        if r["phase"] in ("mem_primal", "mem_adjoint"): jp[(r["phase"], r["size"])] = res["peak_mb"]
        else:
            an = res["analysis"]; r0 = res["mem_stage"]["inputs"]["peak_bytes_in_use"]
            jf[("mem_" + r["phase"][5:], r["size"])] = (r0 + an["output_size_in_bytes"] + an["temp_size_in_bytes"]) / MB
rows = []
for i, s in enumerate(SZ):
    rows.append(dict(size=s, tp=t[("S", s)][0] / t[("J", s)][0], ta=t[("S", s)][1] / t[("J", s)][1],
                     mp=st[("mem_primal", s)] / jf[("mem_primal", s)], ma=st[("mem_adjoint", s)] / jf[("mem_adjoint", s)],
                     mp_pk=st[("mem_primal", s)] / jp[("mem_primal", s)], ma_pk=st[("mem_adjoint", s)] / jp[("mem_adjoint", s)]))
C = "#5b8fc9"
def panel(ax, key, title, ylim, ylab=None, legend=False):
    v = [r[key] for r in rows]
    ax.bar(range(3), v, 0.55, color=C, label="STADE, config Y (Float32)")
    ax.axhline(1.0, color="k", ls="--", lw=1.4, label="parity (STADE = JAX jit)")
    for i, x in enumerate(v): ax.text(i, x + ylim * 0.012, f"{x:.2f}", ha="center", va="bottom", fontsize=12, bbox=dict(fc="white", ec="none", pad=1, alpha=0.8))
    ax.set_xticks(range(3)); ax.set_xticklabels(LAB, fontsize=11); ax.set_xlabel("size (model width d, sequence length T)"); ax.set_ylim(0, ylim); ax.set_title(title, fontsize=15)
    if ylab: ax.set_ylabel(ylab, fontsize=12)
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    if legend: ax.legend(frameon=False, loc="upper left", fontsize=11)
fig = plt.figure(figsize=(11, 11))
pos = {(0, 0): [0.10, 0.60, 0.38, 0.28], (0, 1): [0.58, 0.60, 0.38, 0.28], (1, 0): [0.10, 0.07, 0.38, 0.28], (1, 1): [0.58, 0.07, 0.38, 0.28]}
axs = {k: fig.add_axes(v) for k, v in pos.items()}
panel(axs[0, 0], "tp", "Forward pass", 1.6, "time / JAX (jit) time", True); panel(axs[0, 1], "ta", "Adjoint", 1.6)
panel(axs[1, 0], "mp", "Forward pass", 1.9, "GPU memory / JAX (jit) memory", True); panel(axs[1, 1], "ma", "Adjoint", 1.9)
fig.add_artist(plt.Rectangle((0, 0.485), 1, 0.012, transform=fig.transFigure, color="k"))
fig.text(0.5, 0.96, "Transformer block: STADE v0.8.13 relative to JAX jit, V100, Float32, median of 30 runs", ha="center", fontsize=14)
fig.text(0.5, 0.435, "Transformer block: GPU memory of STADE v0.8.13 relative to JAX jit, V100, Float32\n(STADE live peak over the JAX resident footprint)", ha="center", fontsize=14)
fig.savefig(f"{H}/STADE_transformer_vs_JAX_f32_time_and_memory.png", dpi=170)
with open(f"{H}/PLOT_DATA.md", "w") as f:
    f.write("| Size | time fwd | time adj | memory fwd (footprint) | memory adj (footprint) | memory fwd (JAX peak) | memory adj (JAX peak) |\n|---|---:|---:|---:|---:|---:|---:|\n")
    for r in rows: f.write(f"| {r['size']} | {r['tp']:.3f} | {r['ta']:.3f} | {r['mp']:.3f} | {r['ma']:.3f} | {r['mp_pk']:.3f} | {r['ma_pk']:.3f} |\n")
    f.write("\nSTADE live peak (MB): " + ", ".join(f"{s}: fwd {st[('mem_primal', s)]:.1f}, adj {st[('mem_adjoint', s)]:.1f}" for s in SZ) + "\n")
    f.write("JAX footprint (MB): " + ", ".join(f"{s}: fwd {jf[('mem_primal', s)]:.1f}, adj {jf[('mem_adjoint', s)]:.1f}" for s in SZ) + "\n")
    f.write("JAX peak (MB): " + ", ".join(f"{s}: fwd {jp[('mem_primal', s)]:.1f}, adj {jp[('mem_adjoint', s)]:.1f}" for s in SZ) + "\n")
print(open(f"{H}/PLOT_DATA.md").read())
