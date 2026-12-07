#!/usr/bin/env python3
"""Plots STADE config T with the store move (Tz) against JAX (jit) and against STADE T, Float32 multigrid solver of the 2D Poisson equation, V100.
Usage: python3 plot_zero_last.py [--h5 FILE.h5] [--outdir DIR]
Reads only the h5 file of make_h5_zero_last.py. Needs numpy, h5py, matplotlib. Writes two PNG files:
  STADE_mg2d_vs_JAX_f32_store_move_ratio.png   time of STADE over time of JAX (below 1: STADE is better), host clock
  STADE_mg2d_vs_JAX_f32_store_move_ms.png      the same times in ms
Bars: STADE T of the round of 2026-12-01 (job MG2), STADE T with the store move (job ZL1). JAX: job MG2. Black diamonds: ratio of Tz against the JAX of the repeat job MG1 (adjoint and primal wall).
There is no memory panel: the memory of Tz was not measured."""
import argparse, os
import numpy as np, h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
SIZES = ["bench_n511", "bench_n1023", "bench_n2047"]
LABELS = ["511 x 511\n0.26 M points", "1023 x 1023\n1.05 M points", "2047 x 2047\n4.19 M points"]
C_T, C_Z, C_J = "#5b8fc9", "#2f9e8f", "#9a9a9a"
ap = argparse.ArgumentParser()
ap.add_argument("--h5", default=os.path.join(HERE, "mg2d_f32_measurements_store_move.h5"))
ap.add_argument("--outdir", default=HERE)
args = ap.parse_args()

with h5py.File(args.h5, "r") as f:
    v = lambda p: float(f[p][()])
    t_jax = {pr: [v(f"runtime/MG2/jax_J32/{s}/{pr}/wall/median") for s in SIZES] for pr in ("primal", "adjoint")}
    t_jax1 = {pr: [v(f"runtime/MG1/jax_J32/{s}/{pr}/wall/median") for s in SIZES] for pr in ("primal", "adjoint")}
    t_T = {pr: [v(f"runtime/MG2/stade_T/{s}/{pr}/wall/median") for s in SIZES] for pr in ("primal", "adjoint")}
    t_Z = {pr: [v(f"runtime/ZL1/stade_Tz/{s}/{pr}/wall/median") for s in SIZES] for pr in ("primal", "adjoint")}
    commit = str(f["meta"].attrs["stade_commit"])[:7]

F_SECTION, F_PANEL, F_TICK, F_AXIS, F_LEGEND, F_NOTE, F_BAR = 38, 28, 16, 18, 15, 12.5, 20

def finish(ax, title, ylim, ylabel=None):
    ax.set_xticks(range(3)); ax.set_xticklabels(LABELS, fontsize=F_TICK); ax.tick_params(axis="y", labelsize=F_TICK)
    ax.set_xlabel("grid (interior points per direction, 8 grids)", fontsize=F_AXIS - 2)
    ax.set_ylim(0, ylim); ax.set_title(title, fontsize=F_PANEL, pad=14)
    if ylabel: ax.set_ylabel(ylabel, fontsize=F_AXIS)
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)

def bars(ax, series, ylim, fmt, fs):
    k = len(series); w = 0.8 / k
    for j, (label, color, vals, *lift) in enumerate(series):
        xs = np.arange(3) + (j - (k - 1) / 2) * w
        ax.bar(xs, vals, w * 0.95, color=color, label=label)
        tops = lift[0] if lift else vals
        for x0, y, yt in zip(xs, vals, tops):
            ax.text(x0, max(y, yt) + ylim * 0.03, fmt % y, ha="center", va="bottom", fontsize=fs, fontweight="bold", bbox=dict(fc="white", ec="none", pad=1.2, alpha=0.85))

def fig_legend(fig, ax):
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, 0.925), ncol=2, frameon=False, fontsize=F_LEGEND)

def new_fig(title):
    fig = plt.figure(figsize=(13, 9.2))
    ax = [fig.add_axes([0.10, 0.28, 0.37, 0.45]), fig.add_axes([0.58, 0.28, 0.37, 0.45])]
    fig.text(0.5, 0.965, title, ha="center", va="center", fontsize=F_SECTION, fontweight="bold")
    return fig, ax

def ratio_fig(out):
    fig, ax = new_fig("GPU Runtime")
    r = lambda t, pr: [a / b for a, b in zip(t[pr], t_jax[pr])]
    top = 2.3
    for a, pr, title in zip(ax, ("primal", "adjoint"), ("Forward pass", "Adjoint")):
        dz = [z / j1 for z, j1 in zip(t_Z[pr], t_jax1[pr])]
        bars(a, [("STADE T", C_T, r(t_T, pr)), ("STADE T with store move", C_Z, r(t_Z, pr), dz)], top, "%.2f", 19)
        a.axhline(1.0, color="k", ls="--", lw=1.6, label="parity (STADE = JAX jit)")
        a.plot(np.arange(3) + 0.2, dz, "D", color="k", mec="white", ms=9, ls="", zorder=10, label="T with store move / JAX of the repeat job (MG1)")
        finish(a, title, top, "time / JAX (jit) time" if pr == "primal" else None)
    fig_legend(fig, ax)
    fig.text(0.5, 0.085, "Multigrid solver, 2D Poisson, 3 V(2,3) cycles, Float32, Tesla V100-PCIE-16GB, JAX 0.12.0 jit.\n"
             "STADE T: round of 2026-12-01 (job MG2). JAX bars: job MG2.\n"
             "STADE T with store move: the same script after tools/patch_zero_last.py, job ZL1 (2026-12-07).\n"
             "Time, host clock: median of 30 calls (ZL1: median of 3 runs). No memory panel: not measured.\n"
             "Ratio below 1: STADE is better.",
             ha="center", va="center", fontsize=F_NOTE, color="#444444")
    fig.savefig(out, dpi=150); plt.close(fig); print("wrote", out)

def ms_fig(out):
    fig, ax = new_fig("GPU Runtime, ms per call")
    ms = lambda t, pr: [1e3 * x for x in t[pr]]
    for a, pr, title in zip(ax, ("primal", "adjoint"), ("Forward pass", "Adjoint")):
        top = 1.2 * max(max(ms(t, pr)) for t in (t_jax, t_T, t_Z))
        bars(a, [("JAX (jit)", C_J, ms(t_jax, pr)), ("STADE T", C_T, ms(t_T, pr)), ("STADE T with store move", C_Z, ms(t_Z, pr))], top, "%.2f", 13)
        finish(a, title, top, "time per call (ms)" if pr == "primal" else None)
    fig_legend(fig, ax)
    fig.text(0.5, 0.085, "Multigrid solver, 2D Poisson, 3 V(2,3) cycles, Float32, Tesla V100-PCIE-16GB.\n"
             "Time, host clock: median of 30 calls. JAX and STADE T: round of 2026-12-01 (job MG2).\n"
             "STADE T with store move: job ZL1 (2026-12-07), median of 3 runs.",
             ha="center", va="center", fontsize=F_NOTE, color="#444444")
    fig.savefig(out, dpi=150); plt.close(fig); print("wrote", out)

ratio_fig(os.path.join(args.outdir, "STADE_mg2d_vs_JAX_f32_store_move_ratio.png"))
ms_fig(os.path.join(args.outdir, "STADE_mg2d_vs_JAX_f32_store_move_ms.png"))
for pr in ("primal", "adjoint"):
    for nm, t in (("T", t_T), ("Tz", t_Z)):
        print(f"ratio {pr:8s} {nm:3s} vs MG2 JAX", "  ".join("%.3f" % (a / b) for a, b in zip(t[pr], t_jax[pr])), "| vs MG1 JAX", "  ".join("%.3f" % (a / b) for a, b in zip(t[pr], t_jax1[pr])))
