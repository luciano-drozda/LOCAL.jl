#!/usr/bin/env python3
"""Plots GPU runtime and GPU memory usage of STADE config T with the store move against JAX (jit) for the Float32 multigrid solver of the 2D Poisson equation (mg2d_poisson) on a V100.

Usage:
    python3 plot_mg2d_store_move.py                      # host clock and span (default), one PNG
    python3 plot_mg2d_store_move.py --readings wall      # host clock bars only
    python3 plot_mg2d_store_move.py --readings span      # span bars only
    python3 plot_mg2d_store_move.py --variants           # the three PNGs above, in one run
    Options: [--h5 FILE.h5] [--readings LIST] [--out FILE.png] [--outdir DIR]
    Each reading keeps its own color in every variant: host clock blue, span orange, busy purple, throughput green, events grey.

Needs: Python 3, numpy, h5py, matplotlib. It reads only the .h5 file. It does not need STADE, Julia, JAX or a GPU.

Every bar is a ratio STADE / JAX. Below 1 means STADE is better.
Runtime: one bar per reading and size. All readings come from one job (job ZL2, same GPU state). Readings (see PROTOCOL.md section 3):
  wall        host clock around one call, with a device synchronization, for both frameworks. What the user waits for.
  span        nsys: first start to last end of the GPU operations of one call, for both frameworks. The GPU timeline, with the gaps between kernels.
  busy        nsys: length of the union of the GPU operation intervals (no gaps).
  throughput  time of one call in a series of 30 calls, one synchronization (no profiler).
  events      STADE: CUDA events. JAX: host clock (the JAX timer). The two instruments differ.
Memory: STADE live peak over JAX resident footprint (PROTOCOL.md section 4).
"""
import argparse, os
import numpy as np, h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
SIZES = ["bench_n511", "bench_n1023", "bench_n2047"]
LABELS = ["511 x 511\n0.26 M points", "1023 x 1023\n1.05 M points", "2047 x 2047\n4.19 M points"]
READ = {"wall": ("host clock (wall)", "#5b8fc9"), "span": ("GPU span (nsys)", "#d9822b"), "busy": ("GPU busy (nsys)", "#8e6bb8"),
        "throughput": ("throughput (30 calls)", "#4f9d69"), "events": ("STADE: CUDA events", "#8a8a8a")}
MEM_COLOR = "#5b8fc9"

ap = argparse.ArgumentParser()
ap.add_argument("--h5", default=os.path.join(HERE, "mg2d_f32_measurements_store_move.h5"))
ap.add_argument("--readings", default="wall,span", help="comma list of: " + ", ".join(READ))
ap.add_argument("--out", default=None, help="output PNG (default: STADE_mg2d_vs_JAX_f32_time_and_memory[_SUFFIX].png in --outdir)")
ap.add_argument("--outdir", default=HERE, help="folder of the output PNG files")
ap.add_argument("--variants", action="store_true", help="write three PNG files: host clock and span, host clock only, span only")
args = ap.parse_args()
BASE = "STADE_T_store_move_vs_JAX_f32_time_and_memory"
if args.variants: jobs = [(["wall", "span"], BASE + ".png"), (["wall"], BASE + "_hostclock_only.png"), (["span"], BASE + "_span_only.png")]
else:
    rl = args.readings.split(",")
    suffix = "" if rl == ["wall", "span"] else "_" + "_".join(rl)
    jobs = [(rl, os.path.abspath(args.out) if args.out else BASE + suffix + ".png")]
bad = [r for _, jr in [(0, j[0]) for j in jobs] for r in jr if r not in READ]
if bad: ap.error(f"unknown reading {bad}")
allread = sorted({r for j in jobs for r in j[0]})

with h5py.File(args.h5, "r") as f:
    SF = f["meta"].attrs["stade_fw"]; CFG = "T with store move"; RJ = f["meta"].attrs["runtime_job"]; MJ = f["meta"].attrs.get("memory_fw", SF)
    def val(path): return float(f[path][()])
    def seconds(fw, s, prog, reading):
        base = f"runtime/{RJ}/{fw}/{s}/{prog}"
        if reading in ("wall", "throughput"): return val(f"{base}/{reading}/median")
        if reading == "events": return val(f"{base}/events/median") if fw == SF else val(f"{base}/wall/median")
        return val(f"gpu_timeline/{RJ}/{fw}/{s}/{prog}/{reading}_median_s")
    rt = {(rd, prog): [seconds(SF, s, prog, rd) / seconds("jax_J32", s, prog, rd) for s in SIZES] for rd in allread for prog in ("primal", "adjoint")}
    mem = {prog: [val(f"memory/{MJ}/{s}/{prog}/live_peak_mb") / val(f"memory/jax_J32/{s}/{prog}/footprint_mb") for s in SIZES] for prog in ("primal", "adjoint")}

F_SECTION, F_PANEL, F_TICK, F_AXIS, F_LEGEND, F_NOTE = 40, 28, 16, 18, 16, 13

def panel(ax, series, title, ylim, ylabel=None, legend=False, memory=False, F_BAR=22, legend_loc="upper left"):
    k = len(series); w = 0.8 / k
    for j, (label, color, v) in enumerate(series):
        xs = np.arange(3) + (j - (k - 1) / 2) * w
        ax.bar(xs, v, w * 0.95, color=color, label=label)
        for x0, x in zip(xs, v):
            ax.text(x0, x + ylim * 0.012, f"{x:.2f}", ha="center", va="bottom", fontsize=F_BAR if k > 1 and not memory else 22, fontweight="bold",
                    bbox=dict(fc="white", ec="none", pad=1.2, alpha=0.85))
    ax.axhline(1.0, color="k", ls="--", lw=1.6, label="parity (STADE = JAX jit)")
    ax.set_xticks(range(3)); ax.set_xticklabels(LABELS, fontsize=F_TICK); ax.tick_params(axis="y", labelsize=F_TICK)
    ax.set_xlabel("grid (interior points per direction, 8 grids)", fontsize=F_AXIS - 2)
    ax.set_ylim(0, ylim); ax.set_title(title, fontsize=F_PANEL, pad=14)
    if ylabel: ax.set_ylabel(ylabel, fontsize=F_AXIS)
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    if legend: ax.legend(frameon=False, loc=legend_loc, fontsize=F_LEGEND)

def time_note(readings):
    parts = {"wall": "host clock: median of 30 calls", "span": "nsys span: median of 3 calls, includes the launch gaps, which nsys lengthens", "busy": "nsys busy: median of 3 calls",
             "throughput": "throughput: median of 7 repetitions of 30 calls", "events": "events: median of 30 calls"}
    return "Time, " + "; ".join(parts[r] for r in readings) + "."

def draw(readings, out):
    F_BAR = {1: 22, 2: 19, 3: 15}.get(len(readings), 13)
    fig = plt.figure(figsize=(13, 15.5))
    W, Hh = 0.37, 0.25
    pos = {(0, 0): [0.10, 0.625, W, Hh], (0, 1): [0.58, 0.625, W, Hh], (1, 0): [0.10, 0.115, W, Hh], (1, 1): [0.58, 0.115, W, Hh]}
    ax = {k: fig.add_axes(v) for k, v in pos.items()}
    ser = lambda prog: [(READ[rd][0], READ[rd][1], rt[(rd, prog)]) for rd in readings]
    tylim = max(2.3, 1.25 * max(max(v) for v in rt.values()))   # the same axis in every variant, for every reading that the script has read
    panel(ax[0, 0], ser("primal"), "Forward pass", tylim, "time / JAX (jit) time", True, F_BAR=F_BAR, legend_loc="upper right")
    panel(ax[0, 1], ser("adjoint"), "Adjoint", tylim, F_BAR=F_BAR)
    panel(ax[1, 0], [(f"STADE, config {CFG} (Float32)", MEM_COLOR, mem["primal"])], "Forward pass", 1.5, "GPU memory / JAX (jit) memory", True, memory=True)
    panel(ax[1, 1], [(f"STADE, config {CFG} (Float32)", MEM_COLOR, mem["adjoint"])], "Adjoint", 1.5, memory=True)
    fig.text(0.5, 0.955, "GPU Runtime", ha="center", va="center", fontsize=F_SECTION, fontweight="bold")
    fig.add_artist(plt.Rectangle((0, 0.51), 1, 0.014, transform=fig.transFigure, color="k"))
    fig.text(0.5, 0.455, "GPU Memory Usage", ha="center", va="center", fontsize=F_SECTION, fontweight="bold")
    fig.text(0.5, 0.022,
             f"Multigrid solver, 2D Poisson, 3 V(2,3) cycles, Float32, Tesla V100-PCIE-16GB. STADE v0.8.13 config {CFG} (job ZL2) against JAX 0.12.0 jit.\n"
             + time_note(readings) + "\n"
             "Memory: STADE live peak over JAX resident footprint. Ratio below 1: STADE is better.",
             ha="center", va="center", fontsize=F_NOTE, color="#444444")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print("wrote", out)


for rds, name in jobs:
    draw(rds, os.path.join(args.outdir, name))
for (rd, prog), v in rt.items(): print(f"time {rd:10s} {prog:8s}", "  ".join(f"{x:.3f}" for x in v))
for prog, v in mem.items(): print(f"memory {prog:8s}", "  ".join(f"{x:.3f}" for x in v))
