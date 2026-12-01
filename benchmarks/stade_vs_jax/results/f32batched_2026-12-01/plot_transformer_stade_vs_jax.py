#!/usr/bin/env python3
"""Plots GPU runtime and GPU memory usage of STADE against JAX (jit) for the Float32 transformer_block on a V100.

Usage:
    python3 plot_transformer_stade_vs_jax.py [--h5 transformer_f32_measurements.h5] [--timer events|wall] [--out FILE.png]

Needs: Python 3, numpy, h5py, matplotlib. It reads only the .h5 file. It does not need STADE, Julia, JAX or a GPU.

Every bar is a ratio STADE / JAX. Below 1 means STADE is better.
  Runtime ratio: median time of 30 calls of STADE (config Y) over median time of 30 calls of JAX (jit).
    --timer events (default): STADE time from CUDA events, JAX time from the host clock (the JAX timer).
    --timer wall:             both times from the host clock with a device synchronization (headline of PROTOCOL.md).
  Memory ratio: STADE live peak over JAX resident footprint (definitions in PROTOCOL.md section 4).
"""
import argparse, os
import numpy as np, h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
SIZES = ["bench_d512_T512", "bench_d1024_T1024", "bench_d2048_T1024"]
LABELS = ["d = 512\nT = 512", "d = 1024\nT = 1024", "d = 2048\nT = 1024"]
BAR = "#5b8fc9"

ap = argparse.ArgumentParser()
ap.add_argument("--h5", default=os.path.join(HERE, "transformer_f32_measurements.h5"))
ap.add_argument("--timer", choices=("events", "wall"), default="events")
ap.add_argument("--out", default=os.path.join(HERE, "STADE_transformer_vs_JAX_f32_time_and_memory.png"))
args = ap.parse_args()

with h5py.File(args.h5, "r") as f:
    def val(path): return float(f[path][()])
    ratios = {k: [] for k in ("time_fwd", "time_adj", "mem_fwd", "mem_adj")}
    for s in SIZES:
        for key, prog in (("fwd", "primal"), ("adj", "adjoint")):
            ratios["time_" + key].append(val(f"time/stade_Y/{s}/{prog}/{args.timer}/median") / val(f"time/jax_J32/{s}/{prog}/wall/median"))
            ratios["mem_" + key].append(val(f"memory/stade_Y/{s}/{prog}/live_peak_mb") / val(f"memory/jax_J32/{s}/{prog}/footprint_mb"))
    meta = dict(f["meta"].attrs)

# Font sizes
F_SECTION, F_PANEL, F_BAR, F_TICK, F_AXIS, F_LEGEND, F_NOTE = 40, 28, 22, 16, 18, 17, 13

def panel(ax, key, title, ylim, ylabel=None, legend=False):
    v = ratios[key]
    ax.bar(range(3), v, 0.55, color=BAR, label="STADE, config Y (Float32)")
    ax.axhline(1.0, color="k", ls="--", lw=1.6, label="parity (STADE = JAX jit)")
    for i, x in enumerate(v):
        ax.text(i, x + ylim * 0.012, f"{x:.2f}", ha="center", va="bottom", fontsize=F_BAR, fontweight="bold",
                bbox=dict(fc="white", ec="none", pad=1.5, alpha=0.85))
    ax.set_xticks(range(3)); ax.set_xticklabels(LABELS, fontsize=F_TICK)
    ax.tick_params(axis="y", labelsize=F_TICK)
    ax.set_xlabel("size (model width d, sequence length T)", fontsize=F_AXIS - 2)
    ax.set_ylim(0, ylim); ax.set_title(title, fontsize=F_PANEL, pad=14)
    if ylabel: ax.set_ylabel(ylabel, fontsize=F_AXIS)
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    if legend: ax.legend(frameon=False, loc="upper left", fontsize=F_LEGEND)

fig = plt.figure(figsize=(13, 15.5))
W, Hh = 0.37, 0.25
pos = {(0, 0): [0.10, 0.625, W, Hh], (0, 1): [0.58, 0.625, W, Hh], (1, 0): [0.10, 0.115, W, Hh], (1, 1): [0.58, 0.115, W, Hh]}
ax = {k: fig.add_axes(v) for k, v in pos.items()}
timer_note = "CUDA events" if args.timer == "events" else "host clock"
panel(ax[0, 0], "time_fwd", "Forward pass", 2.0, "time / JAX (jit) time", True)
panel(ax[0, 1], "time_adj", "Adjoint", 2.0)
panel(ax[1, 0], "mem_fwd", "Forward pass", 2.3, "GPU memory / JAX (jit) memory", True)
panel(ax[1, 1], "mem_adj", "Adjoint", 2.3)
fig.text(0.5, 0.955, "GPU Runtime", ha="center", va="center", fontsize=F_SECTION, fontweight="bold")
fig.add_artist(plt.Rectangle((0, 0.51), 1, 0.014, transform=fig.transFigure, color="k"))
fig.text(0.5, 0.455, "GPU Memory Usage", ha="center", va="center", fontsize=F_SECTION, fontweight="bold")
fig.text(0.5, 0.02,
         "Transformer block, Float32, Tesla V100-PCIE-16GB. STADE v0.8.13 config Y against JAX 0.12.0 jit. "
         f"Time: median of 30 calls (STADE: {timer_note}).\n"
         "Memory: STADE live peak over JAX resident footprint. Ratio below 1: STADE is better.",
         ha="center", va="center", fontsize=F_NOTE, color="#444444")
fig.savefig(args.out, dpi=150)
print("wrote", args.out)
for k, v in ratios.items():
    print(f"{k:9s}", "  ".join(f"{x:.3f}" for x in v))
