# STADE T with the store move against JAX: Float32 multigrid solver (2D Poisson)

Date: 2026-12-07. This folder adds one STADE variant to the round of 2026-12-01 (folder `round_2026-12-01/`, the data you sent). Nothing else changed.

## What the variant is

- STADE config T, Float32, same generated code as in the round of 2026-12-01.
- A text patch (`scripts/patch_zero_last.py`) moves each store `x[p] = 0.0f0` of a consumed adjoint to the end of its reverse kernel. 59 stores moved. 21 were already last. No store was blocked by a guard.
- The patch is not a STADE feature. The device code differs from T only in the position of these stores. The 197 kernel functions of the patched script and of `patch(T)` are identical. The runner text (after the kernels) differs from the attached T script: it is the runner of the kit at the time of job ZL1. The kernel text of the control script of ZL1 is the same as the attached T script (197 of 197 kernel functions).
- Why the move: in isolated kernels, a store to the address of a load that the thread just made slows the kernel by a factor of 2.1 to 2.4 at n2047. The reason is a hypothesis. The solver test shows the effect, not the reason.

## Results (host clock, ms per call; ratio = STADE time / JAX time, below 1: STADE is better)

| | | n511 | n1023 | n2047 |
|---|---|---|---|---|
| Adjoint | JAX (MG2) | 3.050 | 3.127 | 7.360 |
| | STADE T (MG2) | 3.186 (x1.04) | 5.014 (x1.60) | 14.342 (x1.95) |
| | STADE T with store move (ZL1) | 3.106 (x1.02) | 4.010 (x1.28) | 9.282 (x1.26) |
| | same, against JAX of job MG1 | x1.02 | x1.29 | x1.32 |
| Forward | JAX (MG2) | 1.061 | 1.496 | 3.264 |
| | STADE T (MG2) | 1.564 (x1.47) | 1.659 (x1.11) | 3.111 (x0.95) |
| | STADE T with store move (ZL1) | 1.561 (x1.47) | 1.646 (x1.10) | 3.104 (x0.95) |

- The forward pass does not change. The patch touches only reverse kernels.
- The adjoint gain is x0.99 at n511, x1.25 at n1023 and x1.55 at n2047 (T and Tz of the same job ZL1: 3.070 to 3.106, 4.993 to 4.010, 14.366 to 9.282 ms).
- At n2047 the gap to JAX falls from 7.0 ms to 1.9 ms. It does not close.
- The gradient is the same: the sum of the squares of the gradient differs by 6.8e-8 or less (relative) between T and Tz. Two runs of one script differ by the same amount, because GPU atomics add in a changing order. The numbers of changed elements are equal (1128823, 4529455, 18146239). The CPU stand-in gives bit-identical gradients.

## Files

| File | Content |
|---|---|
| `STADE_mg2d_vs_JAX_f32_store_move_ratio.png` | Figure: time over JAX time. Bars: T (MG2) and T with store move (ZL1). Black diamonds: T with store move over the JAX of the repeat job MG1. |
| `STADE_mg2d_vs_JAX_f32_store_move_ms.png` | Figure: the same times in ms, with the JAX bar. |
| `mg2d_f32_measurements_store_move.h5` | The h5 file of the round of 2026-12-01 plus `/runtime/ZL1/<stade_T or stade_Tz>/<size>/<program>/<wall or events>/{median,q1,q3,min,max,run_medians}`. Layout of the rest: `round_2026-12-01/PROTOCOL.md` section 8. |
| `plot_mg2d_store_move.py` | Draws the two PNG files from the h5 file. Needs numpy, h5py, matplotlib. `python3 plot_mg2d_store_move.py [--outdir DIR]` |
| `make_h5_zero_last.py` | Builds the h5 file from the attached h5 file and `raw/ZL1_result.json`. |
| `scripts/patch_zero_last.py`, `scripts/test_patch_zero_last.py` | The patch (5 guards) and its 11 tests. |
| `scripts/STADE_output_mg2d_poisson_Tz_store_move.jl` | The patched script that ran in ZL1. |
| `scripts/STADE_output_mg2d_poisson_T_ZL1_control.jl`, `scripts/STADE_output_mg2d_poisson_T.jl` | The control script of ZL1, and the T script of the round of 2026-12-01. `scripts/scripts.sha256` has the hashes. |
| `raw/ZL1_result.json`, `raw/plan.tsv`, `raw/tables.txt`, `raw/ZL1_note.md` | Raw result of job ZL1, its plan, the tables and the results note. |
| `round_2026-12-01/` | The data that you sent (unchanged): h5 file, PROTOCOL.md, three figures. |

## How the new numbers were made

- Job ZL1 (Slurm 2113458, node krakengpu1, one V100, GPU idle at the start of each run). 12 runs: T, Tz, L, Lz, three times each, in that order. Only T and Tz are in this folder. The L variants are in `raw/`.
- Each run is one process. It makes 30 timed calls (host clock and CUDA events). The value in the figure is the median of the 3 run medians. Same steps as section 4.1 of `PROTOCOL.md`.
- The control T of ZL1 gives 3.070, 4.993 and 14.366 ms. Job MG2 gave 3.186, 5.014 and 14.342 ms. The n511 values differ by 4 %. The run-to-run spread at n511 is up to 4 %.

## What this does not show

- JAX was not run in ZL1. The JAX bars come from job MG2 of 2026-12-01. In the repeat job MG1 the JAX adjoint at n2047 was 7.016 ms, 5 % lower than in MG2. So the ratio at n2047 is x1.26 to x1.32. The black diamonds show the MG1 ratios.
- No memory panel. The memory of T with the store move was not measured. The patch moves a store and adds no array, so I expect the same memory as T, but this is not a measurement.
- No GPU span (nsys) and no throughput for T with the store move. Only the host clock and the CUDA events were measured.
- One GPU, one node, 3 runs per variant. The GPU clock is not locked.
- The reason for the gain is not tested. The gain at n511 is zero, because the arrays fit in the L2 cache.
- The patch checks its conditions by text matching. It is not a proof for every kernel that STADE can generate.
