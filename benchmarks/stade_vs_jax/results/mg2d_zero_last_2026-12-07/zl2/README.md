# STADE T with the store move against JAX: Float32 multigrid solver (2D Poisson)

Date of the measurements: 2026-12-07. Machine: one Tesla V100-PCIE-16GB (node krakengpu1), job ZL2 (Slurm 2113786). STADE and JAX ran in the same job. `PROTOCOL.md` describes the method. It is the protocol of the round of 2026-12-01 and it applies here, with the changes in the section "Differences from PROTOCOL.md".

## What "T with the store move" is

- STADE config T (Float32, v0.8.13 generated code), after a text patch of the generated CUDA code (`scripts/patch_zero_last.py`).
- The patch moves each store `x[p] = 0.0f0` of a consumed adjoint to the end of its reverse kernel. 59 stores moved, 21 were already last, no store was blocked by a guard. Five guards decide if a store may move (`scripts/test_patch_zero_last.py`: 11 tests, one sabotage test for each guard).
- The patch is not a STADE feature. It changes the order of statements. It adds no array and no operation.
- The script that ran is `scripts/STADE_output_mg2d_poisson_Tz_store_move.jl` (sha256 in `scripts/scripts.sha256`).

## Results

Ratio = time of STADE / time of JAX (jit). Below 1: STADE is better. Values are medians of the readings in `PROTOCOL.md` section 3.

| | n511 | n1023 | n2047 |
|---|---|---|---|
| Forward, host clock | 1.45 | 1.07 | 0.95 |
| Forward, GPU span (nsys) | 2.22 | 1.73 | 1.06 |
| Adjoint, host clock | 1.00 | 1.27 | 1.30 |
| Adjoint, GPU span (nsys) | 1.84 | 1.63 | 1.35 |
| Memory, forward (live peak / JAX footprint) | 0.15 | 0.14 | 0.14 |
| Memory, adjoint (live peak / JAX footprint) | 0.24 | 0.24 | 0.25 |

Times in ms per call (STADE T with the store move / JAX):

| | reading | n511 | n1023 | n2047 |
|---|---|---|---|---|
| Forward | host clock | 1.535 / 1.060 | 1.609 / 1.498 | 3.109 / 3.265 |
| | GPU span | 2.376 / 1.070 | 2.603 / 1.506 | 3.365 / 3.173 |
| | GPU busy | 0.712 / 0.951 | 1.231 / 1.376 | 2.963 / 3.046 |
| | throughput | 1.475 / 0.957 | 1.456 / 1.321 | 2.989 / 3.054 |
| Adjoint | host clock | 3.038 / 3.041 | 3.963 / 3.130 | 9.292 / 7.169 |
| | GPU span | 5.283 / 2.876 | 4.887 / 2.997 | 9.546 / 7.073 |
| | GPU busy | 1.822 / 2.728 | 3.249 / 2.837 | 8.906 / 6.902 |
| | throughput | 3.063 / 2.742 | 3.543 / 2.841 | 9.155 / 6.872 |

- At n511 and n1023 the STADE span is longer than the host-clock time. nsys adds host time between launches, and these cases are launch-bound or close to it. Read these spans as upper bounds, and read the busy time for the GPU work (`PROTOCOL.md` section 7, item 3).
- Memory in MB (STADE live peak / JAX footprint): forward 5.6 / 38.0, 22.4 / 155.0, 89.6 / 624.3. Adjoint 11.3 / 47.7, 44.9 / 186.7, 179.2 / 722.6. Against the JAX `peak_bytes_in_use` the ratios are 0.12 to 0.14 forward and 0.21 adjoint. Quote the range between the two JAX readings.
- Correctness: the runner counts the array elements that the adjoint changed: 280447 (tiny), 1128823, 4529455 and 18146239. The sum of the squares of the gradient is 3.3108e18 (n511), 8.2590e21 (n1023) and 1.6309e24 (n2047). The patched adjoint was also compared with the unpatched adjoint on the CPU stand-in at n = 127. The five gradient arrays are bit-identical.

## Files

| File | Content |
|---|---|
| `STADE_T_store_move_vs_JAX_f32_time_and_memory.png` | Figure. Runtime: host clock (blue) and GPU span (orange). Memory: STADE live peak over JAX footprint (blue). |
| `..._hostclock_only.png`, `..._span_only.png` | The same figure with one reading. Same axes. |
| `mg2d_f32_measurements_store_move.h5` | Numbers of STADE T with the store move (`stade_Tz`) and of JAX (`jax_J32`). Layout: `PROTOCOL.md` section 8, with job ZL2 in place of MG2, and the group `/memory/stade_Tz`. |
| `plot_mg2d_store_move.py` | Draws the figures from the h5 file. `python3 plot_mg2d_store_move.py --variants [--outdir DIR]`. Needs numpy, h5py, matplotlib. |
| `build/make_h5_store_move_job.py`, `cluster/span_report.py` | Rebuild the h5 file from `raw/`: `cd build; python3 make_h5_store_move_job.py ../raw/ZL2_result.json ../raw/MG1_result.json OUT.h5`. The rebuilt file has the same numbers (checked). |
| `raw/ZL2_result.json`, `raw/ZL2_plan.tsv`, `raw/ZL2_versions.json` | Raw result, plan and versions of job ZL2. |
| `raw/MG1_result.json` | Job MG1 of 2026-12-01. It gives the compile analysis of JAX (see below). |
| `scripts/` | The patch, its tests, the patched generated script and its hash. |
| `PROTOCOL.md` | Measurement protocol. |

## Differences from PROTOCOL.md

- One job (ZL2) holds every reading of both frameworks: host clock, CUDA events, throughput, nsys span and busy, and memory. The plan is in `raw/ZL2_plan.tsv`. Job ZL2 ran 36 runs in 3015 s. Every run ended with exit 0.
- STADE memory (primal and adjoint) comes from config T with the store move in both phases. `PROTOCOL.md` takes the primal memory from config S.
- The JAX footprint (`footprint_mb`) needs the compile analysis of the phase `diag_*`. ZL2 did not run it. The footprint is taken from MG1. This is the same JAX program with the same inputs and the same JAX version (0.12.0). The JAX `peak_mb` of ZL2 and of MG1 are equal at all sizes and phases (checked), which supports this choice.
- The STADE code is the code of the round of 2026-12-01 plus the patch. The runner is the runner of the kit at commit c224326.

## What this does not show

- One GPU, one job. The GPU clock is not locked. The SM clock was 1245 MHz in the busy samples of all runs. A change below 5 % between two runs of the same code is noise (`PROTOCOL.md` section 7, item 5).
- The reason for the gain of the patch is not tested. The hypothesis is that a store to the address of a load that the same thread just made delays the later loads and atomic adds of that thread.
- The patch checks its conditions by text matching. It is not a proof for every kernel that STADE can generate.
- The memory of the JAX footprint comes from MG1 (see above).
