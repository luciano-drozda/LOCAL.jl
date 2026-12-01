# Plots of the Float32 transformer_block, STADE against JAX (2026-12-01)

File: `STADE_transformer_vs_JAX_f32_time_and_memory.png`. Script: `make_plots.py`. Numbers: `PLOT_DATA.md`.
Data: jobs F32B1 (time, `F32B1.md`) and F32M1 (memory, `F32M1_result.json`, Slurm 2106315). V100-PCIE-16GB, krakengpu1. STADE commit `e5a7cb2` (v0.8.13), JAX 0.12.0.

## What the bars show

- STADE: config Y (Float32, no primal outputs, fresh gradient, keep-forward, batched cuBLAS). It is the fastest Float32 config of the adjoint (`F32B1.md`).
- Time: median of 30 calls, STADE time over JAX time (J32).
- Memory: STADE live peak over the JAX resident footprint (`PROCEDURE.md` sections 4.2 and 4.6, rules R3 and R11).
  - The STADE live peak is `peak_live_*_mb` of config K. Config K in this job is the script of config Y with `CUDA.unsafe_free!` replaced by `_track_free!` (`tools/patch_trackfree.py`). It is not the Float64 config K of the earlier jobs. The label K selects `STADE_TRACK_FREE=1` in `cluster/job_run.sh`.
  - The control (label W, same script, frees not subtracted) gives the sum of the allocations in 3 of 3 cases (equal to `peak_exact_adjoint_mb`).
  - The JAX footprint is the peak before the first call, plus the output bytes and the temporary bytes of the compiled program.

## Numbers

| Size | Time, forward | Time, adjoint | Memory, forward | Memory, adjoint | Memory, forward (JAX peak) | Memory, adjoint (JAX peak) |
|---|---:|---:|---:|---:|---:|---:|
| d512_T512 | 1.15 | 1.17 | 1.00 | 0.95 | 0.27 | 0.47 |
| d1024_T1024 | 1.04 | 1.15 | 1.32 | 1.04 | 0.86 | 0.93 |
| d2048_T1024 | 1.00 | 1.07 | 1.24 | 0.93 | 0.99 | 0.93 |

## Limits

- Forward memory is above the JAX footprint at the two larger sizes (1.32 and 1.24). STADE holds all output buffers as arrays, and the largest product keeps a staging array alive (67 MB at d1024). I did not test whether the staging array explains the difference.
- The JAX peak (default autotuning) is larger than the footprint, because it counts the scratch memory of the compile. The ratio against it is in the last two columns. Quote the range, not one reading (rule R3).
- The 1.00 forward ratio at d512 is the two readings being equal to 0.1 MB (43.0 MB each). It does not show a design property.
- One config only. Config Y is opt-in. The default configs are slower (`F32B1.md`).
