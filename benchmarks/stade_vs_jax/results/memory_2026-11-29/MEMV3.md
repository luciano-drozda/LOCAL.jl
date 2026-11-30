# Job MEMV3: STADE memory on the current code, and the JAX time phase again (2026-11-29)

> **Correction of 2026-11-30 (exact reading).** The STADE exact readings of transformer_block and unet2 in this file count the sum of the allocations of a call, not the live peak. See `../zfill_2026-11-29/LIVE.md`. The readings of the 11 other kernels do not change.

Job MEMV3 (Slurm 2103412, krakengpu1, V100-PCIE-16GB, 61 min) ran 91 runs. 90 runs ended correctly. One JAX run failed (section 3).
STADE commit 23ad55d (v0.7.6, STADE.jl unchanged since v0.7.0), kit hash 0e8309828023bf36, JAX 0.12.0.

| Part | Runs | Files |
|---|---|---|
| STADE memory, Float64: configs C and A, 14 kernels | 42 | `MEMV3_result.json` |
| STADE memory, Float32: configs S and T, unet2 | 3 | `MEMV3_result.json` |
| JAX time phase, Float64 (J): 42 cases | 42 | `MEMV3_result.json` |
| JAX time phase, Float32 (J32): unet2, 4 sizes | 4 | `MEMV3_result.json` |

Plan: `MEMV3_plan.tsv`. Tables: `MEMV3_tables.md` (memory), `time_v3/REPORT.md` and `time_v3/rows.json` (time).

## 1. STADE memory on the current code

I compared the exact peak (`peak_exact_*_mb`) of FULLM2 (STADE v0.6.48) with MEMV3 for 126 readings (configs C and A, all sizes, primal and adjoint). The largest relative change is 0. All 126 readings are equal.
Only two driver readings changed: unet2 primal at c64_n64 (35.7 to 33.6 MB) and at c128_n32 (100.7 to 102.8 MB). The driver gap over the cases with both readings at 34 MB or more is now 0.49 for the primal (22 cases, was 0.46 with 23 cases) and 0.56 for the adjoint (28 cases, unchanged).
The Float32 unet2 exact readings (configs S and T) equal those of F32FULL1 (12 readings). The numbers of `MEMORY_V2.md` stand. They are no longer provisional.

I did not look for the reason why conv_gather (v0.7.0) leaves the memory unchanged.

## 2. JAX time phase with the unread arrays left off the device

`time_fw.py` now leaves the unread arrays off the device in the time phase too (commit 23ad55d). In the old time phase the JAX adjoint also differentiated the unread output buffers. For heat3d_step, `differentiated` was `[u, un]` and is now `[u]`. JAX wrote a zero gradient for `un`.

The JAX time of the 41 cases that both jobs have (new time over old time, geometric mean):

| Program | New over old | Smallest | Largest |
|---|---:|---:|---:|
| primal | 1.022 | - | - |
| adjoint | 0.949 | 0.646 (heat3d_step 8e6) | 1.196 |

The primal code did not change, so 1.022 is the noise between two jobs. The adjoint changed by 0.949 / 1.022 = 0.93. The diag phases of job MEMV2 gave 0.93 for the same effect (diag time over FULLT4 time, 41 cases).

Gaps, STADE over JAX. The STADE times are those of FULLT4 (v0.6.48). I did not run the STADE time phase again.

| Quantity | FULLT4 and old JAX | FULLT4 and new JAX |
|---|---:|---:|
| primal, geometric mean | 0.530 | 0.518 |
| adjoint, config C, geometric mean | 0.791 | 0.833 |
| adjoint, best of C and A, geometric mean | 0.615 | 0.647 |
| adjoint, STADE slower than JAX, C | 17 of 41 | 18 of 41 |
| adjoint, STADE slower than JAX, best | 9 of 41 | 11 of 41 |

Three cases changed side: burgers2d_step 16e6 with C (0.91 to 1.24), heat3d_step 8e6 with best (0.79 to 1.23) and mlp3 3M with best (0.97 to 1.05).
About 2 % of the change of each adjoint gap is noise between jobs (the primal control). The rest is the protocol.

Open question. The role files of STADE list the output buffers as independents. The STADE adjoint may therefore also compute a gradient for an output buffer that the kernel never reads. The JAX adjoint no longer does. The two adjoints do not do the same work. I checked it afterwards: see `../zfill_2026-11-29/ZFILL.md`. The STADE adjoint does zero the cotangent of the output buffers, and that costs 13 to 19 % of the config A adjoint time in heat3d_step and burgers2d_step. The 4 arrays against 3 are dead output buffers of the config A adjoint. If STADE does that work, the adjoint gaps above are too high for STADE. The same question may relate to the 4 arrays against 3 in the heat3d_step adjoint memory. I did not check that either.

## 3. euler2d_step at 16e6

The JAX time phase failed again (8.34 GiB request, `jit__lambda`, the adjoint). The unread buffers are therefore not the cause. The time phase runs the primal and the adjoint in one process. The adjoint alone ran in the memory phase (peak 10546 MB) and in the diag phase. I did not verify that the memory of the primal causes the failure.

The diag phase of the job MEMV2 timed each program of this case in its own process: primal 20.16 ms, adjoint 80.44 ms. STADE (FULLT4): primal 7.00 ms, adjoint 42.21 ms with C and 38.32 ms with A.

| Program | STADE | JAX (diag phase) | Gap |
|---|---:|---:|---:|
| primal | 7.00 ms | 20.16 ms | 0.35 |
| adjoint, C | 42.21 ms | 80.44 ms | 0.52 |
| adjoint, A | 38.32 ms | 80.44 ms | 0.48 |

Check of the diag time as a stand-in for the time phase: over the 41 cases that have both, diag over time is 0.983 for the primal and 0.978 for the adjoint (range 0.89 to 1.08). The diag time is 2 % lower on average. The gaps above could therefore be 2 % too high, and the single case could differ by 10 %.

## 4. Fix in `cluster/report.py`

`index()` keyed the JAX results by kernel, size and phase, without the config. The Float32 time runs (J32, unet2) replaced the Float64 ones. The first run of the report gave an adjoint gap of 0.958 (C) and 0.744 (best), which is wrong. The function now keeps only the configs J and the empty config. The result equals a run with the Float32 runs removed from the file (`rows.json` identical). Reports of earlier jobs do not change, because they hold no J32 time run.
