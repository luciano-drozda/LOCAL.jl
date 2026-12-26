# Checkpoint memory of a time loop: STADE against JAX on a V100

Date: 2026-12-26. Node krakengpu1, Tesla V100-PCIE-16GB, Float64. `src/STADE.jl` is the v0.11.4 source. This study does not change it.

## Results

1. **The original kernel does not run well in STADE.** The adjoint runs each cell loop on one GPU thread. At 128×128 cells it is 2,300 to 4,100 times slower than the adjoint of the inline form (below). At 1024×1024 its memory run did not finish in 30 minutes.
2. **Two-level JAX uses less memory than STADE with checkpoints.** STADE needs 1.8 to 2.0 times as much from 400 step pairs up, and 1.3 to 1.6 times as much at 100.
3. **STADE with checkpoints uses less memory than JAX with one checkpoint for each step pair:** 2.4 times less at 100 step pairs and 4.8 times less at 400. That JAX form does not fit at 1600.
4. **STADE's adjoint takes 25 to 26 % less time than two-level JAX** at 100 to 6400 step pairs.
5. **Without checkpoints,** STADE uses one seventh of the memory of JAX without checkpoints, and its adjoint is 5.6 times faster (16 and 32 step pairs).

Items 2 to 5 are for the inline form of the kernel.

## Kernel and variants

The kernel is `kernels/solvers/burgers2d_multi.jl`. It is a time loop of 2·P explicit steps of the 2D viscous Burgers equations. P is the number of step pairs. The state is two fields on an n×n grid.

`burgers2d_multi_inline.jl` is the same computation without local floats. The two expressions of each cell loop are written out. The two forms give gradients that agree to 1.3e-15 on the CPU.

| Name | Meaning |
|---|---|
| STADE plain | No checkpoints. |
| STADE ck | `checkpoint = true`, segments of `ck` step pairs. |
| JAX none | `lax.scan`, no `jax.checkpoint`. |
| JAX one level | `jax.checkpoint` on each step pair. |
| JAX two level | Checkpointed segments of K checkpointed pairs. |

## Why the original kernel runs on one thread

STADE saves the old value of each local float (`uc`, `vc`, `upos`, …) before the loop body writes it. The save reads the value of the previous iteration. The GPU stage then cannot give each iteration its own thread. The generated code shows `uc_stack[k] = uc` before `uc = u[idx]`, and the GPU stage reports the reason `scalar` for the loop.

| Kernel | Setting | Cell loops of the adjoint on the GPU |
|---|---|---|
| `burgers2d_step` | default (`fuse_ii_loops = false`) | no |
| `burgers2d_step` | `fuse_ii_loops = true` | yes |
| `burgers2d_multi` | default, or `fuse_ii_loops = true` | no |
| `burgers2d_multi` | `checkpoint = true` | no |
| `burgers2d_multi_inline` | plain, or `checkpoint = true` | yes |

`tools/test_checkpoint_split.jl` checks the last row, with `burgers2d_multi` at the default setting as its control. The earlier GPU benchmarks of this kit used `fuse_ii_loops = true`.

The saves also cost memory: 16 values per cell and step pair against 4 (see the laws below).

Adjoint time at 128×128 cells:

| Step pairs | Setting | Original form | Inline form |
|---|---|---|---|
| 16 | plain | 1.51 s | 0.40 ms |
| 100 | plain | 9.41 s | 2.31 ms |
| 100 | ck (5 original, 10 inline) | 12.12 s | 5.23 ms |

## Memory of one adjoint call

1024×1024 cells. GB = 1e9 bytes. STADE: live device bytes (inputs, gradients, stacks). JAX: peak bytes of the allocator (arguments, outputs, temporaries). The segment length is the best of three values.

| Step pairs | STADE plain | STADE ck | JAX none | JAX one level | JAX two level |
|---|---|---|---|---|---|
| 16 | 0.60 | | 4.40 | | |
| 32 | 1.14 | | 8.69 | | |
| 48 | | | 12.99 * | | |
| 56 | | | 15.13 * | | |
| 64 | 2.21 | | does not fit | | |
| 100 | 3.42 | 0.74 (ck 10) | does not fit | 1.80 | 0.45 to 0.59 (K 10) |
| 400 | 13.49 | 1.41 (ck 20) | | 6.83 | 0.79 (K 20) |
| 480 | 16.17 | | | | |
| 520 | out of memory | | | | |
| 800 | | | | 13.54 * | |
| 960 | | | | 16.22 * | |
| 1600 | | 2.75 (ck 40) | | does not fit | 1.46 (K 40) |
| 6400 | | 5.44 (ck 80) | | | 2.80 (K 80) |
| 25600 | | 10.80 (ck 160) | | | 5.49 (K 160) |

`*` JAX was allowed 97 % of the device (see below). `does not fit`: JAX asked for more memory than the device has.

At 2048×2048 and 400 pairs: STADE ck 5.64 GB, JAX two level 3.15 GB. The ratio is the same as at 1024×1024.

At 100 pairs the allocator of JAX two level reports 0.59 GB for every K. The compiled program needs 0.45 GB (K 10) or 0.54 GB (K 5 and 20). In the other cases the two numbers agree.

The driver reading (`nvidia-smi` quantity) of STADE is about 34 MB above the live bytes in the checkpointed cases. The driver reading of JAX includes the pool of its allocator and can be twice the peak.

The sweep of segment lengths has its best value inside the range at 100, 400, 1600 and 6400 pairs, for STADE and for JAX. At 25600 pairs there is one value for each.

### Measured laws (doubles per cell, state and gradient included)

| Variant | Law |
|---|---|
| STADE plain, inline | 4·P + 8 |
| STADE ck, inline | 4·ck + 4·ceil(P/ck) + 8 |
| STADE plain, original | 16·P + 8 |
| STADE ck, original | 16·ck + 4·ceil(P/ck) + 8 |
| JAX none | 32·P + 12 |
| JAX one level | 2·P + 14 |
| JAX two level | 2·(P/K + K) + 14 |

STADE saves 4 arrays for each step pair inside a segment (`u`, `v`, `un`, `vn`) and 4 at each segment boundary. The checkpointed JAX forms keep 2 for each.

## Time

1024×1024 cells, host clock, milliseconds, median of 5 to 30 calls. The segment length is the best one for memory.

| Step pairs | Variant | Primal | Adjoint |
|---|---|---|---|
| 16 | STADE plain | 1.82 | 7.97 |
| 16 | JAX none | 2.31 | 44.9 |
| 32 | STADE plain | 3.50 | 16.0 |
| 32 | JAX none | 4.37 | 89.1 |
| 100 | STADE plain | 10.9 | 50.1 |
| 100 | STADE ck 10 | 10.8 | 63.3 |
| 100 | JAX one level | 13.3 | 71.2 |
| 100 | JAX two level | 13.4 | 85.8 |
| 400 | STADE plain | 43.4 | 200 |
| 400 | STADE ck 20 | 43.4 | 253 |
| 400 | JAX one level | 52.9 | 284 |
| 400 | JAX two level | 53.0 | 339 |
| 1600 | STADE ck 40 | 174 | 1002 |
| 1600 | JAX two level | 211 | 1347 |
| 6400 | STADE ck 80 | 686 | 3995 |
| 6400 | JAX two level | 843 | 5349 |

## The 75 % limit of JAX

JAX may use 75 % of the device by default, also with `XLA_PYTHON_CLIENT_PREALLOCATE=false`. The allocator limit was 12.70 GB. With `XLA_PYTHON_CLIENT_MEM_FRACTION=0.97` it was 16.42 GB. The sizes marked `*` use 97 %. The other peaks do not depend on the limit (16 pairs gave the same peak with both).

Earlier results of this kit that say "JAX out of memory" (`euler3d` at 256³, `euler2d_step` at 16e6) ran with the default limit. I did not measure them again.

## Checks

| Check | Result |
|---|---|
| Checkpointed and plain adjoint give the same bits (CPU, both forms, ck 1, 3, 5, 24, 30) | pass |
| Three JAX forms give the same gradient (CPU) | pass, 1.1e-16 |
| STADE and JAX agree (CPU, both forms) | pass, about 1e-15 |
| Sabotage: one changed constant in JAX | the comparison fails |
| V100 against CPU at the tiny size, plain and ck | primal 1.1e-16, gradient 6.1e-16 |
| Stack bytes against the law | equal |
| Gradient finite and not zero in the STADE memory runs, finite in JAX | pass |

`tools/test_checkpoint_gates.sh` runs the CPU checks.

## Decision rules

The plan fixed these rules before the runs. A difference below 5 % counts as equal.

| Rule | Outcome |
|---|---|
| STADE ck below JAX one level at each P ≥ 400 | Yes. STADE beats one-level checkpointing. |
| STADE ck below JAX two level | No. |
| JAX two level below STADE ck | Yes. STADE has no memory advantage against tuned JAX. |

## Deviations from the plan

- The inline form is new. The plan had one kernel. Without it STADE gives no GPU numbers at 1024×1024.
- There were three jobs and one resubmission, not two jobs. Another process held the GPU for the first 10 minutes of the first job, and 10 runs were skipped.
- The original form is not measured at 1024×1024. It runs into the time limit.
- The largest P of JAX none is known to within 56 to 63, not to 10 %.

## Limits

- One kernel, one GPU, Float64, one run of each case.
- No Enzyme or Reactant. No library with recursive (binomial) checkpoints. No Hessian-vector product.
- I wrote the JAX checkpoint forms. Another form can use less memory or time.
- K and `ck` were chosen for memory. Another value can be faster.
- The inline form is a workaround that a user has to find. It is not how the kit writes its other kernels.

## What this means for STADE

The first item to fix is the save of local floats. STADE does not need the old value of a float that every path of the loop body assigns before a read, if nothing reads it after the loop. Without that save the original kernel would run on the GPU with default settings. I expect its tape to fall from 16 to 4 values per cell and step pair, as in the inline form. This change is not made and not tested.

Two further changes would close the memory gap to two-level JAX. STADE would not save the scratch arrays `un` and `vn` at segment boundaries. It would also recompute the second step of a pair and not save its input. Both are ideas. I did not measure them.

## Files

| File | Content |
|---|---|
| `CKM1-*.result.json` | Job 1 (Slurm 2142824, kit 6f9cb2f): JAX memory. |
| `CKM1B-*.result.json` | Skipped runs of job 1 again (Slurm 2142852): JAX none, and STADE on the original form, which timed out. |
| `CKM2-*.result.json` | Job 2 (Slurm 2142865, kit 7c38f9c): memory and time, inline form. The n = 128 entries have no result (labels missing). |
| `CKM3-*.result.json` | Job 3 (Slurm 2142866, kit a341c22): n = 128, and JAX at 97 %. |
| `cases*.json` | The cases of each job, for `tools/make_checkpoint_job.py`. |
| `tables.py` | `python3 tables.py CKM*.result.json` prints every run. |
