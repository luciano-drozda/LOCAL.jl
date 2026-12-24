# STADE and a flow-matching model: differentiation and GPU port

Date: 2026-12-10. Last update: 2026-12-20 (v0.10.16). The first tests check that STADE can differentiate the flow-matching loss and run it on a GPU. One later test trains a model on a toy data set (see "Training on a toy data set (TR1)").

## Question

Can STADE differentiate a small flow-matching model, port it to the GPU, and train it? How fast is it against JAX?

## Summary (STADE v0.10.15, V100)

Yes. STADE differentiates the model, runs it on the GPU, and trains it. The training step is 2 times slower than JAX. The forward pass is faster than JAX.

### Results

| Question | Answer | Where |
|---|---|---|
| Is the gradient correct? | Yes. The loss agrees with an independent matrix reference to 1.7e-16. The adjoint agrees with central differences to 5.9e-9 and with JAX to 4e-15 (relative). | `check_fm.jl`, JX2 to JX4 |
| Does the GPU code give the CPU result? | Yes, up to 1.8e-14 at batch 65536 and width 128. | PF1 to PF6 |
| Was the adjoint slow? | Yes, at first. It took 85.9 ms, 44 times the loss. Three changes in STADE took it to 9.0 ms at batch 65536 (v0.10.0, v0.10.5, v0.10.7). | PF6, PF23, PF34 |
| Forward pass against JAX | STADE is faster at all 5 sizes tested. The ratio of times is 0.48 to 0.83. At the training size it is 0.61. | JX2, JX4 |
| Gradient against JAX | STADE needs 1.17 to 1.52 times the JAX time for the gradient of all inputs. It needs 1.40 at batch 65536 and width 128 (9.0 ms against 6.4 ms). At the training size (batch 8192) it needs 1.70 for all inputs and 1.81 for the weights only. | JX2, JX3, JX4 |
| Does it train? | Yes. A model learns 8 Gaussians on a ring. 97.6 to 97.9 % of the samples fall within 0.3 of a mode. JAX gives 97.4 to 97.6 %. The data gives 98.8 %. | TR1, TR2 |
| Training step against JAX | 2.28 ms in STADE (lean reset) against 1.16 ms in JAX. The ratio is 1.96. | TR2, TR4 |
| Where is the gap? | In the backward pass outside cuBLAS. Both frameworks spend 0.9 ms in cuBLAS. The other kernels take 1.07 ms in STADE and 0.31 ms in JAX (batch 8192). | PF37, PJ1 |

### What changed STADE

- **v0.10.0:** the route gate counts the split of the sum for every contraction group, and the seed kernel has a block-private variant. The adjoint fell from 85.9 ms to 12.9 ms.
- **v0.10.5:** a straight-line array in a private seed kernel needs 2 block threads per element (it was 4). The adjoint fell from 13.2 ms to 10.7 ms.
- **v0.10.7:** the private seed kernel loops over tiles, and the launch has a cap of 5120 blocks. The adjoint fell to 9.0 ms. The other kit kernels stay within 1.5 %.
- **Training code (no change in STADE):** the caller resets only the gradient arrays. This saves 4 % of the training step (TR4).

### Tried without gain

- A split of the output layer loop (PF35, PF36). The adjoint was 2.6 to 7 % slower. The cause is the contraction gate: a product needs every side to be 16 wide or more, and the output layer is 2 wide.
- Register accumulation in the seed kernels (PS1 to PS3). A hand copy was faster. The real adjoint did not change.
- A lower cuBLAS work threshold (TR3, TR4). No gain at the training size.

### Open

- **Output layer kernel:** 0.35 ms of the 2.0 ms adjoint at batch 8192. A cuBLAS-only route for a product with a narrow side (2 to 15) could save about 0.3 ms. This is an estimate. It would change the training step from 1.96 to about 1.7 times the JAX step. It was not built.
- **First-layer tile kernels and small kernels:** 0.34 ms in STADE against about 0.04 ms in JAX. No cheap fix is known.
- **Cluster:** remove the system cuBLAS entries from `LD_LIBRARY_PATH` in `cluster_env.sh` (PF21). Until then, the jobs use `wrap_clean_ld.py`.
- **Scope:** one small 2D model, one GPU model (V100), one toy data set. The gap to JAX falls when the batch grows (1.40 at 65536, 1.39 at 262144).

### How to reproduce

Each job has a builder in this folder. The builder writes the job file. The result goes to `../contraction_gate/results/`. See "Files" for the list. Wrap each job with `../contraction_gate/wrap_clean_ld.py` before the submission until the cluster fix is done.

## What the model does

- A point x_t lies on the line between a noise sample x0 and a data sample x1: x_t = (1 - t) x0 + t x1.
- The target velocity is x1 - x0.
- The loss is the sum over the batch of scale * |v(x_t, t) - (x1 - x0)|^2.
- The velocity network v is an MLP. Its input is x_t (2 numbers) and sin(freq t), cos(freq t) for n_f frequencies.
- It has three hidden layers (SiLU, SiLU, tanh) of width n_h, and a linear output of 2 numbers.
- The kernel has no random numbers. The caller passes in the noise and the times.
- The derivatives are first order only. The loss does not need jets.

## Files

| File | Content |
|---|---|
| `fm_loss.jl` | Loss kernel (skill-stade style). STADE differentiates this kernel. |
| `fm_sample_step.jl` | One Euler step of the sampler: x_new = x + dt v(x, t). |
| `adam_step.jl` | One Adam update. |
| `check_fm.jl` | CPU check against an independent matrix reference. |
| `validate_stade.jl` | STADE oracles (tangent, adjoint, HVP, dot-product identity) on `fm_loss`. |
| `gpu_report.jl` | Offload decisions for the generated GPU code. |
| `gen_gpu_parity.jl`, `make_jobs.jl` | Build the V100 parity and timing jobs. |
| `make_profile_job.jl` | Builds the V100 profile job (per-kernel device time). Job names that start with PROF are ignored by the login-node poller: use another name, for example PF9. |
| `make_block_job.jl` | Builds the V100 job that times the adjoint at other block sizes and with a relaxed seed rule (PF31). It patches the generated text only. |
| `make_rule_job.jl` | Builds the V100 job that times the adjoint under the rule of v0.10.4 and of v0.10.5 (PF32). |
| `fm_jax.py` | The flow-matching loss in JAX (float64) and the timer of its gradient (JX1). |
| `make_jax_job.jl` | Builds the V100 job that times STADE and JAX on the same inputs and compares the gradients (JX1). |
| `make_cap_job.jl` | Builds the V100 job that times the adjoint under several caps of the blocks of the private seed launch (PF33). |
| `fm_loss_split.jl` | The loss with the output layer in its own loop (test PF35, PF36). Needs one more scratch array, `vo`. |
| `make_split_job.jl` | Builds the V100 job that compares the fused, the split and the split form with a lower cuBLAS threshold (PF36). |
| `make_seed_job.jl` | Builds the V100 micro-benchmark of the seed kernel (PS1, PS2). |
| `make_regacc_job.jl` | Builds the V100 job that patches the seed kernels for register accumulation (PS3). |
| `make_train_job.jl` | Builds the V100 training job on 8 Gaussians (TR1). |
| `fm_jax_train.py` | The same training in JAX (float64). |
| `make_train_compare_job.jl` | Builds the V100 job that trains STADE and JAX, 3 seeds each (TR2). |
| `make_train_variants_job.jl` | Builds the V100 jobs that compare four variants of the STADE training step with JAX (TR3, and TR4 with the fifth argument `timing`). |
| `fm_jax_profile.py`, `make_jax_profile_job.jl` | Profile of the JAX gradient and the JAX training step (PJ1). |
| `results/PF*.json` | V100 results (one JSON line per job). |
| `../contraction_gate/` | Scripts and results of the route-gate fix (PF20 to PF26). |

## Checks and results

### CPU: kernels against a matrix reference (`check_fm.jl`)

| Check | Result |
|---|---|
| Loss value against the reference | relative difference 1.7e-16 |
| STADE adjoint against central finite differences of the reference, all 12 float arrays | largest relative error 5.9e-9 (`tt`) |
| Gradient with respect to `scale` | correct |
| Sampler step against the reference | 2.2e-16 |
| Adam step | correct |

Sabotage test: four deliberate errors in the loss gave 14 FAIL lines each. The errors were the second SiLU sign, the target sign, cos replaced by sin, and the layout of `w4`. The check detects all four.

### CPU: STADE oracles on `fm_loss` (`validate_stade.jl`)

| Flags | Integers | Tangent | Adjoint | HVP | Dot-product identity |
|---|---|---|---|---|---|
| GPU (`keep_push_pop=false`, `fuse_ii_loops=true`) | 3:5 | 9.5e-9 | 8.8e-9 | 1.2e-8 | 5.4e-15 |
| GPU | 0:3 (zero-trip) | 3.9e-9 | 1.3e-8 | 2.6e-9 | 3.6e-15 |
| Default (`keep_push_pop=true`, `fuse_ii_loops=false`) | 3:5 | 9.5e-9 | 8.8e-9 | 1.2e-8 | 1.5e-15 |

All oracles pass. The GPU adjoint has no stacks.

### Offload report (`gpu_report.jl`)

| Generated code | Decisions | Result |
|---|---|---|
| `fm_loss` adjoint | 17 (11 adjoint loop nests, 6 primal) | all `:kernel` / `:ok` |
| `fm_sample_step` | 6 | all `:kernel` |
| `adam_step` | 1 | `:kernel` |

### V100 parity (Tesla V100-PCIE-16GB)

| Job | What | Size | Result |
|---|---|---|---|
| PF1 | adjoint, CUDA against CPU | integers 3:5 | ok, max relative error 1.2e-14, 855 elements changed |
| PF2 | HVP, CUDA against CPU | integers 3:5 | ok, 2.7e-14, 1710 elements changed |
| PF3 | adjoint, CUDA against CPU | integers 8:12 | ok, 4.2e-14, 4272 elements changed |
| PF5 | sampler step and Adam step | nb=1000 and nb=65536; Adam n=1000 and n=1e6 | ok, about 1e-16, all elements changed |
| PF6 | adjoint, CUDA against CPU | nb=65536, n_h=128, n_f=8 | ok, largest relative error 1.8e-14 (`w4`), loss relative error 4.1e-15, 363402 elements changed |

The small sizes do not reach the cuBLAS and tile code paths that STADE picks for large sizes. PF5 and PF6 reach them.

## Timing before v0.10.0 (PF6, nb=65536, n_h=128, n_f=8, Float64, median of 20 runs)

| Quantity | Value |
|---|---|
| Loss (forward) | 1.96 ms |
| Forward work | 4.63 GFLOP |
| Forward rate | about 2.4 TFLOP/s |
| Adjoint (loss and full gradient) | 85.9 ms |
| Adjoint time divided by loss time | about 44 |
| Adjoint rate, if the adjoint costs 3 times the forward work | about 0.16 TFLOP/s |

An adjoint usually costs a small multiple of the forward pass. A factor of 44 is large. The profile below gives the cause.

## Profile of the 44x gap (PF9, PF10, PF13, PF14)

PF9 records the device time of each kernel at the PF6 size. The times are per call, summed from the CUDA.jl profiler records.

| Kernel of the adjoint (PF9) | Time |
|---|---|
| `fm_loss_b_8` (backward of hidden layer 2), plain kernel | 39.1 ms |
| `fm_loss_b_7` (backward of hidden layer 3), plain kernel | 39.0 ms |
| `fm_loss_b_9` (backward of layer 1), plain kernel | 4.1 ms |
| `fm_loss_b_6_p` (output layer, privatized atomics) | 2.1 ms |
| 3 cuBLAS gemm calls (forward values) | 1.0 ms |
| All other kernels (5 small ones and the forward kernels) | 0.7 ms |
| Total | 85.9 ms |

The two hidden-layer kernels take 78 of the 86 ms. Each one has 8.4 million threads. Each thread does 128 atomic additions into the 16384 weight-gradient slots. That is about 1.1 billion atomic additions per kernel.
The output layer, my first guess, takes only 2.1 ms.

### Cause

STADE has a faster route for these loops: cuBLAS or a tiled kernel for each weight gradient and each backward product. It did not choose this route.
The gate counts the 64 x 64 output tiles of the weight gradient. A 128 x 128 weight matrix has 4 tiles. The gate needs 16. The gate does not count the split of the long sum (65536 rows) into 60 blocks, because the loop has an atomic bias-gradient statement. The comment in `cgen_contraction_emit` callers (`gate = isempty(resid) || a.conv`, two places in `src/STADE.jl`) says a graph kernel (mpnn_gather) was faster with this rule (3.4 ms against 1.5 ms).

### Checks of the cause

| Test | Result |
|---|---|
| Prediction: with n_h=256 (nb=32768) the gate has 16 tiles and the fast route must run (PF10) | Confirmed. The adjoint takes 15.6 ms, the loss 2.4 ms (6.4 times). The hidden layers use gemm calls and no plain kernel. |
| Temporary copy of STADE with `gate = true` and the cuBLAS route off, at the PF6 size (PF13, PF14) | Adjoint 13.5 ms (PF6: 85.9 ms), loss 2.0 ms (6.7 times). Parity with the CPU: largest relative error 2.0e-14, 363402 elements changed. |

In PF14 the adjoint spends 5.4 ms in the three bias-gradient seed kernels (`_7_a`, `_8_a`, `_9_a`, 1.8 ms each) and 2.2 ms in the output layer kernel. These are the next targets.

A first try with `gate = true` and cuBLAS on failed. The first-layer gemm (18 rows, 65536-long sum) returned `CUBLAS_STATUS_NOT_INITIALIZED` (PF11, PF12). The job logs warn that `libcublasLt` and `libcusparse` load from a system path (`/softs/nvidia/hpc_sdk/...`). I did not investigate this. The PF14 test therefore changes two things at once: the gate and the cuBLAS route.

## Fix in v0.10.0 (PF22 to PF26)

Two changes in `src/STADE.jl`. Details are in `claude/plan-contraction-gate.md` and in the manual (IV.15).

1. The gate counts the split of the sum for every adjoint contraction group. Before, a group with a bias-gradient atomic add did not count it. The switch `STADE_TILE_GATE=0` restores the old rule.
2. The seed kernel of a group has a block-private variant (shared memory) when its bias arrays are small. This keeps mpnn_gather as fast as before.

The cuBLAS error (PF21) comes from the cluster environment and not from STADE. The job library path has `libcublasLt.so.12` from `/softs/nvidia/hpc_sdk/Linux_x86_64/24.1/math_libs/lib64`. With these entries removed from `LD_LIBRARY_PATH`, all 19 tested shapes pass (the shapes of 17 and 18 rows with a 65536-long sum fail with the system path). The jobs below ran with the cleaned path. The fix for other jobs is in `cluster_env.sh` of the login node.

| Job | Size | Rule | Adjoint | Loss | Largest relative error |
|---|---|---|---|---|---|
| PF24 | nb=65536, n_h=128 | `STADE_TILE_GATE=0` (old) | 85.93 ms | 1.96 ms | 1.8e-14 |
| PF23 | nb=65536, n_h=128 | new (default) | 12.94 ms | 1.96 ms | 2.0e-14 |
| PF26 | nb=32768, n_h=256 | old | 14.70 ms | 2.47 ms | 9.2e-15 |
| PF25 | nb=32768, n_h=256 | new | 12.30 ms | 2.48 ms | 9.0e-15 |

The old rule gives the time of PF6 again (85.93 ms against 85.94 ms), so the switch restores the old code. All runs changed 363402 (n_h=128) or 300810 (n_h=256) elements.

Kernels of the kit with a changed route (PF20 before the seed kernel, PF22 after it, config C is the old rule and config O is the new rule, V100, median):

| Kernel and size | Old rule | New rule |
|---|---|---|
| mpnn_gather 1e5 | 2.73 ms | 2.79 ms |
| mpnn_gather 1e6 | 26.97 ms | 25.53 ms |
| transformer_block d512 T512 | 3.66 ms | 3.67 ms |
| transformer_block d1024 T1024 | 22.14 ms | 22.13 ms |
| transformer_block d2048 T1024 | 66.73 ms | 66.73 ms |

With the new rule alone (PF20, before the private seed kernel) mpnn_gather at 1e5 took 4.94 ms (1.8 times slower), and at 1e6 the cuBLAS error stopped the run. The private seed kernel and the cleaned library path removed both.

The files are in `benchmarks/contraction_gate/results/`. `make_fm_job.jl` and `wrap_clean_ld.py` in `benchmarks/contraction_gate/` build the jobs PF23 to PF26.

## Remaining gap (PF30, PF31)

PF30 repeats the profile of PF9 with STADE v0.10.3 (V100, nb=65536, n_h=128, device time per call, sum of 5 runs divided by 5).
The adjoint takes 13.08 ms and the loss takes 1.95 ms (6.7 times).

| Part of the adjoint (PF30) | Time |
|---|---|
| 3 bias-gradient seed kernels (`fm_loss_b_7_a`, `_8_a`, `_9_a`), 1.77 ms each | 5.30 ms |
| cuBLAS gemm kernels (5 kernel types, 12 calls per run) | 4.61 ms |
| Output layer kernel (`fm_loss_b_6_p`) | 2.19 ms |
| All other kernels | 0.98 ms |

The loss takes 1.02 ms in its 3 gemm calls, 0.36 ms in the output layer kernel and 0.51 ms in 3 activation kernels.

### Cause of the seed kernel time

Each seed kernel has 8.4 million threads. Each thread adds one value to one of 128 bias-gradient slots. That is 65536 atomic adds on each address.
STADE has a shared-memory variant for such a kernel (`_a_p`). The host test refuses it here. A bias array with one add per thread needs 4 threads per element. The array has 128 elements, so a block needs 512 threads. The kit uses 256.
The profile shows the plain kernel name (`..._7_a_`) and confirms the refusal.

### Test of the cause (PF31)

PF31 times the same adjoint with text patches of the generated code. STADE.jl is not changed. Each variant ran 21 times after a warm-up (median, CUDA events around the host function). All gradients agree with the default to 1.4e-14 (relative to the largest element).

| Variant | Adjoint | Times the loss (1.95 ms) | Largest relative difference to the default |
|---|---|---|---|
| Default (256 threads per block) | 12.46 ms | 6.4 | 0 |
| Rule relaxed to 1 thread per element | 10.10 ms | 5.2 | 1.4e-14 |
| 512 threads per block | 9.95 ms | 5.1 | 1.3e-14 |
| 1024 threads per block | 9.51 ms | 4.9 | 1.2e-14 |

The shared-memory variant removes part of the cost only. A block of 256 threads still flushes 128 slots, so the global atomic adds fall by a factor of 2. A block of 1024 threads falls by a factor of 8.
The time of the adjoint at 9.5 ms is about 4.9 times the loss. The floor is near 4 to 5 ms, from the gemm calls alone (4.6 ms).

### Change in v0.10.5 (PF32, FMP4)

STADE v0.10.5 lowers the number of block threads per element for a straight-line bias array from 4 to 2. The switch `STADE_PRIVATE_STRAIGHT=4` (or the backend key `private_straight = 4`) restores the old rule. PF32 times both rules in one job (same V100, median of 21 runs, gradients compared with the old rule).

| Variant (PF32) | Adjoint (median) | Adjoint (minimum) | Largest relative difference to the old rule |
|---|---|---|---|
| Old rule (4 threads per element) | 13.23 ms | 12.39 ms | 0 |
| New rule (2 threads per element) | 10.66 ms | 10.10 ms | 1.5e-14 |
| New rule, 1024 threads per block | 9.47 ms | 9.42 ms | 1.2e-14 |

The new rule is 19 % faster by the median and 18 % by the minimum. The medians of PF31 and PF32 differ by 6 % for the old rule, so the V100 timing has this spread.
FMP4 ran the GPU parity of `fm_loss` with `n_h` = 93, `n_f` = 102 and `nb` = 105. The bias arrays have 93 elements, so only the new rule takes the private seed kernel. All 4 checks passed (adjoint and HVP, CUDA and JACC). The adjoint changed 404583 elements and the HVP changed 809916 elements. The largest relative error against the CPU is 2.0e-11 for the adjoint and 9.3e-9 for the HVP. The CPU result and the device result differ from the truth by about the same amount (the baseline is a finite difference), so the checks passed through the truth value.
The kit kernels `mlp3_push`, `mpnn_gather` and `transformer_block` have the new host test in their generated code. Their arrays have 16, 64 or at least 1024 elements at the benchmark sizes. Both rules give the same launch there, so they were not timed again.

### Change in v0.10.7 (PF33, KT1, KT2, FMP5)

STADE v0.10.7 caps the blocks of a private seed launch at 5120. The private kernel now loops over tiles with a grid stride. Each block adds into its shared copy for many tiles and flushes the copy once. The switch `STADE_PRIVATE_BLOCKS=n` (or the backend key `private_blocks = n`) sets the cap. `0` means no cap (the launch of v0.10.6).
PF33 times the `fm_loss` adjoint (V100, nb=65536, n_h=128, median of 21 runs, gradients compared with the uncapped run, `make_cap_job.jl`).

| Cap (blocks) | Adjoint (median) | Adjoint (minimum) | Largest relative difference to the uncapped run |
|---|---|---|---|
| none | 9.790 ms | 9.721 ms | 0 |
| 320 | 9.513 ms | 9.103 ms | 9.0e-15 |
| 640 | 9.091 ms | 9.076 ms | 9.5e-15 |
| 1280 | 9.494 ms | 9.074 ms | 1.0e-14 |
| 2560 | 9.063 ms | 9.018 ms | 8.9e-15 |
| 5120 | 9.039 ms | 8.979 ms | 1.2e-14 |

The cap of 5120 is 7.7 % faster by the median and 7.6 % by the minimum. The adjoint takes 4.6 times the loss (9.04 and 1.95 ms). The 1024-thread blocks of PF32 gave 9.47 ms. The cap gives 9.04 ms with blocks of 256 threads.
The cap changes the launch of 7 kit kernels (the generated text of `conv3x3`, `conv3x3w`, `mlp3`, `mlp3_push`, `mpnn_gather`, `transformer_block` and `unet2` differs). KT1 timed 5 of them at all sizes with the cap of 2560 and without a cap (same job, same V100). The adjoint times of the capped run are 0.999 to 1.015 times the uncapped times at all 14 benchmark sizes. The largest is `mpnn_gather` at 1e6 (see below). The sizes called `tiny` (0.03 to 0.5 ms) differ by up to 6 %, which is the noise of such short runs.
KT2 timed `mpnn_gather` at 1e6 with other caps: no cap 27.09 ms, cap 5120 27.41 ms (+1.2 %), cap 2560 27.49 ms (+1.5 %), cap 1280 28.17 ms (+4.0 %). This is why the default is the high cap of 5120. `mpnn_gather` loses about 1 % and `fm_loss` gains 8 %.
FMP5 ran the GPU parity of `fm_loss` (adjoint and HVP, CUDA and JACC, `n_h` = 93) with `STADE_PRIVATE_BLOCKS=2` set in the job. All 4 checks passed with the same errors as FMP4. The job does not show that the cap was active in the generated code. PF33 shows it (the generated text differs and the gradients agree at nb=65536 with 6 caps). The CPU shim runs the loop with 3 and 2 blocks over 13 and 113 tiles (`validate_seed_private.jl`).

### Profile after v0.10.7 (PF34)

PF34 repeats PF30 with STADE v0.10.7 (V100, nb=65536, n_h=128, device time per call). The adjoint takes 9.28 ms (13.08 ms in PF30) and the loss takes 1.95 ms. The ratio is 4.8 (6.7 in PF30).

| Part of the adjoint | PF30 (v0.10.3) | PF34 (v0.10.7) |
|---|---|---|
| 3 bias-gradient seed kernels (`fm_loss_b_7_a`, `_8_a`, `_9_a`) | 5.30 ms | 1.91 ms (0.77, 0.57, 0.57) |
| cuBLAS gemm kernels (5 types, 12 calls per run) | 4.61 ms | 4.60 ms |
| Output layer kernel (`fm_loss_b_6_p`) | 2.19 ms | 1.79 ms |
| All other kernels | 0.98 ms | 0.99 ms |

- The seed kernels dropped by 3.4 ms. They are now the private kernels (`_a_p`) with 5120 blocks of 256 threads. Each seed kernel moves 4 arrays of 67 MB (it reads the pre-activation sum and the adjoint, and it writes the product gradient and a zero). This is 0.34 ms at the measured bandwidth (PS1). The first version of this text said 0.08 ms. That count was wrong, because it counted one array. See the section on the seed kernel test below.
- The gemm calls take half of the adjoint (4.6 ms). They are the same calls as before and STADE cannot change them. The loss takes 1.02 ms in the 3 forward calls.
- The output layer kernel is the largest part that STADE can still change (1.79 ms against 0.36 ms in the loss). The weight gradient `w4b` (2 x 128, sum over 65536 rows) is a product with a long sum. The next section tests a split of the loop to send it to cuBLAS. The test did not give a gain.

### Test of a split output layer (PF35, PF36)

`fm_loss_split.jl` has the same loss with the output layer in its own loop. The loop writes the network output to a new scratch array `vo` (length 2 * nb). A second loop adds the squared errors. The output layer then has the same form as a hidden layer. `check_fm.jl fm_loss_split.jl` passes all 16 checks (loss to 1.7e-16 against the reference, all gradients against central differences).

PF36 (built by `make_split_job.jl`) times three forms in one V100 job, in the same session (V100, nb=65536, n_h=128, median of 30 runs in ms). The code of STADE is the same as in v0.10.7. PF35 is the first version of the job with two forms. It gives the same order.

| Form | Adjoint (PF36) | Adjoint (PF35) | Loss (PF36) |
|---|---|---|---|
| fused (`fm_loss.jl`) | 9.03 | 9.44 | 1.89 |
| split, default cuBLAS threshold | 9.68 | 9.69 | 1.91 |
| split, cuBLAS threshold 4e6 | 9.47 | not run | 1.67 |

The gradients of the three forms agree to 1.3e-15.

- The split form is slower than the fused form (7 % in PF36 and 2.6 % in PF35). The split form has one more kernel (0.35 ms) and the kernel of the output layer adjoint (`fm_loss_b_8_p`) still takes 2.0 ms.
- The cause is in the generated host code. The route of the contraction needs each side of the product to be 16 wide or more (`min(cmin, 16)` in `cgen_contraction_emit`). The output layer has 2 outputs, so the route does not start. The kernel with block-private atomic adds runs instead.
- The default work threshold of cuBLAS (6.7e7) is a second reason. The output layer has 128 * 2 * 65536 = 1.7e7. With the threshold at 4e6 the forward product of the output layer goes to cuBLAS. The loss gets 12 % faster (1.89 to 1.67 ms). The adjoint still does not use cuBLAS for the output layer.
- A gain needs a change in STADE: a cuBLAS-only route for a product with a narrow side (2 to 15). The tile twin must not run for such a product. The estimate stays at about 1.4 ms (15 % of the adjoint). This is an estimate and not a measurement.
- Job to job, the fused adjoint differs by 4.6 % (9.44 and 9.03 ms). Compare only the forms inside one job.

### Test of the seed kernel (PS1, PS2, PS3)

PS1 and PS2 time hand copies of a seed kernel (`make_seed_job.jl`, V100, 8.4 million elements, 5120 blocks of 256 threads, median of 50 runs in ms). The variants are:

| Variant | tanh layer | SiLU layer |
|---|---|---|
| A: as generated (one shared atomic add per element) | 0.69 | 0.67 |
| B: A without the atomic add | 0.68 | 0.65 |
| C: register accumulation | 0.70 | 0.35 |
| D: the same loads and stores, no activation, no atomic add | 0.34 | 0.34 |
| E: A with one element per thread (no block cap) | 0.94 | 0.87 |

- The shared atomic add costs nothing (A and B are equal). The cost is the arithmetic of the activation and the index (the generated kernel does `div` and `mod` of 64-bit integers). The tanh in double precision adds 0.35 ms to the memory bound.
- The SiLU copy with register accumulation (C) reaches the memory bound (0.35 ms). I do not know why B, which has less work, is not as fast as C. Registers and local memory are the same in A, B and C (46 registers). A second pass in the reverse order gives the same times, so the cause is not the order of the runs.
- E confirms the block cap of v0.10.7: without it, the kernel is 35 % slower.

PS3 patches the three generated seed kernels of the real adjoint with the register accumulation of C (`regacc_patch` in `make_regacc_job.jl`). The gradients agree to 1.1e-15. The adjoint does not change: 9.03 ms generated and 9.04 ms patched (median of 30 runs, the same job). The seed kernels take 0.56 ms (SiLU) and 0.74 ms (tanh) in both. The gain of the hand copy does not appear in the real kernel. So an engine change for the seed kernel has no gain to show, and I did not make one.

### What is left

1. Done in v0.10.7 (PF33). The seed kernels now take 1.91 ms together (PF34).
2. The output layer kernel (1.79 ms against 0.36 ms in the loss). The split of its loop alone does not help (PF35, PF36). The adjoint needs a cuBLAS-only route for a product with a side of 2 to 15. The route must also apply a lower work threshold to this product. This is a change in `cgen_contraction_emit` and in the cuBLAS plan. It needs sabotage tests and the corpus.
3. Done: the cap of v0.10.7 was timed on the other kit kernels (KT1, KT2). `mpnn_gather` at 1e6 loses 1.2 %.
4. The seed kernels (1.91 ms together) are at 1.6 to 2.2 times the memory bound (0.34 ms each). Register accumulation does not help (PS3). The tanh kernel is slower by the cost of the double precision tanh. The cause of the 0.77 ms of the first seed kernel against 0.57 ms is not known. It is the tanh layer, so the cost of tanh explains it.

## Comparison with JAX (JX1)

JX1 times the gradient of the same loss in STADE v0.10.5 (CUDA adjoint) and in JAX 0.12.0 (float64, `jax.jit` of `jax.grad`). The reference is `fm_jax.py`. The job is built by `make_jax_job.jl`. The V100 is the same one for both. The timer is the same: the host clock around one call and a device synchronization, 5 warm-up calls, then 30 timed calls, median. STADE resets its gradient buffers before each call, outside the timer. JAX needs no reset.
JAX gives two gradients. `grad all` has the 12 inputs of the STADE adjoint (the batch and the time as well). `grad weights` has the 8 weights only, which a training step needs.

| nb | n_h | STADE loss | JAX loss | STADE adjoint | JAX grad all | JAX grad weights | Adjoint / JAX all | Adjoint / JAX weights |
|---|---|---|---|---|---|---|---|---|
| 8192 | 64 | 0.186 ms | 0.383 ms | 0.988 ms | 0.833 ms | 0.756 ms | 1.19 | 1.31 |
| 65536 | 128 | 1.960 ms | 2.642 ms | 9.451 ms | 6.800 ms | 6.085 ms | 1.39 | 1.55 |
| 262144 | 128 | 6.550 ms | 9.055 ms | 33.910 ms | 22.370 ms | 21.292 ms | 1.52 | 1.59 |
| 65536 | 256 | 4.849 ms | 5.839 ms | 23.738 ms | 14.887 ms | 14.404 ms | 1.59 | 1.65 |

- The STADE adjoint is 1.2 to 1.6 times the time of the JAX gradient with all inputs, and 1.3 to 1.65 times the time of the JAX gradient with weights only.
- The STADE loss is faster than the JAX loss at all 4 sizes (0.49, 0.74, 0.72 and 0.83 of the JAX time).
- The JAX gradient takes 2.2 to 2.6 times its loss. The STADE adjoint takes 4.8 to 5.3 times its loss. This ratio is the part of the gap that STADE can still reduce (see "What is left").
- The gradients agree. At the first size (nb=8192, n_h=64) the largest relative difference between STADE and JAX is 1.6e-15 over all 12 gradients. The reference was also compared with the STADE CPU adjoint on a small case before the job (below 1e-15).
- The adjoint divided by the loss was about 44 in v0.9.x. It is now 4.8 to 5.3 for STADE, against 2.2 to 2.6 for JAX. No JAX time existed before JX1, so the gap with JAX was not known earlier.

Limits of this comparison:
- JAX uses the XLA fusion of the whole graph. The two timers include the launch time of the host. The inputs of STADE are copied back before each call, and this can change the cache state (the same limit as in `../stade_vs_jax/PROCEDURE.md`).
- One V100, one run of the job. The spread between the 25 % and 75 % quantiles of the STADE adjoint is below 1 % of the median. The spread between two jobs that run in sequence is 0.3 % or less (JX2 and JX3). Jobs at different times differ by up to 5.5 % (JAX at the kit size, JX1 against JX2).
- n_f is 8 in all cases. The inputs are random values. No model was trained.

### Repeat on v0.10.7 (JX2, JX3)

JX2 and JX3 run the same job as JX1 (same builder, same cases) with STADE v0.10.7 (the job records the version of `Project.toml`). The two jobs ran one after the other on the same V100 model. Times are medians in ms.

| nb | n_h | STADE loss | JAX loss | STADE adjoint (JX2, JX3) | JAX grad all (JX2, JX3) | Adjoint / JAX all | Adjoint / JAX weights |
|---|---|---|---|---|---|---|---|
| 8192 | 64 | 0.186 | 0.386, 0.384 | 0.999, 1.002 | 0.854, 0.860 | 1.17 | 1.29, 1.30 |
| 65536 | 128 | 1.963 | 2.673, 2.650 | 8.997, 9.002 | 6.429, 6.419 | 1.40 | 1.49, 1.48 |
| 262144 | 128 | 6.546, 6.550 | 9.047, 9.055 | 31.06, 31.12 | 22.39, 22.37 | 1.39 | 1.46 |
| 65536 | 256 | 4.844, 4.843 | 5.804, 5.803 | 22.65, 22.64 | 14.86, 14.85 | 1.52, 1.53 | 1.58 |

- The two repeats differ by 0.3 % or less for STADE and 0.2 % or less for JAX. This is the spread between two jobs that run in sequence.
- JX1 against JX2: the STADE adjoint is 4.8 % faster at the kit size (9.451 to 8.997 ms), 8.4 % faster at nb=262144 (33.91 to 31.06 ms) and 4.6 % faster at n_h=256 (23.74 to 22.65 ms). It is 1.1 % slower at the smallest size (0.988 to 0.999 ms).
- JAX itself is 5.5 % faster at the kit size in JX2 and JX3 than in JX1 (6.800 to 6.429 ms) and unchanged at the other sizes. So the ratio to JAX at the kit size stays at 1.40 (1.39 in JX1). The spread between jobs that run at different times is up to 5.5 %, and the table of JX1 has this margin.
- The ratios to JAX at the other sizes fell: 1.52 to 1.39 at nb=262144 and 1.59 to 1.52 at n_h=256.
- The loss of STADE is faster than the loss of JAX at all 4 sizes (0.48, 0.73, 0.72 and 0.83 of the JAX time). The adjoint divided by the loss is 4.6 to 5.4 for STADE and 2.2 to 2.6 for JAX.
- The gradients agree with JAX: the largest relative difference at the first size is 1.9e-15 (JX2) and 2.1e-15 (JX3).

## Training on a toy data set (TR1)

TR1 trains the flow-matching model with generated CUDA code only. `make_train_job.jl` builds the job. The V100 runs it in one job (v0.10.10 of STADE).

- **Data:** 8 Gaussians on a ring (radius 2, standard deviation 0.1). The device creates a new batch in each step with the random number generator of CUDA.jl. The noise and the times come from the same generator.
- **Model:** the network of `fm_loss.jl` (3 hidden layers of width 128, 8 time frequencies).
- **Step:** the adjoint of `fm_loss.jl` (batch 8192) gives the gradient. `adam_step.jl` updates the 8 parameter arrays. The learning rate falls from 2e-3 to 1e-4 in a linear way. There are 10000 steps and they take 50 s (this time includes the compile of the kernels).
- **Sampling:** `fm_sample_step.jl` makes 100 Euler steps from noise. The sample is 16384 points.

| Samples from | Within 0.3 of a mode | Mean distance to the nearest mode | Smallest and largest share of a mode |
|---|---|---|---|
| the data (reference) | 98.8 % | 0.127 | 0.122 and 0.130 |
| the untrained network | 5.1 % | 0.964 | 0.122 and 0.130 |
| the trained network | 97.8 % | 0.126 | 0.122 and 0.128 |

- The loss on a fixed batch falls from 3.04 to 1.82. The loss does not go to zero, because the flow-matching loss has a lower bound above zero.
- The trained network puts nearly all samples at a mode and covers all 8 modes in equal shares (1/8 is 0.125). The untrained network does not.
- The loss curve is flat after step 500 (1.76 to 1.87 for each batch). The noise comes from the batch.
- This shows that the gradient of STADE, the Adam kernel and the sampler work together on the GPU. TR2 below compares the result with a model that JAX trains.
- Time per step: the 5.0 ms per step of TR1 included the compile of the generated kernels (the clock started before the first step). TR2 measures the time after a warm-up. Use the times of TR2.

## Training in STADE and in JAX (TR2, PF37)

TR2 trains the same task in JAX 0.12.0 (float64) and in STADE (v0.10.10 code, generated CUDA) in one V100 job. `make_train_compare_job.jl` builds the job. `fm_jax_train.py` is the JAX program.

- **Same:** the model (3 hidden layers of width 128, 8 time frequencies), the data (8 Gaussians on a ring), the batch (8192), the 10000 steps, the Adam formulas, the learning-rate schedule, the sampler (100 Euler steps, 16384 points) and the metrics.
- **Not the same:** each framework uses its own random numbers, so the initial weights and the batches differ. The runs are not step for step the same. Three seeds (7, 8, 9) run in each framework.
- **JAX step:** one `jax.jit` function draws the batch, computes the gradient of the weights and does the Adam update.
- **STADE step:** the batch draw (7 small device operations), the reset of the adjoint arrays, the adjoint kernel and 8 Adam launches. All are separate launches.
- **Clock:** it starts after a warm-up step (compile) and stops after a device synchronization.

| | JAX | STADE |
|---|---|---|
| Samples within 0.3 of a mode (3 seeds) | 97.4 %, 97.6 %, 97.6 % | 97.6 %, 97.8 %, 97.9 % |
| Data (reference) | 98.8 % | 98.8 % |
| Mean distance to the nearest mode (data 0.126) | 0.125 to 0.126 | 0.124 to 0.126 |
| Smallest and largest share of a mode (1/8 is 0.125) | 0.115 and 0.130 | 0.121 and 0.132 |
| Loss at step 500 and at step 10000 (seed 7) | 1.78 and 1.84 | 1.78 and 1.81 |
| Time per step | 1.15 ms (1.11 to 1.18) | 2.34 ms (2.29 to 2.37) |

- **Quality:** the two frameworks give the same quality. The differences between them are smaller than the differences between seeds.
- **Time:** the STADE step takes 2.0 times the time of the JAX step.

Parts of the STADE step (seed 7, median of 30 calls, in ms): adjoint 1.99, reset of the adjoint arrays 0.17, Adam 0.05, batch draw 0.06. The sum is 2.27 and the measured step is 2.34. The adjoint takes 85 % of the step. JAX needs 1.17 ms for the gradient alone, so its batch draw and its Adam update cost almost nothing inside the fused function. The STADE overhead outside the adjoint is 0.28 ms. The rest of the gap is the adjoint (1.99 against about 1.17 ms).

PF37 profiles the adjoint at this size (V100, batch 8192, width 128, device time per call in ms). The total is 1.99 ms in 45 launches, and the loss alone takes 0.27 ms. The profile gives:

| Part | Time |
|---|---|
| cuBLAS gemm kernels | 0.92 |
| Output layer kernel (`fm_loss_b_6_p`) | 0.35 |
| 3 seed kernels (`_a_p`) | 0.38 |
| Tile kernels of the first layer and small kernels | 0.34 |

- The adjoint is 7.3 times the loss at this size (4.8 at batch 65536).
- The output layer kernel is 18 % of the adjoint. It is 2 outputs wide, so it does not use cuBLAS (see "Test of a split output layer"). The loss needs 0.03 to 0.05 ms for the same layer.
- JAX takes 1.17 ms for the gradient. The cuBLAS kernels alone take 0.92 ms in STADE. So the part of STADE that is not cuBLAS (1.07 ms) is about 3 times the equivalent part of JAX, if JAX uses the same gemm time. I did not measure the kernels of JAX.

### Profile of JAX at the training size (PJ1)

PJ1 profiles the JAX gradient and the JAX training step at batch 8192 and width 128 on the V100 (`fm_jax_profile.py`, `make_jax_profile_job.jl`). The profile uses `jax.profiler.trace`. The program reads the device plane of the trace (20 calls, device time per call). JAX 0.12.0, float64. The numbers can be compared with PF37 (STADE, same size). They come from two separate jobs.

| Part (device time per call, ms) | JAX gradient | STADE adjoint (PF37) |
|---|---|---|
| Total | 1.21 (33 kernels) | 1.99 (45 launches) |
| cuBLAS kernels (gemm, split-k reduction, scaling) | 0.90 | 0.92 |
| All other kernels | 0.31 | 1.07 |

- The gemm time is the same in both. JAX calls cublasLt (`__cublas$lt$matmul`, 11 calls) and gets the same dgemm kernels as STADE. The gap is not in the matrix products.
- JAX needs 12 fused kernels for the rest. The largest are two `loop_divide_exponential_fusion` calls (0.104 ms together), two `input_add_reduce_fusion` calls (0.094 ms, a reduction fused with the elementwise part), `wrapped_tanh` (0.033 ms) and one `input_multiply_reduce_fusion` call (0.032 ms). The other 8 kernels take 0.04 ms together.
- STADE spends the 1.07 ms in three groups. The output layer kernel takes 0.35 ms (JAX does this layer with its gemm calls). The three seed kernels take 0.38 ms. The tile kernels of the first layer and the small kernels take 0.34 ms (JAX needs about 0.04 ms for the equivalent work).
- Each seed kernel of STADE takes 0.12 to 0.13 ms. JAX takes about 0.1 ms for a SiLU layer (an elementwise kernel plus a reduction kernel) and 0.065 ms for the tanh layer. So the seed kernels are close to JAX (0.38 against about 0.27 ms) and are not the main gap.
- The whole JAX training step has 47 device events and 1.27 ms of device time. The batch draw and the Adam update take about 0.06 ms inside it. The measured step is 1.15 ms (TR2). The profile adds some time.

Where the 1.2 ms difference per step comes from (STADE 2.34 ms against JAX 1.15 ms in TR2):

| Part | Estimate (ms) |
|---|---|
| Output layer kernel (JAX: inside the gemm calls) | 0.3 |
| Tile kernels of the first layer and small kernels | 0.3 |
| Seed kernels | 0.1 |
| Reset of the adjoint arrays, Adam and batch draw (JAX fuses them into the step) | 0.2 |
| Rest (launch gaps, other) | 0.3 |

This split is an estimate. The measured difference is 1.19 ms. I did not measure the last row.

Three changes follow from the profile. None of them needs a new idea:
1. The first layer has 8192 x 128 x 18 = 1.9e7 products. This is under the default cuBLAS work threshold (6.7e7), so STADE uses its tile kernels. A lower threshold (`cublas = 4_000_000` in `stade_cuda_file`) sends them to cuBLAS. This needs no change in `STADE.jl`. It needs a measurement of the training step.
2. The reset of the adjoint arrays (0.17 ms) fills 6 scratch arrays. The adjoint kernels set the scratch adjoint arrays to zero when they read them (`h3b[idx] = 0.0`), so the caller can keep them at zero and fill only the gradient arrays. This needs a check that the gradients stay the same over several calls.
3. The output layer needs the narrow-product route (see "Test of a split output layer").

### Test of the first two changes (TR3, TR4)

`make_train_variants_job.jl` builds two jobs. Both compare four variants of the STADE training step (V100, batch 8192, width 128, seed 7). The generated code of the adjoint is the same in all variants. JAX runs in the same job as a reference.

| Variant | Reset of the adjoint arrays | cuBLAS work threshold |
|---|---|---|
| V0 | full (as in TR2) | 6.7e7 (default) |
| V1 | lean: only the gradient arrays, the loss, its seed and the adjoint of the input features | 6.7e7 |
| V2 | full | 4e6 (`cublas = 4_000_000`) |
| V3 | lean | 4e6 |

- **Gradients (TR3):** three consecutive adjoint calls on one fixed batch give the same gradients in V0, V1 and V2. The largest relative difference is 2.6e-15 (TR3) and 3.9e-15 (TR4). The lean reset starts each call from the state of the call before. So the adjoint kernels do set the scratch adjoint arrays back to zero, as the PJ1 section says.
- **Training (TR3):** the four variants of 10000 steps give the same loss curve and the same samples (97.6 % within 0.3 of a mode, mean distance 0.1260).
- **Time of the first run (TR3):** the single run of each variant gave 2.35, 2.19, 2.26 and 2.29 ms per step. The adjoint kernel of V0 and V1 is the same code, but the parts gave 2.15 and 1.90 ms. So one run per variant is not enough. The first variant in the job is slower.
- **Time with rotating blocks (TR4):** the job times blocks of 500 steps, 10 rounds, and each variant takes each position. The blocks of one variant differ by 1 % or less.

| Variant | Median time per step (ms) | Against V0 |
|---|---|---|
| V0 (baseline) | 2.380 | |
| V1 (lean reset) | 2.284 | -4.0 % |
| V2 (cuBLAS threshold 4e6) | 2.368 | -0.5 % |
| V3 (both) | 2.301 | -3.3 % |
| JAX (the same job, 10000 steps) | 1.163 | |

- **Lean reset:** the gain is 0.10 ms per step. This is the 0.1 ms that the PJ1 section expected. The caller does the change. It does not need a change in `STADE.jl`.
- **Lower threshold:** no gain (0.01 ms). The first layer products (N = 18) are no faster in cuBLAS than in the tile kernels. A lower default is not justified by this test.
- **V3 against V1:** V3 is 0.017 ms slower. The threshold change does not add to the lean reset.
- **Ratio to JAX:** the best variant (V1) takes 1.96 times the JAX step (1.97 in the first version of this measure). Most of the gap is in the adjoint (about 1.9 ms against 1.17 ms for JAX). The output layer kernel (0.35 ms) is the largest part that is left (change 3 of the PJ1 section).

### Forward pass and backward pass at the training size (JX4)

JX4 is the job of JX2 with one case, the size of the training run (batch 8192, width 128, 8 frequencies). It runs STADE v0.10.14 and JAX 0.12.0 on the V100. Times are medians in ms.

| | STADE | JAX | STADE / JAX |
|---|---|---|---|
| Forward pass (loss only) | 0.284 | 0.468 | 0.61 |
| Gradient of all 12 inputs | 2.049 | 1.208 | 1.70 |
| Gradient of the 8 weights | 2.049 (the adjoint gives all 12) | 1.130 | 1.81 |
| Gradient divided by the forward pass | 7.2 | 2.6 (all 12) | |

- The forward pass of STADE is 1.65 times faster than the forward pass of JAX. The gradients agree to 3.6e-15.
- The backward pass is the whole gap. If the forward pass is taken out, STADE needs about 1.77 ms and JAX about 0.66 ms (2.7 times). This is a rough split: the forward pass inside the gradient of JAX is not the same kernel as its stand-alone forward pass.
- Both frameworks spend 0.9 ms in cuBLAS in the gradient (PF37, PJ1). The difference is in the other kernels (1.07 ms against 0.31 ms).
- The ratio falls when the batch grows (JX2 and JX3: 1.40 at batch 65536 and width 128, 1.39 at batch 262144). The gap at the training size is mostly a cost that does not grow with the batch.

## Time and memory with the full protocols (S0full)

Job S0full ran on the V100 (krakengpu1) with STADE v0.10.19 (commit 6666ac8d, clean tree). It used the runtime protocol and the memory protocol v2 of `stade_vs_jax/PROCEDURE.md`. It made 44 runs and had 0 failed checks. `fm_mem_report.py` made the tables. The full tables are in `S0_tables.md`.

### Time (median of 30 timed calls, host clock with device synchronization)

| Size (batch, width) | STADE primal | JAX primal | STADE adjoint | JAX adjoint, same outputs | Gap of the adjoint |
|---|---:|---:|---:|---:|---:|
| 8192, 64 | 0.200 | 0.400 | 0.957 | 0.917 | 1.04 |
| 8192, 128 | 0.433 | 0.446 | 1.924 | 1.259 | 1.53 |
| 65536, 128 | 2.148 | 3.912 | 8.942 | 8.340 | 1.07 |
| 65536, 256 | 4.942 | 5.794 | 22.551 | 16.232 | 1.39 |
| 262144, 128 | 6.598 | 9.116 | 31.029 | 25.284 | 1.23 |

- The STADE primal is faster than JAX at all five sizes. The geometric mean of the gap is 0.70.
- The STADE adjoint is slower than JAX at all five sizes. The geometric mean of the gap is 1.24.
- The JAX function in this job returns the scratch arrays `feat`, `h1`, `h2` and `h3` (as the STADE kernel does). The earlier jobs JX2 to JX4 differentiate the loss only. The gap to that loss-only JAX gradient is larger (1.11 to 1.59).
- The STADE adjoint matches the earlier jobs within 1 % at three sizes. It is 4.5 % lower at 8192 x 64 and 6.1 % lower at 8192 x 128. The second value is above the 5 % noise limit of the protocol. A repeat of the time phase is open. Job RX_envAB repeats the adjoint time with another harness (see the Reactant section).

### Memory (exact readings in MB)

The old STADE reading sums the live inputs and every allocation of one call. The live reading takes the live peak of the temporary arrays (configs K and L). Control W gives the cumulative sum in all five sizes. The live reading is therefore valid.

| Size (batch, width) | STADE old | STADE live | JAX peak | JAX footprint | Gap (live) |
|---|---:|---:|---:|---:|---|
| 8192, 64 | 53.5 | 36.7 | 140.5 | 58.9 | 0.26 to 0.62 |
| 8192, 128 | 121.0 | 70.7 | 182.5 | 113.6 | 0.39 to 0.62 |
| 65536, 128 | 1031.3 | 561.6 | 915.2 | 914.9 | 0.61 |
| 65536, 256 | 2039.6 | 1100.0 | 1789.4 | 1789.0 | 0.61 |
| 262144, 128 | 4123.6 | 2244.5 | 3653.8 | 3653.8 | 0.61 |

- The JAX peak holds the scratch space of the compiler. The JAX footprint is the live bytes before the first call, plus the output bytes, plus the temporary bytes of `memory_analysis()`. The gap is given as a range between the two readings.
- STADE uses 0.61 times the memory of JAX for the adjoint at the three large sizes. STADE keeps `feat`, `h1`, `h2` and `h3` on the device and JAX does not. The STADE reading is lower in spite of this.
- The driver readings (nvidia-smi) of the adjoint are within 3 % of JAX at the three large sizes (gap 1.03). The driver reading holds the cache of the allocator. It is not the exact need.
- For the primal at the largest size, STADE needs 1122 MB (live) and JAX needs 862 MB (footprint). The gap is 1.30.

## Data-parallel step with `stade_ddp` (DD5full, DV3full, JD2full, AR1 to AR3)

Part A of `../PLAN_scaling_and_enzyme.md` runs the step of the flow-matching model on several GPUs. `make_ddp_job.jl` builds the job. The input is `fm_loss.jl`, unchanged. `stade_ddp_file` with `per_sample = [:x0, :x1, :tt]` writes the code that zeroes the buffers and sums the gradients with `MPI.Allreduce!`. The step has five parts: draw a batch, reset the buffers, run the adjoint, sum the gradients and the loss, and update with Adam. `fm_ddp_report.py` makes the tables (`DD5_tables.md`, `DV3_tables.md`). `fm_ddp_compare.py` compares with JAX (`DD5_vs_JD2.md`).

Hardware: 4 A30 GPUs on two nodes (two GPUs for each node, linked with NVLink) for DD5full, and 2 V100 GPUs on two nodes for DV3full. MPI is Open MPI 4.1.7 (HPC-X) and it is CUDA-aware. A group is a set of ranks. P1 is one GPU. P2n is two GPUs of one node. P2x is two GPUs of two nodes. P4 is four GPUs.

### Checks

- **Gradient.** The summed gradient agrees with one adjoint call on the whole global batch. The largest relative error is 4.7e-15 in all groups on both machines (limit 1e-12).
- **Memory control M1.** A dummy array of 100 MB raises the live bytes by 100.0 MB in all cases.
- **Memory control M2.** The live bytes after 200 steps equal the live bytes after 10 steps in all cases. There is no leak.
- **Memory control M3.** The exact memory of a rank does not change from one GPU to four GPUs (0.0 %). The communication needs no extra device memory that the reading can see.

### Weak scaling on the A30 (local batch 8192, ms for each step, median of 10 rotating blocks of 500 steps)

| Width | P1 | P2n | P2x | P4 | Efficiency P2n | Efficiency P2x | Efficiency P4 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 | 1.898 | 2.372 | 2.651 | 3.765 | 0.80 | 0.72 | 0.50 |
| 512 | 7.390 | 9.047 | 10.355 | 11.908 | 0.82 | 0.71 | 0.62 |
| 1024 | 22.684 | 28.474 | 32.867 | 36.009 | 0.80 | 0.69 | 0.63 |

- The efficiency is the time of P1 divided by the time of the group. The spread of the blocks is below 5 % except at width 128 (7.6 %) and width 1024 (6.4 %). No trend with the position of the block exists.
- At widths 512 and 1024 the adjoint time does not change with the group (22.1 ms at width 1024). At width 128 it grows from 1.59 ms (P1) to 2.2 ms (P2n, P2x, P4). I did not find the cause. At widths 512 and 1024 the loss in efficiency comes from the `Allreduce`. At width 1024 it takes 6.6 ms (P2n), 11.6 ms (P2x) and 14.6 ms (P4). This is 22 %, 34 % and 39 % of the step.
- On the V100 (P2x only) the efficiency is 0.73, 0.70 and 0.68 for widths 128, 512 and 1024. The `Allreduce` takes 13.0 ms at width 1024 (33 % of the step).
- Strong scaling (global batch 32768) on the A30 gives a speedup of 2.0 (P2n) and 2.7 (P4) at width 1024. The efficiency of P2n is 1.00 at width 1024. The P1 reference has a superlinear cost at this batch, so read the speedup against the time of P1 with care.

### JAX on the same two A30 GPUs (JD2full)

JAX 0.12.0 runs the step in one process with `shard_map` over the two GPUs. The gradient is summed with `psum` (the check gives an error of 0 against two single-GPU gradients).

| Mode and width | STADE 1 GPU | STADE 2 GPUs | JAX 1 GPU | JAX 2 GPUs | STADE eff. | JAX eff. | STADE / JAX, 2 GPUs |
|---|---:|---:|---:|---:|---:|---:|---:|
| weak 128 | 1.898 | 2.372 | 0.548 | 1.031 | 0.80 | 0.53 | 2.30 |
| weak 512 | 7.390 | 9.047 | 4.371 | 4.591 | 0.82 | 0.95 | 1.97 |
| weak 1024 | 22.684 | 28.474 | 14.322 | 14.726 | 0.80 | 0.97 | 1.93 |
| strong 1024 | 98.247 | 48.974 | 56.824 | 29.287 | 1.00 | 0.97 | 1.67 |

- JAX hides the communication. Its weak efficiency at width 1024 is 0.97.
- The STADE step on one GPU is 1.6 times the JAX step at width 1024 and 3.5 times at width 128. These are step times (batch draw, reset, adjoint, Adam). The V100 comparison TR2 gave 2.0 at width 128. The A30 gap at width 128 is larger. I did not look for the cause.
- The two causes add up: the single-GPU step is slower, and the `Allreduce` is not hidden. At width 1024 STADE needs 1.93 times the time of JAX on two GPUs.

### Memory of one GPU, two GPUs, weak mode (MB, exact readings)

| Width | STADE live setup | STADE exact, old | JAX peak | JAX footprint | STADE old / JAX peak | STADE old / JAX footprint |
|---:|---:|---:|---:|---:|---:|---:|
| 128 | 54.5 | 121.9 | 156.0 | 53.2 | 0.78 | 2.29 |
| 512 | 221.5 | 523.7 | 307.2 | 227.1 | 1.71 | 2.31 |
| 1024 | 473.5 | 1077.8 | 689.7 | 504.5 | 1.56 | 2.14 |

- The STADE reading is the old reading (live setup plus all bytes that one step allocates). It is an upper bound. The live peak of the temporary arrays was not measured in this job.
- The JAX peak holds the scratch space of the compiler. The JAX footprint is the smallest reading. The gap is therefore a range: 0.78 to 2.29 at width 128, and 1.56 to 2.14 at width 1024.
- STADE keeps `feat` and the six arrays `h1`, `h1b`, `h2`, `h2b`, `h3`, `h3b` on the device. JAX does not keep them. At width 1024 these arrays are about 400 MB.

### Cause of the `Allreduce` time (AR1 to AR3)

AR1 to AR3 time `MPI.Allreduce!` alone on the same ranks. The nine calls of the generated code carry 17.0 MB at width 1024.

- **No staging gain.** A copy to the host, an `Allreduce` of the host array and a copy back (7.0 ms at P2n) cost the same as the call on the device arrays (6.8 to 7.8 ms).
- **Low rate.** The host-array `Allreduce` of 17 MB needs 3.1 ms at P2n (5.4 GB/s). The two GPUs of a node share NVLink (`nvidia-smi topo` shows NV4), so the link is not the limit.
- **Large messages are slow.** One flat device array of 4 MB or 16 MB takes 25 to 47 ms in AR2 and AR3. The nine separate calls of the same total size take 6.8 to 7.8 ms. AR1 gave the opposite: 6.4 ms for a flat array of 16 MB and 66 ms for the nine calls. The time therefore depends on the state of the buffers. I did not find the reason. The CUDA memory pool setting (`JULIA_CUDA_MEMORY_POOL=none`) changed nothing (AR3).
- **UCX settings not tested.** The UCX build has the `cuda_ipc` transport. I did not test other UCX variables.
- The training step does not overlap the `Allreduce` with the adjoint. JAX does overlap it (NCCL).

### Training with two GPUs (TD2)

TD2 trains the model of TR2 for 10000 steps on the V100 with the global batch of 8192, width 128, the same schedule and the same metrics. P1 runs on one GPU. P2x runs on two GPUs of two nodes, with a local batch of 4096 for each GPU. Each rank draws its own batch.

| | P1 (one V100) | P2x (two V100) | TR2, STADE (earlier job) | Data |
|---|---:|---:|---:|---:|
| Samples within 0.3 of a mode | 97.9 % | 97.6 % | 97.6 %, 97.8 %, 97.9 % | 99.0 % |
| Mean distance to the nearest mode | 0.124 | 0.125 | 0.124 to 0.126 | 0.125 |
| Smallest and largest share of a mode | 0.122 and 0.132 | 0.121 and 0.130 | 0.121 and 0.132 | 0.121 and 0.128 |
| Loss at step 10000 | 1.82 | 1.78 | 1.81 | - |
| Time per step (ms) | 2.26 | 2.39 | 2.34 | - |
| Change of the live bytes, step 10 to step 10000 | 0 | 0 | - | - |

- **Quality:** the data-parallel run gives the same quality as one GPU and as TR2. The differences are smaller than the differences between seeds in TR2. This run uses one seed.
- **Time:** two GPUs give no gain at this size. The step takes 2.39 ms against 2.26 ms. I did not time the parts of the step in this job. In DV3full the `Allreduce` takes 0.61 ms at width 128 (local batch 8192, V100).
- **Memory control M2:** the live bytes do not grow in 10000 steps, on both groups.
- The replicas of the weights stay equal (the check `check_replicas` ran at the end of every group without error).

### Result against the criteria of the plan

| Criterion | Value | Result |
|---|---|---|
| Gradient error below 1e-12 | 4.7e-15 | pass |
| Weak efficiency at least 0.85 at width 1024 on 2 GPUs | 0.80 (P2n), 0.69 (P2x), 0.68 (V100 P2x) | fail |
| STADE step within 1.25 times JAX | 1.93 (2 GPUs, width 1024) | fail |
| Exact memory within 1.25 times the JAX footprint | 2.14 (width 1024, old reading) | fail (upper bound) |
| Memory for communication below 5 % | 0.0 % | pass |

### Next steps for Part A

1. Bucket the nine arrays and start the `Allreduce` while the adjoint still runs (the generated code has one blocking call for each array).
2. Test UCX variables, or NCCL through `NCCL.jl`, for the `Allreduce` of device arrays.
3. Measure the live peak of the STADE step (configs K, L, W) to replace the old memory reading.

## STADE against Enzyme.jl on `fm_loss` (EN_V100, EN_A30)

This is the first step of Part B of the plan. Only `fm_loss` is done so far. The other kernels are open.

Files: `fm_enzyme.jl` (the Enzyme.jl code), `make_enzyme_job.jl` (the job builder). Results: `benchmarks/contraction_gate/results/EN_V100.json`, `EN_A30.json` and `EN_V100_cuda65.json`.

Variants:

- STADE: the generated CUDA adjoint (config C).
- E1: hand-written CUDA.jl kernels for the forward pass. Enzyme.jl differentiates each kernel with `autodiff_deferred`. The adjoint kernels run in reverse order.
- E2: a tensor version of the loss with `CuArray` operations. Enzyme.jl differentiates the host function with `Enzyme.autodiff`.

The Enzyme variants compute the gradient of the weights only. STADE also computes the adjoint of `x0`, `x1`, `tt` and `freq`. This favors Enzyme.

One process runs one variant. Enzyme needs a device heap for its cache. The default heap is 8 MB. With this heap, E1 at batch 8192 and width 128 stops with an illegal memory access (code 700). The runs below use a 2 GB heap. The smallest working heap was not searched.

Versions: Enzyme 0.13.220, Enzyme_jll 0.0.310, CUDA 6.4.1, GPUCompiler 2.10.1, Julia 1.11.9. STADE is v0.10.26 (`STADE.jl` unchanged since v0.10.19).

### Results

| GPU | Size (batch:width) | STADE (ms) | E1 (ms) | E1 / STADE | Gradient error of E1 |
|---|---|---|---|---|---|
| V100 | 64:8 | 0.279 | 2.50 | 9.0 | 4e-16 |
| V100 | 8192:128 | 2.53 | 28907 | 11440 | 9e-16 |
| A30 | 64:8 | 0.316 | 3.93 | 12.5 | 3e-16 |
| A30 | 8192:128 | 2.88 | 18558 | 6455 | 1.5e-15 |

The V100 timing has 20 timed calls. The A30 timing has 5 timed calls. The spread between the quartiles is below 5 % in every row. The error is the largest difference to the STADE gradient, divided by the largest STADE gradient entry. STADE agrees with central differences to 1.7e-6 (64:8) and to 1.5e-4 (8192:128, V100) and 1.6e-3 (8192:128, A30). The cause of the larger A30 value was not examined. The direct comparison with the STADE gradient is the better check.

First call, with compilation: E1 takes 17 to 21 s at 64:8 and 34 to 46 s at 8192:128. The STADE value of these two jobs is not a first call, because a reference call compiled the kernels before. See the Reactant section for the STADE first call.

The STADE times in this table include the zeroing of the gradient buffers. They come from the environment with CUDA.jl 6.4.1, which makes STADE slower (see the Reactant section). Neither point changes the order of magnitude of the E1 ratio.

### After the upgrade to CUDA.jl 6.5.1 (EN_V100_cuda65)

The same job ran again on the V100 with CUDA.jl 6.5.1, GPUCompiler 2.32.0, Enzyme 0.13.228 and STADE v0.10.32. It has one round with 20 timed calls. The times include the zeroing of the gradient buffers.

| Size (batch:width) | STADE, before (ms) | STADE, after (ms) | E1, after (ms) | E1 / STADE, after | Gradient error of E1 |
|---|---|---|---|---|---|
| 64:8 | 0.279 | 0.173 | 2.65 | 15 | 3e-17 |
| 8192:128 | 2.53 | 2.16 | 28581 | 13240 | 1.2e-15 |

- Enzyme.jl still differentiates E1 on the GPU, and the gradient agrees with STADE.
- E2 still fails with the same `cuLogsCurrent` error.
- I did not run the A30 again.

### Memory

`CUDA.@allocated` reads 0 for E1 because Enzyme allocates with `malloc` on the device. The reading does not show the cache. The arrays of E1 occupy 105.7 MB at 8192:128 (STADE: 307 MB live, 67 MB allocated in one call). The driver total of E1 is 3.0 GB, and 2 GB of it is the heap that I set. No exact peak was measured for E1. Memory results for Enzyme are therefore not comparable yet.

### E2 does not run

E2 fails on both GPUs while Enzyme links the compiled code: `could not load symbol "cuLogsCurrent": libcuda.so.1: undefined symbol`. The V100 node has driver 12.4. The A30 node has driver 12.8. CUDA.jl 6.4.1 (installed with Enzyme) refers to this symbol, and these drivers do not export it. I did not find the driver version that has it. The error is a valid result for this cluster, not a result about Enzyme's speed.

### Reading

- Enzyme.jl on CUDA gives correct gradients. It needs a large device heap, and the default heap fails.
- E1 is 6455 to 11440 times slower than STADE at the training size. I did not measure the cause. One possible cause is the atomic adds of all threads into the same weight gradient. I did not test it.
- E1 is a direct port. A different thread layout for E1 may be faster. The plan covers this in the effort metric.
- Not done: Enzyme on the CPU, other kernels, the memory protocol of the plan. Reactant is in the next section.

## STADE against Reactant on `fm_loss` (RX_V100, RX_A30, RX_envAB)

File: `make_reactant_job.jl`. Results: `benchmarks/contraction_gate/results/RX_V100.json`, `RX_A30.json`, `RX_envAB.json` and `RX_A30_cuda65.json`.

Variants:

- STADE: the generated CUDA adjoint (config C).
- Reactant: the tensor form of the same loss, compiled with `Reactant.@compile sync=true`, gradient with `Enzyme.gradient`. The features (sine, cosine, interpolation) are inside the compiled function.

Conditions:

- Reactant computes the gradient of the weights only. STADE also computes the adjoint of `x0`, `x1`, `tt` and `freq`. This favors Reactant. The extra matrix work is about 1 % to 4 % of the matrix multiply-adds (computed from the shapes). I did not measure the time of the extra STADE work.
- The STADE time in the tables is the call only. The zeroing of the buffers is outside the timer, as in the runtime protocol. The JSON files also hold the time with the zeroing.
- One process runs one variant on one size. Each size has two rounds in reverse order. A value is the mean of the two medians of 30 calls.
- The Reactant process runs without `LD_LIBRARY_PATH` and with `XLA_REACTANT_GPU_PREALLOCATE=false`.
- Gradient error of Reactant against STADE: 1.5e-15 or less on all sizes and on both GPUs.

Versions: Reactant 0.2.320, Reactant_jll 0.0.460+1 (CUDA 12.9), Enzyme 0.13.220, Julia 1.11.9. The global `LocalPreferences.toml` sets `gpu = "cuda"` and `gpu_version = "12.9"` for `Reactant_jll`. `Reactant_jll` was a direct dependency of the global environment in these runs.

### Environments

The global environment changed on 2026-12-23, after the runs of RX_V100, RX_A30, RX_envAB, BS and KS:

| Environment | CUDA.jl | GPUCompiler | Enzyme | Reactant |
|---|---|---|---|---|
| global (`v1.11`) | 6.5.1 | 2.32.0 | 0.13.228 | not installed |
| `@reactant` | not installed | 2.10.1 | 0.13.220 | 0.2.320 |

- `Reactant` and `Reactant_jll` moved to `@reactant`. No package of the global environment went down a version (`APPLY_V100_cuda65.json`).
- `make_reactant_job.jl` runs the Reactant process in `@reactant` when that folder exists.
- CUDA.jl 6.5.1 writes relaxed atomics. At 262144:128 on the V100, STADE takes 30.1 ms (old environment: 31.1 ms). I did not measure the other V100 sizes.
- All 167 kernels of the GPU corpus ran for the adjoint and the HVP: 332 of 334 pass (`PAR2_V100_cuda65.json`). The two failures are `idm_dup_write`, the known counter-example.
- In the text below, "current environment" means the environment with CUDA.jl 6.4.1, before this change.

### A package upgrade made STADE slower

The install of Enzyme and Reactant upgraded 126 packages of the global environment, among them CUDA.jl (6.3.1 to 6.4.1) and GPUCompiler (2.5.2 to 2.10.1). Job RX_envAB ran the same STADE code under both environments on the same V100 node. The old environment comes from the backup files of the install.

| Size (batch:width) | STADE, old environment (ms) | STADE, current environment (ms) | Current / old |
|---|---|---|---|
| 8192:64 | 0.99 | 1.14 | 1.16 |
| 8192:128 | 2.09 | 2.38 | 1.14 |
| 65536:128 | 9.00 | 11.18 | 1.24 |
| 65536:256 | 22.54 | 25.78 | 1.14 |
| 262144:128 | 31.08 | 39.79 | 1.28 |

The old environment gives the times of S0full within 4 % at four sizes. At 8192:128 it gives 2.04 and 2.15 ms, near the JX4 value and above the S0full value (1.92 ms). The next part shows which packages cause the slowdown. Earlier STADE results come from the old environment. New STADE results from the current environment are not comparable with them.

### Which packages cause the slowdown (BS1 to BS3)

Cause: the update of GPUCompiler (2.5.2 to 2.10.1) together with NVPTX_LLVM_Backend_jll (22.1.7 to 23.1.2).

Method: `make_reactant_job.jl` with `bisect=...`. It copies an environment and replaces single entries of the manifest with the entries of the other environment. This does not use the resolver, so it does not check compatibility bounds. Each copy has its own temporary depot. The environments of the user stay unchanged. Size 262144:128, STADE adjoint, call only, V100, mean of two medians.

| Environment | CUDA.jl | GPUCompiler and NVPTX backend | ms |
|---|---|---|---|
| old | 6.3.1 | old | 31.1 |
| current | 6.4.1 | new | 39.8 |
| current with the old GPUCompiler and backend | 6.4.1 | old | 31.0 |
| old with the new GPUCompiler and backend | 6.3.1 | new | 59.6 |
| old with the new GPUCompiler, backend, GPUToolbox and LLVM | 6.3.1 | new | 58.8 |
| current with the old CUDA.jl packages | 6.3.1 | new | 58.5 |
| current with the old CUDA_Runtime_jll (BS2) | 6.4.1 | new | 39.8 |
| current with the old CUDA_Compiler_jll (BS2) | 6.4.1 | new | 39.8 |

- The new compiler pair causes the slowdown in both CUDA.jl versions.
- CUDA.jl 6.4.1 recovers a part of it (probable reason in the next subsection). With the new pair, it gives 39.8 ms against 58.5 ms for CUDA.jl 6.3.1. With the old pair, the CUDA.jl version has no visible effect (31.0 and 31.1 ms).
- GPUCompiler and the backend cannot move alone. GPUCompiler 2.5.2 calls the backend as the tool `llc`. GPUCompiler 2.10.1 loads it as the library `libnvptx`. I did not separate the effect of the two.
- The next subsection shows the slow kernels and the instructions that cause the time difference.
- Pkg does not accept GPUCompiler 2.5.2 in the current environment (job PIN1, on a copy, `PIN1.json`). The registry gives these GPUCompiler bounds: CUDACore 6.4.1 needs 2.9.0 or newer, Enzyme 0.13.220 excludes 2.5.2, Reactant 0.2.320 needs 2.9 to 2.10 (or an old 1.x). The row "current with the old GPUCompiler and backend" is therefore an unsupported combination.
- GPUCompiler 2.9.0 already needs NVPTX_LLVM_Backend_jll 23 and loads `libnvptx`, as 2.10.1 does. I did not measure its speed.
- BS1 used the resolver and isolated nothing: it upgraded the whole GPU stack in two variants, and three variants failed on a version string.

### The slow kernels and the cause (KS1 to KS3)

Cause: the new NVPTX backend keeps the memory ordering of the atomics. The old backend removed it.

`CUDA.@atomic` in CUDA.jl 6.3.1 and 6.4.1 writes `atomicrmw fadd ... acq_rel` in the LLVM IR. Both environments give the same ordering in the IR. The PTX is different:

| Target memory | PTX with the old backend | PTX with the new backend |
|---|---|---|
| global | `atom.global.add.f64` (relaxed) | `atom.acq_rel.gpu.global.add.f64` |
| shared | `atom.shared.add.f64` (relaxed) | `atom.acq_rel.gpu.shared.add.f64` |

On the V100, an `acq_rel` atomic adds memory barriers. The STADE accumulations do not need them. The job builder is `make_kernel_job.jl`. The results are in `KS1.json` to `KS3.json`.

Device time per kernel, size 262144:128, V100, ms per call:

| Kernel | Old | Current | Current, old compiler pair | Current, relaxed atomics | CUDA.jl 6.6.0 |
|---|---|---|---|---|---|
| `6_p` (output layer and loss, reverse) | 5.62 | 12.87 | 5.64 | 5.68 | 5.71 |
| `7_a_p` (third hidden layer, reverse) | 2.93 | 3.50 | 2.93 | 2.92 | 2.92 |
| `9_a_p` (first hidden layer, reverse) | 2.28 | 2.52 | 2.27 | 2.27 | 2.29 |
| `8_a_p` (second hidden layer, reverse) | 2.29 | 2.53 | 2.29 | 2.29 | 2.29 |
| `10_p` (frequencies, reverse) | 0.43 | 0.78 | 0.43 | 0.43 | 0.43 |
| All cuBLAS matrix products | 14.1 | 14.1 | 14.1 | 14.1 | 14.1 |
| Call (median) | 31.2 | 39.8 | 31.1 | 31.3 | 31.2 |

- Kernel `6_p` gives 7.2 ms of the 8.6 ms difference. Each of its 524288 iterations does 128 atomic adds into shared memory.
- The test of the cause (KS2) replaces each `CUDA.@atomic` of the generated code with an `atomicrmw` that has `monotonic` ordering. Nothing else changes. The call goes from 39.8 to 31.3 ms. The gradient differs by less than 6e-16 (relative).
- CUDA.jl 6.6.0 (KS3) uses the same NVPTX backend as the current environment and gives 31.2 ms. Its atomics are relaxed. CUDA.jl made this change in version 6.5.0 (pull request 3350 of JuliaGPU/CUDA.jl). The job used a new temporary environment without Enzyme and Reactant.
- The current environment cannot take CUDA.jl 6.5.0 or newer with Reactant. CUDACore 6.5.0 needs GPUCompiler 2.18 or newer. Reactant 0.2.322, the newest version in the registry on 2026-12-23, accepts no GPUCompiler above 2.10 in the 2.x series.
- The registers and the local memory of the kernels change little between the environments. They do not explain the difference.
- The old CUDA.jl IR has no scope on the atomics, which means system scope. The new IR has `syncscope("device")`. This probably explains the 59 ms of "old with the new GPUCompiler and backend". I did not dump the PTX of that combination.
- The times of STADE in the current environment in this README include this cost. The comparison with Reactant stays with the old environment.

### Time on the V100 (ms)

| Size | STADE, old environment | STADE, current environment | Reactant | Old STADE / Reactant | Current STADE / Reactant |
|---|---|---|---|---|---|
| 8192:64 | 0.99 | 1.14 | 0.69 | 1.45 | 1.67 |
| 8192:128 | 2.09 | 2.38 | 1.18 | 1.78 | 2.03 |
| 65536:128 | 9.00 | 11.18 | 5.77 | 1.56 | 1.94 |
| 65536:256 | 22.54 | 25.78 | 13.59 | 1.66 | 1.90 |
| 262144:128 | 31.08 | 39.79 | 19.42 | 1.60 | 2.05 |

The fair ratio for STADE is the old environment: Reactant is 1.45 to 1.78 times faster. The difference between the quartiles is below 7 % of the median, except Reactant at 8192:64 (13 %).

### Time on the A30 (ms)

The first column comes from RX_A30. The other columns come from RX_A30_cuda65, with the two environments of the table above.

| Size | STADE, CUDA.jl 6.4.1 | STADE, CUDA.jl 6.5.1 | Reactant | STADE 6.5.1 / Reactant |
|---|---|---|---|---|
| 8192:64 | 1.60 | 1.19 | 0.77 | 1.54 |
| 8192:128 | 2.39 | 2.17 | 1.22 | 1.77 |
| 65536:128 | 10.53 | 9.05 | 4.83 | 1.87 |
| 65536:256 | 22.89 | 21.26 | 10.86 | 1.96 |
| 262144:128 | 40.05 | 35.53 | 14.67 | 2.42 |

- On the A30, Reactant is 1.5 to 2.4 times faster than STADE with CUDA.jl 6.5.1.
- Reactant gives the same times in the two jobs, within 1.5 %.
- In RX_A30_cuda65, the difference between the quartiles of STADE is below 2 % of the median. For Reactant it reaches 22 %.
- The gradient error of Reactant against STADE is 1.5e-15 or less.
- I did not measure the old environment (CUDA.jl 6.3.1) on the A30.

### Memory on the V100 (MB, exact peaks)

| Size | STADE live peak (S0full) | Reactant XLA peak | Reactant / STADE |
|---|---|---|---|
| 8192:64 | 36.7 | 35.7 | 0.97 |
| 8192:128 | 70.7 | 69.2 | 0.98 |
| 65536:128 | 561.6 | 543.2 | 0.97 |
| 65536:256 | 1100.0 | 861.4 | 0.78 |
| 262144:128 | 2244.5 | 1677.3 | 0.75 |

- The STADE values come from S0full (old environment, `STADE.jl` unchanged since). The Reactant value is `peak_bytes_in_use` of the XLA allocator in the second process of each size.
- The first process of a size can show a larger peak (139 MB at 8192:64). A probable cause is the autotuning of XLA at the first compilation. I did not test it.
- The A30 peaks of Reactant are within 1 % of the V100 peaks.
- In the JSON files, `peak_bound_mb` of STADE is a loose upper bound. The generated code frees its temporaries inside the call. Do not use this field as the peak.

### First call

In a new process, the first STADE gradient call takes 30 to 31 s on the V100 and 27 to 28 s on the A30. It includes the compilation of the kernels. `Reactant.@compile` takes 17 to 18 s for one shape on the V100 and 17 to 53 s on the A30. The first call after it takes about 0.4 s. Reactant compiles again for new array shapes. These times do not include the load of the packages.

With CUDA.jl 6.5.1 on the A30 (RX_A30_cuda65), the first STADE call takes 12.7 to 14.3 s. `Reactant.@compile` takes 17 s, and the first call after it takes 0.3 to 0.6 s.

## Limits

- The tests of the gradient do not train a model. The training runs (TR1, TR2) use one toy data set and 3 seeds.
- The comparison with JAX covers the loss, its gradient and one training step on one GPU. The time per step of TR1 (5.0 ms) included the compile. Use the times of TR2 and TR4.
- The network is a small 2D toy MLP.
- Only first derivatives were tested. Likelihood by an ODE adjoint is not tested.
- The fix is measured on the V100 only. The tile counts and the 240-block target are V100 values.
- Float32 code was generated (`precision=Float32`) but not run on the V100.
- The integer ranges for the parity jobs stop at 8:12. The baseline generator gives every array the same length (at most 512), and array lengths here are products of integers.
- The V100 timing is one run on one device.

## Next steps (open)

1. Remove the system cuBLAS path from `cluster_env.sh` on the login node (see PF21).
2. Done in v0.10.5 (seed rule) and v0.10.7 (tile loop). Next: a cuBLAS-only route for a narrow product (see "What is left", item 2). The split of the loop was tested and does not help.
3. Done in JX1, JX2 and JX3 (see "Comparison with JAX").
4. Done in TR1 and TR2 (see "Training in STADE and in JAX"). Profile of JAX done (PJ1). Changes 1 and 2 of the PJ1 section tested (TR3, TR4): the lean reset gives 4 %, the lower threshold gives nothing. Next: the narrow-product route for the output layer (change 3).
