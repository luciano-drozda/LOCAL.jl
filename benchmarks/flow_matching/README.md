# STADE and a flow-matching model: differentiation and GPU port

Date: 2026-12-10. No model was trained. This test checks only that STADE can differentiate the flow-matching loss and run it on a GPU.

## Question

Can STADE differentiate a small flow-matching model and port it to the GPU?

## Answer

Yes. The gradient is correct on the CPU and on the V100.
The GPU adjoint is correct at a large size too.
The GPU adjoint was slow, compared with the GPU loss (see "Timing" and "Profile"). STADE v0.10.0 fixes the cause. The adjoint now takes 12.9 ms, about 6.6 times the loss (see "Fix in v0.10.0").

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

## Limits

- No training was done. The test shows that the gradient is correct, not that the model learns.
- No comparison with JAX was made. The timing above has no reference.
- The network is a small 2D toy MLP.
- Only first derivatives were tested. Likelihood by an ODE adjoint is not tested.
- The fix is measured on the V100 only. The tile counts and the 240-block target are V100 values.
- Float32 code was generated (`precision=Float32`) but not run on the V100.
- The integer ranges for the parity jobs stop at 8:12. The baseline generator gives every array the same length (at most 512), and array lengths here are products of integers.
- The V100 timing is one run on one device.

## Next steps (open)

1. Remove the system cuBLAS path from `cluster_env.sh` on the login node (see PF21).
2. Speed up the bias-gradient seed kernels (1.8 ms each at n_h=128) and the output layer (2.2 ms).
3. Write the same loss in JAX and compare the time of the gradient.
4. Train the model on a toy data set.
