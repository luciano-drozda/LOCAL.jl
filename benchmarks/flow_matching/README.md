# STADE and a flow-matching model: differentiation and GPU port

Date: 2026-12-10. No model was trained. This test checks only that STADE can differentiate the flow-matching loss and run it on a GPU.

## Question

Can STADE differentiate a small flow-matching model and port it to the GPU?

## Answer

Yes. The gradient is correct on the CPU and on the V100.
The GPU adjoint is correct at a large size too.
The GPU adjoint is slow, compared with the GPU loss (see "Timing").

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
| `results/PF*.json` | V100 results (one JSON line per job). |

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

## Timing (PF6, nb=65536, n_h=128, n_f=8, Float64, median of 20 runs)

| Quantity | Value |
|---|---|
| Loss (forward) | 1.96 ms |
| Forward work | 4.63 GFLOP |
| Forward rate | about 2.4 TFLOP/s |
| Adjoint (loss and full gradient) | 85.9 ms |
| Adjoint time divided by loss time | about 44 |
| Adjoint rate, if the adjoint costs 3 times the forward work | about 0.16 TFLOP/s |

An adjoint usually costs a small multiple of the forward pass. A factor of 44 is large.
I did not profile the adjoint, so I do not know the cause. The weight gradients use atomic additions in the generated code. This may be the cause, but I have not tested it.

## Limits

- No training was done. The test shows that the gradient is correct, not that the model learns.
- No comparison with JAX was made. The timing above has no reference.
- The network is a small 2D toy MLP.
- Only first derivatives were tested. Likelihood by an ODE adjoint is not tested.
- Float32 code was generated (`precision=Float32`) but not run on the V100.
- The integer ranges for the parity jobs stop at 8:12. The baseline generator gives every array the same length (at most 512), and array lengths here are products of integers.
- The V100 timing is one run on one device.

## Next steps (open)

1. Profile the adjoint and find why it is 44 times slower than the loss.
2. Write the same loss in JAX and compare the time of the gradient.
3. Train the model on a toy data set.
