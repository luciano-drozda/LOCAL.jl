# unet2 in Float32: STADE against JAX (2026-11-29)

Plan: `PLAN_unet2_float32.md`. One V100 (krakengpu1), batch size one. STADE v0.7.0 (`src/STADE.jl` unchanged since commit 98aa641). JAX 0.12.0.

Files in this folder:
- `F32CHECK1_result.json`: step 2 (job `f32-check-1`, Slurm 2103339).
- `F32FULL1_result.json`, `F32FULL1_tables.md`: step 3 (job `f32-full-1`, Slurm 2103345). The tables come from `cluster/f32_report.py`.
- `F32VERIFY1_result.json`: the check against the CPU at the four benchmark sizes (job `f32-verify-1`, Slurm 2103351).
- `f32_kink_count.jl`: the count of ReLU outputs close to zero (section 5).

## 1. Summary

- **Float32 is not on par.** STADE is 2.3 to 3.0 times slower than JAX in the primal. It is 2.3 to 4.2 times slower in the adjoint. The gap is far above the limit of 1.10 that the plan proposed.
- **The cause of the gap is on both sides.** JAX is 2.2 to 2.8 times faster in Float32 than in Float64 (primal) and 3.2 to 4.6 times faster (adjoint). STADE Float32 is 9 to 21 % slower in the primal and 10 to 17 % faster in the adjoint.
- **Float64 is unchanged.** The gaps in Float64 with the gather are 0.76 to 1.15 (primal) and 0.78 to 1.12 (adjoint).
- **Memory.** STADE uses 1 to 6 % of the memory of JAX in Float32 and 11 to 55 % in Float64. JAX needs about 1.8 GB in Float32 at every size. I did not find the reason. **Superseded on 2026-11-29: the JAX figures include compile scratch and unread buffers. See the correction at the start of section 4 and `../memory_2026-11-29/MEMORY_V2.md`. The cause of the 1.8 GB is in `JAX_F32_CAUSES.md`.**
- **Correctness.** The Float32 plan of STADE matches the CPU at all four sizes, with one exception that I explain in section 5.

## 2. What ran

| Job | Content | Time |
|---|---|---|
| `f32-check-1` | Step 2: checks at three sizes, timing at c16_n256, STADE C and S, JAX Float64 and Float32. | 438 s |
| `f32-full-1` | Step 3: 34 runs. STADE C, A, S, T and JAX Float64 and Float32, four sizes, time and memory. All runs ended with exit 0. | 1763 s |
| `f32-verify-1` | STADE C and S against the CPU at the four benchmark sizes. The runner printed the error of each array. | 1105 s |

Configs: C and A are Float64. S and T are the same two configs in Float32. JAX: J is Float64 and J32 is Float32. The three jobs ran on the same node, the same day.

## 3. Time

The timer is the host clock around one call, with a device synchronization, median. The JAX timer is the same. The gap is the STADE time divided by the JAX time of the same precision. Config A gives the same numbers as C (the difference is 0.5 % at most), so the table lists config C and config S. Config T differs from S by 0.0 to 0.3 % in the adjoint. In the primal, T differs from S by up to 8 % (c32_n128: 2.103 ms against 1.945 ms) although the primal code is the same, so this is the difference between two processes.

| size | precision | STADE primal (ms) | JAX primal (ms) | gap | STADE adjoint (ms) | JAX adjoint (ms) | gap |
|---|---|---:|---:|---:|---:|---:|---:|
| c16_n256 | Float64 | 1.992 | 1.887 | 1.06 | 12.752 | 11.361 | 1.12 |
| c32_n128 | Float64 | 1.698 | 1.476 | 1.15 | 7.454 | 8.824 | 0.85 |
| c64_n64 | Float64 | 1.767 | 1.922 | 0.92 | 5.991 | 7.720 | 0.78 |
| c128_n32 | Float64 | 2.429 | 3.195 | 0.76 | 6.419 | 7.828 | 0.82 |
| c16_n256 | Float32 | 2.175 | 0.770 | 2.82 | 10.528 | 2.495 | 4.22 |
| c32_n128 | Float32 | 1.945 | 0.674 | 2.89 | 6.394 | 1.954 | 3.27 |
| c64_n64 | Float32 | 2.145 | 0.713 | 3.01 | 5.398 | 1.843 | 2.93 |
| c128_n32 | Float32 | 2.682 | 1.157 | 2.32 | 5.781 | 2.461 | 2.35 |

Change from Float64 to Float32 in each framework:

| size | STADE primal | STADE adjoint | JAX primal | JAX adjoint |
|---|---:|---:|---:|---:|
| c16_n256 | +9 % (slower) | -17 % | 2.45 times faster | 4.55 times faster |
| c32_n128 | +15 % | -14 % | 2.19 times faster | 4.52 times faster |
| c64_n64 | +21 % | -10 % | 2.69 times faster | 4.19 times faster |
| c128_n32 | +10 % | -10 % | 2.76 times faster | 3.18 times faster |

Reading:
- The Float64 gaps agree with the earlier measurement of the gather (`CONVGATHER.md`) within the noise of the node. The JAX Float64 primal at c16_n256 was 1.756 ms in `f32-check-1` and 1.887 ms in `f32-full-1`, a difference of 7 %. The STADE time was 1.995 and 1.992 ms. So a gap of 1.06 or 1.14 at this size depends on which JAX run is the reference.
- STADE Float32 runs the same convolution code as before v0.6.65, without the gather. In Float64, that code was 1.27 to 1.44 times slower than JAX at three of the sizes (before the gather). In Float32 the gap is larger because JAX gets faster and STADE does not.
- I do not know why STADE does not get faster in Float32. The primal moves half the bytes. The hypothesis is that the twin is limited by index arithmetic and not by the floating-point rate. This hypothesis comes from the gain of the gather in Float64. I did not test it.
- I do not know why JAX is 3 to 4.6 times faster in the adjoint. A different convolution algorithm is possible. I did not look at the kernels that XLA ran.

## 4. Memory

> **Correction of 2026-11-29 (later the same day).** The JAX columns of this section came from runs that held unread output buffers on the device. The Float32 values also include the scratch memory of the XLA autotuning (about 1.8 GB). The statements below that use the JAX figures are superseded by this table. The source is `../memory_2026-11-29/MEMORY_V2.md`. The STADE columns do not change.
>
> Footprint = bytes on the device before the first call (inputs and cotangents) plus the output bytes and the temporary bytes of the compiled program. It has no compile scratch.
>
> | precision | size | program | STADE exact (MB) | JAX peak (MB) | gap | JAX footprint (MB) | gap |
> |---|---|---|---:|---:|---:|---:|---:|
> | Float64 | c16_n256 | primal | 61.8 | 456 | 0.135 | 88 | 0.703 |
> | Float64 | c32_n128 | primal | 33.4 | 273 | 0.122 | 47 | 0.714 |
> | Float64 | c64_n64 | primal | 29.7 | 285 | 0.104 | 38 | 0.771 |
> | Float64 | c128_n32 | primal | 67.5 | 217 | 0.312 | 93 | 0.723 |
> | Float64 | c16_n256 | adjoint | 232.6 | 484 | 0.480 | 223 | 1.044 |
> | Float64 | c32_n128 | adjoint | 121.3 | 284 | 0.428 | 119 | 1.020 |
> | Float64 | c64_n64 | adjoint | 86.6 | 271 | 0.320 | 94 | 0.921 |
> | Float64 | c128_n32 | adjoint | 147.5 | 271 | 0.545 | 202 | 0.729 |
> | Float32 | c16_n256 | primal | 30.9 | 1826 | 0.017 | 44 | 0.707 |
> | Float32 | c32_n128 | primal | 16.7 | 1831 | 0.009 | 23 | 0.720 |
> | Float32 | c64_n64 | primal | 14.8 | 1836 | 0.008 | 25 | 0.603 |
> | Float32 | c128_n32 | primal | 33.7 | 1893 | 0.018 | 73 | 0.463 |
> | Float32 | c16_n256 | adjoint | 116.3 | 1840 | 0.063 | 110 | 1.056 |
> | Float32 | c32_n128 | adjoint | 60.7 | 1828 | 0.033 | 62 | 0.975 |
> | Float32 | c64_n64 | adjoint | 43.3 | 1843 | 0.023 | 51 | 0.849 |
> | Float32 | c128_n32 | adjoint | 73.8 | 1895 | 0.039 | 115 | 0.644 |
>
> Corrected reading: STADE uses 0.46 to 0.72 of the JAX footprint for the primal in Float32 and 0.64 to 1.06 for the adjoint. In Float64 the values are 0.70 to 0.77 (primal) and 0.73 to 1.04 (adjoint) over the four sizes. The earlier statements "1 to 6 %" and "11 to 55 %" are replaced by these ranges together with the peak gaps of the table.

Exact: STADE arrays alive in the pool plus the bytes that one call allocates. JAX: `peak_bytes_in_use`. Driver: the device memory in use above the baseline. The gap is STADE divided by JAX.

| size | phase | precision | STADE exact (MB) | JAX exact (MB) | gap | STADE driver (MB) | JAX driver (MB) |
|---|---|---|---:|---:|---:|---:|---:|
| c16_n256 | primal | Float64 | 61.8 | 484.5 | 0.13 | 67.1 | 547.4 |
| c32_n128 | primal | Float64 | 33.4 | 283.5 | 0.12 | 33.6 | 547.4 |
| c64_n64 | primal | Float64 | 29.7 | 270.5 | 0.11 | 33.6 | 283.1 |
| c128_n32 | primal | Float64 | 67.5 | 270.5 | 0.25 | 102.8 | 283.1 |
| c16_n256 | primal | Float32 | 30.9 | 1839.7 | 0.017 | 33.6 | 3768.6 |
| c32_n128 | primal | Float32 | 16.7 | 1829.4 | 0.009 | 33.6 | 3500.1 |
| c64_n64 | primal | Float32 | 14.8 | 1843.9 | 0.008 | 35.7 | 3521.1 |
| c128_n32 | primal | Float32 | 33.7 | 1894.9 | 0.018 | 67.1 | 3504.3 |
| c16_n256 | adjoint | Float64 | 232.6 | 528.5 | 0.44 | 201.3 | 547.4 |
| c32_n128 | adjoint | Float64 | 121.3 | 304.1 | 0.40 | 100.7 | 547.4 |
| c64_n64 | adjoint | Float64 | 86.6 | 270.5 | 0.32 | 102.8 | 283.1 |
| c128_n32 | adjoint | Float64 | 147.5 | 270.5 | 0.55 | 167.8 | 551.6 |
| c16_n256 | adjoint | Float32 | 116.3 | 1858.6 | 0.063 | 100.7 | 3500.1 |
| c32_n128 | adjoint | Float32 | 60.7 | 1839.7 | 0.033 | 67.1 | 2965.4 |
| c64_n64 | adjoint | Float32 | 43.3 | 1834.5 | 0.024 | 69.2 | 2967.5 |
| c128_n32 | adjoint | Float32 | 73.8 | 1894.9 | 0.039 | 100.7 | 4041.2 |

The adjoint rows of config A are equal to those of config C. The stacks of STADE are half as large in Float32 (27.3 MB against 54.5 MB at c16_n256).

Reading:
- The STADE memory is half of its Float64 value in Float32. This is the expected result of the element size.
- The JAX memory grows 3.5 to 7.0 times in Float32. It is 1830 to 1895 MB at all four sizes, while the Float64 values range from 270 to 528 MB. A fixed allocation is the likely cause. I did not check it. A scratch area for a faster convolution algorithm is one possibility.
- The STADE memory gap in Float32 is large mostly because of the JAX figure. Do not quote the 0.01 value without this note.

## 5. Correctness of the Float32 plan

STADE against the CPU (Float64, same rounded inputs). The error is max |a - b| / max(|a|, |b|, 1). The checks pass the limits of the plan (1e-4) at every size except c32_n128 (see below).

| size | config | primal error | gradient error | L1 error of the gradient | outputs that are zero on one side only |
|---|---|---:|---:|---:|---:|
| tiny | Float64 | 2.1e-16 | 3.1e-15 | 3.0e-16 | 0 |
| c16_n256 | Float64 | 5.6e-16 | 5.3e-13 | 6.0e-15 | 0 |
| c32_n128 | Float64 | 6.4e-16 | 4.6e-13 | 2.5e-15 | 0 |
| c64_n64 | Float64 | 9.3e-16 | 2.3e-13 | 2.3e-15 | 0 |
| c128_n32 | Float64 | 1.3e-15 | 7.6e-14 | 2.7e-15 | 0 |
| tiny | Float32 | 9.9e-8 | 2.1e-6 | 1.5e-7 | 0 |
| c16_n256 | Float32 | 1.9e-7 | 6.4e-5 | 5.5e-7 | 0 |
| c32_n128 | Float32 | 1.0e-7 | **8.9e-2** | **2.8e-4** | **1** |
| c64_n64 | Float32 | 1.5e-7 | 2.0e-5 | 3.3e-7 | 0 |
| c128_n32 | Float32 | 5.9e-7 | 1.2e-5 | 6.4e-7 | 0 |

Other checks:
- The type guard of the runner did not stop any run. Every float array of every run had the type of the run, stacks included.
- The generated Float32 code has no Float64 word and no bare Float64 literal (the audit of `make_scripts.jl`). The Float64 method of the warp helper does not count, because the dispatch picks the Float32 method for Float32 values.
- Every run changed elements: 468252 to 3889883 of the outputs and 170239 to 2027480 nonzero gradient elements.
- JAX: the norms of the outputs and of the gradients in Float32 differ from the Float64 norms by 2.5e-8 at most, and the gradients are finite. On the CPU, `parity_jax.py` gives 2.0e-7 (primal) and 3.1e-7 (gradient) for the small case.

**The anomaly at c32_n128.** The Float32 gradient differs from the CPU by 8.9e-2 (largest element, relative) and 2.8e-4 (L1). The other sizes give 1.2e-5 to 6.4e-5 and 3.3e-7 to 6.4e-7. At this size one output element is zero on one side and not zero on the other side. The three other sizes have none.
- My explanation is a ReLU kink. A value near zero is positive in Float64 and not positive in Float32 (or the reverse). The gradient of that pixel then goes through another branch, and the gradient of some weights changes.
- This explanation fits the data. I did not prove it. I did not find the element. I did not check that the one element causes the whole difference.
- Support: each size has outputs of the Float64 primal very close to zero. The smallest values are 1.3e-8 (c16_n256), 1.7e-7 (c32_n128), 5.4e-8 (c64_n64) and 2.8e-7 (c128_n32). The counts below 1e-6 are 41, 13, 10 and 5 (`f32_kink_count.jl`). So a flip can happen at every size. One happened at one size out of four.
- If the explanation is right, this is not an error of STADE. It is a property of ReLU in Float32. JAX in Float32 did not show it in this run, but its norms are a weak check. The timing is not affected.
- The limit of 1e-4 for the gradient error is not agreed with the owner. The error at c16_n256 (6.4e-5) is close to it.

## 6. Answer to the question of the plan

How large is the gap between STADE and JAX for unet2 in Float32? The gap is 2.3 to 3.0 in the primal and 2.3 to 4.2 in the adjoint, on one V100, at batch size one. In Float64 the same measurement gives 0.76 to 1.15 and 0.78 to 1.12.

## 7. Decision for the owner

Section 8 of the plan said: if the gap is above 1.10 at one size or more, the owner chooses. All eight Float32 gaps are above 2.3.

1. **Accept the gap and document it.** The README already says that Float32 keeps the older convolution code. It does not give the gap. This report gives it.
2. **Build a Float32 gather** (the tables in a separate Int32 region of shared memory). Estimate: 3 to 5 hours, with a GPU gate and a sabotage list.

My opinion on option 2: the gather alone will not close the gap. This is an extrapolation and not a measurement. If the gather gives the same 21 to 28 % in Float32 as in Float64, the primal gap becomes 2.0 to 2.4 at c16_n256, c32_n128 and c64_n64, and 1.7 to 1.8 at c128_n32. The adjoint gap would stay above 2. The measurements say that STADE does not profit from Float32 as JAX does. A profile of the Float32 twin against the JAX kernels would be the step before any new code. It would show what limits the twin. I estimate 2 to 3 hours for it.

## 8. Limits

- One GPU model, one batch size, one JAX version, one CUDA.jl version. Only unet2.
- The three jobs ran on the same node, but each JAX Float64 value moves by up to 7 % from job to job (section 3).
- The error of STADE is measured against the CPU. The error of JAX is measured only through norms.
- The explanation of the c32_n128 anomaly is not proven.
- The causes of the JAX speed in Float32 and of the JAX memory in Float32 were not known when I wrote this report. They are in `JAX_F32_CAUSES.md` (written later).
- The configs C and A give the same times, and so do S and T (section 3). The options `primal_outputs = false` and `fresh_gradient = true` have no effect on the time of unet2.
