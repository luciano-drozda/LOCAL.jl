# Why JAX is fast and large in Float32: unet2 on the V100 (2026-11-29)

Author: Claude. Question from the owner: what causes the JAX speed and the JAX memory in Float32?

Data: job 2103370 on krakengpu1 (Tesla V100-PCIE-16GB), 37 runs, all passed. Result file: `JAXDIAG1_result.json`. Tables: `JAXDIAG1_tables.md` (made by `cluster/jax_f32_causes.py`). Kit commit: 13dc623.

**Correction of 2026-11-29 (later the same day).** The memory numbers of the first version of this report came from runs that held unread output buffers on the device. This made the JAX memory too high. Sections 1, 4 and 5 now use the corrected runs (`../memory_2026-11-29/MEMV2_*`). The speed sections (3) do not change. See `../memory_2026-11-29/MEMORY_V2.md`.

## 1. Summary

Speed. Measured: in Float32, cuDNN runs 9 of the 10 convolutions of the primal with a Winograd kernel. In Float64, cuDNN runs direct kernels. The nominal speed of some Float32 kernels is above the Float32 peak of the GPU. A direct convolution cannot do that. The Winograd kernel is the likely cause of the extra speed. I did not run an experiment that removes Winograd.

Memory. Measured: the 1.8 GB of JAX in Float32 comes from the compile. XLA tries convolution algorithms (autotuning) and allocates scratch memory. The compiled primal needs 6.5 to 36 MB of temporary memory and the compiled adjoint needs 27 to 76 MB (4 sizes). With autotuning off, the peak of the process falls from 1826 MB to 44 MB at c16_n256 (primal). Not measured: which allocation is the largest one.

Consequence for the comparison. The Float32 memory gap of 0.008 to 0.063 (STADE divided by JAX peak) compares STADE with a compile-time peak of JAX. The resident footprint of JAX (inputs and cotangents plus outputs and temporary memory, no compile scratch) gives a gap of 0.46 to 0.72 for the primal and 0.64 to 1.06 for the adjoint. At c16_n256 the adjoint gap is 1.06: STADE uses 6 % more than JAX there.

## 2. What ran

- JAX 0.12.0 programs (primal and adjoint) of unet2 at the four sizes, in Float64 (config J) and Float32 (config J32).
- The same at c16_n256 and c64_n64 with `XLA_FLAGS=--xla_gpu_autotune_level=0` (configs Ja0 and J32a0).
- Each program was compiled ahead of time. The script read the compiled text, `memory_analysis()` and `memory_stats()` at four stages (`reference/jax_diag.py`).
- An nsys trace of the primal and the adjoint of J and J32 at c16_n256 and c64_n64. The primal of J32a0 at c16_n256. The primal of STADE C (Float64) and S (Float32) at the same two sizes.
- Each run is one process. The memory peak counts from the start of the process.

## 3. Cause of the speed

### 3.1 Measured: JAX Float32 uses other convolution kernels

Primal, c16_n256 (`JAXDIAG1_tables.md`, section 4):

| | Float64 | Float32 |
|---|---|---|
| Forward kernel (9 of 10 layers) | `implicit_convolve_dgemm` (direct) | `volta_scudnn_winograd_128x128_...` |
| Layer 1 (3 input channels) | `implicit_convolve_dgemm` | `volta_scudnn_128x32_relu_medium` |
| Math type of every convolution | DEFAULT_MATH | DEFAULT_MATH |
| Time of the 10 convolution kernels | 1304.8 us | 372.3 us |
| Ratio | | 3.50 |

At c64_n64 the ratio of the convolution time is 3.63. The Float32 layer 1 uses `implicit_convolve_sgemm` there.

The Float32 convolutions are not run in a reduced-precision mode. The math type is DEFAULT_MATH for every convolution. The kernel names carry `scudnn`, not a half-precision tag.

The adjoint (c16_n256, `JAXDIAG1_tables.md`, section 5):

| | Float64 | Float32 |
|---|---|---|
| Total kernel time | 10971 us | 2182 us |
| Backward-data kernel | `dgrad2d_grouped_direct_kernel`, 10 launches, 4445 us | Winograd kernel (18 launches with the forward recompute included), 686 us |
| Backward-filter kernels | `wgrad_alg1_engine` 2468 us and `wgrad2d_grouped_direct_kernel` 1797 us | `wgrad_alg0_engine` 688 us |

The Float64 adjoint of JAX uses slow direct kernels. The Float32 adjoint does not. This is the likely reason why the adjoint ratio (3.2 to 4.9) is larger than the primal ratio (2.3 to 2.9).

### 3.2 Measured: the speed is above the Float32 peak of the GPU

The NVIDIA page for the V100 PCIe gives 14 TFLOP/s (Float32) and 7 TFLOP/s (Float64) ([source](https://www.nvidia.com/en-gb/data-center/tesla-v100.md)). I read these two numbers from that page. I did not measure them.

Nominal TFLOP/s is the FLOP count of a direct convolution divided by the kernel time.

| c16_n256 | JAX Float64 | JAX Float32 | STADE Float64 | STADE Float32 |
|---|---:|---:|---:|---:|
| All 10 convolutions | 2.82 | 9.89 | 1.85 | 1.71 |
| Layer 7 (0.906 GFLOP) | 4.02 | 17.40 | - | 1.95 |
| Percent of the peak of the same precision (all 10) | 40 | 71 | 26 | 12 |

STADE Float64 is config C of this job. It has the gather on (default of v0.7.0). I did not list its layer 7.

At c64_n64, layer 9 of JAX Float32 gives 16.12. This is also above 14.

A direct convolution cannot give more than the peak. So these kernels do fewer multiplications than a direct convolution. Winograd does this. I did not check the tile size of the kernel.

### 3.3 Measured: the speed does not come from the autotuning

With autotuning off, JAX Float32 selects the same 10 convolution kernels at c16_n256 (same names, same order). The primal time is the same: 0.81 ms in both cases. So the cuDNN default choice is already the Winograd kernel.

In Float64 the autotuning matters. The primal time is 1.89 ms with autotuning and 3.71 ms without it. The adjoint time is 11.33 ms and 47.91 ms.

### 3.4 What the Float32 gain is made of

- The peak of the GPU in Float32 is 2 times the peak in Float64 (datasheet). The measured ratio of the convolution time is 3.5. So the Float32 peak explains a part, not all.
- The rest is consistent with the lower multiplication count of Winograd. I did not separate the two effects with an experiment.

### 3.5 What this means for STADE

STADE Float32 runs the 10 convolution kernels at 1.71 TFLOP/s nominal at c16_n256 and 1.66 at c64_n64. STADE Float64 runs them at 1.85 and 2.06. So STADE does not gain from Float32 in the convolution kernels. The kernel sum in Float32 is 2147 us against 372 us for JAX at c16_n256.

To match the JAX convolution time with a direct kernel, STADE would need 9.89 TFLOP/s. This is 71 % of the Float32 peak. JAX Float64 reaches 40 % of the Float64 peak with its direct kernels. STADE Float32 reaches 12 %. The arithmetic is mine (3.681 GFLOP divided by 372.3 us, divided by 14 TFLOP/s). It says a direct Float32 kernel in STADE needs a very high use of the peak to close the gap. It does not say this is impossible.

This supports the earlier expectation that a Float32 gather will not close the gap. It does not prove it. The gather lifted STADE Float64 by 1.3 to 1.4 times in the earlier measurement (ratio of the gaps before and after: 1.44/1.14, 1.40/1.06, 1.27/0.92, 1.02/0.79). I did not measure a Float32 gather.

## 4. Cause of the memory

### 4.1 Measured: the peak appears during the compile

Peak of the process (MB), primal at c16_n256 (`../memory_2026-11-29/MEMV2_B_result.json`, phase `diag_primal`; the first version of this table used runs with unread buffers on the device):

| | inputs on device | after compile | after first call | after 3 calls | temporary memory of the program |
|---|---:|---:|---:|---:|---:|
| Float32, autotuning on | 1.3 | 1826 | 1826 | 1826 | 12.8 |
| Float32, autotuning off | 1.3 | 1.3 | 43.7 | 43.7 | 12.8 |
| Float64, autotuning on | 3.0 | 456 | 456 | 456 | 25.6 |
| Float64, autotuning off | 3.0 | 3.0 | 89 | 89 | 25.6 |

The peak jumps during `compile()` and stays unchanged during the calls. With autotuning off the compile adds nothing. So the autotuning causes the jump.

The Float32 peak is 1826 to 1895 MB for all 8 programs (4 sizes, primal and adjoint). It does not depend on the size or on the program. The Float64 peak ranges from 217 to 484 MB.

### 4.2 Not measured: which allocation is the largest

I did not find the allocation that reaches 1.8 GB. My hypothesis: the autotuner allocates a scratch area for the candidate algorithms with a large workspace. Float32 has more candidates (Winograd, for example). The constant value suggests one fixed limit or one largest candidate. I did not check this. A check needs the XLA autotuner log or a flag that limits the scratch size.

### 4.3 Measured: the driver reading is larger than the peak

The corrected runs give 2850 to 4037 MB of driver memory for JAX in Float32. The JAX allocator holds the pool after the autotuning. So the driver reading counts memory that the program does not use after the compile. I did not measure whether the pool shrinks.

### 4.4 STADE against JAX without the compile peak

Source: `../memory_2026-11-29/MEMV2_tables.md`. STADE exact against three JAX readings. Footprint = bytes on the device before the first call (inputs and cotangents) plus the output bytes and the temporary bytes of the compiled program. It has no compile scratch.

| Precision | Size | Program | STADE exact (MB) | JAX peak (MB) | Gap | JAX footprint (MB) | Gap | JAX peak, autotune off (MB) | Gap |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| Float64 | c16_n256 | primal | 61.8 | 456 | 0.135 | 88 | 0.703 | 89 | 0.694 |
| Float64 | c16_n256 | adjoint | 232.6 | 484 | 0.480 | 223 | 1.044 | 341 | 0.683 |
| Float64 | c64_n64 | primal | 29.7 | 285 | 0.104 | 38 | 0.771 | 39 | 0.753 |
| Float64 | c64_n64 | adjoint | 86.6 | 271 | 0.320 | 94 | 0.921 | 114 | 0.760 |
| Float32 | c16_n256 | primal | 30.9 | 1826 | 0.017 | 44 | 0.707 | 44 | 0.706 |
| Float32 | c16_n256 | adjoint | 116.3 | 1840 | 0.063 | 110 | 1.056 | 169 | 0.690 |
| Float32 | c64_n64 | primal | 14.8 | 1836 | 0.008 | 25 | 0.603 | 33 | 0.443 |
| Float32 | c64_n64 | adjoint | 43.3 | 1843 | 0.023 | 51 | 0.849 | 620 | 0.070 |

Read the autotune-off column with care. With autotuning off, JAX can select other algorithms. The Float64 adjoint at c16_n256 is 4.2 times slower (section 3.3). The Float32 adjoint at c64_n64 selects a convolution with a large workspace (the peak is 620 MB). So this column is the memory of another program.

With the footprint, the Float32 memory gap of STADE is 0.6 to 0.7 for the primal and 0.85 to 1.06 for the adjoint. It is not 0.01. At c16_n256 the adjoint gap is above 1 in both precisions (1.04 and 1.06). STADE exact and the JAX footprint both halve from Float64 to Float32 (STADE 61.8 to 30.9 MB at c16_n256, primal). I did not test the memory ratio further.

## 5. Decision for the owner

The earlier decision (Float32 gather or accept the gap) stays open. The new facts for the decision:

1. The time gap in Float32 has a cause outside the STADE gather. JAX uses a different algorithm (Winograd), and STADE generates direct convolution.
2. A direct kernel needs 71 % of the Float32 peak to match JAX at c16_n256 (section 3.5).
3. The memory advantage of STADE in Float32 is much smaller than the earlier table showed, if the compile peak of JAX is not counted (section 4.4). At c16_n256 the STADE adjoint uses 6 % more memory than the JAX footprint.

I make no recommendation on a Winograd path in STADE. It is a change of the design of the convolution code. It needs an owner decision.

## 6. Limits

- One GPU model (V100 PCIe), one JAX version (0.12.0), one batch size.
- The kernel `unet2` only.
- One job for the speed. The time values are medians of 20 calls of one process each. I did not repeat the job. The memory values come from a second job (`MEMV2`).
- The trace of each program has 3 calls. The tables use the middle call.
- The nominal TFLOP/s above the peak is evidence for fewer multiplications. It is not a count of the multiplications of the kernel.
- The Winograd cause is not proven by removing Winograd. I did not look for an XLA flag or a cuDNN setting that removes it.
- I did not check if cuDNN offers a Winograd algorithm for Float64.
- The STADE kernel list in section 3.2 takes the 10 convolution kernels in launch order. The mapping to the layers assumes the same order as the layers. The STADE count is 10 at both sizes.
