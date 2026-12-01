# Measurement protocol: STADE and JAX on the Float32 transformer_block

Date of the measurements: 2026-12-01. This file describes how the numbers in `transformer_f32_measurements.h5` were made. It is a short version of `PROCEDURE.md` of the STADE benchmark kit (`benchmarks/stade_vs_jax`).

## 1. Contents of this folder

| File | Content |
|---|---|
| `plot_transformer_stade_vs_jax.py` | Standalone script. Reads the `.h5` file and draws the figure. |
| `transformer_f32_measurements.h5` | Runtime and memory numbers of STADE and JAX (jit). Layout in section 7. |
| `STADE_transformer_vs_JAX_f32_time_and_memory.png` | Figure. Runtime of STADE is the CUDA-event time. |
| `STADE_transformer_vs_JAX_f32_time_and_memory_hostclock.png` | Same figure. Runtime of STADE is the host-clock time (section 3.1). |
| `scripts/STADE_input_transformer_block.jl` | STADE input: the kernel in the Julia subset that STADE accepts. |
| `scripts/STADE_input_roles_transformer_block.json` | STADE input: the output arrays (`deps`) and the differentiated arrays. JAX uses the same sets. |
| `scripts/STADE_output_transformer_block_Y.jl` | STADE output that ran: generated CUDA code (primal, adjoint and launchers) of config Y, with the benchmark runner. |
| `scripts/STADE_output_transformer_block_Y_livepeak.jl` | The same script with `CUDA.unsafe_free!` replaced by `_track_free!`. It measures the live peak of memory (section 4.2). |
| `scripts/JAX_jax_ref.py` | JAX version of the kernel (`transformer_block`). |
| `scripts/JAX_time_fw.py` | JAX measurement driver (timing, memory and compile analysis). |

The STADE scripts and the JAX scripts come from the kit. They import other kit files (input generator `tools/inputs.jl`, size table `gpu/specs.py`, STADE source `src/STADE.jl`). To run them again, use the repository (commit `e5a7cb2`, folder `benchmarks/stade_vs_jax`).

## 2. What was compared

| | STADE | JAX |
|---|---|---|
| Version | v0.8.13 (commit `e5a7cb262c2a`, clean tree), Julia 1.11.9, CUDA.jl 6.3.1 | JAX 0.12.0, jaxlib 0.12.0, Python 3.12.7 |
| Precision | Float32 | Float32 (`jax_enable_x64` off) |
| Config | Y: `keep_push_pop = false`, `fuse_ii_loops = true`, `primal_outputs = false`, `fresh_gradient = true`, keep-forward, batched cuBLAS | `jax.jit` of the kernel. The adjoint is `jax.jit` of `jax.vjp`. |
| Primal call | One call of the generated function `transformer_block_cuda` | One call of the jitted function. It returns all arrays of `deps`. |
| Adjoint call | One call of `transformer_block_b_cuda` (forward sweep, reverse sweep, gradients) | One call of the jitted `vjp` function. It returns the gradients. |
| Not counted | Stack setup (`initstacks_*`), reset of inputs and gradient buffers, host transfers | Upload of inputs and cotangents, host transfers |

Machine: one Tesla V100-PCIE-16GB (node krakengpu1, driver 550.90.12 for JAX, CUDA 12.4 for STADE). One job at a time, no other process on the GPU (checked before each run). Sizes: d (model width) and T (sequence length): d512_T512, d1024_T1024, d2048_T1024. Batch size 1, no attention mask.

Both frameworks use the same input bytes. STADE builds them with `bench_inputs`. JAX reads the same values. Both use the same role file.

## 3. Runtime protocol

### 3.1 Timers

| Framework | Timer | What it counts |
|---|---|---|
| STADE, `events` | CUDA events around one call | GPU time from the first event to the last. Gaps between launches inside the call count. The wait before the call does not count. |
| STADE, `wall` | Host clock with a device synchronization | The host launch time and the GPU time. Same kind of timer as JAX. |
| JAX | Host clock (`time.perf_counter`) around one call and `jax.block_until_ready` | The host launch time and the GPU time. |

The STADE runner alternates the two timers: one call with events, one call with the host clock. Both see the same machine state. The h5 file holds both. The kit headline uses `wall` for both frameworks. The default figure uses `events` for STADE. The difference is largest for small cases (forward pass at d512_T512: ratio 1.15 with events, 1.32 with the host clock).

### 3.2 Steps of one timing

Each case runs in its own process. The steps are the same for the primal and for the adjoint.

1. Reset the inputs (STADE: copy the original inputs and gradient start values to the device. JAX: nothing, its functions do not change inputs). Synchronize.
2. Make the first call. It includes the compile time. It is not in the statistics.
3. Make warm-up calls (STADE: 1 to 4 calls, fewer when the first call is slow. JAX: 5 calls).
4. Make the timed calls. 30 calls in every cell of this data set. STADE resets and synchronizes before each call.
5. Report the median. The h5 file also holds q1, q3, minimum and maximum.

The runs do not flush the GPU caches. STADE copies the inputs back between calls. JAX does not. This changes the cache state and can favor JAX.

## 4. Memory protocol

Each memory number comes from its own run: one phase, one case, no timing.

### 4.1 Steps

1. STADE: settle the memory (`GC.gc()`, `CUDA.reclaim()`, twice). Read the baseline. JAX: read the baseline after one small device operation.
2. Put the inputs on the device. Phase `adjoint`: also put the gradient buffers and stacks (STADE) or the cotangents (JAX) on the device.
3. Make the first call (compile), then 3 calls.
4. Synchronize and read the memory.

STADE in the primal phase holds the inputs and the output buffers only. JAX holds the arrays that the function reads. JAX arrays that the function never reads (the output buffers of the STADE kernel) stay off the device (`unread_mb` in the h5 file).

### 4.2 Readings used in the figure

| Reading | Definition |
|---|---|
| STADE live peak (`live_peak_mb`) | Bytes of the arrays alive after the setup (inputs, output buffers, gradient buffers, stacks), plus the largest number of bytes of temporary arrays that one call holds at one time. The generated code frees each temporary array at once. The script `..._Y_livepeak.jl` counts the frees (`_track_free!`). |
| JAX resident footprint (`footprint_mb`) | Memory in use before the first call (inputs and cotangents), plus the output bytes and the temporary bytes of the compiled program (`memory_analysis()`). It has no compile scratch. |

Other readings in the h5 file:

- STADE `sum_of_allocations_mb`: live setup plus the sum of all allocations of one call, without the frees. It is an upper bound of the live peak. The control run (same script, frees not subtracted) reproduced this sum exactly in all three sizes.
- JAX `peak_mb`: `peak_bytes_in_use` after 3 calls. It includes scratch memory of the compile, so it is larger than the footprint.
- `driver_peak_mb` (STADE and JAX): reading of the GPU driver above the baseline. The allocators round it up and it holds one-time library memory, so do not use it for small cases.

The ratio against `peak_mb` (JAX) is lower than the ratio against the footprint: 0.27 to 0.99 forward and 0.47 to 0.93 adjoint. Quote the range between the two JAX readings, not one value.

## 5. Check of the results

- Every case wrote non-zero gradients (elements changed: 5 249 024, 29 380 608 and 58 757 118 at the three sizes).
- The gradient checksums of STADE config Y agree with the Float32 config without batched cuBLAS to 6e-9 or better, and with Float64 to 9e-8 or better. On the small check case the gradient error against the CPU is 7.1e-6.
- The Float32 STADE scripts hold no Float64 word and no Float64 literal.
- JAX: `tools/test_jax_unread.py` of the kit checks that leaving the unread arrays off the device does not change the output norms or the gradient norms.

## 6. Limits

1. The STADE event timer and the JAX host timer are different instruments (section 3.1).
2. The STADE adjoint zeroes the cotangent of every output buffer. The JAX adjoint does not. This adds work to STADE in the adjoint (measured at 13 to 19 % of the time for two other kernels, not measured for this one).
3. The memory ratios compare different scopes: the live arrays of the CUDA.jl pool (STADE) against XLA buffers (JAX).
4. Forward-pass memory of STADE is above the JAX footprint at the two larger sizes (1.32 and 1.24). I think the staging array of the largest matrix product (67 MB at d1024) explains a part of it. This was not tested.
5. One machine, one job for each phase. A change below 5 % between two runs of the same code is noise.
6. Config Y is opt-in (`STADE_CUBLAS_BATCHED=1`). The default Float32 config is slower: config Y has a 12 to 14 % shorter adjoint time at these sizes.

## 7. Layout of the h5 file

Units: seconds for time, megabytes (1e6 bytes) for memory.

```
/time/<fw>/<size>/<program>/<timer>/{median,q1,q3,min,max}   attribute n = 30
    fw: stade_Y | jax_J32      program: primal | adjoint      timer: events (STADE only) | wall
/memory/stade_Y/<size>/<program>/{live_peak_mb, sum_of_allocations_mb, driver_peak_mb, inputs_mb, [live_setup_mb: adjoint only]}
/memory/jax_J32/<size>/<program>/{footprint_mb, peak_mb, driver_peak_mb, unread_mb}
/meta   attributes: device, versions, jobs, definitions
```

Sources: jobs F32B1 (time, Slurm 2106110) and F32M1 (memory, Slurm 2106315). Raw job results: `benchmarks/stade_vs_jax/results/f32batched_2026-12-01/`.
