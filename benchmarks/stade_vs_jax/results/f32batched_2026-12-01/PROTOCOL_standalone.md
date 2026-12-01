# Measurement protocol: STADE and JAX on the Float32 transformer_block

Date of the measurements: 2026-12-01. This file describes how the numbers in `transformer_f32_measurements.h5` were made. It is a short version of `PROCEDURE.md` of the STADE benchmark kit (`benchmarks/stade_vs_jax`). The details of the GPU-timeline measurement are in `SPAN.md` of the same result folder.

## 1. Contents of this folder

| File | Content |
|---|---|
| `plot_transformer_stade_vs_jax.py` | Standalone script. Reads the `.h5` file and draws the figure. Default: host clock and span in one PNG. `--readings wall` or `--readings span` draws one reading. `--variants` writes the three PNG files. Each reading keeps its color. |
| `transformer_f32_measurements.h5` | Runtime and memory numbers of STADE and JAX (jit). Layout in section 8. |
| `STADE_transformer_vs_JAX_f32_time_and_memory_hostclock_only.png`, `..._span_only.png` | Same figure with the host-clock bars only, or the span bars only. |
| `STADE_transformer_vs_JAX_f32_time_and_memory.png` | Figure. Runtime: host clock and GPU span, both from job SPAN2. Memory: STADE live peak against JAX resident footprint. |
| `scripts/STADE_input_transformer_block.jl` | STADE input: the kernel in the Julia subset that STADE accepts. |
| `scripts/STADE_input_roles_transformer_block.json` | STADE input: the output arrays (`deps`) and the differentiated arrays. JAX uses the same sets. |
| `scripts/STADE_output_transformer_block_Y.jl` | STADE output that ran in job SPAN2: generated CUDA code (primal, adjoint and launchers) of config Y, with the benchmark runner. |
| `scripts/STADE_output_transformer_block_Y_livepeak.jl` | STADE output of job F32M1 (memory). `CUDA.unsafe_free!` is replaced by `_track_free!`. It measures the live peak of memory (section 5.2). |
| `scripts/JAX_jax_ref.py` | JAX version of the kernel (`transformer_block`). |
| `scripts/JAX_time_fw.py` | JAX measurement driver (timing, throughput, profile range, memory and compile analysis). |
| `scripts/span_report.py` | Reads the nsys kernel table and computes span and busy time (section 4). |

The STADE scripts and the JAX scripts come from the kit. They import other kit files (input generator `tools/inputs.jl`, size table `gpu/specs.py`, STADE source `src/STADE.jl`). To run them again, use the repository (folder `benchmarks/stade_vs_jax`). The generated code comes from STADE v0.8.13 (commit `e5a7cb2`). The runner in the scripts is the runner of kit commit `0f2e790` (v0.8.18).

## 2. What was compared

| | STADE | JAX |
|---|---|---|
| Version | v0.8.13 (commit `e5a7cb262c2a`, clean tree), Julia 1.11.9, CUDA.jl 6.3.1 | JAX 0.12.0, jaxlib 0.12.0, Python 3.12.7 |
| Precision | Float32 | Float32 (`jax_enable_x64` off) |
| Config | Y: `keep_push_pop = false`, `fuse_ii_loops = true`, `primal_outputs = false`, `fresh_gradient = true`, keep-forward, batched cuBLAS | `jax.jit` of the kernel. The adjoint is `jax.jit` of `jax.vjp`. |
| Primal call | One call of the generated function `transformer_block_cuda` | One call of the jitted function. It returns all arrays of `deps`. |
| Adjoint call | One call of `transformer_block_b_cuda` (forward sweep, reverse sweep, gradients) | One call of the jitted `vjp` function. It returns the gradients. |
| Not counted | Stack setup (`initstacks_*`), reset of inputs and gradient buffers, host transfers | Upload of inputs and cotangents, host transfers |

Machine: one Tesla V100-PCIE-16GB (node krakengpu1, driver 550.90.12). One job at a time, no other process on the GPU (checked before each run). Sizes: d (model width) and T (sequence length): d512_T512, d1024_T1024, d2048_T1024. Batch size 1, no attention mask.

Both frameworks use the same input bytes and the same role file.

## 3. Runtime readings

All readings are the time of one call. All readings of the figure come from one job (SPAN2), so the machine state is the same for both frameworks.

| Reading | Instrument | What it counts |
|---|---|---|
| `wall` | Host clock around one call and a device synchronization (JAX: `block_until_ready`) | Host launch time and GPU time. This is the headline of the kit. It is the same instrument for both frameworks. |
| `events` | CUDA events around one call. STADE only. | GPU time from the first event to the last. The wait before the call does not count. JAX has no equivalent. |
| `throughput` | 30 calls one after the other, one synchronization at the end, 7 repetitions. The time of one call is the time of the repetition divided by 30. | Launch time that overlaps with GPU time does not count. Same instrument for both frameworks. |
| `span` | nsys. Last end minus first start of the GPU operations of one call. | GPU time with the idle gaps between the operations. Host time before the first operation does not count. Same instrument for both frameworks. |
| `busy` | nsys. Length of the union of the intervals of the GPU operations of one call. | GPU time without idle gaps. Same instrument for both frameworks. |

Host share of a call: `wall` minus `span`.

Which reading answers which question:

- `wall` answers: how long does a user wait for one call?
- `span` and `busy` answer: how good is the code that each framework generated, with the host launcher taken out?
- `throughput` answers: how long does one call take when the host queues the calls ahead?

The default figure shows `wall` and `span`. Use `--readings wall,span,throughput,busy,events` for all five. That figure is crowded.

## 4. Steps of each reading

Each case runs in its own process. The steps are the same for the primal and for the adjoint.

### 4.1 `wall` and `events`

1. Reset the inputs (STADE: copy the original inputs and gradient start values to the device. JAX: nothing). Synchronize.
2. Make the first call. It includes the compile time. It is not in the statistics.
3. Make warm-up calls (STADE: 1 to 4 calls, fewer when the first call is slow. JAX: 5 calls).
4. Make 30 timed calls. STADE resets and synchronizes before each call. STADE alternates one call with events and one call with the host clock.
5. Report the median. The h5 file also holds q1, q3, minimum and maximum.

### 4.2 `throughput`

1. Make the first call and 4 warm-up calls.
2. Make 7 repetitions. One repetition is 30 calls one after the other with one synchronization at the end.
3. STADE does not reset the inputs between the 30 calls. The adjoint adds into its gradient buffers, and the time of a call does not depend on the values.
4. Report the median of the 7 times per call.

### 4.3 `span` and `busy` (nsys)

1. Start the program under `nsys profile` with `--trace=cuda --cuda-graph-trace=node`. The capture range is set with `cuProfilerStart` and `cuProfilerStop`.
2. Make the first call and 30 warm-up calls before the range. Without them the GPU ran at a lower clock and the STADE kernels were 3 to 11 % longer. A first run with 2 warm-up calls (job SPAN1) is discarded for this reason. The file is kept as `SPAN1_result_discarded_no_warmup.json`.
3. Inside the range, make 3 calls. STADE does not reset the inputs inside the range.
4. `span_report.py` reads the kernel table (start, duration, name). It splits the table into 3 calls with the same number of operations each. It checks that the three calls have the same sequence of kernel names, that the operations do not overlap the next call, and that the number of rows is a multiple of 3.
5. For each call: span = last end minus first start. Busy = length of the union of the intervals.
6. Report the median of the 3 calls.

nsys adds host time between launches. A case that is launch-bound is not the same case under nsys (section 7, item 3).

## 5. Memory protocol

Each memory number comes from its own run: one phase, one case, no timing.

### 5.1 Steps

1. STADE: settle the memory (`GC.gc()`, `CUDA.reclaim()`, twice). Read the baseline. JAX: read the baseline after one small device operation.
2. Put the inputs on the device. Phase `adjoint`: also put the gradient buffers and stacks (STADE) or the cotangents (JAX) on the device.
3. Make the first call (compile), then 3 calls.
4. Synchronize and read the memory.

STADE in the primal phase holds the inputs and the output buffers only. JAX holds the arrays that the function reads. JAX arrays that the function never reads (the output buffers of the STADE kernel) stay off the device (`unread_mb` in the h5 file).

### 5.2 Readings used in the figure

| Reading | Definition |
|---|---|
| STADE live peak (`live_peak_mb`) | Bytes of the arrays alive after the setup (inputs, output buffers, gradient buffers, stacks), plus the largest number of bytes of temporary arrays that one call holds at one time. The generated code frees each temporary array at once. The script `..._Y_livepeak.jl` counts the frees (`_track_free!`). |
| JAX resident footprint (`footprint_mb`) | Memory in use before the first call (inputs and cotangents), plus the output bytes and the temporary bytes of the compiled program (`memory_analysis()`). It has no compile scratch. |

Other readings in the h5 file:

- STADE `sum_of_allocations_mb`: live setup plus the sum of all allocations of one call, without the frees. It is an upper bound of the live peak. The control run reproduced this sum exactly in all three sizes.
- JAX `peak_mb`: `peak_bytes_in_use` after 3 calls. It includes scratch memory of the compile, so it is larger than the footprint.
- `driver_peak_mb` (STADE and JAX): reading of the GPU driver above the baseline. The allocators round it up and it holds one-time library memory, so do not use it for small cases.

The ratio against `peak_mb` (JAX) is lower than the ratio against the footprint: 0.27 to 0.99 forward and 0.47 to 0.93 adjoint. Quote the range between the two JAX readings, not one value.

## 6. Check of the results

- Every case wrote non-zero gradients (elements changed: 5 249 024, 29 380 608 and 58 757 118 at the three sizes).
- The gradient checksums of STADE config Y agree with the Float32 config without batched cuBLAS to 6e-9 or better, and with Float64 to 9e-8 or better.
- The generated device code of the Float32 STADE script (everything before the runner) has no Float64 literal and no Float64 array. The header has a Float64 method and a Float32 method of one atomic helper (`__stade_wa_runs!`). A Float32 run calls the Float32 method. The runner holds Float64 values on the host (reference and statistics).
- JAX: `tools/test_jax_unread.py` of the kit checks that leaving the unread arrays off the device does not change the output norms or the gradient norms.
- The new phases have chain tests with sabotage cases that must fail: `tools/test_thr_chain.sh`, `tools/test_prof_chain.sh` and `tools/test_span_report.py`.
- Check of the nsys data: STADE `busy` agrees with STADE `events` to 1.1 % or better at d1024 and d2048 (adjoint at d1024: 9.65 ms and 9.74 ms). At d512 they differ (primal: 0.60 ms and 0.68 ms), because the call is launch-bound and `events` counts the gaps.

## 7. Limits

1. The ratios of this data set are STADE time over JAX time. Ratio above 1: STADE is slower.
2. The five readings agree at d1024 and d2048: the spread of the ratio is 0.05 or less in each of the four cases (primal and adjoint). They do not agree at d512, where the cases are launch-bound. There the span ratio is 1.38 (primal) and 1.28 (adjoint), and the busy ratio is 1.12 and 1.21. The difference between span and busy is idle time between kernels.
3. nsys perturbs the host side. The span of a launch-bound case includes the launch gaps that nsys makes longer. Read the d512 span as an upper bound.
4. The GPU clock is not locked (no administrator rights). The median SM clock during busy samples was between 1245 and 1380 MHz and was different between runs and frameworks. It is a property of the load and the power limit. It changes the time by a few percent.
5. The JAX time at d512 changed by about 8 % between jobs F32B1 and SPAN2. A difference of this size at d512 is noise.
6. The STADE adjoint zeroes the cotangent of every output buffer. The JAX adjoint does not. This adds work to STADE (measured at 13 to 19 % of the time for two other kernels, not measured for this one).
7. The memory ratios compare different scopes: the live arrays of the CUDA.jl pool (STADE) against XLA buffers (JAX).
8. Forward-pass memory of STADE is above the JAX footprint at the two larger sizes (1.32 and 1.24). I think the staging array of the largest matrix product explains a part of it. This was not tested.
9. One machine, one job for each phase. A change below 5 % between two runs of the same code is noise.
10. Config Y is opt-in (`STADE_CUBLAS_BATCHED=1`). The default Float32 config is slower: config Y has a 12 to 14 % shorter adjoint time at these sizes.

## 8. Layout of the h5 file

Units: seconds for time, megabytes (1e6 bytes) for memory.

```
/runtime/<job>/<fw>/<size>/<program>/<reading>/{median,q1,q3,min,max}   attribute n
    job: SPAN2 (all readings, one GPU state) | F32B1 (earlier job: events and wall only, a check of the repeatability)
    fw: stade_Y | jax_J32      program: primal | adjoint
    reading: wall | events (STADE only) | throughput (SPAN2 only; attribute calls_per_repetition = 30)
/gpu_timeline/SPAN2/<fw>/<size>/<program>/{span_s[3], busy_s[3], span_median_s, busy_median_s, operations_per_call, trace_csv}
    attributes: capture, sm_clock_busy_median_mhz
/memory/stade_Y/<size>/<program>/{live_peak_mb, sum_of_allocations_mb, driver_peak_mb, inputs_mb, [live_setup_mb: adjoint only]}
/memory/jax_J32/<size>/<program>/{footprint_mb, peak_mb, driver_peak_mb, unread_mb}
/meta   attributes: device, versions, jobs, definitions of the readings
```

Sources: jobs SPAN2 (time, throughput and nsys; Slurm 2106500), F32B1 (time; Slurm 2106110) and F32M1 (memory; Slurm 2106315). Raw job results: `benchmarks/stade_vs_jax/results/f32batched_2026-12-01/`. The script `make_h5.py` of that folder builds the h5 file from the raw results.
