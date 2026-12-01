# Measurement protocol: STADE and JAX on the Float32 3D compressible Euler step

Date of the measurements: 2026-12-01. This file describes how the numbers in `euler3d_f32_measurements.h5` were made. It is a short version of `PROCEDURE.md` of the STADE benchmark kit (`benchmarks/stade_vs_jax`). The results note is `results/euler3d_2026-12-01/EU3.md` of the kit.

## 1. Contents of this folder

| File | Content |
|---|---|
| `plot_euler3d_stade_vs_jax.py` | Standalone script. Reads the `.h5` file and draws the figure. Default: host clock and span in one PNG. `--readings wall` or `--readings span` draws one reading. `--variants` writes the three PNG files. Each reading keeps its color. |
| `euler3d_f32_measurements.h5` | Runtime and memory numbers of STADE and JAX (jit). Layout in section 8. |
| `STADE_euler3d_vs_JAX_f32_time_and_memory.png` | Figure. Runtime: host clock and GPU span, both from job EU3. Memory: STADE live peak against JAX resident footprint. |
| `STADE_euler3d_vs_JAX_f32_time_and_memory_hostclock_only.png`, `..._span_only.png` | Same figure with the host-clock bars only, or the span bars only. |
| `scripts/STADE_input_euler3d_step.jl` | STADE input: the kernel in the Julia subset that STADE accepts. |
| `scripts/gen_euler3d_kernel.py` | Python script that writes the STADE input. |
| `scripts/test_euler3d.py` | Physics test of the kernel (conservation, uniform flow, axis permutation) with three sabotage cases. |
| `scripts/STADE_input_roles_euler3d_step.json` | STADE input: the output arrays (`deps`: `rhon`, `mxn`, `myn`, `mzn`, `enern`) and the differentiated arrays (`indeps`: `rho`, `mx`, `my`, `mz`, `ener`). JAX uses the same sets. |
| `scripts/STADE_output_euler3d_step_T.jl` | STADE output that ran in job EU3: generated CUDA code (primal, adjoint and launchers) of config T, with the benchmark runner. |
| `scripts/JAX_jax_ref.py` | JAX version of the kernel (`euler3d_step`). |
| `scripts/JAX_time_fw.py` | JAX measurement driver (timing, throughput, profile range, memory and compile analysis). |
| `scripts/span_report.py` | Reads the nsys kernel table and computes span and busy time (section 4). |

The STADE scripts and the JAX scripts come from the kit. They import other kit files (input generator `tools/inputs.jl`, size table `gpu/specs.py`, STADE source `src/STADE.jl`). To run them again, use the repository (folder `benchmarks/stade_vs_jax`). The generated code comes from STADE v0.8.13 (commit `e5a7cb2`). The runner in the scripts is the runner of kit commit `0d7d5fa` (v0.8.23, runner v0.8.18).

## 2. What was compared

| | STADE | JAX |
|---|---|---|
| Version | v0.8.13 sources, Julia 1.11.9, CUDA.jl 6.3.1 | JAX 0.12.0, jaxlib 0.12.0, Python 3.12.7 |
| Precision | Float32 | Float32 (`jax_enable_x64` off) |
| Config | T: `keep_push_pop = false`, `fuse_ii_loops = true`, `primal_outputs = false`, `fresh_gradient = true`. The batched cuBLAS option and the keep-forward option do not apply: the kernel has no matrix product. | `jax.jit` of the kernel. The adjoint is `jax.jit` of `jax.vjp`. |
| Primal call | One call of the generated function `euler3d_step_cuda` | One call of the jitted function. It returns all arrays of `deps`. |
| Adjoint call | One call of `euler3d_step_b_cuda` (forward sweep, reverse sweep, gradients) | One call of the jitted `vjp` function. It returns the gradients. |
| Not counted | Stack setup (`initstacks_*`), reset of inputs and gradient buffers, host transfers | Upload of inputs and cotangents, host transfers |

Machine: one Tesla V100-PCIE-16GB (node krakengpu1, driver 550.90.12). One job at a time, no other process on the GPU (checked before each run). Both frameworks use the same input bytes and the same role file.

Kernel: one finite-volume step of the 3D compressible Euler equations (ideal gas, gamma = 1.4) on an n x n x n periodic grid with 5 fields (density, three momenta, total energy). MUSCL reconstruction with the minmod limiter, Rusanov flux, forward Euler (dt/dx = 0.08). Gather form: one flattened loop over the cells, each cell reads a cross of 13 cells, computes the slopes and the six face fluxes, and writes only itself. Sizes: n = 128, 192 and 224 cells per direction (2.1 M, 7.1 M and 11.2 M cells), labels `bench_n128`, `bench_n192`, `bench_n224`. The generated CUDA code has one kernel for the primal and one for the adjoint, no stack and no allocation. The size 256 is measured for STADE, but JAX runs out of memory there in the time phase (section 7).

## 3. Runtime readings

All readings are the time of one call. All readings of the figure come from one job (EU3), so the machine state is the same for both frameworks.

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
2. Make the first call and 30 warm-up calls before the range. Without the warm-up calls, the GPU ran at a lower clock and the STADE kernels were longer.
3. Inside the range, make 3 calls. STADE does not reset the inputs inside the range.
4. `span_report.py` reads the kernel table (start, duration, name). It splits the table into 3 calls with the same number of operations each. It checks that the three calls have the same sequence of kernel names, that the operations do not overlap the next call, and that the number of rows is a multiple of 3.
5. For each call: span = last end minus first start. Busy = length of the union of the intervals.
6. Report the median of the 3 calls.

nsys adds host time between launches. A case that is launch-bound is not the same case under nsys (section 7, item 3).

## 5. Memory protocol

Each memory number comes from its own run: one phase, one case, no timing. The memory runs are in job EU1.

### 5.1 Steps

1. STADE: settle the memory (`GC.gc()`, `CUDA.reclaim()`, twice). Read the baseline. JAX: read the baseline after one small device operation.
2. Put the inputs on the device. Phase `adjoint`: also put the gradient buffers (STADE) or the cotangents (JAX) on the device.
3. Make the first call (compile), then 3 calls.
4. Synchronize and read the memory.

STADE in the primal phase holds the inputs and the output buffers only. JAX holds the arrays that the function reads. JAX arrays that the function never reads stay off the device (`unread_mb` in the h5 file).

### 5.2 Readings used in the figure

| Reading | Definition |
|---|---|
| STADE live peak (`live_peak_mb`) | Bytes of the arrays alive after the setup (inputs, output buffers, gradient buffers), plus the largest number of bytes of temporary arrays that one call holds at one time. The launcher of the generated code allocates no array (checked with `tools/alloc_scan.py`), and the generated code has no stack. The live peak is therefore the live setup: 10 arrays and, for the adjoint, 10 gradient arrays. The run asserts that the allocation of one call is 0. |
| JAX resident footprint (`footprint_mb`) | Memory in use before the first call (inputs and cotangents), plus the output bytes and the temporary bytes of the compiled program (`memory_analysis()`). It has no compile scratch. |

The primal memory of STADE comes from config S (Float32 default). The primal code of config S and of config T is the same. The adjoint memory comes from config T. The adjoint memory of S and T is the same.

Other readings in the h5 file:

- STADE `sum_of_allocations_mb`: the same number as the live peak here, because the call allocates nothing.
- JAX `peak_mb`: `peak_bytes_in_use` after 3 calls. It includes scratch memory of the compile, so it is larger than the footprint.
- `driver_peak_mb` (STADE and JAX): reading of the GPU driver above the baseline. The allocators round it up and it holds one-time library memory, so do not use it for small cases.

The ratio against `peak_mb` (JAX) is 0.20 to 0.21 forward and 0.14 to 0.16 adjoint. The ratio against the footprint is 0.20 to 0.21 and 0.15 to 0.16. The two JAX readings agree here, because the compile scratch is small against the temporary arrays. The JAX memory at size 256 (`bench_n256`) is in the h5 file (job EU1) and is not in the figure.

## 6. Check of the results

- Every case wrote many non-zero gradient elements (elements changed: 10 485 760, 35 389 440, 56 197 120 and 83 886 080 at the four sizes, that is 5 for each cell).
- CPU: the adjoint against central finite differences (7.8e-11) and against the tangent code (1.9e-16), for four flag combinations. The parity against JAX in Float64: primal 0 and gradient 3.6e-16 (size tiny) and 6.0e-16 (size small).
- `scripts/test_euler3d.py` (JAX twin, Float64): a uniform flow does not change, the sums of the five fields are conserved to 3e-16, and the step commutes with a swap of the x and z axes to 4.4e-16. Three deliberate errors (pressure without the mz term, a wrong tangent momentum in the x flux, a wrong sign of the z energy flux) are all caught.
- GPU, Float64 (config A): the element-wise error against the CPU reference is 1.9e-16 (primal) and 4.1e-16 (gradient) at size tiny.
- GPU, Float32 (config T): the element-wise error against the CPU reference is 5.6e-8 (primal) and 2.6e-7 (gradient) at size tiny.
- Config S (Float32 default) and config T give the same gradient: the sums of the absolute values are identical at all sizes. The primal memory of the figure comes from config S, the adjoint memory from config T.
- The generated device code of the Float32 script has no Float64 literal and no Float64 word.
- Check of the nsys data: STADE `busy` and `span` are equal (one operation per call), and the five readings agree within 0.06 in the ratio.

## 7. Limits

1. The ratios of this data set are STADE time over JAX time. Ratio below 1: STADE is faster.
2. The five readings agree at all sizes: the spread of the ratio is 0.06 or less in each of the six cases. The calls are long (0.8 ms or more), so the nsys gaps do not change the span.
3. JAX runs out of memory at size 256 in its time phase (`RESOURCE_EXHAUSTED`, 7.19 GiB requested: the temporary memory of the compiled adjoint). The nsys, throughput and memory phases of JAX run at size 256 (jobs EU1 and EU2). The figure uses sizes 128, 192 and 224, where every reading exists for both frameworks.
4. The GPU clock is not locked (no administrator rights). In job EU3 both frameworks ran at the same SM clock in each size (1245 MHz at 128 and 1380 MHz at 224 in the busy samples). In job EU2 they did not at size 128, so use job EU3.
5. The STADE adjoint zeroes the cotangent of every output buffer. The JAX adjoint does not. This adds work to STADE. It is not measured for this kernel.
6. The memory ratios compare different scopes: the live arrays of the CUDA.jl pool (STADE) against XLA buffers (JAX).
7. The JAX function is a plain `jnp.roll` implementation. I did not test a hand-fused JAX version (Pallas or a custom call) or `jax.checkpoint`.
8. The adjoint of STADE takes 5.5 to 6.1 times the primal time and the JAX adjoint 2.9 to 3.4 times. The STADE adjoint kernel adds the gradient of each of the 65 values that a cell reads with an atomic addition. The cost of these additions is not isolated.
9. The kernel is one time step. dt/dx is a literal. The stability over many steps is not checked.
10. Three jobs, one machine. A change below 5 % between two runs of the same code is noise. The host-clock ratios of jobs EU1, EU2 and EU3 at sizes 128 and 192 differ by 0.003 or less.

## 8. Layout of the h5 file

Units: seconds for time, megabytes (1e6 bytes) for memory.

```
/runtime/<job>/<fw>/<size>/<program>/<reading>/{median,q1,q3,min,max}   attribute n
    job: EU3 (all readings, one GPU state: the figure) | EU2 (all readings, sizes 128, 192, 256) | EU1 (events and wall only, sizes 128, 192, 256)
    fw: stade_T | jax_J32      program: primal | adjoint
    reading: wall | events (STADE only) | throughput (EU3 and EU2 only; attribute calls_per_repetition = 30)
/gpu_timeline/<job>/<fw>/<size>/<program>/{span_s[3], busy_s[3], span_median_s, busy_median_s, operations_per_call, trace_csv}
    attributes: capture, sm_clock_busy_median_mhz
/memory/stade_T/<size>/<program>/{live_peak_mb, sum_of_allocations_mb, driver_peak_mb, inputs_mb, [live_setup_mb: adjoint only]}
/memory/jax_J32/<size>/<program>/{footprint_mb, peak_mb, driver_peak_mb, unread_mb}
/meta   attributes: device, versions, jobs, definitions of the readings
```

Sources: jobs EU3 (time, throughput, nsys and memory; Slurm 2106707), EU2 (time, throughput and nsys; Slurm 2106705) and EU1 (time and memory; Slurm 2106699). Raw job results: `benchmarks/stade_vs_jax/results/euler3d_2026-12-01/`. The script `make_h5.py` of that folder builds the h5 file from the raw results.
