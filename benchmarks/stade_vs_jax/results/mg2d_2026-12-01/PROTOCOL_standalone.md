# Measurement protocol: STADE and JAX on the Float32 geometric multigrid solver (2D Poisson)

Date of the measurements: 2026-12-01. This file describes how the numbers in `mg2d_f32_measurements.h5` were made. It is a short version of `PROCEDURE.md` of the STADE benchmark kit (`benchmarks/stade_vs_jax`). The results note is `results/mg2d_2026-12-01/MG.md` of the kit.

## 1. Contents of this folder

| File | Content |
|---|---|
| `plot_mg2d_stade_vs_jax.py` | Standalone script. Reads the `.h5` file and draws the figure. Default: host clock and span in one PNG. `--readings wall` or `--readings span` draws one reading. `--variants` writes the three PNG files. Each reading keeps its color. |
| `mg2d_f32_measurements.h5` | Runtime and memory numbers of STADE and JAX (jit). Layout in section 8. |
| `STADE_mg2d_vs_JAX_f32_time_and_memory.png` | Figure. Runtime: host clock and GPU span, both from job MG2. Memory: STADE live peak against JAX resident footprint. |
| `STADE_mg2d_vs_JAX_f32_time_and_memory_hostclock_only.png`, `..._span_only.png` | Same figure with the host-clock bars only, or the span bars only. |
| `scripts/STADE_input_mg2d_poisson.jl` | STADE input: the kernel in the Julia subset that STADE accepts. |
| `scripts/gen_mg2d_kernel.py` | Python script that writes the STADE input. |
| `scripts/STADE_input_roles_mg2d_poisson.json` | STADE input: the output arrays (`deps`) and the differentiated arrays (`indeps`). Both sets are `f`, `nrm`, `r`, `t`, `u`. JAX uses the same sets. |
| `scripts/STADE_output_mg2d_poisson_T.jl` | STADE output that ran in job MG2: generated CUDA code (primal, adjoint and launchers) of config T, with the benchmark runner. |
| `scripts/JAX_jax_ref.py` | JAX version of the kernel (`mg2d_poisson`). |
| `scripts/JAX_time_fw.py` | JAX measurement driver (timing, throughput, profile range, memory and compile analysis). |
| `scripts/span_report.py` | Reads the nsys kernel table and computes span and busy time (section 4). |

The STADE scripts and the JAX scripts come from the kit. They import other kit files (input generator `tools/inputs.jl`, size table `gpu/specs.py`, STADE source `src/STADE.jl`). To run them again, use the repository (folder `benchmarks/stade_vs_jax`). The generated code comes from STADE v0.8.13 (commit `e5a7cb2`). The runner in the scripts is the runner of kit commit `f54e438` (v0.8.21, runner v0.8.18).

## 2. What was compared

| | STADE | JAX |
|---|---|---|
| Version | v0.8.13 sources, Julia 1.11.9, CUDA.jl 6.3.1 | JAX 0.12.0, jaxlib 0.12.0, Python 3.12.7 |
| Precision | Float32 | Float32 (`jax_enable_x64` off) |
| Config | T: `keep_push_pop = false`, `fuse_ii_loops = true`, `primal_outputs = false`, `fresh_gradient = true`. The batched cuBLAS option and the keep-forward option do not apply: the kernel has no matrix product. | `jax.jit` of the kernel. The adjoint is `jax.jit` of `jax.vjp`. |
| Primal call | One call of the generated function `mg2d_poisson_cuda` | One call of the jitted function. It returns all arrays of `deps`. |
| Adjoint call | One call of `mg2d_poisson_b_cuda` (forward sweep, reverse sweep, gradients) | One call of the jitted `vjp` function. It returns the gradients. |
| Not counted | Stack setup (`initstacks_*`), reset of inputs and gradient buffers, host transfers | Upload of inputs and cotangents, host transfers |

Machine: one Tesla V100-PCIE-16GB (node krakengpu1, driver 550.90.12). One job at a time, no other process on the GPU (checked before each run). Both frameworks use the same input bytes and the same role file.

Kernel: geometric multigrid solver of -laplace(u) = f on the unit square with u = 0 on the boundary. It has 8 grids with a fixed number of levels, a 5-point stencil, weighted Jacobi relaxation (omega = 0.8) written to a second array, full-weighting restriction, bilinear prolongation, and V-cycles. Sizes: nf = 511, 1023 and 2047 interior points per direction (`bench_n511`, `bench_n1023`, `bench_n2047`). The benchmark uses 3 V-cycles, 1 relaxation pair before the restriction, 1 sweep and 1 pair after the prolongation (V(2,3)), and 16 relaxation pairs on the coarsest grid. The kernel does not use `mg_vcycle.jl` of the corpus. Every sweep is an independent loop over a flattened grid, and the sizes and offsets of the 8 grids are set once before the loops. The generated CUDA code has no stack.

## 3. Runtime readings

All readings are the time of one call. All readings of the figure come from one job (MG2), so the machine state is the same for both frameworks.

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

Each memory number comes from its own run: one phase, one case, no timing. The memory runs are in job MG1.

### 5.1 Steps

1. STADE: settle the memory (`GC.gc()`, `CUDA.reclaim()`, twice). Read the baseline. JAX: read the baseline after one small device operation.
2. Put the inputs on the device. Phase `adjoint`: also put the gradient buffers (STADE) or the cotangents (JAX) on the device.
3. Make the first call (compile), then 3 calls.
4. Synchronize and read the memory.

STADE in the primal phase holds the inputs and the output buffers only. JAX holds the arrays that the function reads. JAX arrays that the function never reads stay off the device (`unread_mb` in the h5 file).

### 5.2 Readings used in the figure

| Reading | Definition |
|---|---|
| STADE live peak (`live_peak_mb`) | Bytes of the arrays alive after the setup (inputs, output buffers, gradient buffers), plus the largest number of bytes of temporary arrays that one call holds at one time. The launcher of the generated code allocates no array (checked with `tools/alloc_scan.py`), and the generated code has no stack. The live peak is therefore the live setup. The run asserts that the allocation of one call is 0. |
| JAX resident footprint (`footprint_mb`) | Memory in use before the first call (inputs and cotangents), plus the output bytes and the temporary bytes of the compiled program (`memory_analysis()`). It has no compile scratch. |

The primal memory of STADE comes from config S (Float32 default). The primal code of config S and of config T is the same. The adjoint memory comes from config T. The adjoint memory of S and T is the same.

Other readings in the h5 file:

- STADE `sum_of_allocations_mb`: the same number as the live peak here, because the call allocates nothing.
- JAX `peak_mb`: `peak_bytes_in_use` after 3 calls. It includes scratch memory of the compile, so it is larger than the footprint.
- `driver_peak_mb` (STADE and JAX): reading of the GPU driver above the baseline. The allocators round it up and it holds one-time library memory, so do not use it for small cases.

The ratio against `peak_mb` (JAX) is lower than the ratio against the footprint: 0.12 to 0.14 forward and 0.21 adjoint, against 0.14 to 0.15 and 0.24 to 0.25. Quote the range between the two JAX readings, not one value.

## 6. Check of the results

- Every case wrote many non-zero gradient elements (elements changed: 1 128 823, 4 529 455 and 18 146 239 at the three sizes).
- CPU: the tangent against central differences, the dot-product identity of tangent and adjoint, and the parity against JAX (relative difference 1.28e-13 in Float64). `tools/test_mg2d_convergence.py` checks that one V-cycle reduces the residual by a factor of 0.2 or better at nf = 255, 511 and 1023. Three wrong variants of the kernel (half the prolongation, a restriction twice too large, 3 coarse sweeps on a 15 x 15 grid) all fail this test.
- GPU, Float64 (config A, sizes `tiny` and n511): the element-wise error of the primal against the CPU reference is 3.6e-12 and of the gradient 3.7e-8. The generated code is correct on the device.
- GPU, Float32: the runner compares the gradient of the `tiny` case element by element and reports a relative error of about 1.9. This is not a defect. The problem has a condition number of about 1/h^2, and the Float32 gradient has entries that are near zero, where the element-wise measure is large. The L1 error of each gradient array is the correct metric: 6e-5 to 1e-4 for `f`, 5e-7 for `t`, 2.5e-7 for `u`.
- Config S and config T give the same gradient: the sum of the absolute values agrees to 1.2e-7 or better.
- The generated device code of the Float32 script (everything before the runner) has no Float64 literal and no Float64 array. The header has a Float64 method and a Float32 method of one atomic helper (`__stade_wa_runs!`). A Float32 run calls the Float32 method. The runner holds Float64 values on the host (reference and statistics).
- JAX: `tools/test_jax_unread.py` of the kit checks that leaving the unread arrays off the device does not change the output norms or the gradient norms.
- The phases have chain tests with sabotage cases that must fail: `tools/test_thr_chain.sh`, `tools/test_prof_chain.sh` and `tools/test_span_report.py`.

## 7. Limits

1. The ratios of this data set are STADE time over JAX time. Ratio above 1: STADE is slower.
2. The five readings agree at n2047: the spread of the ratio is 0.14 or less in both programs. They do not agree at n511 and n1023, where the cases are launch-bound or close to it.
3. nsys perturbs the host side. At n511 and n1023 the STADE span is longer than the STADE host-clock time (primal n511: 2.46 ms against 1.56 ms). Read these spans as upper bounds, and read `busy` for the GPU work.
4. The GPU clock is not locked (no administrator rights). The SM clock during the busy samples changes between runs and frameworks. It changes the time by a few percent.
5. The wall ratio of the adjoint at n511 was 1.05 in job MG2 and 1.01 in job MG1. The other wall ratios of the two jobs agree to 0.06 or better, except the n2047 adjoint (1.95 and 2.05). A change below 5 % between two runs of the same code is noise.
6. The STADE adjoint zeroes the cotangent of every output buffer. The JAX adjoint does not. This adds work to STADE. It is not measured for this kernel.
7. The memory ratios compare different scopes: the live arrays of the CUDA.jl pool (STADE) against XLA buffers (JAX).
8. The STADE adjoint is 1.6 and 1.95 times slower than JAX at n1023 and n2047. The reverse code of STADE uses 5 or 6 atomic additions for each stencil point. I think this is the main cause. This was not tested.
9. The kernel has 8 grids at every size, so the coarsest grid grows with the size (3, 7 and 15 points per direction). The convergence test does not cover nf = 2047.
10. One machine, one job for each phase.

## 8. Layout of the h5 file

Units: seconds for time, megabytes (1e6 bytes) for memory.

```
/runtime/<job>/<fw>/<size>/<program>/<reading>/{median,q1,q3,min,max}   attribute n
    job: MG2 (all readings, one GPU state) | MG1 (earlier job: events and wall only, a check of the repeatability)
    fw: stade_T | jax_J32      program: primal | adjoint
    reading: wall | events (STADE only) | throughput (MG2 only; attribute calls_per_repetition = 30)
/gpu_timeline/MG2/<fw>/<size>/<program>/{span_s[3], busy_s[3], span_median_s, busy_median_s, operations_per_call, trace_csv}
    attributes: capture, sm_clock_busy_median_mhz
/memory/stade_T/<size>/<program>/{live_peak_mb, sum_of_allocations_mb, driver_peak_mb, inputs_mb, [live_setup_mb: adjoint only]}
/memory/jax_J32/<size>/<program>/{footprint_mb, peak_mb, driver_peak_mb, unread_mb}
/meta   attributes: device, versions, jobs, definitions of the readings
```

Sources: jobs MG2 (time, throughput and nsys; Slurm 2106653) and MG1 (time and memory; Slurm 2106643). Raw job results: `benchmarks/stade_vs_jax/results/mg2d_2026-12-01/`. The script `make_h5.py` of that folder builds the h5 file from the raw results.
