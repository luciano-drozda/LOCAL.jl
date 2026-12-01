# 3D compressible Euler, one time step: STADE (Float32) against JAX jit on a V100

Date: 2026-12-01. Node krakengpu1, Tesla V100-PCIE-16GB. Kit commit `0d7d5fa` (v0.8.23). Generated STADE code: v0.8.13. Jobs: EU3 (Slurm 2106707: time, throughput, nsys, memory; the figure), EU2 (Slurm 2106705: time, throughput, nsys) and EU1 (Slurm 2106699: time and memory). Versions files: `EU1_versions.json`, `EU2_versions.json`, `EU3_versions.json` (`stade_dirty = false` in all three).

## Purpose

The owner asked for a 3D PDE solver for which STADE wins in runtime and in memory. The multigrid solver (`results/mg2d_2026-12-01/MG.md`) did not. The hypothesis was that a nonlinear solver with many fields and many intermediate values per cell is better for STADE: STADE fuses everything into one kernel and allocates nothing, and XLA materializes intermediate arrays. This note tests the hypothesis.

## Kernel

File: `kernels/solvers/euler3d_step.jl`. The script `tools/gen_euler3d_kernel.py` writes it. It is the 3D version of `euler2d_step`.

- One finite-volume step of the 3D compressible Euler equations (ideal gas, gamma = 1.4) on an n x n x n periodic grid. There are 5 fields: density, three momenta and total energy.
- MUSCL reconstruction with the minmod limiter, Rusanov flux, forward Euler in time (dt/dx = 0.08).
- Gather form: one flattened loop over the cells. Each cell reads a cross of 13 cells (two cells each way along every axis). It computes the limited slopes, the six face fluxes and its own update. It writes only itself.
- The limiter uses `sign`, `min` and `abs`, so the loop has no branch. Periodic neighbors come from `mod`.
- Sizes: 128, 192 and 224 cells per direction (2.1 M, 7.1 M and 11.2 M cells). At 256 cells (16.8 M) JAX runs out of memory in its time phase (see below), so 256 is not in the figure.

The JAX version (`euler3d_step` in `reference/jax_ref.py`) uses the same scheme with `jnp.roll` and whole-array operations.

## Result

Ratio = STADE time / JAX time, job EU3. Ratio below 1: STADE is faster.

| Size | Program | wall | throughput | span | busy | events (STADE only) |
|---|---|---|---|---|---|---|
| 128³ | primal | 0.39 | 0.34 | 0.36 | 0.36 | 0.34 |
| 128³ | adjoint | 0.73 | 0.72 | 0.72 | 0.72 | 0.71 |
| 192³ | primal | 0.40 | 0.38 | 0.39 | 0.39 | 0.39 |
| 192³ | adjoint | 0.72 | 0.72 | 0.72 | 0.72 | 0.72 |
| 224³ | primal | 0.42 | 0.41 | 0.41 | 0.41 | 0.41 |
| 224³ | adjoint | 0.77 | 0.76 | 0.76 | 0.76 | 0.77 |

Times in milliseconds (host clock, median of 30 calls):

| Size | STADE primal | JAX primal | STADE adjoint | JAX adjoint |
|---|---|---|---|---|
| 128³ | 0.91 | 2.34 | 4.98 | 6.82 |
| 192³ | 2.86 | 7.15 | 17.36 | 24.12 |
| 224³ | 4.76 | 11.29 | 27.15 | 35.25 |
| 256³ | 7.27 | JAX out of memory | 37.76 | JAX out of memory |

Memory (megabytes). STADE: live peak. JAX: resident footprint of the compiled program.

| Size | STADE primal | JAX primal | STADE adjoint | JAX adjoint | Ratio primal | Ratio adjoint |
|---|---|---|---|---|---|---|
| 128³ | 83.9 | 402.5 | 167.8 | 1160.7 | 0.21 | 0.14 |
| 192³ | 283.1 | 1351.6 | 566.2 | 3593.6 | 0.21 | 0.16 |
| 224³ | 449.6 | 2201.6 | 899.2 | 5907.7 | 0.20 | 0.15 |
| 256³ | 671.1 | 3019.9 | 1342.2 | 8722.8 | 0.22 | 0.15 |

The 256³ row uses the JAX footprint of job EU1. The ratio against the JAX `peak_mb` (it includes compile scratch) is 0.20 to 0.21 for the primal and 0.14 to 0.16 for the adjoint.

## What the numbers show

1. STADE is faster than JAX in all six cases of the figure and uses less memory in all eight cases of the memory table. The primal takes 0.39 to 0.42 of the JAX time and the adjoint 0.72 to 0.77.
2. The five readings agree within 0.06 at every size and program. The calls are long (0.8 ms or more), so the launch overhead and the nsys gaps do not change the picture. This is the opposite of the multigrid case.
3. The ratios repeat across the three jobs. For the host-clock ratio at 128³ and 192³, EU1, EU2 and EU3 differ by 0.003 or less.
4. STADE launches one GPU operation per call, both for the primal and for the adjoint. JAX launches 26 to 27 operations (primal) and 58 to 72 (adjoint).
5. JAX allocates temporary arrays. The compiled JAX adjoint at 256³ needs 7.7 GB of temporary memory (7.19 GiB). The JAX time phase runs the primal and then the adjoint in one process, and it ran out of memory when it asked for this buffer. The STADE adjoint at 256³ holds the 10 arrays, the 10 gradient arrays and nothing else (1.34 GB). I think the temporary arrays of XLA hold the slopes and the face fluxes. I did not test this.
6. The adjoint takes 5.5 to 6.1 times the primal time in STADE and 2.9 to 3.4 in JAX. The advantage of STADE is therefore smaller in the adjoint. The reverse code reads 65 values per cell and adds the gradient of each of them with an atomic addition (65 atomic operations in the generated kernel). I did not isolate the cost of these additions.
7. The GPU clock was the same for both frameworks in each size in EU3 (1245 MHz at 128³, 1380 MHz at 224³). In EU2 the STADE runs at 128³ and the JAX runs at 128³ were at different clocks, so EU3 is the job to quote.

## Check of the results

- CPU: the adjoint against central finite differences 7.8e-11 and against the tangent code 1.9e-16, for the four flag combinations (`tools/check_kernel.jl`). Parity with JAX in Float64: primal 0 and gradient 3.6e-16 (size tiny) and 6.0e-16 (size small).
- `tools/test_euler3d.py` (physics): a uniform flow does not change, the sums of the five fields are conserved to 3e-16, and the step commutes with a swap of the x and z axes to 4.4e-16. Three deliberate errors (pressure without the mz term, a wrong tangent momentum in the x flux, a wrong sign of the z energy flux) are all caught by the axis test.
- GPU, Float64 (config A, sizes tiny to 256³): the element-wise error against the CPU reference is 1.9e-16 for the primal and 4.1e-16 for the gradient at size tiny.
- GPU, Float32 (config T, size tiny): the element-wise error against the CPU reference is 5.6e-8 for the primal and 2.6e-7 for the gradient. There is no ill-conditioning problem here, unlike the multigrid case.
- Config S and config T give the same gradient: the sums of the absolute values are identical in all sizes.
- Every case changed many elements (the number of gradient elements that changed is 5 times the number of cells: 10 485 760, 35 389 440, 56 197 120 and 83 886 080).
- The generated device code of the Float32 script has no Float64 literal and no Float64 word (`audit_f64_literals = 0`, `audit_f64_words = 0`).
- The launcher of the generated code allocates no array (`tools/alloc_scan.py`), the generated code has no stack, and the memory run measured no allocation in the call (`alloc_primal_call_mb` and `alloc_adjoint_call_mb` are 0).
- JAX memory phases: the unread output buffers stay off the device (`unread_mb` in the h5 file). The STADE memory counts its 5 output buffers.

## Limits

1. One machine. A change below 5 % between two runs of the same code is noise. The runs here repeat to 0.003.
2. JAX runs out of memory at 256³ in its time phase (`RESOURCE_EXHAUSTED`, 7.19 GiB requested). The JAX memory phases and the nsys and throughput phases work at 256³ (JAX span 16.8 ms primal and 52.1 ms adjoint, job EU2). So the 256³ ratio of the span is 0.42 (primal) and 0.72 (adjoint). There is no host-clock ratio at 256³.
3. The STADE adjoint zeroes the cotangent of every output buffer. The JAX adjoint does not. This adds work to STADE. It is not measured for this kernel. It makes the STADE numbers worse, not better.
4. The memory ratios compare different scopes: the live arrays of the CUDA.jl pool (STADE) against XLA buffers (JAX). The JAX function returns the 5 new fields, like the STADE kernel writes them. JAX does not read the 5 output buffers of the STADE kernel (`rhon` to `enern`), so these stay off the device (`unread_mb` = 335.5 MB at 256³, which is 5 arrays).
5. The JAX code is a straightforward `jnp.roll` implementation. A JAX implementation with a hand-written fused kernel (Pallas, custom call) or with `jax.checkpoint` could use less memory and time. I did not test any other JAX form.
6. The kernel is a single time step. A solver of many steps in one kernel would need a stack of one snapshot per step in STADE (see `heat3d_multi`). The host-driven time loop avoids this.
7. The Rusanov flux is computed twice for each face (once from each neighboring cell). This costs arithmetic and is part of the STADE number.
8. dt/dx = 0.08 is a literal for the benchmark. The step is not checked for stability over many steps.
9. The GPU clock is not locked.

## Files

| File | Content |
|---|---|
| `EU1_*`, `EU2_*`, `EU3_*` | Plan, raw result and versions of the three jobs. `EU2_span.json` and `EU3_span.json` are the nsys analyses. |
| `make_h5.py` | Builds `euler3d_f32_measurements.h5` from the raw results. |
| `euler3d_f32_measurements.h5` | Runtime and memory numbers. Layout in `make_h5.py`. |
| `plot_euler3d_stade_vs_jax.py`, `STADE_euler3d_vs_JAX_f32_time_and_memory*.png` | Standalone plot script and the three figures. |
| `PROTOCOL_standalone.md` | Measurement protocol of the downloadable package. |
