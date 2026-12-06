# Geometric multigrid, 2D Poisson: STADE (Float32) against JAX jit on a V100

Date: 2026-12-01. Node krakengpu1, Tesla V100-PCIE-16GB. Kit commit `f54e438` (v0.8.21). Generated STADE code: v0.8.13. Jobs: MG2 (Slurm 2106653: time, throughput, nsys) and MG1 (Slurm 2106643: time and memory).

## Purpose

The owner asked for the transformer exercise to be repeated for a geometric multigrid solver of the 2D Poisson equation. The solver is written for the STADE style (`skill-stade`) with loops that do not depend on the iteration. The kernel `test/val-corpus/mg_vcycle.jl` is not used.

## Kernel

File: `kernels/solvers/mg2d_poisson.jl`. The script `tools/gen_mg2d_kernel.py` writes it.

- The kernel solves -laplace(u) = f on the unit square with u = 0 on the boundary. It does `ncyc` V-cycles. The benchmark uses V(2,3) relaxation: 2 sweeps before the restriction (`npre = 1` pair) and 3 sweeps after the prolongation (1 sweep, then `npost = 1` pair).
- The kernel has a fixed number of 8 grids. Sizes and offsets of all grids are assigned once, before the loops. The generated CUDA code therefore has no stack and no host copy.
- Each grid has its own loops. Each sweep is one independent loop over the flattened grid (`div` and `mod`). Weighted Jacobi (omega = 0.8) writes to a second array, so no sweep reads what it writes.
- The loops that stay sequential carry a value from one iteration to the next. These are the V-cycle loop, the relaxation pairs, and the 16 relaxation pairs on the coarsest grid. The coarsest grid has no direct solve.
- Every grid has a frame of zeros, so the stencils have no branch.
- The residual norm accumulates into a length-1 array.
- Sizes: nf = 511, 1023 and 2047 interior points per direction (`bench_n511`, `bench_n1023`, `bench_n2047`), 3 V-cycles.

JAX uses the same algorithm (`MG_NLEV = 8` in `reference/jax_ref.py`). It writes only the interior of each array, so the frames behave in the same way as in STADE.

## Result

Ratio = STADE time / JAX time. Ratio above 1: STADE is slower.

| Size | Program | wall | throughput | span | busy | events (STADE only) |
|---|---|---|---|---|---|---|
| n511 | primal | 1.47 | 1.50 | 2.30 | 0.75 | 1.47 |
| n511 | adjoint | 1.05 | 1.11 | 1.83 | 0.62 | 1.04 |
| n1023 | primal | 1.11 | 1.03 | 1.62 | 0.90 | 1.10 |
| n1023 | adjoint | 1.60 | 1.59 | 1.93 | 1.49 | 1.57 |
| n2047 | primal | 0.95 | 0.97 | 1.03 | 0.93 | 0.92 |
| n2047 | adjoint | 1.95 | 2.06 | 2.07 | 2.03 | 1.93 |

Times in milliseconds (host clock, median of 30 calls):

| Size | STADE primal | JAX primal | STADE adjoint | JAX adjoint |
|---|---|---|---|---|
| n511 | 1.56 | 1.06 | 3.19 | 3.05 |
| n1023 | 1.66 | 1.50 | 5.01 | 3.13 |
| n2047 | 3.11 | 3.26 | 14.34 | 7.36 |

Memory (megabytes). STADE: live peak. JAX: resident footprint of the compiled program.

| Size | STADE primal | JAX primal | STADE adjoint | JAX adjoint | Ratio primal | Ratio adjoint |
|---|---|---|---|---|---|---|
| n511 | 5.6 | 38.0 | 11.3 | 47.7 | 0.15 | 0.24 |
| n1023 | 22.4 | 155.0 | 44.9 | 186.7 | 0.14 | 0.24 |
| n2047 | 89.6 | 624.3 | 179.2 | 722.6 | 0.14 | 0.25 |

The ratio against the JAX `peak_mb` (it includes compile scratch) is 0.12 to 0.14 for the primal and 0.21 for the adjoint.

## What the numbers show

1. The STADE primal is at the JAX time at n2047 (0.95). At n511 and n1023 it is slower (1.47 and 1.11). The STADE primal launches 287 operations for each call. JAX launches 259 to 293. At n511 the call is launch-bound: the GPU busy time of STADE (0.71 ms) is below the busy time of JAX (0.95 ms), and the call lasts 1.56 ms.
2. The STADE adjoint is slower than JAX at the two larger sizes: 1.60 at n1023 and 1.95 at n2047. The ratio of adjoint time to primal time is 4.6 for STADE at n2047. For JAX it is 2.3.
3. The STADE adjoint launches 573 operations for each call. JAX launches 333 to 386.
4. The reverse code that STADE generates for each stencil is a scatter. It uses 5 or 6 atomic additions for each point (`CUDA.@atomic`). The JAX gradient of a stencil is a gather, with no atomic addition. I thought that this explains most of the adjoint gap. **The test (2026-12-06) shows that it does not.** At n2047 the adjoint without atomic adds (wrong results, timing only) takes 15.76 ms, and the unchanged adjoint takes 14.35 ms. The correct variant without the own-cell atomic adds takes 14.59 ms. The gap to JAX is 7.09 ms. See `../mg2d_atomic_2026-12-06/README.md`.
   **Correction (2026-12-06, second version).** An earlier version of this item said that a test needs a gather form of the reverse stencil, and that this is a change of the STADE design. That was wrong. STADE has a gather rewrite for the adjoint of stencils (`gather_stencil`). It is on by default (`true`, level 5). Levels 1 and 2 cover 1D affine stencils. Level 3 covers periodic stencils in 1, 2 and 3 coordinates of a flattened loop. The kit scripts of `heat3d_step`, `wave2d_step` and `burgers2d_step` use it: they have gather loops (`__gj_`) and no `CUDA.@atomic`. The first correction of this item gave the reason that the flattened 2D index is not "the loop variable plus a constant". That reason was incomplete, because the periodic rewrite does cover flattened 2D and 3D loops. The multigrid sweeps are different. They are not periodic. They have a frame of zeros and a linear index `p = o + j * ld + i + 1` with run-time `o` and `ld`. They read `p - 1`, `p + 1`, `p - ld` and `p + ld`. The generated script of config T has no gather loop and 350 text matches of `CUDA.@atomic`. So the rewrite did not take the sweeps. I read the manual, the tests and the kernel to reach this cause. The question for the owner is whether to extend the rewrite to non-periodic stencils with a frame, in 2D and in 3D. A plan for the tests exists (`plan_mg2d_atomic_isolation.md`, version 3, not in the repository). The tests are: the guard that refuses each loop, the cost of the atomic adds with timing-only variants, and a hand-written gather form of the finest grid. **Result of the guard test (2026-12-06).** I ran the rewrite on the kernel with a logging copy of `STADE.jl` (`tools/probe_gather_why.py`). The rewrite tried 245 loops of the adjoint and rewrote none. The guard of the line `all(x -> x[3] === var, w) || return nothing` (STADE.jl line 8038) refused 197 loops. This guard says that an array that the loop writes, and that the rewrite does not gather, must be accessed only at exactly the loop variable. In the multigrid loops the index is `p = o + j * ld + i + 1`, with run-time `o` and `ld`, and the neighbours are `p - 1`, `p + 1`, `p - ld` and `p + ld`. The arrays that the loop gathers are read at `p` plus a shift, and the arrays that the loop owns are accessed at `p`. In both cases the index is not the loop variable `idx`. The other 48 loops (line 7961) are outer loops (cycles, sweeps). Their bodies hold statements that are not plain assignments, so the guard "assignments only" refuses them. A 3D framed Jacobi kernel (`results/mg2d_atomic_2026-12-06/probe_frame3d.jl`) gives the same refusal at line 8038. So the cause is the index form, not only the missing periodicity. The logs are in `results/mg2d_atomic_2026-12-06/step2/`. The cost test is done. No variant without atomic additions is faster at n1023 or n2047. **Follow-up (2026-12-06).** A hand-written gather form of the level-1 relaxation adjoint kernel was measured alone on the V100 (`../gather_micro_2026-12-06/README.md`). At n2047 the reverse sweep takes 344.5 µs in the generated scatter form, 170.4 µs in the gather form with a separate zeroing kernel, and 118.9 µs in the gather form with the zeroing fused into the next sweep. The estimated gain in the solver from the relaxation kernels of levels 1 and 2 is from 3.3 to 4.3 ms of the 7.09 ms gap. The estimate is not measured in the solver. So the scatter form explains part of the gap, and the atomic instruction does not. The gap is not fully explained.
5. The memory of STADE is 0.14 to 0.15 of the JAX footprint for the primal and 0.24 to 0.25 for the adjoint. The launcher of the generated code allocates no array (`tools/alloc_scan.py`), and the generated code has no stack. The live peak is the sum of the arrays that stay alive after the setup.

## The nsys span at n511 and n1023

The span of STADE at n511 and n1023 is longer than its host-clock time (for example, 2.46 ms against 1.56 ms for the primal at n511). nsys makes the gaps between the launches longer, so a launch-bound case is not the same case under nsys. Read these spans as upper bounds. The `busy` reading does not count the gaps. At n2047 the five readings agree: the spread of the ratio is 0.11 or less for the primal and 0.14 or less for the adjoint.

## Check of the results

- Every case changed many elements (n511: 1 128 823, n1023: 4 529 455, n2047: 18 146 239 elements in the gradient arrays).
- CPU: the tangent against central differences, the dot-product identity of tangent and adjoint, and the parity against JAX (relative difference 1.28e-13 in Float64). `tools/test_mg2d_convergence.py` checks that one V-cycle reduces the residual by a factor of 0.2 or better. Three wrong variants of the kernel (half the prolongation, a restriction twice too large, 3 coarse sweeps on a 15 x 15 grid) all fail this test.
- GPU, Float32: the runner compares the gradient of the `tiny` case element by element with the CPU reference and reports a relative error of about 1.9 for each of S, T and the MG2 run. This number is not a defect of the code. The problem has a condition number of about 1/h^2, and the Float32 gradient has entries that are near zero. The relative error per element (`max |a - b| / max(|a|, |b|, 1)`) is large at these entries. The L1 error of each gradient array is the correct metric. It is 6e-5 to 1e-4 for `f`, 5e-7 for `t` and 2.5e-7 for `u`.
- GPU, Float64 (config A, job MG2, sizes `tiny` and n511): the element-wise error of the primal is 3.6e-12 and of the gradient 3.7e-8. The L1 error is 2.5e-13 for `f`. The generated code is correct on the device, and the Float32 numbers above are the rounding error of Float32.
- Config S (Float32 default) and config T (Float32 with `primal_outputs = false` and `fresh_gradient = true`) give the same gradient: the sum of the absolute values agrees to 1.2e-7 or better in all sizes. The adjoint memory of S and T is the same. The kernel has no matrix product, so the batched cuBLAS option and the keep-forward option do not apply.
- The generated device code of the Float32 script has no Float64 literal. The audit counts 6 Float64 words, which are the Float64 method of one atomic helper in the header. A Float32 run calls the Float32 method.
- The memory run of the STADE adjoint measured no allocation in the call (`alloc_adjoint_call_mb = 0`).

## Limits

1. One machine and one job for each phase. A change below 5 % between two runs of the same code is noise. The wall ratio of the adjoint at n511 was 1.05 in MG2 and 1.01 in MG1. The other wall ratios of the two jobs agree to 0.06 or better, except n2047 adjoint (1.95 and 2.05).
2. The GPU clock is not locked.
3. The versions files have `stade_dirty = true`, because the repository had untracked files (the work folder) when the jobs were built. The field `stade_commit` in the runner output is empty. The commit is in `MG1_versions.json` and `MG2_versions.json` (`f54e438`).
4. The kernel has a fixed number of 8 grids, so the coarsest grid grows with the size: 3, 7 and 15 interior points per direction at nf = 511, 1023 and 2047. The three sizes use 16 relaxation pairs on the coarsest grid. The convergence test of the kit (`tools/test_mg2d_convergence.py`, 16 pairs, 1 pair before and 1 pair after) covers nf = 255, 511 and 1023. It does not cover nf = 2047.
5. The JAX function returns all five arrays (`u`, `f`, `r`, `t`, `nrm`), like the STADE kernel. The STADE adjoint zeroes the cotangent of every output buffer. The JAX adjoint does not. This adds work to STADE. It is not measured for this kernel.
6. The memory ratios compare different scopes: the live arrays of the CUDA.jl pool (STADE) against XLA buffers (JAX).

## Files

| File | Content |
|---|---|
| `MG1_*`, `MG2_*` | Plan, raw result and versions of the two jobs. `MG2_span.json` is the nsys analysis. |
| `make_h5.py` | Builds `mg2d_f32_measurements.h5` from the raw results. |
| `mg2d_f32_measurements.h5` | Runtime and memory numbers. Layout in `make_h5.py`. |
| `plot_mg2d_stade_vs_jax.py`, `STADE_mg2d_vs_JAX_f32_time_and_memory*.png` | Standalone plot script and the three figures. |
| `PROTOCOL_standalone.md` | Measurement protocol of the downloadable package. |
