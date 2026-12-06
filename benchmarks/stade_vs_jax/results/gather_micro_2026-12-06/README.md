# Gather form of the multigrid adjoint relaxation kernel: result

Date: 2026-12-06. GPU: Tesla V100-PCIE-16GB (host krakengpu1), Float32. Jobs: GM1 (Slurm 2112730) and GM2 (Slurm 2112731). Both ended with exit code 0.
This follows `../mg2d_atomic_2026-12-06/README.md`. That test showed that removing the atomic adds does not make the adjoint faster.
This test asks a different question: is a gather form of the kernel faster than the scatter form that STADE generates?

## Answer

Yes. For the relaxation kernel of the multigrid adjoint, a hand-written gather form is 2.0 to 2.9 times faster than the generated scatter form at n2047.
The time of one reverse sweep at grid level 1 (n = 2047) is 344.5 µs for the generated kernel, 170.4 µs for the gather form with a separate zeroing kernel, and 118.9 µs for the gather form with the zeroing fused into the next sweep.
The gather forms agree with a Float64 CPU reference as well as the generated kernel does.
If the same gain holds in the solver, the gather form of the relaxation kernels of levels 1 and 2 removes 3.3 to 4.3 ms of the 7.09 ms gap to JAX at n2047. This is an estimate. It is not measured in the solver.

## What was tested

The kernel is the adjoint of the weighted Jacobi sweep of grid 1. The generated kernel is `cuda_kernel_mg2d_poisson_b_67!` of the script T. The kernel `b_68` has the same body with the two arrays exchanged.
For each interior cell p: `c = 0.2 * ub[p]`, `ub[p] = 0`, `tb[p]`, `tb[p±1]` and `tb[p±ld]` get `+= c`, and `fb[p] += hh * c`.
The tool `tools/gather_micro/` has the code (`core.jl`, `driver.jl`, `driver_chain.jl`, `build.py`, `report.py`). The job scripts are `gather_micro_job1.jl` and `gather_micro_job2.jl`.

| Form | What it does |
|---|---|
| atomic_scatter | The generated kernel, copied from the script T. 6 atomic adds per cell. |
| plain_scatter | The same, with plain adds (variant N of the earlier test). The result is wrong by design. |
| gather | One thread for each cell of the (n+2)×(n+2) array, frame included. The thread sums the old `ub` of the interior cells whose scatter reaches it, and adds the sum to `tb[q]` once. It adds the own term to `fb[q]`. It does not change `ub`. |
| gather_zero | `gather`, then a second kernel that sets the interior of `ub` to zero. |
| gather32 | `gather` with Int32 index arithmetic. |
| gather_fused | In a chain of sweeps, the zeroing is part of the next kernel that writes the array: `out[q] = (interior ? 0 : out[q]) + 0.2 * S(in)[q]`. This needs the interior of `out` to be zero at the start of the chain, as it is in the solver. |

The frame cells of `ub` hold values. So the gather checks the interior test for each contributor.
GM1 times one call of each form. The three arrays are reset before each call (not timed). The time is the time between two CUDA events.
GM2 times a chain of 30 sweeps in which X and Y exchange roles (as `b_67` and `b_68` do in the solver). The time per step is the chain time divided by 30.
Each form is compared with a Float64 CPU reference that uses the same inputs.

Tests before the jobs:
- The gather logic matches the scatter in Float64 to 4e-16 for n from 1 to 64 (`tools/gather_micro/test_core.jl`).
- A gather without the interior test fails the test (difference 0.63). A fused form without the zero fails the chain tests.
- The scripts ran on a CPU mock of CUDA. A sabotaged copy gave an error of 1e-2, and the correct copy gave 3e-8.

## Time

Time per step in µs (median). GM2 is a chain of 30 alternating sweeps.

| n | atomic_scatter | plain_scatter | gather_zero | gather_fused | atomic / gather_zero | atomic / gather_fused |
|---|---:|---:|---:|---:|---:|---:|
| 511 | 12.5 | 13.8 | 13.1 | 9.4 | 0.95 | 1.33 |
| 1023 | 94.0 | 100.9 | 46.5 | 32.8 | 2.02 | 2.87 |
| 2047 | 344.5 | 386.4 | 170.4 | 118.9 | 2.02 | 2.90 |

GM1 (one call, µs) gives the same order: at n2047 atomic_scatter 340.0, plain_scatter 384.0, gather 136.2, gather_zero 174.1. At n1023: 79.9, 88.0, 42.0 and 54.3.
At n511 the gather form with a separate zeroing kernel is not faster (13.1 against 12.5 µs). The kernel is small. The fused form is 1.33 times faster.
Int32 arithmetic (gather32) gives no gain: 137.2 µs against 136.2 µs at n2047.
Spread: in GM1 the quartiles of the calls are within 2 µs of the median for n2047. In GM2 the chain times at n2047 have quartiles from 10316 to 10636 µs for the atomic form (3 %) and from 5110 to 5118 µs for gather_zero. Each job ran once.
The plain scatter is slower than the atomic scatter at n1023 and n2047. This agrees with the earlier test.

## Correctness

Relative L1 error against the Float64 reference. After one call at n2047, `tb` has 3.9e-8 for the atomic scatter and 2.8e-8 for the gather forms. `fb` has 2.2e-8 for all forms. `ub` is exactly zero in the interior for the forms that zero it.
After the chain of 30 steps at n2047: `fb` 7.9e-7, X 5.4e-7 (atomic) and 6.4e-7 (gather forms), Y 1.3e-7 and 1.4e-7.
The plain scatter loses updates: its error in X is 1.0 and in Y is 0.43 after the chain.
The error tables are in `GATHER_REPORT.md`.

## In the solver

The nsys profile of the adjoint (MGA1) shows that the 30 launches of class J at level 1 are two groups of 15:

| n2047, level 1 | launches per call | µs per launch | ms per call |
|---|---:|---:|---:|
| Reverse sweeps (atomic adds) | 15 | 346.0 | 5.190 |
| Forward sweeps (recomputation, no atomic add) | 15 | 67.7 | 1.016 |

The reverse sweep in the solver takes 346.0 µs. The isolated generated kernel takes 340.0 µs (GM1) and 344.5 µs (GM2). So the micro-benchmark has the conditions of the solver.
The reverse sweep takes 5.1 times the time of the forward sweep (67.7 µs).
**Correction.** The earlier README compared 207 µs with 68 µs. The 207 µs value is the mean of the reverse and the forward sweeps of level 1. The comparison of the reverse sweep with the forward sweep is 346.0 µs with 67.7 µs.

Estimate of the gain in the solver (relaxation kernels of levels 1 and 2, 15 reverse sweeps each):

| Solver size | Gap to JAX (ms) | Gain with gather_zero | Gain with gather_fused |
|---|---:|---:|---:|
| n1023 | 1.88 (host clock) | 0.70 ms (37 %) | 0.96 ms (51 %) |
| n2047 | 7.09 (kernel time) | 3.32 ms (47 %) | 4.30 ms (61 %) |

Each gain is the number of launches times the difference of the time per step (atomic minus gather) at the matching size. The tool `tools/gather_micro/report.py` computes it.

## What the results do not show

- The solver was not run with a gather kernel. The gains above are estimates. The micro-benchmark has no other kernels in the stream, no change of data between sweeps, and one grid level.
- Only the relaxation kernel was tested. The kernels of class E (residual, 372.6 µs per launch at level 1), class P (prolongation, 357.0 µs), class S (start, 745.1 µs) and class X (restriction) are also scatters. They use 4.5 ms of the 13.99 ms at n2047. A gather form of them was not tested.
- STADE does not generate the gather form. The existing `gather_stencil` refuses these loops (see `../mg2d_atomic_2026-12-06/README.md`). The hand-written form uses a thread for each cell of the array including the frame, and an interior test for each contributor. A generated form may differ in speed.
- The `gather_fused` form needs a rewrite that sees the zeroing of the previous sweep and fuses it into the next kernel. This is more than a local rewrite of one loop. The `gather_zero` form needs only a separate zeroing loop.
- The reason that the gather form is faster is not tested. A possible reason is that the scatter form does 6 read-modify-write operations on memory for each cell, and the gather form does 2. I did not measure memory traffic or atomic throughput.
- One GPU, one job for each of GM1 and GM2. Float32 only. 3D was not tested.

## Decision for the owner

The extension of `gather_stencil` to framed stencils (plan step 8) now has a measured benefit for the main kernel class.
The relaxation kernels of levels 1 and 2 give an estimated 3.3 to 4.3 ms of the 7.09 ms gap at n2047.
Questions for the owner:
1. Does the owner want the extension to non-periodic stencils with a frame, in 2D and 3D?
2. If yes, should the target form be `gather_zero` (local rewrite, 2.0 times faster) or `gather_fused` (fusion across sweeps, 2.9 times faster)?
3. Should the other scatter kernels (E, P, S, X) be tested first with the same method? This costs one more micro-benchmark job.

## Files

| File | Content |
|---|---|
| `GM1_result.json`, `GM2_result.json` | Results of the two jobs. |
| `GATHER_REPORT.md` | Tables made by `tools/gather_micro/report.py`. |
| `gather_micro_job1.jl`, `gather_micro_job2.jl` | The scripts that ran on the V100. |
| `../../tools/gather_micro/` | Source: `core.jl`, `driver.jl`, `driver_chain.jl`, `build.py`, `report.py`, `test_core.jl`, `mock_cuda.jl`. |

To make the job scripts again: `python3 tools/gather_micro/build.py results/mg2d_atomic_2026-12-06/mg2d_poisson_T.jl OUT_DIR [driver_chain.jl]`.
To make the tables again: `python3 -I tools/gather_micro/report.py GM1_result.json GM2_result.json ../mg2d_atomic_2026-12-06/MGA1_result.json GATHER_REPORT.md`.
