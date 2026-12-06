# Atomic adds in the STADE multigrid adjoint: result

Date: 2026-12-06. Kernel: `mg2d_poisson`, Float32, STADE adjoint on the CUDA backend. GPU: Tesla V100-PCIE-16GB (host krakengpu1).
Jobs: MGA1 (Slurm 2112709) and MGA2 (Slurm 2112713). All runs ended with exit code 0.

## Answer

The atomic adds are not the cause of the gap between the STADE adjoint and the JAX adjoint.
No variant without atomic adds is faster than the unchanged script at n1023 or n2047.
At n2047 the variant with no atomic add at all is 1.41 ms slower than the unchanged script. The gap to JAX is 7.09 ms.
By the decision table of the plan, the value a (unchanged time minus time without atomic adds) is far below 0.1 g.
So the hand-written gather form (plan step 6) was not made.

This result does not say that a gather form would not be faster. See "What the results do not show".

## Method

The plan is `plan_mg2d_atomic_isolation.md` (version 3). It is not in the repository.
The tool `tools/patch_atomic_groups.py` builds variants of the generated script. In a variant, chosen `CUDA.@atomic` adds are plain adds.
The variant results are WRONG by design, except variant O. They measure time only.

| Variant | What it changes | Atomic adds removed |
|---|---|---|
| T | Nothing. This is the control. | 0 |
| N | Every `CUDA.@atomic` of the script. | 350 (340 in kernels, 10 in the two helper functions) |
| L | Kernels of grid level 1. | 49 in 9 kernels |
| M | Kernels of grid levels 1 and 2. | 99 in 17 kernels |
| R | Relaxation kernels (class J) and residual kernels (class E). | 264 in 44 kernels |
| V | Transfer kernels (class X, class P). | 98 in 14 kernels |
| O | Adds into an array that the thread alone writes in this kernel (the cell at its own index). | 45 in 60 kernels |

Variant O needs no atomic add, because no other thread adds to that cell. Its result must stay correct.
Variant N is the script T with every `CUDA.@atomic ` removed (`sed 's/CUDA\.@atomic //'`). The tool gives the same result by another way: it rewrites the helper calls in the kernels.
The script T is `mg2d_poisson_T.jl` (sha256 in `mg2d_poisson_T.sha256`). It has 197 kernels. 60 kernels have atomic adds. No kernel is a gather loop.

Each size ran in one job run. MGA1 has 3 runs of T and 3 of N. MGA2 has 6 runs of T and 2 of each other variant. Each run has 30 timed calls of the adjoint, with device synchronization.
The table gives the median of the run medians. The runs alternate between variants, so slow drift does not favor one variant.

## Time of the adjoint

Median of the run medians, in ms. A negative change means that the variant is slower than T.

| Variant | n511 | n1023 | change | n2047 | change |
|---|---:|---:|---:|---:|---:|
| T | 3.181 | 4.998 | - | 14.349 | - |
| L | 3.076 | 5.136 | -0.137 | 15.010 | -0.661 |
| M | 3.062 | 5.147 | -0.148 | 15.251 | -0.903 |
| R | 3.042 | 5.312 | -0.314 | 15.324 | -0.975 |
| V | 3.122 | 5.030 | -0.031 | 14.553 | -0.204 |
| O | 3.079 | 5.046 | -0.048 | 14.585 | -0.236 |
| N | 3.145 | 5.385 | -0.387 | 15.762 | -1.413 |

Spread of the repeats (maximum minus minimum):
- n2047: T has 6 runs. Five are from 14.312 to 14.366 ms. One run is 17.181 ms. This one run gives the spread of 2.87 ms. The variants have a spread of 0.003 to 0.040 ms.
- n1023: the spread of T is 0.078 ms. The spread of the variants is 0 to 0.051 ms.
- n511: the spread of T is 0.202 ms. Every change at n511 is smaller than this spread (from +0.036 to +0.139 ms). The test has no power at n511.

At n1023 and n2047 every change is negative and larger than the spread of the five normal runs of T (0.054 ms at n2047).
The changes of V at n1023 (-0.031 ms) and O at n1023 (-0.048 ms) are smaller than the spread of T (0.078 ms). Treat them as no change.
At n2047 the relaxation and residual kernels (variant R) give 0.98 ms of the 1.41 ms slowdown of N. The transfer kernels (variant V) give 0.20 ms.

For all variants, the number of changed array elements is equal to the number of T (4529455 at n1023, 18146239 at n2047).
This count does not prove that the values are correct.

## Correctness of variant O

The squared norm of the gradient (`grad_sq_str`) of O at size tiny is 8.475990882643877e21. This value is the same in both runs of O and in all 9 runs of T, in all 16 digits. The variants that lose updates have other values.
I did not compare the gradient of O with the CPU gradient.
The check `grad_relerr` of the harness is from 1.2 to 2.0 for the unchanged script T at size tiny, and it changes between runs. So it cannot show correctness for this kernel. I did not find the reason.

## Where the time is now (nsys, script T)

The kernel time of the adjoint at n2047 is 13.99 ms per call, in 571 launches. This agrees with the 13.99 ms of the MG2 run.
The kernel time of the primal is 2.85 ms in 286 launches.

| Class | Adjoint at n2047 (ms per call) | Share | Launches |
|---|---:|---:|---:|
| J (relaxation sweep) | 8.865 | 63.4 % | 402 |
| E (residual) | 1.761 | 12.6 % | 42 |
| P (prolongation) | 1.449 | 10.4 % | 21 |
| S (start: norm of the residual) | 0.745 | 5.3 % | 1 |
| F (kernels with no atomic add) | 0.622 | 4.4 % | 84 |
| X (restriction) | 0.551 | 3.9 % | 21 |

Grid levels 1 and 2 use 88 % of the kernel time (9.52 ms and 2.84 ms).
The relaxation kernel of level 1 takes 207 µs per launch in the adjoint (30 launches). In the primal it takes 68 µs per launch (15 launches).
So the adjoint kernel is 3.0 times slower per launch. The adjoint has 2 times more launches.
Per-kernel tables of the other sizes are in `ATOMIC_REPORT.md` and `rows.json`.

## What the results do not show

- A gather form was not built or measured. A gather writes each output element once and reads no output element. The variants N and O still read and write each target element. So this test measures the cost of the atomic instruction. It does not measure the memory traffic of a scatter.
- No profile of the variants was made (nsys ran only for T). The time of a variant is the host-clock time.
- The reason that a plain add is slower than an atomic add is not tested. I have no verified explanation.
- 3D was not measured. The 3D framed Jacobi kernel (`probe_frame3d.jl`) was only used to check which guard refuses it. It gives the same refusal as the 2D kernel.
- The gap of 7.09 ms is not explained. The plan lists other causes (section 7): operation count, the forward sweep, memory traffic and the arithmetic of the replay. The profile above shows the weight of the level 1 and level 2 relaxation kernels. No other test was made.
- The runs use the Float32 script of one STADE commit (`ad2b471e`, working tree changed). Other sizes of the grid were not tested.

## Guard that refuses the gather rewrite (plan step 2)

The rewrite `gather_stencil` tried 245 loops of the multigrid adjoint and changed none.
197 loops were refused by the guard at STADE.jl line 8038 (`all(x -> x[3] === var, w) || return nothing`).
48 loops (cycles and sweeps) were refused at line 7961, because their bodies hold more than assignments.
The index `p = o + j * ld + i + 1` with run-time `o` and `ld` is not the loop variable. The guard needs the loop variable for each array that is not gathered.
The 3D framed Jacobi probe gives the same refusal. Logs: `step2/`.

## Decision for the owner

The extension of `gather_stencil` to framed stencils in 2D and 3D (plan step 8) is not justified by this kernel.
The atomic adds explain none of the gap. Whether a gather form would be faster is not known.
If the owner wants this answered, the cheapest test is a hand-written gather form of the finest grid (plan step 6).
This test needs the owner's decision. Plan section 10 has the other open questions.

## Files

| File | Content |
|---|---|
| `MGA1_plan.tsv`, `MGA1_result.json` | Job MGA1: nsys profiles of T, and runs of T and N. |
| `MGA2_plan.tsv`, `MGA2_result.json` | Job MGA2: runs of T, L, M, R, V and O. |
| `ATOMIC_REPORT.md`, `rows.json` | Tables made by `tools/atomic_groups_report.py`. |
| `mg2d_poisson_T.jl`, `mg2d_poisson_T.sha256` | The generated script of the control. |
| `step1_atomic_kernels.tsv` | The kernels with atomic adds, with level and class. |
| `step2/` | Logs of the guard test (`tools/probe_gather_why.*`). |
| `probe_frame3d.jl` | 3D framed Jacobi kernel for the guard test. |

To make the tables again, run from this folder:
`python3 -I ../../tools/atomic_groups_report.py --script mg2d_poisson_T.jl --results MGA1_result.json MGA2_result.json --out .`
To make the variants, run `tools/patch_atomic_groups.py` on `mg2d_poisson_T.jl`. Use `--levels 1` for L, `--levels 1,2` for M, `--classes J,E` for R, `--classes X,P` for V and `--owned-only` for O.
