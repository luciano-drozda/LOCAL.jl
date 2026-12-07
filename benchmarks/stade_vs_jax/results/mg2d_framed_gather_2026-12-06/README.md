# Gather form of framed stencils (`gather_stencil` level 6): result on the multigrid adjoint

Date: 2026-12-06. Kernel: `mg2d_poisson`, Float32, STADE adjoint on the CUDA backend (config T: `STADE_PO=0`, `STADE_FRESHKW=1`, Float32).
GPU: Tesla V100-PCIE-16GB (host krakengpu1). Jobs: MGF1 (Slurm 2112816), MGF2 (2112865), MGP1 (2112867, nsys), MGD2 (2112857, diagnosis).

## Answer

Level 6 does not give the gain that the micro-benchmark predicted. The estimate was 3.3 to 4.3 ms of the 7.09 ms gap at n2047.
The measured gain at n2047 is 0.6 ms (no fold) or 0.2 ms (with fold). At n511 and n1023 the adjoint is slower.
So `gather_stencil = true` stays at level 5. Level 6 is opt-in: `gather_stencil = 6`.

## Time of the adjoint (job MGF2)

Median of the run medians, in ms. Each variant ran 3 times, the runs alternate (T, L, M). Each run has 30 timed calls.

| Variant | What it is | n511 | n1023 | n2047 |
|---|---|---:|---:|---:|
| T | Level 5 (the control). Script from the STADE before level 6. 350 atomic adds, 197 kernels. | 3.221 | 4.862 | 14.200 |
| L | Level 6, `STADE_GATHER_FRAMED_FOLD=0`. 165 atomic adds, 234 kernels. | 4.042 | 5.136 | 13.584 |
| M | Level 6 with the fold (default of level 6). 150 atomic adds, 219 kernels. | 3.464 | 4.995 | 13.973 |

Change against T: L is +25 % at n511, +5.6 % at n1023 and -4.3 % at n2047. M is +7.5 %, +2.7 % and -1.6 %.
The spread of the three runs of each variant is below 0.2 ms at every size (below 0.06 ms at n2047).
The primal time does not change (2.98 to 3.00 ms at n2047).
At every size, all variants change the same number of array elements (18 146 239 at n2047). The gradient check `grad_l1_by` at the tiny size is in the range of T for L and M (`f`: 9.2e-5 for T, 4.5e-5 for L, 5.1e-5 for M).
The squared norm of the gradient (`grad_sq_str`) differs from T in the last digits (for example 1.630942e24 in all three at n2047). The sums are in another order.

## Where the time goes (nsys, n2047, job MGP1)

Kernel time per call of the adjoint, and launches per call:

| Variant | Kernel time (ms) | Launches |
|---|---:|---:|
| T | 13.989 | 571 |
| L | 13.320 | 772 |
| M | 13.827 | 637 |

Grid level 1 (kernels with at least 8000 blocks), by the mean time of one launch:

| Variant | Launches with 300 to 450 µs | Time | Launches with 100 to 300 µs | Time | Launches under 100 µs | Time |
|---|---:|---:|---:|---:|---:|---:|
| T | 21 | 7.37 ms | 0 | - | 21 | 1.40 ms |
| L | 6 | 2.19 ms | 15 | 2.90 ms | 36 | 2.89 ms |
| M | 12 | 4.51 ms | 15 | 2.35 ms | 24 | 1.69 ms |

In T, the 21 reverse relaxation kernels (atomic adds) take 351 µs each. In L, 15 of them become two kernels each: a gather kernel (99 µs, no atomic add) and a residual kernel (193 µs, one atomic add on `fb`).
The 15 gather kernels are in the "under 100 µs" column and the 15 residual kernels are in the "100 to 300 µs" column. The time under 100 µs grows from 1.40 to 2.89 ms in L.
6 kernels in L (12 in M) still take 300 to 450 µs. The next section names them. The net gain at grid level 1 is 0.8 ms (L) and 0.2 ms (M).
One sweep takes 99 + 193 = 292 µs in L against 351 µs in T. The residual kernel, not the gather kernel, uses most of the gain.
**Correction (2026-12-07).** The first version of this README said that the 15 converted kernels are gather kernels of 193 µs. That was wrong. I matched the kernel names of the trace to the bodies in the scripts: the 193 µs kernels are the residual kernels, and the gather kernels take 99 µs. See `../mg2d_level1_2026-12-07/README.md`.

## The kernels that stay at 300 to 450 µs (n2047, job MGP1)

I matched the kernel names of the trace to the generated scripts. Times are the mean of one launch. Each kernel launches 3 times per call.

| Variant | Kernel | What it is | Atomic adds | Time per call |
|---|---|---|---:|---:|
| L, M | `b_164` (L), `b_150` (M) | Reverse of the residual `r = f - A u`. It reads `rb[p]`, sets it to 0, and scatters to `fb[p]` and to 5 cells of `ub`. | 6 | 1.11 ms (371 µs) |
| L, M | `b_73` (L), `b_72` (M) | Reverse of the prolongation. It reads `tb[p]`, and adds to `ub[p]` and to 4 coarse cells (`__stade_wa_runs!`). | 1 + 4 runs | 1.07 ms (358 µs) |
| M only | `b_68`, `b_152` | Gather kernels with the fold. They are converted loops. They take 387 µs, four times the 99 µs of the gather kernel in L. | 0 | 1.16 ms each |

So the 6 kernels of L are the residual reverse and the prolongation reverse. They are scatters that level 6 does not convert.
The 12 kernels of M are the same 6 and the 6 fold gather kernels. The fold makes the gather kernel slower, and this explains why M gains less than L.
The start kernel `b_66` (745 µs, 1 launch per call, 7 atomic adds) holds the norm of the residual. It is outside the 6 and 12 above.
In L, the grid level 1 kernels add up to about 8.7 ms of the 13.3 ms. The other 4.6 ms (by subtraction) are in the coarser grids. I did not split those.

Estimate for a gather of the residual reverse, from the measured rates:
- This estimate used 193 µs as the time of a gather kernel. That was wrong (see the correction above). It is not used any more. A residual gather needs a second kernel, because the loop sets `rb[p]` to 0 and the neighbors read it.
- The prolongation reverse is a scatter to coarse cells, not a framed stencil. Level 6 does not apply to it, and I have no measured rate for its gather form. A halving would give 0.5 ms at most.

## A defect found on the way (fixed in v0.8.38)

The first run of the fold variant (job MGF1, STADE v0.8.35) did not finish: 3 runs, each stopped by the limit of 1800 s.
The cause was not a hang of the device. The adjoint left 30 framed gather loops on the host. The host ran them with one scalar read of the device for each access (212 `allowscalar` blocks).
One call took about 60 s at the tiny size. The stack of job MGD2 (Julia stopped with SIGINT after 420 s) shows the run in `cuMemcpyDtoHAsync` inside `mg2d_poisson_b_cuda`.
The fold had recomputed the cell index `p` with `mod` and `div`. The offload gate saw two different indices of one array (`p` and the loop variable) and refused the loop (reason `array`).
The fix gives the cell index the address of the thread. The corpus kernels did not show the defect, because they have no adjoint with `primal_outputs = false` and `fresh_gradient = true`.
The new offload phase of `test/validate_gather_framed.jl` counts the framed gather loops left on the host. On the CUDA file of the kit it gave 30 before the fix and gives 0 after it.
The baseline of `validate_offload.jl` (3 host loops of 9 for each framed corpus kernel) did not reveal the defect, because it counts all host loops and the multigrid kernel is not in the comparison of the framed kernels. I did not check what the 3 host loops of each framed corpus kernel are (two of them are the sweep loops of the host function).

## What the results do not show

- No size above n2047 and no other kernel was measured. Only `mg2d_poisson` has a framed adjoint in the kit.
- The gain of a residual gather is an estimate from the measured rates. No gather of the residual was built or run.
- The residual loops, the transfer kernels (restriction, prolongation) and the start kernel stay scatters (out of scope of level 6).
- A gather of the two targets of one sweep in one kernel was not tried. The two gather loops read each other's source arrays, so they cannot share one kernel without a copy.
- JAX was not run again in this test. The JAX adjoint time of the earlier test (7.36 ms) is not changed by this result.
- Level 6 on the host (CPU) is not measured for time. The CPU check (stand-in for the device) gives the same gradient as the control, bit for bit, at the tiny size.

## Files

| File | Content |
|---|---|
| `MGF1_result.json` | Job MGF1: the fold variant of v0.8.35 did not finish (exit 124 and 137). T and L ran. |
| `MGF2_result.json` | Job MGF2: T, L and the repaired fold variant M, 3 runs each. |
| `MGP1_result.json` | Job MGP1: nsys profile of T, L and M at n2047. |
| `MGD2_result.json` | Job MGD2: the stack of the stopped fold run of v0.8.35. |
| `MGF_plan.tsv`, `MGP1_plan.tsv` | The plans. T, L and M are the letters of the variants above. |
| `mg2d_poisson_T_level5.jl`, `mg2d_poisson_L_level6_nofold.jl`, `mg2d_poisson_M_level6_fold.jl` | The generated scripts of T, L and M. |
| `mg2d_poisson_M_level6_fold_v0.8.35_defect.jl` | The script of the fold variant with the defect (30 gather loops on the host). |
| `scripts.sha256` | The sha256 of the scripts. |
