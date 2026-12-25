# `mpnn_gather`: two changes to the JAX kernel (V100, 2026-12-25)

## Question

The JAX kernel `mpnn_gather` uses a gather and a `segment_sum`. It has two weak points:

1. It does not tell `segment_sum` that the edges are sorted by receiver.
2. It builds the receiver array `dst` with `jnp.repeat` inside the compiled function.

We measured the effect of each change.

| Config | Sorted flag | `dst` |
|---|---|---|
| J | no | built in the function (the form of the earlier benchmarks) |
| Js | yes | built in the function |
| Jd | no | input of the function |
| Jb | yes | input of the function |

The four forms give the same gradient norms (relative difference below 2e-16).

## Time (ms, host clock, mean of two runs)

| Nodes | Program | J | Js | Jd | Jb | STADE |
|---|---|---:|---:|---:|---:|---:|
| 1e5 | primal | 1.645 | 1.448 | 1.645 | 1.417 | 0.375 |
| 1e5 | adjoint | 4.200 | 3.980 | 4.178 | 3.831 | 3.078 |
| 1e6 | primal | 14.180 | 12.545 | 14.160 | 12.492 | 3.475 |
| 1e6 | adjoint | 35.138 | 33.530 | 35.133 | 33.517 | 28.729 |

- The sorted flag makes the primal 12 % faster and the adjoint 5 % faster (J against Js).
- At 1e5 nodes, Jb is also 2 to 4 % faster than Js.
- `dst` as an input, alone, changes the run time by less than 1 %.

## First call (s, compile included, 1e6 nodes)

| Program | J | Js | Jd | Jb |
|---|---:|---:|---:|---:|
| primal | 146.1 | 146.5 | 2.3 | 2.3 |
| adjoint | 145.4 | 146.3 | 2.9 | 3.0 |

XLA computes the constant `dst` during compilation, and its log reports slow constant folding. `dst` as an input removes this cost. At 1e5 nodes the first call goes from 15 s to 1 s or less.

## Memory (MB): peak / footprint / peak with autotune off

| Nodes | Program | J | Jb | STADE (exact) |
|---|---|---|---|---:|
| 1e5 | primal | 478 / 222 / 245 | 477 / 226 / 257 | 88.8 |
| 1e5 | adjoint | 478 / 335 / 420 | 477 / 347 / 432 | 236.1 |
| 1e6 | primal | 3047 / 1739 / 1823 | 3083 / 1779 / 1823 | 888.0 |
| 1e6 | adjoint | 3720 / 3167 / 3192 | 3720 / 3167 / 3192 | 2360.1 |

The two changes have little effect on memory. Js equals J at each reading that completed.

## STADE against JAX (ratio, below 1 means STADE is faster or smaller)

| Nodes | Program | Time, against J | Time, against Jb | Peak memory, against Jb |
|---|---|---:|---:|---:|
| 1e5 | primal | 0.23 | 0.26 | 0.19 |
| 1e5 | adjoint | 0.73 | 0.80 | 0.49 |
| 1e6 | primal | 0.25 | 0.28 | 0.29 |
| 1e6 | adjoint | 0.82 | 0.86 | 0.63 |

The earlier benchmarks compared STADE with J. The J form made STADE look better on this kernel.

## STADE changed since November

| Adjoint | Nodes | November (STADE 0.7.6) | Now |
|---|---|---:|---:|
| Time (ms) | 1e5 | 2.842 | 3.078 |
| Time (ms) | 1e6 | 27.080 | 28.729 |
| Memory, exact (MB) | 1e5 | 210.5 | 236.1 |
| Memory, exact (MB) | 1e6 | 2104.1 | 2360.1 |

**Memory.** The adjoint now allocates two temporary arrays of `nn * nf` elements (256 MB at 1e6 nodes). Since STADE 0.10.0 the route gate selects the cuBLAS contraction path for this kernel. `STADE_TILE_GATE=0` restores the earlier rule. With that rule, the generated condition of this path is equal to the November condition. The November job allocated nothing in the call.

**The route is not the cause of the slower time.** One run with `STADE_TILE_GATE=0` (G0) gave 3.121 ms at 1e5 and 30.305 ms at 1e6. That is slower than the default. This run was on the other V100 node, so it is a weak comparison. We did not find the cause of the difference from November. CUDA.jl also changed (6.3.1 to 6.5.1).

## Limits

- Another process used 12 GB of each V100 during parts of the jobs. It was not one of our jobs.
- Four memory readings of Js are missing for this reason: footprint of the adjoint at 1e6, and autotune off for the adjoint at both sizes and for the primal at 1e6.
- One STADE time run ran at the same time as that process. The report excludes it.
- The memory of G0 was not measured.
- Only `mpnn_gather` was measured. We did not measure the other kernels again.

## Config names after this measurement

Since STADE 0.10.38, config J of the kit is the Jb form of this note. The J form of this note is now config `Jo`. Js, Jd and Jb keep their meaning. The plan files of this folder use the names of this note.

## Files

- `MPSD_job2141144.json`, `MPSD2_job2141223.json`, `MPSD4_job2141265.json`: the job results.
- `plan_job1.tsv`, `plan_job2.tsv`, `plan_job4.tsv`: the job plans.
- `report.py`: prints the numbers of this note.
