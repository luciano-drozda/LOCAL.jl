# STADE on the 14 kernels at v0.10.38, against November (2026-12-25)

## Result

- STADE is faster than in November. The geometric mean of the time ratio is 0.90 on the primal and 0.93 on the adjoint (42 cases, config C).
- Only `mpnn_gather` is slower: its adjoint takes 6 % to 8 % more time.
- **The adjoint memory of `unet2` has a large regression.** It goes from 87 to 233 MB up to 6.6 to 6.8 GB. Section "The `unet2` regression" gives the cause.
- The adjoint memory of `mpnn_gather` is 12 % higher. This is the known effect of the route gate of v0.10.0.
- The adjoint memory of the other 12 kernels and the primal memory of all 14 kernels do not change.

A case is one kernel at one benchmark size. A ratio is the new value divided by the November value. A ratio below 1 is better.

| Kernel | Cases | Primal time | Adjoint time C | Adjoint time A | Adjoint memory C |
|---|---|---|---|---|---|
| burgers2d_step | 3 | 0.89 | 0.92 | 0.90 | 1.00 |
| euler2d_step | 3 | 0.89 | 0.98 | 0.95 | 1.00 |
| heat1d_multi | 4 | 0.94 | 0.92 | 0.93 | 1.00 |
| heat3d_multi | 2 | 0.96 | 0.93 | 0.88 | 1.00 |
| heat3d_step | 3 | 0.92 | 0.87 | 0.88 | 1.00 |
| mlp3 | 3 | 0.95 | 0.94 | 0.93 | 1.00 |
| mlp3_push | 3 | 0.96 | 0.94 | 0.99 | 1.00 |
| mpnn_gather | 2 | 1.00 | 1.07 | 1.07 | 1.12 |
| swe2d_step | 3 | 0.90 | 0.93 | 0.93 | 1.00 |
| transformer_block | 3 | 0.98 | 0.99 | 0.99 | 1.00 |
| ufv_gather_step | 3 | 0.95 | 0.96 | 0.97 | 1.00 |
| ufv_scatter_step | 3 | 0.85 | 0.89 | 0.86 | 1.00 |
| unet2 | 4 | 0.72 | 0.87 | 0.87 | 29 to 76 |
| wave2d_step | 3 | 0.90 | 0.95 | 0.92 | 1.00 |

## Against JAX

The JAX values are the November values. JAX did not run again. `mpnn_gather` uses the JAX values of the faster form (`../mpnn_jax_2026-12-25/`).

The table gives the geometric mean of the STADE time divided by the JAX time (41 cases).

| Config, program | November | Now |
|---|---|---|
| C, primal | 0.52 | 0.47 |
| C, adjoint | 0.84 | 0.78 |
| A, adjoint | 0.65 | 0.60 |

For `unet2`, this result changes for memory. The STADE adjoint needs 14 to 24 times the JAX peak (270 to 485 MB, `../zfill_2026-11-29/LIVE_tables.md`). In November it needed less than the JAX peak.

## The `unet2` regression

The extra memory is in the stacks that `initstacks_unet2_b_cuda` allocates.

- The generated CPU adjoint has large stacks. It saves one value for each element and each inner step.
- A pass of the GPU stage (`cgen_dead_stack_apply`) removes the saves that no kernel reads. Then each stack holds one value for each element.
- The walker of this pass (`cgen_dstack_walk`) handles `for`, `if` and blocks. It does not handle `while`.
- Since v0.10.7 (commit 625b580), the private seed kernel holds a `while` loop. The walker then counts a save in this loop as a read. Thus the pass keeps the full stacks.

Evidence:

- Code generation at commit 00c22a0 (v0.10.5) gives the small stacks. At 625b580 (v0.10.7) it gives the large stacks.
- A scratch copy of v0.10.38 with a `while` branch in `cgen_dstack_walk` gives the small stacks again. This check covers code generation only. No GPU ran this code.

`STADE.jl` does not change in this commit.

## Protocol

The measurement follows `../../PROCEDURE.md` (timers, warm-up and repeat counts, one process for each run, memory phases, exact peak, sizes and inputs).

These conditions differ from November:

| Condition | November | Now |
|---|---|---|
| STADE, time | v0.6.48 | v0.10.38 |
| STADE, memory | v0.7.6 | v0.10.38 |
| CUDA.jl | 6.3.1 | 6.5.1 |
| Library path | from `cluster_env.sh` | without the HPC SDK and CUDA entries (`--clean-ld`) |
| Wait for a busy GPU | 60 s | 1 h |

- **Library path.** A control job ran 5 kernels with the November path. 55 of 56 time pairs agree within 2 %. The library path does not explain the speed change.
- **`mpnn_gather` at 1e6.** With the November path, the adjoint fails with `CUBLAS_STATUS_NOT_INITIALIZED`. November did not use cuBLAS in this case.
- **Cause of the speed change.** I do not know how much comes from STADE and how much from CUDA.jl.

## Checks

- All runs of the two time jobs together and all runs of the memory job passed (43 and 74 planned runs).
- Gradient and primal errors against the CPU at the size `tiny` are at most 2e-14.
- Configs A and C change the same number of elements.
- The dead arrays of config D change the gradients by at most 2e-15.
- The dead-set control (config X) fails with an illegal memory access, as in November.
- The live-peak control (config W) is equal to the sum of the allocations.
- No run had a bad throttle reason.
- One run of the first time job (`ufv_gather_step` A) had another process on the GPU. The second job ran it again, and `report.py` leaves the first one out.
- I did not run the local gates `parity_all` and `test_job_chain`.

## Jobs

| Job | Slurm | Content |
|---|---|---|
| TIME1 | 2141563 | 19 of 43 time runs. Another user held the GPU, and the other 24 did not start. |
| TIME2 | 2141621 | The 25 remaining time runs. |
| MEM | 2141624 | 74 memory runs. |
| CTL | 2141790 | Control, 10 time runs without `--clean-ld`. |

All jobs ran on `krakengpu1` (V100).

## Files

- `TIME1_*`, `TIME2_*`, `MEM_*`, `CTL_*`: results, plans and versions.
- `report.py time FILES`, `report.py mem FILES`, `report.py control CTL TIME1 TIME2`: the comparisons.
- `gates.py FILES`: the checks.
