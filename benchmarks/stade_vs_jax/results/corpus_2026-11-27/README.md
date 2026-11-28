# GPU corpus validation of 2026-11-27

`test/validate_corpus_gpu.jl` runs the whole corpus (`test/val-corpus`, 164 kernels) on the device: for each kernel, the adjoint and the HVP, with the CUDA backend and with the JACC backend, against the CPU result of the baseline. The count is 164 x 2 x 2 = 656 checks. The job driver is `cluster/corpus_driver.jl`, and `tools/build_corpus_job.py` builds the payload (the source `src/STADE.jl` and `test/` are bundled into the job).

| Job | Slurm | Call | Result |
|---|---|---|---|
| CORP1 | 2101831 | `fuse_ii_loops = false` (default options, `warp_runs = true`) | 652 of 656 checks passed, 4 not ok, 4426 s, krakengpu1 |
| CORP2 | 2101867 | `fuse_ii_loops = true, run_jacc = false` | CUDA run: 326 of 328 checks passed, 2 not ok; 4140 s |
| CORP3 | 2101891 | `warp_runs = false, run_jacc = false` | CUDA run: 326 of 328 checks passed, 2 not ok; 3924 s |
| CORP4 | 2102511 | `fuse_ii_loops = false` (driver without the include-time run, v0.6.46) | 648 of 656 checks passed, 8 not ok, 3305 s, krakengpu1 |
| CORP5 | 2102531 | `fuse_ii_loops = false` (v0.6.49: one seed per kernel, no-signal baselines redrawn) | 652 of 656 checks passed, 4 not ok, 3362 s, krakengpu1 |
| CORP6 | 2102587 | `only` = the 109 kernels with warp helper calls or atomic adds, `int_lo = 33, int_hi = 70, grow_max = 8192, max_output_magnitude = 1e12` (v0.6.49) | 424 of 430 checks passed, 6 not ok, 2594 s, krakengpu1 |

Files: `CORP1_default.json`, `CORP2_fuse_ii.json`, `CORP3_warp_runs_false.json`, `CORP4_seed_unset.json`, `CORP5_seeded.json`, `CORP6_past_one_warp.json` and `CORP6_atomic_kernels.tsv` (per kernel and mode: calls of the full-warp helper, calls of the run helper, plain atomic adds, in the generated CUDA code with `fuse_ii_loops = false`) (the JSON line of the driver: host, seconds, exit code, call, summary, result lines, log tail). CORP1 to CORP3 used STADE v0.6.39 (commit 8913babc8), CORP4 used v0.6.46 (commit 3f49053fe) and CORP5 used v0.6.49 (commit 416d2dc), all on krakengpu1.

CORP2 and CORP3 each hold two summary lines. The first (652 of 656) is the default run that the include started (see below), and the second is the requested call (CUDA only, 164 x 2 = 328 checks). `fuse_ii_loops = true` is the option of the default configuration C of the benchmark. `warp_runs = false` sends the `:S` and `:X` adds back to the full-warp helper, so CORP3 tests the switch on the device.

In every run the checks that are not ok are `idm_dup_write` only (adjoint and HVP, CUDA and JACC; CUDA only in the requested runs of CORP2 and CORP3). This kernel is the documented counter-example of the plain-write contract: its source writes one element twice, and `test/validate_ownership.jl` expects the ownership check to flag it (`expected_flagged = ["idm_dup_write"]`). The gradient error on the device is 0.4 to 0.7 against 1e-16 on the CPU. No other kernel fails. The JSON lists 1312 result lines and two summary lines, because `test/validate_corpus_gpu.jl` ends with a bare call `validate_corpus_gpu()`. Including the file ran the corpus once with the default options, and the driver then ran the requested call. In CORP1 both runs used the default options, so the file holds two independent default runs, and both gave 652 of 656. The driver was changed afterwards so that the include does not run the corpus (`cluster/corpus_driver.jl`, not yet used in a job). CORP2 and CORP3 each hold one default run first and the requested run second.

The device run covers the three-way gate and the run helper only through what the corpus kernels contain. The structural test `test/validate_warp_atomics.jl` (1127 calls, 216 kernel plans) covers the shapes without a GPU.

## CORP4 and CORP5 (2026-11-28)

CORP4 was the first run of the corpus with the fixed driver (the corpus runs once) and the code of v0.6.46. It gave 648 of 656. The four extra failures were `clamped_sumsq` (adjoint and HVP, CUDA and JACC), all reported VACUOUS: `changed=0`, `ints=i_n=3`. The kernel adds `u[i]^2` to `loss[1]` only where `u[i] > 0`. The random baseline had `i_n = 3` and no positive `u`, so the kernel changed nothing and every check compared an unchanged result. JACC failed in the same way, so the CUDA code was not the cause. CORP1 to CORP3 had passed this kernel with `i_n = 5`.

Two gaps of the validator explain it:

1. `validate_corpus_gpu` did not seed the random generator, so the baselines differed from one job to the next. CORP1 had drawn `i_n = 5` for this kernel, and CORP4 drew `i_n = 3`.
2. `val_generate_baseline` rejected a draw only when the observed output was identically zero. Here the output (`loss`, which starts at a nonzero random value) was not zero, so the draw was kept although the primal wrote nothing new.

Fix (v0.6.49, `[v0.6.49]` commit 416d2dc): `val_generate_baseline` now rejects a draw whose primal output equals its input, and `validate_corpus_gpu` seeds the generator from the kernel name (`val_stable_seed`). The new test `test/validate_baseline_signal.jl` draws `clamped_sumsq` at `i_n = 3` for 400 seeds. 52 of the 400 plain draws carry no signal (13 %, near the 1/8 expected for three values that are positive half the time), and the generator returns none of them. With the guard disabled the test fails (50 of 400 generated draws without signal), so the guard was seen to fail. A sweep of the baseline generator over the 164 corpus kernels (CPU, seed from the name, `int_lo = 3`, `int_hi = 5`) gave a baseline for every kernel.

CORP5 ran the corpus with these changes: 652 of 656, with `idm_dup_write` as the only failing kernel (the documented counter-example, gradient error 0.5 to 1.5 on the device). `clamped_sumsq` passes with `i_n = 4` (`changed = 12` for the adjoint, 24 for the HVP). No check is VACUOUS, and the smallest `changed` count of the other 163 kernels is 6.

The seed fixes the draws for a given kernel, so a later run on other code draws the same baselines. The corpus therefore tests one draw of each kernel per job, and the draw of CORP5 differs from those of CORP1 to CORP3. A second seed would test another draw. I did not run one.

## CORP6: integer draws past one warp (2026-11-28)

CORP1 to CORP5 drew every integer argument from 3 to 5. A kernel that runs one thread per index then launches fewer than 32 threads, so the full-warp helper `__stade_wa_add!` never sees an active warp of 32 lanes, and the run helper `__stade_wa_runs!` sees no run that crosses a lane boundary. The corpus checked the fallback path and not the path that v0.6.33 to v0.6.46 changed. CORP6 asks for integers from 33 to 70.

The kernel list comes from a local scan of the generated CUDA adjoint and HVP of all 164 kernels (`CORP6_atomic_kernels.tsv`): 107 kernels have at least one warp helper call and 109 have a helper call or a plain atomic add (`gat_alias` and `gat_nonlinear` only have plain atomic adds). CORP6 ran those 109.

Result: 424 of 430 checks passed.

- **`idm_dup_write`** fails in all four checks, as in every run before (the documented counter-example; gradient error 0.9 on the device against 3e-16 on the CPU, `i_n = 59`).
- **`transformer` and `unet`** got no baseline: `val_grow_shapes` found no array size up to `grow_max = 8192`, because these kernels index by a product of integer arguments. This is a refusal of the setup and not a check that failed. The two kernels were not run past one warp. A larger `grow_max` or `int_pin` values would be needed.
- **No other check fails**, none is VACUOUS, and every kernel changed at least 39 elements (median 708, maximum 256518).

How far past one warp the draws went: 105 of the 107 kernels with warp helper calls ran. 94 of them got every integer at 33 or above. The other 11 were narrowed by the generator (the output grew past the magnitude limit or the array size past `grow_max`, and the generator halves the integer range): `asnap_2d` (18), `asnap_ifwrite`, `asnap_nested`, `asnap_outside`, `asnap_zerocover`, `asnap_zerotrip` and `ttgc` (9 each), `cellscatter` (5), `if_scalar_then_loop_if` (9), `mg_vcycle` and `mg_vcycle_multi` (18). Those 11 are covered at the small sizes only. Each narrowed draw is marked `narrowed=` in the JSON.

Limits of this run:

- A draw of 33 to 70 gives one block of at most 70 threads for a kernel with one thread per index (a loop that the generator flattens gives more). It covers several warps, but not several blocks. `test/validate_write_overlap.jl` records a lost-update race of `stencil_loss` that was exact at `i_n = 4` and wrong from `i_n = 256`. A run with integers in the hundreds would reach races between blocks. I did not run it.
- One seed per kernel again, so one draw of each kernel.
