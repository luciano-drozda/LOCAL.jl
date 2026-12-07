# mg2d_poisson: the zero store at the end of the reverse kernels (solver test)

Date: 2026-12-07. GPU: one V100 (job ZL1, Slurm 2113458, node krakengpu1). STADE commit c93b23e (kit not dirty).

## Answer

Moving the zero store to the end of each reverse kernel makes the generated adjoint much faster at the large sizes. The gradient is the same.

| n2047, adjoint per call | control | store at the end | gain |
|---|---|---|---|
| Script T (level 5, no gather) | 14.23 ms | 9.17 ms | x1.55 |
| Script L (level 6, no fold) | 13.57 ms | 10.02 ms | x1.35 |

- The JAX adjoint of the earlier test takes 7.36 ms. Script T with the change takes 9.17 ms. The gap falls from 6.9 ms to 1.8 ms (x1.93 to x1.25).
- After the change, script T is faster than script L at n1023 and n2047. Level 6 does not pay now. It was 0.66 ms faster than T before the change at n2047 and is 0.85 ms slower after it.
- At n511 the change gives no gain (x0.985 and x0.966). The arrays fit in the L2 cache there. The loss is 1.5 % and 3.4 %. I did not find the reason.
- The gain is larger than the estimate of `results/mg2d_level1_2026-12-07` for both scripts. The estimate used 3 kernel types only. The patch also moves the store in all other reverse kernels (59 per script).

## Method

- `tools/patch_zero_last.py` changes the generated text. It moves a top-level statement `NAME[INDEX] = 0.0f0` to the end of the kernel body, just before the last `return nothing`.
- A store moves only if all five conditions hold. It is not nested in an `if` or a `for`. Other statements follow it. No later statement mentions NAME. No later statement assigns a variable of INDEX. No later statement returns.
- Result for both scripts: 59 stores moved, 21 stores already last, 0 stores blocked by a guard. So each moved store has no later use of its array in the thread.
- Config names: T and L are the control scripts (the committed scripts of `results/mg2d_framed_gather_2026-12-06`, same sha256). Tz and Lz are T and L after the patch. Hashes are in `scripts.sha256`.
- Plan: T, Tz, L, Lz, repeated 3 times (12 runs, one process each, `plan.tsv`). Phase: time (sizes tiny, n511, n1023, n2047). One job. The GPU was idle at each start. The median SM clock was 1245 MHz in all runs.

## Times

Adjoint time per call, ms. Each value is the median of 30 calls of one run. `tables.txt` has the full output.

| size | T | Tz | L | Lz |
|---|---|---|---|---|
| tiny | 0.854 | 0.849 | 1.057 | 1.066 |
| n511 | 3.061 | 3.107 | 3.980 | 4.118 |
| n1023 | 4.883 | 3.899 | 5.130 | 4.570 |
| n2047 | 14.231 | 9.171 | 13.567 | 10.017 |

The three runs of one variant differ by less than 0.5 % at n1023 and n2047 (n511: up to 4 %).
The controls match the earlier job MGF2 (T 14.20, L 13.58 ms at n2047).

## Gradient check

- The sum of the squares of the gradient of the patched script and of the control differ by at most 6.8e-8 (relative). The control differs from itself between two runs by the same amount (GPU atomics add in a changing order).
- The number of changed array elements is equal for the patched script and the control at all sizes (for example 18146239 at n2047).
- Before the job, the patched and unpatched scripts ran on the serial CPU stand-in at n = 127. The five gradient arrays are bit-identical for T/Tz and L/Lz.
- `tools/test_patch_zero_last.py` has 11 tests. Each guard has a kernel that must stay unchanged. The same kernel moves when that guard is off. So each guard was seen to fail when sabotaged.

## What this does not show

- The reason for the gain. The earlier hypothesis (a store to the address of an in-flight load blocks the later loads and atomic adds of the thread) is not tested.
- No per-kernel times in the solver. I did not run nsys. The gain per kernel type is inferred from the isolated kernels and the total.
- One GPU (V100), one node, 3 runs per variant, Float32 only. Other GPUs can differ.
- The JAX time (7.36 ms) is from an earlier job. JAX was not run in ZL1.
- The patch is a text edit of the generated scripts. STADE does not do it. The patch is safe by the five conditions above. These conditions are checked by text matching. They are not a proof for all kernels that STADE can generate.
- The loss at n511 (1.5 % and 3.4 %) is within or near the run-to-run spread of that size. I did not investigate it.

## Files

- `ZL1_result.json`: result of the job. `plan.tsv`: the plan. `tables.txt`: output of `tools/report_zero_last.py`.
- `mg2d_poisson_Tz_zero_last.jl`, `mg2d_poisson_Lz_zero_last.jl`: the patched scripts. `scripts.sha256`: hashes of all four scripts.
- Tools: `tools/patch_zero_last.py`, `tools/test_patch_zero_last.py`, `tools/report_zero_last.py`.
