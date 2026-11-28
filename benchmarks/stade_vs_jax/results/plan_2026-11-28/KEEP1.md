# KEEP1: keep-forward and config A on the V100

Job `keep-1` (Slurm 2102824, `krakengpu1`). STADE commit 7bbe5d4 (dirty = only the new report script). Phases time and mem_adjoint, transformer_block.
Configs: C default. K = STADE_KEEP_FORWARD=1. A = primal_outputs = false and fresh_gradient = true. M = A with STADE_KEEP_FORWARD=1.
Raw result: `KEEP1_result.json`. The JAX column is the median of the earlier job (`PLAN_transformer_adjoint_unet2_primal.md`, Case T).

## Adjoint time (ms, median of 30)

| size | C | K | A | M | JAX | gap C | gap K | gap A | gap M |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| d512_T512 | 3.662 | 3.437 | 3.467 | 3.275 | 3.362 | 1.09 | 1.02 | 1.03 | 0.97 |
| d1024_T1024 | 22.166 | 20.551 | 20.828 | 19.214 | 17.438 | 1.27 | 1.18 | 1.19 | 1.10 |
| d2048_T1024 | 66.743 | 61.449 | 61.551 | 56.258 | 52.860 | 1.26 | 1.16 | 1.16 | 1.06 |

The primal time at d1024 and d2048 is the same for C and K, and for A and M (differences under 0.3 %). At d512 the primal of K and M is about 7 % lower (1.052 against 1.135 ms), in this job and in TILE2 (1.056 against 1.132 ms). The cause is not known. The primal function is generated without the keep route, so the difference may come from the memory layout of the process. This size is a regression check only. The gradient checksums of K, A and M agree with C to 3e-16 at every size.

## Adjoint memory (peak_exact_adjoint_mb)

| size | peak exact C (MB) | K | A | M |
|---|---:|---:|---:|---:|
| d512_T512 | 222.5 | 214.1 | 220.4 | 212.0 |
| d1024_T1024 | 1158.2 | 1124.6 | 1149.8 | 1116.2 |
| d2048_T1024 | 2718.9 | 2651.8 | 2702.2 | 2635.0 |

Keep-forward does not cost memory. It lowers the peak by 8 MB at d512, 34 MB at d1024 and 67 MB at d2048. The adjoint no longer allocates a second scratch array next to the forward one, so the two arrays never live together.

## Reading

- K lowers the adjoint of the default configuration by 6 to 8 percent. M (the best opt-in configuration) lowers config A by 5 to 9 percent.
- At d1024 the gap to JAX goes from 1.20 (A) to 1.10 (M). At d2048 it goes from 1.17 to 1.06. At d512 M is faster than JAX (0.97).
- The remaining gap at d1024 (1.78 ms) is the tiled attention (Step 2: 884 us) and the two repeated attention-type products A8 and A11, which keep-forward does not cover.
