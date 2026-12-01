# GPU timeline of the Float32 transformer_block: STADE config Y against JAX jit

Date: 2026-12-01. Job SPAN2 (Slurm 2106500, node krakengpu1, Tesla V100-PCIE-16GB). Kit commit `0f2e790` (v0.8.18). Generated STADE code: v0.8.13.

## Purpose

Question of the owner: is the nsys span the fairest comparison of STADE and JAX? This job measures five readings of the same call, in one job, for both frameworks. The definitions are in `PROTOCOL_standalone.md`, section 3.

## Result

Ratio = STADE time / JAX time. Ratio above 1: STADE is slower.

| Size | Program | wall | throughput | span | busy | events (STADE only) |
|---|---|---|---|---|---|---|
| d512 T512 | forward | 1.15 | 1.15 | 1.38 | 1.12 | 1.05 |
| d512 T512 | adjoint | 1.17 | 1.25 | 1.28 | 1.21 | 1.10 |
| d1024 T1024 | forward | 1.07 | 1.04 | 1.08 | 1.05 | 1.03 |
| d1024 T1024 | adjoint | 1.17 | 1.13 | 1.18 | 1.16 | 1.16 |
| d2048 T1024 | forward | 1.01 | 1.01 | 1.04 | 1.03 | 0.99 |
| d2048 T1024 | adjoint | 1.07 | 1.06 | 1.08 | 1.07 | 1.07 |

The events ratio uses the JAX host clock as denominator, because JAX has no event reading.

Times in ms (STADE, then JAX):

| Size | Program | wall | span | busy |
|---|---|---|---|---|
| d512 T512 | forward | 0.745, 0.649 | 0.763, 0.552 | 0.597, 0.532 |
| d512 T512 | adjoint | 1.973, 1.687 | 2.075, 1.621 | 1.921, 1.586 |
| d1024 T1024 | forward | 3.205, 2.995 | 3.158, 2.936 | 3.053, 2.921 |
| d1024 T1024 | adjoint | 9.866, 8.436 | 9.835, 8.338 | 9.650, 8.300 |
| d2048 T1024 | forward | 9.851, 9.787 | 9.814, 9.454 | 9.739, 9.441 |
| d2048 T1024 | adjoint | 28.510, 26.598 | 28.653, 26.628 | 28.396, 26.593 |

## Findings

1. At d1024 and d2048 the five readings agree to 0.05 or better. The gap between STADE and JAX is in the GPU kernels. It is not in the host launcher. The adjoint busy ratio is 1.16 at d1024 and 1.07 at d2048.
2. At d512 the readings differ. The calls are launch-bound. STADE launches 31 (forward) and 71 (adjoint) operations per call. JAX launches 26 and 62. The span ratio (1.38 and 1.28) includes the idle gaps between the operations. The busy ratio (1.12 and 1.21) does not.
3. The nsys span is the fairest reading of the quality of the generated code, with the host launcher taken out. The host clock is the fairest reading of what a user waits for. Report both. The figure of the deliverable shows both.
4. STADE `busy` agrees with STADE `events` to 1.1 % or better at d1024 and d2048. This supports the nsys data. At d512 the two readings differ, because `events` counts the idle gaps.

## Discarded job SPAN1

SPAN1 ran with 2 warm-up calls before the profiler range. The STADE kernels were 3 to 11 % longer than in the event timer. The sampled SM clock was 1245 MHz in SPAN1 and 1372 MHz in the time phase. The cause was an unwarmed GPU. The kit now makes 30 warm-up calls before the range (v0.8.18). SPAN1 is kept as `SPAN1_result_discarded_no_warmup.json` and is not used.

## Limits

1. nsys adds host time between launches. Read the d512 span as an upper bound.
2. The GPU clock is not locked. During the busy samples the SM clock was 1245 to 1380 MHz. It was different between runs. A job at d1024 shows STADE adjoint at 1245 MHz in the throughput phase and JAX at 1312 to 1380 MHz. This can explain a part of the adjoint gap. I did not test it.
3. One job. The JAX time at d512 changed by about 8 % between job F32B1 and job SPAN2. Do not read a difference below that size at d512.
4. One call in the STADE adjoint at d2048 had a span of 68.9 ms in the 3-call range. The median of 3 calls hides it. The busy time of that call is 28.4 ms, so the extra time is idle time.

## Files

- `SPAN2_result.json`, `SPAN2_plan.tsv`, `SPAN2_versions.json`: raw job result, plan and versions.
- `SPAN2_span.json`: span and busy time per call, from `cluster/span_report.py`.
- `transformer_f32_measurements.h5`: all readings (layout version 2). `make_h5.py` builds it.
- `plot_transformer_stade_vs_jax.py`: figure script.
- `STADE_transformer_vs_JAX_f32_time_and_memory.png`: figure with host clock and GPU span.
