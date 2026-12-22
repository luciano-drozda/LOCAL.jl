# fm_loss on a V100: time and memory, STADE against JAX (full protocols)

Job 2137631 on krakengpu1.cluster, 1174.6 s. STADE commit 6666ac8d2 (dirty False).

## Control of the live peak (rule R11)

| size | cumulative MB (C) | live peak MB (L) | live peak MB (K) | control W MB | W equals cumulative |
|---|---:|---:|---:|---:|---|
| bench_b8192_h128 | 67.11 | 16.78 | 16.78 | 67.11 | yes |
| bench_b8192_h64 | 25.17 | 8.39 | 8.39 | 25.17 | yes |
| bench_b65536_h128 | 603.98 | 134.22 | 134.22 | 603.98 | yes |
| bench_b262144_h128 | 2415.92 | 536.87 | 536.87 | 2415.92 | yes |
| bench_b65536_h256 | 1207.96 | 268.44 | 268.44 | 1207.96 | yes |

Control W: passes in every size.

## Memory of the adjoint (exact readings, MB)

| size | STADE live setup | STADE exact, old | STADE exact, live | JAX peak | JAX footprint | JAX peak, autotune off | gap to peak | gap to footprint | range (live) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| bench_b8192_h128 | 53.9 | 121.0 | 70.7 | 182.5 | 113.6 | 162.1 | 0.39 | 0.62 | 0.39 to 0.62 |
| bench_b8192_h64 | 28.3 | 53.5 | 36.7 | 140.5 | 58.9 | 82.2 | 0.26 | 0.62 | 0.26 to 0.62 |
| bench_b65536_h128 | 427.3 | 1031.3 | 561.6 | 915.2 | 914.9 | 915.2 | 0.61 | 0.61 | 0.61 to 0.61 |
| bench_b262144_h128 | 1707.7 | 4123.6 | 2244.5 | 3653.8 | 3653.8 | 3653.8 | 0.61 | 0.61 | 0.61 to 0.61 |
| bench_b65536_h256 | 831.6 | 2039.6 | 1100.0 | 1789.4 | 1789.0 | 1789.4 | 0.61 | 0.61 | 0.61 to 0.61 |

The live setup of STADE holds the inputs, the gradient buffers and the scratch arrays that the kernel needs. The JAX function never reads feat, h1, h2, h3 (unread_names), so they are not on the JAX device (rule R1). JAX forms them as temporaries.

## Memory of the primal (exact readings, MB)

| size | STADE exact, old | STADE exact, live | JAX peak | JAX footprint | JAX peak, autotune off | gap to peak | gap to footprint |
|---|---:|---:|---:|---:|---:|---:|---:|
| bench_b8192_h128 | 43.7 | 35.3 | 155.8 | 31.3 | 35.7 | 0.23 | 1.13 |
| bench_b8192_h64 | 14.2 | 14.2 | 134.8 | 18.5 | 19.0 | 0.11 | 0.77 |
| bench_b65536_h128 | 415.0 | 280.8 | 377.2 | 220.0 | 220.0 | 0.74 | 1.28 |
| bench_b262144_h128 | 1659.1 | 1122.3 | 916.7 | 862.2 | 862.2 | 1.22 | 1.30 |
| bench_b65536_h256 | 818.5 | 550.0 | 713.6 | 422.1 | 422.1 | 0.77 | 1.30 |

## Driver readings (MB above the baseline, nvidia-smi for JAX)

| size | STADE adjoint | JAX adjoint | gap | STADE primal | JAX primal | gap |
|---|---:|---:|---:|---:|---:|---:|
| bench_b8192_h128 | 245 | 283 | 0.87 | 111 | 283 | 0.39 |
| bench_b8192_h64 | 67 | 279 | 0.24 | 34 | 149 | - |
| bench_b65536_h128 | 2259 | 2183 | 1.03 | 849 | 556 | 1.53 |
| bench_b262144_h128 | 8970 | 8684 | 1.03 | 3299 | 2309 | 1.43 |
| bench_b65536_h256 | 4473 | 4331 | 1.03 | 1655 | 1093 | 1.51 |

A gap is computed only when both readings are 34 MB or more (the allocators round up, PROCEDURE 4.5).

## Time (ms, host clock with device synchronization)

| size | STADE primal | JAX primal (harness) | STADE adjoint | JAX adjoint (harness) | gap adjoint (harness) | STADE adjoint, earlier job | JAX grad, loss only, earlier job | gap adjoint (loss only) | change of STADE adjoint |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| b8192_h128 | 0.433 | 0.446 | 1.924 | 1.259 | 1.53 | 2.049 | 1.208 | 1.59 | -6.1 % |
| b8192_h64 | 0.200 | 0.400 | 0.957 | 0.917 | 1.04 | 1.002 | 0.860 | 1.11 | -4.5 % |
| b65536_h128 | 2.148 | 3.912 | 8.942 | 8.340 | 1.07 | 9.002 | 6.419 | 1.39 | -0.7 % |
| b262144_h128 | 6.598 | 9.116 | 31.029 | 25.284 | 1.23 | 31.118 | 22.367 | 1.39 | -0.3 % |
| b65536_h256 | 4.942 | 5.794 | 22.551 | 16.232 | 1.39 | 22.643 | 14.846 | 1.52 | -0.4 % |

The harness JAX function returns feat, h1, h2, h3 (the scratch arrays of the STADE kernel) and the loss. The earlier job (JX2, JX3, JX4) differentiates the loss only. The harness JAX gradient is therefore slower. Use the loss-only column for the gap of the adjoint.

