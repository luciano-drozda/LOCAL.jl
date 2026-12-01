| Size | time fwd | time adj | memory fwd (footprint) | memory adj (footprint) | memory fwd (JAX peak) | memory adj (JAX peak) |
|---|---:|---:|---:|---:|---:|---:|
| bench_d512_T512 | 1.145 | 1.174 | 1.000 | 0.954 | 0.272 | 0.469 |
| bench_d1024_T1024 | 1.039 | 1.148 | 1.325 | 1.036 | 0.864 | 0.927 |
| bench_d2048_T1024 | 0.998 | 1.073 | 1.243 | 0.926 | 0.993 | 0.926 |

STADE live peak (MB): bench_d512_T512: fwd 43.0, adj 87.1, bench_d1024_T1024: fwd 239.2, adj 478.4, bench_d2048_T1024: fwd 579.1, adj 1158.1
JAX footprint (MB): bench_d512_T512: fwd 43.0, adj 91.3, bench_d1024_T1024: fwd 180.6, adj 461.6, bench_d2048_T1024: fwd 466.0, adj 1250.4
JAX peak (MB): bench_d512_T512: fwd 158.4, adj 185.6, bench_d1024_T1024: fwd 276.9, adj 516.0, bench_d2048_T1024: fwd 583.1, adj 1250.4
