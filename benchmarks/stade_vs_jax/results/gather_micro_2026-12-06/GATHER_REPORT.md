# Gather micro-benchmark: tables

Device: Tesla V100-PCIE-16GB. Julia 1.11.9, CUDA.jl 6.3.1, driver 12.4.0, runtime 12.4.0.

## GM1: one call, Float32 (median of the calls, in µs)

| n | atomic_scatter | plain_scatter | gather | gather_zero | gather32 | gather32_zero |
|---|---:|---:|---:|---:|---:|---:|
| 255 | 11.2 | 11.3 | 10.2 | 13.3 | 10.2 | 13.3 |
| 511 | 18.4 | 19.4 | 14.3 | 18.4 | 13.3 | 18.4 |
| 1023 | 79.9 | 88.0 | 42.0 | 54.3 | 42.0 | 55.3 |
| 2047 | 340.0 | 384.0 | 136.2 | 174.1 | 137.2 | 176.1 |

`gather` does not zero the interior of ub. `gather_zero` adds a second kernel that does. `gather32` uses Int32 index arithmetic.

Error against the Float64 reference (relative L1 error of the array, after one call):

| n | form | fb | tb | ub |
|---|---|---:|---:|---:|
| 1023 | atomic_scatter | 1.9e-08 | 3.9e-08 | 0.0e+00 |
| 1023 | plain_scatter | 1.9e-08 | 2.8e-01 | 0.0e+00 |
| 1023 | gather | 1.9e-08 | 2.8e-08 | not changed |
| 1023 | gather_zero | 1.9e-08 | 2.8e-08 | 0.0e+00 |
| 1023 | gather32 | 1.9e-08 | 2.8e-08 | not changed |
| 1023 | gather32_zero | 1.9e-08 | 2.8e-08 | 0.0e+00 |
| 2047 | atomic_scatter | 2.2e-08 | 3.9e-08 | 0.0e+00 |
| 2047 | plain_scatter | 2.2e-08 | 2.8e-01 | 0.0e+00 |
| 2047 | gather | 2.2e-08 | 2.8e-08 | not changed |
| 2047 | gather_zero | 2.2e-08 | 2.8e-08 | 0.0e+00 |
| 2047 | gather32 | 2.2e-08 | 2.8e-08 | not changed |
| 2047 | gather32_zero | 2.2e-08 | 2.8e-08 | 0.0e+00 |

## GM2: chain of 30 alternating steps (time per step in µs, median of the chains)

| n | atomic_scatter | plain_scatter | gather_zero | gather_fused | atomic / gather_zero | atomic / gather_fused |
|---|---:|---:|---:|---:|---:|---:|
| 511 | 12.5 | 13.8 | 13.1 | 9.4 | 0.95 | 1.32 |
| 1023 | 94.0 | 100.9 | 46.5 | 32.8 | 2.02 | 2.87 |
| 2047 | 344.5 | 386.4 | 170.4 | 118.9 | 2.02 | 2.90 |

Error against the Float64 reference after the chain (relative L1 error of the array):

| n | form | fb | X | Y |
|---|---|---:|---:|---:|
| 511 | atomic_scatter | 3.1e-07 | 5.4e-07 | 1.2e-07 |
| 511 | plain_scatter | 2.1e-05 | 9.9e-01 | 4.3e-01 |
| 511 | gather_zero | 3.1e-07 | 6.3e-07 | 1.3e-07 |
| 511 | gather_fused | 3.1e-07 | 6.3e-07 | 1.3e-07 |
| 1023 | atomic_scatter | 5.8e-07 | 5.4e-07 | 1.3e-07 |
| 1023 | plain_scatter | 5.4e-06 | 1.0e+00 | 4.3e-01 |
| 1023 | gather_zero | 5.8e-07 | 6.4e-07 | 1.4e-07 |
| 1023 | gather_fused | 5.8e-07 | 6.4e-07 | 1.4e-07 |
| 2047 | atomic_scatter | 7.9e-07 | 5.4e-07 | 1.3e-07 |
| 2047 | plain_scatter | 1.4e-06 | 1.0e+00 | 4.3e-01 |
| 2047 | gather_zero | 7.9e-07 | 6.4e-07 | 1.4e-07 |
| 2047 | gather_fused | 7.9e-07 | 6.4e-07 | 1.4e-07 |

## In the solver (nsys of the script T, adjoint): relaxation kernels (class J)

| size | level | kind | launches per call | µs per launch | ms per call |
|---|---|---|---:|---:|---:|
| bench_n1023 | 1 | atomic (reverse sweep) | 15 | 89.5 | 1.342 |
| bench_n1023 | 1 | no atomic (forward sweep) | 15 | 18.4 | 0.277 |
| bench_n1023 | 2 | atomic (reverse sweep) | 15 | 12.7 | 0.191 |
| bench_n1023 | 2 | no atomic (forward sweep) | 15 | 5.3 | 0.079 |
| bench_n2047 | 1 | atomic (reverse sweep) | 15 | 346.0 | 5.190 |
| bench_n2047 | 1 | no atomic (forward sweep) | 15 | 67.7 | 1.016 |
| bench_n2047 | 2 | atomic (reverse sweep) | 15 | 90.8 | 1.361 |
| bench_n2047 | 2 | no atomic (forward sweep) | 15 | 18.2 | 0.273 |

The time per launch of the reverse sweep in the solver agrees with GM1 and GM2 (atomic scatter).

## Estimate of the gain in the solver (relaxation kernels of levels 1 and 2 only)

The estimate assumes that the micro-benchmark time is the time in the solver. GM2 at n = 2047 gives the level 1, and GM2 at n = 1023 gives the level 2.

| solver size | gap to JAX (ms) | gain with gather_zero (ms) | gain with gather_fused (ms) |
|---|---:|---:|---:|
| bench_n1023 | 1.88 | 0.70 (37 %) | 0.96 (51 %) |
| bench_n2047 | 7.09 | 3.32 (47 %) | 4.30 (61 %) |

The gap at n2047 is the kernel time of STADE minus the kernel time of JAX (13.99 - 6.90 ms, MG2). The gap at n1023 is the host-clock time of STADE minus that of JAX (5.01 - 3.13 ms, MG2).
