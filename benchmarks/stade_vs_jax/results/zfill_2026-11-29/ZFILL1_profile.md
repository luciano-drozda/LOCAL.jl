# Profile of the adjoint and the primal on a V100

- Job on krakengpu1.cluster (Slurm 2103444), 11.4 min. STADE commit a196fab6a, kit 63700b17892cbba9.
- versions: cuda_jl 6.3.1, driver 12.4.0, julia 1.11.9, precision Float64, runtime 12.4.0

Each profile run records 3 calls of one case between `cuProfilerStart` and `cuProfilerStop`. Values per call are the total of the 3 calls divided by 3. The kernels of the reset between calls (`gpu_fill_kernel_`) are not counted. The host time of a call includes the cost of the profiler.

## 1. Device work per call

Kernel ms = the sum of the device times of all kernels of one call. Wall ms = the host time of one call during profiling. Busy = kernel ms over wall ms. Bench ms = the time of one call without a profiler (job FULLT1, host clock).

| kernel | size | call | framework | launches | kernel ms | wall ms | busy | bench ms | kernel ms / JAX kernel ms | launches / JAX launches |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| burgers2d_step | 16e6 | adjoint | STADE C | 2 | 2.632 | 4.021 | 0.65 | - | - | - |
| burgers2d_step | 16e6 | adjoint | STADE A | 2 | 1.626 | 3.626 | 0.45 | - | - | - |
| heat3d_step | 8e6 | adjoint | STADE C | 3 | 0.718 | 11.604 | 0.06 | - | - | - |
| heat3d_step | 8e6 | adjoint | STADE A | 2 | 0.399 | 0.443 | 0.90 | - | - | - |

## 2. Largest kernels

The 6 kernels with the largest device time of each profile run.


**burgers2d_step 16e6, adjoint, STADE C** (2 launches, 2 distinct kernels, capture range, reset kernels per call 2)

| kernel | per call | ms per call | share | avg us |
|---|---:|---:|---:|---:|
| `cuda_kernel_burgers2d_step_b_1_(Int64, A, A, A, C` | 1.0 | 1.6391 | 62% | 1639.1 |
| `cuda_kernel_burgers2d_step_b_2_(Int64, A, A, A, C` | 1.0 | 0.9929 | 38% | 992.9 |

**burgers2d_step 16e6, adjoint, STADE A** (2 launches, 2 distinct kernels, capture range, reset kernels per call 2)

| kernel | per call | ms per call | share | avg us |
|---|---:|---:|---:|---:|
| `cuda_kernel_burgers2d_step_b_1_(Int64, A, A, A, C` | 1.0 | 1.3395 | 82% | 1339.5 |
| `cuda_kernel_burgers2d_step_b_2_(Int64, A, A, A, C` | 1.0 | 0.2861 | 18% | 286.1 |

**heat3d_step 8e6, adjoint, STADE C** (3 launches, 3 distinct kernels, capture range, reset kernels per call 1)

| kernel | per call | ms per call | share | avg us |
|---|---:|---:|---:|---:|
| `cuda_kernel_heat3d_step_b_2_(Int64, Int64, A, A)` | 1.0 | 0.3392 | 47% | 339.2 |
| `cuda_kernel_heat3d_step_b_1_(Int64, Int64, A, A)` | 1.0 | 0.3060 | 43% | 306.0 |
| `cuda_kernel_heat3d_step_b_3_(Int64, Int64, A)` | 1.0 | 0.0731 | 10% | 73.1 |

**heat3d_step 8e6, adjoint, STADE A** (2 launches, 2 distinct kernels, capture range, reset kernels per call 1)

| kernel | per call | ms per call | share | avg us |
|---|---:|---:|---:|---:|
| `cuda_kernel_heat3d_step_b_1_(Int64, Int64, A, A)` | 1.0 | 0.3258 | 82% | 325.8 |
| `cuda_kernel_heat3d_step_b_2_(Int64, Int64, A)` | 1.0 | 0.0729 | 18% | 72.9 |

## 4. Checks

0 failed checks, 0 notes.

