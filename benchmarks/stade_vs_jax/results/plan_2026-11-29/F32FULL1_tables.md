# unet2 Float32: report

Job 2103345 on krakengpu1.cluster, 1762.7 s.

## 1. Checks

STADE: error against the CPU (Float64, same rounded inputs). The error is max |a - b| / max(|a|, |b|, 1) over the outputs (primal) and over the gradients.

| config | precision | size | primal error | gradient error | changed elements | nonzero gradient elements | audit Float64 words | audit Float64 literals | error text |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| A | Float64 | tiny | 2.09e-16 | 3.11e-15 | 731 | 998 | -1 | -1 |  |
| A | Float64 | bench_c16_n256 | - | - | 3889883 | 232732 | -1 | -1 |  |
| A | Float64 | bench_c32_n128 | - | - | 1740087 | 170239 | -1 | -1 |  |
| A | Float64 | bench_c64_n64 | - | - | 947467 | 552075 | -1 | -1 |  |
| A | Float64 | bench_c128_n32 | - | - | 468252 | 2027480 | -1 | -1 |  |
| C | Float64 | tiny | 2.09e-16 | 3.11e-15 | 731 | 998 | -1 | -1 |  |
| C | Float64 | bench_c16_n256 | - | - | 3889883 | 232732 | -1 | -1 |  |
| C | Float64 | bench_c32_n128 | - | - | 1740087 | 170239 | -1 | -1 |  |
| C | Float64 | bench_c64_n64 | - | - | 947467 | 552075 | -1 | -1 |  |
| C | Float64 | bench_c128_n32 | - | - | 468252 | 2027480 | -1 | -1 |  |
| S | Float32 | tiny | 9.94e-08 | 2.10e-06 | 731 | 998 | 0 | 0 |  |
| S | Float32 | bench_c16_n256 | - | - | 3889883 | 232732 | 0 | 0 |  |
| S | Float32 | bench_c32_n128 | - | - | 1740086 | 170239 | 0 | 0 |  |
| S | Float32 | bench_c64_n64 | - | - | 947467 | 552075 | 0 | 0 |  |
| S | Float32 | bench_c128_n32 | - | - | 468252 | 2027480 | 0 | 0 |  |
| T | Float32 | tiny | 9.94e-08 | 1.63e-06 | 731 | 998 | 0 | 0 |  |
| T | Float32 | bench_c16_n256 | - | - | 3889883 | 232732 | 0 | 0 |  |
| T | Float32 | bench_c32_n128 | - | - | 1740086 | 170239 | 0 | 0 |  |
| T | Float32 | bench_c64_n64 | - | - | 947467 | 552075 | 0 | 0 |  |
| T | Float32 | bench_c128_n32 | - | - | 468252 | 2027480 | 0 | 0 |  |

JAX: norms of the outputs and of the gradients. The Float32 run and the Float64 run use the same inputs. The column is the largest relative difference of the norms.

| size | dtype Float32 (x64, matmul precision) | largest difference of output norms | largest difference of gradient norms | gradient norms finite |
|---|---|---:|---:|---|
| bench_c128_n32 | float32 (x64 False, None) | 2.22e-08 | 1.96e-08 | True |
| bench_c16_n256 | float32 (x64 False, None) | 2.25e-08 | 2.54e-08 | True |
| bench_c32_n128 | float32 (x64 False, None) | 1.84e-08 | 9.69e-09 | True |
| bench_c64_n64 | float32 (x64 False, None) | 2.51e-08 | 9.47e-09 | True |

## 2. Time (host clock of one call with a device synchronization, median, ms)

The gap is STADE time divided by JAX time of the same precision. Below 1: STADE is faster.

| size | STADE config | precision | STADE primal | JAX primal | gap primal | STADE adjoint | JAX adjoint | gap adjoint | gap primal (event timer) | gap adjoint (event timer) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| bench_c16_n256 | C | Float64 | 1.992 | 1.887 | 1.056 | 12.752 | 11.361 | 1.122 | 0.999 | 1.112 |
| bench_c32_n128 | C | Float64 | 1.698 | 1.476 | 1.151 | 7.454 | 8.824 | 0.845 | 1.077 | 0.832 |
| bench_c64_n64 | C | Float64 | 1.767 | 1.922 | 0.919 | 5.991 | 7.720 | 0.776 | 0.861 | 0.762 |
| bench_c128_n32 | C | Float64 | 2.429 | 3.195 | 0.760 | 6.419 | 7.828 | 0.820 | 0.726 | 0.806 |
| bench_c16_n256 | A | Float64 | 1.994 | 1.887 | 1.057 | 12.730 | 11.361 | 1.120 | 0.998 | 1.111 |
| bench_c32_n128 | A | Float64 | 1.704 | 1.476 | 1.155 | 7.441 | 8.824 | 0.843 | 1.078 | 0.830 |
| bench_c64_n64 | A | Float64 | 1.764 | 1.922 | 0.918 | 5.966 | 7.720 | 0.773 | 0.861 | 0.758 |
| bench_c128_n32 | A | Float64 | 2.427 | 3.195 | 0.760 | 6.403 | 7.828 | 0.818 | 0.725 | 0.803 |
| bench_c16_n256 | S | Float32 | 2.175 | 0.770 | 2.824 | 10.528 | 2.495 | 4.219 | 2.650 | 4.172 |
| bench_c32_n128 | S | Float32 | 1.945 | 0.674 | 2.887 | 6.394 | 1.954 | 3.273 | 2.722 | 3.217 |
| bench_c64_n64 | S | Float32 | 2.145 | 0.713 | 3.007 | 5.398 | 1.843 | 2.929 | 2.851 | 2.868 |
| bench_c128_n32 | S | Float32 | 2.682 | 1.157 | 2.319 | 5.781 | 2.461 | 2.349 | 2.224 | 2.303 |
| bench_c16_n256 | T | Float32 | 2.137 | 0.770 | 2.774 | 10.516 | 2.495 | 4.214 | 2.632 | 4.170 |
| bench_c32_n128 | T | Float32 | 2.103 | 0.674 | 3.121 | 6.389 | 1.954 | 3.270 | 2.958 | 3.211 |
| bench_c64_n64 | T | Float32 | 2.144 | 0.713 | 3.005 | 5.400 | 1.843 | 2.931 | 2.849 | 2.871 |
| bench_c128_n32 | T | Float32 | 2.690 | 1.157 | 2.326 | 5.772 | 2.461 | 2.345 | 2.230 | 2.299 |

## 3. Memory (MB)

Exact: STADE arrays alive in the pool plus bytes one call allocates, JAX `peak_bytes_in_use`. Driver: device memory in use above the baseline. The gap is STADE divided by JAX. Below 1: STADE uses less.

| size | phase | STADE config | precision | STADE exact | JAX exact | gap exact | STADE driver | JAX driver | gap driver | STADE stacks |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| bench_c16_n256 | primal | C | Float64 | 61.8 | 484.5 | 0.127 | 67.1 | 547.4 | 0.123 | - |
| bench_c32_n128 | primal | C | Float64 | 33.4 | 283.5 | 0.118 | 33.6 | 547.4 | 0.061 | - |
| bench_c64_n64 | primal | C | Float64 | 29.7 | 270.5 | 0.110 | 33.6 | 283.1 | 0.119 | - |
| bench_c128_n32 | primal | C | Float64 | 67.5 | 270.5 | 0.249 | 102.8 | 283.1 | 0.363 | - |
| bench_c16_n256 | primal | S | Float32 | 30.9 | 1839.7 | 0.017 | 33.6 | 3768.6 | 0.009 | - |
| bench_c32_n128 | primal | S | Float32 | 16.7 | 1829.4 | 0.009 | 33.6 | 3500.1 | 0.010 | - |
| bench_c64_n64 | primal | S | Float32 | 14.8 | 1843.9 | 0.008 | 35.7 | 3521.1 | 0.010 | - |
| bench_c128_n32 | primal | S | Float32 | 33.7 | 1894.9 | 0.018 | 67.1 | 3504.3 | 0.019 | - |
| bench_c16_n256 | adjoint | C | Float64 | 232.6 | 528.5 | 0.440 | 201.3 | 547.4 | 0.368 | 54.5 |
| bench_c32_n128 | adjoint | C | Float64 | 121.3 | 304.1 | 0.399 | 100.7 | 547.4 | 0.184 | 27.3 |
| bench_c64_n64 | adjoint | C | Float64 | 86.6 | 270.5 | 0.320 | 102.8 | 283.1 | 0.363 | 13.6 |
| bench_c128_n32 | adjoint | C | Float64 | 147.5 | 270.5 | 0.545 | 167.8 | 551.6 | 0.304 | 6.8 |
| bench_c16_n256 | adjoint | A | Float64 | 232.6 | 528.5 | 0.440 | 201.3 | 547.4 | 0.368 | 54.5 |
| bench_c32_n128 | adjoint | A | Float64 | 121.3 | 304.1 | 0.399 | 100.7 | 547.4 | 0.184 | 27.3 |
| bench_c64_n64 | adjoint | A | Float64 | 86.6 | 270.5 | 0.320 | 102.8 | 283.1 | 0.363 | 13.6 |
| bench_c128_n32 | adjoint | A | Float64 | 147.5 | 270.5 | 0.545 | 167.8 | 551.6 | 0.304 | 6.8 |
| bench_c16_n256 | adjoint | S | Float32 | 116.3 | 1858.6 | 0.063 | 100.7 | 3500.1 | 0.029 | 27.3 |
| bench_c32_n128 | adjoint | S | Float32 | 60.7 | 1839.7 | 0.033 | 67.1 | 2965.4 | 0.023 | 13.6 |
| bench_c64_n64 | adjoint | S | Float32 | 43.3 | 1834.5 | 0.024 | 69.2 | 2967.5 | 0.023 | 6.8 |
| bench_c128_n32 | adjoint | S | Float32 | 73.8 | 1894.9 | 0.039 | 100.7 | 4041.2 | 0.025 | 3.4 |
| bench_c16_n256 | adjoint | T | Float32 | 116.3 | 1858.6 | 0.063 | 100.7 | 3500.1 | 0.029 | 27.3 |
| bench_c32_n128 | adjoint | T | Float32 | 60.7 | 1839.7 | 0.033 | 67.1 | 2965.4 | 0.023 | 13.6 |
| bench_c64_n64 | adjoint | T | Float32 | 43.3 | 1834.5 | 0.024 | 69.2 | 2967.5 | 0.023 | 6.8 |
| bench_c128_n32 | adjoint | T | Float32 | 73.8 | 1894.9 | 0.039 | 100.7 | 4041.2 | 0.025 | 3.4 |
