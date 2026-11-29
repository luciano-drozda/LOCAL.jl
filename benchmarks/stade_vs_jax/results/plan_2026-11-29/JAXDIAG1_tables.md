# JAX float32 causes: tables (job 2103370 on krakengpu1.cluster)

GPU: Tesla V100-PCIE-16GB

## 1. Convolutions of the compiled programs (c16_n256 and c64_n64)

Each entry: the number of convolution custom-calls with this cuDNN engine (`algo_id`), the math type and the workspace of the call.

| config | size | program | convolutions | custom-call, dtype, engine, math type, workspace | workspace max (MB) | temp of the program (MB) |
|---|---|---|---:|---|---:|---:|
| J | bench_c16_n256 | primal | 10 | 10x convBiasActivationForward f64 engine 11 DEFAULT_MATH | 0.0 | 25.6 |
| J | bench_c16_n256 | adjoint | 30 | 4x convBackwardFilter f64 engine 0 DEFAULT_MATH<br>6x convBackwardFilter f64 engine 1 DEFAULT_MATH<br>10x convBackwardInput f64 engine 0 DEFAULT_MATH<br>10x convBiasActivationForward f64 engine 11 DEFAULT_MATH | 0.0 | 111.3 |
| J32 | bench_c16_n256 | primal | 10 | 1x convBiasActivationForward f32 engine 11 DEFAULT_MATH<br>9x convBiasActivationForward f32 engine 15 DEFAULT_MATH | 0.4 | 12.8 |
| J32 | bench_c16_n256 | adjoint | 30 | 3x convBackwardFilter f32 engine 17 DEFAULT_MATH<br>7x convBackwardFilter f32 engine 20 DEFAULT_MATH<br>10x convBackwardInput f32 engine 19 DEFAULT_MATH<br>9x convBiasActivationForward f32 engine 15 DEFAULT_MATH<br>1x convBiasActivationForward f32 engine 20 DEFAULT_MATH | 19.3 | 54.9 |
| J | bench_c64_n64 | primal | 10 | 10x convBiasActivationForward f64 engine 11 DEFAULT_MATH | 0.0 | 7.1 |
| J | bench_c64_n64 | adjoint | 30 | 1x convBackwardFilter f64 engine 0 DEFAULT_MATH<br>8x convBackwardFilter f64 engine 1 DEFAULT_MATH<br>1x convBackwardFilter f64 engine 20 DEFAULT_MATH<br>3x convBackwardInput f64 engine 0 DEFAULT_MATH<br>7x convBackwardInput f64 engine 25 DEFAULT_MATH<br>10x convBiasActivationForward f64 engine 11 DEFAULT_MATH | 0.0 | 40.2 |
| J32 | bench_c64_n64 | primal | 10 | 1x convBiasActivationForward f32 engine 11 DEFAULT_MATH<br>9x convBiasActivationForward f32 engine 15 DEFAULT_MATH | 6.6 | 8.9 |
| J32 | bench_c64_n64 | adjoint | 30 | 1x convBackwardFilter f32 engine 0 DEFAULT_MATH<br>9x convBackwardFilter f32 engine 17 DEFAULT_MATH<br>7x convBackwardInput f32 engine 19 DEFAULT_MATH<br>3x convBackwardInput f32 engine 25 DEFAULT_MATH<br>1x convBiasActivationForward f32 engine 11 DEFAULT_MATH<br>9x convBiasActivationForward f32 engine 15 DEFAULT_MATH | 11.8 | 27.9 |

## 2. Device memory at four stages (peak_bytes_in_use, MB)

The peak counts from the start of the process. `compile` is the compile with the default autotuning (XLA searches the convolution algorithms). `autotune off` is XLA_FLAGS=--xla_gpu_autotune_level=0.

| config | autotune | size | program | inputs | after compile | after first call | after 3 calls | temp of the program | arguments + outputs |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| J | on | bench_c128_n32 | adjoint | 83 | 271 | 271 | 271 | 74.7 | 134.9 |
| J | on | bench_c128_n32 | primal | 75 | 271 | 271 | 271 | 18.9 | 67.5 |
| J | on | bench_c16_n256 | adjoint | 126 | 528 | 528 | 528 | 111.3 | 123.5 |
| J | on | bench_c16_n256 | primal | 67 | 484 | 484 | 484 | 25.6 | 61.8 |
| J | on | bench_c32_n128 | adjoint | 67 | 304 | 304 | 304 | 56.8 | 66.8 |
| J | on | bench_c32_n128 | primal | 36 | 284 | 284 | 284 | 13.0 | 33.4 |
| J | on | bench_c64_n64 | adjoint | 47 | 271 | 271 | 271 | 40.2 | 59.4 |
| J | on | bench_c64_n64 | primal | 32 | 271 | 271 | 271 | 7.1 | 29.7 |
| J | off | bench_c16_n256 | adjoint | 126 | 126 | 301 | 301 | 111.3 | 123.5 |
| J | off | bench_c16_n256 | primal | 67 | 67 | 151 | 151 | 25.6 | 61.8 |
| J | off | bench_c64_n64 | adjoint | 47 | 47 | 136 | 136 | 40.2 | 59.4 |
| J | off | bench_c64_n64 | primal | 32 | 32 | 55 | 55 | 7.1 | 29.7 |
| J32 | on | bench_c128_n32 | adjoint | 41 | 1895 | 1895 | 1895 | 47.0 | 67.5 |
| J32 | on | bench_c128_n32 | primal | 37 | 1895 | 1895 | 1895 | 35.7 | 33.7 |
| J32 | on | bench_c16_n256 | adjoint | 62 | 1859 | 1859 | 1859 | 54.9 | 61.8 |
| J32 | on | bench_c16_n256 | primal | 32 | 1840 | 1840 | 1840 | 12.8 | 30.9 |
| J32 | on | bench_c32_n128 | adjoint | 35 | 1840 | 1840 | 1840 | 36.9 | 33.4 |
| J32 | on | bench_c32_n128 | primal | 19 | 1829 | 1829 | 1829 | 6.5 | 16.7 |
| J32 | on | bench_c64_n64 | adjoint | 24 | 1834 | 1834 | 1834 | 27.9 | 29.7 |
| J32 | on | bench_c64_n64 | primal | 17 | 1844 | 1844 | 1844 | 8.9 | 14.8 |
| J32 | off | bench_c16_n256 | adjoint | 62 | 62 | 228 | 228 | 79.0 | 61.8 |
| J32 | off | bench_c16_n256 | primal | 32 | 32 | 75 | 75 | 12.8 | 30.9 |
| J32 | off | bench_c64_n64 | adjoint | 24 | 24 | 638 | 638 | 594.9 | 29.7 |
| J32 | off | bench_c64_n64 | primal | 17 | 17 | 36 | 36 | 8.9 | 14.8 |

## 3. Time of the compiled program (median of 20 calls, host clock, ms)

| size | program | float64 | float64 autotune off | float32 | float32 autotune off | float64 / float32 |
|---|---|---:|---:|---:|---:|---:|
| bench_c16_n256 | primal | 1.89 | 3.71 | 0.81 | 0.81 | 2.34 |
| bench_c16_n256 | adjoint | 11.33 | 47.91 | 2.49 | 3.83 | 4.54 |
| bench_c32_n128 | primal | 1.49 | - | 0.61 | - | 2.43 |
| bench_c32_n128 | adjoint | 8.80 | - | 1.81 | - | 4.86 |
| bench_c64_n64 | primal | 2.09 | 2.18 | 0.72 | 0.72 | 2.92 |
| bench_c64_n64 | adjoint | 7.76 | 9.17 | 1.84 | 2.79 | 4.21 |
| bench_c128_n32 | primal | 3.32 | - | 1.13 | - | 2.94 |
| bench_c128_n32 | adjoint | 7.86 | - | 2.46 | - | 3.20 |

## 4. Convolution kernels of the primal, layer by layer

Time in us. For JAX float32 the time includes the Winograd tile kernel before the convolution kernel. TFLOP/s is nominal: the FLOP count of a direct convolution (UNET2_LAYERS.md) divided by the time. STADE: the kernels of the generated code in launch order, restricted to the convolution kernels (names with `_t`, `_m16_t`, `_m32_t`), the other STADE kernels are not listed.

### bench_c16_n256  (JAX kernels: float64 10, float32 10; STADE kernels: float64 10, float32 10)

| layer | GFLOP | JAX f64 us | f64 TFLOP/s | JAX f32 us | f32 TFLOP/s | JAX f32 kernel | f64 time / f32 time | STADE f32 us | STADE f32 TFLOP/s |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|
| 1 | 0.057 | 53.4 | 1.07 | 27.1 | 2.11 | _5x_cudnn_volta_scudnn_128x32_relu_medium_nn_v1 | 1.97 | 62.7 | 0.91 |
| 2 | 0.302 | 140.1 | 2.16 | 53.6 | 5.63 | _5x_cudnn_volta_scudnn_winograd_128x128_ldg1_ldg4_relu_tile148t_nt_v1 | 2.61 | 188.7 | 1.60 |
| 3 | 0.151 | 46.4 | 3.25 | 16.9 | 8.92 | _5x_cudnn_volta_scudnn_winograd_128x128_ldg1_ldg4_relu_tile148t_nt_v1 | 2.74 | 87.5 | 1.73 |
| 4 | 0.302 | 83.4 | 3.62 | 26.3 | 11.50 | _5x_cudnn_volta_scudnn_winograd_128x128_ldg1_ldg4_relu_tile148t_nt_v1 | 3.18 | 152.7 | 1.98 |
| 5 | 0.151 | 48.3 | 3.13 | 14.9 | 10.10 | _5x_cudnn_volta_scudnn_winograd_128x128_ldg1_ldg4_relu_tile148t_nt_v1 | 3.23 | 96.5 | 1.57 |
| 6 | 0.302 | 88.3 | 3.42 | 22.3 | 13.56 | _5x_cudnn_volta_scudnn_winograd_128x128_ldg1_ldg4_relu_tile148t_nt_v1 | 3.96 | 151.3 | 2.00 |
| 7 | 0.906 | 225.6 | 4.02 | 52.1 | 17.40 | _5x_cudnn_volta_scudnn_winograd_128x128_ldg1_ldg4_relu_tile148t_nt_v1 | 4.33 | 465.0 | 1.95 |
| 8 | 0.302 | 82.2 | 3.67 | 23.8 | 12.67 | _5x_cudnn_volta_scudnn_winograd_128x128_ldg1_ldg4_relu_tile148t_nt_v1 | 3.45 | 151.8 | 1.99 |
| 9 | 0.906 | 395.2 | 2.29 | 92.0 | 9.84 | _5x_cudnn_volta_scudnn_winograd_128x128_ldg1_ldg4_relu_tile148t_nt_v1 | 4.29 | 601.1 | 1.51 |
| 10 | 0.302 | 141.9 | 2.13 | 43.3 | 6.98 | _5x_cudnn_volta_scudnn_winograd_128x128_ldg1_ldg4_relu_tile148t_nt_v1 | 3.28 | 189.8 | 1.59 |
| all | 3.681 | 1304.8 | 2.82 | 372.3 | 9.89 | | 3.50 | 2147.0 | 1.71 |

### bench_c64_n64  (JAX kernels: float64 10, float32 10; STADE kernels: float64 10, float32 10)

| layer | GFLOP | JAX f64 us | f64 TFLOP/s | JAX f32 us | f32 TFLOP/s | JAX f32 kernel | f64 time / f32 time | STADE f32 us | STADE f32 TFLOP/s |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|
| 1 | 0.014 | 10.5 | 1.34 | 10.2 | 1.37 | implicit_convolve_sgemm | 1.03 | 50.2 | 0.28 |
| 2 | 0.302 | 88.5 | 3.41 | 25.0 | 12.08 | _5x_cudnn_volta_scudnn_winograd_128x128_ldg1_ldg4_relu_tile148t_nt_v1 | 3.54 | 153.5 | 1.97 |
| 3 | 0.151 | 82.1 | 1.84 | 23.6 | 6.39 | _5x_cudnn_volta_scudnn_winograd_128x128_ldg1_ldg4_relu_tile148t_nt_v1 | 3.48 | 97.2 | 1.55 |
| 4 | 0.302 | 154.4 | 1.96 | 39.8 | 7.59 | _5x_cudnn_volta_scudnn_winograd_128x128_ldg1_ldg4_relu_tile148t_nt_v1 | 3.88 | 182.3 | 1.66 |
| 5 | 0.151 | 94.0 | 1.61 | 39.7 | 3.80 | _5x_cudnn_volta_scudnn_winograd_128x128_ldg1_ldg4_relu_tile148t_nt_v1 | 2.37 | 125.0 | 1.21 |
| 6 | 0.302 | 222.6 | 1.36 | 74.3 | 4.06 | _5x_cudnn_volta_scudnn_winograd_128x128_ldg1_ldg4_relu_tile148t_nt_v1 | 2.99 | 233.8 | 1.29 |
| 7 | 0.906 | 440.9 | 2.05 | 103.3 | 8.77 | _5x_cudnn_volta_scudnn_winograd_128x128_ldg1_ldg4_relu_tile148t_nt_v1 | 4.27 | 558.5 | 1.62 |
| 8 | 0.302 | 153.7 | 1.96 | 39.7 | 7.60 | _5x_cudnn_volta_scudnn_winograd_128x128_ldg1_ldg4_relu_tile148t_nt_v1 | 3.87 | 181.0 | 1.67 |
| 9 | 0.906 | 247.5 | 3.66 | 56.2 | 16.12 | _5x_cudnn_volta_scudnn_winograd_128x128_ldg1_ldg4_relu_tile148t_nt_v1 | 4.40 | 458.7 | 1.98 |
| 10 | 0.302 | 88.6 | 3.41 | 24.2 | 12.47 | _5x_cudnn_volta_scudnn_winograd_128x128_ldg1_ldg4_relu_tile148t_nt_v1 | 3.66 | 150.7 | 2.00 |
| all | 3.638 | 1582.9 | 2.30 | 436.1 | 8.34 | | 3.63 | 2191.1 | 1.66 |

## 5. Kernels of the JAX adjoint, grouped by name (middle call of 3, us)

### J bench_c16_n256: 10971 us in 69 kernels

| kernel | launches | time us | share |
|---|---:|---:|---:|
| cudnn::cnn::dgrad2d_grouped_direct_kernel | 10 | 4445 | 41 % |
| cudnn::cnn::wgrad_alg1_engine | 6 | 2468 | 22 % |
| cudnn::cnn::wgrad2d_grouped_direct_kernel | 4 | 1797 | 16 % |
| implicit_convolve_dgemm | 10 | 1304 | 12 % |
| input_reduce_select_fusion | 9 | 284 | 3 % |
| input_concatenate_fusion | 10 | 206 | 2 % |
| loop_broadcast_fusion | 5 | 189 | 2 % |
| volta_dgemm_64x64_tn | 1 | 92 | 1 % |

### J32 bench_c16_n256: 2182 us in 98 kernels

| kernel | launches | time us | share |
|---|---:|---:|---:|
| wgrad_alg0_engine | 7 | 688 | 32 % |
| _5x_cudnn_volta_scudnn_winograd_128x128_ldg1_ldg4_relu_tile148t_nt_v1 | 18 | 686 | 31 % |
| volta_sgemm_128x32_nt | 4 | 150 | 7 % |
| input_reduce_select_fusion | 9 | 148 | 7 % |
| input_concatenate_fusion | 10 | 141 | 6 % |
| cudnn::winograd::generateWinogradTilesKernel | 18 | 58 | 3 % |
| cudnn::detail::dgrad_engine | 1 | 52 | 2 % |
| cudnn::winograd_nonfused::winogradWgradData4x4 | 3 | 45 | 2 % |

### J bench_c64_n64: 7395 us in 71 kernels

| kernel | launches | time us | share |
|---|---:|---:|---:|
| cudnn::detail::dgrad_engine | 7 | 2271 | 31 % |
| cudnn::cnn::dgrad2d_grouped_direct_kernel | 3 | 1950 | 26 % |
| implicit_convolve_dgemm | 10 | 1597 | 22 % |
| cudnn::cnn::wgrad_alg1_engine | 8 | 1112 | 15 % |
| input_reduce_select_fusion | 9 | 103 | 1 % |
| input_concatenate_fusion | 10 | 65 | 1 % |
| loop_add_fusion | 3 | 56 | 1 % |
| cudnn::cnn::wgrad_alg0_engine | 1 | 54 | 1 % |

### J32 bench_c64_n64: 1517 us in 113 kernels

| kernel | launches | time us | share |
|---|---:|---:|---:|
| _5x_cudnn_volta_scudnn_winograd_128x128_ldg1_ldg4_relu_tile148t_nt_v1 | 15 | 657 | 43 % |
| volta_sgemm_64x64_nt | 6 | 162 | 11 % |
| cudnn::detail::dgrad_engine | 4 | 154 | 10 % |
| cudnn::winograd_nonfused::winogradWgradOutput4x4 | 10 | 73 | 5 % |
| cudnn::winograd_nonfused::winogradWgradData4x4 | 10 | 69 | 5 % |
| input_reduce_select_fusion | 9 | 64 | 4 % |
| volta_sgemm_128x32_nt | 4 | 61 | 4 % |
| cudnn::winograd::generateWinogradTilesKernel | 15 | 60 | 4 % |


## 6. STADE memory against the JAX program (autotune off)

STADE exact (arrays alive in the pool plus bytes one call allocates, from the Float32 job) against two JAX readings of this job: the peak of the process with the default autotuning, and the peak after three calls with autotune off. With autotune off JAX may pick other algorithms (see section 3: the adjoint in float64 is 4 times slower), so the second reading is the memory of another program.

| precision | size | program | STADE exact (MB) | JAX peak, autotune on (MB) | gap | JAX peak, autotune off (MB) | gap |
|---|---|---|---:|---:|---:|---:|---:|
| Float64 | bench_c16_n256 | primal | 61.8 | 484 | 0.127 | 151 | 0.408 |
| Float64 | bench_c16_n256 | adjoint | 232.6 | 528 | 0.440 | 301 | 0.773 |
| Float64 | bench_c64_n64 | primal | 29.7 | 271 | 0.110 | 55 | 0.538 |
| Float64 | bench_c64_n64 | adjoint | 86.6 | 271 | 0.320 | 136 | 0.635 |
| Float32 | bench_c16_n256 | primal | 30.9 | 1840 | 0.017 | 75 | 0.414 |
| Float32 | bench_c16_n256 | adjoint | 116.3 | 1859 | 0.063 | 228 | 0.510 |
| Float32 | bench_c64_n64 | primal | 14.8 | 1844 | 0.008 | 36 | 0.416 |
| Float32 | bench_c64_n64 | adjoint | 43.3 | 1834 | 0.024 | 638 | 0.068 |
