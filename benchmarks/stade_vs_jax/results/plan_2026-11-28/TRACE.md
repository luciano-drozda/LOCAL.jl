# Launch traces (nsys cuda_gpu_trace)

Middle call of 3. Times in ms per call unless marked. span and idle use the kernel rows only (the memory copies of the reset are left out). idle = span - sum of kernel durations.

## Summary

| run | launches | kernel sum (ms) | span (ms) | idle (ms) | idle % of span | families (count: ms) |
|---|---:|---:|---:|---:|---:|---|
| stade C transformer_block bench_d1024_T1024 prof_adjoint | 44 | 24.152 | 24.320 | 0.168 | 0.7 | gemm 13: 16.454, twin_64 8: 4.868, plain 20: 2.626, fill 3: 0.204 |
| stade A transformer_block bench_d1024_T1024 prof_adjoint | 42 | 22.629 | 22.811 | 0.182 | 0.8 | gemm 12: 14.982, twin_64 8: 4.859, plain 19: 2.585, fill 3: 0.204 |
| stade C unet2 bench_c16_n256 prof_primal | 13 | 2.604 | 2.616 | 0.012 | 0.5 | twin_small 8: 2.253, twin_64 2: 0.304, plain 3: 0.046 |
| stade C unet2 bench_c16_n256 prof_adjoint | 50 | 14.462 | 14.516 | 0.055 | 0.4 | twin_64 22: 7.819, plain 20: 4.376, twin_small 8: 2.266 |
| stade C unet2 bench_c32_n128 prof_primal | 13 | 2.302 | 2.314 | 0.012 | 0.5 | twin_small 6: 1.241, twin_64 4: 1.037, plain 3: 0.023 |
| stade C unet2 bench_c64_n64 prof_primal | 13 | 2.535 | 2.547 | 0.012 | 0.5 | twin_small 6: 1.532, twin_64 4: 0.982, plain 3: 0.021 |
| stade C unet2 bench_c128_n32 prof_primal | 13 | 3.308 | 3.321 | 0.012 | 0.4 | twin_small 8: 2.576, plain 5: 0.732 |
| jax J transformer_block bench_d1024_T1024 prof_adjoint | 59 | 18.062 | 18.604 | 0.543 | 2.9 | gemm 18: 15.631, other 41: 2.431 |
| jax J unet2 bench_c16_n256 prof_primal | 26 | 1.659 | 1.781 | 0.122 | 6.9 | conv 10: 1.411, other 15: 0.229, gemm 1: 0.018 |
| jax J unet2 bench_c16_n256 prof_adjoint | 69 | 10.964 | 11.173 | 0.209 | 1.9 | conv 30: 10.002, other 36: 0.808, gemm 3: 0.153 |
| jax J unet2 bench_c32_n128 prof_primal | 26 | 1.236 | 1.361 | 0.125 | 9.2 | conv 10: 1.120, other 15: 0.110, gemm 1: 0.006 |
| jax J unet2 bench_c64_n64 prof_primal | 26 | 1.654 | 1.816 | 0.162 | 8.9 | conv 10: 1.583, other 15: 0.066, gemm 1: 0.005 |
| jax J unet2 bench_c128_n32 prof_primal | 26 | 2.704 | 2.977 | 0.274 | 9.2 | conv 10: 2.649, other 15: 0.050, gemm 1: 0.005 |

## stade C transformer_block bench_d1024_T1024 prof_adjoint

| # | start (us) | dur (us) | family | grid | block | product | TFLOP/s | kernel |
|---:|---:|---:|---|---|---|---|---:|---|
| 0 | 0.0 | 29.7 | plain | 64x1x1 | 32x16x1 |  |  | k:transformer_block_b_1_s_ |
| 1 | 30.6 | 21.0 | plain | 4096x1x1 | 256x1x1 |  |  | k:transformer_block_b_2_ |
| 2 | 94.8 | 1299.9 | gemm | 24x16x1 | 128x1x1 | F1 qkv | 4.95 | volta_dgemm_128x64_nn |
| 3 | 1395.6 | 67.2 | plain | 12288x1x1 | 256x1x1 |  |  | k:transformer_block_b_3_fa_ |
| 4 | 1463.8 | 644.8 | twin_64 | 16x16x16 | 16x16x1 | F2 scores | 3.33 | k:transformer_block_b_4_t_ |
| 5 | 2109.6 | 165.9 | plain | 1024x1x1 | 32x16x1 |  |  | k:transformer_block_b_5_s_ |
| 6 | 2276.4 | 728.1 | twin_64 | 1x16x16 | 16x16x1 | F3 att | 2.95 | k:transformer_block_b_6_t_ |
| 7 | 3015.0 | 459.6 | gemm | 8x16x3 | 128x1x1 | F4 wo | 4.68 | volta_dgemm_128x64_nn |
| 8 | 3475.5 | 34.8 | plain | 4096x1x1 | 256x1x1 |  |  | k:transformer_block_b_7_fa_ |
| 9 | 3511.1 | 20.2 | plain | 64x1x1 | 32x16x1 |  |  | k:transformer_block_b_8_s_ |
| 10 | 3532.2 | 21.5 | plain | 4096x1x1 | 256x1x1 |  |  | k:transformer_block_b_9_ |
| 11 | 3560.3 | 1716.9 | gemm | 32x16x1 | 128x1x1 | F5 s=w1.xn2 | 5.00 | volta_dgemm_128x64_nn |
| 12 | 5278.0 | 89.5 | plain | 16384x1x1 | 256x1x1 |  |  | k:transformer_block_b_10_fa_ |
| 13 | 5376.6 | 1406.5 | gemm | 8x16x5 | 128x1x1 | F6 w2 | 6.11 | volta_dgemm_128x64_nn |
| 14 | 6784.0 | 34.0 | plain | 4096x1x1 | 256x1x1 |  |  | k:transformer_block_b_11_fa_ |
| 15 | 6818.8 | 89.7 | plain | 4096x1x1 | 256x1x1 |  |  | k:transformer_block_b_12_a_ |
| 16 | 6914.7 | 1752.6 | gemm | 32x16x1 | 128x1x1 | A1 w2 dhmid | 4.90 | volta_dgemm_128x64_tn |
| 17 | 8676.9 | 1576.2 | gemm | 8x64x2 | 128x1x1 | A2 w2 dw2 | 5.45 | volta_dgemm_128x64_nt |
| 18 | 10254.1 | 39.8 | fill | 4096x1x1 | 1024x1x1 |  |  | gpu_fill_kernel_ |
| 19 | 10299.8 | 1738.9 | gemm | 32x16x1 | 128x1x1 | A3 s AGAIN | 4.94 | volta_dgemm_128x64_nn |
| 20 | 12039.5 | 377.5 | plain | 16384x1x1 | 256x1x1 |  |  | k:transformer_block_b_13_a_ |
| 21 | 12426.0 | 1424.0 | gemm | 8x16x5 | 128x1x1 | A4 w1 dxn2 | 6.03 | volta_dgemm_128x64_tn |
| 22 | 13856.4 | 1731.4 | gemm | 32x16x1 | 128x1x1 | A5 w1 dw1 | 4.96 | volta_dgemm_128x64_nt |
| 23 | 15588.7 | 112.4 | plain | 4096x1x1 | 256x1x1 |  |  | k:transformer_block_b_14_ |
| 24 | 15702.1 | 57.0 | plain | 128x1x1 | 32x8x1 |  |  | k:transformer_block_b_15_s8_ |
| 25 | 15760.0 | 79.4 | plain | 4096x1x1 | 256x1x1 |  |  | k:transformer_block_b_16_a_ |
| 26 | 15847.5 | 476.7 | gemm | 8x16x3 | 128x1x1 | A6 wo datt | 4.51 | volta_dgemm_128x64_tn |
| 27 | 16332.4 | 463.8 | gemm | 8x16x3 | 128x1x1 | A7 wo dwo | 4.64 | volta_dgemm_128x64_nt |
| 28 | 16797.1 | 11.7 | fill | 1024x1x1 | 1024x1x1 |  |  | gpu_fill_kernel_ |
| 29 | 16809.8 | 681.6 | twin_64 | 1x16x16 | 16x16x1 | A8 att-type AGAIN | 3.15 | k:transformer_block_b_17_f_t_ |
| 30 | 17492.4 | 80.0 | plain | 4096x1x1 | 256x1x1 |  |  | k:transformer_block_b_17_a_ |
| 31 | 17573.4 | 539.3 | twin_64 | 16x16x16 | 16x16x1 | A9 17_t1 | 3.99 | k:transformer_block_b_17_t1_ |
| 32 | 18113.7 | 586.9 | twin_64 | 16x1x16 | 16x16x1 | A10 17_t2 | 3.66 | k:transformer_block_b_17_t2_ |
| 33 | 18703.3 | 335.7 | plain | 1024x1x1 | 32x16x1 |  |  | k:transformer_block_b_18_s_ |
| 34 | 19039.8 | 152.0 | fill | 16384x1x1 | 1024x1x1 |  |  | gpu_fill_kernel_ |
| 35 | 19192.7 | 561.6 | twin_64 | 16x16x16 | 16x16x1 | A11 scores-type AGAIN | 3.83 | k:transformer_block_b_19_f_t_ |
| 36 | 19755.3 | 652.0 | plain | 65536x1x1 | 256x1x1 |  |  | k:transformer_block_b_19_a_ |
| 37 | 20408.4 | 553.6 | twin_64 | 1x16x16 | 16x16x1 | A12 19_t1 | 3.88 | k:transformer_block_b_19_t1_ |
| 38 | 20963.0 | 572.4 | twin_64 | 1x16x16 | 16x16x1 | A13 19_t2 | 3.76 | k:transformer_block_b_19_t2_ |
| 39 | 21537.2 | 187.2 | plain | 12288x1x1 | 256x1x1 |  |  | k:transformer_block_b_20_a_ |
| 40 | 21732.7 | 1093.3 | gemm | 8x16x5 | 128x1x1 | A14 qkv dxn1 | 5.89 | volta_dgemm_128x64_tn |
| 41 | 22831.6 | 1314.6 | gemm | 24x16x1 | 128x1x1 | A15 qkv dwqkv | 4.90 | volta_dgemm_128x64_nt |
| 42 | 24147.1 | 116.8 | plain | 4096x1x1 | 256x1x1 |  |  | k:transformer_block_b_21_ |
| 43 | 24264.9 | 54.7 | plain | 128x1x1 | 32x8x1 |  |  | k:transformer_block_b_22_s8_ |

## stade A transformer_block bench_d1024_T1024 prof_adjoint

| # | start (us) | dur (us) | family | grid | block | product | TFLOP/s | kernel |
|---:|---:|---:|---|---|---|---|---:|---|
| 0 | 0.0 | 29.7 | plain | 64x1x1 | 32x16x1 |  |  | k:transformer_block_b_1_s_ |
| 1 | 30.6 | 21.2 | plain | 4096x1x1 | 256x1x1 |  |  | k:transformer_block_b_2_ |
| 2 | 119.3 | 1297.2 | gemm | 24x16x1 | 128x1x1 | F1 qkv | 4.96 | volta_dgemm_128x64_nn |
| 3 | 1417.4 | 66.1 | plain | 12288x1x1 | 256x1x1 |  |  | k:transformer_block_b_3_fa_ |
| 4 | 1484.6 | 644.8 | twin_64 | 16x16x16 | 16x16x1 | F2 scores | 3.33 | k:transformer_block_b_4_t_ |
| 5 | 2130.4 | 165.2 | plain | 1024x1x1 | 32x16x1 |  |  | k:transformer_block_b_5_s_ |
| 6 | 2296.6 | 725.7 | twin_64 | 1x16x16 | 16x16x1 | F3 att | 2.96 | k:transformer_block_b_6_t_ |
| 7 | 3031.9 | 391.6 | gemm | 8x16x3 | 128x1x1 | F4 wo | 5.49 | volta_dgemm_128x64_nn |
| 8 | 3424.4 | 35.0 | plain | 4096x1x1 | 256x1x1 |  |  | k:transformer_block_b_7_fa_ |
| 9 | 3460.3 | 20.3 | plain | 64x1x1 | 32x16x1 |  |  | k:transformer_block_b_8_s_ |
| 10 | 3481.5 | 21.6 | plain | 4096x1x1 | 256x1x1 |  |  | k:transformer_block_b_9_ |
| 11 | 3509.9 | 1718.2 | gemm | 32x16x1 | 128x1x1 | F5 s=w1.xn2 | 5.00 | volta_dgemm_128x64_nn |
| 12 | 5229.3 | 90.0 | plain | 16384x1x1 | 256x1x1 |  |  | k:transformer_block_b_10_fa_ |
| 13 | 5320.1 | 87.4 | plain | 4096x1x1 | 256x1x1 |  |  | k:transformer_block_b_12_a_ |
| 14 | 5413.3 | 1753.3 | gemm | 32x16x1 | 128x1x1 | A1 w2 dhmid | 4.90 | volta_dgemm_128x64_tn |
| 15 | 7175.5 | 1580.0 | gemm | 8x64x2 | 128x1x1 | A2 w2 dw2 | 5.44 | volta_dgemm_128x64_nt |
| 16 | 8756.5 | 39.7 | fill | 4096x1x1 | 1024x1x1 |  |  | gpu_fill_kernel_ |
| 17 | 8802.3 | 1746.3 | gemm | 32x16x1 | 128x1x1 | A3 s AGAIN | 4.92 | volta_dgemm_128x64_nn |
| 18 | 10549.6 | 380.6 | plain | 16384x1x1 | 256x1x1 |  |  | k:transformer_block_b_13_a_ |
| 19 | 10939.0 | 1417.5 | gemm | 8x16x5 | 128x1x1 | A4 w1 dxn2 | 6.06 | volta_dgemm_128x64_tn |
| 20 | 12363.1 | 1736.3 | gemm | 32x16x1 | 128x1x1 | A5 w1 dw1 | 4.95 | volta_dgemm_128x64_nt |
| 21 | 14100.3 | 113.0 | plain | 4096x1x1 | 256x1x1 |  |  | k:transformer_block_b_14_ |
| 22 | 14214.3 | 56.4 | plain | 128x1x1 | 32x8x1 |  |  | k:transformer_block_b_15_s8_ |
| 23 | 14271.7 | 78.8 | plain | 4096x1x1 | 256x1x1 |  |  | k:transformer_block_b_16_a_ |
| 24 | 14358.6 | 474.7 | gemm | 8x16x3 | 128x1x1 | A6 wo datt | 4.53 | volta_dgemm_128x64_tn |
| 25 | 14841.7 | 459.4 | gemm | 8x16x3 | 128x1x1 | A7 wo dwo | 4.68 | volta_dgemm_128x64_nt |
| 26 | 15302.2 | 11.7 | fill | 1024x1x1 | 1024x1x1 |  |  | gpu_fill_kernel_ |
| 27 | 15314.9 | 677.7 | twin_64 | 1x16x16 | 16x16x1 | A8 att-type AGAIN | 3.17 | k:transformer_block_b_17_f_t_ |
| 28 | 15993.8 | 78.9 | plain | 4096x1x1 | 256x1x1 |  |  | k:transformer_block_b_17_a_ |
| 29 | 16073.5 | 538.7 | twin_64 | 16x16x16 | 16x16x1 | A9 17_t1 | 3.99 | k:transformer_block_b_17_t1_ |
| 30 | 16613.3 | 585.0 | twin_64 | 16x1x16 | 16x16x1 | A10 17_t2 | 3.67 | k:transformer_block_b_17_t2_ |
| 31 | 17201.0 | 334.1 | plain | 1024x1x1 | 32x16x1 |  |  | k:transformer_block_b_18_s_ |
| 32 | 17535.9 | 152.1 | fill | 16384x1x1 | 1024x1x1 |  |  | gpu_fill_kernel_ |
| 33 | 17688.9 | 559.5 | twin_64 | 16x16x16 | 16x16x1 | A11 scores-type AGAIN | 3.84 | k:transformer_block_b_19_f_t_ |
| 34 | 18249.5 | 651.7 | plain | 65536x1x1 | 256x1x1 |  |  | k:transformer_block_b_19_a_ |
| 35 | 18902.2 | 553.7 | twin_64 | 1x16x16 | 16x16x1 | A12 19_t1 | 3.88 | k:transformer_block_b_19_t1_ |
| 36 | 19456.9 | 573.8 | twin_64 | 1x16x16 | 16x16x1 | A13 19_t2 | 3.75 | k:transformer_block_b_19_t2_ |
| 37 | 20032.8 | 188.0 | plain | 12288x1x1 | 256x1x1 |  |  | k:transformer_block_b_20_a_ |
| 38 | 20229.0 | 1093.5 | gemm | 8x16x5 | 128x1x1 | A14 qkv dxn1 | 5.89 | volta_dgemm_128x64_tn |
| 39 | 21328.2 | 1313.7 | gemm | 24x16x1 | 128x1x1 | A15 qkv dwqkv | 4.90 | volta_dgemm_128x64_nt |
| 40 | 22643.0 | 112.9 | plain | 4096x1x1 | 256x1x1 |  |  | k:transformer_block_b_21_ |
| 41 | 22756.7 | 54.4 | plain | 128x1x1 | 32x8x1 |  |  | k:transformer_block_b_22_s8_ |

## stade C unet2 bench_c16_n256 prof_primal

| # | start (us) | dur (us) | family | grid | block | product | TFLOP/s | kernel |
|---:|---:|---:|---|---|---|---|---:|---|
| 0 | 0.0 | 70.5 | twin_small | 1024x1x1 | 16x16x1 |  |  | k:unet2_1_m16_t_ |
| 1 | 71.4 | 216.9 | twin_small | 1024x1x1 | 16x16x1 |  |  | k:unet2_2_m16_t_ |
| 2 | 289.4 | 15.9 | plain | 1024x1x1 | 256x1x1 |  |  | k:unet2_3_ |
| 3 | 306.2 | 104.7 | twin_small | 256x1x1 | 16x16x1 |  |  | k:unet2_4_m32_t_ |
| 4 | 411.9 | 178.6 | twin_small | 256x1x1 | 16x16x1 |  |  | k:unet2_5_m32_t_ |
| 5 | 591.4 | 6.8 | plain | 512x1x1 | 256x1x1 |  |  | k:unet2_6_ |
| 6 | 599.2 | 117.3 | twin_64 | 64x1x1 | 16x16x1 |  |  | k:unet2_7_t_ |
| 7 | 718.0 | 187.0 | twin_64 | 64x1x1 | 16x16x1 |  |  | k:unet2_8_t_ |
| 8 | 906.2 | 530.6 | twin_small | 256x1x1 | 16x16x1 |  |  | k:unet2_9_m32_t_ |
| 9 | 1437.7 | 178.4 | twin_small | 256x1x1 | 16x16x1 |  |  | k:unet2_10_m32_t_ |
| 10 | 1617.0 | 753.0 | twin_small | 1024x1x1 | 16x16x1 |  |  | k:unet2_11_m16_t_ |
| 11 | 2371.1 | 220.3 | twin_small | 1024x1x1 | 16x16x1 |  |  | k:unet2_12_m16_t_ |
| 12 | 2592.2 | 23.6 | plain | 768x1x1 | 256x1x1 |  |  | k:unet2_13_ |

## stade C unet2 bench_c16_n256 prof_adjoint

| # | start (us) | dur (us) | family | grid | block | product | TFLOP/s | kernel |
|---:|---:|---:|---|---|---|---|---:|---|
| 0 | 0.0 | 71.3 | twin_small | 1024x1x1 | 16x16x1 |  |  | k:unet2_b_1_m16_t_ |
| 1 | 72.3 | 219.9 | twin_small | 1024x1x1 | 16x16x1 |  |  | k:unet2_b_2_m16_t_ |
| 2 | 293.2 | 17.6 | plain | 1024x1x1 | 256x1x1 |  |  | k:unet2_b_3_ |
| 3 | 311.6 | 106.0 | twin_small | 256x1x1 | 16x16x1 |  |  | k:unet2_b_4_m32_t_ |
| 4 | 418.5 | 180.2 | twin_small | 256x1x1 | 16x16x1 |  |  | k:unet2_b_5_m32_t_ |
| 5 | 599.6 | 9.4 | plain | 512x1x1 | 256x1x1 |  |  | k:unet2_b_6_ |
| 6 | 609.8 | 119.3 | twin_64 | 64x1x1 | 16x16x1 |  |  | k:unet2_b_7_t_ |
| 7 | 730.1 | 190.8 | twin_64 | 64x1x1 | 16x16x1 |  |  | k:unet2_b_8_t_ |
| 8 | 922.2 | 532.1 | twin_small | 256x1x1 | 16x16x1 |  |  | k:unet2_b_9_m32_t_ |
| 9 | 1455.2 | 180.5 | twin_small | 256x1x1 | 16x16x1 |  |  | k:unet2_b_10_m32_t_ |
| 10 | 1636.7 | 755.6 | twin_small | 1024x1x1 | 16x16x1 |  |  | k:unet2_b_11_m16_t_ |
| 11 | 2393.1 | 220.9 | twin_small | 1024x1x1 | 16x16x1 |  |  | k:unet2_b_12_m16_t_ |
| 12 | 2614.9 | 25.4 | plain | 768x1x1 | 256x1x1 |  |  | k:unet2_b_13_ |
| 13 | 2641.0 | 299.1 | plain | 768x1x1 | 256x1x1 |  |  | k:unet2_b_14_ |
| 14 | 2941.0 | 89.3 | plain | 4096x1x1 | 256x1x1 |  |  | k:unet2_b_15_a_ |
| 15 | 3031.1 | 877.7 | twin_64 | 3x1x64 | 16x16x1 |  |  | k:unet2_b_15_t1_ |
| 16 | 3909.7 | 510.2 | twin_64 | 3x1024x1 | 16x16x1 |  |  | k:unet2_b_15_t2_ |
| 17 | 4421.7 | 88.3 | plain | 4096x1x1 | 256x1x1 |  |  | k:unet2_b_16_a_ |
| 18 | 4511.0 | 875.1 | twin_64 | 3x1x64 | 16x16x1 |  |  | k:unet2_b_16_t1_ |
| 19 | 5387.1 | 512.7 | twin_64 | 3x1024x1 | 16x16x1 |  |  | k:unet2_b_16_t2_ |
| 20 | 5900.6 | 1207.0 | plain | 5x1x48 | 16x16x1 |  |  | k:unet2_b_16_t3_ |
| 21 | 7108.5 | 952.0 | plain | 5x1024x1 | 16x16x1 |  |  | k:unet2_b_16_t4_ |
| 22 | 8062.4 | 39.8 | plain | 2048x1x1 | 256x1x1 |  |  | k:unet2_b_17_a_ |
| 23 | 8103.1 | 328.3 | twin_64 | 5x1x48 | 16x16x1 |  |  | k:unet2_b_17_t1_ |
| 24 | 8432.2 | 291.0 | twin_64 | 5x256x1 | 16x16x1 |  |  | k:unet2_b_17_t2_ |
| 25 | 8725.2 | 40.0 | plain | 2048x1x1 | 256x1x1 |  |  | k:unet2_b_18_a_ |
| 26 | 8766.2 | 326.6 | twin_64 | 5x1x48 | 16x16x1 |  |  | k:unet2_b_18_t1_ |
| 27 | 9093.7 | 291.7 | twin_64 | 5x256x1 | 16x16x1 |  |  | k:unet2_b_18_t2_ |
| 28 | 9386.4 | 723.5 | plain | 9x1x27 | 16x16x1 |  |  | k:unet2_b_18_t3_ |
| 29 | 10110.8 | 548.5 | plain | 9x256x1 | 16x16x1 |  |  | k:unet2_b_18_t4_ |
| 30 | 10661.4 | 14.4 | plain | 1024x1x1 | 256x1x1 |  |  | k:unet2_b_19_a_ |
| 31 | 10676.8 | 181.9 | twin_64 | 9x1x27 | 16x16x1 |  |  | k:unet2_b_19_t1_ |
| 32 | 10859.5 | 208.6 | twin_64 | 9x64x1 | 16x16x1 |  |  | k:unet2_b_19_t2_ |
| 33 | 11070.1 | 14.9 | plain | 1024x1x1 | 256x1x1 |  |  | k:unet2_b_20_a_ |
| 34 | 11086.0 | 102.2 | twin_64 | 5x1x32 | 16x16x1 |  |  | k:unet2_b_20_t1_ |
| 35 | 11189.1 | 109.1 | twin_64 | 5x64x1 | 16x16x1 |  |  | k:unet2_b_20_t2_ |
| 36 | 11300.1 | 17.3 | plain | 512x1x1 | 256x1x1 |  |  | k:unet2_b_21_ |
| 37 | 11318.3 | 39.7 | plain | 2048x1x1 | 256x1x1 |  |  | k:unet2_b_22_a_ |
| 38 | 11359.0 | 328.9 | twin_64 | 5x1x48 | 16x16x1 |  |  | k:unet2_b_22_t1_ |
| 39 | 11688.9 | 289.6 | twin_64 | 5x256x1 | 16x16x1 |  |  | k:unet2_b_22_t2_ |
| 40 | 11980.6 | 39.7 | plain | 2048x1x1 | 256x1x1 |  |  | k:unet2_b_23_a_ |
| 41 | 12021.2 | 245.9 | twin_64 | 3x1x64 | 16x16x1 |  |  | k:unet2_b_23_t1_ |
| 42 | 12268.1 | 174.6 | twin_64 | 3x256x1 | 16x16x1 |  |  | k:unet2_b_23_t2_ |
| 43 | 12444.7 | 35.6 | plain | 1024x1x1 | 256x1x1 |  |  | k:unet2_b_24_ |
| 44 | 12481.2 | 88.1 | plain | 4096x1x1 | 256x1x1 |  |  | k:unet2_b_25_a_ |
| 45 | 12570.1 | 876.6 | twin_64 | 3x1x64 | 16x16x1 |  |  | k:unet2_b_25_t1_ |
| 46 | 13447.6 | 509.3 | twin_64 | 3x1024x1 | 16x16x1 |  |  | k:unet2_b_25_t2_ |
| 47 | 13958.9 | 86.6 | plain | 4096x1x1 | 256x1x1 |  |  | k:unet2_b_26_a_ |
| 48 | 14046.5 | 310.9 | twin_64 | 1x1x64 | 16x16x1 |  |  | k:unet2_b_26_t1_ |
| 49 | 14358.2 | 158.2 | twin_64 | 1x1024x1 | 16x16x1 |  |  | k:unet2_b_26_t2_ |

## stade C unet2 bench_c32_n128 prof_primal

| # | start (us) | dur (us) | family | grid | block | product | TFLOP/s | kernel |
|---:|---:|---:|---|---|---|---|---:|---|
| 0 | 0.0 | 51.9 | twin_small | 256x1x1 | 16x16x1 |  |  | k:unet2_1_m32_t_ |
| 1 | 53.0 | 177.5 | twin_small | 256x1x1 | 16x16x1 |  |  | k:unet2_2_m32_t_ |
| 2 | 231.5 | 6.9 | plain | 512x1x1 | 256x1x1 |  |  | k:unet2_3_ |
| 3 | 239.3 | 116.5 | twin_64 | 64x1x1 | 16x16x1 |  |  | k:unet2_4_t_ |
| 4 | 357.0 | 186.9 | twin_64 | 64x1x1 | 16x16x1 |  |  | k:unet2_5_t_ |
| 5 | 544.9 | 5.4 | plain | 256x1x1 | 256x1x1 |  |  | k:unet2_6_ |
| 6 | 551.3 | 106.2 | twin_small | 32x4x1 | 16x16x1 |  |  | k:unet2_7_g32_t_ |
| 7 | 658.4 | 200.0 | twin_small | 32x4x1 | 16x16x1 |  |  | k:unet2_8_g32_t_ |
| 8 | 859.4 | 546.8 | twin_64 | 64x1x1 | 16x16x1 |  |  | k:unet2_9_t_ |
| 9 | 1407.3 | 187.3 | twin_64 | 64x1x1 | 16x16x1 |  |  | k:unet2_10_t_ |
| 10 | 1595.5 | 528.6 | twin_small | 256x1x1 | 16x16x1 |  |  | k:unet2_11_m32_t_ |
| 11 | 2125.1 | 177.1 | twin_small | 256x1x1 | 16x16x1 |  |  | k:unet2_12_m32_t_ |
| 12 | 2303.2 | 10.5 | plain | 192x1x1 | 256x1x1 |  |  | k:unet2_13_ |

## stade C unet2 bench_c64_n64 prof_primal

| # | start (us) | dur (us) | family | grid | block | product | TFLOP/s | kernel |
|---:|---:|---:|---|---|---|---|---:|---|
| 0 | 0.0 | 55.6 | twin_64 | 64x1x1 | 16x16x1 |  |  | k:unet2_1_t_ |
| 1 | 56.6 | 190.4 | twin_64 | 64x1x1 | 16x16x1 |  |  | k:unet2_2_t_ |
| 2 | 248.0 | 6.3 | plain | 256x1x1 | 256x1x1 |  |  | k:unet2_3_ |
| 3 | 255.3 | 105.3 | twin_small | 32x4x1 | 16x16x1 |  |  | k:unet2_4_g32_t_ |
| 4 | 361.7 | 200.2 | twin_small | 32x4x1 | 16x16x1 |  |  | k:unet2_5_g32_t_ |
| 5 | 562.8 | 4.9 | plain | 128x1x1 | 256x1x1 |  |  | k:unet2_6_ |
| 6 | 568.8 | 141.9 | twin_small | 8x8x1 | 16x16x1 |  |  | k:unet2_7_g32_t_ |
| 7 | 711.7 | 268.1 | twin_small | 8x8x1 | 16x16x1 |  |  | k:unet2_8_g32_t_ |
| 8 | 980.8 | 616.2 | twin_small | 32x4x1 | 16x16x1 |  |  | k:unet2_9_g32_t_ |
| 9 | 1598.0 | 200.2 | twin_small | 32x4x1 | 16x16x1 |  |  | k:unet2_10_g32_t_ |
| 10 | 1799.1 | 547.6 | twin_64 | 64x1x1 | 16x16x1 |  |  | k:unet2_11_t_ |
| 11 | 2347.7 | 188.1 | twin_64 | 64x1x1 | 16x16x1 |  |  | k:unet2_12_t_ |
| 12 | 2536.6 | 10.3 | plain | 48x1x1 | 256x1x1 |  |  | k:unet2_13_ |

## stade C unet2 bench_c128_n32 prof_primal

| # | start (us) | dur (us) | family | grid | block | product | TFLOP/s | kernel |
|---:|---:|---:|---|---|---|---|---:|---|
| 0 | 0.0 | 22.1 | twin_small | 32x4x1 | 16x16x1 |  |  | k:unet2_1_g32_t_ |
| 1 | 23.0 | 201.2 | twin_small | 32x4x1 | 16x16x1 |  |  | k:unet2_2_g32_t_ |
| 2 | 225.3 | 4.8 | plain | 128x1x1 | 256x1x1 |  |  | k:unet2_3_ |
| 3 | 231.1 | 141.2 | twin_small | 8x8x1 | 16x16x1 |  |  | k:unet2_4_g32_t_ |
| 4 | 373.6 | 266.6 | twin_small | 8x8x1 | 16x16x1 |  |  | k:unet2_5_g32_t_ |
| 5 | 641.4 | 4.6 | plain | 64x1x1 | 256x1x1 |  |  | k:unet2_6_ |
| 6 | 647.0 | 236.3 | plain | 128x1x1 | 256x1x1 |  |  | k:unet2_7_ |
| 7 | 884.2 | 468.4 | plain | 128x1x1 | 256x1x1 |  |  | k:unet2_8_ |
| 8 | 1353.6 | 862.1 | twin_small | 8x8x1 | 16x16x1 |  |  | k:unet2_9_g32_t_ |
| 9 | 2216.7 | 266.4 | twin_small | 8x8x1 | 16x16x1 |  |  | k:unet2_10_g32_t_ |
| 10 | 2484.1 | 616.4 | twin_small | 32x4x1 | 16x16x1 |  |  | k:unet2_11_g32_t_ |
| 11 | 3101.5 | 200.2 | twin_small | 32x4x1 | 16x16x1 |  |  | k:unet2_12_g32_t_ |
| 12 | 3302.6 | 18.1 | plain | 12x1x1 | 256x1x1 |  |  | k:unet2_13_ |

## jax J transformer_block bench_d1024_T1024 prof_adjoint

| # | start (us) | dur (us) | family | grid | block | product | TFLOP/s | kernel |
|---:|---:|---:|---|---|---|---|---:|---|
| 0 | 0.0 | 15.7 | other | 256x1x1 | 256x1x1 |  |  | input_reduce_fusion |
| 1 | 16.0 | 2.5 | other | 8x1x1 | 128x1x1 |  |  | loop_multiply_fusion_3 |
| 2 | 18.8 | 13.2 | other | 256x1x1 | 256x1x1 |  |  | input_reduce_fusion_3 |
| 3 | 32.3 | 3.0 | other | 8x1x1 | 128x1x1 |  |  | loop_divide_fusion_2 |
| 4 | 35.6 | 28.0 | other | 2048x1x1 | 128x1x1 |  |  | loop_add_fusion_1 |
| 5 | 63.8 | 1301.6 | gemm | 24x16x1 | 128x1x1 |  |  | volta_dgemm_128x64_nn |
| 6 | 1365.8 | 32.4 | other | 2048x1x1 | 128x1x1 |  |  | wrapped_slice_1 |
| 7 | 1398.5 | 33.0 | other | 2048x1x1 | 128x1x1 |  |  | wrapped_slice |
| 8 | 1432.3 | 441.8 | gemm | 16x16x16 | 64x1x1 |  |  | volta_dgemm_64x64_tn |
| 9 | 1874.5 | 336.6 | other | 4096x1x1 | 256x1x1 |  |  | input_exponential_reduce_fusion |
| 10 | 2211.4 | 32.3 | other | 2048x1x1 | 128x1x1 |  |  | wrapped_slice_2 |
| 11 | 2244.4 | 442.0 | gemm | 1x16x16 | 64x1x1 |  |  | volta_dgemm_64x64_nn |
| 12 | 2687.2 | 31.2 | other | 2048x1x1 | 128x1x1 |  |  | loop_divide_fusion |
| 13 | 2719.0 | 443.4 | gemm | 8x16x1 | 128x1x1 |  |  | volta_dgemm_128x64_nn |
| 14 | 3163.2 | 24.5 | gemm | 128x4x1 | 8x32x1 |  |  | cublasLt::epilogue::impl::globalKernel< |
| 15 | 3188.5 | 12.6 | other | 256x1x1 | 256x1x1 |  |  | input_reduce_fusion_10 |
| 16 | 3201.8 | 2.3 | other | 8x1x1 | 128x1x1 |  |  | loop_multiply_fusion_3 |
| 17 | 3204.4 | 15.0 | other | 256x1x1 | 256x1x1 |  |  | input_reduce_fusion_2 |
| 18 | 3219.7 | 2.9 | other | 8x1x1 | 128x1x1 |  |  | loop_divide_fusion_2 |
| 19 | 3222.9 | 28.9 | other | 2048x1x1 | 128x1x1 |  |  | loop_add_fusion_2 |
| 20 | 3252.2 | 1728.8 | gemm | 64x16x1 | 64x1x1 |  |  | volta_dgemm_64x64_nn |
| 21 | 5068.0 | 1541.5 | gemm | 64x16x1 | 64x1x1 |  |  | volta_dgemm_64x64_tn |
| 22 | 6610.2 | 180.0 | other | 128x1x1 | 1024x1x1 |  |  | input_add_multiply_reduce_fusion |
| 23 | 6819.0 | 1427.6 | gemm | 8x16x5 | 128x1x1 |  |  | volta_dgemm_128x64_tn |
| 24 | 8246.9 | 29.1 | other | 256x1x1 | 256x1x1 |  |  | input_reduce_fusion_4 |
| 25 | 8276.3 | 3.4 | other | 8x1x1 | 128x1x1 |  |  | loop_multiply_fusion_2 |
| 26 | 8280.0 | 13.5 | other | 256x1x1 | 256x1x1 |  |  | input_reduce_fusion_8 |
| 27 | 8293.9 | 2.5 | other | 8x1x1 | 128x1x1 |  |  | loop_multiply_fusion_5 |
| 28 | 8296.7 | 52.3 | other | 32x1x1 | 1024x1x1 |  |  | input_add_reduce_fusion_1 |
| 29 | 8378.4 | 407.4 | gemm | 8x16x3 | 128x1x1 |  |  | volta_dgemm_128x64_tn |
| 30 | 8786.2 | 3.1 | other | 128x1x1 | 128x1x1 |  |  | loop_divide_fusion_1 |
| 31 | 8789.6 | 34.3 | other | 2048x1x1 | 256x1x1 |  |  | input_divide_reduce_fusion |
| 32 | 9166.6 | 541.9 | gemm | 16x16x16 | 64x1x1 |  |  | volta_dgemm_64x64_tn |
| 33 | 9708.9 | 3.2 | other | 128x1x1 | 128x1x1 |  |  | loop_add_fusion |
| 34 | 9712.4 | 589.6 | other | 32768x1x1 | 128x1x1 |  |  | loop_multiply_fusion |
| 35 | 10302.3 | 439.4 | gemm | 1x16x16 | 64x1x1 |  |  | volta_dgemm_64x64_nt |
| 36 | 10742.6 | 439.1 | gemm | 1x16x16 | 64x1x1 |  |  | volta_dgemm_64x64_nn |
| 37 | 11182.1 | 434.0 | gemm | 1x16x16 | 64x1x1 |  |  | volta_dgemm_64x64_nt |
| 38 | 11616.9 | 100.8 | other | 96x1x1 | 1024x1x1 |  |  | input_add_reduce_fusion_2 |
| 39 | 11718.3 | 1287.0 | gemm | 24x16x1 | 128x1x1 |  |  | volta_dgemm_128x64_nt |
| 40 | 13006.0 | 28.0 | other | 32x1x1 | 1024x1x1 |  |  | input_reduce_fusion_5 |
| 41 | 13059.0 | 1087.4 | gemm | 8x16x5 | 128x1x1 |  |  | volta_dgemm_128x64_tn |
| 42 | 14146.7 | 30.2 | other | 256x1x1 | 256x1x1 |  |  | input_reduce_fusion_9 |
| 43 | 14177.3 | 3.4 | other | 8x1x1 | 128x1x1 |  |  | loop_multiply_fusion_2 |
| 44 | 14181.0 | 13.7 | other | 256x1x1 | 256x1x1 |  |  | input_reduce_fusion_7 |
| 45 | 14195.0 | 2.7 | other | 8x1x1 | 128x1x1 |  |  | loop_multiply_fusion_5 |
| 46 | 14197.9 | 41.3 | other | 32x1x1 | 1024x1x1 |  |  | input_add_reduce_fusion |
| 47 | 14239.6 | 28.3 | other | 32x1x1 | 1024x1x1 |  |  | input_reduce_fusion_6 |
| 48 | 14268.1 | 1708.2 | gemm | 32x16x1 | 128x1x1 |  |  | volta_dgemm_128x64_nt |
| 49 | 15979.9 | 388.2 | gemm | 8x16x3 | 128x1x1 |  |  | volta_dgemm_128x64_nt |
| 50 | 16372.1 | 1547.0 | gemm | 8x64x2 | 128x1x1 |  |  | volta_dgemm_128x64_nt |
| 51 | 17919.5 | 17.5 | other | 32x1x1 | 1024x1x1 |  |  | input_reduce_fusion_11 |
| 52 | 17937.3 | 138.8 | other | 2048x1x1 | 128x1x1 |  |  | loop_broadcast_fusion |
| 53 | 18076.3 | 2.1 | other | 8x1x1 | 128x1x1 |  |  | loop_broadcast_fusion_5 |
| 54 | 18078.8 | 348.5 | other | 32768x1x1 | 128x1x1 |  |  | loop_broadcast_fusion_1 |
| 55 | 18427.5 | 88.2 | other | 8192x1x1 | 128x1x1 |  |  | loop_broadcast_fusion_4 |
| 56 | 18516.0 | 67.3 | other | 6144x1x1 | 128x1x1 |  |  | loop_broadcast_fusion_2 |
| 57 | 18583.7 | 2.4 | other | 128x1x1 | 128x1x1 |  |  | loop_broadcast_fusion_3 |
| 58 | 18586.9 | 17.3 | other | 32x1x1 | 1024x1x1 |  |  | input_reduce_fusion_1 |

## jax J unet2 bench_c16_n256 prof_primal

| # | start (us) | dur (us) | family | grid | block | product | TFLOP/s | kernel |
|---:|---:|---:|---|---|---|---|---:|---|
| 0 | 0.0 | 5.8 | other | 1548x1x1 | 128x1x1 |  |  | input_concatenate_fusion_9 |
| 1 | 47.1 | 56.9 | conv | 2048x1x1 | 8x8x1 |  |  | implicit_convolve_dgemm< |
| 2 | 105.1 | 26.8 | other | 8256x1x1 | 128x1x1 |  |  | input_concatenate_fusion_2 |
| 3 | 139.7 | 154.6 | conv | 2048x1x1 | 8x8x1 |  |  | implicit_convolve_dgemm< |
| 4 | 295.4 | 13.0 | other | 2048x1x1 | 256x1x1 |  |  | input_reduce_fusion |
| 5 | 309.3 | 7.1 | other | 2080x1x1 | 128x1x1 |  |  | input_concatenate_fusion_8 |
| 6 | 323.1 | 50.0 | conv | 512x1x1 | 8x8x1 |  |  | implicit_convolve_dgemm< |
| 7 | 374.0 | 12.4 | other | 4160x1x1 | 128x1x1 |  |  | input_concatenate_fusion_6 |
| 8 | 393.9 | 91.3 | conv | 512x1x1 | 8x8x1 |  |  | implicit_convolve_dgemm< |
| 9 | 486.1 | 5.6 | other | 1024x1x1 | 256x1x1 |  |  | input_reduce_fusion_1 |
| 10 | 492.5 | 4.9 | other | 1056x1x1 | 128x1x1 |  |  | input_concatenate_fusion_7 |
| 11 | 504.4 | 53.1 | conv | 128x2x1 | 8x8x1 |  |  | implicit_convolve_dgemm< |
| 12 | 558.5 | 6.3 | other | 2112x1x1 | 128x1x1 |  |  | input_concatenate_fusion_4 |
| 13 | 571.7 | 96.8 | conv | 128x2x1 | 8x8x1 |  |  | implicit_convolve_dgemm< |
| 14 | 669.5 | 31.6 | other | 12480x1x1 | 128x1x1 |  |  | input_concatenate_fusion_1 |
| 15 | 708.5 | 246.8 | conv | 512x1x1 | 8x8x1 |  |  | implicit_convolve_dgemm< |
| 16 | 956.3 | 11.5 | other | 4160x1x1 | 128x1x1 |  |  | input_concatenate_fusion_6 |
| 17 | 975.2 | 89.7 | conv | 512x1x1 | 8x8x1 |  |  | implicit_convolve_dgemm< |
| 18 | 1065.8 | 60.2 | other | 24768x1x1 | 128x1x1 |  |  | input_concatenate_fusion |
| 19 | 1133.3 | 419.3 | conv | 2048x1x1 | 8x8x1 |  |  | implicit_convolve_dgemm< |
| 20 | 1553.6 | 24.3 | other | 8256x1x1 | 128x1x1 |  |  | input_concatenate_fusion_2 |
| 21 | 1584.9 | 153.0 | conv | 2048x1x1 | 8x8x1 |  |  | implicit_convolve_dgemm< |
| 22 | 1742.3 | 18.3 | gemm | 1024x1x1 | 128x1x1 |  |  | gemmSN_NN_kernel<double,  |
| 23 | 1761.0 | 5.6 | other | 384x1x1 | 128x1x1 |  |  | loop_add_fusion |
| 24 | 1766.9 | 5.0 | other | 1024x1x1 | 128x1x1 |  |  | loop_multiply_fusion_1 |
| 25 | 1772.2 | 9.0 | other | 512x1x1 | 128x1x1 |  |  | loop_multiply_fusion |

## jax J unet2 bench_c16_n256 prof_adjoint

| # | start (us) | dur (us) | family | grid | block | product | TFLOP/s | kernel |
|---:|---:|---:|---|---|---|---|---:|---|
| 0 | 0.0 | 9.2 | other | 1548x1x1 | 128x1x1 |  |  | input_concatenate_fusion_9 |
| 1 | 51.4 | 55.5 | conv | 2048x1x1 | 8x8x1 |  |  | implicit_convolve_dgemm< |
| 2 | 107.7 | 26.1 | other | 8256x1x1 | 128x1x1 |  |  | input_concatenate_fusion_2 |
| 3 | 140.2 | 140.5 | conv | 2048x1x1 | 8x8x1 |  |  | implicit_convolve_dgemm< |
| 4 | 281.7 | 16.3 | other | 2080x1x1 | 128x1x1 |  |  | input_concatenate_fusion_8 |
| 5 | 304.7 | 46.0 | conv | 512x1x1 | 8x8x1 |  |  | implicit_convolve_dgemm< |
| 6 | 351.6 | 12.6 | other | 4160x1x1 | 128x1x1 |  |  | input_concatenate_fusion_6 |
| 7 | 370.9 | 83.0 | conv | 512x1x1 | 8x8x1 |  |  | implicit_convolve_dgemm< |
| 8 | 454.7 | 6.8 | other | 1056x1x1 | 128x1x1 |  |  | input_concatenate_fusion_7 |
| 9 | 467.6 | 48.9 | conv | 128x2x1 | 8x8x1 |  |  | implicit_convolve_dgemm< |
| 10 | 517.7 | 6.0 | other | 2112x1x1 | 128x1x1 |  |  | input_concatenate_fusion_4 |
| 11 | 529.9 | 87.6 | conv | 128x2x1 | 8x8x1 |  |  | implicit_convolve_dgemm< |
| 12 | 618.5 | 31.2 | other | 12480x1x1 | 128x1x1 |  |  | input_concatenate_fusion_1 |
| 13 | 656.4 | 225.3 | conv | 512x1x1 | 8x8x1 |  |  | implicit_convolve_dgemm< |
| 14 | 882.6 | 11.4 | other | 4160x1x1 | 128x1x1 |  |  | input_concatenate_fusion_6 |
| 15 | 900.6 | 83.8 | conv | 512x1x1 | 8x8x1 |  |  | implicit_convolve_dgemm< |
| 16 | 985.4 | 60.3 | other | 24768x1x1 | 128x1x1 |  |  | input_concatenate_fusion |
| 17 | 1052.5 | 395.1 | conv | 2048x1x1 | 8x8x1 |  |  | implicit_convolve_dgemm< |
| 18 | 1448.4 | 24.4 | other | 8256x1x1 | 128x1x1 |  |  | input_concatenate_fusion_2 |
| 19 | 1479.4 | 141.6 | conv | 2048x1x1 | 8x8x1 |  |  | implicit_convolve_dgemm< |
| 20 | 1651.9 | 46.1 | gemm | 512x1x1 | 128x1x1 |  |  | volta_dgemm_128x64_nt |
| 21 | 1698.7 | 45.4 | other | 512x1x1 | 256x1x1 |  |  | input_maximum_reduce_select_fusion |
| 22 | 1744.9 | 370.5 | conv | 1041x1x1 | 1024x1x1 |  |  | cudnn::cnn::dgrad2d_grouped_direct_kernel<double, int, double... |
| 23 | 2116.2 | 44.8 | other | 512x1x1 | 256x1x1 |  |  | input_reduce_select_fusion_8 |
| 24 | 2161.8 | 1045.0 | conv | 3121x1x1 | 1024x1x1 |  |  | cudnn::cnn::dgrad2d_grouped_direct_kernel<double, int, double... |
| 25 | 3207.6 | 31.6 | other | 8192x1x1 | 256x1x1 |  |  | input_reduce_fusion_2 |
| 26 | 3240.1 | 29.2 | other | 32x1x1 | 1024x1x1 |  |  | input_reduce_select_fusion_5 |
| 27 | 3270.2 | 365.4 | conv | 529x1x1 | 1024x1x1 |  |  | cudnn::cnn::dgrad2d_grouped_direct_kernel<double, int, double... |
| 28 | 3636.4 | 27.0 | other | 32x1x1 | 1024x1x1 |  |  | input_reduce_select_fusion_4 |
| 29 | 3670.5 | 491.4 | conv | 27x1x64 | 8x8x1 |  |  | cudnn::cnn::wgrad_alg1_engine< |
| 30 | 4162.8 | 1030.9 | conv | 1585x1x1 | 1024x1x1 |  |  | cudnn::cnn::dgrad2d_grouped_direct_kernel<double, int, double... |
| 31 | 5194.6 | 18.6 | other | 4096x1x1 | 256x1x1 |  |  | input_reduce_fusion_1 |
| 32 | 5214.0 | 14.8 | other | 64x1x1 | 256x1x1 |  |  | input_reduce_select_fusion_3 |
| 33 | 5235.3 | 147.3 | conv | 18x2x16 | 8x8x1 |  |  | cudnn::cnn::wgrad_alg1_engine< |
| 34 | 5383.6 | 411.1 | conv | 273x1x1 | 1024x1x1 |  |  | cudnn::cnn::dgrad2d_grouped_direct_kernel<double, int, double... |
| 35 | 5795.6 | 15.1 | other | 64x1x1 | 256x1x1 |  |  | input_reduce_select_fusion_2 |
| 36 | 5817.0 | 109.4 | conv | 9x2x16 | 8x8x1 |  |  | cudnn::cnn::wgrad_alg1_engine< |
| 37 | 5927.2 | 208.7 | conv | 137x1x1 | 1024x1x1 |  |  | cudnn::cnn::dgrad2d_grouped_direct_kernel<double, int, double... |
| 38 | 6136.7 | 30.7 | other | 32x1x1 | 1024x1x1 |  |  | input_reduce_select_fusion_1 |
| 39 | 6174.4 | 364.3 | conv | 9x1x64 | 8x8x1 |  |  | cudnn::cnn::wgrad_alg1_engine< |
| 40 | 6539.5 | 365.5 | conv | 529x1x1 | 1024x1x1 |  |  | cudnn::cnn::dgrad2d_grouped_direct_kernel<double, int, double... |
| 41 | 6905.8 | 25.0 | other | 32x1x1 | 1024x1x1 |  |  | input_reduce_select_fusion_4 |
| 42 | 6931.7 | 208.8 | conv | 265x1x1 | 1024x1x1 |  |  | cudnn::cnn::dgrad2d_grouped_direct_kernel<double, int, double... |
| 43 | 7141.3 | 55.1 | other | 512x1x1 | 256x1x1 |  |  | input_reduce_select_fusion_6 |
| 44 | 7197.2 | 347.5 | conv | 1041x1x1 | 1024x1x1 |  |  | cudnn::cnn::dgrad2d_grouped_direct_kernel<double, int, double... |
| 45 | 7545.6 | 44.4 | other | 512x1x1 | 256x1x1 |  |  | input_reduce_select_fusion_8 |
| 46 | 7590.7 | 399.2 | conv | 54x1x1 | 256x1x1 |  |  | cudnn::cnn::wgrad2d_grouped_direct_kernel< |
| 47 | 7990.6 | 280.6 | conv | 576x1x1 | 256x1x1 |  |  | cudnn::cnn::wgrad2d_grouped_direct_kernel< |
| 48 | 8272.0 | 556.8 | conv | 288x1x1 | 256x1x1 |  |  | cudnn::cnn::wgrad2d_grouped_direct_kernel< |
| 49 | 8834.7 | 358.7 | conv | 9x1x64 | 8x8x1 |  |  | cudnn::cnn::wgrad_alg1_engine< |
| 50 | 9199.4 | 992.3 | conv | 14x1x256 | 8x8x1 |  |  | cudnn::cnn::wgrad_alg1_engine< |
| 51 | 10192.5 | 558.6 | conv | 288x1x1 | 256x1x1 |  |  | cudnn::cnn::wgrad2d_grouped_direct_kernel< |
| 52 | 10751.8 | 91.7 | gemm | 1x1x320 | 64x1x1 |  |  | volta_dgemm_64x64_tn |
| 53 | 10844.4 | 15.6 | gemm | 1x1x1 | 32x16x1 |  |  | cublasLt::splitKreduce_kernel< |
| 54 | 10860.9 | 4.4 | other | 922x1x1 | 128x1x1 |  |  | loop_add_fusion_1 |
| 55 | 10866.1 | 82.7 | conv | 196x1x1 | 1024x1x1 |  |  | cudnn::cnn::dgrad2d_grouped_direct_kernel<double, int, double... |
| 56 | 10949.9 | 6.0 | other | 384x1x1 | 128x1x1 |  |  | loop_add_fusion |
| 57 | 10956.2 | 2.8 | other | 2x1x1 | 256x1x1 |  |  | input_reduce_fusion_6 |
| 58 | 10959.4 | 2.6 | other | 2x1x1 | 256x1x1 |  |  | input_reduce_fusion_6 |
| 59 | 10962.2 | 2.5 | other | 2x1x1 | 256x1x1 |  |  | input_reduce_fusion_6 |
| 60 | 10964.9 | 2.4 | other | 2x1x1 | 256x1x1 |  |  | input_reduce_fusion_6 |
| 61 | 10967.6 | 4.6 | other | 96x1x1 | 256x1x1 |  |  | input_reduce_fusion |
| 62 | 10972.5 | 2.4 | other | 1x1x1 | 96x1x1 |  |  | input_reduce_fusion_3 |
| 63 | 10975.1 | 2.6 | other | 3x1x1 | 128x1x1 |  |  | loop_add_fusion_2 |
| 64 | 10978.4 | 113.9 | other | 2048x1x1 | 128x1x1 |  |  | loop_broadcast_fusion_3 |
| 65 | 11092.6 | 50.3 | other | 1024x1x1 | 128x1x1 |  |  | loop_broadcast_fusion_2 |
| 66 | 11143.6 | 18.6 | other | 512x1x1 | 128x1x1 |  |  | loop_broadcast_fusion |
| 67 | 11162.9 | 5.4 | other | 384x1x1 | 128x1x1 |  |  | loop_broadcast_fusion_4 |
| 68 | 11169.0 | 3.6 | other | 1024x1x1 | 128x1x1 |  |  | loop_broadcast_fusion_1 |

## jax J unet2 bench_c32_n128 prof_primal

| # | start (us) | dur (us) | family | grid | block | product | TFLOP/s | kernel |
|---:|---:|---:|---|---|---|---|---:|---|
| 0 | 0.0 | 3.2 | other | 390x1x1 | 128x1x1 |  |  | input_concatenate_fusion_9 |
| 1 | 47.1 | 16.5 | conv | 512x1x1 | 8x8x1 |  |  | implicit_convolve_dgemm< |
| 2 | 64.5 | 11.6 | other | 4160x1x1 | 128x1x1 |  |  | input_concatenate_fusion_6 |
| 3 | 83.9 | 84.9 | conv | 512x1x1 | 8x8x1 |  |  | implicit_convolve_dgemm< |
| 4 | 169.7 | 4.6 | other | 1024x1x1 | 256x1x1 |  |  | input_reduce_fusion |
| 5 | 175.4 | 4.1 | other | 1056x1x1 | 128x1x1 |  |  | input_concatenate_fusion_8 |
| 6 | 186.0 | 48.8 | conv | 128x2x1 | 8x8x1 |  |  | implicit_convolve_dgemm< |
| 7 | 235.8 | 5.4 | other | 2112x1x1 | 128x1x1 |  |  | input_concatenate_fusion_4 |
| 8 | 247.7 | 88.1 | conv | 128x2x1 | 8x8x1 |  |  | implicit_convolve_dgemm< |
| 9 | 336.9 | 2.7 | other | 512x1x1 | 256x1x1 |  |  | input_reduce_fusion_1 |
| 10 | 340.3 | 2.9 | other | 544x1x1 | 128x1x1 |  |  | input_concatenate_fusion_7 |
| 11 | 350.3 | 82.2 | conv | 32x4x1 | 8x8x1 |  |  | implicit_convolve_dgemm< |
| 12 | 433.5 | 3.8 | other | 1088x1x1 | 128x1x1 |  |  | input_concatenate_fusion_2 |
| 13 | 447.1 | 154.1 | conv | 32x4x1 | 8x8x1 |  |  | implicit_convolve_dgemm< |
| 14 | 602.1 | 15.4 | other | 6336x1x1 | 128x1x1 |  |  | input_concatenate_fusion_1 |
| 15 | 626.1 | 247.9 | conv | 128x2x1 | 8x8x1 |  |  | implicit_convolve_dgemm< |
| 16 | 874.8 | 6.4 | other | 2112x1x1 | 128x1x1 |  |  | input_concatenate_fusion_4 |
| 17 | 888.1 | 88.1 | conv | 128x2x1 | 8x8x1 |  |  | implicit_convolve_dgemm< |
| 18 | 977.2 | 29.3 | other | 12480x1x1 | 128x1x1 |  |  | input_concatenate_fusion |
| 19 | 1013.8 | 225.8 | conv | 512x1x1 | 8x8x1 |  |  | implicit_convolve_dgemm< |
| 20 | 1240.5 | 11.4 | other | 4160x1x1 | 128x1x1 |  |  | input_concatenate_fusion_6 |
| 21 | 1258.6 | 83.1 | conv | 512x1x1 | 8x8x1 |  |  | implicit_convolve_dgemm< |
| 22 | 1342.7 | 6.4 | gemm | 256x1x1 | 128x1x1 |  |  | gemmSN_NN_kernel<double,  |
| 23 | 1350.0 | 2.5 | other | 384x1x1 | 128x1x1 |  |  | loop_add_fusion |
| 24 | 1353.4 | 2.8 | other | 512x1x1 | 128x1x1 |  |  | loop_multiply_fusion_1 |
| 25 | 1357.1 | 3.8 | other | 1024x1x1 | 128x1x1 |  |  | loop_multiply_fusion |

## jax J unet2 bench_c64_n64 prof_primal

| # | start (us) | dur (us) | family | grid | block | product | TFLOP/s | kernel |
|---:|---:|---:|---|---|---|---|---:|---|
| 0 | 0.0 | 2.8 | other | 99x1x1 | 128x1x1 |  |  | input_concatenate_fusion_9 |
| 1 | 46.9 | 10.9 | conv | 128x2x1 | 8x8x1 |  |  | implicit_convolve_dgemm< |
| 2 | 58.8 | 5.4 | other | 2112x1x1 | 128x1x1 |  |  | input_concatenate_fusion_6 |
| 3 | 82.9 | 88.3 | conv | 128x2x1 | 8x8x1 |  |  | implicit_convolve_dgemm< |
| 4 | 172.1 | 2.7 | other | 512x1x1 | 256x1x1 |  |  | input_reduce_fusion |
| 5 | 175.7 | 2.9 | other | 544x1x1 | 128x1x1 |  |  | input_concatenate_fusion_8 |
| 6 | 185.9 | 82.6 | conv | 32x4x1 | 8x8x1 |  |  | implicit_convolve_dgemm< |
| 7 | 269.5 | 3.8 | other | 1088x1x1 | 128x1x1 |  |  | input_concatenate_fusion_4 |
| 8 | 282.5 | 154.1 | conv | 32x4x1 | 8x8x1 |  |  | implicit_convolve_dgemm< |
| 9 | 437.5 | 2.2 | other | 256x1x1 | 256x1x1 |  |  | input_reduce_fusion_1 |
| 10 | 440.4 | 2.4 | other | 288x1x1 | 128x1x1 |  |  | input_concatenate_fusion_7 |
| 11 | 454.1 | 94.5 | conv | 8x8x1 | 8x8x1 |  |  | implicit_convolve_dgemm< |
| 12 | 549.5 | 3.1 | other | 576x1x1 | 128x1x1 |  |  | input_concatenate_fusion_2 |
| 13 | 569.9 | 220.8 | conv | 8x8x1 | 8x8x1 |  |  | implicit_convolve_dgemm< |
| 14 | 791.5 | 8.2 | other | 3264x1x1 | 128x1x1 |  |  | input_concatenate_fusion_1 |
| 15 | 815.2 | 441.9 | conv | 32x4x1 | 8x8x1 |  |  | implicit_convolve_dgemm< |
| 16 | 1258.1 | 4.3 | other | 1088x1x1 | 128x1x1 |  |  | input_concatenate_fusion_4 |
| 17 | 1271.5 | 154.2 | conv | 32x4x1 | 8x8x1 |  |  | implicit_convolve_dgemm< |
| 18 | 1426.6 | 15.1 | other | 6336x1x1 | 128x1x1 |  |  | input_concatenate_fusion |
| 19 | 1450.5 | 247.0 | conv | 128x2x1 | 8x8x1 |  |  | implicit_convolve_dgemm< |
| 20 | 1698.5 | 6.2 | other | 2112x1x1 | 128x1x1 |  |  | input_concatenate_fusion_6 |
| 21 | 1711.6 | 88.6 | conv | 128x2x1 | 8x8x1 |  |  | implicit_convolve_dgemm< |
| 22 | 1801.3 | 4.8 | gemm | 64x1x1 | 256x1x1 |  |  | gemmSN_NN_kernel<double,  |
| 23 | 1807.0 | 1.8 | other | 96x1x1 | 128x1x1 |  |  | loop_add_fusion |
| 24 | 1809.7 | 2.1 | other | 256x1x1 | 128x1x1 |  |  | loop_multiply_fusion_1 |
| 25 | 1812.7 | 2.9 | other | 512x1x1 | 128x1x1 |  |  | loop_multiply_fusion |

## jax J unet2 bench_c128_n32 prof_primal

| # | start (us) | dur (us) | family | grid | block | product | TFLOP/s | kernel |
|---:|---:|---:|---|---|---|---|---:|---|
| 0 | 0.0 | 2.3 | other | 26x1x1 | 128x1x1 |  |  | input_concatenate_fusion_9 |
| 1 | 46.2 | 10.2 | conv | 32x4x1 | 8x8x1 |  |  | implicit_convolve_dgemm< |
| 2 | 57.3 | 3.8 | other | 1088x1x1 | 128x1x1 |  |  | input_concatenate_fusion_6 |
| 3 | 82.1 | 154.1 | conv | 32x4x1 | 8x8x1 |  |  | implicit_convolve_dgemm< |
| 4 | 236.9 | 2.2 | other | 256x1x1 | 256x1x1 |  |  | input_reduce_fusion |
| 5 | 240.0 | 2.4 | other | 288x1x1 | 128x1x1 |  |  | input_concatenate_fusion_8 |
| 6 | 253.2 | 94.1 | conv | 8x8x1 | 8x8x1 |  |  | implicit_convolve_dgemm< |
| 7 | 348.2 | 3.1 | other | 576x1x1 | 128x1x1 |  |  | input_concatenate_fusion_4 |
| 8 | 369.0 | 216.7 | conv | 8x8x1 | 8x8x1 |  |  | implicit_convolve_dgemm< |
| 9 | 586.6 | 1.8 | other | 128x1x1 | 256x1x1 |  |  | input_reduce_fusion_1 |
| 10 | 589.3 | 2.5 | other | 160x1x1 | 128x1x1 |  |  | input_concatenate_fusion_7 |
| 11 | 622.3 | 233.0 | conv | 2x16x1 | 8x8x1 |  |  | implicit_convolve_dgemm< |
| 12 | 856.1 | 3.1 | other | 320x1x1 | 128x1x1 |  |  | input_concatenate_fusion_2 |
| 13 | 911.5 | 458.8 | conv | 2x16x1 | 8x8x1 |  |  | implicit_convolve_dgemm< |
| 14 | 1371.2 | 5.8 | other | 1728x1x1 | 128x1x1 |  |  | input_concatenate_fusion |
| 15 | 1419.8 | 670.1 | conv | 8x8x1 | 8x8x1 |  |  | implicit_convolve_dgemm< |
| 16 | 2090.8 | 3.6 | other | 576x1x1 | 128x1x1 |  |  | input_concatenate_fusion_4 |
| 17 | 2111.4 | 215.8 | conv | 8x8x1 | 8x8x1 |  |  | implicit_convolve_dgemm< |
| 18 | 2328.0 | 9.0 | other | 3264x1x1 | 128x1x1 |  |  | input_concatenate_fusion_1 |
| 19 | 2353.1 | 441.7 | conv | 32x4x1 | 8x8x1 |  |  | implicit_convolve_dgemm< |
| 20 | 2795.6 | 4.3 | other | 1088x1x1 | 128x1x1 |  |  | input_concatenate_fusion_6 |
| 21 | 2809.1 | 154.2 | conv | 32x4x1 | 8x8x1 |  |  | implicit_convolve_dgemm< |
| 22 | 2964.1 | 5.3 | gemm | 16x1x1 | 256x1x1 |  |  | gemmSN_NN_kernel<double,  |
| 23 | 2970.2 | 1.5 | other | 24x1x1 | 128x1x1 |  |  | loop_add_fusion |
| 24 | 2972.4 | 1.9 | other | 128x1x1 | 128x1x1 |  |  | loop_multiply_fusion_1 |
| 25 | 2975.0 | 2.2 | other | 256x1x1 | 128x1x1 |  |  | loop_multiply_fusion |
