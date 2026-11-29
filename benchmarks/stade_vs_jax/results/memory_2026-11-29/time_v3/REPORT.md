# STADE against JAX on a V100 new

- Job on krakengpu1.cluster (Slurm 2102513), 44.6 min. STADE commit 3f49053fe, kit 09c8537385ddddda.
- Job on krakengpu1.cluster (Slurm 2102518), 54.2 min. STADE commit 3f49053fe, kit 09c8537385ddddda.
- Job on krakengpu1.cluster (Slurm 2103412), 61.3 min. STADE commit 23ad55d34, kit 0e8309828023bf36.
- stade: cuda_jl 6.3.1, driver 12.4.0, julia 1.11.9, precision Float32, runtime 12.4.0
- jax: driver 550.90.12, jax 0.12.0, jaxlib 0.12.0, numpy 2.5.4, platform_version cuda 12090, python 3.12.7

STADE config C = defaults. Config A = primal_outputs = false with fresh_gradient. JAX = jit. Gap = STADE / JAX. Headline STADE timer: host clock with device synchronization. Failed checks are listed in section 7.

## 1. Runtime of the primal

| kernel | size | STADE ms | STADE events ms | JAX ms | gap |
|---|---|---:|---:|---:|---:|
| unet2 | c16_n256 | 2.5208 | 2.4154 | 1.7460 | 1.44 |
| unet2 | c32_n128 | 2.2604 | 2.3270 | 1.5901 | 1.42 |
| unet2 | c64_n64 | 2.4404 | 2.3299 | 1.9155 | 1.27 |
| transformer_block | d1024_T1024 | 6.3039 | 6.2523 | 6.0946 | 1.03 |
| unet2 | c128_n32 | 3.1551 | 3.0441 | 3.0871 | 1.02 |
| transformer_block | d2048_T1024 | 18.9846 | 18.9278 | 18.6754 | 1.02 |
| mlp3_push | 79M | 0.8712 | 0.7619 | 0.8714 | 1.00 |
| transformer_block | d512_T512 | 1.1598 | 1.0573 | 1.1651 | 1.00 |
| mlp3 | 79M | 0.8426 | 0.7322 | 0.8596 | 0.98 |
| ufv_gather_step | 4e6 | 2.2945 | 2.1830 | 2.3534 | 0.97 |
| wave2d_step | 16e6 | 0.7559 | 0.6457 | 0.8184 | 0.92 |
| heat3d_multi | 1e6 | 0.1793 | 0.1752 | 0.2101 | 0.85 |
| ufv_gather_step | 1e6 | 0.2951 | 0.2909 | 0.3554 | 0.83 |
| heat3d_step | 8e6 | 0.2950 | 0.2914 | 0.3624 | 0.81 |
| burgers2d_step | 16e6 | 0.7941 | 0.6833 | 1.0262 | 0.77 |
| ufv_scatter_step | 1e6 | 0.5356 | 0.4270 | 0.7980 | 0.67 |
| mlp3_push | 13M | 0.1568 | 0.1536 | 0.2354 | 0.67 |
| mlp3 | 13M | 0.1447 | 0.1403 | 0.2271 | 0.64 |
| heat3d_step | 1e6 | 0.0578 | 0.0529 | 0.1011 | 0.57 |
| mlp3 | 3M | 0.0676 | 0.0635 | 0.1297 | 0.52 |
| ufv_scatter_step | 4e6 | 3.5349 | 3.4215 | 7.1071 | 0.50 |
| heat1d_multi | 1e5_t8 | 0.0793 | 0.0755 | 0.1603 | 0.49 |
| wave2d_step | 1e6 | 0.0630 | 0.0585 | 0.1287 | 0.49 |
| mlp3_push | 3M | 0.0659 | 0.0625 | 0.1445 | 0.46 |
| burgers2d_step | 1e6 | 0.0655 | 0.0617 | 0.1467 | 0.45 |
| heat1d_multi | 1e6_t32 | 1.6407 | 1.5294 | 3.8453 | 0.43 |
| euler2d_step | 1e6 | 0.6189 | 0.5092 | 1.5215 | 0.41 |
| heat1d_multi | 1e6_t8 | 0.4014 | 0.3965 | 1.0359 | 0.39 |
| heat1d_multi | 1e6_t2 | 0.1189 | 0.1145 | 0.3303 | 0.36 |
| euler2d_step | 1e5 | 0.0705 | 0.0664 | 0.1999 | 0.35 |
| ufv_scatter_step | 1e5 | 0.0399 | 0.0362 | 0.1161 | 0.34 |
| heat3d_multi | 1e5 | 0.0403 | 0.0367 | 0.1267 | 0.32 |
| ufv_gather_step | 1e5 | 0.0340 | 0.0298 | 0.1100 | 0.31 |
| mpnn_gather | 1e6 | 3.4951 | 3.3843 | 14.1459 | 0.25 |
| mpnn_gather | 1e5 | 0.3743 | 0.3719 | 1.5887 | 0.24 |
| swe2d_step | 1e6 | 0.1565 | 0.1522 | 0.6922 | 0.23 |
| swe2d_step | 16e6 | 1.9848 | 1.8749 | 8.9773 | 0.22 |
| swe2d_step | 1e5 | 0.0342 | 0.0297 | 0.1621 | 0.21 |
| heat3d_step | 1e5 | 0.0180 | 0.0144 | 0.1017 | 0.18 |
| burgers2d_step | 1e5 | 0.0206 | 0.0170 | 0.1171 | 0.18 |
| wave2d_step | 1e5 | 0.0169 | 0.0137 | 0.1065 | 0.16 |

41 cases. Geometric-mean gap **0.518**. STADE slower than JAX in 6 cases.

## 2. Runtime of the adjoint

| kernel | size | STADE C ms | STADE C events ms | STADE best ms | JAX ms | gap C | gap best |
|---|---|---:|---:|---:|---:|---:|---:|
| mlp3 | 13M | 0.719 | 0.609 | 0.608 | 0.456 | 1.58 | 1.33 |
| ufv_gather_step | 1e6 | 1.526 | 1.416 | 1.442 | 1.118 | 1.37 | 1.29 |
| transformer_block | d1024_T1024 | 22.280 | 22.171 | 20.971 | 16.711 | 1.33 | 1.25 |
| heat3d_step | 8e6 | 0.787 | 0.677 | 0.388 | 0.316 | 2.49 | 1.23 |
| unet2 | c16_n256 | 13.271 | 13.161 | 13.248 | 11.052 | 1.20 | 1.20 |
| transformer_block | d2048_T1024 | 66.841 | 66.733 | 61.648 | 51.492 | 1.30 | 1.20 |
| mlp3_push | 79M | 3.207 | 3.099 | 2.483 | 2.130 | 1.51 | 1.17 |
| transformer_block | d512_T512 | 3.776 | 3.692 | 3.585 | 3.233 | 1.17 | 1.11 |
| mlp3 | 79M | 3.150 | 3.038 | 2.273 | 2.116 | 1.49 | 1.07 |
| ufv_gather_step | 4e6 | 10.722 | 10.607 | 9.831 | 9.390 | 1.14 | 1.05 |
| mlp3 | 3M | 0.269 | 0.265 | 0.235 | 0.225 | 1.20 | 1.05 |
| mlp3_push | 13M | 0.682 | 0.572 | 0.454 | 0.455 | 1.50 | 1.00 |
| heat3d_multi | 1e6 | 0.385 | 0.381 | 0.238 | 0.247 | 1.56 | 0.97 |
| wave2d_step | 16e6 | 2.872 | 2.762 | 2.011 | 2.102 | 1.37 | 0.96 |
| unet2 | c32_n128 | 8.007 | 7.895 | 7.996 | 8.624 | 0.93 | 0.93 |
| unet2 | c128_n32 | 7.139 | 7.027 | 7.120 | 7.747 | 0.92 | 0.92 |
| unet2 | c64_n64 | 6.664 | 6.551 | 6.646 | 7.599 | 0.88 | 0.87 |
| heat1d_multi | 1e6_t32 | 3.175 | 3.064 | 1.660 | 1.997 | 1.59 | 0.83 |
| burgers2d_step | 16e6 | 2.657 | 2.546 | 1.658 | 2.137 | 1.24 | 0.78 |
| mpnn_gather | 1e6 | 27.080 | 26.969 | 27.039 | 35.113 | 0.77 | 0.77 |
| mlp3_push | 3M | 0.190 | 0.185 | 0.167 | 0.227 | 0.84 | 0.73 |
| mpnn_gather | 1e5 | 2.842 | 2.732 | 2.839 | 3.991 | 0.71 | 0.71 |
| heat1d_multi | 1e6_t8 | 0.916 | 0.805 | 0.422 | 0.615 | 1.49 | 0.69 |
| wave2d_step | 1e6 | 0.199 | 0.197 | 0.146 | 0.231 | 0.86 | 0.63 |
| heat1d_multi | 1e5_t8 | 0.158 | 0.154 | 0.090 | 0.144 | 1.10 | 0.63 |
| euler2d_step | 1e5 | 0.310 | 0.306 | 0.287 | 0.462 | 0.67 | 0.62 |
| heat3d_step | 1e6 | 0.115 | 0.111 | 0.073 | 0.125 | 0.92 | 0.58 |
| burgers2d_step | 1e6 | 0.194 | 0.190 | 0.128 | 0.227 | 0.85 | 0.57 |
| ufv_scatter_step | 1e6 | 1.391 | 1.280 | 0.957 | 1.765 | 0.79 | 0.54 |
| heat1d_multi | 1e6_t2 | 0.243 | 0.239 | 0.140 | 0.262 | 0.93 | 0.53 |
| heat3d_multi | 1e5 | 0.082 | 0.078 | 0.056 | 0.122 | 0.67 | 0.46 |
| ufv_gather_step | 1e5 | 0.072 | 0.068 | 0.056 | 0.129 | 0.56 | 0.43 |
| swe2d_step | 1e5 | 0.086 | 0.081 | 0.085 | 0.209 | 0.41 | 0.41 |
| euler2d_step | 1e6 | 2.696 | 2.586 | 2.464 | 6.101 | 0.44 | 0.40 |
| ufv_scatter_step | 4e6 | 9.691 | 9.596 | 6.131 | 15.236 | 0.64 | 0.40 |
| ufv_scatter_step | 1e5 | 0.081 | 0.078 | 0.055 | 0.164 | 0.50 | 0.34 |
| burgers2d_step | 1e5 | 0.036 | 0.033 | 0.030 | 0.127 | 0.28 | 0.23 |
| heat3d_step | 1e5 | 0.029 | 0.026 | 0.022 | 0.102 | 0.28 | 0.22 |
| swe2d_step | 16e6 | 10.413 | 10.302 | 9.221 | 46.308 | 0.22 | 0.20 |
| wave2d_step | 1e5 | 0.028 | 0.024 | 0.024 | 0.127 | 0.22 | 0.19 |
| swe2d_step | 1e6 | 0.779 | 0.669 | 0.706 | 5.531 | 0.14 | 0.13 |

41 cases. Geometric-mean gap: C **0.833**, best **0.647**. STADE slower than JAX: C 18, best 11.

## 3. Ratio adjoint time over primal time

| kernel | size | STADE C | JAX |
|---|---|---:|---:|
| heat3d_step | 1e5 | 1.62 | 1.01 |
| heat3d_step | 1e6 | 1.99 | 1.23 |
| heat3d_step | 8e6 | 2.67 | 0.87 |
| heat3d_multi | 1e5 | 2.03 | 0.96 |
| heat3d_multi | 1e6 | 2.15 | 1.17 |
| heat1d_multi | 1e5_t8 | 1.99 | 0.90 |
| heat1d_multi | 1e6_t2 | 2.05 | 0.79 |
| heat1d_multi | 1e6_t8 | 2.28 | 0.59 |
| heat1d_multi | 1e6_t32 | 1.94 | 0.52 |
| wave2d_step | 1e5 | 1.63 | 1.19 |
| wave2d_step | 1e6 | 3.16 | 1.79 |
| wave2d_step | 16e6 | 3.80 | 2.57 |
| burgers2d_step | 1e5 | 1.73 | 1.09 |
| burgers2d_step | 1e6 | 2.96 | 1.55 |
| burgers2d_step | 16e6 | 3.35 | 2.08 |
| swe2d_step | 1e5 | 2.51 | 1.29 |
| swe2d_step | 1e6 | 4.98 | 7.99 |
| swe2d_step | 16e6 | 5.25 | 5.16 |
| euler2d_step | 1e5 | 4.39 | 2.31 |
| euler2d_step | 1e6 | 4.36 | 4.01 |
| ufv_scatter_step | 1e5 | 2.04 | 1.42 |
| ufv_scatter_step | 1e6 | 2.60 | 2.21 |
| ufv_scatter_step | 4e6 | 2.74 | 2.14 |
| ufv_gather_step | 1e5 | 2.12 | 1.17 |
| ufv_gather_step | 1e6 | 5.17 | 3.14 |
| ufv_gather_step | 4e6 | 4.67 | 3.99 |
| mlp3 | 3M | 3.98 | 1.74 |
| mlp3 | 13M | 4.97 | 2.01 |
| mlp3 | 79M | 3.74 | 2.46 |
| mlp3_push | 3M | 2.88 | 1.57 |
| mlp3_push | 13M | 4.35 | 1.93 |
| mlp3_push | 79M | 3.68 | 2.44 |
| mpnn_gather | 1e5 | 7.59 | 2.51 |
| mpnn_gather | 1e6 | 7.75 | 2.48 |
| transformer_block | d512_T512 | 3.26 | 2.77 |
| transformer_block | d1024_T1024 | 3.53 | 2.74 |
| transformer_block | d2048_T1024 | 3.52 | 2.76 |
| unet2 | c16_n256 | 5.26 | 6.33 |
| unet2 | c32_n128 | 3.54 | 5.42 |
| unet2 | c64_n64 | 2.73 | 3.97 |
| unet2 | c128_n32 | 2.26 | 2.51 |

## 4. Memory of the primal

Only the inputs are on the device. Two readings. **Exact**: STADE = arrays alive in the pool + bytes that one call allocates; JAX = XLA live-bytes peak (`JAX own`). **Driver**: device memory in use above the baseline, as nvidia-smi shows it. The driver reading is rounded up by the allocators (the CUDA.jl pool chunk is 32 MiB = 33.6 MB, and the XLA pool grows in regions). It also holds one-time library memory. Use the exact gap for small cases. A driver gap is computed only if both readings are at least 34 MB.

| kernel | size | inputs MB | STADE exact MB | JAX own MB | gap exact | STADE driver MB | JAX driver MB | gap driver |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| heat3d_step | 1e5 | 1.6 | 1.6 | 2.9 | 0.54 | 34 | 4 | - |
| heat3d_step | 1e6 | 16.0 | 16.0 | 24.8 | 0.65 | 34 | 34 | - |
| heat3d_step | 8e6 | 128.0 | 128.0 | 198.2 | 0.65 | 134 | 268 | 0.50 |
| heat3d_multi | 1e5 | 1.6 | 1.6 | 4.4 | 0.35 | 34 | 4 | - |
| heat3d_multi | 1e6 | 16.0 | 16.0 | 41.6 | 0.39 | 34 | 67 | - |
| heat1d_multi | 1e5_t8 | 1.6 | 1.6 | 4.5 | 0.36 | 34 | 4 | - |
| heat1d_multi | 1e6_t2 | 16.0 | 16.0 | 41.6 | 0.39 | 34 | 67 | - |
| heat1d_multi | 1e6_t8 | 16.0 | 16.0 | 41.6 | 0.39 | 34 | 69 | - |
| heat1d_multi | 1e6_t32 | 16.0 | 16.0 | 41.6 | 0.39 | 34 | 69 | - |
| wave2d_step | 1e5 | 3.2 | 3.2 | 4.5 | 0.71 | 34 | 4 | - |
| wave2d_step | 1e6 | 32.0 | 32.0 | 41.6 | 0.77 | 34 | 67 | - |
| wave2d_step | 16e6 | 512.0 | 512.0 | 664.9 | 0.77 | 537 | 1074 | 0.50 |
| burgers2d_step | 1e5 | 3.2 | 3.2 | 5.3 | 0.60 | 34 | 4 | - |
| burgers2d_step | 1e6 | 32.0 | 32.0 | 49.6 | 0.65 | 34 | 67 | - |
| burgers2d_step | 16e6 | 512.0 | 512.0 | 792.9 | 0.65 | 537 | 1074 | 0.50 |
| swe2d_step | 1e5 | 4.8 | 4.8 | 14.7 | 0.33 | 34 | 13 | - |
| swe2d_step | 1e6 | 48.0 | 48.0 | 134.2 | 0.36 | 67 | 134 | 0.50 |
| swe2d_step | 16e6 | 768.0 | 768.0 | 1969.7 | 0.39 | 772 | 2147 | 0.36 |
| euler2d_step | 1e5 | 6.4 | 6.4 | 43.8 | 0.15 | 34 | 46 | - |
| euler2d_step | 1e6 | 64.0 | 64.0 | 233.3 | 0.27 | 67 | 268 | 0.25 |
| euler2d_step | 16e6 | 1024.0 | 1024.0 | 3249.7 | 0.32 | 1040 | 4297 | 0.24 |
| ufv_scatter_step | 1e5 | 7.2 | 7.2 | 11.9 | 0.60 | 34 | 17 | - |
| ufv_scatter_step | 1e6 | 72.0 | 72.0 | 107.5 | 0.67 | 101 | 161 | 0.62 |
| ufv_scatter_step | 4e6 | 288.0 | 288.0 | 430.0 | 0.67 | 302 | 640 | 0.47 |
| ufv_gather_step | 1e5 | 8.0 | 8.0 | 10.3 | 0.78 | 34 | 15 | - |
| ufv_gather_step | 1e6 | 80.0 | 80.0 | 91.5 | 0.87 | 101 | 159 | 0.63 |
| ufv_gather_step | 4e6 | 320.0 | 320.0 | 366.0 | 0.87 | 336 | 635 | 0.53 |
| mlp3 | 3M | 25.2 | 25.2 | 25.2 | 1.00 | 34 | 34 | - |
| mlp3 | 13M | 100.8 | 100.8 | 100.8 | 1.00 | 134 | 134 | 1.00 |
| mlp3 | 79M | 629.4 | 629.4 | 749.6 | 0.84 | 638 | 1076 | 0.59 |
| mlp3_push | 3M | 25.2 | 25.2 | 25.3 | 1.00 | 34 | 34 | - |
| mlp3_push | 13M | 100.8 | 100.8 | 100.9 | 1.00 | 134 | 134 | 1.00 |
| mlp3_push | 79M | 629.5 | 629.5 | 749.8 | 0.84 | 638 | 1074 | 0.59 |
| mpnn_gather | 1e5 | 88.8 | 88.8 | 477.5 | 0.19 | 101 | 577 | 0.17 |
| mpnn_gather | 1e6 | 888.0 | 888.0 | 3719.6 | 0.24 | 906 | 4494 | 0.20 |
| transformer_block | d512_T512 | 69.3 | 88.2 | 234.9 | 0.38 | 145 | 277 | 0.52 |
| transformer_block | d1024_T1024 | 344.2 | 419.7 | 717.5 | 0.58 | 614 | 1095 | 0.56 |
| transformer_block | d2048_T1024 | 889.7 | 1040.7 | 1598.5 | 0.65 | 1386 | 2179 | 0.64 |
| unet2 | c16_n256 | 61.8 | 61.8 | 484.5 | 0.13 | 67 | 543 | 0.12 |
| unet2 | c32_n128 | 33.4 | 33.4 | 283.5 | 0.12 | 34 | 543 | - |
| unet2 | c64_n64 | 29.7 | 29.7 | 270.5 | 0.11 | 34 | 279 | - |
| unet2 | c128_n32 | 67.5 | 67.5 | 270.5 | 0.25 | 103 | 279 | 0.37 |

Geometric-mean primal memory gap: exact **0.47** over 42 cases, driver **0.44** over 22 cases.

## 5. Memory of the adjoint

Only the inputs, the gradient buffers and the stacks (STADE) or the cotangents (JAX) are on the device. Exact and driver readings as in section 4.

| kernel | size | STADE stacks MB | STADE C exact MB | STADE A exact MB | JAX own MB | gap C exact | gap A exact | STADE C driver MB | STADE A driver MB | JAX driver MB | gap C driver |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| heat3d_step | 1e5 | 0.0 | 3.1 | 3.1 | 4.4 | 0.70 | 0.70 | 34 | 34 | 4 | - |
| heat3d_step | 1e6 | 0.0 | 32.0 | 32.0 | 41.6 | 0.77 | 0.77 | 34 | 34 | 67 | - |
| heat3d_step | 8e6 | 0.0 | 256.0 | 256.0 | 332.4 | 0.77 | 0.77 | 268 | 268 | 537 | 0.50 |
| heat3d_multi | 1e5 | 0.0 | 3.1 | 3.1 | 5.2 | 0.60 | 0.60 | 34 | 34 | 6 | - |
| heat3d_multi | 1e6 | 0.0 | 32.0 | 32.0 | 49.6 | 0.65 | 0.65 | 34 | 34 | 69 | - |
| heat1d_multi | 1e5_t8 | 0.0 | 3.2 | 3.2 | 7.7 | 0.42 | 0.42 | 34 | 34 | 15 | - |
| heat1d_multi | 1e6_t2 | 0.0 | 32.0 | 32.0 | 73.6 | 0.44 | 0.44 | 34 | 34 | 136 | - |
| heat1d_multi | 1e6_t8 | 0.0 | 32.0 | 32.0 | 73.6 | 0.44 | 0.44 | 34 | 34 | 136 | - |
| heat1d_multi | 1e6_t32 | 0.0 | 32.0 | 32.0 | 73.6 | 0.44 | 0.44 | 34 | 34 | 136 | - |
| wave2d_step | 1e5 | 0.0 | 6.4 | 6.4 | 7.9 | 0.81 | 0.81 | 34 | 34 | 17 | - |
| wave2d_step | 1e6 | 0.0 | 64.0 | 64.0 | 75.1 | 0.85 | 0.85 | 67 | 67 | 138 | 0.48 |
| wave2d_step | 16e6 | 0.0 | 1024.0 | 1024.0 | 1201.7 | 0.85 | 0.85 | 1040 | 1040 | 2152 | 0.48 |
| burgers2d_step | 1e5 | 0.0 | 6.4 | 6.4 | 8.7 | 0.74 | 0.74 | 34 | 34 | 17 | - |
| burgers2d_step | 1e6 | 0.0 | 64.0 | 64.0 | 83.1 | 0.77 | 0.77 | 67 | 67 | 138 | 0.48 |
| burgers2d_step | 16e6 | 0.0 | 1024.0 | 1024.0 | 1329.7 | 0.77 | 0.77 | 1040 | 1040 | 2152 | 0.48 |
| swe2d_step | 1e5 | 0.0 | 9.6 | 9.6 | 29.5 | 0.33 | 0.33 | 34 | 34 | 34 | - |
| swe2d_step | 1e6 | 0.0 | 96.0 | 96.0 | 391.5 | 0.25 | 0.25 | 101 | 101 | 463 | 0.22 |
| swe2d_step | 16e6 | 0.0 | 1536.0 | 1536.0 | 5361.7 | 0.29 | 0.29 | 1544 | 1544 | 6449 | 0.24 |
| euler2d_step | 1e5 | 0.0 | 12.8 | 12.8 | 84.2 | 0.15 | 0.15 | 34 | 34 | 101 | - |
| euler2d_step | 1e6 | 0.0 | 128.0 | 128.0 | 703.1 | 0.18 | 0.18 | 134 | 134 | 816 | 0.16 |
| euler2d_step | 16e6 | 0.0 | 2048.0 | 2048.0 | - | - | - | 2080 | 2080 | - | - |
| ufv_scatter_step | 1e5 | 0.0 | 11.2 | 11.2 | 17.9 | 0.63 | 0.63 | 34 | 34 | 36 | - |
| ufv_scatter_step | 1e6 | 0.0 | 112.0 | 112.0 | 147.5 | 0.76 | 0.76 | 134 | 134 | 298 | 0.45 |
| ufv_scatter_step | 4e6 | 0.0 | 448.0 | 448.0 | 590.0 | 0.76 | 0.76 | 470 | 470 | 1179 | 0.40 |
| ufv_gather_step | 1e5 | 0.0 | 12.8 | 12.8 | 16.3 | 0.79 | 0.79 | 34 | 34 | 31 | - |
| ufv_gather_step | 1e6 | 0.0 | 128.0 | 128.0 | 158.6 | 0.81 | 0.81 | 134 | 134 | 294 | 0.46 |
| ufv_gather_step | 4e6 | 0.0 | 512.0 | 512.0 | 634.4 | 0.81 | 0.81 | 537 | 537 | 1172 | 0.46 |
| mlp3 | 3M | 0.0 | 50.4 | 50.4 | 50.5 | 1.00 | 1.00 | 67 | 67 | 71 | 0.94 |
| mlp3 | 13M | 0.0 | 201.6 | 201.6 | 201.6 | 1.00 | 1.00 | 235 | 235 | 273 | 0.86 |
| mlp3 | 79M | 0.0 | 1258.9 | 1258.9 | 1493.9 | 0.84 | 0.84 | 1275 | 1275 | 2154 | 0.59 |
| mlp3_push | 3M | 0.0 | 50.5 | 50.5 | 50.5 | 1.00 | 1.00 | 67 | 67 | 71 | 0.94 |
| mlp3_push | 13M | 0.0 | 201.6 | 201.6 | 201.7 | 1.00 | 1.00 | 235 | 235 | 273 | 0.86 |
| mlp3_push | 79M | 0.0 | 1259.0 | 1259.0 | 1494.1 | 0.84 | 0.84 | 1275 | 1275 | 2154 | 0.59 |
| mpnn_gather | 1e5 | 38.4 | 210.5 | 210.5 | 516.3 | 0.41 | 0.41 | 235 | 235 | 577 | 0.41 |
| mpnn_gather | 1e6 | 384.0 | 2104.1 | 2104.1 | 4176.4 | 0.50 | 0.50 | 2114 | 2114 | 8789 | 0.24 |
| transformer_block | d512_T512 | 0.0 | 222.5 | 220.4 | 287.3 | 0.77 | 0.77 | 346 | 346 | 547 | 0.63 |
| transformer_block | d1024_T1024 | 0.0 | 1158.2 | 1149.8 | 1242.2 | 0.93 | 0.93 | 1554 | 1554 | 2171 | 0.72 |
| transformer_block | d2048_T1024 | 0.0 | 2718.9 | 2702.2 | 3054.8 | 0.89 | 0.88 | 3500 | 3500 | 4329 | 0.81 |
| unet2 | c16_n256 | 54.5 | 232.6 | 232.6 | 528.5 | 0.44 | 0.44 | 201 | 201 | 547 | 0.37 |
| unet2 | c32_n128 | 27.3 | 121.3 | 121.3 | 304.1 | 0.40 | 0.40 | 101 | 101 | 547 | 0.18 |
| unet2 | c64_n64 | 13.6 | 86.6 | 86.6 | 270.5 | 0.32 | 0.32 | 103 | 103 | 283 | 0.36 |
| unet2 | c128_n32 | 6.8 | 147.5 | 147.5 | 270.5 | 0.55 | 0.55 | 168 | 168 | 552 | 0.30 |

Geometric-mean adjoint memory gap: exact C **0.59**, exact A **0.59** over 41 cases; driver C **0.45** over 27 cases.

## 6. Summary

- Primal runtime: gap 0.518, STADE slower in 6 of 41 cases.
- Adjoint runtime: gap C 0.833, best 0.647; STADE C slower in 18 of 41 cases.
- Primal memory: exact gap 0.47 over 42 cases; driver gap 0.44 over 22 cases.
- Adjoint memory: exact gap C 0.59, A 0.59 over 41 cases; driver gap C 0.45 over 27 cases.

## 7. Checks and invalid cases

0 failed checks, 8 notes.

- NOTE G6: JAX heat1d_multi bench_1e5_t8 mem_adjoint: mem_inputs 0.0 MB below input 1.6 MB
- NOTE G6: JAX heat1d_multi bench_1e5_t8 mem_primal: mem_inputs 0.0 MB below input 1.6 MB
- NOTE G6: JAX heat3d_multi bench_1e5 mem_adjoint: mem_inputs 0.0 MB below input 1.6 MB
- NOTE G6: JAX heat3d_multi bench_1e5 mem_primal: mem_inputs 0.0 MB below input 1.6 MB
- NOTE G6: JAX heat3d_step bench_1e5 mem_adjoint: mem_inputs 0.0 MB below input 1.6 MB
- NOTE G6: JAX heat3d_step bench_1e5 mem_primal: mem_inputs 0.0 MB below input 1.6 MB
- NOTE RUN: JAX euler2d_step bench_16e6 mem_adjoint: JaxRuntimeError: RESOURCE_EXHAUSTED: Out of memory while trying to allocate 7.99GiB with allocator GPU_0_bfc on device 0
- NOTE RUN: JAX euler2d_step bench_16e6 time: JaxRuntimeError: RESOURCE_EXHAUSTED: Out of memory while trying to allocate 8.34GiB with allocator GPU_0_bfc on device 0

## 8. Limits

- One GPU model (V100, 16 GB), float64, batch size one. JAX appears as jit only.
- The two runtime timers differ. The caches are not flushed, and STADE copies its inputs between calls.
- The driver readings are rounded up by the allocators and hold one-time library memory. The exact readings are not. JAX driver readings come from nvidia-smi, and the JAX pool never shrinks.
- One job gives one run. The noise limit of 5 % is a working value. The STADE checkpoint option is off.
