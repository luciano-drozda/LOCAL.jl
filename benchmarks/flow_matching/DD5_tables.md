# DDP of the flow-matching step, multi_node_multi_gpu

STADE v0.10.21. Devices: NVIDIA A30. Hosts: krakenngpu01.cluster, krakenngpu01.cluster, krakenngpu02.cluster, krakenngpu02.cluster. CUDA runtime 12.4.0, driver 13.3.0. MPI is CUDA-aware: True.

Groups: P1 = ranks [0], P2n = ranks [0, 1], P2x = ranks [0, 2], P4 = ranks [0, 1, 2, 3].

## Gradient check (limit 1e-12, relative to the largest entry)

| group | width | local batch | largest relative error | loss error | passes |
|---|---:|---:|---:|---:|---|
| P2n | 128 | 2048 | 1.64e-15 | 7.86e-16 | yes |
| P2x | 128 | 2048 | 2.27e-15 | 5.61e-16 | yes |
| P4 | 128 | 2048 | 4.69e-15 | 2.21e-16 | yes |

All checks pass: yes.

## Memory of rank 0 (exact readings in MB)

| mode | group | width | local batch | live setup | exact peak (old: setup + one step) | bytes of one step | M1 growth | M2: live after 10 steps | live after leak steps | M2 equal | driver after |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| weak | P1 | 128 | 8192 | 54.5 | 121.9 | 67.4 | 100.0 | 54.49 | 54.49 | yes | 212 |
| weak | P2n | 128 | 8192 | 54.5 | 121.9 | 67.4 | 100.0 | 54.49 | 54.49 | yes | 212 |
| weak | P2x | 128 | 8192 | 54.5 | 121.9 | 67.4 | 100.0 | 54.49 | 54.49 | yes | 212 |
| weak | P4 | 128 | 8192 | 54.5 | 121.9 | 67.4 | 100.0 | 54.49 | 54.49 | yes | 212 |
| strong | P1 | 128 | 32768 | 214.5 | 517.6 | 303.0 | 100.0 | 214.53 | 214.53 | yes | 1120 |
| strong | P2n | 128 | 16384 | 107.8 | 242.6 | 134.7 | 100.0 | 107.84 | 107.84 | yes | 447 |
| strong | P2x | 128 | 16384 | 107.8 | 242.6 | 134.7 | 100.0 | 107.84 | 107.84 | yes | 447 |
| weak | P1 | 512 | 8192 | 221.5 | 523.7 | 302.3 | 100.0 | 221.50 | 221.50 | yes | 1118 |
| weak | P2n | 512 | 8192 | 221.5 | 523.7 | 302.3 | 100.0 | 221.50 | 221.50 | yes | 1118 |
| weak | P2x | 512 | 8192 | 221.5 | 523.7 | 302.3 | 100.0 | 221.50 | 221.50 | yes | 1118 |
| weak | P4 | 512 | 8192 | 221.5 | 523.7 | 302.3 | 100.0 | 221.50 | 221.50 | yes | 1118 |
| strong | P1 | 512 | 32768 | 834.5 | 2043.5 | 1209.0 | 100.0 | 834.52 | 834.52 | yes | 4440 |
| strong | P2n | 512 | 16384 | 425.8 | 1030.3 | 604.5 | 100.0 | 425.84 | 425.84 | yes | 2225 |
| strong | P2x | 512 | 16384 | 425.8 | 1030.3 | 604.5 | 100.0 | 425.84 | 425.84 | yes | 2225 |
| weak | P1 | 1024 | 8192 | 473.5 | 1077.8 | 604.2 | 100.0 | 473.53 | 473.53 | yes | 2292 |
| weak | P2n | 1024 | 8192 | 473.5 | 1077.8 | 604.2 | 100.0 | 473.53 | 473.53 | yes | 2292 |
| weak | P2x | 1024 | 8192 | 473.5 | 1077.8 | 604.2 | 100.0 | 473.53 | 473.53 | yes | 2292 |
| weak | P4 | 1024 | 8192 | 473.5 | 1077.8 | 604.2 | 100.0 | 473.53 | 473.53 | yes | 2292 |
| strong | P1 | 1024 | 32768 | 1690.5 | 4107.5 | 2417.0 | 100.0 | 1690.53 | 1690.53 | yes | 8936 |
| strong | P2n | 1024 | 16384 | 879.2 | 2087.7 | 1208.5 | 100.0 | 879.20 | 879.20 | yes | 4507 |
| strong | P2x | 1024 | 16384 | 879.2 | 2087.7 | 1208.5 | 100.0 | 879.20 | 879.20 | yes | 4507 |

The exact peak is the live setup plus the bytes that one step allocates (the old reading of PROCEDURE.md section 4). The field `peak_exact_mb` of jobs before v0.10.22 added the live bytes before a settle, so it is too high. The report does not use it. The strong case of P4 has the local batch of the weak case (8192). The weak P4 row gives its memory.

M3 (weak scaling): the exact peak of a rank must not grow with the group. The rows of the weak mode show it. M1: the live growth is 100 MB. M2: the live bytes after the short run and after the long run are equal.

| width | exact peak P1 | largest exact peak of a larger group | growth |
|---:|---:|---:|---:|
| 128 | 121.9 | 121.9 | 0.0 % |
| 512 | 523.7 | 523.7 | 0.0 % |
| 1024 | 1077.8 | 1077.8 | 0.0 % |

## Time per step (ms, median of the rotating blocks of rank 0, host clock with device synchronization)

### Weak scaling (local batch fixed)

| width | P1 ms | P2n ms | P2x ms | P4 ms | spread (largest) | P2n efficiency | P2x efficiency | P4 efficiency |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 | 1.898 | 2.372 | 2.651 | 3.765 | 7.6 % (above 5 %) | 0.800 | 0.716 | 0.504 |
| 512 | 7.390 | 9.047 | 10.355 | 11.908 | 1.5 % | 0.817 | 0.714 | 0.621 |
| 1024 | 22.684 | 28.474 | 32.867 | 36.009 | 6.4 % (above 5 %) | 0.797 | 0.690 | 0.630 |

### Strong scaling (global batch fixed)

| width | P1 ms | P2n ms | P2x ms | P4 ms | spread (largest) | P2n speedup | P2x speedup | P4 speedup | P2n efficiency | P2x efficiency | P4 efficiency |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 | 5.122 | 3.518 | 3.831 | 3.748 | 3.5 % | 1.456 | 1.337 | 1.367 | 0.728 | 0.669 | 0.342 |
| 512 | 36.789 | 15.882 | 17.039 | 11.924 | 0.9 % | 2.316 | 2.159 | 3.085 | 1.158 | 1.080 | 0.771 |
| 1024 | 98.247 | 48.974 | 53.099 | 35.813 | 0.7 % | 2.006 | 1.850 | 2.743 | 1.003 | 0.925 | 0.686 |

### Parts of one step, weak mode (ms)

| width | group | draw | reset | adjoint | allreduce | adam | allreduce share of the sum |
|---:|---|---:|---:|---:|---:|---:|---:|
| 128 | P1 | 0.055 | 0.127 | 1.590 | 0.000 | 0.048 | 0.0 % |
| 128 | P2n | 0.057 | 0.146 | 2.222 | 0.357 | 0.051 | 12.6 % |
| 128 | P2x | 0.061 | 0.146 | 2.214 | 0.480 | 0.051 | 16.2 % |
| 128 | P4 | 0.062 | 0.148 | 2.240 | 1.518 | 0.051 | 37.8 % |
| 512 | P1 | 0.053 | 0.213 | 7.144 | 0.000 | 0.064 | 0.0 % |
| 512 | P2n | 0.054 | 0.208 | 6.771 | 1.772 | 0.061 | 20.0 % |
| 512 | P2x | 0.055 | 0.206 | 6.722 | 3.207 | 0.061 | 31.3 % |
| 512 | P4 | 0.056 | 0.207 | 6.730 | 4.640 | 0.061 | 39.7 % |
| 1024 | P1 | 0.054 | 0.439 | 22.147 | 0.000 | 0.192 | 0.0 % |
| 1024 | P2n | 0.056 | 0.438 | 22.238 | 6.638 | 0.189 | 22.5 % |
| 1024 | P2x | 0.055 | 0.417 | 21.949 | 11.558 | 0.189 | 33.8 % |
| 1024 | P4 | 0.055 | 0.418 | 22.151 | 14.616 | 0.187 | 39.1 % |

### Order bias

Each group runs in each position of the round in turn. The table gives the median time of the group by position of the round (ms, weak mode). A trend by position means that the clocks or the neighbours of the job change the result.

| width | group | pos 1 | pos 2 | pos 3 | pos 4 |
|---:|---|---:|---:|---:|---:|
| 128 | P1 | 1.933 | 1.898 | 1.897 | 1.899 |
| 128 | P2n | 2.365 | 2.508 | 2.365 | 2.372 |
| 128 | P2x | 2.604 | 2.599 | 2.725 | 2.697 |
| 128 | P4 | 3.756 | 3.836 | 3.746 | 3.755 |
| 512 | P1 | 7.394 | 7.393 | 7.395 | 7.386 |
| 512 | P2n | 8.956 | 9.085 | 9.052 | 9.047 |
| 512 | P2x | 10.352 | 10.369 | 10.356 | 10.338 |
| 512 | P4 | 11.917 | 11.901 | 11.908 | 11.888 |
| 1024 | P1 | 22.689 | 22.668 | 22.694 | 22.660 |
| 1024 | P2n | 28.401 | 28.531 | 28.470 | 28.475 |
| 1024 | P2x | 32.863 | 32.839 | 32.904 | 32.845 |
| 1024 | P4 | 35.970 | 36.028 | 36.018 | 36.024 |

