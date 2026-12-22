# DDP of the flow-matching step, multi_node_v100

STADE v0.10.23. Devices: Tesla V100-PCIE-16GB. Hosts: krakengpu1.cluster, krakengpu2.cluster. CUDA runtime 12.4.0, driver 12.4.0. MPI is CUDA-aware: True.

Groups: P1 = ranks [0], P2x = ranks [0, 1].

## Gradient check (limit 1e-12, relative to the largest entry)

| group | width | local batch | largest relative error | loss error | passes |
|---|---:|---:|---:|---:|---|
| P2x | 128 | 2048 | 2.41e-15 | 3.37e-16 | yes |

All checks pass: yes.

## Memory of rank 0 (exact readings in MB)

| mode | group | width | local batch | live setup | exact peak (old: setup + one step) | bytes of one step | M1 growth | M2: live after 10 steps | live after leak steps | M2 equal | driver after |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| weak | P1 | 128 | 8192 | 54.5 | 121.9 | 67.4 | 100.0 | 54.49 | 54.49 | yes | 212 |
| weak | P2x | 128 | 8192 | 54.5 | 121.9 | 67.4 | 100.0 | 54.49 | 54.49 | yes | 212 |
| strong | P1 | 128 | 32768 | 214.5 | 517.6 | 303.0 | 100.0 | 214.53 | 214.53 | yes | 1118 |
| strong | P2x | 128 | 16384 | 107.8 | 242.6 | 134.7 | 100.0 | 107.84 | 107.84 | yes | 447 |
| weak | P1 | 512 | 8192 | 221.5 | 523.7 | 302.3 | 100.0 | 221.50 | 221.50 | yes | 1118 |
| weak | P2x | 512 | 8192 | 221.5 | 523.7 | 302.3 | 100.0 | 221.50 | 221.50 | yes | 1118 |
| strong | P1 | 512 | 32768 | 834.5 | 2043.5 | 1209.0 | 100.0 | 834.52 | 834.52 | yes | 4440 |
| strong | P2x | 512 | 16384 | 425.8 | 1030.3 | 604.5 | 100.0 | 425.84 | 425.84 | yes | 2225 |
| weak | P1 | 1024 | 8192 | 473.5 | 1077.8 | 604.2 | 100.0 | 473.53 | 473.53 | yes | 2292 |
| weak | P2x | 1024 | 8192 | 473.5 | 1077.8 | 604.2 | 100.0 | 473.53 | 473.53 | yes | 2292 |
| strong | P1 | 1024 | 32768 | 1690.5 | 4107.5 | 2417.0 | 100.0 | 1690.53 | 1690.53 | yes | 8936 |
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

| width | P1 ms | P2x ms | spread (largest) | P2x efficiency |
|---|---:|---:|---:|---:|
| 128 | 2.226 | 3.056 | 3.7 % | 0.729 |
| 512 | 8.739 | 12.555 | 0.6 % | 0.696 |
| 1024 | 25.985 | 38.025 | 0.4 % | 0.683 |

### Strong scaling (global batch fixed)

| width | P1 ms | P2x ms | spread (largest) | P2x speedup | P2x efficiency |
|---|---:|---:|---:|---:|---:|
| 128 | 5.421 | 3.997 | 1.3 % | 1.356 | 0.678 |
| 512 | 38.800 | 19.468 | 0.4 % | 1.993 | 0.997 |
| 1024 | 112.714 | 62.101 | 0.3 % | 1.815 | 0.908 |

### Parts of one step, weak mode (ms)

| width | group | draw | reset | adjoint | allreduce | adam | allreduce share of the sum |
|---:|---|---:|---:|---:|---:|---:|---:|
| 128 | P1 | 0.058 | 0.125 | 1.910 | 0.000 | 0.047 | 0.0 % |
| 128 | P2x | 0.061 | 0.127 | 1.905 | 0.614 | 0.049 | 22.3 % |
| 512 | P1 | 0.057 | 0.218 | 8.427 | 0.000 | 0.076 | 0.0 % |
| 512 | P2x | 0.065 | 0.221 | 8.441 | 3.642 | 0.078 | 29.3 % |
| 1024 | P1 | 0.057 | 0.328 | 25.629 | 0.000 | 0.183 | 0.0 % |
| 1024 | P2x | 0.065 | 0.335 | 25.586 | 12.964 | 0.184 | 33.1 % |

### Order bias

Each group runs in each position of the round in turn. The table gives the median time of the group by position of the round (ms, weak mode). A trend by position means that the clocks or the neighbours of the job change the result.

| width | group | pos 1 | pos 2 |
|---:|---|---:|---:|
| 128 | P1 | 2.226 | 2.226 |
| 128 | P2x | 3.053 | 3.066 |
| 512 | P1 | 8.739 | 8.741 |
| 512 | P2x | 12.555 | 12.583 |
| 1024 | P1 | 26.041 | 25.950 |
| 1024 | P2x | 38.022 | 38.041 |

