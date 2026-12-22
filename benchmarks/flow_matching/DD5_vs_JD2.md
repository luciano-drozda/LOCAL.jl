# STADE and JAX on two A30 GPUs of one node

## Time per step (ms, median of the rotating blocks)

| mode | width | STADE 1 GPU | STADE 2 GPUs | JAX 1 GPU | JAX 2 GPUs | STADE efficiency | JAX efficiency | STADE 2 GPUs / JAX 2 GPUs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| weak | 128 | 1.898 | 2.372 | 0.548 | 1.031 | 0.800 | 0.531 | 2.30 |
| strong | 128 | 5.122 | 3.518 | 2.025 | 1.204 | 0.728 | 0.841 | 2.92 |
| weak | 512 | 7.390 | 9.047 | 4.371 | 4.591 | 0.817 | 0.952 | 1.97 |
| strong | 512 | 36.789 | 15.882 | 16.814 | 8.866 | 1.158 | 0.948 | 1.79 |
| weak | 1024 | 22.684 | 28.474 | 14.322 | 14.726 | 0.797 | 0.973 | 1.93 |
| strong | 1024 | 98.247 | 48.974 | 56.824 | 29.287 | 1.003 | 0.970 | 1.67 |

Efficiency of the weak mode = time of one GPU / time of two GPUs. Efficiency of the strong mode = speedup / 2.

## Memory of one GPU, weak mode, two GPUs (MB)

| width | STADE live setup | STADE exact, old (setup + one step) | JAX peak | JAX footprint | JAX peak, autotune off | STADE / JAX peak | STADE / JAX footprint |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 | 54.5 | 121.9 | 156.0 | 53.2 | 69.2 | 0.78 | 2.29 |
| 512 | 221.5 | 523.7 | 307.2 | 227.1 | 298.8 | 1.71 | 2.31 |
| 1024 | 473.5 | 1077.8 | 689.7 | 504.5 | 672.9 | 1.56 | 2.14 |

The JAX live setup of the second device reads 0.0 in these jobs (the replicated parameters reach it at the first call). The JAX peak holds the scratch space of the compiler. Name the reading with every ratio. The STADE reading is an upper bound (rule R11).

