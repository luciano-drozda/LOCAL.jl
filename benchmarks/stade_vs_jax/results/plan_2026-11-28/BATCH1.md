# BATCH1: batched cuBLAS attention products on the V100

Job `batch-1` (Slurm 2103199, `krakengpu1`). STADE commit 39f822f (v0.6.63, clean tree). Phases time and mem_adjoint, transformer_block.
Configs: C default. M = primal_outputs = false and fresh_gradient = true, with STADE_KEEP_FORWARD=1. B = STADE_CUBLAS_BATCHED=1 alone. N = B with keep-forward. Q = M with STADE_CUBLAS_BATCHED=1.
Raw results: `BATCH1_result.json` (the job) and `ATTN_MB3_result.json` (the micro-benchmark). The JAX column is the median of the earlier job (`PLAN_transformer_adjoint_unet2_primal.md`, Case T).

## Micro-benchmark (attn-mb-3, microseconds)

The loop columns are one cuBLAS call for each head. The batched columns are one strided-batched call for all heads. "scores" is the QK product. "att" is the product of the scores with V.

| size | heads | scores loop | scores batched | att loop | att batched |
|---|---:|---:|---:|---:|---:|
| d512, T512 | 8 | 200.7 | 95.3 | 230.4 | 132.1 |
| d1024, T1024 | 16 | 665.6 | 452.6 | 1691.6 | 450.6 |
| d2048, T1024 | 32 | 1303.5 | 798.7 | 3097.1 | 816.1 |

The batched call is faster in every row. The gain is largest for the att product (3.8 times at d1024 and d2048).

## Adjoint time (ms, median of 30)

| size | C | B | M | N | Q | JAX | gap C | gap M | gap Q |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| d512_T512 | 3.663 | 3.711 | 3.234 | 3.253 | 3.056 | 3.362 | 1.09 | 0.96 | 0.91 |
| d1024_T1024 | 22.139 | 21.880 | 19.203 | 19.142 | 17.852 | 17.438 | 1.27 | 1.10 | 1.02 |
| d2048_T1024 | 66.746 | 66.547 | 56.257 | 59.068 | 53.875 | 52.860 | 1.26 | 1.06 | 1.02 |

Q is the best configuration at every size. Batching alone (B) gives 0.3 to 1.2 percent at d1024 and d2048. The likely reason is that the forward products are a small part of the adjoint. This was not measured. Batching on top of keep-forward (Q against M) gives a further 7 percent at d1024 and 4 percent at d2048. N (batching with keep-forward but without config A) is slower than M at d2048 (59.068 against 56.257 ms). The cause is not known.

## Primal time and gradient checksums

The primal time of Q is within 1 percent of C at d1024 and d2048 (6.081 against 6.257 ms and 18.824 against 18.930 ms). At d512 it is 5 percent lower. The gradient checksums (sum, sum of absolute values, sum of squares) of every config agree with C to 5.9e-16 or better.

## Adjoint memory (peak_exact_adjoint_mb)

| size | C | B | M | N | Q |
|---|---:|---:|---:|---:|---:|
| d512_T512 | 222.5 | 241.4 | 212.0 | 214.1 | 212.0 |
| d1024_T1024 | 1158.2 | 1300.8 | 1116.2 | 1124.6 | 1116.2 |
| d2048_T1024 | 2718.9 | 3004.1 | 2635.0 | 2651.8 | 2635.0 |

B alone costs 142 MB at d1024 and 285 MB at d2048. The cause was not checked. The extra scratch of the forward products is the likely source, because keep-forward removes it. With keep-forward (Q) the peak equals the peak of M. The stack size is 0 in every config.

## Reading

- The gap to JAX at d1024 goes from 1.27 (C) and 1.10 (M) to 1.02 (Q). At d2048 it goes from 1.26 and 1.06 to 1.02. At d512 Q is faster than JAX (0.91).
- Both routes are opt-in (STADE_KEEP_FORWARD=1 and STADE_CUBLAS_BATCHED=1). The default path is byte-identical to v0.6.62 on unet2, transformer_block, mlp3 and mlp3_push.
- The four adjoint attention products (A9, A10, A12, A13) still use the per-head loop, because the adjoint plans exclude a batch variable. A second step could batch them. The remaining 0.4 ms at d1024 is small.
