# Steps 1 and 2 of `PLAN_transformer_adjoint_unet2_primal.md` (2026-11-28)

Job PLAN_STEP1: Slurm 2102700 on krakengpu1.cluster, V100, 717 s, 13 runs, STADE commit e7ba05472 (clean), kit 394fe52dbc1408e6.
Each run records 3 calls under `nsys` with `cuda_gpu_trace`. The tables use the middle call. Files: `STEP1_trace.json` (result), `TRACE.md` (every launch), `UNET2_LAYERS.md` (per layer), `transformer_decomp.md`, `plan_step1.tsv`, `versions_step1.json`.
Rebuild: `python3 cluster/trace_report.py`, `cluster/unet2_layers.py` and `cluster/transformer_decomp.py` with `--results results/plan_2026-11-28/STEP1_trace.json`.
Times are kernel durations under the profiler, so they differ a little from the benchmark timers. The product labels F1 to A15 map the large launches, in launch order, to `STEP0.md` (checked: 21 large launches for config C, 20 for config A).

## Case T: transformer_block adjoint, d1024_T1024

### Time of each product (STADE C)

| Product | us | TFLOP/s | Product | us | TFLOP/s |
|---|---:|---:|---|---:|---:|
| F1 qkv | 1300 | 4.95 | A6 wo datt | 477 | 4.51 |
| F2 scores (tiled) | 645 | 3.33 | A7 wo dwo | 464 | 4.64 |
| F3 att (tiled) | 728 | 2.95 | **A8 att-type AGAIN (tiled)** | 682 | 3.15 |
| F4 wo | 460 | 4.68 | A9 17_t1 (tiled) | 539 | 3.99 |
| F5 s = w1 xn2 | 1717 | 5.00 | A10 17_t2 (tiled) | 587 | 3.66 |
| F6 w2 | 1407 | 6.11 | **A11 scores-type AGAIN (tiled)** | 562 | 3.83 |
| A1 w2 dhmid | 1753 | 4.90 | A12 19_t1 (tiled) | 554 | 3.88 |
| A2 w2 dw2 | 1576 | 5.45 | A13 19_t2 (tiled) | 572 | 3.76 |
| **A3 s AGAIN** | 1739 | 4.94 | A14 qkv dxn1 | 1093 | 5.89 |
| A4 w1 dxn2 | 1424 | 6.03 | A15 qkv dwqkv | 1315 | 4.90 |
| A5 w1 dw1 | 1731 | 4.96 | | | |

### Where the kernel time goes (us per call)

| group | STADE C | STADE A | JAX |
|---|---:|---:|---:|
| kernel sum | 24152 | 22629 | 18062 |
| dense products, once each (11) | 13309 | 13235 | 12892 |
| dense product again (A3) | 1739 | 1746 | - |
| forward w2 product (F6) | 1407 | 0 | - |
| attention products, once each (6) | 3625 | 3622 | 2738 |
| attention-type products again (A8, A11) | 1243 | 1237 | - |
| zero-fills of the three repeats | 204 | 204 | - |
| other kernels | 2626 | 2585 | 2431 |

STADE launches 11 dense products once each (F6 and A3 are counted apart). JAX launches 11 dense and 6 batched attention products. This is the minimal set, so JAX shows no repeated product.

Gap of STADE A to JAX: 4567 us. Parts:

| part | us | share |
|---|---:|---:|
| 3 repeated products and their zero-fills (1746 + 1237 + 204) | 3187 | 70 % |
| attention products once each (STADE tiled 604 us each, JAX batched cuBLAS 456 us each) | 884 | 19 % |
| dense products once each | 343 | 8 % |
| other kernels | 154 | 3 % |

STADE C pays the forward w2 product F6 (1407 us) in addition. The primal output needs it. JAX has 11 dense launches, so it does not compute it (my reading: XLA removes the primal output that the benchmark does not return).

Wall time at d1024 (FULLT4/FULL jobs): STADE A 20.97 ms, JAX 17.44 ms, gap 3.53 ms. The repeats take 3.19 ms of kernel time.

### Verdicts on the hypotheses

| # | Verdict | Evidence |
|---|---|---|
| T1 repeated products | **Confirmed.** Largest part of the gap. | Three products repeat in the adjoint (A3, A8, A11) and cost 3.19 ms with their zero-fills. JAX launches no repeat. |
| T2 tiled attention slower than cuBLAS | **Confirmed, second in size.** | STADE tiled 3.3 to 4.0 TFLOP/s (A8 and F3 lower). JAX batched cuBLAS 4.7 TFLOP/s (about 456 us for 2.15 GFLOP). Gap 884 us for the 6 products. |
| T3 cuBLAS call slower than JAX | **Small.** | The 11 dense products take 13235 us (STADE A) against 12892 us (JAX): +343 us (2.7 %). Same kernel names (`volta_dgemm_128x64`), JAX uses `64x64` for some shapes. |
| T4 other kernels | **Noise level.** | +154 us. |

## Case U: unet2 primal

### Totals per call (us)

| size | STADE all | STADE 10 conv | STADE other (2 pools + 1 x 1) | STADE idle in the span | JAX all | JAX 10 conv | JAX other (16 kernels) | conv ratio | all ratio | host-timer gap C |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| c16_n256 | 2604 | 2557 | 46 | 12 | 1659 | 1412 | 247 | 1.81 | 1.57 | 1.44 |
| c32_n128 | 2302 | 2279 | 23 | 12 | 1236 | 1120 | 116 | 2.04 | 1.86 | 1.41 |
| c64_n64 | 2535 | 2514 | 22 | 12 | 1654 | 1583 | 71 | 1.59 | 1.53 | 1.27 |
| c128_n32 | 3308 | 3281 | 28 | 12 | 2704 | 2649 | 55 | 1.24 | 1.22 | 1.02 |

Per-layer rows are in `UNET2_LAYERS.md`.

### Findings

- The device runs the STADE primal without a gap: the 13 launches take 2604 us and the span is 2616 us at c16_n256 (12 us idle). The kernel sum is close to the benchmark timer (2.52 ms).
- JAX runs the convolutions as `implicit_convolve_dgemm` kernels, 10 per call, with a fusion kernel named `input_concatenate_fusion` and two small device copies before each (the 16 other kernels). Its other kernels cost 55 to 247 us.
- Every STADE convolution is slower than the JAX convolution for the same layer. The ratio is 1.0 to 2.4 for layers above 0.1 GFLOP. For the first layer (0.007 to 0.06 GFLOP) it is 1.2 to 5.1.
- For layers above 0.1 GFLOP that run a twin, STADE rates are nearly the same for every variant: 1.05 to 1.71 TFLOP/s (`m16_t`, `m32_t`, `t`, `g32_t`). The two plain-kernel layers at c128_n32 run at 0.64 TFLOP/s, like JAX. This is 24 % of the V100 FP64 peak.
- JAX rates vary with the layer: 1.4 to 4.0 TFLOP/s. The ratio is largest (2.0 to 2.4) where JAX reaches 3 to 4 TFLOP/s. It is smallest (1.0 to 1.3) at small feature maps where JAX falls to 0.65 to 2.0 TFLOP/s.
- Layers 7 and 9 (the skip convolutions, 0.906 GFLOP each) cost STADE 1284 us of 2604 us at c16_n256. JAX spends 666 us on them (plus 92 us in the fusion kernels before them).
- The same tile engine reaches 3.3 to 4.0 TFLOP/s on the attention products. So the convolution twin runs at about 2.5 times less per FLOP than the attention twin. The reason is not known.

### Verdicts on the hypotheses

| # | Verdict | Evidence |
|---|---|---|
| U1 convolution twins slower than JAX | **Confirmed. This is the gap.** | The 10 STADE convolutions take 2557 us against 1412 us (c16_n256). The other kernels explain none of it. |
| U2 wrong twin chosen | **Not the main cause.** | The rate changes little between twins. A comparison of variants at equal shape needs the micro-benchmark (Step 3). |
| U3 non-convolution kernels | **Refuted.** | STADE other kernels: 22 to 46 us. JAX other kernels cost more (55 to 247 us). |
| U4 idle time between launches | **Refuted.** | 12 us idle in a span of 2616 us. The host shape tests do not delay the device. |

## Step 2: ranking of the routes

Largest saving if STADE reaches the JAX value for the same work (kernel time under the profiler):

| Route | Case | Largest saving | Basis |
|---|---|---:|---|
| T-B repeated products | T | 3.19 ms (70 % of the kernel gap of config A) | A3, A8, A11 and their three zero-fills, measured |
| T-A tiled attention | T | 0.88 ms | 6 products at 604 us against 456 us |
| T-C cuBLAS call | T | 0.34 ms | 11 dense products |
| U-B convolution twin speed | U | 1.15 ms at c16_n256, 1.16 ms at c32_n128, 0.93 ms at c64_n64, 0.63 ms at c128_n32 | 10 convolutions against JAX |
| U-A twin choice | U | not separable | needs the micro-benchmark |
| U-C other kernels | U | 0 | STADE already spends less |
| U-D idle time | U | 0 | 12 us measured |

If STADE kept only the convolution saving, the unet2 primal would be about 1.5 ms at c16_n256 (JAX: 1.66 ms). This is an upper bound: it assumes the convolution twin can reach the JAX rate on every layer.

## Gate

Case T: route T-B is the largest. It needs owner decision 2 (store forward values instead of repeating the products), or a cheaper option below. Route T-A is second and needs the Step 3 micro-benchmark.
Case U: only route U-B remains. It needs the Step 3 micro-benchmark on layers 7 and 9 (and 2, 4) to find why the convolution twin reaches 1.2 to 1.7 TFLOP/s.

Options for T-B (not tested):

1. Keep the three forward results of the forward sweep (the `s` scratch of w1, and the two attention-type products) instead of freeing them. Memory: 33.5 + 8.4 + 134 = 176 MB at d1024. The adjoint then skips A3, A8 and A11. This is decision 2 of the plan.
2. If decision 2 is refused, remove only the zero-fills (204 us): use an uninitialised scratch with beta = 0 where the code allows it.

## Limits

- One job, one V100, middle call of 3 under `nsys`.
- "JAX does not repeat a product" is my reading of its launch list (11 dense and 6 batched launches, the minimal set). I did not read the JAX source of the benchmark for rematerialisation.
- The product labels follow launch order. The count matches (21 and 20), but I did not check each grid against its product.
- The mapping of unet2 kernels and JAX convolutions to layers follows launch order.
- The cause of the low convolution rate is not known. No hardware counter exists (`ncu` fails on these kernels).
