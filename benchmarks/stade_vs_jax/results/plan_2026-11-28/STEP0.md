# Step 0 of `PLAN_transformer_adjoint_unet2_primal.md` (no GPU, 2026-11-28)

Source: `work/full3/C/transformer_block.cuda.f1.jl` and `work/full3/C/unet2.cuda.f1.jl` (configuration C). Sizes: transformer d1024_T1024 (tt = 1024, d = 1024, nh = 16, dh = 64, dff = 4096, d3 = 3072). GFLOP = 2 M N K (my arithmetic from the shapes in the code). Nothing here is timed.

## Case T: launches of the adjoint function `transformer_block_b_cuda`

The function holds 13 `CUDA.CUBLAS.gemm!` sites and 8 tiled launches. The counts match the profile PROF3 (13 cuBLAS kernels, 8 tiled products). Each cuBLAS site is guarded by `M*N*K >= 6.7108864e7`.

| # | Part | Product | Type | M x N x K (batch) | GFLOP |
|---|---|---|---|---|---:|
| F1 | forward sweep | qkv = wqkv xn1 | cuBLAS N,N | 3072 x 1024 x 1024 | 6.44 |
| F2 | forward sweep | scores (`_4_t`) | tiled | 1024 x 1024 x 64 (16 heads) | 2.15 |
| F3 | forward sweep | att = P V (`_6_t`) | tiled | 1024 x 64 x 1024 (16 heads) | 2.15 |
| F4 | forward sweep | wo att | cuBLAS N,N | 1024 x 1024 x 1024 | 2.15 |
| F5 | forward sweep | s = w1 xn2 | cuBLAS N,N | 4096 x 1024 x 1024 | 8.59 |
| F6 | forward sweep | w2 hmid | cuBLAS N,N | 1024 x 1024 x 4096 | 8.59 |
| A1 | adjoint | w2: dhmid | cuBLAS T,N | 4096 x 1024 x 1024 | 8.59 |
| A2 | adjoint | w2: dw2 | cuBLAS N,T | 1024 x 4096 x 1024 | 8.59 |
| **A3** | adjoint | **w1: s again** (scratch zero-filled, beta = 1) | cuBLAS N,N | 4096 x 1024 x 1024 | 8.59 |
| A4 | adjoint | w1: dxn2 | cuBLAS T,N | 1024 x 1024 x 4096 | 8.59 |
| A5 | adjoint | w1: dw1 | cuBLAS N,T | 4096 x 1024 x 1024 | 8.59 |
| A6 | adjoint | wo: datt | cuBLAS T,N | 1024 x 1024 x 1024 | 2.15 |
| A7 | adjoint | wo: dwo | cuBLAS N,T | 1024 x 1024 x 1024 | 2.15 |
| **A8** | adjoint | **att-type product again** (`_17_f_t`, scratch tt*d zero-filled) | tiled | tt x d outputs, K = 1024 | 2.15 |
| A9 | adjoint | `_17_t1` | tiled | same size | 2.15 |
| A10 | adjoint | `_17_t2` | tiled | same size | 2.15 |
| **A11** | adjoint | **scores-type product again** (`_19_f_t`, scratch nh*tt*tt zero-filled) | tiled | nh*tt*tt outputs, K = 64 | 2.15 |
| A12 | adjoint | `_19_t1` | tiled | same size | 2.15 |
| A13 | adjoint | `_19_t2` | tiled | same size | 2.15 |
| A14 | adjoint | qkv: dxn1 | cuBLAS T,N | 1024 x 1024 x 3072 | 6.44 |
| A15 | adjoint | qkv: dwqkv | cuBLAS N,T | 3072 x 1024 x 1024 | 6.44 |

Totals (my arithmetic): cuBLAS 85.9 GFLOP, tiled 17.2 GFLOP, all 103.1 GFLOP.

### Finding T-0: the adjoint recomputes three forward products

- A3 repeats F5. The forward sweep computes `s` into a scratch array, applies the epilogue kernel `_10_fa!`, then frees the scratch (`CUDA.unsafe_free!`). The adjoint allocates a zero-filled scratch of 33.5 MB and runs the product again.
- A8 and A11 are the `_f_t` kernels of two attention products. They write a zero-filled scratch of 8.4 MB (tt*d) and 134 MB (nh*tt*tt). The comment in `cgen_adjoint_contraction_` says: "the adjoint kernel recomputes the forward value". Whether their values equal the forward `att` and `sc` arrays is not checked.
- The three recomputed products hold 12.9 GFLOP, or 12.5 % of the work. At the mean rate of the profile (103.1 GFLOP in 23.9 ms = 4.3 TFLOP/s) they cost about 3.0 ms, plus about 0.2 ms for the three zero-fills (176 MB at 900 GB/s). This is my arithmetic, not a measurement. The kernel-time gap to JAX in PROF3 is 7.3 ms.
- Whether JAX recomputes the same products is not known. JAX launches 17 GEMM kernels and STADE launches 13 cuBLAS and 8 tiled (21).

Consequence for the plan: hypothesis T1 has support in the source. Route T-B and owner decision 2 are now concrete: the stored values would be 33.5 + 8.4 + 134 = 176 MB at d1024 (if the forward arrays can serve). Step 1 gives the measured time of A3, A8 and A11.

## Case U: the primal function `unet2_cuda`

The function launches 13 kernel families in a fixed order. By position they are:

| Kernel | Layer | Type |
|---|---|---|
| 1, 2 | c0 to c, c to c (side n) | convolution (twin chain or plain) |
| 3 | pool to n/2 | plain |
| 4, 5 | c to 2c, 2c to 2c (n/2) | convolution |
| 6 | pool to n/4 | plain |
| 7, 8 | 2c to 4c, 4c to 4c (n/4) | convolution |
| 9 | up and concat, (4c+2c) to 2c (n/2) | convolution (reads two inputs) |
| 10 | 2c to 2c (n/2) | convolution |
| 11 | up and concat, (2c+c) to c (n) | convolution (reads two inputs) |
| 12 | c to c (n) | convolution |
| 13 | final 1 x 1, c to co | plain, or cuBLAS (`_13_fa`) |

The mapping of kernel number to layer follows the order of the launches. I did not check each kernel argument list against the layer.

Only 2 kernels are not convolutions (the two pools). The bias and activation are inside the convolution kernels (the kernels take `bs` and `bo`). So hypothesis U3 (many non-convolution kernels) is weak. The primal has 13 kernel launches, plus a fill per cuBLAS scratch if used.

The cuBLAS site of kernel 13 needs `co * n * n * c >= 6.7108864e7`. At the four sizes the product is 0.39 to 3.1 million. So it never runs (my arithmetic), and kernel 13 runs as a plain kernel.

### Twin chosen by the arithmetic tests of the chain (`twin_select.py`)

The test `CUDA.maxthreads(...) >= 256` is assumed true. It depends on the compiled kernel and Step 1 checks it. `plain` means no twin test passes. Kernel names: `m16`/`m32` = 16 or 32 rows, `g32` = 32 x 32 tiles, `t` = 64 x 64 tiles.

| Size | k1 | k2 | k4 | k5 | k7 | k8 | k9 | k10 | k11 | k12 | k13 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| c16_n256 | m16 | m16 | m32 | m32 | t | t | m32 | m32 | m16 | m16 | plain |
| c32_n128 | m32 | m32 | t | t | g32 | g32 | t | t | m32 | m32 | plain |
| c64_n64 | t | t | g32 | g32 | g32 | g32 | g32 | g32 | t | t | plain |
| c128_n32 | g32 | g32 | g32 | g32 | plain | plain | g32 | g32 | g32 | g32 | plain |

Notes:
- The kernel numbers on the columns are those of the code (3 and 6 are the pools).
- At c128_n32, kernels 7 and 8 (the 8 x 8 pixel feature map) fall to the plain kernel.
- Every size has a different mix of twins. A small channel count uses the row-tile twins.

## Gate

Every transformer launch and every unet2 kernel has a shape or a type. T1 gains weight (finding T-0). U3 loses weight. Step 1 measures the times.
