# Batched Float32 cuBLAS product for the Winograd layer (2026-12-01)

I did not change STADE. This report answers one question: what does a batched Float32 cuBLAS product need in STADE, and how much would it bring to the Winograd layer?

Data: job SGEMMB1 (Slurm 2106082, V100-PCIE-16GB, CUDA runtime 12.4, `SGEMMB1_result.json`, script `tools/sgemm_batched_mb.jl`), the nsys tables of the jobs WINO2 and WINO3 (`WINO1.md`, section 5), and a reading of `src/STADE.jl` (functions `cgen_contraction_decode`, `cgen_cublas_plan`, `cgen_cublas_batched_plan`). The recognition test is `recognition_test.jl` with the kernel `st3c.jl` (code generation only, no GPU).

## 1. What STADE does now

1. A kernel whose loop decodes the flat index in the form `col = mod(X, N) + 1`, `row = mod(div(X, N), M) + 1`, `batch = div(X, N * M) + 1` gets a batched contraction descriptor. This is the form of a nest of three independent loops, fused as the skill-stade rule 2 says. The path is not specific to attention heads. My test kernel `st3c.jl` (the 16 products of the Winograd layer as one batch of 16, with the batch index outermost) is recognized: the generated code has tiled contraction kernels with a batch in `blockIdx().z`.
2. With `cublas_batched = true` (`STADE_CUBLAS_BATCHED=1`) the forward product of such a descriptor goes to one strided-batched cuBLAS call. The generated call is `cublasDgemmStridedBatched` with the factors `1.0` and `0.0` written in the precision of the script. The function name is fixed to the Float64 routine.
3. The adjoint products (gradient of the filters and gradient of the input blocks) of a batched descriptor do not go to cuBLAS. `cgen_cublas_plan` returns `nothing` when the descriptor has a batch variable. These products stay in the STADE tiled kernels (`_t1` and `_t2` in the test). The batched path covers the forward product only. The non-batched path (the 48 `gemm!` calls of config U in `WINO1.md`) covers forward and adjoint products.

## 2. A defect found: batched cuBLAS with Float32

With `precision = Float32` and `cublas_batched = true`, STADE emits `cublasDgemmStridedBatched` on Float32 arrays (code inspection of the generated host code for `st3c.jl`). I ran this exact call on the V100 (job SGEMMB1, 256 x 128 x 128, batch 16). The call returned without an error. The result is not finite when compared with the result of `cublasSgemmStridedBatched` (the relative error is NaN or infinite). So the combination gives a silent wrong result, and no guard refuses it.

The benchmark kit does not reach this case. No Float32 config of the kit sets `STADE_CUBLAS_BATCHED`, and config Q is Float64. This is a defect of STADE, so the fix is a decision for the owner: emit the Float32 routine, or refuse the combination.

## 3. What a batched Float32 product costs on the GPU

Median of 100 runs, in us. Batch of 16 products. Shapes are the shapes of the Winograd layer (column-major form of the STADE layout). `loop` is 16 separate `sgemm` calls (the way config U runs). GPU time is the CUDA event time. Wall time adds the host cost of the call (for the batched call it is about 12 us more than the GPU time).

| Layer | Product | m | n | k | Batched GPU | Loop GPU | Batched GFLOP/s |
|---|---|---:|---:|---:|---:|---:|---:|
| n256_c16 | forward | 16384 | 16 | 16 | 115.7 | 294.9 | 1160 |
| n256_c16 | gradient of filters | 16 | 16 | 16384 | 196.6 | 334.8 | 683 |
| n256_c16 | gradient of input blocks | 16384 | 16 | 16 | 94.2 | 288.8 | 1425 |
| n128_c32 | forward | 4096 | 32 | 32 | 51.2 | 258.1 | 2621 |
| n128_c32 | gradient of filters | 32 | 32 | 4096 | 315.4 | 337.9 | 426 |
| n128_c32 | gradient of input blocks | 4096 | 32 | 32 | 53.2 | 252.9 | 2521 |
| n64_c64 | forward | 1024 | 64 | 64 | 36.9 | 269.3 | 3641 |
| n64_c64 | gradient of filters | 64 | 64 | 1024 | 93.1 | 326.7 | 1441 |
| n64_c64 | gradient of input blocks | 1024 | 64 | 64 | 38.0 | 230.4 | 3537 |
| n32_c128 | forward | 256 | 128 | 128 | 46.1 | 324.6 | 2913 |
| n32_c128 | gradient of filters | 128 | 128 | 256 | 35.8 | 328.7 | 3745 |
| n32_c128 | gradient of input blocks | 256 | 128 | 128 | 48.1 | 260.1 | 2789 |

The batched call is 1.1 to 9 times faster than the loop of 16 calls. The batched results agree with the loop to 3.5e-6 (relative) or better. The product of the gradient of the filters has a long inner length (the tiles) and a small output (channels by channels). It is the slowest per FLOP: 426 GFLOP/s at n128_c32.

## 4. Bound for the Winograd layer

This is a bound and not a measurement of a layer run. It is the sum of (a) the GPU time of the kernels of the Winograd layer that are not products (measured by nsys in job WINO2, config S) and (b) the three batched calls of table 3. It assumes that STADE would emit exactly these three calls, with no extra copy and no host cost. I did not build or run such a layer.

GPU time in us for one call (nsys for STADE and JAX, table 3 for the batched product):

| Layer | Case | Direct STADE | Winograd STADE now | Winograd with batched calls (bound) | JAX |
|---|---|---:|---:|---:|---:|
| n128_c32 | adjoint | 665 | 1244 | 595 to 667 | 152 |
| n32_c128 | adjoint | 396 | 1909 | about 190 | 130 |
| n128_c32 | primal | 147 | 329 | about 94 | 37 |
| n32_c128 | primal | 176 | 223 | about 56 | 43 |

The non-product kernels are 247 us (adjoint, n128_c32), 61 us (adjoint, n32_c128), about 43 us (primal, n128_c32) and about 10 us (primal, n32_c128). The range of 595 to 667 us at n128_c32 is with and without the 16 small accumulate kernels (`_a_`, 72 us), which a batched call could remove. I did not check this.

What the bound shows:

- At n32_c128 the Winograd layer with batched calls would be about 2 times faster than the direct form in the adjoint (190 against 396 us) and 3 times faster in the primal. It would stay 1.5 times (adjoint) and 1.3 times (primal) above JAX.
- At n128_c32 the adjoint would be at the level of the direct form (595 to 667 against 665 us), so no gain. The cause is the product of the gradient of the filters (315 us in the batched call). The primal would gain (94 against 147 us).
- I have the bound at two of the four layer sizes only (the nsys runs of WINO2). The sizes n256_c16 and n64_c64 have no bound. For n256_c16 the three products alone take 407 us, against 1350 us for the direct layer in the time phase, and the non-product kernels are not measured.
- I did not compute the effect on the whole unet2 network.

## 5. What a change in STADE would need

1. Emit the Float32 routine for a batched product (and refuse a batched product in a precision with no routine). This also removes the defect of section 2.
2. A batched cuBLAS plan for the adjoint products. `cgen_cublas_plan` refuses a batched descriptor. The adjoint product adds into an existing gradient array, so the plan needs `beta = 1` and the transposed operands, as the non-batched plan does. The tests of the generator must cover the two products and the accumulation, with the exact tangent-versus-adjoint check, in both precisions.
3. On the kit side: `conv3x3w` would write its stage 3 as the batch-outermost loop of `st3c.jl` in place of the 16 separate loops.

These changes are in the cgen stage and the design of the batched path. They are a decision for the owner.

## 6. Recommendation

The batched Float32 product would help the Winograd layer at large channel counts and not at n128_c32. Even there the layer stays 1.3 to 1.5 times above JAX in the bound. The unet2 gap is 3.8 to 4.1 times. I do not recommend the change to close the unet2 gap alone. The defect of section 2 is a reason by itself to act on item 1 (a guard or the Float32 routine).
