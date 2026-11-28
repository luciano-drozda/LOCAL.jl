# Plan: reduce the transformer adjoint gap on the V100

Date: 2026-11-28. Author: Claude, for Luciano Drozda.
Status: proposal. No part of this plan ran yet. Every figure comes from `results/full_2026-11-28/` and `results/profile_2026-11-27/`.

## 1. Goal

Reduce the time of the STADE adjoint of `transformer_block` against JAX. Do not change the result of any kernel.

Current state (V100, float64, adjoint, median of one job):

| Size | STADE C (ms) | STADE A (ms) | JAX (ms) | Gap C | Gap A |
|---|---:|---:|---:|---:|---:|
| d512_T512 | 3.776 | 3.585 | 3.362 | 1.12 | 1.07 |
| d1024_T1024 | 22.280 | 20.971 | 17.438 | 1.28 | 1.20 |
| d2048_T1024 | 66.841 | 61.648 | 52.860 | 1.26 | 1.17 |

STADE C is the default configuration. STADE A drops the primal outputs and starts from a fresh gradient. The values come from `results/full_2026-11-28/REPORT.md`.

The adjoint at d1024 uses 1158 MB, and the JAX adjoint uses 1242 MB. The card has 16 GB. So memory leaves room at this size. I did not measure the room at d2048.

## 2. What the data show

The profile (`results/profile_2026-11-27/`, job PROF3) covers d1024_T1024. It lists kernel time per kernel name. It does not list the launches one by one.

| Adjoint | Kernel time (ms) | Launches | cuBLAS GEMM time (ms) | Other kernels (ms) |
|---|---:|---:|---:|---:|
| STADE C | 23.9 | 41 | 16.4 (13 launches) | 7.5 (28 launches) |
| STADE A | 21.9 | 39 | 14.6 (12 launches) | 7.3 (27 launches) |
| JAX | 16.6 | 59 | 14.3 (17 launches) | 2.4 (42 launches) |

GEMM means a dense matrix product. cuBLAS is the NVIDIA library that STADE and JAX both call for it.

Two facts from the tables:

- STADE C launches 13 cuBLAS kernels of the type `volta_dgemm_128x64`. Their mean time is 1.26 ms. JAX launches 10 of this type, with a mean of 1.03 ms. The difference in total time is 6.1 ms.
- STADE generates 8 tiled products with its own kernels. Each takes 540 to 730 us, and together they take 4.86 ms. Each product is about 2.15 GFLOP. This is 42 to 57 % of the FP64 peak (7 TFLOP/s).
- JAX calls 7 kernels of the type `volta_dgemm_64x64`. Together they take 3.9 ms. Their mean is 400 us for four of them and 772 us for three.

I do not know which JAX kernels compute the attention products. I also do not know which STADE launches are dense layers. The profile lists names and not launch shapes.

### Correction of an earlier statement

I wrote earlier that the likely cause is the STADE tiled kernel for attention, which runs at half of the cuBLAS speed. The data fit that reading. The data also fit another reading.

If the six smaller JAX kernels are the attention products, STADE spends about 1 ms more than JAX on attention. It then spends about 6 ms more on the large GEMMs. In that case the large GEMMs are the main cause, and the tile shape is a small part.

I did not check either reading. Step 1 below checks them.

## 3. Hypotheses

| # | Hypothesis | What it predicts |
|---|---|---|
| H1 | The STADE adjoint computes some dense products again that JAX keeps from its forward pass. | The STADE launch list holds 3 or more large GEMMs with the shape of a forward product. |
| H2 | The STADE tiled kernels run below the cuBLAS rate for the attention products. | The 8 tiled kernels run at less than 5 TFLOP/s. A cuBLAS call for the same shape runs faster in the same job. |
| H3 | A cuBLAS call of STADE runs slower than the same call in JAX. | Two launches of the same shape differ in time. The layout, the leading dimension or the stream may differ. |
| H4 | The remaining kernels explain the rest. | STADE has 2.6 ms and JAX has 2.4 ms in the other kernels. This is the smallest difference. I treat it as noise until Step 2 says otherwise. |

H1 is a statement about the design of STADE. STADE may compute a value again in the adjoint instead of keeping it. I did not check this for the dense products.

## 4. Steps

Do the steps in order. Stop after each gate and report the result.

### Step 0. Read the generated code (no GPU, about 1 hour)

1. Open `work/full3/C/transformer_block.cuda.f1.jl` in the local work directory of the benchmark. Generate it again with `cluster/gen_stade_scripts.sh` if it is missing.
2. List every cuBLAS call and every tiled launch in the adjoint function.
3. For each one, write M, N, K, the batch count, the transposition flags and the FLOP count.
4. Compare the forward products with the adjoint products.

Output: a table of 13 cuBLAS launches and 8 tiled launches with shapes.
Gate: every launch has a shape. If the table shows repeated forward shapes, H1 gains weight.

### Step 1. Record every launch (one GPU job, about 10 minutes)

1. Run `nsys` with the report type `cuda_gpu_trace`. The earlier job used the summary report only.
2. Record three adjoint calls at d1024_T1024 for STADE C, STADE A and JAX.
3. Keep, for each launch: the kernel name, the grid, the block, the shared memory and the duration.
4. Map each launch to a product of Step 0 by its grid and duration.

Output: a table of launches with TFLOP/s for each one.
Gate: each launch of the 13 large GEMMs and each tiled launch has a product and a rate.

Use the existing job tools. The scripts for `prof_adjoint` are in `cluster/` and the results in `results/profile_2026-11-27/`.

### Step 2. Rank the routes (no GPU)

For each hypothesis, compute the largest saving in ms. Use this rule: STADE reaches the JAX time for the same product.

| Route | Largest saving | How to compute it |
|---|---|---|
| A (tiled attention, H2) | about 1 to 1.7 ms | 4.86 ms minus the JAX time for the same products, or minus 8 launches at 400 us |
| B (repeated GEMMs, H1) | up to 6 ms | the time of the STADE GEMMs without a partner in the JAX list |
| C (cuBLAS call, H3) | up to 2 ms | the difference in mean time for launches of equal shape |

The values in the table are my estimates from the profile summary. Step 1 replaces them.

Gate: choose the route with the largest saving. If the best route changes the design of STADE (see Section 6), ask the owner before Step 3.

### Step 3A. Route A: the tiled attention kernels

The code is `cgen_contraction_emit` and the functions around it in `src/STADE.jl`. A tile of 64 x 64 outputs takes one block of 16 x 16 threads, and each thread computes 4 x 4 outputs. The tile reads 16 values of the inner index at a time (`cgen_contr_tk`). The attention products have an inner length of 64 (`dh`). So the inner loop has only 4 steps.

Arithmetic for one product (nh = 16, tt = 1024, dh = 64):

- Work: 2.15 GFLOP. At 7 TFLOP/s this takes 0.31 ms.
- Output: 134 MB. At 900 GB/s this takes 0.15 ms.
- Measured: 0.54 to 0.73 ms.

The write of the output and the short inner loop may cost more than the arithmetic. I did not test this.

1. Build a micro-benchmark of one product in one job. Run the STADE tiled kernel and `CUDA.CUBLAS.gemm_strided_batched!` for the same shape and layout. Run both in the same job and in alternating order.
2. Test these variants of the existing code, one at a time:
   - prefetch off (`cgen_contraction_prefetch`)
   - the other tile layout (`STADE_TILE_LAYOUT=0`)
   - a tile of 32 rows (`cgen_contr_tm` is fixed at 64 today, so this needs a small change)
   - a larger value for `cgen_contr_tk`
3. If one variant gains 15 % or more on the micro-benchmark, make it a generator change.

### Step 3B. Route B: the repeated GEMMs

1. From Step 1, list the GEMMs of the STADE adjoint that have the shape of a forward product.
2. Find the code that causes each repeat. The candidates are the recompute of a forward value and the push and pop logic of the adjoint (`keep_push_pop = false`).
3. Test the `checkpoint` option of `stade_adjoint`. The earlier profile did not test it.
4. If a repeat is a recomputation, measure the cost of storing the value. Use the memory figures of Section 1.

This route may change what STADE stores. It is a design decision (Section 6).

### Step 3C. Route C: the cuBLAS call

1. Find the cuBLAS call in the generated host code of STADE. Write its flags, its leading dimensions and its stream.
2. Run the same shape in an isolated job with `CUDA.CUBLAS.gemm!`, with the parameters of STADE and then with the parameters of JAX.
3. Compare the mean time of equal shapes.

### Step 4. Check each change

Accept a change only if all of these hold:

- The adjoint at d1024_T1024 is faster by 5 % or more. The noise of one case is a median of 0.2 to 0.7 % and a maximum of about 5 % (`results/full_2026-11-28/DISCUSSION.md`, section 2).
- The gradient agrees with the CPU to 1e-9 or better, and the run writes the same number of elements.
- The mlp3, mlp3_push and unet2 adjoints are not slower by more than 2 %. They may use the same tiled kernels.
- The tests that touch the code pass: `test/validate_contraction.jl`, `validate_adjoint_contraction.jl`, `validate_contraction_real.jl`, `validate_conv_contraction.jl`, `validate_jacc_contraction.jl` and `validate_offload.jl`.
- The GPU corpus passes for the kernels with a contraction. Use `validate_corpus_gpu` with the default draws and with draws past one warp.
- A new guard has a test that fails when you disable the guard (rule 7 of skill-stade-dev).

Measure the time in one job. Use the alternating order of the SCAT jobs (old code, new code, repeat five times). A comparison between two jobs may hide a difference of 1 to 3 %.

## 5. Cost

| Item | Estimate |
|---|---|
| Step 0 | about 1 hour, no GPU |
| Step 1 | one job of about 10 minutes |
| Step 2 | about 30 minutes, no GPU |
| Step 3 | not known until Step 2 ends |
| Step 4 | one time job of about 20 minutes and one corpus job of 45 to 60 minutes |

Run one job at a time. Two jobs that start together may lose one submission.

## 6. Decisions for the owner

Ask the owner before any of these:

1. Calling cuBLAS for the attention products. This changes a design choice of STADE.
2. Storing forward values in the adjoint instead of recomputing them. This uses more memory and changes the contract of the stacks.
3. Which sizes matter. The report lists d512_T512, d1024_T1024 and d2048_T1024.

## 7. Limits of this plan

- One GPU model (V100), one precision (float64), one node.
- The figures for Route A, B and C are estimates from a per-name summary. Step 1 replaces them.
- A gain on the transformer may not carry to other models.
- The profile tool `ncu` failed on these kernels, so no hardware counter is available. Step 1 uses `nsys` only.
- Even a perfect Route A, B or C may not remove the full gap, because the other kernels also differ (Section 2).
