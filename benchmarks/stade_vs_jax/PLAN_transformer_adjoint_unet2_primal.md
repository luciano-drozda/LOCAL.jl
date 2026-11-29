# Plan: reduce the transformer adjoint gap and the unet2 primal gap on the V100

Date: 2026-11-28. Author: Claude, for Luciano Drozda.
Status: proposal. No part of this plan ran yet.
This plan replaces `PLAN_transformer_adjoint.md`. It adds the unet2 primal and one shared first step.
Every measured figure comes from `results/full_2026-11-28/` and `results/profile_2026-11-27/`. A figure marked "my arithmetic" is not a measurement.

## 1. Goal

Reduce the STADE time against JAX for two cases. Do not change the result of any kernel.

- Case T: the adjoint of `transformer_block`.
- Case U: the primal of `unet2`.

Terms used in this plan:

- Gap means the STADE time divided by the JAX time. A gap above 1 means STADE is slower.
- GEMM means a dense matrix product. cuBLAS is the NVIDIA library that computes it.
- STADE already calls cuBLAS by default. The `cublas` keyword of `stade_gpu` is 67108864, and 0 turns it off. STADE emits `CUDA.CUBLAS.gemm!` for products that have no batch variable. The attention products have one (the heads), so STADE generates its own tiled kernels for them.
- A twin is a kernel that STADE generates for a matrix-product loop or a convolution. It uses 64 x 64 output tiles or a smaller tile.
- Config C is the default STADE configuration. Config A drops the primal outputs and starts from a fresh gradient.

### Case T: transformer_block adjoint (V100, float64, median of one job)

| Size | STADE C (ms) | STADE A (ms) | JAX (ms) | Gap C | Gap A |
|---|---:|---:|---:|---:|---:|
| d512_T512 | 3.776 | 3.585 | 3.362 | 1.12 | 1.07 |
| d1024_T1024 | 22.280 | 20.971 | 17.438 | 1.28 | 1.20 |
| d2048_T1024 | 66.841 | 61.648 | 52.860 | 1.26 | 1.17 |

### Case U: unet2 primal (V100, float64, median of one job)

| Size | STADE C host timer (ms) | STADE C event timer (ms) | JAX (ms) | Gap C |
|---|---:|---:|---:|---:|
| c16_n256 | 2.5208 | 2.4154 | 1.7508 | 1.44 |
| c32_n128 | 2.2604 | 2.3270 | 1.6018 | 1.41 |
| c64_n64 | 2.4404 | 2.3299 | 1.9195 | 1.27 |
| c128_n32 | 3.1551 | 3.0441 | 3.0824 | 1.02 |

The source is `results/full_2026-11-28/REPORT.md`, section 1.

The host timer and the event timer of STADE differ by 5 % or less at every size. So the gap does not come from the host timer alone.

## 2. What the data show

### Case T

The profile job PROF3 covers d1024_T1024. It lists the kernel time of each kernel name. It does not list the launches one by one.

| Adjoint | Kernel time (ms) | Launches | cuBLAS GEMM time (ms) | Other kernels (ms) |
|---|---:|---:|---:|---:|
| STADE C | 23.9 | 41 | 16.4 (13 launches) | 7.5 (28 launches) |
| STADE A | 21.9 | 39 | 14.6 (12 launches) | 7.3 (27 launches) |
| JAX | 16.6 | 59 | 14.3 (17 launches) | 2.4 (42 launches) |

Facts from the profile:

- STADE C launches 13 cuBLAS kernels of the type `volta_dgemm_128x64`. Their mean time is 1.26 ms. JAX launches 10 of this type, with a mean of 1.03 ms.
- STADE generates 8 tiled products. Each takes 540 to 730 us. Together they take 4.86 ms. Each product is about 2.15 GFLOP.
- JAX launches 7 kernels of the type `volta_dgemm_64x64`. Together they take 3.9 ms.

I do not know which JAX kernels compute the attention products. I do not know which STADE launches are dense layers. The two readings of the data are:

- The tiled attention kernels cause most of the gap. They run at 42 to 57 % of the FP64 peak.
- The large GEMMs cause most of the gap. STADE spends about 6 ms more than JAX on them.

I did not check either reading. Step 1 checks both.

### Case U

The primal of unet2 has 11 convolutions. They are listed below with their size at c = 16. The values are my arithmetic from `kernels/nn/unet2.jl`.

| Layer | Channels in to out | Side | GFLOP at c16_n256 |
|---|---|---|---:|
| 1 | c0 to c | n | 0.06 |
| 2 | c to c | n | 0.30 |
| 3 | c to 2c | n/2 | 0.15 |
| 4 | 2c to 2c | n/2 | 0.30 |
| 5 | 2c to 4c | n/4 | 0.15 |
| 6 | 4c to 4c | n/4 | 0.30 |
| 7 | 4c + 2c to 2c | n/2 | 0.91 |
| 8 | 2c to 2c | n/2 | 0.30 |
| 9 | 2c + c to c | n | 0.91 |
| 10 | c to c | n | 0.30 |
| 11 | c to co (1 x 1) | n | 0.01 |

The two convolutions after a skip connection (layers 7 and 9) hold 49 % of the work.

My arithmetic gives these results:

| Size | Work (GFLOP) | Time at 7 TFLOP/s (ms) | STADE rate (TFLOP/s) | JAX rate (TFLOP/s) |
|---|---:|---:|---:|---:|
| c16_n256 | 3.68 | 0.52 | 1.46 | 2.11 |
| c32_n128 | 3.68 | 0.52 | 1.62 | 2.28 |
| c64_n64 | 3.68 | 0.52 | 1.49 | 1.90 |
| c128_n32 | 3.68 | 0.52 | 1.15 | 1.18 |

The work is within 3.63 to 3.69 GFLOP at all four sizes. The rate is the work divided by the host timer.

Three facts follow:

- STADE and JAX both run far below the FP64 peak. At c128_n32 both run at about 1.2 TFLOP/s.
- The gap grows as the channel count falls and the image grows. The gap is 1.02 at c = 128 and 1.44 at c = 16.
- The unet2 adjoint does not show the same pattern. STADE is 9 to 14 % faster than JAX at three sizes. It is 17 % slower at c16_n256.

What the generated code does (`work/full3/C/unet2.cuda.f1.jl`, function `unet2_cuda`):

- The function holds 79 launch sites. Each convolution has a chain of up to 6 twin variants and one plain kernel.
- The chain tests the shape at run time. The variants are: 16 or 32 columns (`_n16_t`, `_n32_t`), 16 or 32 rows (`_m16_t`, `_m32_t`), 64 x 64 tiles (`_t`) and 32 x 32 tiles (`_g32_t`).
- Each test also calls `CUDA.maxthreads(@cuda(launch = false, ...))`. This test reads a property of the compiled kernel. It may cost host time on each call. I did not measure this cost.
- A comment in `src/STADE.jl` (above `cgen_contraction_conv`) states that the forward twin is correct and runs at the speed of the plain kernel. The comment also states that the adjoint twins run 2.5 to 5 times faster than the plain kernels. I did not repeat this measurement in this session.

I never profiled the unet2 primal. I do not know which twin runs at each size. I do not know how much time the other kernels take. The other kernels are the pooling, the upsampling, the concatenation, the bias and the activation.

I do not know the cause of the gap in Case U. Step 1 finds it.

## 3. Hypotheses

### Case T

| # | Hypothesis | What it predicts |
|---|---|---|
| T1 | The STADE adjoint computes some dense products again that JAX keeps from its forward pass. | The STADE launch list holds 3 or more large GEMMs with the shape of a forward product. |
| T2 | The STADE tiled kernels run below the cuBLAS rate for the attention products. | The 8 tiled kernels run at less than 5 TFLOP/s. A cuBLAS call of the same shape runs faster in the same job. |
| T3 | A cuBLAS call of STADE runs slower than the same call in JAX. | Two launches of the same shape differ in time. The layout, the leading dimension or the stream may differ. |
| T4 | The remaining kernels explain the rest. | STADE has 2.6 ms and JAX has 2.4 ms in the other kernels. I treat this as noise until Step 2 says otherwise. |

### Case U

| # | Hypothesis | What it predicts |
|---|---|---|
| U1 | The convolution twins run below the JAX convolution kernels. The forward twin has the speed of the plain kernel (see Section 2). | The STADE convolution kernels reach less than 2 TFLOP/s. The two skip-connection layers take the largest share. |
| U2 | At small channel counts the run-time chain picks a twin whose tile is wrong for the shape. | The kernel name in the trace differs from the best twin in a micro-benchmark of the same layer. |
| U3 | The kernels that are not convolutions take a large share. They add extra passes over the activations. | The sum of these kernels is 0.3 ms or more at c16_n256. The activations are 59 MB at this size (my arithmetic). |
| U4 | The idle time between launches takes a large share. The shape tests of the chain may add host time. | The span from the first launch to the last launch is larger than the sum of the kernel times by 10 % or more. |

Each hypothesis may be false. More than one may be true.

## 4. Steps

Do the steps in order. Stop after each gate and report the result.

### Step 0. Read the generated code (no GPU, about 2 hours)

1. Open `work/full3/C/transformer_block.cuda.f1.jl` and `work/full3/C/unet2.cuda.f1.jl`. Generate them again with `cluster/gen_stade_scripts.sh` if they are missing.
2. For the transformer adjoint, list every cuBLAS call and every tiled launch. Write M, N, K, the batch count, the transposition flags and the FLOP count.
   The generated file `transformer_block.cuda.f1.jl` holds 17 `CUDA.CUBLAS.gemm!` sites. Write which sites are in the forward part and which are in the adjoint.
   Check the `cublas` threshold. Write which products fall below it and run as tiled kernels for that reason.
3. Compare the forward products with the adjoint products (hypothesis T1).
4. For `unet2_cuda`, list the 11 convolutions. Write M, N and K for each one at the four sizes. For a convolution, M is the output channels, N is the pixels and K is 9 times the input channels.
5. For each convolution and size, evaluate the arithmetic tests of the twin chain. Write the twin that each test selects first.
6. List every kernel in `unet2_cuda` that is not a convolution. Write what it does.

The test `CUDA.maxthreads(...) >= 256` depends on the compiled kernel. Mark it as unknown in this step.

Output: a table of launches with shapes for Case T, and a table of layers with the expected twin for Case U.
Gate: every launch and layer has a shape. If the transformer table shows forward shapes in the adjoint, T1 gains weight.

### Step 1. Record every launch (one GPU job, about 20 minutes)

This step serves both cases. It needs one change to `cluster/prof_cmd.sh`. The script now writes `cuda_gpu_kern_sum`. Add the report `cuda_gpu_trace` as a second output file. The existing summary stays.

Record 3 calls of each run between `cuProfilerStart` and `cuProfilerStop`, as in job PROF3.

| Run | Phase | Config |
|---|---|---|
| transformer_block d1024_T1024 | `prof_adjoint` | STADE C, STADE A, JAX |
| unet2 c16_n256, c32_n128, c64_n64, c128_n32 | `prof_primal` | STADE C, JAX |

Optional: add the unet2 adjoint at c16_n256 for STADE C and JAX. The adjoint gap is 1.17 there. The cost is two more runs.

For each launch, keep the kernel name, the grid, the block, the shared memory, the start time and the duration.

Compute these values for each run:

- the sum of the kernel durations
- the span from the first start to the last end
- the idle time, which is the span minus the sum
- the time per kernel family (convolution twin, plain kernel, cuBLAS, other)

Output: for Case T, a table of launches with a rate in TFLOP/s for each. For Case U, a table per size with the time per layer and the idle time.
Gate: each large launch has a product or a layer, and a rate. The idle time is known for every run.

The gate for U1 to U4 is simple. Each hypothesis predicts a number in Section 3. Read the number from the tables.

### Step 2. Rank the routes (no GPU, about 1 hour)

For each true hypothesis, compute the largest saving in ms. Use this rule: STADE reaches the JAX time for the same work.

| Route | Largest saving | How to compute it |
|---|---|---|
| T-A: tiled attention | about 1 to 1.7 ms at d1024 | 4.86 ms minus the JAX time for the same products |
| T-B: repeated GEMMs | up to 6 ms at d1024 | the time of STADE GEMMs without a partner in the JAX list |
| T-C: cuBLAS call | up to 2 ms at d1024 | the difference in mean time for launches of equal shape |
| U-A: twin choice | not known | the time of the chosen twin minus the time of the best twin, per layer |
| U-B: twin speed | not known | the time of the convolution kernels minus the time at 2 TFLOP/s |
| U-C: other kernels | not known | the sum of the kernels that are not convolutions |
| U-D: idle time | not known | the idle time from Step 1 |

The values for Case T are my estimates from the profile summary. Step 1 replaces them. The values for Case U do not exist yet.

Gate: choose the route with the largest saving for each case. If a route changes the design of STADE (see Section 6), ask the owner before Step 3.

### Step 3. Build and test the micro-benchmark (one GPU job, about 20 minutes)

Both cases use the code of `cgen_contraction_emit`. One micro-benchmark serves both. It runs one product or one convolution layer in isolation.

1. For Case T, run one attention product (nh = 16, tt = 1024, dh = 64). Run the STADE tiled kernel and `CUDA.CUBLAS.gemm_strided_batched!` for the same shape and layout.
2. For Case U, run layers 7 and 9 at c16_n256 and c32_n128. Run each available twin and the plain kernel, one at a time. Force each twin with a direct launch, not with the chain.
3. Run all variants in one job, in alternating order, five times each.

Gate: the micro-benchmark reproduces the kernel time of Step 1 to within 10 %. If it does not, stop and find the cause.

### Step 4A. Case T routes

Route T-A (tiled attention). The code is `cgen_contraction_emit` and the functions around it in `src/STADE.jl`. A tile of 64 x 64 outputs takes one block of 16 x 16 threads. Each thread computes 4 x 4 outputs. The tile reads 16 values of the inner index at a time (`cgen_contr_tk`). The attention products have an inner length of 64. So the inner loop has 4 steps.

Arithmetic for one product (my arithmetic):

- Work: 2.15 GFLOP. At 7 TFLOP/s this takes 0.31 ms.
- Output: 134 MB. At 900 GB/s this takes 0.15 ms.
- Measured: 0.54 to 0.73 ms.

Test these variants, one at a time:

- prefetch off (`cgen_contraction_prefetch`)
- the other tile layout (`STADE_TILE_LAYOUT=0`)
- a tile of 32 rows (`cgen_contr_tm` is 64 today, so this needs a small change)
- a larger value for `cgen_contr_tk`

If one variant gains 15 % or more on the micro-benchmark, make it a generator change.

Route T-B (repeated GEMMs).

1. List the GEMMs of the STADE adjoint that have the shape of a forward product.
2. Find the code that causes each repeat. The candidates are the recompute of a forward value and the push and pop logic of the adjoint (`keep_push_pop = false`).
3. Test the `checkpoint` option of `stade_adjoint`. The earlier profile did not test it.
4. If a repeat is a recomputation, measure the cost of storing the value.

This route may change what STADE stores. It is a design decision (Section 6).

Route T-C (cuBLAS call).

1. Find the cuBLAS call in the generated host code. Write its flags, its leading dimensions and its stream.
2. Run the same shape with `CUDA.CUBLAS.gemm!`, with the parameters of STADE and then with the parameters of JAX.
3. Compare the mean time of equal shapes.

### Step 4B. Case U routes

Route U-A (twin choice). If the trace shows that the chain picks a twin that is not the fastest, change the test order or the tests. The tests are in the code near `cgen_contraction_rowtiles`, `cgen_contraction_gridtiles` and `cgen_contraction_narrow_limit`. The threshold of 160 tiles made c32_n128 slower in an earlier test (618 us against 549 us for the largest skip convolution). So test every change on the adjoint also.

Route U-B (twin speed). The forward twin runs at the speed of the plain kernel (Section 2). A convolution gathers a window of the input. The adjoint twins gain more than the forward twin. The reason is not known. Compare the generated text of the forward twin with the text of an adjoint twin for the same layer. Then test one change at a time on the micro-benchmark of Step 3:

- a different tile layout for the window load
- a different value of `cgen_contr_tk` for layers with K = 9 times the input channels
- a 32-row tile for the layers with 32 or fewer output channels (`cgen_contraction_rowtiles`)

If one variant gains 15 % or more on layers 7 and 9, make it a generator change.

Route U-C (other kernels). If the other kernels take 0.3 ms or more at c16_n256, list each one. Test two changes: fuse the bias and the activation into the convolution epilogue, and write the concatenation in place. The skill-stade rules about loop fusion apply to the kernel text. Check the generated code, not only the result.

Route U-D (idle time). If the idle time is 10 % or more of the span, find its source. The candidates are the `CUDA.maxthreads` tests and the host work before each launch. Test a version that computes the choice once for each shape and keeps it. Do not store state in a global constant (rule 3 of skill-stade-dev). Keep the choice in a value that the generated function receives or computes at its start.

### Step 5. Check each change

Accept a change only if all of these hold:

- The target case is faster by 5 % or more. For Case T, use d1024_T1024. For Case U, use c16_n256 and c32_n128. The noise of one case is a median of 0.2 to 0.7 % and a maximum of about 5 % (`results/full_2026-11-28/DISCUSSION.md`, section 2).
- The gradient (Case T) and the primal output (Case U) agree with the CPU to 1e-9 or better. The run writes the same number of elements.
- These cases are not slower by more than 2 %: the unet2 adjoint at all four sizes, the transformer primal, mlp3 and mlp3_push. They use the same generator code.
- The tests that touch the code pass: `test/validate_contraction.jl`, `validate_adjoint_contraction.jl`, `validate_contraction_real.jl`, `validate_conv_contraction.jl`, `validate_jacc_contraction.jl` and `validate_offload.jl`.
- The GPU corpus passes for the kernels with a contraction. Use `validate_corpus_gpu` with the default draws and with draws past one warp. `idm_dup_write` fails by design.
- A new guard has a test that fails when you disable the guard (rule 7 of skill-stade-dev).

Measure the time in one job. Use the alternating order of the SCAT jobs (old code, new code, repeat five times). A comparison between two jobs may hide a difference of 1 to 3 %.

## 5. Cost

| Item | Estimate |
|---|---|
| Step 0 | about 2 hours, no GPU |
| Step 1 | one job of about 20 minutes |
| Step 2 | about 1 hour, no GPU |
| Step 3 | one job of about 20 minutes, plus the time to write the micro-benchmark |
| Step 4 | not known until Step 2 ends |
| Step 5 | one time job of about 45 minutes and one corpus job of 45 to 60 minutes |

Run one job at a time. Two jobs that start together may lose one submission.

## 6. Decisions for the owner

Ask the owner before any of these. Each decision has my recommendation and the reason. The owner decides.

### 1. Calling cuBLAS for the batched attention products

STADE calls cuBLAS today for the unbatched dense products only. The route moves the batched products to a call such as `gemm_strided_batched!`. This changes a design choice of STADE.

Recommendation: yes in principle, as an opt-in, after the micro-benchmark of Step 3.

- STADE already has the machinery. The `cublas` keyword and its threshold exist. The route extends that design.
- I do not know that the attention operands have the uniform strides that `gemm_strided_batched!` needs.
- I do not know that cuBLAS is faster for these shapes.
- Approve the route only if the micro-benchmark shows a gain of 15 % or more over the best tiled variant.
- Keep the default behaviour unchanged until the corpus and the contraction tests pass.

### 2. Storing forward values in the adjoint instead of recomputing them

This uses more memory and changes the contract of the stacks.

Recommendation: no for now.

- The decision matters only if Step 1 confirms hypothesis T1. T1 is a guess today.
- Memory leaves room at d1024. STADE uses 1158 MB of 16 GB. I did not measure d2048.
- If T1 holds, approve a new opt-in keyword with an unchanged default. Do not change the stack contract silently.

### 3. Which sizes matter

Recommendation: target the sizes with the largest gaps. Use the other sizes as guards.

- Case T: accept on d1024_T1024 (gap 1.28). Check d2048_T1024 (gap 1.26) at the end. Use d512_T512 (gap 1.12) as a regression check only.
- Case U: accept on c16_n256 and c32_n128 (gaps 1.44 and 1.41). Treat c64_n64 (gap 1.27) as secondary. Use c128_n32 (gap 1.02) as a regression guard.
- The owner knows which sizes the real workloads use. The owner may overrule this recommendation.

### 4. Which case comes first

Step 1 serves both cases. Steps 3 to 5 take the cases in sequence.

Recommendation: Case U first, after Step 1.

- The routes for Case U use existing generator options. They probably need no owner decision.
- The largest possible savings for Case T need decisions 1 and 2.
- The adjoint function of unet2 holds the same forward twin variants at 10 convolution sites. If the adjoint runs the same forward kernels, the primal gap may explain part of the adjoint deficit at c16_n256. The primal gap is about 0.77 ms there, and the adjoint deficit is 1.94 ms (my arithmetic). I did not test this.
- Reverse the order if the Step 2 ranking shows that a Case T route saves much more absolute time. Route T-B, with up to 6 ms, is the example.

### 5. Changing the order of the twin chain

The generator emits the same twin variants in the primal function and in the adjoint function. I did not check whether the backward part of the adjoint uses the same chain. A change to the forward chain may reach both.

Recommendation: yes, with these limits.

- The comment in `src/STADE.jl` states that the adjoint twins run 2.5 to 5 times faster than the plain kernels. Protect them.
- Require the unet2 adjoint to stay within 2 % at all four sizes.
- Require a test for each new threshold. A threshold of 160 tiles made c32_n128 slower in an earlier test.
- Prefer a separate test for the forward chain over a reorder of the shared chain.

## 7. Limits of this plan

- One GPU model (V100), one precision (float64), one node.
- The figures for Routes T-A, T-B and T-C are estimates from a per-name summary. Step 1 replaces them.
- Case U has no trace today. The hypotheses U1 to U4 are guesses. The cause of the gap is not known.
- The rates in Section 2 for Case U are my arithmetic from the layer shapes. The kernel time of each layer is not measured.
- A gain on the transformer or on unet2 may not apply to other models.
- The profile tool `ncu` failed on these kernels, so no hardware counter is available. Step 1 uses `nsys` only.
- Even a perfect route may not remove the full gap in Case T, because the other kernels also differ (Section 2).
- The JAX convolution kernels may run in a CUDA graph. The trace may then show them in a different form. PROF3 used `--cuda-graph-trace=node` to list them.


## Status of 2026-11-29 (added after the work)

- Step 1 and Step 2: done (`results/plan_2026-11-28/STEP1_STEP2.md`).
- Route T-B (keep the forward product): done as an opt-in (`STADE_KEEP_FORWARD=1`, v0.6.62, default unchanged). The adjoint at d1024 is 7 percent faster (22.17 to 20.55 ms). With config A the gap to JAX goes from 1.19 to 1.10. The memory peak is lower. The gradient agrees to 3e-16. Tests: `test/validate_keep_forward.jl`. The GPU corpus gives 652 of 656 checks (only `idm_dup_write`). Results: `KEEP1.md`, `TILE2.md`.
- Tile parameters for the unet2 primal: no variant gives the gain (`TILE2.md`). STADE_TILE_TK = 8 gives wrong gradients at c16_n256 (cause not known).
- Route T-A' (strided-batched cuBLAS for the attention products): done as an opt-in (`STADE_CUBLAS_BATCHED=1`, v0.6.63, default unchanged). With keep-forward and config A (config Q) the adjoint at d1024 is 17.852 ms against 17.438 ms for JAX (gap 1.02). At d2048 the gap is 1.02 and at d512 it is 0.91. The gradient agrees to 5.9e-16. The memory peak equals that of config M. Tests: `test/validate_cublas_batched.jl`. Results: `BATCH1.md`. The GPU corpus (default path, v0.6.63) gives 652 of 656 checks, as before (only `idm_dup_write`): `results/corpus_2026-11-27/CORP10_v0.6.63.json`.
- Step 3 (the unet2 convolution micro-benchmark): done, see `CONVMB.md`. The twin choice is closed (at most 4 %). The window gather costs the twin 1.3 to 2.2 times the time of a dense product with the same tile (route U-B, open). Explicit im2col with cuBLAS is 2 times faster than the chain at c64_n64 and c128_n32 and no faster at c16_n256 (it needs the owner, because it adds scratch arrays and kernels). The gate (Step 1 within 10 %) is not met: the forced twins run 13 % faster than in the trace, and a cold L2 explains 2 points of it.
- Route U-B test: done, see `CONVV1.md`. A hand-edited twin with a table-driven gather and a linear weight index is 1.36 to 1.55 times faster than the generated twin on layers 7 and 9 at all four sizes (plan threshold: 1.15). The result matches the plain kernel to 5.0e-15. It closes the gap to the dense tile at c64 and c128 and beats im2col at c16. im2col stays faster at c64 and c128. The generator does not produce this variant yet.
- Route U-B in the generator: done (v0.6.65, keyword `conv_gather`, opt-in), see `CONVGATHER.md`. It covers all 10 convolutions of unet2, also the single-source ones. The unet2 primal is 21 to 28 % faster: gap to JAX 1.44 to 1.14 (c16_n256), 1.40 to 1.06 (c32_n128), 1.27 to 0.92 (c64_n64), 1.02 to 0.79 (c128_n32). The adjoint is 4 to 10 % faster. The default output is byte-identical to v0.6.64.
- Open: the GPU corpus gate with `conv_gather` on (needed before an owner decision to make it the default), and batching the four adjoint attention products (A9, A10, A12, A13).
- im2col + cuBLAS: closed by the owner (2026-11-29). Reason: deep learning models rarely use 64 or more channels, and the route adds a scratch array and two kernels to every convolution. The micro-benchmark numbers stay in `CONVMB.md`.
