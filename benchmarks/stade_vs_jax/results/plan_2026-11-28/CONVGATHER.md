# conv_gather: the table-driven gather in the generated convolution twin, unet2 on the V100 (2026-11-29)

Job `conv-gather-1` (Slurm 2103275), one V100, float64, STADE commit 14b842a (v0.6.65, clean tree). Phase time, kernel `unet2`, host timer with a device synchronization, median of 30 calls.
Configs: C = defaults. V = C with `conv_gather = true` (variable `STADE_CONV_GATHER=1`). A = `primal_outputs = false` and `fresh_gradient = true`. W = A with `conv_gather = true`.
Files: `CONVGATHER_result.json` (the job), `CONVV1.md` (the hand edit that this keyword generates), `test/validate_conv_gather.jl` (the checks).
The JAX column is the median of the earlier job (`PLAN_transformer_adjoint_unet2_primal.md`, Case U). It is not from this job.

## Result

The gather makes the unet2 primal 21 to 28 % faster at all four sizes. The gap to JAX goes from 1.44 to 1.14 at c16_n256, from 1.40 to 1.06 at c32_n128 and from 1.27 to 0.92 at c64_n64. At c128_n32 it goes from 1.02 to 0.79. A gap below 1 means that STADE is faster than JAX.

| size | primal C (ms) | primal V (ms) | V / C | JAX primal (ms) | gap C | gap V | adjoint C (ms) | adjoint V (ms) | V / C |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| c16_n256 | 2.514 | 1.992 | 0.792 | 1.751 | 1.44 | 1.14 | 13.264 | 12.751 | 0.961 |
| c32_n128 | 2.238 | 1.703 | 0.761 | 1.602 | 1.40 | 1.06 | 8.002 | 7.453 | 0.931 |
| c64_n64 | 2.440 | 1.767 | 0.724 | 1.919 | 1.27 | 0.92 | 6.667 | 5.977 | 0.896 |
| c128_n32 | 3.154 | 2.428 | 0.770 | 3.082 | 1.02 | 0.79 | 7.134 | 6.419 | 0.900 |

The adjoint of unet2 recomputes the forward convolutions, so it also gets faster (4 to 10 %). The plan required that the adjoint stays within 2 % of config C at all four sizes. It does, in the good direction.

Config A against config W (the best opt-in setting of the benchmark kit with the gather):

| size | primal A (ms) | primal W (ms) | W / A | adjoint A (ms) | adjoint W (ms) | W / A |
|---|---:|---:|---:|---:|---:|---:|
| c16_n256 | 2.527 | 1.996 | 0.790 | 13.248 | 12.732 | 0.961 |
| c32_n128 | 2.258 | 1.690 | 0.748 | 7.995 | 7.441 | 0.931 |
| c64_n64 | 2.442 | 1.766 | 0.723 | 6.653 | 5.967 | 0.897 |
| c128_n32 | 3.154 | 2.428 | 0.770 | 7.119 | 6.403 | 0.899 |

## What changes in the generated code

Every convolution twin of unet2 is changed. The script has 123 twins. 120 of them are twins of the 20 convolution kernels (10 in the primal function and 10 in the forward part of the adjoint program, 6 tile variants each). The other 3 are twins of the final 1 x 1 layer, which is a plain product with no window. They stay as before. The twin has two changes:

1. The weight index is `rest + (k - 1)` plus a constant. The old index decoded k into the channel and the two window offsets. The new index is valid when the weights are stored as `[oc][ci][ky][kx]`. A test with another weight layout keeps the old index.
2. The input index is `C * div(k - 1, 9) + table[mod(k - 1, 9) * TN + column]`. Each block builds the table at the start: for each window offset and each column of its tile, it computes the clamped and upsampled position of the source pixel. The table is in shared memory (Float64). The table costs 4608 bytes for one source and 9216 bytes for two sources at a tile width of 64.

The default output does not change: 12 generated scripts (unet2, transformer_block, mlp3 for the configs C, A, M and Q) are byte-identical to v0.6.64.

## Correctness

- GPU, tiny size: the primal differs from the CPU by 2.1e-16 and the gradient by 3.6e-15 for config V and W (limit 1e-10). The values for config C are 2.1e-16 and 3.1e-15.
- GPU, the four benchmark sizes: the checksums of the gradient (sum, sum of absolute values, sum of squares) differ between config C and config V by 1.9e-15 or less (relative). The number of nonzero gradient elements and the number of changed output elements are equal. The benchmark runner does not compare the benchmark sizes with the CPU, so this is a comparison between two GPU runs.
- CPU shim: 7 convolution sources (one source, two sources, two weight layouts that are not linear) and every tile variant. The outputs of the twins with and without the gather are equal to 0.0 (the order of the sums does not change). The difference to the plain kernel is 2.1e-14 or less.
- `test/validate_conv_gather.jl`: 23 sabotage edits of the generator. A first run did not catch 4 of them. I added a weight layout with whole-number coefficients that are not the strides, a larger `cmin` for the tile-count check and a check of `stade_cuda`. All 23 are caught now.

## Limits

- One job, one GPU. The JAX values come from an earlier job.
- Only the time of the primal and the adjoint is measured. I did not measure the memory. The tables use shared memory only (no change of the device memory).
- The gather is for Float64 only. With `precision = Float32` it is off, because a Float32 table cannot hold an index of 2^24 or more.
- The tables use 4608 or 9216 bytes of shared memory for each block. I did not measure the effect on the occupancy of each tile variant. The micro-benchmark `CONVV1.md` shows the gain for each tile.
- The twin keeps the plain kernel for a convolution whose weights are not `[oc][ci][ky][kx]`. It keeps the old input index when the channel coefficient reads the pixel.
- The adjoint twins of the convolution (the products with atomic adds) are not changed.
- The offset of 0.87 between the micro-benchmark and the trace (see `CONVMB.md`) is still not explained.

## Decision for the owner

The keyword is off by default, so the output of every existing model is the same. The measured gain is large (up to 28 % of the unet2 primal). The checks on the CPU shim pass (`validate_conv_gather.jl`, `validate_conv_contraction.jl`). I did not run the GPU corpus gate with the gather on. To make `conv_gather` the default, run that gate first (`results/corpus_2026-11-27`). Then decide if the default output of every convolution may change.
