# Route U-B test: a cheaper gather in the convolution twin (2026-11-29)

Job `conv-v1-1` (Slurm 2103270), one V100, float64. The kernels are the unet2 config C kernels of STADE v0.6.64. The test uses layers 7 and 9 at the four sizes (c16_n256, c32_n128, c64_n64, c128_n32).
Files: `CONVV1_table.md` (the table below), `CONVV1_result.json` (all times), `convv1_src/` (`make_variant.py`, the benchmark script `mb_v1.jl`, the 12 changed kernels `kernels_v1.jl.xz`).

## Result

The variant "v1" runs 1.36 to 1.55 times faster than the twin that STADE generates now. That is 26 to 35 % less time. The plan asked for 15 %. The gain is larger than the plan threshold in all 8 cases.

| tile | cases | twin / v1 |
|---|---:|---|
| n16 | 5 | 1.15 to 1.38 |
| n32 | 5 | 1.55 to 1.62 |
| m16 | 8 | 1.36 to 1.45 |
| m32 | 7 | 1.45 to 1.54 |
| g32 | 7 | 1.46 to 1.58 |
| t | 5 | 1.50 to 1.52 |

The best tile of the twin and the best tile of v1 are the same in all 8 cases. Times of the best tile for each case:

| layer | c | pixels P | rows M | best twin tile | twin (us) | best v1 tile | v1 (us) | twin / v1 | twin / v1 cold L2 | dense tile (us) | im2col (us) |
|---:|---:|---:|---:|---|---:|---|---:|---:|---:|---:|---:|
| 7 | 16 | 16384 | 32 | m32 | 462 | m32 | 320 | 1.45 | 1.44 | none | 503 |
| 9 | 16 | 65536 | 16 | m16 | 670 | m16 | 494 | 1.36 | 1.35 | none | 963 |
| 7 | 32 | 4096 | 64 | n32 | 422 | n32 | 272 | 1.55 | 1.54 | 225 | 276 |
| 9 | 32 | 16384 | 32 | m32 | 462 | m32 | 320 | 1.45 | 1.43 | none | 503 |
| 7 | 64 | 1024 | 128 | g32 | 549 | g32 | 359 | 1.53 | 1.52 | 356 | 208 |
| 9 | 64 | 4096 | 64 | n32 | 421 | n32 | 271 | 1.55 | 1.54 | 224 | 278 |
| 7 | 128 | 256 | 256 | g32 | 770 | g32 | 524 | 1.47 | 1.47 | 572 | 204 |
| 9 | 128 | 1024 | 128 | g32 | 549 | g32 | 359 | 1.53 | 1.52 | 356 | 208 |

Each time is the median of 5 rounds of 20 launches, with the order of the variants rotated in every round. The column "cold L2" repeats the ratio after a flush of 64 MB before each launch. The ratio changes by 0.01 at most, so the gain does not come from the cache.

## Comparison with the other routes

- **Dense tile.** v1 is now close to the dense product with the same tile engine. At c64 (layer 7) v1 takes 359 us and the dense tile takes 356 us. At c128 (layer 7) v1 takes 524 us and the dense tile takes 572 us. At c32 (layer 7) v1 takes 272 us and the dense tile takes 225 us (ratio 1.21). The dense kernel has no 16-row or 32-row tile, so there is no dense value for c16.
- **im2col + cuBLAS.** v1 is faster than im2col at c16 (320 us against 503 us for layer 7, 494 us against 963 us for layer 9). It is equal at c32 (272 us against 276 us). It is slower at c64 and c128 (359 us against 208 us, and 524 us against 204 us for layer 7). So v1 closes the gap exactly where im2col did not help (c16, c32).
- **Share of the primal.** Layers 7 and 9 alone save 14 to 17 % of the sum of the best forced twins over the 10 layers (319 us of 2224 us at c16, 292 us of 1833 us at c32, 340 us of 2053 us at c64, 436 us of 2961 us at c128). The sum comes from job `conv-mb-3`, and the saving comes from `conv-v1-1`. The two jobs are on the same scale, but the figure is an estimate. The other 8 layers are not changed.

## What v1 changes

`make_variant.py` edits the generated twin text with four regular-expression rules. The input is `cuda_kernel_unet2_b_9_*` and `cuda_kernel_unet2_b_11_*` (layers 7 and 9).

1. The weight index becomes linear: `wts[WO + (OC - 1) * CIN * 9 + k + 1]`. The old text computed it from a split of k.
2. The gather of the input window reads a per-block table. The table gives, for each of the 9 window offsets and each pixel of the tile, the index of the source pixel after the clamps, the upsampling and the concatenation branch. A step of k then needs one division by 9 and one table read. The old text recomputed the clamps and the branch for every loaded element.
3. Each block builds its table once, before the loop over k, and calls `sync_threads()`.
4. The shared array grows by 18 values per tile column. The extra size is 2304 bytes (n16), 4608 (n32), 9216 (m16, m32, t) and 4608 (g32).

The edit does not change the launch grid or the order of the sums for one output.

## Correctness

Every variant, twin and v1, matches the plain kernel. The largest relative error is 5.0e-15. The smallest number of nonzero outputs in a case is 32791, so the comparison is not empty. Before the GPU job, the same kernels ran on the CPU shim for c16 and c32 and gave errors near 1e-15.

## Limits

- This is a hand edit made by a script. STADE does not generate v1. The generator is not changed.
- Only layers 7 and 9 are tested. They are the two layers with an upsampling and a concatenation. The layers 1 to 6, 8 and 10 have one source and need a similar rule. I did not test them.
- The test does not separate the two changes (linear weight index, table gather). I do not know how much each one gives.
- The tables are stored as Float64 in the shared array, because the CPU shim cannot hold an Int32 shared array. An Int32 table would use half of the extra memory. I did not measure the effect of the extra memory on occupancy, so I do not know if Int32 tables are faster.
- The offset of 0.87 between the micro-benchmark and the Step 1 trace is still not explained (see `CONVMB.md`). The ratios twin / v1 are from forced launches in one job, so the offset does not affect them.
- The adjoint is not tested.

## Next step

Put the transformation into the generator (`cgen_contraction_conv` and `cgen_contraction_emit`) as an opt-in keyword. The default output must stay byte-identical. Then run the whole unet2 primal at the four sizes and compare with the Step 1 values and with JAX.
The change does not add scratch arrays or kernels. The owner decision for the design is not needed for the keyword, but it is needed to make the new gather the default.
