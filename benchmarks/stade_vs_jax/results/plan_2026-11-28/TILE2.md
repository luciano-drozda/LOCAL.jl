# TILE2: tile variants and keep-forward on the V100

Job `tile-2` (Slurm 2102816, `krakengpu1`, Tesla V100-PCIE-16GB, 1996 s). STADE commit 7bbe5d4 (clean). Phase time, 30 calls per size, median.
Table: `TILE2_table.md`. Raw result: `TILE2_result.json`. Report script: `cluster/tile_report.py`.
Configs: C default. L = STADE_TILE_LAYOUT=0. R = STADE_TILE_PREFETCH=0. H = STADE_TILE_TK=8. D = STADE_TILE_TK=32. K = STADE_KEEP_FORWARD=1 (transformer only).
The checksum column is the largest relative difference of the gradient sum, sum of absolute values and sum of squares against config C.

## Findings

1. Keep-forward (K) lowers the transformer adjoint time. Primal time does not change.

   | size | adjoint C (ms) | adjoint K (ms) | change |
   |---|---:|---:|---:|
   | d512_T512 | 3.663 | 3.442 | -6.0 % |
   | d1024_T1024 | 22.130 | 20.508 | -7.3 % |
   | d2048_T1024 | 66.742 | 61.455 | -7.9 % |

   The gradient checksums agree to 3e-16. The gain at d1024 (1.62 ms) is close to the 1.78 ms that Step 2 predicted for the repeated product A3.
2. No tile variant improves the unet2 primal at the two target sizes (`c16_n256`, `c32_n128`) without a loss elsewhere.
   - L (no layout change): primal within 0.2 % of C at both targets.
   - R (no prefetch): primal 8 % and 17 % slower.
   - D (TK = 32): primal 22 % and 18 % slower.
   - H (TK = 8): primal 5.9 % faster at c16 but 1.5 % to 3.5 % slower at the other three sizes.
3. Config H gives WRONG gradients at `unet2 bench_c16_n256`. The gradient sum is 6.9e11 against -4.4e3 for C, and 313664 gradient elements are nonzero against 232732. The timing gain of H at that size is therefore not valid. At the other six sizes H agrees with C to 7e-16. The cause is not known. The default TK = 16 is not affected. STADE_TILE_TK = 8 must not be used before the cause is found.
4. All other variants agree with C to 1.4e-15 or better.

## Verdict against the plan gates (Step 5)

- Route T-B (keep-forward): the target gain is at least 5 % at every transformer size, the gradient agrees to 1e-9, and the primal is not slower. The adjoint of the other kernels is not affected, because the default text is unchanged. Remaining: memory cost (job `keep-1`), the GPU corpus.
- Tile parameters for the unet2 primal: closed. No variant gives the 5 % gain at both targets. The gap needs a change of the convolution twin itself (Step 3 micro-benchmark).
