# The memory excess of transformer_block and unet2 is a count of the benchmark, not a use of memory (2026-11-30)

Question (open in `../memory_2026-11-29/MEMORY_V2.md` and in `STADE12.md`): why does the STADE adjoint use more memory than JAX in transformer_block (gap 1.13 to 1.21 to the JAX footprint) and in unet2 at c16_n256 and c32_n128 (1.02 to 1.04)?

Answer: the "exact" reading of the benchmark added the size of every temporary array that one call allocates. The generated code frees each of these arrays at once (`CUDA.unsafe_free!`). So the arrays are never alive at the same time. The reading counted bytes that STADE never holds together. `PROCEDURE.md` section 4.2 already named the reading an upper bound. The size of the overshoot was not measured. It is up to 28 %. With the bytes that STADE does hold together (the live peak), STADE uses less than the JAX footprint in all cases of the adjoint. I did not change STADE.

Data: jobs LIVE1 (Slurm 2103947, 1510 s, STADE commit df41e54, clean tree) and LIVE2 (Slurm 2103990, 821 s, commit edcc372, clean tree). LIVE1 skipped 12 runs because of its time budget. LIVE2 ran 8 of them. `tools/merge_stade_runs.py` merges the two. Tables: `LIVE_tables.md` (made by `cluster/live_report.py`). Files: `LIVE1_result.json`, `LIVE2_result.json`, `LIVE1_plan.tsv`, `LIVE2_plan.tsv`, `LIVE1_versions.json`, `LIVE2_versions.json`. GPU: V100-PCIE-16GB, krakengpu1. Version of the JAX data: MEMV2_A and MEMV2_B.

## 1. How the old reading was made

`peak_exact_adjoint_mb` = the live setup (inputs, gradient buffers, stacks) + `alloc_adjoint_call_mb`. The second term is `CUDA.@allocated` of one call. This is the sum of all allocations of the call. It does not subtract the arrays that the call frees.

Only three kernels allocate temporary arrays inside the adjoint launcher: transformer_block, unet2 and mpnn_gather (config A). The temporaries are the staging arrays of the matrix products (`__ct_g`, `__cf_s`, `__cfs_*`). In transformer_block, the primal launcher also allocates one. The other 11 kernels allocate nothing in the call, so the two readings are equal for them.

## 2. Evidence

1. Static scan (`tools/alloc_scan.py`, no GPU). It reads the launcher text, evaluates the sizes, and walks the allocations and frees in order. The sum of all allocations equals the measured `alloc_adjoint_call_mb` in 7 of 7 cases (transformer_block 81.8, 461.4 and 922.7 MB. unet2 54.5, 27.3 and 13.6 MB). The scan gives 6.8 MB for unet2 c128_n32 and the run gives 5.8 MB. I think one branch of the launcher does not run at that size (the allocations are inside `if` blocks). I did not check this.
2. Measurement (`_track_free!` in `gpu/runner_body.jl`, scripts patched by `tools/patch_trackfree.py`). The runner records the largest number of bytes that one call holds at one time. Config L is config A and config K is config C, both with tracked frees. The result is equal to the scan in all 7 cases (below).
3. Control (config W). It does not subtract the frees. It must give the cumulative sum, and it does in 7 of 7 cases (largest difference 0.00 MB). The test `tools/test_track_free.sh` (no GPU) fails with a sabotaged runner.
4. The plain configs A and C of the job equal the readings of MEMV3 to 0.00 MB in all 23 readings. The default path did not change.

| Case (adjoint, config A) | Cumulative (old) MB | Live peak MB | Scan MB |
|---|---:|---:|---:|
| transformer_block d512_T512 | 81.8 | 33.6 | 33.6 |
| transformer_block d1024_T1024 | 461.4 | 268.4 | 268.4 |
| transformer_block d2048_T1024 | 922.7 | 536.9 | 536.9 |
| unet2 c16_n256 | 54.5 | 8.4 | 8.4 |
| unet2 c32_n128 | 27.3 | 4.2 | 4.2 |
| unet2 c64_n64 | 13.6 | 2.1 | 2.1 |
| unet2 c128_n32 | 5.8 | 1.0 | 1.0 (scan of the cumulative sum: 6.8) |

In transformer_block the largest live set is the score matrix of the attention: two arrays of nh x tt x tt values (2 x 134 MB at d1024).

## 3. Result: adjoint memory with the live peak

Gap to the JAX footprint and the JAX peak, STADE over JAX. Config A, old and live reading:

| Case | Footprint, old | Footprint, live | Peak, old | Peak, live |
|---|---:|---:|---:|---:|
| transformer_block d512_T512 | 1.17 | 0.91 | 0.90 | 0.70 |
| transformer_block d1024_T1024 | 1.20 | 1.00 | 1.12 | 0.93 |
| transformer_block d2048_T1024 | 1.16 | 0.99 | 1.15 | 0.99 |
| unet2 c16_n256 | 1.04 | 0.84 | 0.48 | 0.38 |
| unet2 c32_n128 | 1.02 | 0.83 | 0.43 | 0.35 |
| unet2 c64_n64 | 0.92 | 0.80 | 0.32 | 0.28 |
| unet2 c128_n32 | 0.73 | 0.71 | 0.55 | 0.53 |

Config C gives the same live peaks. Its cumulative sum is larger by 2.1 to 16.8 MB in transformer_block (d512 to d2048), so its old gaps are 0.01 higher.

Over the 42 cases of the adjoint (config A, all 14 kernels): the geometric mean of the gap to the JAX footprint goes from 0.75 to 0.73. The cases above 1.005 go from 14 to 9 (footprint) and from 9 to 7 (peak). The 9 that remain are heat3d_step, burgers2d_step, ufv_gather_step and wave2d_step. They are the cases of `STADE12.md` section 2 (dead arguments).

With both corrections (config D with the dead arguments left off, and the live peak; arithmetic on two measured readings, table 5 of `LIVE_tables.md`): the geometric mean of the gap is 0.64 (footprint) and 0.55 (peak). No case is above 1.005. Before the two corrections it was 14 cases (footprint) and 9 (peak).

## 4. The primal of transformer_block

The same count applies to the primal. With config C: the gap to the JAX footprint goes from 1.18 to 1.06 at d1024, from 1.12 to 1.03 at d2048, and from 1.02 to 0.90 at d512. A part of the excess remains at d1024 and d2048 (21 to 29 MB). I think it is the staging array of the largest product (33.6 MB at d1024, 67.1 MB at d2048, which is the live peak of the primal call). The JAX primal needs 4.3 MB of temporary memory. I did not test this.

## 5. Limits

- Float64 only. The Float32 readings of unet2 (configs S and T) have the same kind of count. I did not measure them.
- The live peak is the peak of the arrays that the generated code allocates. cuBLAS may allocate a workspace. The count of CUDA.jl includes it only if it goes through the CUDA.jl allocator. The live peak equals the scan, so this part is zero in these cases, or the same in both.
- The scan takes allocations in branches as executed (see the unet2 c128_n32 row).
- mpnn_gather: the launcher has two allocations, but the run allocates nothing (0.0 MB). The branch does not run in the two sizes.
- The JAX readings are those of MEMV2. They did not change.
- The earlier statements in `MEMORY_V2.md` and `STADE12.md` that the transformer_block and unet2 excess is "not examined" are replaced by this report.
