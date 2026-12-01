# Why the dense kernels are slower than JAX: counters and kernel tables (2026-11-30)

This report answers items 1 to 3 of "What I would do instead". I did not change STADE.

Data: job NCU3 (Slurm 2104022, 4711 s, STADE commit fa827c0, clean tree), job NCU4 (Slurm 2104142, 2607 s, same commit), job ncu2 (earlier, one mlp3 kernel). GPU: V100-PCIE-16GB, node krakengpu1. All tables are in `DENSE_tables.md` (made by `cluster/dense_report.py`). Files: `NCU2_result.json`, `NCU3_result.json`, `NCU4_result.json`, the plans `NCU*_plan.tsv` and `NCU*_versions.json`.

## 1. Summary

| Item | Result |
|---|---|
| 1. mlp3 | The adjoint kernel of a layer launches only n/32 blocks. At n = 2048 that is 64 blocks for 80 SMs. The kernel reaches 56 % of the DRAM peak. At n = 5120 it fills half of the SM capacity and reaches 84 %. |
| 1. transformer_block | The matrix products take the same time as in JAX (14.6 ms and 14.3 ms). The gap (3.5 ms) is in the elementwise kernels of the attention. The five kernels that I profiled run at 23 to 59 % of the DRAM peak with 12 to 25 % achieved occupancy. Correction and cause in section 8: these are tiled contraction kernels of STADE, not elementwise kernels, and the registers limit their occupancy. |
| 1. unet2 Float32 | JAX runs cuDNN Winograd convolutions. STADE runs 50 generated kernels. The STADE adjoint takes 3.8 to 4.1 times the JAX time. I have no counters of the STADE convolution kernels. |
| 2. Memory excess | Found before: it is a count of the benchmark, not a use of memory. See `../zfill_2026-11-29/LIVE.md`. |
| 3. Zeroing | Documented in `../zfill_2026-11-29/STADE12.md`, in `PROCEDURE.md` (R8 to R11) and in `README.md`. It costs 1 to 37 % in four stencil kernels and nothing measurable elsewhere. |

## 2. Method and limits

- ncu replay. Kernel replay ends with `LaunchFailed` (exit 9) for these kernels. The cause is not known. Application replay works. It profiles the first launch of the kernels that match the name filter. The tool names this "variant 4" (sections) and "variant 9" (14 metrics, fewer passes).
- Cross-check of the two variants (mlp3 13M, kernel `b_4_s`): duration 134.4 and 134.8 us, DRAM throughput 56.0 % and 55.7 %, achieved occupancy 24.99 % and 24.99 %, memory throughput 507 and 505 GB/s. The durations also match nsys (`b_6_t_`: 727.9 us in ncu, 727 us in nsys).
- ncu ran with the clocks and caches not controlled (the same flags as the earlier jobs). The cross-check above shows the effect is small.
- The metrics `launch__grid_size`, `launch__block_size` and `launch__registers_per_thread` came back empty. The register count of a kernel is not measured. The grid of the mlp3 kernels comes from the launch text in the generated code.
- One launch is profiled for each kernel. I did not measure the spread between launches.
- NCU3 ran out of time budget. Three transformer kernels (`b_17_t2_`, `b_19_f_t_`, `b_18_s_`) are not profiled. NCU4 repeated three others (`b_4_t_`, `b_19_t1_`, `b_17_t1_`). I did not run the Float32 convolution kernels under ncu (section 5).

## 3. mlp3

The generated adjoint of one layer is one kernel: it reads the weight matrix, writes its gradient and adds into the gradient of the layer input. The launch is `threads = (32, 16)` and `blocks = cld(n, 32)`. One block covers 32 output columns. The V100 holds 4 such blocks on one SM (the occupancy limit is 4 blocks of 16 warps), so one wave is 320 blocks.

Kernel `b_4_s` (config A, one launch):

| Size (n) | Blocks | Waves per SM | Duration us | DRAM MB | GB/s | DRAM % of peak | Warps active % | Cycles per issued instruction |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1024 (3M) | 32 | 0.10 | 62.5 | 17.8 | 285 | 31.3 | 25.0 | 16.0 |
| 2048 (13M) | 64 | 0.20 | 134.8 | 68.1 | 505 | 55.7 | 25.0 | 17.6 |
| 5120 (79M) | 160 | 0.50 | 557.1 | 420.6 | 755 | 84.2 | 49.9 | 29.1 |

The other two layer kernels at n = 2048 give the same values (`b_3_s` 133.2 us, `b_5_s` 134.6 us, 55 to 57 % of the DRAM peak). The two small kernels `b_1_s` and `b_2_s` (about 50 us) run at 81 % of the DRAM peak.

JAX needs two kernels for the same work. At n = 2048 each takes 41 to 44 us (nsys, job PROF3). Gap of the whole adjoint, STADE config A over JAX: 1.05 (n = 1024), 1.34 (n = 2048) and 1.08 (n = 5120) (`../zfill_2026-11-29/STADE12_tables.md`).

What the numbers show:

- At n = 2048 the grid has 64 blocks. 16 of the 80 SMs have no block. Each other SM holds 16 warps, which is 25 % of the SM capacity. The kernel needs 17.6 cycles for one issued instruction. The SM throughput is 17 % of the peak and the DRAM throughput is 56 %. So neither instruction throughput nor DRAM bandwidth is the limit. The pattern (few warps, long wait per instruction) is the one of a memory-latency limit. I did not measure the stall reasons.
- The DRAM throughput follows the number of waves: 31 %, 56 % and 84 % for 0.10, 0.20 and 0.50 waves. At 5120 the kernel reaches 755 GB/s, which is the level of the JAX kernels at 2048 (I computed 760 to 820 GB/s from their time and from one matrix of traffic each. I did not measure their bytes).
- The size with the largest gap to JAX (n = 2048, gap 1.34) is not the one with the fewest blocks. At n = 1024 JAX is also small and fast (0.12 ms for the whole adjoint). I think the gap there is smaller because both frameworks are limited by latency and launch cost at that size. I did not test this.

Conclusion for mlp3: the kernel does not have enough parallelism for sizes of 2048 and below, because the grid covers only the output columns. This is a measured correlation across three sizes. I did not run a test that changes the grid.

A direct test would split the loop over `i` (16 strips in the block now) across more blocks, so that the grid grows. This changes the code generator (the block mapping and the combine of the gradient of the layer input). It is a decision for the owner. I did not start it.

## 4. transformer_block (d1024_T1024)

Split of the adjoint time (nsys, per call, job PROF3):

| Framework | All kernels ms | Matrix products (cuBLAS) ms | Other kernels ms |
|---|---:|---:|---:|
| STADE config A | 20.17 | 14.60 | 5.57 |
| JAX | 16.63 | 14.27 | 2.36 |

The matrix products are the same work in the same cuBLAS kernels (`volta_dgemm_128x64_*`). The gap of 3.5 ms is almost all in the other kernels (3.2 ms).

Counters of the largest STADE kernels outside cuBLAS (one score array is 16 x 1024 x 1024 x 8 bytes = 134.2 MB):

| Kernel | Duration us | DRAM read MB | DRAM write MB | Passes over one score array | GB/s | DRAM % of peak | Waves per SM | Warps active % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `b_6_t_` | 728 | 143 | 9 | 1.1 | 209 | 23 | 3.2 | 12 |
| `b_17_f_t_` | 678 | 143 | 12 | 1.1 | 227 | 25 | 3.2 | 12 |
| `b_4_t_` | 647 | 17 | 135 | 1.1 | 236 | 26 | 25.6 | 25 |
| `b_19_t1_` | 559 | 155 | 11 | 1.2 | 297 | 33 | 1.6 | 23 |
| `b_17_t1_` | 544 | 151 | 135 | 2.1 | 527 | 59 | 25.6 | 25 |

What the numbers show:

- Each kernel moves 1.1 to 2.1 score arrays (152 to 286 MB). At the DRAM peak (about 900 GB/s) these transfers take 0.17 to 0.32 ms. The kernels take 0.54 to 0.73 ms. They are 1.7 to 4.3 times slower than the transfers alone at the peak.
- The DRAM throughput is 23 to 59 % and the achieved occupancy is 12 to 25 %. `b_6_t_` has 3.2 waves, so the grid is large enough. The low occupancy comes from the resources that one block uses. I did not measure the registers or the shared memory, so I do not know which one limits it.
- JAX does the elementwise work of the attention in fused kernels. Its elementwise kernels (all but the matrix products) take 2.36 ms in total. STADE takes 5.57 ms.

Conclusion for the transformer: the gap is not in the matrix products. It is in the elementwise attention kernels, which run well below the DRAM peak because of their low occupancy. The cause of the low occupancy is not measured.

## 5. unet2 Float32

Adjoint, nsys, per call:

| Size | STADE config S | JAX J32 | STADE over JAX |
|---|---|---|---:|
| c32_n128 | 6.81 ms, 50 launches | 1.65 ms, 104 launches | 4.1 |
| c64_n64 | 5.74 ms, 50 launches | 1.52 ms, 110 launches | 3.8 |

JAX spends 36 to 46 % of its time in one cuDNN kernel type (`scudnn_winograd_128x128`). The rest is cuDNN weight-gradient and data-gradient kernels and `volta_sgemm`. These are Winograd and cuBLAS algorithms. The largest STADE kernel takes 9 to 10 % of the time. The 50 STADE kernels are generated loops. No one kernel dominates.

The cause is an algorithm difference: JAX uses a library with a Winograd path for 3 x 3 convolutions in Float32, and STADE runs a direct loop. I did not run the STADE convolution kernels under ncu. One kernel is 9 % of the time, so counters of one kernel would not explain a factor of 4. The step that could close this gap is a library call for the convolution, as already done for the matrix products. That is a design decision for the owner (the im2col route was closed by the owner earlier).

## 6. Items 2 and 3

- Item 2. The STADE adjoint of transformer_block and unet2 does not use more memory than the JAX footprint. The old reading added the sizes of temporary arrays that the code frees at once. With the live peak, the gap to the JAX footprint is 0.71 to 1.00 for these two kernels (`../zfill_2026-11-29/LIVE.md`, section 3).
- Item 3. The zeroing of output cotangents costs 12 to 19 % of the config A adjoint time in heat3d_step, burgers2d_step and euler2d_step, and 2 to 37 % in wave2d_step. It costs nothing that I can measure in the networks and gather kernels. `PROCEDURE.md` rules R8 to R10 and `README.md` carry the difference as a documented, measured one.

## 7. Decisions for the owner

1. Option 1 of `../zfill_2026-11-29/STADE12.md` (the generator does not zero an output-only cotangent). My recommendation is unchanged: do not approve it now.
2. mlp3: more parallelism for the layer kernel at n of 2048 and below (section 3). This changes the block mapping of the generator. It is the only change here that I can link to a measured cause for a gap above 1.3.
3. transformer_block: the occupancy limit is measured (section 8): the registers. A hand test with a register cap (section 9) shows that more occupancy does not make the kernels faster. I do not recommend a generator change that only lowers the register count. Recorded on 2026-12-01 as a known limit of config A and config C in `README.md`. The investigation of the transformer is closed.
4. unet2 Float32: library convolution (section 5).

## 8. Update: registers and shared memory of the attention kernels (job NCU5)

Job NCU5 (Slurm 2105684, 761 s, same script and commit as NCU3 and NCU4, config A, d1024_T1024, ncu variant 10: application replay, sections LaunchStats and Occupancy). Files: `NCU5_result.json`, `NCU5_plan.tsv`, `NCU5_versions.json`. The job ran from a tree with uncommitted changes. Each kernel was profiled for 3 launches and the values are the same in all 3 (the achieved occupancy varies by 0.5 point at most). All 8 kernels of section 4 now have a table.

### Correction of section 4

Sections 1 and 4 call these kernels "elementwise". This is wrong for 7 of the 8. The generated code shows that they are the tiled contraction kernels of STADE (`__ct_*` variables, a tile of 64 x 64 values, 16 x 16 threads, 16 accumulators for each thread and one shared-memory array of 2080 Float64 values, which is 16 640 bytes, with the head in `blockIdx().z`). They compute the batched attention products inside STADE kernels, and not through cuBLAS. Only `b_18_s_` is a simple kernel. In section 4, "the gap is in the elementwise kernels" must read "the gap is in the kernels outside cuBLAS". These are STADE contraction kernels and one simple kernel. The numbers of section 4 are not changed.

### Result

| Kernel | Grid | Registers per thread | Shared memory per block (KiB) | Block limit by registers | Block limit by shared memory | Theoretical occupancy % | Achieved occupancy % |
|---|---:|---:|---:|---:|---:|---:|---:|
| `b_4_t_` | 4096 | 100 | 16.25 | 2 | 3 | 25.0 | 24.7 |
| `b_6_t_` | 256 | 134 | 16.25 | 1 | 1 | 12.5 | 12.5 |
| `b_17_t1_` | 4096 | 96 | 16.25 | 2 | 3 | 25.0 | 24.6 |
| `b_17_t2_` | 256 | 96 | 16.25 | 2 | 3 | 25.0 | 21.3 |
| `b_17_f_t_` | 256 | 136 | 16.25 | 1 | 1 | 12.5 | 12.5 |
| `b_18_s_` | 1024 | 32 | 0.00 | 4 | 32 | 100.0 | 90.3 |
| `b_19_t1_` | 256 | 126 | 16.25 | 2 | 3 | 25.0 | 22.4 |
| `b_19_f_t_` | 4096 | 100 | 16.25 | 2 | 3 | 25.0 | 24.7 |

All the contraction kernels use 256 threads in a block, which is 8 warps.

What the numbers show:

- The registers set the occupancy of the 7 contraction kernels. They use 96 to 136 registers for each thread. The SM has 65 536 registers, so it holds 1 block (134 and 136 registers) or 2 blocks (96 to 126 registers). This gives 8 or 16 active warps of 64, which is 12.5 % or 25 % theoretical occupancy. The achieved occupancy is equal to or near the theoretical value (12.5 to 24.7 %). So the occupancy is limited by the registers only, not by the size of the grid.
- The shared memory is not the binding limit. One block uses 16.25 KiB. With the 64 KiB configuration the shared memory would allow 3 blocks. For the two kernels that use 134 and 136 registers, the driver chose the 32 KiB configuration and the shared-memory limit is also 1 block. I think the driver chose it because the registers already limit the SM to 1 block. I did not test this.
- The two kernels with the highest register count (`b_6_t_` and `b_17_f_t_`) are also the two slowest of section 4 (728 and 678 us), and they have the lowest occupancy (12.5 %). The other three kernels of section 4 have 25 % occupancy and take 544 to 647 us. This is a correlation across 5 kernels.
- `b_18_s_` (32 registers, no shared memory) has 100 % theoretical and 90 % achieved occupancy. It is not limited by registers.

### What this does not show

- Section 9 tests a register cap. It makes the kernels slower, so the occupancy is not the limit.
- (Written before section 9.) I did not test that a lower register count makes a kernel faster. A tiled contraction kernel with 16 accumulators for each thread can run well at 12.5 to 25 % occupancy (the cuBLAS kernels have the same pattern). The DRAM throughput of 23 to 59 % (section 4) is also consistent with a kernel that waits on its tile loads. I did not measure the stall reasons.
- I did not measure the register use of the kernels of other benchmarks.

### Consequences for the transformer gap

- The best opt-in configuration already closes this gap. Config Q (config A with keep-forward and the batched cuBLAS products, STADE_CUBLAS_BATCHED=1) gives an adjoint of 17.85 ms against 17.44 ms for JAX at d1024_T1024, which is a ratio of 1.02 (`../plan_2026-11-28/BATCH1.md`). Config A has a ratio of 1.10 or higher at the same size (config M 1.10, config C 1.27). So the kernels of this section matter for configs A and C only. In config Q the batched cuBLAS calls replace most of them. I did not profile config Q.
- A change of the generator that cuts the register use of the contraction kernel (for example a smaller thread tile, or a register cap at the launch) is the direct test of the occupancy. It changes the generator, so it is a decision for the owner. A cheaper first test needs no change to STADE: edit one generated kernel by hand (a register cap in its `@cuda` launch) and time it with the same runner. I did not do this.

## 9. Test: a register cap on the contraction kernels (job MAXREGS1)

Question: does a higher occupancy make the transformer contraction kernels faster? I changed no code of STADE. I took the generated script of config A (the one of NCU3 to NCU5) and added `maxregs = CAP` to the `@cuda` launch of every kernel with a 16 x 16 thread block (40 launches, the tiled contraction kernels). The tool is `tools/make_maxregs_variants.py`. The math of the kernels is the same. Only the compiler limit on registers for each thread changes.

Job MAXREGS1 (Slurm 2105689, 1260 s, V100-PCIE-16GB, krakengpu1). Files: `MAXREGS1_result.json`, `MAXREGS1_plan.tsv`, `MAXREGS1_versions.json`. The job ran from a tree with uncommitted changes. Configs: A (the control, unchanged script), R64, R80 and R96 (caps of 64, 80 and 96 registers).

Median time (ms, 30 runs of the time phase) and sum of the kernel times of the nsys run (d1024_T1024, per adjoint call):

| Config | Adjoint d512_T512 | Adjoint d1024_T1024 | Adjoint d2048_T1024 | Primal d1024_T1024 | STADE kernels at d1024 (nsys) | `b_6_t_` at d1024 (nsys) |
|---|---:|---:|---:|---:|---:|---:|
| A (control) | 3.469 | 20.868 | 61.536 | 6.263 | 7.40 | 0.721 |
| R96 | 3.529 | 20.794 | 61.778 | 6.209 | 7.36 | 0.659 |
| R80 | 3.612 | 23.084 | 65.137 | 6.965 | 9.54 | 1.422 |
| R64 | 4.220 | 29.240 | 79.022 | 8.970 | 15.48 | 2.021 |

Checks:

- The sum of the gradient of every size agrees with the control to 1e-15 (relative) or better. The gradient check against the CPU at the size tiny gives 1.95e-14 for all four configs. Every config changed the same number of elements as the control.
- The ncu run of R64 (kernels `b_6_t_` and `b_4_t_`) shows 64 registers for each thread, a block limit of 4 by registers, 50 % theoretical occupancy and 40 % and 49 % achieved occupancy. The cap works. `b_6_t_` went from 12.5 % to 40 % achieved occupancy and became 2.8 times slower.

What the numbers show:

- A higher occupancy made the kernels slower, not faster. At 64 registers the adjoint at d1024_T1024 takes 1.40 times the control time. At 80 registers it takes 1.11 times. The sum of the STADE kernel times doubles at 64 registers (7.40 to 15.48 ms).
- At 96 registers (2 blocks in place of 1 for the two kernels with 134 and 136 registers) the kernel `b_6_t_` is 9 % faster (0.659 against 0.721 ms). The adjoint time at d1024_T1024 does not change (20.794 against 20.868 ms, within the spread between runs that I did not measure).
- I think the slowdown comes from register spills to local memory, because the kernels need about 100 registers for the 16 accumulators and the prefetched tile values. I did not measure the local memory use. I did not test another cause.

Conclusion: the low occupancy of the contraction kernels is a result of their register use, but it is not what limits their speed. The cap does not close the gap to JAX (control 20.87 ms, JAX 16.7 ms in the time_v3 report). A generator change that only lowers the register count (a cap, or less prefetch) does not have support in these data. A different kernel design (for example one with fewer accumulators for each thread and a larger share of the work in shared memory) is not tested here. What limits these kernels remains not measured: I measured neither the stall reasons nor the local memory.
