# conv_gather: the gate before an owner decision on the default (2026-11-29)

Job `conv-gate-1` (Slurm 2103280), one V100, float64, STADE v0.6.65 (the `src/STADE.jl` of commit 14b842a, no change since). Files: `CONVGATE_result.json`, `CONVGATE_table.md`, `convgate_src/` (the driver `gate.jl`, the 7 sources `sources.jl`, `mksrc.jl`).
This document answers the three conditions that I set in the recommendation for the default: tests on other convolution shapes, a GPU gate, and a check that no convolution is slower.

## 1. The GPU corpus gate cannot test the gather

I generated the adjoint plan of every kernel of `test/val-corpus` with the gather off and on (`STADE_CONV_GATHER`). 160 kernels were parsed (6 files hold more than one function and my script did not read them). **No plan differs.** Only one kernel of the corpus gets a tile twin (`transformer`), and it is not a convolution. So a GPU run of the corpus gate would run the same code twice. I did not run it.
The only convolution kernel of the benchmark kit is `unet2`, and `CONVGATHER.md` already measured it.
So I replaced the corpus gate with a gate of convolution shapes (next sections).

## 2. Tests on other shapes (CPU shim, `test/validate_conv_gather.jl`)

New sources: a window of 5 x 5, a window of 7 x 7 over two segments, and a strided convolution without padding.
- The plans have the expected tables (25, 2 x 49 and 9 offsets).
- A window of 7 x 7 over two segments does not fit in 48 KB with the tile of 64 columns. The generator drops the tables for that tile and keeps the weight index. No emitted kernel asks for more than 48 KB.
- My earlier statement that the 48 KB limit was out of reach was wrong for these windows. The test header said so. The limit now has a check and a sabotage entry. The sabotage run of this entry fails as it should.
- Every twin of every new source agrees with the twins without the gather (error 0.0) and with the plain kernel (5e-15 or less).
- I ran the full sabotage list again (24 entries). One entry, "the shared array does not hold the tables", was not caught this time. The CPU shim does not check an access past the shared array, so an earlier catch was luck. A new check now compares the size in `CuDynamicSharedArray` with the bytes of the launch. The entry is caught, and the other 23 were caught in the same run.

## 3. GPU gate on 7 convolution sources

For each source, the forward plan was generated with the gather off and on (`stade_cuda`, default options) and run on the V100. Each source ran at two small sizes with odd numbers (parity: 11, 33, 17, 34, 31 pixels per side, 5, 17, 20 channels) and one timed size. The reference is the plain Julia function on the CPU.

| convolution | sizes of the parity runs | largest error against the CPU | size of the timed run | gather off (us) | gather on (us) | on / off |
|---|---|---:|---|---:|---:|---:|
| 3 x 3, two layers (clamped) | 11x3x5x4, 33x5x20x24 | 8.5e-14 | 128x3x32x32 | 204 | 169 | 0.83 |
| 3 x 3, two segments (skip) | 10x5x9x4, 34x20x12x24 | 4.1e-14 | 128x32x16x16 | 219 | 174 | 0.79 |
| 3 x 3, weights [oc][ky][kx][ci] | 9x3x5, 33x20x24 | 3.0e-14 | 128x32x32 | 159 | 143 | 0.90 |
| 3 x 3, weights [oc][ci][kx][ky] | 9x3x5, 33x20x24 | 3.1e-14 | 128x32x32 | 159 | 140 | 0.88 |
| 5 x 5 (clamped) | 9x3x5, 33x17x24 | 3.1e-14 | 128x16x32 | 213 | 171 | 0.80 |
| 7 x 7, two segments | 10x3x5x4, 34x20x12x24 | 1.0e-13 | 64x16x16x32 | 315 | 266 | 0.84 |
| 3 x 3, stride 2, no padding | 7x3x5, 31x20x24 | 2.4e-14 | 64x32x32 | 55 | 48 | 0.88 |

- Gather on and gather off give bit-identical outputs in all 21 runs (error 0.0).
- The largest error against the CPU is 1.0e-13 (relative, with sums of several hundred terms). It is the same with the gather off.
- The smallest number of nonzero output elements is 127, so no run is empty.
- The gather is faster in all 7 timed runs: 10 to 21 % less time. The timer is the host time of one call with a device synchronization. It includes the launch of every kernel of the function, so the gain on the twin itself is larger than shown here.
- The two weight layouts that are not linear in k keep the table and the old weight index. They are 10 and 12 % faster. The other 5 sources are 12 to 21 % faster. The difference is small and the sizes differ, so I do not draw a conclusion from it. The ablation in `CONVV1.md` is the better evidence that the weight index and the table each give part of the gain.

## 4. GPU gate on the adjoint programs (job `conv-gate-2`, Slurm 2103284)

Driver: `convgate_src/gate_adj.jl`. Result: `CONVGATE_ADJ_result.json`. STADE source: the `src/STADE.jl` of commit fd19911, which has the default off. The driver passes `conv_gather` as a keyword, so the default does not matter.

For each of the 7 sources, the driver generated the adjoint (`stade_adjoint`, `keep_push_pop = false`, `fuse_ii_loops = true`) and its `initstacks` function. It built the GPU plan with `conv_gather = false` and `conv_gather = true`. It seeded the final output with random numbers, and it ran both plans on the V100 at two small sizes with odd numbers. It also ran the CPU adjoint at those sizes. It then compared the gradient of every array argument and the primal output.

- The plan with the gather reads tables in all 7 sources. The plan without it reads no table in any source.
- Largest relative error against the CPU, with the gather on: 2.3e-13 (3 x 3, two layers, 33 pixels, 5 + 20 + 24 channels). With the gather off, the largest is 1.7e-13 (same source). The next largest values are 1.8e-13 (7 x 7, gather on) and 2.0e-13 (7 x 7, gather off).
- Gather on against gather off: 1.3e-13 at most. The adjoint accumulates in atomic adds, so two runs can differ in the last digits. I did not run the same plan twice to measure that noise alone. The error against the CPU is of the same size with and without the gather, so I attribute the difference to the order of the atomic adds. I did not prove it.
- Every run changed elements: the smallest count of nonzero gradient elements is 383.
- The timed run (median of 15 rounds of 10 calls) shows that the gather changes the adjoint of the whole program little:

| source | size | gather off (us) | gather on (us) | on / off |
|---|---|---:|---:|---:|
| 3 x 3, two layers | 64x3x32x32 | 434 | 418 | 0.96 |
| 3 x 3, two segments | 64x16x16x16 | 353 | 344 | 0.97 |
| 3 x 3, weights [oc][ky][kx][ci] | 64x32x32 | 278 | 269 | 0.97 |
| 3 x 3, weights [oc][ci][kx][ky] | 64x32x32 | 274 | 268 | 0.97 |
| 5 x 5 | 64x16x32 | 348 | 333 | 0.96 |
| 7 x 7, two segments | 32x16x16x32 | 407 | 407 | 1.00 |
| 3 x 3, stride 2 | 32x32x32 | 106 | 107 | 1.01 |

The gain is 0 to 4 %, and one source (stride 2, the smallest) is 1 % slower. The adjoint program holds the backward products too, and the gather changes only the forward twin. A 1 % difference at 100 us is inside the noise of the timer, so I do not claim a slowdown. The unet2 adjoint measured 4 to 10 % faster in `CONVGATHER.md`.

Result: the adjoint gate passes. Condition 3 of the recommendation (no convolution slower) holds for the forward plans. For the adjoint, the gain is small and one case is 1 % slower, inside the noise.

## Limits

- Sections 1 to 3 cover forward plans only. Section 4 adds the adjoint programs of the same 7 sources.
- One GPU. The timed sizes are small (50 to 320 us per call), so launch overhead is part of the number.
- The `if`-based padding style is not a twin at all (the body of the loop must be scalar statements), so the gather does not meet it.
- Corpus: see section 1.

## Recommendation

The three conditions are met: other shapes are tested (and one wrong statement is corrected), the GPU parity holds on 7 shapes with odd sizes, and no timed convolution is slower. The remaining risk is a shape that none of these tests has, and the gather falls back to the old twin for every shape that its recognizer does not accept. I recommend to make `conv_gather` the default, with `conv_gather = false` as the rollback (like `serial_loops`). This changes the generated code of every convolution, so it needs your decision.

## Decision (2026-11-29)

The owner asked for one small GPU job on the adjoint programs and said to flip the default if it passes. It passed (section 4). STADE v0.7.0 turns `conv_gather` on by default.
- Rollback: `conv_gather = false`, or the variable `STADE_CONV_GATHER=0`. Both give the plans of v0.6.65.
- Float32 keeps the old code (`conv_gather && p === Float64`).
- The corpus has no convolution twin (section 1), so the default change leaves every corpus plan unchanged. The check is in the commit message of v0.7.0.
