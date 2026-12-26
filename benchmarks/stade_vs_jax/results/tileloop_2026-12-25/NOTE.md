# The tile loop and the stack shrink (v0.11.0)

Date: 2026-12-25. Device: V100, Float64 unless the text says Float32.

## Cause

v0.10.7 put the body of a private kernel in a `while` loop over tiles.
Two passes on finished kernels did not walk a `while` loop.

- The stack shrink pass counted a store in the loop as a read. Every stack of that kernel kept its full size.
- The dead-scalar pass did not remove dead statements in the loop.

v0.11.0 adds a `:while` branch to both passes.

## Memory

The table gives the adjoint peak in MB, config C. Config A gives the same values.

| Kernel | Size | November | v0.10.38 | v0.11.0 |
|---|---|---:|---:|---:|
| unet2 | c16, n256 | 232.6 | 6775.7 | 232.6 |
| unet2 | c32, n128 | 121.3 | 6614.1 | 121.3 |
| unet2 | c64, n64 | 86.6 | 6554.2 | 86.6 |
| unet2 | c128, n32 | 147.5 | 6602.6 | 147.5 |
| conv3x3 | n256, c16 | not measured | 587.2 | 50.4 |
| conv3x3 | n128, c32 | not measured | 562.2 | 25.3 |
| conv3x3 | n64, c64 | not measured | 550.0 | 13.2 |
| conv3x3 | n32, c128 | not measured | 545.5 | 8.7 |

- The Float32 configs S and T of unet2 are back to the November values too.
- `conv3x3` is not one of the 14 benchmark kernels. For this reason, the earlier re-measurement did not show its regression.
- The `conv3x3` values for v0.10.38 come from the old script in the same job.
- The peaks of `mlp3`, `mpnn_gather` and `transformer_block` are equal to those of v0.10.38.

The HVP had the same regression. A local calculation of the HVP stacks gives these sizes: unet2 (c16, n256) 6597.6 MB before and 54.5 MB after, conv3x3 (n256, c16) 545.3 MB before and 8.4 MB after. No device job measured the HVP peak at these sizes.

## Time

The comparison is v0.11.0 against v0.10.38, median time, configs C and A, 41 cases.

| Code | Geometric mean | Range |
|---|---:|---:|
| Primal | 1.005 | 0.966 to 1.093 |
| Adjoint | 1.000 | 0.971 to 1.088 |

- The `unet2` primal (c32, n128) has two time modes, near 1.57 ms and 1.71 ms. Both versions show them. Only the median moves.
- A repeat of the four `conv3x3` time runs shows jumps of 9 to 10 % that move between cases from one run to the next. Config A at (n128, c32) was 9 % slower in the first run and equal in the repeat. Config C at (n32, c128) was equal in the first run and 10 % slower in the repeat.
- One difference stays in both runs. It is the `conv3x3` adjoint, config A, (n32, c128). The device timer gives 0.412 and 0.411 ms before, and 0.424 and 0.424 ms after (+3 %). The cause is not known.

## Which generated code changed

- Kit: `unet2`, `conv3x3`, `conv3x3w`, `fm_loss`, `mlp3`, `mpnn_gather` and `transformer_block`.
- Corpus: 21 kernels of `val-corpus`, for both the adjoint and the HVP.
- The primal functions of `unet2` and `conv3x3` are identical to those of v0.10.38.

## Checks

- Gradient against the CPU at the verify sizes: 38 values, maximum relative error 2.0e-14.
- Gradient checksums against v0.10.38 at the benchmark sizes: 53 cases, maximum relative difference 3.5e-15.
- One block for each private launch, so the tile loop makes several passes: 6 cases, maximum relative difference 4.0e-15.
- Every time run changed a nonzero number of elements.
- Dead-array runs of `unet2`: gradient difference 0.
- Device adjoint and HVP against the CPU, `conv3x3`, `unet2` and `mpnn_gather`: 24 of 24 pass, with the default cap and with one block.
- Device adjoint and HVP against the CPU, the 21 corpus kernels: 42 of 42 pass.
- CPU validators on `rome`: 174 tasks, 17 failed. 15 of them are older than this change. The other two, `validate_inbounds` and `validate_sabotage_anchors`, failed on a repeated sabotage anchor. It is fixed, and both checks passed again locally.

v0.11.1 fixes five of the 15: `checkpoint = true` raised an error since v0.9.0. The other ten were not investigated.
Six of them need files that the job does not have. Three `validate_battle_*` scripts stop on a `BoundsError`. In `validate_inactive_read`, one sabotage case is not caught.

## Files

- `RUN1_job2142051.json`: time runs, `unet2` memory. The time limit cut the memory runs of four kernels.
- `RUN2_job2142100.json`: the memory runs of those four kernels.
- `REPEAT_job2142113.json`: the repeat of the `conv3x3` time runs.
- `HVP_job.json`, `hvp_main.jl`: the device adjoint and HVP checks.
- `analyze.py`: usage `python3 analyze.py RUN1_job2142051.json RUN2_job2142100.json`.
