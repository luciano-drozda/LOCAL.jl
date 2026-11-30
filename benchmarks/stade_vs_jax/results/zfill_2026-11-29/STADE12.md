# The zeroing of cotangents for all kernels, and the memory without dead adjoint arguments (2026-11-29)

> **Correction of 2026-11-30.** The five cases above 1.005 in section 2 (transformer_block, unet2 c16 and c32) come from the count of the exact reading, not from a use of memory. The cause is found. See `LIVE.md`. With both corrections no case of the adjoint is above 1.005.

This report covers steps 1 and 2 of the recommendation that follows `ZFILL.md`. Step 3 (a change of the STADE code generator) is a decision for the owner. I did not change STADE.

Data: job STADE12 (Slurm 2103448, krakengpu1, V100-PCIE-16GB, 6002 s, 83 runs, STADE commit 3118f48, clean tree) and job STADE12B (Slurm 2103482, 2392 s, 20 runs, STADE commit 3fb294a, clean tree). STADE12B repeats the time runs of five kernels after I fixed a defect in `tools/patch_nozero.py` (section 4). `tools/merge_stade_runs.py` merges the two results. All tables come from `cluster/zfill_report.py` and are in `STADE12_tables.md`. JAX times are the ones of job MEMV3. JAX memory is from MEMV2_A and MEMV2_B.

Files: `STADE12_result.json`, `STADE12B_result.json`, `STADE12_plan.tsv`, `STADE12B_plan.tsv`, `STADE12_versions.json`, `STADE12B_versions.json`, `STADE12_tables.md`.

## 1. Step 1: what the zeroing costs in all kernels

For each kernel, `tools/make_nozero_scripts.py` builds two patched scripts from the generated code. Z is config C and Y is config A. Both do not zero the cotangents of the arrays that JAX never reads (`unread_names` of the JAX memory runs). The patch is a text edit. It is not a STADE feature.

A patched script is valid for a case when the gradient of every array that the patch does not name keeps its error at the verify size (at most the larger of 1e-8 and 10 times the error of the plain script). A ratio is quoted only for a valid script.

| Pair | Valid cases | Geometric mean of patched over plain | Smallest | Largest | Cases slower than JAX, plain | Cases slower than JAX, patched |
|---|---:|---:|---:|---:|---:|---:|
| C to Z | 32 | 0.936 | 0.742 | 1.006 | 13 | 13 |
| A to Y | 32 | 0.917 | 0.626 | 1.008 | 10 | 9 |

Each pair has 38 cases with a patched script. Six of them are not valid: heat3d_multi (2 sizes) and unet2 (4 sizes). heat1d_multi has no unread array, so it has no patched script. The case euler2d_step 16e6 has no JAX time (the JAX time phase runs out of memory), so it is not in the counts of cases slower than JAX.

Ratio of patched over plain for each kernel (geometric mean, smallest and largest in the three sizes):

| Kernel | Y over A | Z over C |
|---|---|---|
| wave2d_step | 0.733 (0.626 to 0.979) | 0.810 (0.742 to 0.954) |
| heat3d_step | 0.834 (0.811 to 0.871) | 0.877 (0.859 to 0.905) |
| burgers2d_step | 0.854 (0.827 to 0.884) | 0.924 (0.876 to 0.994) |
| euler2d_step | 0.868 (0.858 to 0.880) | 0.892 (0.873 to 0.909) |
| swe2d_step | 0.928 (0.907 to 0.940) | 0.887 (0.830 to 0.959) |
| ufv_scatter_step | 0.954 (0.930 to 0.976) | 0.959 (0.923 to 0.987) |
| ufv_gather_step | 0.995 (0.986 to 1.000) | 1.003 (1.000 to 1.007) |
| transformer_block | 0.995 (0.995 to 0.996) | 0.993 (0.987 to 0.997) |
| mlp3, mlp3_push, mpnn_gather | 0.998 to 1.002 | 0.997 to 1.000 |

What the numbers show:

- The zeroing is a cost in the time-step kernels that overwrite an output buffer. It is 12 to 19 % of the config A adjoint time of heat3d_step, burgers2d_step and euler2d_step, and 2 to 37 % in wave2d_step. In config C it is 1 to 14 % in these four kernels.
- In the networks and in the gather kernels the zeroing costs nothing that I can measure (ratio 0.99 to 1.00).
- The patch changes the side of one case. heat3d_step 8e6 with config A goes from 1.22 to 0.99 times the JAX time. This is a tie within the noise of 2 %. This case was already in `ZFILL.md`.
- The best of C and A over the 31 cases where both patches are valid and JAX has a time: 10 cases slower than JAX without the patch, 9 with it. The same one case changes.
- So the zeroing does not explain the corpus-wide gap to JAX. It explains part of it in four kernels. wave2d_step 16e6 with config A goes from 0.96 to 0.60 times the JAX time.

Limits:

- The patch removes the zero stores of the cotangents that JAX never reads. For wave2d_step, euler2d_step and swe2d_step I did not check that each of these arrays is only written by the primal. The gradient check at the verify size covers the arrays that the patch does not name. It does not cover the named arrays.
- For the networks (transformer_block, mpnn_gather) the named arrays are intermediate arrays. Their patch is valid by the gradient check and has no effect on time. I did not examine why.
- The patch of unet2 is not valid. The gradient of an array that the patch does not name changes. I did not find the reason. heat3d_multi is not valid either (the same kind of failure as the negative control of `ZFILL.md`).

## 2. Step 2: the adjoint memory without the dead arguments

Config D is config A with an empty array in place of every primal array that the generated adjoint launcher never mentions (`_dead_set` in `gpu/runner_body.jl`, enabled by `STADE_SKIP_DEAD=1`). `tools/test_dead_set.sh` tests the scan against a second scan in Python and with a sabotage variant. It passes for all 14 config A scripts.

Check of config D at the verify size. The gradients with the empty arrays and with the full arrays are compared:

| Result | Value |
|---|---|
| Kernels checked | 14 |
| Largest absolute difference | 8.9e-16 (unet2). ufv_gather_step: 5.6e-17. All others: 0 |
| Negative control X (burgers2d_step, `u` forced dead although the adjoint reads it) | The run stops with `CUDA error: an illegal memory access (code 700)` |

The control stopped loudly. With `@inbounds` on the device a wrong empty array can also be silent. That is why the job compares the gradients and does not rely on the error.

Exact peak memory of the adjoint. "Fair" is config D plus the dead arrays that JAX does hold (the inputs that JAX reads but STADE does not). The fair reading is the one to compare with JAX. The gaps are STADE over JAX (below 1: STADE is smaller):

| Reading (42 cases, 14 kernels) | A (as in the main tables) | D fair |
|---|---:|---:|
| Gap to the JAX footprint, geometric mean | 0.75 | 0.66 |
| Gap to the JAX peak, geometric mean | 0.64 | 0.57 |
| Cases with a gap above 1.005, footprint | 14 | 5 |
| Cases with a gap above 1.005, peak | 9 | 2 |

The five cases that stay above 1.005 (footprint) are transformer_block in three sizes (1.15 to 1.19) and unet2 c16_n256 (1.04) and c32_n128 (1.02). The two cases for the peak are transformer_block d1024_T1024 (1.11) and d2048_T1024 (1.14). In these two kernels the dead arrays are small (`y` and `bf2`, `outp`). The cause of their excess is found in `LIVE.md`.

The measured values agree with the arithmetic of `ZFILL.md` section 3. Example: heat3d_step 1e6 has a footprint gap of 1.29 in config A and 0.97 in D fair, as predicted. The arithmetic predicted a geometric mean of 0.71 to 0.57 for 8 kernels. The measured mean for all 14 kernels is 0.75 to 0.66.

## 3. What this means for the protocol and for the owner

1. Memory protocol. Report config A beside config C, and count the memory that the adjoint needs, not the memory of its signature (option 4 of `ZFILL.md`). The measured numbers support it. No STADE change is needed. `PROCEDURE.md` has this rule now.
2. Time protocol. The gaps in the main tables stay as they are. Add a note for the time-step kernels with an output buffer: the generated adjoint spends 1 to 37 % of its time on the zeroing, and no flag removes it (`independents` does not, see `ZFILL.md`).
3. Decision for the owner (STADE option 1). The code generator would not reset the shadow of an output-only array when no later adjoint statement reads it and the array is not an independent. The corpus-wide gain is small (geometric mean 0.92 for A, 0.94 for C). It is large in four stencil kernels (up to 0.63). The change touches the loop rules of the generator (hard rule 11 of skill-stade-dev: a loop that may not run must not count as a write). It needs sabotage tests, the corpus in both modes, and `validate_zerotrip.jl`. The default output must stay byte-identical, so the rule must be opt-in. I recommend that you decide after you read section 1. I did not start it.

## 4. A defect that the validity check caught

The first run of STADE12 gave a gradient of zero for euler2d_step and swe2d_step in config Y. The cause was in `tools/patch_nozero.py`. It counted only plain array stores. In these two kernels the zero stores are in the same kernel as the atomic adds to the gradient (`CUDA.@atomic xb[k] += v`). The tool saw only the zero stores, took the kernel for a pure zeroing kernel, and removed its launch. The Y times of these two kernels in the first job (0.003 ms) were wrong. The validity check marked them "NO", so they were not quoted.

The fix is in commit 3fb294a. `tools/test_patch_nozero.sh` now has two cases that fail with the old tool (verified). The job STADE12B repeated the time runs of euler2d_step, swe2d_step, mpnn_gather, transformer_block and unet2 with the fixed tool. The tables use these runs. Plain C and A of these five kernels come from STADE12B too. They are within 0.6 % of the STADE12 runs of the same scripts (30 cases, the largest difference is swe2d_step 1e5 C).
