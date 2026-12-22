# Contraction gate kit (v0.10.0)

This folder holds the tools and the results for the v0.10.0 change.
The change has two parts.
Part 1 is a new default rule for the tiled twin of a contraction.
Part 2 is a block-private seed kernel for an adjoint contraction group.

## What changed

- `cgen_contraction_gate(resid, conv)` is true when `STADE_TILE_GATE` is not `0`, when the group has no residual atomic add, or when the group is a convolution.
- Before v0.10.0 a group with a residual atomic add (a bias gradient) did not count its split blocks.
  A 128 x 128 weight gradient then took the plain atomic kernel.
  The flow-matching `fm_loss` adjoint needed 85.9 ms for this reason.
- The seed kernel of an adjoint group now has a variant `<name>_a_p!` with block-private shared memory.
  The host launches it when the number of iterations is large enough for the array.
- `STADE_TILE_GATE=0` restores the v0.9.x rule.
  The private seed variants stay in the text.

## Results on the V100 (job files in `results/`)

| Job | Case | Old rule | New rule |
|---|---|---|---|
| PF23, PF24 | `fm_loss` adjoint, nb = 65536, n_h = 128 | 85.93 ms | 12.94 ms |
| PF25, PF26 | `fm_loss` adjoint, nb = 32768, n_h = 256 | 14.70 ms | 12.30 ms |
| PF22 | `mpnn_gather` 1e5 | 2.733 ms | 2.787 ms |
| PF22 | `mpnn_gather` 1e6 | 26.97 ms | 25.53 ms |
| PF22 | `transformer_block` d512, d1024, d2048 | no change | no change |

The largest relative error of the `fm_loss` adjoint against the CPU result is 2.0e-14.
The kernel changed 363402 elements.

## cuBLAS error `CUBLAS_STATUS_NOT_INITIALIZED` (PF20, PF21)

The cause is the cluster environment.
The job `LD_LIBRARY_PATH` lists `/softs/nvidia/hpc_sdk/Linux_x86_64/24.1/math_libs/lib64`.
`libcublasLt.so.12` then comes from the system, next to the `libcublas` of the Julia artifact.
With the hpc_sdk, nvidia and cuda entries removed, all 19 probe shapes pass.
The permanent fix is in `cluster_env.sh` on the login node.
The option `--clean-ld` of `benchmarks/stade_vs_jax/cluster/build_job.py` and the script `wrap_clean_ld.py` work around it.

## Files

| File | Use |
|---|---|
| `make_fm_job.jl` | Builds a V100 payload for the `fm_loss` timing. |
| `cublas_probe.jl` | Probes cuBLAS on 19 shapes. |
| `wrap_clean_ld.py` | Wraps a payload so that it runs with a clean `LD_LIBRARY_PATH`. |
| `make_rome_job.py` | Builds a payload for the `cpu_parallel_rome` partition. It runs all CPU validators in parallel. |
| `results/PF20` to `PF26` | V100 results. |
| `results/ROME2.json` | First rome run of the validators. |
| `results/ROME3.json` | The 11 failed tasks with the old STADE.jl. All 11 fail the same way. |
| `results/FMP1.json`, `results/FMP3.json` | V100 corpus parity of `fm_loss` and `transformer` (FMP1) and of `fm_loss` at larger sizes (FMP3). |
| `results/ZT2.json` | Zero-trip run with the named coverage gap. |
| `results/JX4.json` | STADE v0.10.14 against JAX at the training size (batch 8192, width 128): forward pass 0.284 against 0.468 ms (0.61), gradient 2.049 against 1.130 ms for the weights (1.81). |
| `results/S0smoke.json` | Smoke job of step 0 of `PLAN_scaling_and_enzyme.md` (V100, 0 failed checks). Five `fm_loss` sizes, STADE and JAX, short runs. |
| `results/S0full.json` | Step 0 of `PLAN_scaling_and_enzyme.md`: `fm_loss` in STADE v0.10.19 and in JAX with the full time and memory protocols (V100, 44 runs, 0 failed checks). Tables in `flow_matching/S0_tables.md`. |
| `results/DD5full.json`, `results/DV3full.json` | Part A of the plan: data-parallel step of the flow-matching model with `stade_ddp` (check, memory M1 to M3, weak and strong scaling) on 4 A30 GPUs (DD5full) and 2 V100 GPUs (DV3full). Smoke jobs: `DD4smoke.json`, `DV2smoke.json`. Tables in `flow_matching/DD5_tables.md` and `DV3_tables.md`. |
| `results/JD1smoke.json`, `results/JD2full.json` | JAX reference of the same step on two A30 GPUs (`shard_map`, `psum`). Comparison in `flow_matching/DD5_vs_JD2.md`. |
| `results/AR1.json`, `results/AR2.json`, `results/AR3.json` | Time of `MPI.Allreduce!` alone on the same ranks (device and host arrays, nine calls against one, sizes from 0.01 to 64 MB). AR3 runs with `JULIA_CUDA_MEMORY_POOL=none`. |
| `results/TD2.json` | Training of the flow-matching model for 10000 steps, global batch 8192, on one V100 (P1) and on two V100 GPUs of two nodes (P2x) with `stade_ddp`. Sample metrics, loss curve, time per step, live memory. |
| `results/TR3.json`, `results/TR4.json` | Four variants of the STADE training step (lean reset, lower cuBLAS threshold) against the baseline and JAX, V100. TR4 (rotating blocks): lean reset 2.284 ms against 2.380 ms (-4 %), lower threshold 2.368 ms (no gain), JAX 1.163 ms. The gradients agree to 4e-15. |
| `results/PJ1.json` | Profile of the JAX gradient and the JAX training step at batch 8192, width 128 (V100): cuBLAS 0.90 ms as in STADE, other kernels 0.31 ms (STADE 1.07 ms). |
| `results/TR2.json`, `results/PF37.json` | Training of STADE and JAX on the same task (3 seeds each, V100): the same sample quality (97.4 to 97.9 % within 0.3 of a mode), 2.34 ms per step in STADE against 1.15 ms in JAX. PF37 profiles the adjoint at batch 8192 (1.99 ms). |
| `results/TR1.json` | Training of the flow-matching model on 8 Gaussians (10000 steps, V100): the samples reach 97.8 % within 0.3 of a mode (data 98.8 %, untrained 5.1 %). |
| `results/PS1.json`, `results/PS2.json`, `results/PS3.json` | Seed kernel of a hidden layer: hand copies with and without the atomic add and with register accumulation (PS1, PS2), and the register accumulation in the real adjoint (PS3, no gain). |
| `results/PF35.json`, `results/PF36.json` | Three forms of the `fm_loss` output layer on the V100 (fused, split, split with a lower cuBLAS threshold). The split is 2.6 to 7 % slower. |
| `results/JX2.json`, `results/JX3.json`, `results/PF34.json` | STADE v0.10.7 against JAX 0.12.0, run twice (spread 0.3 %), and the profile of the `fm_loss` adjoint (13.08 to 9.28 ms). |
| `results/PF33.json`, `results/KT1.json`, `results/KT2.json`, `results/FMP5.json`, `results/ROME7.json` | v0.10.7 (block cap of the private seed launch): `fm_loss` adjoint at 6 caps, 5 kit kernels with and without the cap, `mpnn_gather` at 4 caps, GPU parity with a cap of 2 blocks, 19 CPU validators (all pass). |
| `results/JX1.json` | V100: STADE v0.10.5 against JAX 0.12.0 on the gradient of `fm_loss` at 4 sizes (adjoint 1.2 to 1.6 times the JAX gradient). |
| `results/ROME6.json` | 19 CPU validators on STADE v0.10.5 (private seed rule: 2 block threads per element). All 19 pass. |
| `results/PF32.json`, `results/FMP4.json` | V100: `fm_loss` adjoint under the old and the new rule (13.23 and 10.66 ms), and GPU parity with 93-element bias arrays (4/4). |
| `results/CG1.json` | `validate_sabotage_anchors`, `validate_house_rules` and `validate_conv_gather` (with its two repaired sabotage cases). All 3 pass. |
| `results/ROME4.json` | The 11 tasks with the fixed tests. All 11 pass. |

## Rome run

ROME2 ran 71 tasks in 5266 s on 64 cores.
60 tasks passed.
The 11 other tasks failed because of tests, not because of STADE.
Stale sabotage anchors, a hand-built atomic with an old form, a missing offload budget for `fm_loss`, and tile kernels in the JACC warp test caused the failures.
The old STADE.jl produces the same anchor failures.
The tests are fixed in the same commit.
ROME3 ran the 11 failed tasks with the old STADE.jl, and all 11 failed the same way.
ROME4 ran them with the fixed tests, and all 11 passed. `validate_offload` reports 1016/1016 checks within budget.

## GPU parity of the corpus (V100)

FMP1 ran `fm_loss` and `transformer` with the default small integers.
All 8 checks passed (adjoint and HVP, CUDA and JACC).
Every check changed elements (855 to 18231).
The sizes were small (`n_h` = 3, `nb` = 5), so the new route did not run.

FMP3 ran `fm_loss` with `n_f` = 49, `n_h` = 42 and `nb` = 52.
All 4 checks passed.
The largest relative error against the CPU result is 1.3e-11 for the adjoint and 2.6e-10 for the HVP.
The CPU result and the device result both differ from the truth by about the same amount, so the check passed through the truth value.
The adjoint changed 93893 elements and the HVP changed 187862 elements.

FMP2 asked for integers from 128 to 192 and failed before it ran a kernel.
The baseline generator gives every array the same length, and `fm_loss` indexes by `n_h * (2 + 2 * n_f)`.
That product is larger than the limit of 4096 that the call set.
The large-size timing runs PF23 and PF25 cover the sizes above 100.

## Zero-trip run

`validate_zerotrip` reports 650 of 668 checks passed.
The other 18 checks are 6 kernels with 3 modes each.
These kernels write nothing when all integers are 0, 1 or 2.
The baseline generator rejects each draw without a signal, so it fails after 256 attempts.
This is a gap in coverage, not a defect.
The validator now names the 6 kernels and counts only failures outside this gap.
ZT2 shows the new report: "650/668 checks passed, 18 in the known gap".
