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
