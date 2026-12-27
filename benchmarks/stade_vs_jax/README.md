# STADE against JAX: GPU benchmark

This folder holds everything that the benchmark needs, except the STADE source (`../../src/STADE.jl`) and the secrets of the cluster relay.

The full procedure is in [`PROCEDURE.md`](PROCEDURE.md). Read it first. It defines the protocols for GPU runtime and GPU memory, the acceptance checks and the report.

## Status

The benchmark has run on a V100 (krakengpu1) since 2026-11-26. The newest full time table is `results/full_2026-11-28/` (read its `README.md` for the corrections of 2026-11-29). The memory protocol is `results/memory_2026-11-29/` (MEMORY_V2.md, MEMV3.md). `PROCEDURE.md` is the reference for the protocols, rules R1 to R10 and the checks.

| Folder of `results/` | Content |
|---|---|
| `smoke_2026-11-26`, `repeat_2026-11-26` | First GPU runs and the repeat for the noise. |
| `ablation_2026-11-26` | Which STADE option (config A) gives the gain. |
| `full_2026-11-26`, `full_2026-11-27`, `full_2026-11-28` | Full time and memory runs against JAX. |
| `profile_2026-11-27` | `nsys` profile of four cases. `ncu` gave no counter (see its README). |
| `experiments_2026-11-27`, `experiments_2026-11-28`, `corpus_2026-11-27` | Atomic-add and scatter experiments. The GPU corpus. |
| `plan_2026-11-28`, `plan_2026-11-29` | Routes for the transformer adjoint and the unet2 primal (opt-in options). Float32 unet2. |
| `memory_2026-11-29` | JAX memory without unread arrays. STADE memory on the current code. |
| `zfill_2026-11-29` | The zeroing of cotangents (ZFILL.md, STADE12.md), the dead adjoint arguments, and the live peak of the temporary arrays (LIVE.md). |
| `profile_2026-11-30` | Counters (ncu) and kernel tables (nsys) of the dense kernels: why mlp3, transformer_block and unet2 Float32 are slower than JAX (PROF10.md). |
| `winograd_2026-11-30` | Single-layer test of a Winograd form of the 3x3 convolution in STADE Float32 against the direct form and JAX: slower, so no full network (WINO1.md). |
| `f32batched_2026-12-01` | Float32 batched cuBLAS product (STADE v0.8.13) on the V100: `transformer_block` adjoint 12 to 14 % faster than the non-batched Float32 config, 1.07 to 1.17 of the JAX time (F32B1.md). GPU timeline (nsys span and busy, throughput) of the same case: the readings agree at d1024 and d2048 and differ at d512 (SPAN.md). |
| `mg2d_2026-12-01` | Geometric multigrid solver of the 2D Poisson equation (`kernels/solvers/mg2d_poisson.jl`, 8 grids, loops that do not depend on the iteration): Float32 STADE config T against JAX jit. Primal 0.95 to 1.47 of the JAX host-clock time, adjoint 1.05 to 1.95, memory 0.14 to 0.25 of the JAX footprint. GPU timeline, plots, h5 and protocol (MG.md). |
| `euler3d_2026-12-01` | 3D compressible Euler step (`kernels/solvers/euler3d_step.jl`, 5 fields, MUSCL, Rusanov, gather form): Float32 STADE config T against JAX jit. STADE is faster and smaller in every case: primal 0.39 to 0.42 of the JAX time, adjoint 0.72 to 0.77, memory 0.15 to 0.21 of the JAX footprint. JAX runs out of memory in its time phase at 256³. GPU timeline, plots, h5 and protocol (EU3.md). |
| `mpnn_jax_2026-12-25` | JAX `mpnn_gather` with the sorted flag and the receivers as an input: primal 12 % and adjoint 5 % faster, first call at 1e6 nodes 3 s against 145 s. STADE adjoint memory on this kernel is 256 MB above the November value at 1e6 nodes (NOTE.md). |
| `checkpoint_2026-12-26` | A time loop of the 2D Burgers equations, STADE `checkpoint = true` against three JAX forms (CHECKPOINT.md). With local floats in the cell loops, the STADE adjoint runs on one GPU thread. Without them, STADE needs 1.8 to 2.0 times the memory of two-level JAX from 400 step pairs up, and its adjoint takes 0.74 to 0.75 of the JAX time. |

Since 2026-12-25, config J runs `mpnn_gather` in this faster form. The earlier results on `mpnn_gather` use the slower form (config `Jo`). The tables below were not measured again.

## Known limits (2026-12-01)

STADE is not at JAX speed everywhere. This is the state of the measurements. Sources: `results/memory_2026-11-29/time_v3/REPORT.md`, `results/zfill_2026-11-29/`, `results/profile_2026-11-30/PROF10.md` and `results/winograd_2026-11-30/WINO1.md`.

| Quantity | State |
|---|---|
| Primal runtime | Geometric mean of the gap to JAX 0.52 over 41 cases. STADE is slower in 6 cases. |
| Adjoint runtime | Geometric mean 0.83 (config C) and 0.65 (best config) over 41 cases. STADE is slower in 18 cases (C) and in 11 cases (best). |
| Memory | No case of the adjoint is above 1.005 of the JAX footprint, after the two corrections of `LIVE.md` and `STADE12.md`. |

Three gaps stay open. None has a fix in STADE. The evidence for each is below, with what is not measured.

1. mlp3 adjoint. Gap 1.05, 1.34 and 1.08 (config A) and 1.20, 1.58 and 1.49 (config C) at n = 1024, 2048 and 5120. The layer kernel launches n/32 blocks, so it fills 0.1, 0.2 and 0.5 waves of the SMs. A fix changes the block mapping of the generator.
2. transformer_block adjoint (config A). The matrix products take the same time as in JAX. The other kernels take 5.6 ms against 2.4 ms. Most of them are tiled contraction kernels of STADE (the attention products). They run at 23 to 59 % of the DRAM peak with 12 to 25 % occupancy. The registers (96 to 136 for each thread) set the occupancy, not the shared memory. A register cap that raises the occupancy to 37 to 50 % makes the adjoint 1.11 to 1.40 times slower (`results/profile_2026-11-30/PROF10.md`, section 9), so the occupancy is not the limit. The best opt-in config Q (batched cuBLAS products) is at 1.02 of the JAX time at d1024_T1024 (`results/plan_2026-11-28/BATCH1.md`). In Float32 the opt-in config Y (batched cuBLAS) is at 1.07 to 1.17 of the JAX time, against 1.23 to 1.34 for the non-batched config (`results/f32batched_2026-12-01/F32B1.md`). Status: recorded as a known limit of config A and config C, and the investigation is closed. What limits the contraction kernels is not measured (no stall reasons, no local-memory use). A different kernel design is not tested.
3. unet2 Float32 adjoint. 3.8 to 4.1 times the JAX time. JAX calls cuDNN. STADE runs 50 generated kernels. A fix is a library convolution.
   A Winograd form of the 3x3 convolution (`kernels/nn/conv3x3w.jl`) was tried and does not close this gap. For one layer, the STADE adjoint is 1.3 to 4.4 times slower than the direct form and 4.9 to 7.5 times slower than JAX (`results/winograd_2026-11-30/WINO1.md`). The profile shows that the 16 small products stay in the STADE contraction kernels (about 80 GFLOP/s) at the default `cublas` threshold. With the threshold lowered to 1 (config U), the GPU time at n128_c32 is 0.79 ms, still above the direct form (0.67 ms), and the wall time is 1.70 ms. A batched Float32 cuBLAS product is not available in STADE (the batched path emits the Float64 routine, and the adjoint products of a batched descriptor never reach cuBLAS). A bound with the measured V100 cost of such calls gives a layer 2 times faster than the direct form at n32_c128 and no adjoint gain at n128_c32 (`results/winograd_2026-11-30/BATCHED_F32.md`). Do not try it again with the present STADE.

A fourth gap is closed in STADE 0.12.0. A time loop around cell loops with local floats ran each cell loop on one GPU thread. STADE now replays such floats and does not save them. On the V100, `burgers2d_multi` now has the adjoint memory of its inline form. At 1024×1024 cells its adjoint time is within 1 % of that form. No case of the 41 above has this shape.

Config A is not a drop-in replacement for config C. With `primal_outputs = false`, the primal outputs keep their input values. With `fresh_gradient = true`, the caller must zero each gradient array before each adjoint call, and call the adjoint once per reset. State the config with each result.

## Layout

| Folder | Content |
|---|---|
| `kernels/` | The 14 kernels in STADE source form (`solvers/`, `nn/`). |
| `reference/` | The JAX kernels (`jax_ref.py`), the JAX timing and memory script (`time_fw.py`) and the parity check. |
| `tools/` | Input builders, role-file maker, local kernel check, parity driver, CPU stand-in tests of the runner. |
| `gpu/` | Case list (`specs.py`), STADE runner (`runner_body.jl`), script generator (`make_scripts.jl`). |
| `cluster/` | Role files, script generator, job packer and driver, GPU state record, submission (`go.sh`), JAX virtualenv, report. |

## Quick start (no GPU needed)

```bash
export PATH=/path/to/julia-1.10/bin:$PATH
export STADE_SRC=$(git rev-parse --show-toplevel)/src/STADE.jl
cd benchmarks/stade_vs_jax
bash cluster/make_roles.sh work                        # role files, all kernels
bash cluster/gen_stade_scripts.sh work/stade           # STADE runner scripts, configs C and A
python3 cluster/build_job.py work/job_time --stade-dir work/stade --roles work --phases time
python3 cluster/build_job.py work/job_mem  --stade-dir work/stade --roles work --phases mem_primal,mem_adjoint
```

Each `build_job.py` call writes `job.json`, the payload for the cluster. For a smoke job (one kernel, all phases) see section 6.1 of `PROCEDURE.md`.

## Submission

`cluster/go.sh` sends a payload through the GitHub relay of the Slurm pipeline. It reads the relay variables from the file in `RELAY_ENV`. The file must define `GIT_PAT`, `GIT_REPO`, `GIT_BRANCH` and `SK` (the folder of the relay scripts). Never commit this file.

```bash
RELAY_ENV=/path/to/relay_env.sh RES_DIR=work/results bash cluster/go.sh NAME work/job_time/job.json TIMEOUT
```

The V100 job needs the JAX virtualenv. Build it once on the cluster with `cluster/setup_jax_venv.sh`.

## Report

```bash
python3 cluster/report.py --results work/results/time.json --results work/results/mem.json --out OUTDIR
```

## Option ablation

`CONFIGS="C A P G" bash cluster/gen_stade_scripts.sh OUTDIR "KERNELS"` also generates the configs P (`primal_outputs = false` alone) and G (`fresh_gradient = true` alone). Build a STADE-only time job with `build_job.py ... --no-jax --phases time --configs C,P,G,A`. Build the report with `python3 cluster/ablation_report.py --results RESULT.json --stade-dir OUTDIR/all --ref FULLT1.json --out OUTDIR`. `tools/test_ablation.sh` tests the chain on the CPU.

## Profiling

The phases `prof_primal` and `prof_adjoint` record 3 calls of one case between `cuProfilerStart` and `cuProfilerStop`. `cluster/prof_cmd.sh` runs them under `nsys` (kernel and API summary), and the phase `ncu_adjoint` runs the adjoint under `ncu` (counters). Write a plan file (tab separated: fw, config, kernel, size label, phases), then `python3 cluster/build_job.py OUTDIR --stade-dir DIR --roles work --plan-file PLAN --limit-min 90`, and build the report with `python3 cluster/prof_report.py --results RESULT.json [RESULT2.json ...] --time-ref FULLT1.json --out OUTDIR`. `tools/test_prof_chain.sh` tests the chain on the CPU with fake `nsys` and `ncu`. The `nsys` part works for STADE and JAX (use the host time of the benchmark, not the host time of the profiled call, for JAX). The `ncu` part does not work yet on the STADE kernels of this kit: kernel replay ends with `LaunchFailed` and application replay records only the first 1 or 2 kernels (see `results/profile_2026-11-27/README.md`).
