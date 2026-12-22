# Benchmark plan: STADE scaling and STADE against Enzyme

Date: 2026-12-22. Status: plan only. No job in this plan has run.
STADE version at the time of writing: v0.10.16.
Revision 2. This revision adds GPU memory and the protocols of `benchmarks/stade_vs_jax/PROCEDURE.md`.

## 1. Purpose

The plan answers one question: is STADE.jl relevant in the field of scalable differentiable computing?
Two experiments answer it.

- **Part A.** Does the data-parallel API `stade_ddp` scale on several GPUs? How does it compare with JAX in time and in GPU memory?
- **Part B.** How does STADE compare with Enzyme (Enzyme.jl, and Reactant with Enzyme) on the same kernels, in time and in GPU memory?

A baseline step (step 0) comes first. It measures the memory of the flow-matching task, which no earlier job measured.

## 2. What is known and what is not

Known (from earlier jobs):

- The gradient of the flow-matching loss agrees with JAX to 4e-15 (relative).
- On one V100, the forward pass is 0.61 times the JAX time. The gradient is 1.4 to 1.8 times the JAX time.
- A training step takes 1.96 times the JAX step (2.28 ms against 1.16 ms, batch 8192, width 128).

Not known:

- The GPU memory of the flow-matching task. The jobs JX2 to JX4, TR1 to TR4, PF34 to PF37 and PJ1 measured time only.
- The scaling of `stade_ddp` on real GPUs. The repository has correctness validators and a benchmark script. It has no scaling result.
- The speed and the memory of STADE against Enzyme. No job has compared them.
- The compile time of STADE against both tools.

## 3. Protocols

The plan uses two protocols. Both exist in the repository. Section numbers below refer to `benchmarks/stade_vs_jax/PROCEDURE.md`.

### 3.1 Which protocol the earlier jobs used

| Job group | Runtime protocol | Memory protocol |
|---|---|---|
| Kernel benchmark of `stade_vs_jax` (42 cases) | Full (PROCEDURE sections 3 and 7) | Full, version 2 of 2026-11-29 (section 4) |
| Flow-matching jobs (JX2 to JX4, PJ1) | Reduced: host clock with device synchronization, 5 warm-up calls, 30 timed calls, median | None |
| Flow-matching training jobs (TR1 to TR4) | Reduced: rotating blocks of 500 steps | None |

The first version of this plan copied the reduced protocol and added an ad hoc memory line. This revision replaces both with the full protocols.

### 3.2 Runtime protocol (PROCEDURE sections 2, 3 and 7)

Fixed conditions:

1. One job uses one node (or the nodes of its topology) with no other job.
2. Every run records the GPU model, the driver, the CUDA runtime, and the versions of Julia, CUDA.jl, JAX, `jaxlib`, Enzyme.jl, Reactant.jl and MPI.jl (change H6).
3. Every run records the STADE commit, a dirty flag and a hash of the kit files.
4. JAX uses float64 (`jax_enable_x64`). No TF32. The variable `XLA_PYTHON_CLIENT_PREALLOCATE` is `false`. `LD_LIBRARY_PATH` is unset for Python.
5. All frameworks read the same input bytes. Julia writes them. JAX reads them.
6. Run one measurement at a time on each GPU.

Timers:

| Framework | Timer |
|---|---|
| STADE and Enzyme.jl | Host clock with device synchronization (headline). CUDA events (second reading). The two timers alternate call by call. |
| JAX and Reactant | Host clock around one call, with `block_until_ready` or the device synchronization of Reactant |

The headline gap uses the host clock for every framework. The events reading goes in a second column.

Steps of one timing:

1. Reset the inputs and the gradient buffers outside the timer. Synchronize.
2. Make the first call. Record `first_call_s` (this is the compile time). Leave it out of the statistics.
3. Make the warm-up calls. STADE makes 4, 2 or 1 calls by the class of the first call (under 1 s, 1 to 5 s, over 5 s). JAX makes 5.
4. Make the timed calls: 30, 10 or 5 for STADE in the same classes. JAX uses 30. Stop the loop at 180 s. Record the count `n`.
5. Report the median, q1, q3, minimum and maximum. The median is the result.

Rules:

- A change under 5 % between two runs of the same code is noise.
- Report the ratio of adjoint time to primal time for each framework.
- Summarize several gaps with the geometric mean. Count the cases where STADE is slower.
- Run one process for each kernel, config and phase (STADE). Run one process for each case and phase (JAX).
- Sample the GPU state each second during each run with `cluster/gpu_state.sh`. The run fails if a compute process is on the GPU before it starts (check G4). The run fails if the clock throttle bits 0x4, 0x8, 0x20, 0x40 or 0x80 show (check G9).
- Training steps run in one process. For them use rotating blocks of 500 steps, 10 rounds, each variant in each position (protocol of TR4). Report the median, the minimum and the spread of the time per step.

### 3.3 Memory protocol, version 2 (PROCEDURE section 4)

A memory run measures memory only. A time run reads no memory. Each phase has its own process.

| Phase | Data on the device |
|---|---|
| `mem_primal` | The inputs and the output buffers. Nothing else. |
| `mem_adjoint` | The inputs, the output buffers, the gradient buffers, the stacks (STADE) or the cotangents (JAX). |
| `mem_step` (new, for training) | All of `mem_adjoint`, plus the Adam state and the batch buffers. |

Steps of one memory measurement:

1. Settle the memory. Call `GC.gc()` and `CUDA.reclaim()`, twice each. Read `mem0` (STADE). For JAX, read `mem0` after a first small device operation.
2. Build the inputs on the device. Settle. Read `mem_inputs_mb`.
3. Build the gradient buffers and the stacks (or the cotangents, or the Adam state). Settle. Read the setup memory.
4. Make the first call. Settle (STADE).
5. Make 3 more calls. Reset the inputs before each call.
6. Synchronize. Read the memory. The result is the reading minus `mem0`.
7. Measure the bytes that one call allocates (`CUDA.@allocated`).
8. Make one throwaway pass on the first size before `mem0`. This loads the modules and libraries.

Readings:

| Reading | STADE and Enzyme.jl | JAX and Reactant |
|---|---|---|
| Driver reading | `CUDA.total_memory() - CUDA.free_memory()` | `nvidia-smi --query-gpu=memory.used` (MiB times 1.048576 gives MB) |
| Exact, live bytes | `CUDA.used_memory()` after the inputs and after the setup | Not available |
| Exact, peak | Live bytes plus `CUDA.@allocated` of one call (an upper bound) | `peak_bytes_in_use` from `jax.devices()[0].memory_stats()` |
| Footprint | Not needed (the live bytes are exact) | Peak before the first call, plus the output bytes and the temporary bytes of `memory_analysis()` |
| Peak with autotuning off | Not applicable | `peak_bytes_in_use` with `XLA_FLAGS=--xla_gpu_autotune_level=0` |

Rules (PROCEDURE R1 to R11, applied to this plan):

| Rule | Meaning here |
|---|---|
| R1, R6 | JAX holds no array that its function never reads. Record `unread_names` and `unread_mb`. Run `tools/test_jax_unread.py` after any change of the JAX code. |
| R2, R3 | Report three JAX readings: the peak, the footprint, the peak with autotuning off. Quote the gap to STADE as a range between the peak and the footprint. |
| R4 | Keep the driver reading as a second column. |
| R5 | Every statement about memory names its reading. |
| R8 | Report the STADE adjoint memory of config A beside config C. Count the memory that the adjoint needs, not the memory of its signature. |
| R11 | Run `tools/alloc_scan.py` on each generated launcher. If the launcher allocates temporary arrays, report the live peak (configs L and K) beside the sum of the allocations. |

Limits of the reading (PROCEDURE 4.5):

- The CUDA.jl pool grows in chunks of 32 MiB (33.6 MB). A driver reading under 34 MB does not show the true use. The report computes a driver gap only when both readings are 34 MB or more. The exact gap is computed for every case.
- A JAX pool never shrinks. The JAX driver reading can include transient memory of the first call.
- The STADE exact reading counts CUDA.jl pool arrays. The JAX exact reading counts XLA buffers. The scopes are close but not identical.

Checks added by this plan (the PROCEDURE checks G1 to G9 also apply):

| Id | Check | Limit |
|---|---|---|
| M1 | Control. Allocate a dummy array of 100 MB in a memory run. | Every STADE reading grows by 100 MB within 1 MB. Every JAX reading grows by at least 100 MB, because XLA rounds the array up (a 100 MB array takes 134.2 MB). The driver reading is good to 34 MB. A reading that does not grow is a broken instrument. |
| M2 | Memory after 10000 training steps against memory after 10 steps | Equal within 1 MB for the exact reading. A larger value means a leak. |
| M3 | Per-GPU memory with the same local batch on 1 GPU and on P GPUs (weak scaling) | The exact readings differ by the communication buffers only. Report the difference. |

Test each new check by breaking its input on purpose. The check must fail. A check never seen to fail is not a check.

## 4. Harness changes

The harness of `benchmarks/stade_vs_jax` has changes H1 to H6. This plan needs more. The agent writes them and tests them on the CPU first.

| Id | Change | Reason |
|---|---|---|
| H7 | `cluster/gpu_state.sh` reads one GPU only (`head -n 1`). Add an index option and loop over all GPUs of the node. | Checks G4 and G9 must cover every GPU in a multi-GPU job. |
| H8 | Register the flow-matching loss (`fm_loss`) as a kernel of the harness. Sizes `nb:n_h:n_f`. Add its JAX twin to `reference/`. | The phases `time`, `mem_primal` and `mem_adjoint` and the report script then apply without a copy. |
| H9 | Add the phase `mem_step` and a training-step phase to the STADE and JAX runners. | The training step has memory of its own (Adam state, batch buffers). |
| H10 | DDP runner. One process per rank. Each rank reads its own memory and writes its own result. Rank 0 gathers the results. The runner times the Allreduce alone. | Part A needs per-rank readings and the cost of the communication. |
| H11 | Runner for Enzyme.jl and Reactant with the same phases as H1 and H2. | Part B needs the same protocol for all frameworks. |

Until H8 is done, the flow-matching job builders (`make_jax_job.jl` and others) remain the fallback. They use the reduced protocol. A result from them carries the label "reduced protocol".

## 5. Prerequisites

The user does these steps before the first job.

1. Rotate the GitHub token of the relay repository. It appeared in the chat twice.
2. Edit `cluster_env.sh` on the login node. Remove the hpc_sdk, nvidia and cuda entries from `LD_LIBRARY_PATH`. Without this edit, each job needs `wrap_clean_ld.py`.
3. Check that Enzyme.jl, Reactant.jl and MPI.jl are in the cluster Julia depot (Julia 1.11.9). If they are not, install them from the login node.

The agent does these steps.

1. Clear the relay repository folders.
2. Run the health check of each topology that the plan uses. A topology that fails its health check stays out of the plan.
3. Run one job at a time. Two submissions at the same time can lose a job.

## 6. Step 0: baseline of the flow-matching task on one GPU

Goal: fill the memory gap. Use the full protocols on one V100.

1. Implement H8 and H9. Test them on the CPU.
2. Run `alloc_scan.py` on the generated adjoint launcher of `fm_loss`.
3. Run the phases `time`, `mem_primal`, `mem_adjoint` and `mem_step` for STADE (config C and config A) and for JAX.
4. Run the sizes of the earlier jobs: 8192:64:8, 65536:128:8, 262144:128:8, 65536:256:8. Add the training size 8192:128:8.
5. Compare the time with JX2 to JX4. They must agree within 5 %. If they do not, find the cause before any other step.
6. Run the controls M1 and M2.

Expected size of the arrays (check it against the readings). At batch 65536 and width 128, one hidden array is 67 MB. The kernel uses six of them. At batch 8192 the six arrays hold about 50 MB.

## 7. Part A: data parallelism with `stade_ddp`

### 7.1 Design

`stade_ddp` generates an epilogue for a kernel. Each rank runs the unchanged kernel on its own shard. The epilogue sums the weight gradients with `MPI.Allreduce!`. The sum is not an average. The loss must carry the 1/N factor.

The task is the flow-matching loss (`fm_loss.jl`). The weights are shared buffers. The arrays `x0`, `x1` and `tt` are per-sample buffers. Step 1 of 7.4 checks that `stade_ddp` accepts this declaration.

One step has five parts: batch draw, reset, adjoint, Allreduce of the gradients, Adam. The plan times the parts separately.

### 7.2 Test matrix

| Topology | GPUs | GPU type | Role |
|---|---|---|---|
| `single_gpu` | 1 | A30 | Baseline for the A30 series |
| `multi_gpu_single_node` | 2 | A30 | Communication inside one node |
| `multi_node_multi_gpu` | 4 | A30 | Communication between nodes |
| `gpu_v100` | 1 | V100 | Baseline for the V100 series (also step 0) |
| `multi_node_v100` | 2 | V100 | Communication between nodes (the partition has 2 nodes) |

Compare only inside one GPU type. An A30 and a V100 are different devices.

Sizes:

| Width `n_h` | Weights (doubles) | Why |
|---|---|---|
| 128 | about 3.5e4 | Training size of earlier jobs. The Allreduce has little data. |
| 512 | about 5.4e5 | Medium. |
| 1024 | about 2.1e6 | The Allreduce is a real part of the step. |

Two scaling modes:

- **Weak scaling.** Each GPU keeps a batch of 8192. The global batch grows with the number of GPUs.
- **Strong scaling.** The global batch stays at 32768. Each GPU gets 32768 divided by the number of GPUs.

### 7.3 Metrics

Time:

- Time per step (rotating blocks of 500 steps, protocol 3.2) and its five parts.
- Time of the Allreduce alone, with a device synchronization before and after.
- Weak-scaling efficiency: the time with 1 GPU divided by the time with P GPUs.
- Strong-scaling speed-up: the time with 1 GPU divided by the time with P GPUs.
- Share of the step that the Allreduce takes.

Memory (protocol 3.3, phases `mem_adjoint` and `mem_step`, read on every rank):

- Exact live bytes and driver reading of each GPU, minus `mem0`.
- Communication memory of each GPU: driver reading minus exact reading, in the DDP run, minus the same difference in the 1-GPU run. GPU-aware MPI can allocate buffers outside the CUDA.jl pool. Only the driver reading shows them.
- Fixed part and batch part of the memory. Fit the exact reading against the local batch (8192, 16384, 32768). The fixed part holds weights, gradients, Adam state and stacks. The batch part holds the hidden arrays.
- Largest local batch that fits on one GPU. Find it by doubling the batch until the run fails. Record the failure as a result. Do not retry it.

Quality and agreement:

- Gradient error: the DDP gradient against the single-rank gradient on the same global batch.
- Sample quality after 10000 steps of training (the metrics of TR2).
- Memory leak check M2.

### 7.4 Steps

1. Run `stade_ddp_file` on `fm_loss.jl` with `per_sample = [:x0, :x1, :tt]` and `mode = :adjoint`. Read the role table in the generated file. Stop if `stade_ddp` refuses the kernel. Record the reason.
2. Implement H7 and H10. Test them on the CPU with two ranks.
3. Run the correctness check on the CPU with two ranks (`validate_ddp_bench.jl` pattern). The relative error must stay under 1e-12.
4. Run the correctness check on `multi_gpu_single_node`. Use CUDA arrays and GPU-aware MPI. Record whether MPI accepts the device arrays directly.
5. Run the memory job on each topology and each width. Run it before the timing job. Run the control M1 on each rank.
6. Run the timing job on each topology and each width, in weak mode. Then run it in strong mode.
7. Run the JAX reference on one A30 and on two A30 GPUs of one node, with the same phases. Use one process and sharding over the two devices with a `psum` of the gradients. The same model, data and Adam as in TR2.
8. Train 10000 steps with `stade_ddp` on 2 GPUs. Compare the samples with TR2. Read the memory after 10 and after 10000 steps (M2).
9. Write the results to `benchmarks/contraction_gate/results/` and add a section to the README. Name the memory reading in each statement (rule R5).

### 7.5 Pass criteria (proposed)

- The gradient error stays under 1e-12 on every topology.
- Weak-scaling efficiency at width 1024 is 0.85 or more on 2 GPUs of one node.
- The STADE step with 2 GPUs is within 1.25 times the JAX step with 2 GPUs.
- The exact memory of one STADE rank is within 1.25 times the JAX footprint of one device, in the same mode. Quote the gap as a range (rule R3).
- The communication memory per GPU is under 5 % of the exact memory at width 1024. This limit is a first guess. Change it after the first reading.
- The trained model reaches the same sample quality as TR2 (97 % within 0.3 of a mode, within 1 point).
- Checks G1 to G9, M1 and M2 pass.

If a criterion fails, the report names the cause. The expected causes are the missing overlap of the Allreduce with the adjoint, and the launch overhead of the many small kernels.

## 8. Part B: STADE against Enzyme

### 8.1 Kernels

| Kernel | Kind | Why |
|---|---|---|
| `mlp3` | Dense layers | Tensor workload. Reactant with Enzyme is strong here. In the harness already. |
| `fm_loss` | Dense layers with 2 outputs | Reference for all earlier results. In the harness after H8. |
| `mpnn_gather` | Gather and scatter | Loop workload with atomic adds. In the harness already. |
| `transformer_block` | Mixed | Large cuBLAS share. In the harness already. |
| `mg2d_poisson` | Stencil with 8 grids | Structured grid. A JAX twin exists in the kit. |

All five kernels have STADE results and memory results from the 42-case benchmark or from step 0. The new runs add Enzyme only. Where a STADE result of the same commit does not exist, repeat it in the same job.

### 8.2 Variants

- **STADE.** The generated CUDA adjoint of the current commit. Config C and config A.
- **Enzyme.jl on a CUDA.jl kernel.** The same loop body as a CUDA.jl kernel. Enzyme differentiates it in reverse mode with `Duplicated` arrays.
- **Reactant with Enzyme.** For `mlp3`, `fm_loss` and `transformer_block` only. These kernels must use tensor operations.
- **Enzyme.jl on the CPU.** Only on the `rome` partition. This part checks the CPU adjoint of STADE. It has no memory reading on the GPU.
- **JAX.** From the existing twins in the kit.

Each Enzyme kernel is a hand-written port of the STADE kernel. The agent keeps the port as close to the original loops as possible. The port must give the same primal result as the STADE kernel to 1e-14.

### 8.3 Metrics

Time (protocol 3.2):

- Gradient time on the device (median, q1, q3, minimum, `n`).
- First-call time (compile time).

Memory (protocol 3.3, phases `mem_primal` and `mem_adjoint`):

- Driver reading and exact readings for the primal and for the gradient.
- Working memory: the peak minus `mem_inputs_mb`.
- For Enzyme.jl: `CUDA.used_memory()`, `CUDA.@allocated` of one call, and the driver reading. Enzyme may allocate tapes on the device heap inside the kernel. Such memory is outside the CUDA.jl pool. Only the driver reading shows it. Record the heap limit of the device (`cudaLimitMallocHeapSize`) in each run.
- For Reactant: the driver reading, and the XLA memory statistics if the client gives them. If it gives none, report the driver reading only and mark the exact column "not available".
- Gap to STADE for each reading, as a range (rule R3).

Correctness and effort:

- Gradient error against STADE and against central differences (check G1, limit 1e-10).
- Elements changed (check G2). A gradient that is all zero is not a result.
- Effort: lines that the port changes, and the number of attempts that failed before the port compiled.
- Failures: kernels that Enzyme or Reactant cannot differentiate. Record the error text. An out-of-memory result is a valid result. Do not retry it.

### 8.4 Steps

1. Check the install of Enzyme.jl, Reactant.jl and CUDA.jl on the cluster. Record the versions.
2. Implement H11. Test it on the CPU stand-in.
3. Port the kernels one by one. Check the primal first. Then check the gradient against STADE on a small size.
4. Run the memory jobs (all variants, one process each). Run the controls M1.
5. Run the timing jobs for each kernel at three sizes. Time the variants in two rounds in reverse order (A B, then B A) inside one job. A difference between rounds above 5 % is an order effect. Report it.
6. Run the profile of each variant for the two slowest kernels. Use the same method as PJ1 and PF37.
7. Write the results and the README section.

### 8.5 Reading the results (proposed)

| Result | Meaning |
|---|---|
| STADE is within 1.25 times the Enzyme time on at least 3 of 5 kernels | STADE is competitive in time. |
| STADE is faster on the loop kernels (`mpnn_gather`, `mg2d_poisson`) | STADE has a clear niche. |
| Enzyme is more than 1.5 times faster on at least 4 of 5 kernels | The value of STADE is its analysis and its verification method. |
| STADE uses less exact memory than Enzyme.jl on at least 3 of 5 kernels | STADE has a memory advantage. State the reading (rule R5). |
| Enzyme or Reactant fails on a kernel that STADE handles | Record it as a coverage result. |

## 9. Run order and job count

| Order | Content | Jobs (estimate) |
|---|---|---|
| 1 | Health checks of the 5 topologies | 5 |
| 2 | Step 0: baseline with full protocols on the V100 | 6 |
| 3 | Part A steps 1 to 4 (role table, correctness) | 3 |
| 4 | Part A step 5 (memory) | 5 |
| 5 | Part A step 6 (timing) | 8 |
| 6 | Part A steps 7 and 8 (JAX, training) | 3 |
| 7 | Part B steps 1 to 3 (install, ports) | 4 |
| 8 | Part B steps 4 and 5 (memory, timing) | 8 |
| 9 | Part B step 6 (profile) | 2 |

Do step 0 first. It tests the harness changes on a topology that is known to work.
Do Part A before Part B, because `stade_ddp` already exists. Part B needs the packages and the ports.

Each finished step gets one commit. The commit prefix is the version, `[vX.Y.Z]`. The `Project.toml` version must match the prefix.

## 10. Other measurement rules

- Warm up before each clock. Compile time is a separate metric.
- Compare variants only inside one job. Jobs on different days differ by up to 5 %.
- Report the median, the minimum and the spread. State the number of calls.
- Use Float64 for all variants, as in the earlier results.
- Name each job with a new name. The relay ignores a repeated name.
- Run the CPU tests of each harness change before the GPU job. Break each new check on purpose. The check must fail.
- Keep the old results. Do not overwrite a result of the reduced protocol. Label it.

## 11. Risks

| Risk | Effect | Response |
|---|---|---|
| `stade_ddp` refuses `fm_loss.jl` (batch-shaped kernel) | Part A cannot use the kit kernel | Use the single-sample `mlp3` kernel. Record the limit. |
| MPI does not accept CUDA arrays | The Allreduce needs a copy through the host | Time both paths. Report the cost of the copy and its memory. |
| MPI buffers are outside the CUDA.jl pool | The exact reading misses the communication memory | Report the driver reading beside it (section 7.3). |
| `gpu_state.sh` checks one GPU only | G4 and G9 pass while another GPU is busy or throttled | Do change H7 before any multi-GPU job. |
| H8 does not fit the harness (it assumes batch size one) | Step 0 needs a separate runner | Use the flow-matching job builders. Label the result "reduced protocol". |
| The two V100 nodes are busy | Delay | Run the A30 series first. |
| Enzyme.jl is not in the cluster depot | Part B cannot start | The user installs it from the login node. |
| An Enzyme port differs from the STADE kernel | The comparison is unfair | Check the primal and the gradient before timing. |
| Enzyme tape memory is not visible in the CUDA.jl pool | The exact reading is too low | Use the driver reading. Record the heap limit. |
| Reactant compile takes minutes | Jobs time out | Raise the job time limit. Report the compile time as a result. |
| The result spread is larger than the difference | No conclusion | Add rounds. Do not claim a difference under the spread. |

## 12. Deliverables

- Result files in `benchmarks/contraction_gate/results/`, one per job.
- Builders and scripts in the benchmark folder, one per job type.
- The harness changes H7 to H11, with their CPU tests.
- One README section for Part A and one for Part B. Each has a time table, a memory table and a short conclusion.
- A memory section for the flow-matching README (from step 0).
- A short update of the summary section of `benchmarks/flow_matching/README.md`.

## 13. What the results mean for relevance

| Finding | Conclusion |
|---|---|
| Part A passes and Part B is competitive | STADE is a relevant tool for loop-style kernels on several GPUs. |
| Part A passes and Enzyme is clearly faster | STADE has data parallelism and verification, but not a speed advantage. |
| Part A fails the time criteria | The data-parallel API needs work (for example, overlap of the Allreduce). |
| Part A fails the memory criteria | The scratch arrays of the generated code need work. |
| Part B shows Enzyme cannot differentiate the loop kernels | STADE has a coverage advantage. |

This plan does not cover model parallelism, domain decomposition, or checkpointing schedules. Add them later if the results justify it.
