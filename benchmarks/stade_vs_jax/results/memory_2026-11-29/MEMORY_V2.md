# Memory of STADE and JAX on the V100: corrected protocol and new results (2026-11-29)

> **Correction of 2026-11-30 (exact reading).** The exact reading of STADE added the sum of all allocations of one call. The generated code frees its temporary arrays at once, so the sum overstates the peak (up to 28 % in transformer_block and unet2). With the live peak the STADE adjoint is at or below the JAX footprint in transformer_block (0.91 to 1.00) and unet2 (0.71 to 0.84). The transformer_block primal is 0.90 to 1.06. See `../zfill_2026-11-29/LIVE.md`. The gaps for transformer_block and unet2 in this file are replaced by these values.

Author: Claude. Owner: Luciano Drozda. Data: two jobs on krakengpu1 (Tesla V100-PCIE-16GB), 276 runs, all with exit 0. Result files: `MEMV2_A_result.json` (Slurm 2103407, 8.2 min) and `MEMV2_B_result.json` (Slurm 2103409, 28.3 min). Tables: `MEMV2_tables.md`, made by `cluster/mem_report2.py`. Kit commits: 2bf74c8 (JAX script), 8142772 (check G6), 8a3ddb1 and the commit after it (report script).

## 1. Summary

The JAX memory readings of earlier reports were too high. Two causes, both measured:

1. **Unread buffers.** The JAX memory runs held the output buffers of the STADE kernel on the device. The JAX function never reads them. For 12 of the 14 kernels the unread bytes equal the bytes of the JAX outputs.
2. **Compile scratch.** The JAX `peak_bytes_in_use` counts from the start of the process. It includes the scratch memory of the convolution autotuning. For unet2 in Float32 this is about 1.8 GB.

I measured all 42 cases again with a corrected JAX script. The STADE readings come from the old job FULLM2 and from F32FULL1. **Update of 2026-11-29 (job MEMV3, `MEMV3.md`):** I measured the STADE memory again on the current code (v0.7.6). All 126 Float64 readings and all 12 Float32 readings are equal to the old ones. The numbers of this report stand.

Results over the 42 cases (geometric mean of STADE divided by JAX):

| Reading | Primal | Adjoint |
|---|---:|---:|
| Old headline (unread buffers on the device) | 0.47 | 0.59 |
| JAX peak, corrected | 0.54 | 0.64 |
| JAX resident footprint | 0.70 | 0.75 |

- The STADE advantage in memory is real for the primal. Against the JAX peak, STADE uses less in 38 of 42 cases. It ties in 4. It never uses more.
- For the adjoint the advantage is smaller. Against the JAX peak, STADE uses less in 29 of 42 cases, ties in 4 and uses more in 9. Against the resident footprint it uses more in 14 cases.
- The statement of the old report "STADE never uses more memory than JAX" is false.
- The kernels where STADE uses more memory in the adjoint are heat3d_step and burgers2d_step (gap 1.2 to 1.3), transformer_block (1.1 to 1.2) and, by the footprint, ufv_gather_step, unet2 and wave2d_step (about 1.0 to 1.05).
- unet2 shows the largest change. The Float64 primal gap is 0.14 (old), 0.15 (JAX peak) and 0.73 (footprint, geometric mean over 4 sizes). The Float32 primal gap is 0.01 against the JAX peak and 0.46 to 0.72 against the footprint.

Recommendation: quote the gap as a range between the peak and the footprint. Do not quote one reading alone (`PROCEDURE.md`, section 4.6).

## 2. What was wrong

### 2.1 Unread buffers (measured)

The case files hold every array of the STADE kernel. A STADE kernel writes its outputs into caller buffers, so the buffers are inputs of the STADE call. The JAX function makes its own outputs. The first JAX memory protocol put all case arrays on the device. The output buffers stayed there, unread.

`tools/test_jax_unread.py` finds the arrays that the function does not read (from the jaxpr). Result on the CPU at the tiny size of the 14 kernels: for heat3d_step, wave2d_step, burgers2d_step, swe2d_step, euler2d_step, ufv_scatter_step, ufv_gather_step, mlp3, mlp3_push, mpnn_gather, transformer_block and unet2 the unread bytes equal the output bytes. For heat3d_multi they are half. For heat1d_multi they are zero (state arrays that are read and written).

How I found it: for unet2 at c16_n256 in Float32, the JAX arguments were 1.3 MB while the arrays on the device were 32 MB.

### 2.2 Compile scratch (measured)

`peak_bytes_in_use` jumps during the compile and stays unchanged during the calls. With `XLA_FLAGS=--xla_gpu_autotune_level=0` the jump does not occur. Details in `../plan_2026-11-29/JAX_F32_CAUSES.md`. The 21 cases of job A (no convolution) show no difference between the two settings (largest relative difference of the peak: 0.000).

### 2.3 What changed in the protocol

- The memory and diag phases of `reference/time_fw.py` leave unread arrays off the device and out of the differentiated set. The time phases do not change.
- New readings: resident footprint, peak with autotuning off. Definitions in `PROCEDURE.md`, section 4.6.
- Check G6 expects the input memory without the unread bytes.
- Test: `tools/test_jax_unread.py` (14 kernels, CPU). The sabotage case names a read array as unread. The run fails or the norms change. All 14 sabotage cases (one for each kernel) were caught.

## 3. What ran

- Job A: kernels heat3d_step, heat3d_multi, heat1d_multi, wave2d_step, burgers2d_step, swe2d_step, euler2d_step. 126 runs.
- Job B: ufv_scatter_step, ufv_gather_step, mlp3, mlp3_push, mpnn_gather, transformer_block, unet2 (Float64 and Float32). 150 runs.
- Each case: JAX config J with the phases `mem_primal`, `mem_adjoint`, `diag_primal`, `diag_adjoint`. Config `Ja0` (autotuning off) with the two diag phases. For unet2 the same in Float32 (`J32`, `J32a0`).
- JAX 0.12.0, jaxlib 0.12.0, driver 550.90.12. The earlier job FULLM2 used the same versions.
- Cross-check: the peak of the memory phase and the peak of the diag phase are two processes of one program. They are equal in 92 of 92 cases (largest relative difference 0.000).
- Consistency check with the old data: the column "old peak" of `MEMV2_tables.md` gives 38 less, 4 ties in the primal and 37 less, 4 ties in the adjoint. This is the count of the old DISCUSSION.md ("38 of 42" and "37 of 41").

## 4. Results, Float64, all kernels

Gap = STADE exact divided by the JAX reading. Below 1: STADE uses less. Last column: less (gap below 0.995), tie (0.995 to 1.005), more (above 1.005).

| program | reading | cases | median gap | geometric mean | min | max | STADE less / tie / more |
|---|---|---:|---:|---:|---:|---:|---:|
| primal | old peak (unread buffers on the device) | 42 | 0.59 | 0.47 | 0.11 | 1.00 | 38 / 4 / 0 |
| primal | peak, default autotuning | 42 | 0.76 | 0.54 | 0.10 | 1.00 | 38 / 4 / 0 |
| primal | resident footprint | 42 | 0.82 | 0.70 | 0.27 | 1.18 | 34 / 5 / 3 |
| primal | peak, autotune off | 42 | 0.79 | 0.66 | 0.16 | 1.18 | 36 / 4 / 2 |
| primal | driver reading (both at least 34 MB) | 23 | 0.53 | 0.46 | 0.12 | 1.00 | 20 / 3 / 0 |
| adjoint | old peak (unread buffers on the device) | 41 | 0.76 | 0.59 | 0.15 | 1.00 | 37 / 4 / 0 |
| adjoint | peak, default autotuning | 42 | 0.81 | 0.64 | 0.17 | 1.29 | 29 / 4 / 9 |
| adjoint | resident footprint | 42 | 0.93 | 0.75 | 0.19 | 1.29 | 24 / 4 / 14 |
| adjoint | peak, autotune off | 42 | 0.81 | 0.68 | 0.17 | 1.29 | 29 / 4 / 9 |
| adjoint | driver reading (both at least 34 MB) | 28 | 0.66 | 0.56 | 0.11 | 1.42 | 23 / 3 / 2 |

Each kernel (geometric mean over its sizes):

Geometric mean over the sizes of a kernel. Max = largest gap over the sizes. The old reading held unread buffers on the device.

| kernel | program | sizes | old gap | gap, peak | gap, footprint | max gap, peak | max gap, footprint |
|---|---|---:|---:|---:|---:|---:|---:|
| burgers2d_step | adjoint | 3 | 0.76 | 1.26 | 1.26 | 1.29 | 1.29 |
| burgers2d_step | primal | 3 | 0.63 | 0.92 | 0.94 | 0.95 | 0.98 |
| euler2d_step | adjoint | 3 | 0.17 | 0.18 | 0.22 | 0.20 | 0.27 |
| euler2d_step | primal | 3 | 0.23 | 0.27 | 0.34 | 0.37 | 0.38 |
| heat1d_multi | adjoint | 4 | 0.43 | 0.43 | 0.43 | 0.44 | 0.44 |
| heat1d_multi | primal | 4 | 0.38 | 0.38 | 0.38 | 0.39 | 0.39 |
| heat3d_multi | adjoint | 2 | 0.62 | 0.57 | 0.63 | 0.65 | 0.66 |
| heat3d_multi | primal | 2 | 0.37 | 0.45 | 0.50 | 0.48 | 0.50 |
| heat3d_step | adjoint | 3 | 0.75 | 1.22 | 1.22 | 1.29 | 1.29 |
| heat3d_step | primal | 3 | 0.61 | 0.88 | 0.98 | 0.95 | 1.00 |
| mlp3 | adjoint | 3 | 0.94 | 0.94 | 0.97 | 1.00 | 1.00 |
| mlp3 | primal | 3 | 0.94 | 0.94 | 0.94 | 1.00 | 1.00 |
| mlp3_push | adjoint | 3 | 0.94 | 0.95 | 0.97 | 1.00 | 1.00 |
| mlp3_push | primal | 3 | 0.94 | 0.94 | 0.94 | 1.00 | 1.00 |
| mpnn_gather | adjoint | 2 | 0.45 | 0.50 | 0.65 | 0.57 | 0.66 |
| mpnn_gather | primal | 2 | 0.21 | 0.23 | 0.45 | 0.29 | 0.51 |
| swe2d_step | adjoint | 3 | 0.28 | 0.27 | 0.33 | 0.31 | 0.37 |
| swe2d_step | primal | 3 | 0.36 | 0.41 | 0.48 | 0.49 | 0.54 |
| transformer_block | adjoint | 3 | 0.86 | 1.06 | 1.18 | 1.16 | 1.21 |
| transformer_block | primal | 3 | 0.52 | 0.73 | 1.11 | 0.94 | 1.18 |
| ufv_gather_step | adjoint | 3 | 0.80 | 0.84 | 1.01 | 0.85 | 1.04 |
| ufv_gather_step | primal | 3 | 0.84 | 0.92 | 0.93 | 0.96 | 0.96 |
| ufv_scatter_step | adjoint | 3 | 0.71 | 0.78 | 0.86 | 0.79 | 0.91 |
| ufv_scatter_step | primal | 3 | 0.65 | 0.76 | 0.78 | 0.79 | 0.80 |
| unet2 | adjoint | 4 | 0.42 | 0.44 | 0.92 | 0.55 | 1.04 |
| unet2 | primal | 4 | 0.14 | 0.15 | 0.73 | 0.31 | 0.77 |
| wave2d_step | adjoint | 3 | 0.84 | 0.97 | 1.00 | 1.02 | 1.05 |
| wave2d_step | primal | 3 | 0.75 | 0.92 | 0.94 | 0.95 | 0.98 |

### 4.1 Cases where STADE uses more than JAX (gap above 1.005)

| Kernel | Program | Gap, JAX peak | Gap, footprint | Sizes |
|---|---|---:|---:|---|
| heat3d_step | adjoint | 1.08 to 1.29 | 1.08 to 1.29 | all 3 |
| burgers2d_step | adjoint | 1.21 to 1.29 | 1.21 to 1.29 | all 3 |
| transformer_block | adjoint | 1.13 to 1.16 (d1024, d2048) | 1.17 to 1.21 | all 3 |
| transformer_block | primal | below 1 | 1.02 to 1.18 | all 3 |
| ufv_gather_step | adjoint | 0.85 | 1.04 | 1e6, 4e6 |
| unet2 | adjoint | 0.43 to 0.48 | 1.02 to 1.04 | c16_n256, c32_n128 |
| wave2d_step | adjoint | 1.02 | 1.05 | 1e5 |

The gaps for heat3d_step and burgers2d_step follow the count of arrays. At 1e6 points STADE holds 4 arrays of 8 MB in the adjoint (32.0 MB): the input, the output buffer and the adjoint of each. JAX holds 3 arrays (24.8 MB): the input, the cotangent and the gradient. 32.0 / 24.8 = 1.29. I did not check in the STADE code why the adjoint keeps the output buffer. The output buffer belongs to the caller in the STADE interface.

## 5. Results, Float32, unet2

| program | reading | cases | median gap | geometric mean | min | max | STADE less / tie / more |
|---|---|---:|---:|---:|---:|---:|---:|
| primal | peak, default autotuning | 4 | 0.01 | 0.01 | 0.01 | 0.02 | 4 / 0 / 0 |
| primal | resident footprint | 4 | 0.66 | 0.61 | 0.46 | 0.72 | 4 / 0 / 0 |
| primal | peak, autotune off | 4 | 0.49 | 0.48 | 0.32 | 0.71 | 4 / 0 / 0 |
| primal | driver reading (both at least 34 MB) | 2 | 0.01 | 0.01 | 0.01 | 0.02 | 2 / 0 / 0 |
| adjoint | peak, default autotuning | 4 | 0.04 | 0.04 | 0.02 | 0.06 | 4 / 0 / 0 |
| adjoint | resident footprint | 4 | 0.91 | 0.87 | 0.64 | 1.06 | 3 / 0 / 1 |
| adjoint | peak, autotune off | 4 | 0.38 | 0.19 | 0.04 | 0.70 | 4 / 0 / 0 |
| adjoint | driver reading (both at least 34 MB) | 4 | 0.02 | 0.03 | 0.02 | 0.03 | 4 / 0 / 0 |

Per size: `MEMV2_tables.md`, section 2. The JAX peak is 1826 to 1895 MB at all 8 programs. The footprint gives a different picture: the primal gap is 0.46 to 0.72 and the adjoint gap is 0.64 to 1.06. At c16_n256 the adjoint gap is 1.06.

## 6. Effect on earlier statements

| Where | Statement | Status |
|---|---|---|
| `full_2026-11-28/DISCUSSION.md`, `REPORT.md`, `README.md` | Memory gaps 0.47 and 0.59. STADE never uses more memory than JAX. | Superseded. Correction added at the top of each file. |
| `full_2026-11-28/DISCUSSION.md` item 6 | JAX cannot run euler2d_step at 16e6. | Superseded for the memory phase. JAX runs it (adjoint peak 10546 MB, STADE 2048 MB). The time phase was not run again. |
| `plan_2026-11-29/UNET2_F32.md`, section 4 | STADE uses 1 to 6 % of the JAX memory in Float32 and 11 to 55 % in Float64. | Superseded. Correction at the start of section 4. |
| `plan_2026-11-29/JAX_F32_CAUSES.md`, sections 1, 4, 5 | Gaps with autotuning off, 0.41 to 0.51. | Replaced by the corrected values. The first values also came from runs with unread buffers. |
| `README.md` (root) | STADE memory is 1 to 6 % of the JAX memory in Float32. | Replaced (section 4.6 of `PROCEDURE.md` and this report). |
| All time results | | Not affected. The time phases did not change. |

## 7. Limits

- The STADE readings are not new. The Float64 readings come from FULLM2 (STADE v0.6.48). The Float32 readings come from F32FULL1 (STADE v0.7.0). I did not measure the STADE memory on the current code.
- The footprint is a lower bound of what JAX holds. In small cases the JAX peak is higher. Example: euler2d_step at 1e5 in the primal. The temporary memory of the program is 16.8 MB. The largest allocation of the first call is 33.6 MB. I did not find the reason. A rounding of the allocator is a possible cause.
- The adjoint of JAX differentiates with respect to the arrays that the function reads. STADE computes gradient buffers for all independents of the role file, the output buffers included. The two adjoints do not do the same work. I did not quantify the effect on the memory.
- Config A of STADE (`primal_outputs = false`) was not measured again. The old report found that A changes the memory by 0 to 1 %.
- One GPU model, one JAX version, one batch size. One job for each reading. The memory readings are deterministic in the cross-check (section 3), so I did not repeat them.
- Float32 covers unet2 only.
- The driver reading is shown in `MEMV2_tables.md`. For the cases with both readings at least 34 MB the driver gap is 0.46 (primal, 23 cases) and 0.56 (adjoint, 28 cases), geometric mean. The JAX driver reading includes the pool that the allocator keeps after the compile.
