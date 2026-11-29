# Does the STADE adjoint do extra work for the output buffers? (2026-11-29)

Question (from `../memory_2026-11-29/MEMV3.md`): the STADE role files list the output buffers as independents. Does the STADE adjoint work on a buffer that the kernel never reads, and what does it cost in time and memory?

Update: STADE12.md measures both for all 14 kernels.

Answer: yes, in two ways. Both are measured on heat3d_step and burgers2d_step. Both are rules of the STADE code generator. Neither is a defect of the benchmark kit. A change of either rule is a decision for the owner.

Data: job ZFILL1 (Slurm 2103444, krakengpu1, V100-PCIE-16GB, 11 min, 13 runs, all with exit 0). STADE commit 1f2cb99 (clean tree), kit hash in `ZFILL1_versions.json`. Files: `ZFILL1_result.json`, `ZFILL1_plan.tsv`, `ZFILL1_profile.md`.

## 1. Extra work: the cotangent of an output buffer is set to zero

The kernel heat3d_step writes `un[idx] = ...` for every index. The adjoint of that statement sets the cotangent `unb[idx]` to 0.0, because the old value of `un` does not reach the result. The code generator documents this rule (`src/STADE.jl`, comment of the `agen_*` section): "pure accumulation skips resetting the shadow, else it resets to 0.0".

Where the zeroing runs:

| Kernel | Config A | Config C |
|---|---|---|
| heat3d_step | its own kernel (`b_2`) | its own kernel (`b_3`) |
| burgers2d_step | its own kernel (`b_2`) | fused with the recomputed primal (`b_2`) |

The zeroing cannot join the gradient kernel in heat3d_step and burgers2d_step. That kernel still reads `unb` of the neighbouring cells, so a thread that zeroes its own cell would race with them. The mechanism of the separate kernel is my reading of the generated code. I did not test it.

The option `independents` does not remove it. For heat3d_step, `stade_adjoint(...; independents = [:u])` gives CUDA code and CPU code that are identical to the code with the default (all float arguments). I generated both with `keep_push_pop = false`, `fuse_ii_loops = true`, `primal_outputs = false` and `fresh_gradient = true` (config A). So the benchmark cannot switch it off. A change of the code generator is needed.

Per-kernel device times (nsys, `ZFILL1_profile.md`), adjoint with config A:

| Case | Gradient kernel | Zeroing kernel | Share of the zeroing | Zeroed bytes over the time |
|---|---:|---:|---:|---:|
| heat3d_step 8e6 | 0.326 ms | 0.073 ms | 18 % | 64 MB in 0.073 ms = 0.88 TB/s |
| burgers2d_step 16e6 | 1.340 ms | 0.286 ms | 18 % | 256 MB in 0.286 ms = 0.89 TB/s |

The zeroing kernel runs at about the memory bandwidth of the device (900 GB/s, from the NVIDIA data sheet). It cannot get faster. The only way to save its time is to not run it.

## 2. What the zeroing costs: the adjoint time without it

`tools/patch_nozero.py` removes the zeroing from a copy of the generated script (the whole kernel, or the zero stores fused into another kernel). `tools/test_patch_nozero.sh` tests it: 4 patches work, 3 are refused, and the test fails when I give it a tool that accepts everything.

Correctness check of the patched scripts (verify size, against the CPU reference): the gradient of `u` and `v` has a relative error of 2e-16 to 3e-16, as in the plain scripts. Only the cotangents of the output buffers differ, as intended (they keep their seed: relative error 1.0).
Negative control: the same patch on heat3d_multi, where `u` is read by the kernel, gives a relative error of 1.1 for the gradient of `u`. So the check can fail.

Control of the job: the plain scripts in this job are within 4 % of the STADE times of FULLT4 (ratio 0.963 to 1.021).

Adjoint time (host clock with device synchronization, median), plain and without the zeroing:

| Case | A | A without zeroing | Ratio | C | C without zeroing | Ratio |
|---|---:|---:|---:|---:|---:|---:|
| heat3d_step 1e5 | 0.0226 ms | 0.0197 ms | 0.871 | 0.0291 ms | 0.0262 ms | 0.900 |
| heat3d_step 1e6 | 0.0719 ms | 0.0612 ms | 0.852 | 0.1108 ms | 0.1019 ms | 0.920 |
| heat3d_step 8e6 | 0.3865 ms | 0.3127 ms | 0.809 | 0.7858 ms | 0.7120 ms | 0.906 |
| burgers2d_step 1e5 | 0.0305 ms | 0.0264 ms | 0.864 | 0.0355 ms | 0.0354 ms | 0.997 |
| burgers2d_step 1e6 | 0.1303 ms | 0.1083 ms | 0.831 | 0.1943 ms | 0.1734 ms | 0.893 |
| burgers2d_step 16e6 | 1.6596 ms | 1.3720 ms | 0.827 | 2.6568 ms | 2.3284 ms | 0.876 |

The zeroing costs 13 to 19 % of the config A adjoint time and 0.3 to 12 % of the config C adjoint time.

Gap to JAX (STADE adjoint time over the JAX adjoint time of job MEMV3, which has no unread buffers):

| Case | Config | With the zeroing | Without |
|---|---|---:|---:|
| heat3d_step 1e6 | C / A | 0.89 / 0.58 | 0.82 / 0.49 |
| heat3d_step 8e6 | C / A | 2.49 / 1.22 | 2.25 / **0.99** |
| burgers2d_step 1e6 | C / A | 0.86 / 0.57 | 0.76 / 0.48 |
| burgers2d_step 16e6 | C / A | 1.24 / 0.78 | 1.09 / 0.64 |

heat3d_step 8e6 with config A is the only case that changes side (1.22 to 0.99, a tie within the noise of 2 %). With config C the two cases stay slower than JAX in 8e6 and 16e6. In config C the adjoint also recomputes the primal output, which JAX does not do. That is the larger part of the remaining gap.
I measured only these two kernels. Other kernels fuse the zero stores into a gradient kernel (euler2d_step, swe2d_step, ufv_gather_step, wave2d_step). The cost of those stores is smaller. I did not measure it.

## 3. Extra memory: the output buffer that the adjoint does not use

In config A the generated adjoint does not use the primal output buffers. The launched kernels of heat3d_step get `ub` and `unb` only. The runner still allocates `un`, because the signature `heat3d_step_b(u, ub, un, unb, n)` has it. The STADE exact reading counts it.

I listed the arguments that the config A launcher never mentions (static scan of the 14 generated scripts). For 8 kernels, every array that JAX does not read is also an array that the config A adjoint does not use: heat3d_step, heat3d_multi, burgers2d_step, euler2d_step, swe2d_step, ufv_gather_step, ufv_scatter_step, wave2d_step. For these 8 kernels I subtracted the bytes of the unread arrays from the STADE exact reading of config A (23 cases):

| Reading | As measured | Without the unread arrays |
|---|---:|---:|
| gap to the JAX footprint, geometric mean | 0.71 | 0.57 |
| gap to the JAX peak, geometric mean | 0.64 | 0.51 |
| cases with a gap above 1.005, footprint | 9 | 0 |
| cases with a gap above 1.005, peak | 7 | 0 |

Examples (footprint): heat3d_step 1e6 from 1.29 to 0.97, burgers2d_step 1e6 from 1.29 to 0.97, ufv_gather_step 1e6 from 1.04 to 0.97, wave2d_step 1e6 from 0.98 to 0.85.

This is arithmetic on measured readings. I did not run a job in which the runner leaves these buffers out. The memory gap to JAX in the main tables uses config C. Config C needs the output buffers, because its adjoint recomputes and writes the primal outputs.

The other kernels do not follow this pattern. In mlp3, mlp3_push, transformer_block and unet2, the adjoint reads the intermediate arrays. JAX does not read them as inputs. It computes the intermediate values inside its own program. The memory excess of transformer_block (1.13 to 1.21) and of unet2 (up to 1.04) has another cause, which I did not look at.

## 4. Options for the owner

| Option | Gain | What changes |
|---|---|---|
| 1. The code generator does not zero the cotangent of an output-only array when the array is not an independent. | 13 to 19 % of the config A adjoint time of heat3d_step and burgers2d_step. 0.3 to 12 % with config C. | After the call, the cotangent buffer keeps its seed and is no longer zero. A caller that reuses the buffer must seed it again. The default output of the code generator changes, unless the rule is opt-in. |
| 2. The benchmark reports STADE as it is, and adds a note beside the affected cases. | None. | The gaps of heat3d_step and burgers2d_step stay as they are. |
| 3. For config A, the adjoint signature does not take the primal output buffers. | The memory of heat3d_step, burgers2d_step and 6 other kernels falls to the JAX level or below (section 3). | The signature of the generated adjoint changes for config A. The caller code changes. |
| 4. The benchmark runner passes a buffer that already exists in place of the dead output buffers (for example `unb`) in config A. | The same memory result as option 3, no change of STADE. | The benchmark counts the memory that the adjoint needs, not the memory of the signature. A reader who calls the adjoint from his own code must do the same. |

I recommend option 4 for the memory protocol (it needs no STADE change, and the generated code does not use these arguments) and a decision on option 1 by you, because it changes what the generated adjoint leaves in the buffer. I did not change STADE.
