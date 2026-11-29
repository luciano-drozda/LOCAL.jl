# Plan: unet2 in Float32, STADE against JAX (2026-11-29)

Owner: Luciano Drozda. Author: Claude. Status: steps 1 to 4 done on 2026-11-29. Result: `results/plan_2026-11-29/UNET2_F32.md`. The Float32 gap is 2.3 to 4.2. The owner decision of section 8 is open.

## 1. Purpose

STADE v0.7.0 turns `conv_gather` on by default. The gather works in Float64 only. A plan with `precision = Float32` keeps the convolution twin of v0.6.64.

No measurement of Float32 exists for unet2. This plan measures the time and the memory of unet2 in Float32, for STADE and for JAX, on the V100.

The plan answers one question: how large is the gap between STADE and JAX for unet2 in Float32?

## 2. What is known

- `stade_gpu` and `stade_cuda` have a `precision` keyword. The Float32 generator converts every Float64 literal to Float32.
- With Float32, the generator leaves the gather off. The code is `conv_gather && p === Float64` in `stade_gpu`. The cause is the table. The table is a shared array of Float64. A Float32 holds integers exactly up to 2^24 only.
- The benchmark kit runs Float64 only:
  - `cluster/gen_stade_scripts.sh` has no variable for the precision.
  - `gpu/runner_body.jl` loads the inputs as Float64 and calls `CuArray(x)`. The seeds are `Vector{Float64}`.
  - `reference/jax_ref.py` sets `jax_enable_x64`.
  - `reference/time_fw.py` reads the input files as `np.float64`.
- Float64 gaps for the unet2 primal (STADE time divided by JAX time, V100):

| size | before the gather | with the gather |
|---|---:|---:|
| c16_n256 | 1.44 | 1.14 |
| c32_n128 | 1.40 | 1.06 |
| c64_n64 | 1.27 | 0.92 |
| c128_n32 | 1.02 | 0.79 |

- Float64 memory (FULLM2, v0.6.48): the exact peak of STADE for the unet2 primal is 0.11 to 0.25 of the JAX peak.

## 3. What is not known

- Whether STADE generates correct Float32 code for unet2. No one has checked.
- The Float32 gap in time. The Float32 twin has no gather. The expectation is a gap near the "before the gather" column. This is an expectation, not a result.
- Whether the Float32 memory gap resembles the Float64 memory gap.
- Whether XLA uses a reduced-precision mode for Float32 convolutions on the V100. The plan records the setting in the result.

## 4. Scope

In scope:
- The kernel `unet2`. The four sizes of `gpu/specs.py`.
- The primal and the adjoint. Time and memory.
- STADE in Float32 with config C (defaults) and config A (`primal_outputs = false`, `fresh_gradient = true`).
- JAX in Float32.
- The same job also runs Float64 for both frameworks. The two precisions then compare on the same day, on the same node.

Out of scope:
- The other 13 kernels.
- Float16 and bfloat16.
- Batch sizes other than the kit batch size.
- A Float32 gather (see section 8).

## 5. Steps

### Step 1. Make the kit run Float32 for unet2

STADE side:
1. Add the variable `STADE_PRECISION` to `gen_stade_scripts.sh`. The generator passes `precision = Float32` when the variable is `Float32`.
2. Add a precision setting to `gpu/runner_body.jl`. The runner converts every Float64 input array to Float32 before `CuArray(x)`. The runner converts the seeds the same way.
3. Add a check to the runner. Every array argument of the call must have the element type of the setting. A Float64 array in a Float32 run stops the run. Reason: a Float32 plan that receives Float64 arrays may compute in double precision without an error. I did not test this.
4. Keep the gradient checksums in Float64 (`Float64(sum(buf))`).

JAX side:
5. Add a Float32 path to `reference/jax_ref.py` and `reference/time_fw.py`. The path switches `jax_enable_x64` off and casts the inputs when it loads them.
6. Record the matmul precision setting of JAX in the result.

Checks:
7. Set the error limit against the CPU. The CPU reference is the Float64 result. The limit for Float32 is 1e-4 relative error. Check this limit on the first GPU job (step 2). Change it only with the owner.
8. Run `tools/test_job_chain.sh` on the CPU.

Estimate: 1.5 to 2.5 hours of work.

### Step 2. Check Float32 on the GPU

Run one small job on the V100. It has the smallest size of unet2 and the tiny verification size.

Pass conditions:
- STADE Float32 matches the CPU Float64 result within 1e-4 relative error, for the primal output and for the gradient.
- JAX Float32 matches the same reference within the same limit.
- Every run changes a nonzero number of elements.
- Every array argument has the element type Float32.
- The generated kernels contain no Float64 literal. Count them in the generated text.

If a condition fails, stop. Report the failure to the owner. Do not run step 3.

Estimate: 20 to 40 minutes.

### Step 3. Time and memory job

Run one job on the V100 with these runs:
- unet2, 4 sizes, primal and adjoint.
- STADE: config C and config A, in Float32 and in Float64.
- JAX: Float32 and Float64.
- Time: the two STADE timers of `PROCEDURE.md` (events and host clock). The JAX timer is the host clock with a device synchronization.
- Memory: the exact peak of STADE and `peak_bytes_in_use` of JAX, as in `PROCEDURE.md` section 4.

The job writes the node name, the driver version and the versions of Julia, CUDA.jl and JAX.

Estimate: 35 to 50 minutes of job time. Add the wait in the queue.

### Step 4. Report

Write `results/plan_2026-11-29/UNET2_F32.md` with:
- A table of the gap in time (primal and adjoint, Float32 and Float64, config C and A).
- A table of the gap in memory.
- The error of every run against the CPU.
- The number of changed elements of every run.
- A list of what the plan did not measure.

Check each number in the report against the result file. Check each ratio by running the division.

Estimate: 30 minutes.

## 6. Total time

About 3 to 4.5 hours of wall time, without the wait in the queue. Steps 1 and 2 carry most of the uncertainty. They contain code that I have not run.

## 7. Risks

| Risk | Effect | Action |
|---|---|---|
| STADE generates wrong Float32 code for unet2 | Step 2 fails | Stop. Report to the owner. Find the cause before any timing. |
| A Float64 array reaches a Float32 plan | The run computes in double precision | The runner check of step 1 stops the run. |
| XLA uses a reduced-precision mode in Float32 | The JAX time is too low for a fair comparison | Record the setting. Run again with full precision if the setting is on. |
| The Float32 error is above 1e-4 for both frameworks | The limit is wrong | Compare the two frameworks against each other. Ask the owner about the limit. |
| The node differs from the earlier jobs | Times do not compare across jobs | Compare only the numbers of the same job. |

## 8. Decision after the report

Step 4 gives the Float32 gap. The owner then decides about a Float32 gather.

- If the Float32 gap is 1.10 or less at every size, no work is needed.
- If the Float32 gap is above 1.10 at one size or more, the owner chooses:
  1. Accept the gap and document it.
  2. Build a Float32 gather. The tables go in a separate Int32 region of shared memory. The work needs a new GPU gate and a new sabotage list, as for the Float64 gather. Estimate: 3 to 5 hours.

The value 1.10 is a proposal. The owner can change it.

## 9. Limits of this plan

- One GPU model (V100) and one batch size.
- One JAX version and one CUDA.jl version.
- The plan covers unet2 only. It gives no result for the other kernels in Float32.
- The estimates are guesses from the durations of FULLT4 (44.6 minutes) and FULLM2 (54.2 minutes).
