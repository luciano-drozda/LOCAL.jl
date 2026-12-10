# Plan: a generic route gate for adjoint contractions in STADE

Date: 2026-12-10. Status: the five decisions of section 7 are adopted. No code is written.

## 1. Purpose

STADE turns the weight-gradient loops of an adjoint into a tiled kernel or a cuBLAS call. This is the "twin route".
A gate decides for each loop group if the twin route runs or the plain atomic kernel runs.
The gate is too strict for a common shape. The result is a slow adjoint.

This plan changes the gate so that the choice depends on properties of the loop only. It does not depend on the name or the family of a kernel.
The plan also removes the reason for the present exception, so that no threshold fitted to two kernels is needed.

## 2. Evidence

The evidence comes from the flow-matching test (`benchmarks/flow_matching/`, jobs PF9 to PF14, V100, Float64).
The model has a batch of 65536, hidden width 128 and three hidden layers.

| Fact | Value |
|---|---|
| Loss on the GPU | 2.0 ms |
| Adjoint on the GPU | 85.9 ms (44 times the loss) |
| Plain kernel, backward of hidden layer 2 | 39.1 ms |
| Plain kernel, backward of hidden layer 3 | 39.0 ms |
| Plain kernel, backward of layer 1 | 4.1 ms |
| Output layer kernel (privatized atomics) | 2.1 ms |

Each of the two large kernels does about 1.1 billion atomic additions into 16384 weight-gradient slots.

The cause is the gate. The call `cgen_contraction_emit(...; gate = isempty(resid) || a.conv)` appears at two places:

- `cgen_contraction_apply` (CUDA).
- `jgen_contraction_apply` (JACC).

If the group has an atomic statement that is not a twin statement (a bias gradient), `gate` is false.
The tile count then does not include the split of the long sum into blocks.
A 128 by 128 weight matrix has 4 tiles of 64 by 64. The rule needs 16. The twin route does not run.
The split would give 60 blocks per tile for a sum of 65536 rows.

The comment at the call site gives the reason for the exception: mpnn_gather ran in 3.4 ms with the split counted and 1.5 ms without it.
In that case the seed kernel (the kernel that keeps the bias-gradient atomics) is the slow part. The plain kernel uses a split-reduce form for these atomics. The seed kernel does not.

| Test | Result |
|---|---|
| Width 256, batch 32768 (PF10): the gate passes with 16 tiles | Adjoint 15.6 ms, loss 2.4 ms (6.4 times) |
| Temporary copy of STADE with `gate = true` and cuBLAS off, width 128 (PF13, PF14) | Adjoint 13.5 ms, loss 2.0 ms (6.7 times) |
| Same copy: parity with the CPU adjoint | Largest relative error 2.0e-14, 363402 elements changed |
| Same copy: the three seed kernels | 1.8 ms each (5.4 ms of 13.5 ms) |
| Same copy with cuBLAS on (PF11, PF12) | `CUBLAS_STATUS_NOT_INITIALIZED` on a gemm with 18 rows and a sum of 65536 |

The cuBLAS jobs print a warning: `libcublasLt` and `libcusparse` load from a system path (`/softs/nvidia/hpc_sdk/...`).
The cause of the error is not known.

## 3. Design rules

1. The gate uses properties of the loop group only: tile count, number of split blocks, length of the sum, number of residual atomic statements, and number of additions per address.
2. The gate does not use a kernel name, a layer type or a size that comes from one kernel.
3. A threshold has a comment that says what it measures and which data set gave the value.
4. The CUDA and the JACC call sites change in the same way. Both have a test.
5. A group whose route does not change keeps its generated text byte for byte.
6. The fix removes the cause of the exception when this is possible. A new exception is the last choice.

## 4. Phases

### Phase 0. Measure the present rule on the whole corpus. No change to the default output.

Goal: find out which loop properties decide the winner. Do not guess from two kernels.

1. Add one switch, in the style of the existing `STADE_TILE_LAYOUT` switch. The name is `STADE_TILE_GATE`. Decision 1 of section 7 adopts the switch.
   - `0` (default in this phase): the present rule.
   - `1`: the tile count includes the split for every group.
2. Check that the default output is byte-identical for every kernel of the GPU corpus. Use `test/dump_gpu_text.jl` before and after.
3. List every kernel of the GPU corpus that has at least one twin-route group. Take the list from the offload report, not from memory. The known candidates are the kernels in `benchmarks/stade_vs_jax/kernels/nn/` (`mlp3`, `mlp3_push`, `mpnn_gather`, `transformer_block`, `unet2`, `conv3x3`, `conv3x3w`) and `fm_loss`.
4. For each group, record: tile count, split count, length of the sum, number of residual atomic statements, additions per address, route chosen, kernel time with `STADE_TILE_GATE=0` and with `1`.
5. Add width and batch sweeps for `mlp3` and `fm_loss`: width 32, 64, 128, 256 and batch 4096 to 65536. Add one convolution sweep and one gather sweep. A sweep tests the rule. It does not define it.
6. Measure the noise before the comparison. Run the baseline job twice, on separate days or nodes if possible, and record the spread of the median of 20 runs. This spread sets the regression limit of section 6. (The two runs PF6 and PF7 gave 85.94 and 85.93 ms. That is one node and one hour. It is not enough.)
7. Run on the V100, one job at a time. Use job names that start with `PF`. The login-node poller ignores names that start with `PROF`.

Commit: the switch alone, with the byte-identity check, as the first version of this plan.

Exit criteria:

- A table with one row per group.
- The measured noise spread.
- A statement of which loop properties separate the groups where `1` wins from the groups where `0` wins.
- If no property separates them, stop and report. Do not choose a threshold.

### Phase 1. Check the cuBLAS error. No change to STADE.

1. Run a small V100 job that calls only the failing gemm: 18 rows, 128 columns, sum of 65536. Run the neighbours too: 16, 17, 18, 32 and 64 rows, and sums of 4096, 16384 and 65536.
2. Run each case twice: with the library path as the cluster sets it, and with the system CUDA library path removed from `LD_LIBRARY_PATH`.
3. Record the result and the error text for each case.

Decision 4 of section 7 sets the action for each result:

- The error depends on the library path. Then the cause is the environment. Fix the cluster setup (`cluster_env.sh`, so that the system CUDA path is not in `LD_LIBRARY_PATH`) and write the fix in the cluster notes. Do not add a guard to STADE. STADE cannot see the library path, and a guard would hide the defect.
- The error depends on the shape. Then STADE needs a guard in the cuBLAS plan (`cgen_cublas_plan`). The guard uses the shape limit from the data. The route falls back to the tile twin when the guard fails.
- Both factors matter. Do both of the above.

Phase 1 runs before any route change that sends narrow shapes to cuBLAS. It may run in parallel with Phase 0.

### Phase 2. Give the seed kernel a split reduction for its residual atomics. Own version.

Goal: remove the reason for the exception.

1. Find how the plain kernel makes its split-reduce form for the bias-gradient atomics. The code is near `cgen_private_kernel`, `cgen_hoistable_atomic_keys` and the `_p` kernels.
2. Find why the seed kernel (`cgen_adjoint_contraction_`, the `_a` kernel) does not use it. State the reason in a comment only after a test shows it. Rule 9 of skill-stade-dev applies.
3. Write the adversarial tests first (see section 5).
4. Apply the same reduction to the seed kernel. Choose the form that the plain kernel uses, when the data allows it, to keep one mechanism.
5. Measure the seed kernel at the flow-matching size (8.4 million threads, 128 bias slots). The present time is 1.8 ms.

Exit criteria:

- The seed kernel result is equal to the old result (parity on the V100, elements changed above zero).
- The seed kernel time falls. If it does not fall, report this and keep the version unchanged.
- mpnn_gather is not slower than before (3.4 ms is the old value with the split counted).

Commit: the seed kernel change alone. The gate is not changed in this version (decision 2 of section 7).

### Phase 3. Change the gate. Own version.

1. Use the result of Phase 0 to write the rule. When the seed kernel of Phase 2 is fast, the rule can count the split for every group. When Phase 0 shows an exception, the rule must name the loop property that causes it.
2. Write the rule once, in one function, and call it from the CUDA and the JACC site.
3. Write a comment that gives the rule in words and the data that support it.
4. Keep the existing `okt` quarter rule unless Phase 0 shows that it is wrong.
5. Keep the `STADE_TILE_GATE` switch (decision 5 of section 7). The new rule is the default. The value `0` restores the old rule, in the way `STADE_CONV_GATHER=0` restores the code of v0.6.65. Document the switch in the manual. State in the comment that the tile counts and the 240-block target are V100 values, and that the switch allows a measurement on another GPU model.

Exit criteria:

- The tests of section 5 pass.
- Every group whose route changes has a before and after time, and none is slower (see section 6).

### Phase 4. Documentation and results.

1. Add the rule and its evidence to `claude/manual-stade-dev.md`.
2. Update `benchmarks/flow_matching/README.md` with the new adjoint time.
3. Save the result files of every job in the repository.
4. Commit each phase on its own. Use the next free version prefix at the time of the commit. With the last used prefix [v0.9.4], the expected order is: the switch of Phase 0 as [v0.9.5], the seed kernel of Phase 2 as [v0.9.6], and the gate of Phase 3 as [v0.9.7]. A guard from Phase 1, if needed, takes the next free number. (The recommendation in the chat named [v0.9.5] and [v0.9.6] for the seed kernel and the gate. The switch commit moves them by one.)

## 5. Tests

The order follows skill-stade-dev: adversarial tests first, then the implementation.

### New test file: `test/validate_contraction_gate.jl`

Each case checks two things: the route that the generator chooses, and parity with the CPU adjoint on the V100.
Each case also checks that the run changed more than zero elements.

| Case | Purpose |
|---|---|
| Narrow weight (4 tiles), long sum, with a bias-gradient atomic | The case of this plan. The twin route must run. |
| Narrow weight, long sum, no bias gradient | The route must stay the same as before. |
| Wide weight (16 tiles or more), with a bias gradient | The route must stay the same as before. |
| Short sum (one split) | The split must not add blocks. The route is the plain kernel or the old route. |
| Sum length not a multiple of the split | The last piece is short. Parity must hold. |
| One side smaller than 16 | The twin route must not run. |
| Zero-trip bounds (an integer argument 0) | The generated code must not fail. The result must match the CPU. |
| Two bias-gradient atomics in one group | The seed kernel must add both. |
| The same cases for the JACC backend | Both call sites must agree. |

### Sabotage tests

Skill-stade-dev says a guard that never failed is not known to work. For each new rule, change the rule on purpose and show that a test fails:

1. Count the split twice. A parity or route test must fail.
2. Drop the 16 limit on the sides. The "one side smaller than 16" case must fail.
3. Make the JACC site use the old rule. The agreement test must fail.

### Existing checks to run, with the flags of each mode

- `test/validate_corpus.jl` in halves, with the flags used to generate the code (`keep_push_pop=false`, `fuse_ii_loops=true` for GPU).
- `test/validate_zerotrip.jl`.
- `test/validate_corpus_gpu.jl` for the adjoint and the HVP.
- `test/validate_offload.jl`. An HVP must offload as well as its adjoint.
- `test/validate_adjoint_contraction.jl`, `test/validate_contraction.jl`, `test/validate_cublas.jl`, `test/validate_jacc_contraction.jl`.
- `test/validate_house_rules.jl` and `test/validate_seed_stable.jl`.

### Corpus

Add `fm_loss` to `test/val-corpus/` with its baseline. Rule 10 of skill-stade-dev requires one kernel for each syntactic shape. The shape is a three-layer network with a bias gradient and a long batch sum.
Add the GPU baseline in the `.gpu.yaml` namespace. The `int_lo` and `int_hi` range must keep the product of integers below 512 (8:12 works, 16:24 fails).

### Byte identity

Before and after each phase, generate the GPU text of every corpus kernel. Compare the files.
List every kernel with a change. Write one line for each change that says why the change is expected.
A change that has no reason is a defect.

## 6. Acceptance limits

| Quantity | Limit |
|---|---|
| Parity of every changed group with the CPU adjoint | Relative error below 1e-9, elements changed above zero |
| Time of any group that changes route | Not slower than before, within the run-to-run spread of the median of 20 runs. The spread is measured in Phase 0 (about 5% is expected). A waiver for one kernel needs the explicit approval of the owner. It is recorded in `claude/manual-stade-dev.md`. |
| mpnn_gather adjoint | Not slower than 1.5 ms (value before the change) |
| Flow-matching adjoint at width 128, batch 65536 | At most 20 ms, down from 85.9 ms |
| Kernels whose route does not change | Same generated text |

The 20 ms limit comes from the 13.5 ms of the test copy and gives room for the cuBLAS and seed kernel changes.
If a limit fails, the change does not merge. The gate is not made weaker to pass the test (skill-stade-dev, discipline rule 6).

## 7. Decisions of the owner

The owner asked for the recommendations to be used. The choices below are adopted.

| # | Decision | Choice | Reason |
|---|---|---|---|
| 1 | Measuring switch or scratch copy | Add the switch `STADE_TILE_GATE`. The default output stays byte-identical. | Experiments run through the normal cluster path and anyone can repeat them. STADE has switches of this kind already. A scratch copy cannot be repeated and can drift from the source. |
| 2 | One version or two | Two versions: the seed kernel first, the gate second. The switch has its own earlier commit. | A failure then points to one change. The seed kernel fix has value without the gate. |
| 3 | Regression limit | No regression beyond the measured noise. A waiver for one kernel needs the explicit approval of the owner and is recorded. | A blanket tolerance weakens the rule that a failing guard test means the gate is wrong. mpnn_gather stays at 1.5 ms or better. |
| 4 | cuBLAS error | Run Phase 1 first. An environment cause is fixed in the cluster setup, with no guard in STADE. A shape cause gets a guard in the cuBLAS plan. | STADE cannot see the library path. A workaround in STADE would hide a defect of the environment. |
| 5 | Switch after Phase 3 | Keep it, with the new rule as the default. The value `0` restores the old rule. | It gives a rollback and an A/B timing path, and the V100 values need a check on other GPU models. It costs one line. |

Open point: the cause of the cuBLAS error is not known. Decision 4 depends on the result of Phase 1.

## 8. Risks

| Risk | Control |
|---|---|
| The new rule makes a corpus kernel slower, as in the mpnn_gather case | Phase 0 measures every group before the rule is written. Section 6 blocks a regression. |
| The seed kernel change breaks a bias-gradient sum | Adversarial tests with two atomics, parity on the V100, a sabotage test |
| The CUDA and JACC sites disagree | One shared rule function, and an agreement test |
| cuBLAS fails on a narrow shape | Phase 1 before any route change that sends narrow shapes to cuBLAS |
| The result fits the V100 only | The tile counts and the 240-block target are V100 values (80 multiprocessors). The comment says so. A second GPU model is a later measurement. |
| The cluster poller ignores a job | Use `PF` names. Check the repository for a submission record after 5 minutes. |

## 9. Out of scope

- A JAX twin of the flow-matching loss. It follows this plan, so that the comparison uses the fixed code.
- Training of the flow-matching model.
- The output-layer kernel (2.1 ms). Phase 0 data decides if it needs its own plan.
- Float32 timing.
- Other GPU models.

## 10. Order of work

1. Phase 0 step 1 and 2: add the switch and check byte identity. Commit.
2. Phase 0 steps 3 to 7 (measure) and Phase 1 (cuBLAS). The two phases can overlap. Report the table, the noise spread and the cuBLAS cause.
3. Phase 2 (seed kernel). Commit when the tests pass.
4. Phase 3 (gate). Commit when the tests and the limits pass.
5. Phase 4 (documentation).

The cost is about 8 to 12 V100 jobs, most of them in Phase 0.
