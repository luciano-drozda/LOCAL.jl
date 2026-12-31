# Implementation plan: random-kernel tester for STADE

Status: steps 1 to 3 are done (v0.16.0). The wrong gradient that step 3 found is fixed (v0.16.1), and its two crashes are fixed (v0.16.2). The work on the crashes found one more wrong gradient, which is fixed (v0.16.3). Step 4, the `ownership` oracle, is done (v0.17.0). It found one defect in the GPU code, which is fixed (v0.17.1). Step 5, the acceptance test, is done (v0.17.2). The tester found all four defects. Steps 6 and 7 are done (v0.18.0). Step 6 is smaller than planned: there is no reducer.

## 1. Goal

The tester writes random kernels that obey `skill-stade`. STADE differentiates each kernel. The tester then checks the results against independent references.

The target is the worst defect class: STADE generates code, the code runs, and the result is wrong. Several recent defects were of this class. The corpus holds only the shapes that a person thought to write.

## 2. What the repository already has

| File | What it does | What it does not do |
|---|---|---|
| `test/fuzz_int_state.jl` | Random kernels around integer state. Checks derivative values. | Covers one family of shapes. |
| `test/fuzz_fp_entry.jl` | Random fixed-point loops. Checks derivative values. | Covers one family of shapes. |
| `test/validate_battle_random.jl` | 200 random loop nests. Checks how STADE offloads each loop. | Does not check derivative values. |
| `test/validate_ownership.jl` | Runs generated GPU code on a CPU shim. Reports shared writes. | Runs a fixed list of kernels. |

The new tester reuses the oracles of `fuzz_int_state.jl` and the shim of `validate_ownership.jl`. An oracle is a reference that decides if a result is correct. The two old fuzzers stay as they are.

## 3. Rules of the design

1. **The primal is the truth.** Each derivative must agree with a reference that comes from the primal.
2. **Only the primal can discard a kernel.** A STADE result must never cause a discard. Otherwise a defect can hide itself.
3. **The generator obeys the contracts that STADE trusts** (section 4).
4. **A refusal is not a pass.** The tester counts each refusal with its reason. An unknown reason is a failure.
5. **A dead process is not a pass.** The tester writes each seed to disk before it runs the seed. It reports a seed without a result as `died`.
6. **Each failure keeps its source and its input.** A seed alone is not enough, because Julia versions can give different random streams.

## 4. Contracts of the generator

A kernel that breaks one of these contracts gives a false alarm.

- The indices of a gathered plain write are a permutation.
- A symbolic size in an index is at least 1.
- Each index is in range for each draw.
- No finite-difference step changes a branch or a `while` condition.
- No intermediate value is near a point where the function is not smooth. The tester compares two step sizes of the primal and discards a kernel when they disagree.
- Each function call has a bounded argument, so that values do not overflow.

## 5. Kernel grammar

The generator builds a small tree, then prints it as Julia source. The tree also lets the tester remove parts of a failing kernel (section 8).

| Level | Shapes |
|---|---|
| 1 | Elementwise loops, fused nests with `div` and `mod`, stencils with separate boundary statements, reductions into a length-1 array, gathers, scatter accumulations. |
| 2 | Loops that carry a value, time loops, scalar temporaries that live across iterations, affine, `div`, `mod` and reversed indices, two threads that reach one element. |
| 3 | Integer counters, an integer that the body reads before it assigns it, swaps, a scalar argument that the body assigns, data-dependent branches, `while` loops. |

The generator records which features each kernel has. A run fails if a feature appears in no accepted kernel.

## 6. Oracles

| Oracle | Modes | Reference |
|---|---|---|
| `adjoint_fd` | adjoint, split adjoint | Central differences of the primal, at each input entry. |
| `tangent_fd` | tangent | Central differences of the primal. |
| `dot` | tangent and adjoint | The dot-product identity. |
| `hvp_fd` | HVP | Central differences of the generated adjoint. |
| `state` | adjoint, split adjoint | Every value that the primal gives each array element (see below). |
| `ownership` | GPU code, `:cuda` | The CPU shim: no element depends on the order of the threads. |
| `gpu_fd`, `state` | GPU adjoint | The same references as `adjoint_fd` and `state`, on the CPU shim. |
| `gpu_hvp_fd` | GPU HVP | Central differences of the CPU adjoint. |

The adjoint does not leave each array at the final value of the primal. The reverse sweep pops saved values back. An element can end at its input, at an intermediate value or at its final value. The `state` oracle accepts each of these. It fails when an element holds any other value.

The `dot` oracle cannot see an error that the tangent and the adjoint share. The `hvp_fd` oracle cannot see an error of the adjoint. For this reason, `adjoint_fd` and `tangent_fd` run for each kernel.

Each mode runs with each legal combination of `keep_push_pop` and `fuse_ii_loops`. The split adjoint has a fixed combination.

## 7. Results

Each pair of kernel and configuration gets one result.

| Result | Meaning | Is it a failure? |
|---|---|---|
| `ok` | All oracles pass. | No |
| `refused` | STADE refuses with a listed reason. | No, but the tester counts it |
| `wrong` | An oracle fails. | Yes |
| `crash` | STADE or the generated code stops with an unlisted error. | Yes |
| `died` | The process gives no result. | Yes |
| `no_signal` | The primal changes no value. | Discard |
| `shared_primal` | Two threads share an element of an array that the primal itself writes twice. | No, but the tester counts it |
| `invalid` | The primal itself stops with an error. | Generator defect |

The file `test/random_known.tsv` lists the failures that are known and not yet fixed. A new row fails the test. A row that no longer appears also fails the test, so that the file stays correct.

## 8. Reduction of a failing kernel

A random kernel is hard to read. The tester removes statements, loops and branches one at a time. It keeps a removal if the same oracle still fails. It stops when no removal keeps the failure.

The tester writes the small kernel, its input and the failed oracle to one file. A person decides if the file goes into `test/random-defects/`. It moves to `test/random-corpus/` when the defect is fixed.

## 9. Files

| File | Content |
|---|---|
| `test/random_lib.jl` | Grammar, printer, inputs, oracles. Function prefix `rk_`. |
| `test/random_run.jl` | Command line: `FIRST_SEED LAST_SEED OUTDIR`. |
| `test/random_long.jl` | The long run on new seeds, with a report. Command line: `FIRST_SEED LAST_SEED OUTDIR JOBS`. |
| `test/validate_random_kernels.jl` | Fixed seeds for the suite. Sets its exit code. |
| `test/random_known.tsv` | Known failures and refusal reasons. |
| `test/ownership_shim.jl` | The CPU shim that runs the CUDA code. |
| `test/random-corpus/`, `test/random-defects/` | Adopted kernels: fixed ones and open ones. |

`src/STADE.jl` does not change in this plan. Each defect that the tester finds gets its own change.

## 10. Steps

| Step | Work | Done when |
|---|---|---|
| 1 | Core: one level-1 shape, `tangent_fd` and `adjoint_fd`, result table. Measure the time of one seed. | A planted error in a copy of STADE gives `wrong`. |
| 2 | All level-1 shapes, all CPU oracles, all flags. | Each shape appears in an accepted kernel. |
| 3 | Levels 2 and 3. | Each feature appears in an accepted kernel. |
| 4 | `ownership` oracle. | A planted shared write gives `wrong`. |
| 5 | Acceptance test on old versions (section 11). | The tester finds all four defects. |
| 6 | Reduction of failing kernels. | Each defect of step 5 gives a kernel that a person can read at once. |
| 7 | Suite entry, known-failure file, long run on `rome`. | The full suite passes, and the long run has a report. |

A long run uses new seeds on `rome`. The number of parallel processes must fit the memory of the node. The v0.14.4 suite run can show how much memory the processes need.

### Results of steps 1 and 2

- The generator makes 1 to 3 blocks of the level-1 shapes. Some loop bodies also hold two scalar temporaries, because `fuse_ii_loops` acts on such loops.
- Each kernel runs in 10 configurations: tangent, 4 adjoint, 4 HVP and the split adjoint.
- One run of 6000 seeds on `rome` kept 5994 kernels. All 59940 results were `ok`. It found no refusal and no dead process. It took 436 s.
- Each of four planted errors makes its oracle fail: `tangent_fd`, `adjoint_fd`, `state` and `hvp_fd`.
- The tester found no defect in STADE so far.

### Results of step 3

- The generator adds the shapes of levels 2 and 3, and loop nests that are not flattened.
- Modifiers change a block after it is written: a condition around one assignment, a loop in the other order, temporaries before an assignment, and a time loop (counted or `while`). A time loop can hold all blocks.
- STADE refuses `keep_push_pop = false` and the split adjoint for a `while` loop. It also refuses them for most integer state. Those kernels are checked with `keep_push_pop = true` only.
- The first version of the shapes passed, but it did not catch the fusion defect of v0.13.0. Three shapes were missing: temporaries in loops with dependent iterations, a write to one fixed element in each pass, and a write to `t[i]` and `t[i + 1]`.
- Now the tester catches the defects of v0.13.0 and v0.13.1 when each one is put back in a copy of STADE. Step 5 still has to run the old versions.

### Defects found in step 3

One run of 16000 seeds on `rome` kept 14971 kernels. It found two crashes. The reduction of one crash gave a third defect. The first row is fixed in v0.16.1. The next two rows are fixed in v0.16.2, and the last row in v0.16.3. An open defect keeps its kernel in `test/random-defects/`, because other validators walk every `*-corpus` directory and expect each kernel to work.

| Kernel | Result | Configurations |
|---|---|---|
| `accumulation_reads_its_target` | Wrong gradient with no error | All adjoint, split and HVP, with default flags too |
| `sizing_replays_half_a_local` | `UndefVarError` in `initstacks_*` | `keep_push_pop = false` |
| `loop_variable_is_also_a_scalar` | `BoundsError` in the adjoint | `keep_push_pop = false` |
| `two_retired_bounds_nested` | Wrong gradient with no error | Default flags, and `keep_push_pop = false` with an outer loop |

- The wrong gradient is present in v0.10.0 and in v0.12.0. No kernel of `val-corpus/` or `benchmarks/` has this shape with an index that can be equal to the target.
- The HVP check cannot see it, because its reference is the adjoint. A comparison with the primal showed that the HVP is wrong.
- v0.16.1 fixes the wrong gradient, and the generator now writes this shape (feature `self_read`). `validate_accum_alias.jl` is the regression test. It compares the HVP with differences of the tangent, not with the adjoint.
- `keep_push_pop = false` now refuses `loop_variable_is_also_a_scalar`, because its inner loop is triangular.
- The loop variable defect also gave a wrong gradient with no error, when a saved value had the name of a loop variable. The 16000 seeds did not write this shape. The generator now writes it (feature `loopvar_scalar`).
- `validate_stack_sizing.jl` is the regression test of the two crashes.
- The last row of the table has two nested loops, and each one has a reassigned bound. No seed wrote this shape. It was found by hand in v0.16.2.
- Two nested `while` loops that carry one integer had the same error. It was found by hand in v0.16.3.
- The generator now writes both shapes (features `nested_bounds` and `nested_while`), and each one shows the error of v0.16.2. `validate_stack_order.jl` is the regression test.

### Results of step 4

- Each kernel now runs in 14 configurations. The 4 new ones are the GPU adjoint and the GPU HVP, each with and without `fuse_ii_loops`. They use `keep_push_pop = false`, which is the only GPU form.
- The CPU shim runs the CUDA code in two thread orders. Half of the seeds use the default options of `stade_gpu`. The other half set each size limit to its lowest value.
- When fusion gives the same code, that code runs once.
- The shim cannot run the warp-atomic helpers. It now reports that no warp is fully active, so each helper takes its plain atomic.
- Each of four planted errors makes its oracle fail: two shared writes (`ownership`) and two wrong values (`gpu_fd` and `gpu_hvp_fd`).
- The GPU check makes a batch of 50 seeds about two times slower (133 s to 268 s on 2 cores).
- One run of 16000 seeds on `rome` kept 15030 kernels. Of them, 7720 accept `keep_push_pop = false`. For the GPU adjoint, 7599 were `ok`, 106 were `shared_primal` and 15 were `wrong`. It found no crash and no wrong value. The run took 53 minutes.
- All 15 `wrong` kernels had the defect below. A script checked the generated code of each one.
- With the fix, the same 16000 seeds give no failure. For the GPU adjoint, 7630 are `ok` and 90 are `shared_primal`.
- A scan of `val-corpus/`, the other corpora and `benchmarks/` found the code pattern of the defect in five kernels. By inspection, the index of each one is one-to-one. The scan read 426 GPU adjoints.
- The passes for large arrays run seldom or never on these kernels. These passes are the contraction, row-block, column-block and cuBLAS passes. `validate_ownership.jl` still has to cover them.

### Defect found in step 4, fixed in v0.17.1: a saved value turns an addition into a plain store

```julia
for i = 1:n
    a[i] = a[i] + y[i] * y[i]      # reads y, so the adjoint must restore it
end
for k = 1:n * m
    i = div(k - 1, m) + 1
    y[i] = y[i] + b[k] * b[k]      # a row sum in one flattened loop
end
for i = 1:n
    s[1] = s[1] + y[i] * y[i]
end
```

- The kernel obeys `skill-stade`: the addition does not depend on the order of the threads.
- The CPU code was correct.
- The CUDA adjoint saved the old `y[i]` in the kernel that added to it. The kernel held `t = y[i]`, a store of `t` to the stack, and `y[i] = t + …`. The atomic add was lost.
- The restore in the reverse loop had the same fault. Each thread of a row wrote a different saved value to `y[i]`.
- The column sum `y[j]`, two nested loops and the index `(i - 1) * m + j` did not have the defect.

The fix is in `cgen_split_loop_gate` (`cgen_stacked_shared_arrays`):

- It applies to a loop that copies elements of an array into a stack, or back out of one.
- It runs the index arithmetic with three sets of sample sizes. An element must be shared by two iterations in each set.
- Such a loop runs in one thread. So its order is the order of the CPU code.
- The GPU code of the 515 kernel files in `test/` and `benchmarks/` did not change (primal, adjoint and HVP).
- On a V100, ten shapes matched the CPU to 8e-15 for the adjoint and the HVP. The old code was wrong by 62% to 100% on the row sum.
- The cost is speed. At `n = m = 1024` the adjoint of the flat row sum takes 579 ms in one thread. The same sum as two nested loops takes 1.5 ms.
- The kernels are in `test/random-corpus/`: `flat_row_sum_saves_its_target.jl`, `flat_antidiagonal_sum_saves_its_target.jl` and `inner_loop_row_sum_saves_its_target.jl`.

A later change can keep such a loop parallel. It saves the whole array once before the loop, and restores it once.

### Finding of step 4: a flattened loop with a colliding plain write

```julia
for k = 1:n * m
    i = div(k - 1, m) + 1
    j = mod(k - 1, m) + 1
    p = i + j - 1
    a[p] = y[k] * y[k]
end
```

- Several values of `k` give the same `p`. The last one must win.
- The CPU code is correct.
- The CUDA code of the primal runs one thread for each `k`. Its values then depend on the order of the threads. STADE gives no error.
- Since v0.17.1, the CUDA adjoint and HVP of such a kernel run in one thread, because they save the old value.
- The same applies to `p = (i - 1) * 2 + j` when `m > 2`.
- STADE does this on purpose. It cannot prove that the usual layout `(i - 1) * m + j` has no collision, so it trusts each plain write (comment above `cgen_race_write_arrays`).
- Such a kernel breaks rule 2 of `skill-stade`, because its iterations are not independent. STADE runs `a[div(i - 1, 2) + 1] = …` in one thread.
- The tester detects this case with no help from STADE: it runs the primal and records each plain write. It then reports `shared_primal`.
- Decision for you: keep the trust for the primal, or make STADE run the primal loop in one thread when the sample sizes show a shared element.

## 11. Acceptance test

A tester that never fails proves nothing. The repository history gives four real defects. The tester runs against each old `src/STADE.jl` through the variable `STADE_SRC`.

| Defect | Old version to test | Oracle that must fail |
|---|---|---|
| `fuse_ii_loops` reorders dependent iterations | `5f791f0` | `adjoint_fd` |
| An integer is read before the block assigns it | `10a8c86` | `adjoint_fd` |
| The split adjoint loses a reassigned scalar argument | `10a8c86` | `adjoint_fd` on the split adjoint |
| Two GPU threads write one element | `db31ada` | `ownership` |

If the tester misses a defect, the grammar or an oracle is too weak. Correct it before step 7. Do not write a special case for the old defect.

### Results of step 5

The tester needed no change. One run on `rome` used the same 6000 seeds on four versions: the three old versions and `1f5ad57`, which fixes the fourth defect. An old version also has defects that later versions fix. So a row counts for a defect only when it fails on the old version and not on the version that fixes it.

| Defect | Compared versions | Rows that count | Seeds | Oracle |
|---|---|---|---|---|
| `fuse_ii_loops` reorders dependent iterations | `5f791f0`, `10a8c86` | the fused configurations | 315 | `adjoint_fd`, `gpu_fd` |
| An integer is read before the block assigns it | `10a8c86`, `db31ada` | `adjoint` | 276 | `adjoint_fd`, `state` |
| The split adjoint loses a reassigned scalar argument | `10a8c86`, `db31ada` | `split`, when `adjoint` passes | 50 | `adjoint_fd` |
| Two GPU threads write one element | `db31ada`, `1f5ad57` | the GPU configurations | 75 | `ownership` |

The shortest failing kernels of each defect show its cause:

- Fusion: each iteration writes `z[1]`.
- Integer read: `p1 = o1 + 1` comes before `o1 = mod(i, n)`.
- Split adjoint: `c = sin(c * b[1])` changes a scalar argument.
- Two threads: the index is `div(i - 1, 2) + 1`.

Limits:

- Only 7 of the 75 seeds of the fourth defect give `wrong`. In these, the primal adds into the shared element. The other 68 seeds give `shared_primal`, because the primal writes the element twice. `shared_primal` does not fail the suite. `validate_plain_write_gate.jl` covers that case.
- A fixed set of 60 seeds is a weak guard for a rare defect. From the rates above, the chance that it holds a failing seed is about 40 % for the split adjoint and 7 % for the fourth defect. The long run on `rome` is the guard for such defects.
- The run used Julia 1.11.9. Another Julia version draws other kernels from the same seeds.

To run one old version again: write it to a file with `git show 5f791f0:src/STADE.jl`, then set `STADE_SRC` to that file and run `random_run.jl`.

### Results of steps 6 and 7

Step 6 has no reducer. With many failing seeds, the shortest failing kernel already has a few lines and shows its cause. The report of the long run prints that kernel for each group of seeds with the same failures. Write a reducer when one failure gives only a long kernel.

Step 7:

- `random_long.jl` runs blocks of new seeds in child processes. The memory limit of the node sets the number of processes. It writes `report.md` and exits with 1 on a failure.
- `validate_random_kernels.jl` checks the long run on six seeds, with and without a planted failure.
- `random-corpus/` holds one kernel for each of the four old defects. Each one fails on its old version and passes now. So the suite finds these defects on each run, not only by chance.

| Kernel in `random-corpus/` | Defect |
|---|---|
| `fused_loop_writes_one_element.jl` | `fuse_ii_loops` reorders dependent iterations |
| `integer_read_before_assigned.jl` | An integer is read before the block assigns it |
| `split_reassigned_scalar.jl` | The split adjoint loses a reassigned scalar argument |
| `two_threads_add_to_halves.jl` | Two GPU threads write one element |

To run the long run on a cluster node: `julia test/random_long.jl FIRST LAST OUTDIR`. Use seeds that no run had before.

The first long run used seeds 100001 to 132000 on a `rome` node (v0.18.0, Julia 1.11.9). It took 6500 s with 71 processes.

| Result | Seeds |
|---|---|
| Kernels checked | 29973 |
| Skipped: no signal | 2001 |
| Skipped: too large | 21 |
| Skipped: not smooth | 5 |
| Failures | 0 |

STADE refused `keep_push_pop = false` for about half of the checked kernels (14505 without fusion). Each kernel with an integer counter, an integer write or a `while` loop had a refused configuration. So the GPU checks do not cover those shapes.

The full suite on `rome` passed 206 of 207 tasks. `validate_gather_stencil` failed in two runs, because a child process died two times with signal 11 and no Julia error. Each of its cases passed in at least one of the two runs. The cause of this fault is not known.

### Random kernels on a V100 (v0.18.1)

The stand-in does not compile the GPU code. So one job took seeds 100001 to 100840 to a V100. It compiled the CUDA adjoint and HVP of each accepted kernel and compared them with the CPU, at a small size and at a large size.

| Result | Kernels |
|---|---|
| Accepted for the GPU | 392 |
| Refused | 391 |
| Skipped: no signal, too large, or the large inputs overflowed | 57 |
| Did not compile | 13 |
| Wrong values | 0 |

A control with the row-sum code before v0.17.1 gave wrong values, so the job can see a race. All 13 kernels had one cause: the probe of a coarsened kernel got `cb[1]` for the box `cb`. The fix is in v0.18.1.

A second job on the V100 confirmed the fix. The 13 kernels compiled and matched the CPU. The code before the fix did not compile any of them.

The job was not added to the repository. Run it again after a large change to the GPU code.

## 12. Risks

| Risk | Answer |
|---|---|
| False alarms from finite differences | Inputs stay away from thresholds. Two step sizes must agree for the primal. |
| Too many refusals, so that little is tested | Report the refusal rate for each feature. Change the grammar when a feature is almost always refused. |
| The shim differs from a real GPU | The shim runs one thread at a time and no warp helper. A later V100 run can check a sample. |
| The shim or a validator does not work with an old version | Keep the harness outside `src/`. Record each version that it cannot load. |
| Generated functions use much memory in one process | Start a new process after a fixed number of seeds. |

## 13. Not in this plan

- Fixed-point adjoints. `fuzz_fp_entry.jl` covers them.
- Checkpoints, `stade_ddp` and JACC output. Add them after step 7.
- Real GPU runs.
- Performance checks.

## 14. Decisions for you

Each decision has a default. Work can start with the defaults.

1. **GPU scope.** Default: the ownership check on the CPU shim, and no V100 run.
2. **Suite cost.** Default: the fixed seeds stay below 10 minutes on one core. After step 4 the whole test takes about 21 minutes on 2 cores. It took 30 minutes on `rome` with all tests in parallel.
3. **Found defects.** Default: the tester records each defect in `random_known.tsv`, and I report it before I fix it.
