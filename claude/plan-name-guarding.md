# Plan: name guarding in STADE

Date: 2026-12-10. Status: implemented in v0.9.0 (Phases 0 to 5, options A and B).

Differences between this plan and the implementation:

1. The reserved-name guard is not inside `parse_kernel`. The GPU stages and the validators read STADE output through `parse_kernel`, and that output holds `__` names by construction. The guard runs at the entry of `stade_tangent`, `stade_adjoint`, `stade_hvp`, at `agen_adjoint_unrolled`, `agen_hvp_unrolled` and `val_generate_baseline`. The exact form `__inl_<callee>_<site>_<i>` is allowed, because the file functions inline first.
2. Phase 0 found one more defect (kernel K6). A caller variable named like the inliner's rename of a callee local was overwritten, and the inlined kernel computed another result. No oracle saw it, because every oracle checks the inlined kernel. `inl_rename_map` now takes a `taken` set. Kernels without a clash are inlined as before.
3. Phase 0 results: user variables named `__cse_0`, `__cse_1` and `__oldb_0` gave a wrong derivative with no message. `__icse_0`, `__hcse_0` and `__ihcse_0` gave an undefined-variable error at run time. `__bnd_1` was accepted and correct. K5 (a callee named `<entry>_b`) was correct.
4. The tests are `test/validate_reserved_names.jl`, `test/validate_freeze_names.jl` and `test/validate_nested_names.jl`. The Burgers-size case is `benchmarks/pinn_burgers/nest_helper.jl`.

## 1. Purpose

STADE builds new names when it generates code. It builds shadow names (for example `wd`, `wb`, `wbd`). It also builds temporary names (for example `__cse_0`).
A name that the user wrote can be equal to a name that STADE builds. The generated code then uses one name for two things.
This plan lists the guards that exist today. It lists the gaps. It proposes a phased fix.

The case that exposed the gap is nested differentiation. A user feeds the output of `stade_tangent` back into STADE.
This case is not specific to PINNs. It applies to any second pass over generated code.

## 2. What exists today

One guard exists. It is a parse-time check.

| Item | Where | What it does |
|---|---|---|
| `parse_check_shadow_names` | `src/STADE.jl`, line 513. Called from `parse_kernel`, line 504 | Refuses a float variable whose name is another float variable's name plus `b`, `d` or `bd` |
| Error message | line 517 | Names both variables. Tells the user to rename one |
| Test | `test/validate_shadow_names.jl` | 7 cases (4 refused, 3 accepted). Checks that the message names both variables. Checks that the three corpora stay accepted |

The guard has these properties:

- It checks only float variables. Integer variables have no shadows, so this is correct.
- It checks only the source that `parse_kernel` receives.
- It was added after a real silent failure. A local `wd` next to an array `w` gave a tangent that wrote the local into the shadow array.

Four other mechanisms avoid clashes by construction. They are not guards.

| Mechanism | Where | How it avoids a clash |
|---|---|---|
| Inlining | `inl_rename_map`, line 440 | Callee locals get the suffix `_<callee>_c<site>` |
| Array-bound hoisting | `parse_hoist_array_bounds`, line 621 | Temporaries are `__bnd_<n>`. One counter per kernel |
| Common-subexpression temporaries | `emit_cse_*`, lines 1798 to 2060 | Four prefixes: `__cse_`, `__icse_`, `__hcse_`, `__ihcse_`. One counter per generated function. A fifth prefix, `__oldb_`, holds captured adjoints |
| Kernel names on the GPU | `cgen_kernel_fname`, line 12274 | The name holds the backend tag, the owner name and an index |

The source also holds comments that show the same worry in other places. Examples are lines 12286 (`fld` has the shadow `fld`, so `max` is used) and 12758 (`Base.cld`, not `cld`).
Each time, the fix was a local workaround.

## 3. Gaps

### G1. No guard for generated temporaries (silent, wrong result)

`parse_kernel` accepts any variable name that starts with `__`. The source has no reserved-prefix check.
The source contains at least 15 prefix families that STADE builds. Examples: `__cse_`, `__icse_`, `__hcse_`, `__ihcse_`, `__oldb_`, `__bnd_`, `__inl_`, `__idx_`, `__sbase_`, `__gh_`, `__ga_`, `__ct_`, `__jacc_`, `__tid`.
Each counter starts again at 0 for each generated function.

I observed the failure in the Burgers capability test. The first tangent wrote `__cse_0` to `__cse_N`. The second tangent started its own counter at 0 and used the same names.
The generated code ran. It gave u_xx equal to zero everywhere. STADE reported no error.
Renaming the first pass temporaries (`__cse_N` to `__t1cse_N`) gave the correct result.

Hypothesis, not yet verified: the common-subexpression pass finds its own temporaries by prefix (`emit_cse_is_temp`, `emit_cse_prune`, `emit_cse_renumber`, `hvp_register_temp_shadows!`).
It treats an input name with the same prefix as its own temporary. It can then prune or renumber it, or give it the wrong shadow.
Phase 0 must confirm the mechanism before any fix.

### G2. A generated file cannot be fed back without manual work

The shadow guard refuses generated tangent output, because it holds both `b1` and `b1d`. The refusal is correct and loud.
The user has no tool to fix it. The only way is to rename variables by hand.
The Burgers probes (`nest_probe2.jl`, `nest_probe3.jl`) did this with ad hoc string substitution. A user would not find this alone.

### G3. The shadow guard covers only one rule

It does not cover the following cases. Phase 0 must check each one.

1. A user kernel name that equals a generated function name (`<name>_d`, `<name>_b`, `<name>_hv`). This matters when one file holds several kernels.
2. A user variable that equals an `initstacks_*` helper name or a stack variable name.
3. An inlined callee local that has the same name as a caller variable. The suffix makes this unlikely, but nothing proves it.
4. The three corpus files that contain `__` in comments only (`cse_intoffset.jl`, `early_stage_offset.jl`, `red_two_locals.jl`). They are not a problem. They show that no corpus source uses a `__` name as a variable.

## 4. Constraints from skill-stade-dev

- No `module`, no `struct`, no global `const`. Lookup tables are built inside the function that uses them.
- Each function name carries its stage prefix. A new check in the parser is `parse_*`. A rename helper for users is `stade_*`. Only `io_*` touches files.
- Stage functions are pure.
- The public flag surface has exactly two flags: `keep_push_pop` and `fuse_ii_loops`. No new keyword is allowed. A new feature must be a separate function.
- The shadow naming rule (primal name plus `b`, `d`, `bd`) is a frozen data shape. Do not change it. Generated files, tests and users depend on it.
- No corpus-specific code in `STADE.jl`.
- Every new guard needs a sabotage test.
- A change that alters generated code for ordinary input is not allowed in Phases 1 and 2. Both phases must keep the output byte-identical.

## 5. Options

| Option | What it does | Cost | Risk |
|---|---|---|---|
| A. Refuse | The parser refuses any input variable that starts with a reserved prefix. The message says how to fix it | Small | A user who feeds generated code back gets an error. Needs a fix path (option B) |
| B. Freeze helper | A pure function renames every clashing name to a neutral name. The user calls it between passes | Medium | The helper must rename correctly. Needs its own tests |
| C. Fresh names | The generators skip every name that already exists in the input. The prefix matching in the common-subexpression pass changes to set membership | Large | Changes core code. Needs a full corpus, zero-trip and GPU run |
| D. Pass tag | Each generated name carries a pass depth, for example `__cse2_0` | Medium | Changes generated names. Breaks stored generated files and tests |

Recommendation: do A and B. Do C only if the owner wants nested differentiation without a helper step.
Do not do D. It changes every generated file for a rare use case.

Reason: A turns the silent failure into a loud one. B gives the user a way forward. Neither one changes generated code for ordinary input.

## 6. Phases

### Phase 0. Adversarial kernels and diagnosis (no change to `STADE.jl`)

1. Write adversarial kernels first. Each one must show a failure today.
   - K1: a user variable `__cse_0` that the common-subexpression pass could adopt.
   - K2: a user variable `__icse_0`, `__hcse_0`, `__oldb_0` and `__bnd_1` (one kernel each).
   - K3: a tangent output fed back to `stade_tangent` (the Burgers case, small network).
   - K4: a tangent output fed to `stade_adjoint` and to `stade_hvp`.
   - K5: two kernels in one file where one is named like a generated function of the other.
   - K6: an inlined callee whose local has the same name as a caller variable that carries the inlining suffix.
2. For each kernel, record: accepted or refused, and correct or wrong against finite differences.
3. Confirm or reject the hypothesis in G1. Print the generated code. Read it. Do not trust `ok=true`.
4. List the call sites of `parse_kernel` (22 today). For each one, record whether it receives user source or generated code. Also record where `inl_inline_calls` runs relative to `parse_kernel`. The inliner creates `__inl_` names. A reserved-prefix guard must not refuse them.
5. Collect the full list of names that STADE builds, with their prefixes. This list is the input for Phase 1. Build it by reading the source. Add a test that fails when a new prefix appears in the source and is not in the list.

Exit gate: a table of kernels with the current result. The owner decides to continue.

### Phase 1. Reserved-prefix guard (option A)

1. Add `parse_check_reserved_names`, called next to `parse_check_shadow_names`.
2. Rule: refuse any variable (argument, local or loop variable) whose name starts with `__`. One rule for all families is simpler than a list. It also covers families added later.
3. Run the check on the raw input, before the inliner and before hoisting. STADE-built names then never reach it.
4. Error message: name the variable. Say that the prefix `__` is reserved. Say that the user can run the freeze helper (Phase 2) when the source is generated code.
5. Keep the shadow guard as it is.
6. Keep generated stored files out of the guard where tests read them. The existing test already skips `_b`, `_d` and `_hv` files. The new test must do the same.

Tests:

- New file `test/validate_reserved_names.jl`. Cases: each prefix family is refused. A name with one underscore (`_cse_0`) is accepted. A name that contains `__` inside (`a__b`) is accepted. The message names the variable.
- Sabotage: remove the call. K1 and K2 must go from refused to accepted, and the test must fail.
- Check that the three corpora stay accepted.
- Check that the generated code is byte-identical for every corpus kernel. Compare hashes before and after.

### Phase 2. Freeze helper (option B)

1. Add `stade_freeze_names(expr, tag)`. It is pure and works on an `Expr`. `tag` is a positional string, for example `"p1"`.
2. It renames exactly the names that clash:
   - every variable that starts with `__`, and
   - every float variable that is the shadow of another float variable (the same rule as the shadow guard).
3. The new name is neutral. It does not start with `__`. It does not end in `b`, `d` or `bd` after the primal name. It includes the tag. It is checked against all names in the kernel, and a number is added when the name is taken.
4. The helper renames arguments too. Argument order does not change. The function name does not change. It returns the new `Expr` and a map from old to new names, so the user can read the result.
5. Add `stade_freeze_names_file(in, out; tag)`. It is the only part that uses `io_*`.
6. The helper must not rename a name that is not a clash. Ordinary kernels return unchanged.

Tests:

- Idempotent: a second run changes nothing.
- No clash remains: run the shadow guard and the reserved guard on the output. Both must accept.
- Meaning is kept: run the original and the frozen kernel on random data. The outputs must be equal.
- Sabotage: skip the rename of the temporaries. The reserved guard must refuse the output, and the test must fail.

### Phase 3. Nested differentiation test (regression)

Use the shape that exposed the gap.

1. A small network (width 3). `stade_tangent` twice with the freeze helper between the passes. Compare u_xx with finite differences.
2. Adjoint of the frozen second tangent. Run the four oracles (tangent, adjoint, HVP, dot-product identity) with both flag settings.
3. The same test without the helper must produce a loud error. It must not produce a wrong value.
4. Zero-trip draws (`int_lo = 0`) with signal.
5. Add the Burgers files from `benchmarks/pinn_burgers` as a larger case, after the small one passes.

### Phase 4. Documentation

1. Add one rule to skill-stade: do not start a variable name with `__`. Do not name a float variable like the shadow of another one. Give one example of each.
2. Add a short section to `claude/manual-stade-dev.md`: the list of name families, the guards, and the freeze helper.
3. Update `benchmarks/pinn_burgers/README.md`. Replace the manual renaming steps with the helper.
4. Propose the skill-stade edit with `propose_skills`.

### Phase 5. Regression

1. Full corpus with both flag settings.
2. Zero-trip corpus.
3. Byte-identical generated code for all corpus kernels (Phases 1 and 2 add no code to the generators).
4. No GPU job is needed for Phases 1 to 3, because no generator changes. A GPU parity job is needed only if the owner chooses option C.
5. Commit with the prefix `[v0.8.N]`. One commit per phase.

## 7. Option C, if the owner chooses it

This option removes the need for the helper. It changes the generators.

1. Collect every name in the input kernel once, at the start of each generation stage.
2. Build each temporary name with a function that skips names in that set.
3. Replace the prefix tests (`emit_cse_is_temp` and the others) with membership in the set of names that this pass created. The pass then ignores input names that look like temporaries.
4. Add a sabotage test for each changed function.
5. Run the full corpus, the zero-trip corpus, the offload validators and a V100 parity job. The audit rule from skill-stade-dev applies: search for state that is assigned from a recursion into a loop body.

Shadow names stay as they are. The shadow suffix rule is frozen, so the shadow guard stays a refusal.

## 8. Risks

| Risk | Control |
|---|---|
| The guard refuses names that STADE itself builds before the parser | Phase 0, item 4. Run the check on raw input only |
| The reserved guard refuses stored generated files in test code | Reuse the skip rule of `validate_shadow_names.jl` |
| The freeze helper renames too much and breaks meaning | The meaning-kept test. The no-change test for ordinary kernels |
| A new prefix appears and the list is not updated | The test in Phase 0, item 5. The single rule `__` covers new prefixes |
| The hypothesis in G1 is wrong | Phase 0 confirms it before Phase 1 starts. The fix may then change |

## 9. Decisions for the owner

1. Is a refusal of every `__` name acceptable? A user can no longer use such a name. No corpus source does today.
2. Is the helper (option B) enough, or does the owner want option C?
3. Should the helper rename arguments? Renaming keeps the argument order. It changes the names in the generated signature.
4. Should Phase 0 also cover function-name clashes (G3, items 1 and 2)? This adds work and no new risk.

## 10. Estimate

| Phase | Work |
|---|---|
| 0 | Small. Mostly reading and 6 kernels |
| 1 | Small. One function, one test file |
| 2 | Medium. One helper, four tests |
| 3 | Small. Reuses the Burgers probes |
| 4 | Small |
| 5 | Medium. Runs are long, no GPU time |
