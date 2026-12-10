# STADE and a 1D Burgers PINN: capability test

Date: 2026-12-10. No network was trained. This test checks only whether STADE can differentiate the PINN loss.

## Question

Can STADE differentiate the loss of a physics-informed neural network (PINN) for 1D viscous Burgers?

The equation is u_t + u u_x - nu u_xx = 0, with nu = 0.01/pi.
The network has 2 inputs (x, t), three tanh layers of width W, and 1 output.
The loss has a residual term at collocation points and a value term at initial and boundary points.
The residual term needs u_x, u_t and u_xx. The gradient with respect to the weights therefore needs second derivatives of the network.

## Answer

Yes. Route 1 works and passes every check, on the CPU and on the V100.
Route 2 works with one `stade_freeze_names` call between passes (see "Finding").

## Route 1: hand-written jets in one kernel

`burgers_pinn.jl` follows skill-stade. For each collocation point and neuron, the kernel carries the value and the derivatives d/dx, d/dt and d2/dx2 through each tanh layer.
The residual and the loss come from these jets. STADE then differentiates the whole kernel with the adjoint.

Checks:

| Check | Result |
|---|---|
| Jets against central finite differences of an independent matrix network (`check_jets.jl`, W=6) | relative difference 2.0e-9. PASS |
| Same check with one sabotaged jet term (`2.0*h*d*sx*sx` changed to `1.0*...`) | relative difference 2.3e-5. FAIL as intended |
| STADE oracles, GPU flags (`keep_push_pop=false`, `fuse_ii_loops=true`, widths 3 to 5) | tangent 6.5e-9, adjoint 1.1e-8, HVP 4.9e-9, dot-product identity 9.7e-15. All ok |
| Same oracles, zero-trip widths 0 to 3 | tangent 1.1e-9, adjoint 2.7e-9, HVP 1.2e-9, dot-product 6.1e-16. All ok |
| Same oracles, default flags | tangent 6.5e-9, adjoint 1.1e-8, HVP 4.9e-9, dot-product 4.4e-15. All ok |
| GPU offload report (`gpu_report.jl`) | 23 loop nests (15 adjoint, 8 primal). All offloaded (`:kernel`, `:ok`). The adjoint has no `push!`/`pop!` |
| V100 parity, adjoint, widths 3 to 5 (`results/PB1.json`) | max relative error 3.1e-14, 1755 elements changed. ok |
| V100 parity, HVP, widths 3 to 5 (`results/PB2.json`) | max relative error 2.7e-13, 3510 elements changed. ok |
| V100 parity, adjoint, widths 16 to 24 (`results/PB3.json`) | max relative error 1.9e-12, 43422 elements changed. ok |

The STADE oracles compare the adjoint with the primal of the same kernel. They cannot find a wrong jet formula.
`check_jets.jl` covers this gap. It was sabotage-tested.

## Route 2: nested tangent (no hand-written jets)

`net_u.jl` is a plain value-only network. Two tangent passes give u_xx. The adjoint of the result gives the weight gradient.

Result: it works. Since v0.9.0 the renaming step is one call, `stade_freeze_names(expr, tag)`. `nest_helper.jl` shows the route.

1. `t1 = stade_tangent(net_u)`.
2. `stade_tangent(t1)` is refused. The message names the `__cse_` temporaries and the fix.
3. `fr = stade_freeze_names(t1, "p1")` renames the temporaries and the shadow names of the first pass.
4. `t2 = stade_tangent(fr.expr)`.
5. A loss on u_xx is added to `t2`. `stade_freeze_names` runs again (tag `p2`) before the adjoint.

Result with the helper (width 6):

- u_x agrees with finite differences to 1.7e-8.
- u_xx agrees with finite differences to 3.9e-7 (finite-difference noise).
- The loss on u_xx passes all four oracles with both flag settings: tangent 2.0e-8, adjoint 9.9e-9, HVP 7.0e-9 (7.5e-9 with default flags), dot-product identity 1.7e-15.

The older files `nest_probe1.jl`, `nest_probe2.jl` and `nest_probe3.jl` do the same renaming by hand. They are kept as a record.
The probes test only a loss on u_xx. The full Burgers loss needs u, u_x, u_t and u_xx. This requires several tangent kernels joined into one. Nobody did this.

## Finding (fixed in v0.9.0)

Before v0.9.0 STADE rejected a variable name that equals the shadow name of another variable, but it had no check for its numbered temporaries (`__cse_N`, `__icse_N`).
When tangent output was fed to STADE again, the two sets of temporaries had the same names. The generated code then ran and gave wrong values (u_xx was all zeros). STADE did not report an error.

v0.9.0 refuses every source variable that starts with `__`, and adds `stade_freeze_names` for output that goes back in. See `claude/plan-name-guarding.md` and `claude/manual-stade-dev.md`.

## Limits

- Route 1 needs jets derived by hand. Each new activation or equation needs new jet formulas.
- Route 2 needs one `stade_freeze_names` call between passes. The full Burgers loss is not tested on Route 2.
- No timing was measured. No comparison with JAX was made.
- No network was trained.
- Only one GPU (V100) was used.

## Files and commands

Run all commands from this folder. Julia 1.10 is required.

| File | Purpose |
|---|---|
| `burgers_pinn.jl` | PINN loss kernel with jets (Route 1) |
| `check_jets.jl [KERNEL]` | Jets against finite differences. An optional kernel file allows a sabotage test |
| `validate_stade.jl DIR KEEP_PUSH_POP FUSE_II_LOOPS [LO HI]` | Tangent, adjoint, HVP and dot-product oracles |
| `gen_and_report.jl`, `gpu_report.jl` | Generate the adjoint and print the GPU offload decisions |
| `gen_gpu_parity.jl DIR LO HI` | Write the V100 parity scripts (adjoint and HVP) |
| `net_u.jl`, `nest_helper.jl` | Route 2 with the freeze helper |
| `nest_probe1.jl`, `nest_probe2.jl`, `nest_probe3.jl` | Route 2 with hand-written renaming (record) |
| `results/PB1.json`, `PB2.json`, `PB3.json` | V100 parity results |
