# validate_stack_sizing.jl
#
# keep_push_pop = false sizes and indexes every stack before the kernel runs. Two errors are possible there: a size or an index takes a value that is not
# the one the kernel has (BoundsError, or a wrong gradient with no error), and the sizing function reads a scalar that it did not rebuild (UndefVarError).
#   - units: each kernel is either right in every mode (adjoint and split against differences of the primal, HVP against differences of the tangent), or
#     keep_push_pop = false refuses it and names the scalar.
#   - estimate: the sizing function of a kernel with a nested ragged loop runs. Only that function is called: the gradient of this nest has an open
#     defect (random-defects/two_retired_bounds_nested.jl).
#   - SABOTAGE: each rule of the sizing analysis, removed.
#   julia validate_stack_sizing.jl
include(joinpath(@__DIR__, "sabotage_run.jl"))
include(joinpath(@__DIR__, "validate_accum_alias.jl"))      # aa_check, aa_source; loads STADE

# label => (argument list, body, the scalar that the refusal names, or nothing for a kernel that must work)
ss_kernels() = [
    # a loop variable and a scalar with one name
    "a scalar bound `i` beside a loop `i`" => ("a, y, z, n", "for t = 1:2\n for i = 1:n\n y[i] = sin(y[i]) * a[i]\n end\n i = t + 1\n for j = 1:i\n z[j] = sin(z[j]) * a[j]\n end\n end", nothing),
    "a triangle, and `i` is also a scalar" => ("a, y, z, n", "for t = 1:2\n for i = 1:n\n for j = 1:i\n a[i] = a[i] * y[j]\n end\n end\n for k = 1:n\n i = k\n z[k] = a[i] * a[i]\n end\n end", :i),
    "a triangle, and `i` is set once before it" => ("a, y, z, n", "i = 1\n for i = 1:n\n for j = 1:i\n a[i] = a[i] * y[j]\n end\n end\n z[1] = a[i]", :i),
    "a triangle" => ("a, y, n", "for i = 1:n\n for j = 1:i\n a[i] = a[i] * y[j]\n end\n end", :i),
    # a scalar that the sizing function cannot rebuild
    "half a scalar, unused by any size" => ("a, b, y, z, idx, n", "for i = 1:n\n u = y[i]\n u = sin(u)\n z[i] = u * a[i]\n end\n for i = 1:n\n q = idx[i]\n for j = 1:q\n z[i] = z[i] + b[j]\n end\n end", nothing),
    "a chain from an array read, beside a ragged loop" => ("a, b, y, z, n", "for i = 1:n\n u = y[i]\n v = sin(u)\n w = v * v\n z[i] = w * a[i]\n end\n for i = 1:n\n q = div(n, 2)\n for j = 1:q\n z[i] = sin(z[i]) * b[j]\n end\n end", nothing),
    "a bound read once from an array never written" => ("b, z, idx, n", "c = idx[1]\n for i = 1:n\n for j = 1:c\n z[i] = sin(z[i]) * b[j]\n end\n end", nothing),
    "a name from an array, then from the arguments" => ("b, z, idx, n", "for i = 1:n\n q = idx[i]\n z[q] = sin(z[q]) * b[i]\n end\n for i = 1:n\n q = div(n, 2)\n for j = 1:q\n z[i] = sin(z[i]) * b[j]\n end\n end", nothing),
    "a bound built in two steps from an array" => ("b, z, idx, n", "for i = 1:n\n q = 0\n q = q + idx[i]\n for j = 1:q\n z[i] = sin(z[i]) * b[j]\n end\n end", :q),
    "a bound clipped after an array read" => ("b, z, idx, n", "for i = 1:n\n q = idx[i]\n q = min(q, n)\n for j = 1:q\n z[i] = sin(z[i]) * b[j]\n end\n end", :q),
    "a bound set in a nested loop" => ("b, z, n", "for i = 1:n\n q = 1\n for k = 1:n\n q = k\n end\n for j = 1:q\n z[i] = sin(z[i]) * b[j]\n end\n end", :q),
    "a bound set under a condition on a written array" => ("b, z, idx, n", "idx[1] = idx[1] + 5\n for i = 1:n\n q = 1\n if idx[1] > 4\n q = 3\n end\n for j = 1:q\n z[i] = sin(z[i]) * b[j]\n end\n end", :q),
]

ss_estimate() = ("b, y, z, n", "for t = 1:2\n for i = 1:n\n u = y[i]\n u = sin(u)\n z[i] = u * z[i]\n w = mod(i, 3) + 1\n for k = 1:w\n q = mod(k, 2) + 1\n for j = 1:q\n z[j] = sin(z[j]) * b[k]\n end\n end\n end\n end")

# the sizing function returns its stacks
function ss_estimate_runs()
    (args, body) = ss_estimate()
    out = STADE.stade_adjoint(Base.remove_linenums!(Meta.parse(aa_source(args, body))); keep_push_pop = false)
    init = Core.eval(Module(), out.initstacks)
    inputs = Any[a === :n ? 4 : zeros(4) for a in out.initstacks.args[1].args[2:end]]
    Base.invokelatest(init, inputs...)
    return true
end

# the failures of one kernel, one text each
function ss_check(args::String, body::String, named)
    bad = Base.invokelatest(aa_check, args, body)
    expr = Base.remove_linenums!(Meta.parse(aa_source(args, body)))
    for (mode, generate) in (("adjoint", STADE.stade_adjoint), ("hvp", STADE.stade_hvp))
        message = try generate(expr; keep_push_pop = false); "" catch e; sprint(showerror, e) end
        if named === nothing
            isempty(message) || push!(bad, "$mode refused: $(first(message, 120))")
        else
            occursin("cannot size the stacks", message) && occursin("`$named`", message) || push!(bad, "$mode not refused by name")
        end
    end
    return bad
end

function validate_stack_sizing(; phases = (:units, :sabotage))
    bad = 0
    check(ok, msg) = (println(rpad(ok ? "ok" : "FAIL", 6), msg); ok || (bad += 1))
    if :units in phases
        println("-- units")
        for (label, (args, body, named)) in ss_kernels()
            wrong = try Base.invokelatest(ss_check, args, body, named) catch e; e isa InterruptException && rethrow(); [first(split(sprint(showerror, e), '\n'))] end
            check(isempty(wrong), label * (named === nothing ? "" : " (refused)") * (isempty(wrong) ? "" : ": " * join(wrong, ", ")))
        end
        runs = try Base.invokelatest(ss_estimate_runs) catch e; e isa InterruptException && rethrow(); sprint(showerror, e) end
        check(runs === true, "the estimate of a nested ragged loop runs" * (runs === true ? "" : ": " * first(runs, 120)))
    end
    if :sabotage in phases
        println("-- sabotage")
        src = read(get(ENV, "STADE_SRC", joinpath(@__DIR__, "..", "src", "STADE.jl")), String)
        cases = [("a saved value takes the place of a loop position", "step = agen_substitute_vars(f.step, subst))) for f in inner_ctx])",
                  "step = agen_substitute_vars(f.step, subst))) for f in inner_ctx])\n        local_position = agen_substitute_vars(local_position, subst)", "a scalar bound `i` beside a loop `i`"),
                 ("a bound that reads the variable of a loop around is accepted", "union(intersect(reads, unknown), intersect(reads, loopvars))", "intersect(reads, unknown)", "a triangle, and `i` is set once before it"),
                 ("every scalar assignment is replayed", "agen_replayed(layout, body, idx) = !((objectid(body), idx) in layout.skip)", "agen_replayed(layout, body, idx) = true", "half a scalar, unused by any size"),
                 ("the estimate pass reads what it did not rebuild", "return (vcat(decls, agen_drop_undefined_reads(body, defined)), total_of)", "return (vcat(decls, body), total_of)", "estimate"),
                 ("a nested loop of a block counts as replayed", "union!(unknown, in_block || !isempty(lost) ? assigned : exit)", "union!(unknown, exit)", "a bound set in a nested loop"),
                 ("a condition on a written array is trusted", "blind = !isempty(lost) || !isempty(intersect(reads, ctx.written))", "blind = !isempty(lost)", "a bound set under a condition on a written array"),
                 ("a scalar read once from an array has no value", "derived ? delete!(unknown, stmt.lhs) : push!(unknown, stmt.lhs)", "push!(unknown, stmt.lhs)", "a bound read once from an array never written")]
        mktempdir() do tmp
            for (label, old, new, target) in cases       # target: the one kernel that must see the edit
                n = length(findall(old, src))
                n == 1 || (check(false, "sabotage \"$label\": anchor found $n times"); continue)
                get(ENV, "SAB_ANCHORS_ONLY", "") == "1" && (check(true, "anchor \"$label\": found once"); continue)
                path = joinpath(tmp, "STADE_sab.jl")
                write(path, replace(src, old => new; count = 1))
                script = """
                    include($(repr(path)))
                    include($(repr(@__FILE__)))
                    target = $(repr(target))
                    for (label, (args, body, named)) in ss_kernels()
                        label == target || continue
                        wrong = try Base.invokelatest(ss_check, args, body, named) catch e; [sprint(showerror, e)] end
                        isempty(wrong) || println("FAIL  ", label)
                    end
                    if target == "estimate"
                        try Base.invokelatest(ss_estimate_runs) catch e; println("FAIL  estimate") end
                    end
                    println("RESULT 0")
                """
                check(startswith(sab_read(script), "RESULT 1"), "sabotage \"$label\": `$target` fails")
            end
        end
    end
    println(bad == 0 ? "all stack sizing checks passed" : "*** $bad stack sizing check(s) failed ***")
    return bad
end

if abspath(PROGRAM_FILE) == @__FILE__
    validate_stack_sizing() == 0 || exit(1)
end
