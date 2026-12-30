# validate_accum_alias.jl
#
# An accumulation that reads the array it adds to, at an index that can equal the target: `a[i] = a[i] + a[1] * b[i]`. Its reverse hands the adjoint of
# a[i] to each read in turn. When one of them is a[i], its update changes what the next one gets, unless the adjoint is saved first.
#   - units: adjoint and split against central differences of the primal; HVP against central differences of the tangent. The usual HVP check compares
#     with the adjoint, so it cannot see an error that the adjoint has.
#   - SABOTAGE: the adjoint is not saved.
#   julia validate_accum_alias.jl
include(joinpath(@__DIR__, "sabotage_run.jl"))
isdefined(Main, :STADE) || include(joinpath(@__DIR__, "..", "src", "STADE.jl"))
using Random

# label => (argument list, body); a tuple of three strings would read as a sabotage case in validate_sabotage_anchors.jl. Every kernel has two or more terms that take the adjoint of the target, one of them a read of the target array
aa_kernels() = [
    "fixed element times an array" => ("a, b, n", "for i = 1:n\n a[i] = a[i] + a[1] * b[i]\n end"),
    "fixed element and a scalar" => ("a, c, n", "for i = 1:n\n a[i] = a[i] + sin(a[1]) * c\n end"),
    "last element, subtracted" => ("a, b, n", "for i = 1:n\n a[i] = a[i] - a[n] * b[i]\n end"),
    "the read element twice" => ("a, n", "for i = 1:n\n a[i] = a[i] + a[1] * a[1]\n end"),
    "sum into one element" => ("y, b, n", "for i = 1:n\n y[1] = y[1] + y[i] * b[i]\n end"),
    "gathered read" => ("a, c, idx, n", "for i = 1:n\n j = idx[i]\n a[i] = a[i] + sin(a[j]) * c\n end"),
    "scatter that reads its target" => ("a, b, perm, n", "for i = 1:n\n j = perm[i]\n a[j] = a[j] + a[i] * b[i]\n end"),
    "inside a time loop, with a local" => ("a, b, n", "for t = 1:2\n for i = 1:n\n u = sin(b[i])\n a[i] = a[i] + a[1] * u\n end\n end"),
    "triangular" => ("a, c, n", "for i = 1:n\n for j = 1:i\n a[i] = a[i] + sin(a[j]) * c\n end\n end"),
    "an index with a literal that can still be i" => ("a, b, n", "for i = 1:n\n a[i] = a[i] + a[div(n, 2) + 1] * b[i]\n end"),
]

# two terms read the target array, at indices that are never i: no copy of the adjoint
aa_apart() = [
    "neighbours" => ("a, c, n", "for i = 2:n - 1\n a[i] = a[i] + a[i - 1] * c + sin(a[1 + i])\n end"),
    "two literals" => ("y, b, n", "for i = 1:n\n y[1] = y[1] + y[2] * b[i]\n end"),
]

aa_source(args, body) = "function aa($args)\n $body\n return nothing\nend"

# keep_push_pop = false refuses a kernel whose stacks it cannot size (the triangular one, and each one with a `while`)
aa_refused(e) = any(p -> occursin(p, sprint(showerror, e)), ("cannot size", "closed-form size"))

# the failures of one kernel, one text each
function aa_check(args::String, body::String)
    expr = Base.remove_linenums!(Meta.parse(aa_source(args, body)))
    kernel = STADE.parse_kernel(expr)
    mod = Module(:AccumAlias)
    rng = Random.Xoshiro(11); n = 4
    ints = Dict{Symbol,Any}(:n => n); values = Dict{Symbol,Any}()
    for a in kernel.sig.args
        a in (:a, :b, :y, :z) && (values[a] = 0.9 .* (2 .* rand(rng, n) .- 1))
        a === :c && (values[a] = 0.8)
        a === :idx && (values[a] = [3, 1, 3, 2])
        a === :perm && (values[a] = [2, 3, 1, 4])
    end
    observed = Core.eval(mod, STADE.val_primal_observing_expr(kernel, expr))
    x0 = STADE.val_flatten(kernel, values)
    primal(x) = STADE.val_call_primal_observed(observed, kernel, ints, STADE.val_unflatten(kernel, ints, values, x))
    y0 = primal(x0)
    w = STADE.val_randn(rng, length(y0)); v = STADE.val_randn(rng, length(x0))
    h = 1e-6
    unit(i) = (e = zeros(length(x0)); e[i] = 1.0; e)
    gradient = [sum(w .* (primal(x0 .+ h .* unit(i)) .- primal(x0 .- h .* unit(i)))) / (2h) for i in eachindex(x0)]
    tangent = Core.eval(mod, STADE.stade_tangent(expr))
    jv(x, d) = STADE.val_call_tangent(tangent, kernel, ints, STADE.val_unflatten(kernel, ints, values, x), STADE.val_unflatten(kernel, ints, values, copy(d)))
    hv = [sum(w .* (jv(x0 .+ h .* v, unit(i)) .- jv(x0 .- h .* v, unit(i)))) / (2h) for i in eachindex(x0)]
    near(a, b, tol) = length(a) == length(b) && all(abs.(a .- b) .<= tol .* (1 .+ abs.(b)))
    bad = String[]
    stacks_of(init, names, vals) = STADE.val_init_stacks(init, Any[haskey(ints, k) ? ints[k] : deepcopy(vals[k]) for k in names])
    stack_names(initstacks) = Symbol[a for a in initstacks.args[1].args[2:end]]
    fresh() = (STADE.val_unflatten(kernel, ints, values, x0), STADE.val_unflatten(kernel, ints, values, copy(w)))
    function gradient_of(call, ret)
        sig = kernel.sig
        g = Dict{Symbol,Any}(); pos = 1
        for a in sig.args
            k = sig.kinds[a]
            k == :array_float && (g[a] = call[pos + 1])
            k == :scalar_float && (g[a] = ret isa Tuple ? ret[findfirst(==(a), [s for s in sig.args if sig.kinds[s] == :scalar_float])] : ret)
            pos += k in (:array_float, :scalar_float) ? 2 : 1
        end
        return STADE.val_flatten(kernel, g)
    end
    for kpp in (true, false), fuse in (false, true)
        out = try STADE.stade_adjoint(expr; keep_push_pop = kpp, fuse_ii_loops = fuse) catch e; aa_refused(e) || rethrow(); continue end
        fn = Core.eval(mod, out.adjoint); init = Core.eval(mod, out.initstacks)
        vals, seed = fresh()
        call = STADE.val_adjoint_call_args(kernel.sig, ints, vals, seed, stacks_of(init, stack_names(out.initstacks), vals))
        ret = Base.invokelatest(fn, call...)
        near(gradient_of(call, ret), gradient, 1e-5) || push!(bad, "adjoint kpp=$kpp fuse=$fuse")
        hout = STADE.stade_hvp(expr; keep_push_pop = kpp, fuse_ii_loops = fuse)
        hfn = Core.eval(mod, hout.hvp); hinit = Core.eval(mod, hout.initstacks)
        vals, seed = fresh()
        got = STADE.val_call_hv(hfn, hinit, kernel, ints, vals, seed, STADE.val_unflatten(kernel, ints, values, copy(v)), STADE.val_zeros_like(kernel, values);
                                stack_arg_names = stack_names(hout.initstacks))
        near(got, hv, 1e-4) || push!(bad, "hvp kpp=$kpp fuse=$fuse")
    end
    # the split adjoint refuses a kernel whose stacks it cannot size (the triangular one), as keep_push_pop = false does
    split_out = try STADE.stade_adjoint_split(expr) catch e; aa_refused(e) || rethrow(); nothing end
    if split_out !== nothing
        init = Core.eval(mod, split_out.initstacks); fwd = Core.eval(mod, split_out.forward); bwd = Core.eval(mod, split_out.backward)
        carry = split_out.carry_init === nothing ? () : Base.invokelatest(Core.eval(mod, split_out.carry_init))
        vals, seed = fresh()
        call = STADE.val_adjoint_call_args(kernel.sig, ints, vals, seed, stacks_of(init, stack_names(split_out.initstacks), vals))
        Base.invokelatest(fwd, call..., carry...)
        ret = Base.invokelatest(bwd, call..., carry...)
        near(gradient_of(call, ret), gradient, 1e-5) || push!(bad, "split")
    end
    return bad
end

function validate_accum_alias(; phases = (:units, :sabotage))
    bad = 0
    check(ok, msg) = (println(rpad(ok ? "ok" : "FAIL", 6), msg); ok || (bad += 1))
    if :units in phases
        println("-- units")
        for (label, (args, body)) in aa_kernels()
            wrong = try Base.invokelatest(aa_check, args, body) catch e; e isa InterruptException && rethrow(); [first(split(sprint(showerror, e), '\n'))] end
            check(isempty(wrong), label * (isempty(wrong) ? "" : ": " * join(wrong, ", ")))
        end
        # no copy where none can be needed: one term, or indices that differ by a literal
        for (label, (args, body)) in vcat(["one term" => ("a, b, n", "for i = 1:n\n a[i] = a[i] + sin(a[1])\n end")], aa_apart())
            wrong = Base.invokelatest(aa_check, args, body)
            adjoint = STADE.stade_adjoint(Base.remove_linenums!(Meta.parse(aa_source(args, body)))).adjoint
            check(isempty(wrong) && !occursin("__seedb_", string(adjoint)), label * ": no copy of the adjoint" * (isempty(wrong) ? "" : ", wrong: " * join(wrong, ", ")))
        end
    end
    if :sabotage in phases
        println("-- sabotage")
        src = read(get(ENV, "STADE_SRC", joinpath(@__DIR__, "..", "src", "STADE.jl")), String)
        cases = [("the incoming adjoint is not saved", "if agen_accum_may_alias(stmt, var)", "if false"),
                 ("indices are compared by their literal alone", "xbase == ybase && xoff != yoff && return true", "xoff != yoff && return true")]
        mktempdir() do tmp
            for (label, old, new) in cases
                n = length(findall(old, src))
                n == 1 || (check(false, "sabotage \"$label\": anchor found $n times"); continue)
                get(ENV, "SAB_ANCHORS_ONLY", "") == "1" && (check(true, "anchor \"$label\": found once"); continue)
                path = joinpath(tmp, "STADE_sab.jl")
                write(path, replace(src, old => new; count = 1))
                script = """
                    include($(repr(path)))
                    include($(repr(@__FILE__)))
                    for (label, (args, body)) in aa_kernels()
                        isempty(Base.invokelatest(aa_check, args, body)) || println("FAIL  ", label)
                    end
                    println("RESULT 0")
                """
                check(startswith(sab_read(script), "RESULT 1"), "sabotage \"$label\": a kernel fails")
            end
        end
    end
    println(bad == 0 ? "all accumulation alias checks passed" : "*** $bad accumulation alias check(s) failed ***")
    return bad
end

if abspath(PROGRAM_FILE) == @__FILE__
    validate_accum_alias() == 0 || exit(1)
end
