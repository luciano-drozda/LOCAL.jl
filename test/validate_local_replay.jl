isdefined(Main, :STADE) || include(joinpath(@__DIR__, "..", "src", "STADE.jl"))
using Random

# a plan value as one line
lr_render(v) = v isa Expr && v.head == :block ? "head{" * join(string.(v.args), "; ") * "}" : v isa Expr && v.head == :cross ? "cross(" * string(v.args[1]) * ")" : string(v)

function lr_source(name)
    return STADE.io_read_corpus_entry(joinpath(@__DIR__, "val-corpus", name * ".jl"))
end

# Every float array after one call, primal and shadows (and their tangents for an HVP). `ck === nothing` is the plain adjoint.
function lr_call(src, kernel, mode::Symbol, ints::Dict, ck; kpp::Bool, fuse::Bool)
    kw = ck === nothing ? (; keep_push_pop = kpp, fuse_ii_loops = fuse) : (; keep_push_pop = false, checkpoint = true)
    out = redirect_stderr(devnull) do
        mode == :adjoint ? STADE.stade_adjoint(src; kw...) : STADE.stade_hvp(src; kw...)
    end
    Random.seed!(7)
    draw() = Dict{Symbol,Any}(a => 0.6 .* STADE.val_randn(16) for a in kernel.sig.args if kernel.sig.kinds[a] == :array_float)
    vals, seed, dvals, dseed = draw(), draw(), draw(), draw()
    fn = STADE.val_compile(mode == :adjoint ? out.adjoint : out.hvp)
    init = STADE.val_compile(out.initstacks)
    extra = Any[n === :ck ? ck : haskey(ints, n) ? ints[n] : deepcopy(vals[n]) for n in out.initstacks.args[1].args[2:end]]
    stacks = STADE.val_init_stacks(init, extra)
    args = mode == :adjoint ? STADE.val_adjoint_call_args(kernel.sig, ints, vals, seed, ()) : STADE.val_hvp_call_args(kernel.sig, ints, vals, seed, dvals, dseed, ())
    # the checkpointed code takes the segment length after the kernel's own arguments, ahead of the tangents
    ck === nothing || insert!(args, 1 + sum(kernel.sig.kinds[a] == :scalar_int ? 1 : 2 for a in kernel.sig.args), ck)
    append!(args, stacks)
    Base.invokelatest(fn, args...)
    res = Vector{Float64}[]
    pos = 1
    for a in kernel.sig.args
        if kernel.sig.kinds[a] == :scalar_int
            pos += 1
        else
            push!(res, copy(args[pos]), copy(args[pos+1])); pos += 2
        end
    end
    ck === nothing || (pos += 1)
    if mode == :hvp
        for a in kernel.sig.args
            kernel.sig.kinds[a] == :array_float || continue
            push!(res, copy(args[pos]), copy(args[pos+1])); pos += 2
        end
    end
    return res
end

# The first difference from the keep_push_pop = true result over the draws, or "" when every call agrees
function lr_state(name::String; checkpoint::Bool = false)
    src = lr_source(name)
    kernel = STADE.parse_kernel(src)
    draws = [Dict(:n => 5, :nt => 3), Dict(:n => 1, :nt => 2), Dict(:n => 6, :nt => 1), Dict(:n => 0, :nt => 2), Dict(:n => 4, :nt => 0)]
    modes = checkpoint ? [(ck = c, fuse = false) for c in (1, 2, 8)] : [(ck = nothing, fuse = f) for f in (false, true)]
    checkpoint && push!(draws, Dict(:n => 3, :nt => 11))
    for mode in (:adjoint, :hvp), m in modes, ints in draws
        try
            want = lr_call(src, kernel, mode, ints, nothing; kpp = true, fuse = m.fuse)
            got = lr_call(src, kernel, mode, ints, m.ck; kpp = false, fuse = m.fuse)
            scale = max(1.0, maximum(maximum(abs, a; init = 0.0) for a in want))
            d = maximum(maximum(abs, a .- b; init = 0.0) for (a, b) in zip(want, got))
            d <= 1e-11 * scale || return "$mode n=$(ints[:n]) nt=$(ints[:nt]) ck=$(m.ck) fuse=$(m.fuse): differs by $d"
        catch e
            return "$mode ck=$(m.ck) fuse=$(m.fuse): " * first(sprint(showerror, e), 120)
        end
    end
    return ""
end

"""
    validate_local_replay()

Regression gate for the replayed loop-local scalars of `keep_push_pop = false` (`agen_remat_head_defs`). No GPU needed.

A float scalar written once in a loop body and read only after that write keeps no saved value: the head of the reverse iteration
replays its definition. That is right only when the replay gives the value the forward iteration had.

  1. PLAN: what each `local_*` kernel replays.
  2. EFFECT: the replayed scalars have no stack left, and `keep_push_pop = true` keeps them.
  3. STATE: every array and shadow, adjoint and HVP, plain and checkpointed, equals what `keep_push_pop = true` leaves.
  4. SABOTAGE: in a fresh process each condition is removed, and the kernel written for it must then differ.
"""
function validate_local_replay()
    bad = 0
    check(ok, msg) = (println(rpad(ok ? "ok" : "FAIL", 6), msg); ok || (bad += 1))

    # 1. PLAN
    expected = Dict(
        "local_chain" => ["cross(p)", "cross(p)", "cross(uc)", "cross(uc)", "head{uc = u[i]; p = max(uc, 0.0)}", "head{uc = w[i]; p = max(uc, 0.0)}"],
        "local_deps" => ["cross(b)", "head{d = u[i] + u[(n + 1) - i]; b = d + 1.0}"],
        "local_iffirst" => ["cross(a)", "cross(a)", "head{a = u[i]}", "head{a = x[i]}"],
        "local_carry" => ["cross(a)", "head{a = u[i]}"],
        # refused: the loop writes the source; a later write of the source is not saved; the needed scalar is written twice, or carried
        "local_depwritten" => String[], "local_linonly" => String[], "local_reuse" => String[], "local_before" => String[], "local_twice" => String[],
    )
    for (name, want) in sort(collect(expected))
        kernel = STADE.norm_insert_dead_entry_resets(STADE.parse_kernel(lr_source(name)))
        am = STADE.act_analyze(kernel)
        (_, sites) = STADE.stade_site_level_tbr_check(kernel)
        got = sort([lr_render(v) for v in values(STADE.agen_remat_plan(kernel, am, sites))])
        check(got == want, "plan $name: " * (got == want ? "$(length(got)) entries as expected" : "got $got, want $want"))
    end

    # 2. EFFECT
    src = lr_source("local_chain")
    for (mode, gen) in ((:adjoint, STADE.stade_adjoint), (:hvp, STADE.stade_hvp))
        off = string(getproperty(gen(src; keep_push_pop = false), mode))
        check(!occursin("uc_stack[", off) && !occursin("p_stack[", off), "local_chain $mode: no save of uc or p")
        on = string(getproperty(gen(src; keep_push_pop = true), mode))
        check(occursin("uc_stack", on) && occursin("p_stack", on), "local_chain $mode, keep_push_pop = true: uc and p are still saved")
        ck = redirect_stderr(devnull) do
            string(getproperty(gen(src; keep_push_pop = false, checkpoint = true), mode))
        end
        check(occursin("u_ck_stack", ck) && !occursin("uc_ck_stack", ck) && !occursin("uc_stack[", ck), "local_chain $mode, checkpoint: uc is neither saved nor segment state")
    end

    # 3. STATE
    for name in sort(collect(keys(expected)))
        msg = lr_state(name)
        check(isempty(msg), "state $name" * (isempty(msg) ? "" : ": " * msg))
    end
    for name in ["local_carry", "local_chain", "local_deps", "local_linonly", "local_twice"]
        msg = lr_state(name; checkpoint = true)
        check(isempty(msg), "state $name, checkpoint" * (isempty(msg) ? "" : ": " * msg))
    end

    # 4. SABOTAGE
    stade_src = read(joinpath(@__DIR__, "..", "src", "STADE.jl"), String)
    self = @__FILE__
    function sabotaged(old, new, name, checkpoint)
        count(old, stade_src) == 1 || return "patch text not found exactly once"
        tmp = tempname() * ".jl"
        write(tmp, replace(stade_src, old => new))
        script = "include($(repr(tmp))); include($(repr(self))); println(\"RESULT [\", lr_state($(repr(name)); checkpoint = $checkpoint), \"]\")"
        out = try read(`$(Base.julia_cmd()) --startup-file=no -e $script`, String) catch; "" end
        rm(tmp; force = true)
        m = match(r"RESULT \[(.*)\]", out)
        m === nothing && return "no result"
        return isempty(m.captures[1]) ? "not caught" : "caught"
    end
    sab = [
        ("a loop inside a branch gets no head", "if stmt.kind == :if\n                for arm in (stmt.then, stmt.els)", "if false\n                for arm in (stmt.then, stmt.els)", "local_iffirst", false),
        ("a load from an array the loop writes is replayed", "d_chain[end] in wchain && return false", "", "local_depwritten", false),
        ("a later write that is not saved is ignored", "get(env.sites, wkey, false) === true || return false", "", "local_linonly", false),
        ("a scalar written twice is replayed", "count(x -> v in agen_stmt_assigned(x), body) == 1 || continue", "", "local_reuse", false),
        ("any scalar is taken as available", "return !(e in env.assigned_syms) && get(env.kinds, e, :none) in (:scalar_int, :scalar_float)", "return true", "local_before", false),
        ("the definitions needed first are left out", "append!(defs, heads[n])", "", "local_deps", false),
        ("the definitions are replayed out of body order", "for i in sort!(collect(keys(defs)))", "for i in sort!(collect(keys(defs)); rev = true)", "local_chain", false),
        ("a checkpoint drops a scalar that carries a value", "v in defined if !(v in bad) && !agen_fp_uses", "v in defined if !agen_fp_uses", "local_carry", true),
        ("a checkpoint drops a scalar whose old value is saved", "!(v in bad) && !agen_fp_uses(rawtext, Symbol(v, \"_stack\"))", "!(v in bad)", "local_twice", true),
    ]
    for (what, old, new, name, checkpoint) in sab
        r = sabotaged(old, new, name, checkpoint)
        check(r == "caught", "sabotage \"$what\": $name $r")
    end
    println("\n", bad == 0 ? "all local replay checks passed" : "*** $bad local replay check(s) failed ***")
    return bad
end

if abspath(PROGRAM_FILE) == @__FILE__
    exit(validate_local_replay() == 0 ? 0 : 1)
end
