# Check C1 of PLAN_checkpoint_memory.md: the checkpointed adjoint of burgers2d_multi gives the same bits as the adjoint without checkpoints.
# The same for burgers2d_multi_inline, whose gradient must also agree with that of burgers2d_multi (relative 1e-13).
#   julia test_checkpoint_bits.jl
haskey(ENV, "STADE_SRC") || error("set STADE_SRC to the path of STADE.jl/src/STADE.jl")
include(joinpath(@__DIR__, "check_kernel.jl"))
using Random, Logging

function run_adjoint(r, ints, vals, seed)
    fi = Core.eval(Main, r.initstacks); fb = Core.eval(Main, r.adjoint)
    names(e) = Symbol[a for a in e.args[1].args[2:end]]
    a = Dict{Symbol,Any}(k => copy(v) for (k, v) in vals); merge!(a, ints)
    st = Base.invokelatest(fi, [a[n] for n in names(r.initstacks)]...)
    st = st isa Tuple ? collect(st) : Any[st]
    g = Dict{Symbol,Any}(Symbol(k, :b) => copy(v) for (k, v) in seed)
    pos = 0
    args = Any[haskey(a, n) ? a[n] : haskey(g, n) ? g[n] : (pos += 1; st[pos]) for n in names(r.adjoint)]
    Base.invokelatest(fb, args...)
    return g
end

function one(name)
    path = bench_kernel_path(name)
    primal = Meta.parse(STADE.io_read_corpus_entry(path) |> string)
    args = Dict(bench_inputs(name, "gate"))
    vals = Dict(k => v for (k, v) in args if v isa AbstractArray)
    ints = Dict{Symbol,Any}(k => v for (k, v) in args if !(v isa AbstractArray))
    rng = MersenneTwister(7)
    seed = Dict(k => (k in (:un, :vn) ? zeros(length(v)) : randn(rng, length(v))) for (k, v) in vals)
    plain = STADE.stade_adjoint(primal; keep_push_pop = false)
    ref = run_adjoint(plain, ints, vals, seed)
    all(maximum(abs, ref[k]) > 0 for k in (:ub, :vb)) || error("the reference gradient is zero")
    bad = 0
    for ck in (1, 3, 5, 24, 30)
        r = with_logger(() -> STADE.stade_adjoint(primal; keep_push_pop = false, checkpoint = true), NullLogger())
        g = run_adjoint(r, merge(ints, Dict{Symbol,Any}(:ck => ck)), vals, seed)
        same = all(g[k] == ref[k] for k in keys(ref))
        same || (bad += 1)
        println(same ? "PASS" : "FAIL", " C1 ", name, " ck=", ck, same ? "" : " differs by $(maximum(maximum(abs.(g[k] .- ref[k])) for k in keys(ref)))")
    end
    return bad, ref
end

function main()
    b1, g1 = one("burgers2d_multi")
    b2, g2 = one("burgers2d_multi_inline")
    err = maximum(maximum(abs.(g1[k] .- g2[k])) / maximum(abs, g1[k]) for k in (:ub, :vb))
    println(err <= 1e-13 ? "PASS" : "FAIL", " C1 the two forms give the same gradient: relative difference ", err)
    exit(b1 + b2 == 0 && err <= 1e-13 ? 0 : 1)
end
main()
