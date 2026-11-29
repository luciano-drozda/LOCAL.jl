# GPU gate of conv_gather, adjoint programs: 7 convolution sources, gather off and on, against the CPU adjoint (small odd sizes) and against each other (and timed, larger sizes).
using CUDA, Random, Statistics, Printf
include(joinpath(KDIR, "STADE.jl"))
include(joinpath(KDIR, "sources.jl"))
rl(a, b) = maximum(abs.(a .- b) ./ max.(abs.(a), abs.(b), 1.0))
# original arguments of a source at a size: (names, values), and the name of the final output
function mkargs(name, sd, sz)
    r = Random.Xoshiro(sd); rn(n) = randn(r, n)
    if name == "cvk"
        n, c0, c, co = sz; return [:img => rn(c0 * n * n), :w1 => rn(9 * c * c0), :b1 => rn(c), :w2 => rn(9 * co * c), :b2 => rn(co), :a1 => zeros(c * n * n), :outp => zeros(co * n * n), :n => n, :c0 => c0, :c => c, :co => co], :outp
    elseif name == "cvs" || name == "cv7"
        n, c1, c2, co = sz; n2 = n ÷ 2; k = name == "cv7" ? 49 : 9
        return [:xa => rn(c1 * n2 * n2), :xb => rn(c2 * n * n), :w => rn(k * co * (c1 + c2)), :b => rn(co), :outp => zeros(co * n * n), :n => n, :n2 => n2, :c1 => c1, :c2 => c2, :co => co], :outp
    elseif name in ("cgw", "cgx")
        n, c0, c = sz; return [:img => rn(c0 * n * n), :w1 => rn(9 * c * c0), :b1 => rn(c), :a1 => zeros(c * n * n), :n => n, :c0 => c0, :c => c], :a1
    elseif name == "cg5"
        n, c0, c = sz; return [:img => rn(c0 * n * n), :w1 => rn(25 * c * c0), :b1 => rn(c), :a1 => zeros(c * n * n), :n => n, :c0 => c0, :c => c], :a1
    else
        n, c0, c = sz; nin = 2n + 1; return [:img => rn(c0 * nin * nin), :w1 => rn(9 * c * c0), :b1 => rn(c), :a1 => zeros(c * n * n), :n => n, :nin => nin, :c0 => c0, :c => c], :a1
    end
end
# the call dictionary of an adjoint: every array, its adjoint (zeros, or a random seed for the final output), every integer
function calldict(orig, outname, wrap)
    d = Dict{Symbol,Any}(); r = Random.Xoshiro(99)
    for (k, v) in orig
        if v isa Array
            d[k] = wrap(copy(v)); d[Symbol(k, "b")] = wrap(k == outname ? randn(r, length(v)) : zeros(length(v)))
        else
            d[k] = v
        end
    end
    return d
end
paramnames(e) = Symbol[a isa Expr ? a.args[1] : a for a in e.args[1].args[2:end]]
function build(name, gather)
    gen = STADE.stade_adjoint(Meta.parse(SRC[name]); keep_push_pop = false, fuse_ii_loops = true)
    be = STADE.cgen_backend_cuda()
    plan_init = STADE.stade_gpu(gen.initstacks, be)
    plan_gen = STADE.stade_gpu(gen.adjoint, be; conv_gather = gather, init_hosts = Dict{Symbol,Expr}(plan_init.host.args[1].args[1] => plan_init.host))
    plan_init = merge(plan_init, (host = STADE.cgen_shrink_stacks(plan_init.host, plan_gen.dead_stacks, plan_gen.compact_stacks),))
    m = Module(); Core.eval(m, :(using CUDA))
    for h in vcat(get(plan_init, :helpers, Expr[]), get(plan_gen, :helpers, Expr[])); Core.eval(m, h); end
    for k in plan_init.kernels; Core.eval(m, k); end
    Core.eval(m, plan_init.host)
    for k in plan_gen.kernels; Core.eval(m, k); end
    Core.eval(m, plan_gen.host)
    txt = join(string.(plan_gen.kernels), "\n")
    return (gen = gen, m = m, init = getfield(m, plan_init.host.args[1].args[1]), host = getfield(m, plan_gen.host.args[1].args[1]),
            initnames = paramnames(plan_init.host), gnames = paramnames(plan_gen.host), fresh = get(plan_gen, :fresh, Symbol[]), text = txt)
end
function rungpu(B, orig, outname)
    d = calldict(orig, outname, CuArray)
    for a in B.fresh; haskey(d, a) && fill!(d[a], 0.0); end
    st = Base.invokelatest(B.init, [d[k] for k in B.initnames]...); st = st isa Tuple ? st : (st,)
    nstack = length(B.gnames) - length(d)
    args = Any[d[k] for k in B.gnames[1:end-length(st)]]
    Base.invokelatest(B.host, args..., st...); CUDA.synchronize()
    return d, st
end
function runcpu(B, orig, outname)
    cpu = Module(); Core.eval(cpu, B.gen.initstacks); Core.eval(cpu, B.gen.adjoint)
    d = calldict(orig, outname, identity)
    for a in B.fresh; haskey(d, a) && fill!(d[a], 0.0); end
    initf = getfield(cpu, B.gen.initstacks.args[1].args[1]); adjf = getfield(cpu, B.gen.adjoint.args[1].args[1])
    inames = paramnames(B.gen.initstacks); gn = paramnames(B.gen.adjoint)
    st = Base.invokelatest(initf, [d[k] for k in inames]...); st = st isa Tuple ? st : (st,)
    Base.invokelatest(adjf, [d[k] for k in gn[1:end-length(st)]]..., st...)
    return d
end
function timeit(B, orig, outname; reps = 10, rounds = 5)
    d = calldict(orig, outname, CuArray)
    st = Base.invokelatest(B.init, [d[k] for k in B.initnames]...); st = st isa Tuple ? st : (st,)
    args = Any[d[k] for k in B.gnames[1:end-length(st)]]
    Base.invokelatest(B.host, args..., st...); CUDA.synchronize()
    ts = Float64[]
    for _ in 1:rounds
        t0 = time_ns(); for _ in 1:reps; Base.invokelatest(B.host, args..., st...); end; CUDA.synchronize(); push!(ts, (time_ns() - t0) / reps / 1e3)
    end
    return ts
end
const CASES = [
  ("cvk", [(11, 3, 5, 4), (33, 5, 20, 24)], (64, 3, 32, 32)),
  ("cvs", [(10, 5, 9, 4), (34, 20, 12, 24)], (64, 16, 16, 16)),
  ("cgw", [(9, 3, 5), (33, 20, 24)], (64, 32, 32)),
  ("cgx", [(9, 3, 5), (33, 20, 24)], (64, 32, 32)),
  ("cg5", [(9, 3, 5), (33, 17, 24)], (64, 16, 32)),
  ("cv7", [(10, 3, 5, 4), (34, 20, 12, 24)], (32, 16, 16, 32)),
  ("cgs", [(7, 3, 5), (31, 20, 24)], (32, 32, 32)),
]
function main()
    out = String[]
    println(stderr, "NODE: ", gethostname(), " ", CUDA.name(CUDA.device()))
    for (name, small, big) in CASES
        Boff = build(name, false); Bon = build(name, true)
        flags = "gather_text=$(occursin("unsafe_trunc", Bon.text)) off_has_table=$(occursin("unsafe_trunc", Boff.text)) twins=$(count(l -> occursin(r"^function cuda_kernel_\w+_t!", l), split(Bon.text, "\n")))"
        for (tag, sz) in vcat([("parity", s) for s in small], [("big", big)])
            orig, outn = mkargs(name, 17, sz)
            garr = [k for (k, v) in orig if v isa Array]
            dof, _ = rungpu(Boff, orig, outn); don, _ = rungpu(Bon, orig, outn)
            names = vcat([Symbol(k, "b") for k in garr], [outn])
            eoo = maximum(rl(Array(don[k]), Array(dof[k])) for k in names)
            nz = sum(count(!=(0.0), Array(don[Symbol(k, "b")])) for k in garr)
            ecpu_off = NaN; ecpu_on = NaN
            if tag == "parity"
                dc = runcpu(Boff, orig, outn)
                ecpu_off = maximum(rl(Array(dof[k]), dc[k]) for k in names); ecpu_on = maximum(rl(Array(don[k]), dc[k]) for k in names)
            end
            toff = Float64[]; ton = Float64[]
            if tag == "big"
                for _ in 1:3
                    append!(toff, timeit(Boff, orig, outn)); append!(ton, timeit(Bon, orig, outn))
                end
            end
            f(x) = isnan(x) ? "null" : string(x)
            push!(out, "{\"case\":\"$name\",\"set\":\"$tag\",\"size\":\"$(join(sz, 'x'))\",\"flags\":\"$flags\",\"err_off_cpu\":$(f(ecpu_off)),\"err_on_cpu\":$(f(ecpu_on)),\"err_on_off\":$eoo,\"nonzero\":$nz,\"t_off_us\":$(isempty(toff) ? "null" : median(toff)),\"t_on_us\":$(isempty(ton) ? "null" : median(ton))}")
            println(stderr, last(out))
        end
    end
    println("[" * join(out, ",") * "]")
end
main()
