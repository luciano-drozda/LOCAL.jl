# GPU gate of conv_gather: forward plans of 7 convolution sources, gather off and on, against the CPU and against each other, with the time of both.
using CUDA, Random, Statistics, Printf
include(joinpath(KDIR, "STADE.jl"))
include(joinpath(KDIR, "sources.jl"))
rl(a, b) = maximum(abs.(a .- b) ./ max.(abs.(a), abs.(b), 1.0))
function mkargs(name, sd, sz)
    r = Random.Xoshiro(sd); rn(n) = randn(r, n)
    if name == "cvk"
        n, c0, c, co = sz; return Any[rn(c0 * n * n), rn(9 * c * c0), rn(c), rn(9 * co * c), rn(co), zeros(c * n * n), zeros(co * n * n), n, c0, c, co], [6, 7]
    elseif name == "cvs"
        n, c1, c2, co = sz; n2 = n ÷ 2; return Any[rn(c1 * n2 * n2), rn(c2 * n * n), rn(9 * co * (c1 + c2)), rn(co), zeros(co * n * n), n, n2, c1, c2, co], [5]
    elseif name == "cv7"
        n, c1, c2, co = sz; n2 = n ÷ 2; return Any[rn(c1 * n2 * n2), rn(c2 * n * n), rn(49 * co * (c1 + c2)), rn(co), zeros(co * n * n), n, n2, c1, c2, co], [5]
    elseif name in ("cgw", "cgx")
        n, c0, c = sz; return Any[rn(c0 * n * n), rn(9 * c * c0), rn(c), zeros(c * n * n), n, c0, c], [4]
    elseif name == "cg5"
        n, c0, c = sz; return Any[rn(c0 * n * n), rn(25 * c * c0), rn(c), zeros(c * n * n), n, c0, c], [4]
    else
        n, c0, c = sz; nin = 2n + 1; return Any[rn(c0 * nin * nin), rn(9 * c * c0), rn(c), zeros(c * n * n), n, nin, c0, c], [4]
    end
end
function load(name, gather)
    plan = STADE.stade_cuda(Meta.parse(SRC[name]); conv_gather = gather)
    m = Module(); Core.eval(m, :(using CUDA))
    for k in plan.kernels; Core.eval(m, k); end
    Core.eval(m, plan.host)
    txt = join(string.(plan.kernels), "\n")
    return (m = m, host = plan.host.args[1].args[1], text = txt)
end
function run1(L, args)
    dev = Any[a isa Array ? CuArray(copy(a)) : a for a in args]
    Base.invokelatest(getfield(L.m, L.host), dev...); CUDA.synchronize()
    return dev
end
function timeit(L, args; reps = 20, rounds = 5)
    dev = Any[a isa Array ? CuArray(copy(a)) : a for a in args]
    f = getfield(L.m, L.host)
    Base.invokelatest(f, dev...); CUDA.synchronize()
    ts = Float64[]
    for _ in 1:rounds
        t0 = time_ns(); for _ in 1:reps; Base.invokelatest(f, dev...); end; CUDA.synchronize(); push!(ts, (time_ns() - t0) / reps / 1e3)
    end
    return ts
end
const CASES = [
  ("cvk", [(11, 3, 5, 4), (33, 5, 20, 24)], (128, 3, 32, 32)),
  ("cvs", [(10, 5, 9, 4), (34, 20, 12, 24)], (128, 32, 16, 16)),
  ("cgw", [(9, 3, 5), (33, 20, 24)], (128, 32, 32)),
  ("cgx", [(9, 3, 5), (33, 20, 24)], (128, 32, 32)),
  ("cg5", [(9, 3, 5), (33, 17, 24)], (128, 16, 32)),
  ("cv7", [(10, 3, 5, 4), (34, 20, 12, 24)], (64, 16, 16, 32)),
  ("cgs", [(7, 3, 5), (31, 20, 24)], (64, 32, 32)),
]
function main()
    out = String[]
    println(stderr, "NODE: ", gethostname(), " ", CUDA.name(CUDA.device()))
    for (name, small, big) in CASES
        cpu = Module(); Core.eval(cpu, Meta.parse(SRC[name]))
        Loff = load(name, false); Lon = load(name, true)
        ntw = count(l -> occursin(r"^function cuda_kernel_\w+_t!", l), split(Lon.text, "\n"))
        flags = "gather_text=$(occursin("unsafe_trunc", Lon.text)) off_has_table=$(occursin("unsafe_trunc", Loff.text)) twins=$ntw"
        for (tag, sz) in vcat([("parity", s) for s in small], [("big", big)])
            args, outs = mkargs(name, 17, sz)
            ref = Any[a isa Array ? copy(a) : a for a in args]
            Base.invokelatest(getfield(cpu, Symbol(split(split(SRC[name], "function ")[2], "(")[1])), ref...)
            doff = run1(Loff, args); don = run1(Lon, args)
            eoff = maximum(rl(Array(doff[i]), ref[i]) for i in outs); eon = maximum(rl(Array(don[i]), ref[i]) for i in outs); eoo = maximum(rl(Array(don[i]), Array(doff[i])) for i in outs)
            nz = sum(count(!=(0.0), Array(don[i])) for i in outs)
            toff = Float64[]; ton = Float64[]
            if tag == "big"
                for k in 1:3
                    a = timeit(Loff, args); b = timeit(Lon, args)
                    append!(toff, a); append!(ton, b)
                end
            end
            push!(out, "{\"case\":\"$name\",\"set\":\"$tag\",\"size\":\"$(join(sz, 'x'))\",\"flags\":\"$flags\",\"err_off_cpu\":$eoff,\"err_on_cpu\":$eon,\"err_on_off\":$eoo,\"nonzero\":$nz,\"t_off_us\":$(isempty(toff) ? "null" : median(toff)),\"t_on_us\":$(isempty(ton) ? "null" : median(ton))}")
            println(stderr, last(out))
        end
    end
    println("[" * join(out, ",") * "]")
end
main()
