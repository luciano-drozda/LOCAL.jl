# CPU-shim test of the Float32 plan of unet2: primal and adjoint, Float32 plan against the Float64 CPU adjoint (same rounded inputs).
#   julia shim_unet2_precision.jl SIZE [PRECISION]
using Random
include(joinpath(@__DIR__, "..", "..", "..", "src", "STADE.jl"))
include(joinpath(@__DIR__, "inputs.jl"))
include(joinpath(@__DIR__, "..", "..", "..", "test", "ownership_shim.jl"))
Core.eval(Main, :(const CuArray = CUDA.TArray)); Core.eval(Main, :(using .CUDA))
size_ = ARGS[1]; P = length(ARGS) > 1 && ARGS[2] == "Float64" ? Float64 : Float32
name = "unet2"
src = read(bench_kernel_path(name), String)
args = bench_inputs(name, size_)
P === Float64 || (args = Pair{Symbol,Any}[n => (v isa AbstractArray && eltype(v) <: AbstractFloat ? Float64.(P.(v)) : v) for (n, v) in args])
deps = [:ea1, :ea2, :pl1, :eb1, :eb2, :pl2, :bn1, :bn2, :da1, :da2, :fa1, :fa2, :outp]
rng = MersenneTwister(7)
seed = Dict(n => Float64.(P.(randn(rng, length(Dict(args)[n])))) for n in deps)
paramnames(e) = Symbol[a isa Expr ? a.args[1] : a for a in e.args[1].args[2:end]]
gen = STADE.stade_adjoint(Meta.parse(src); keep_push_pop = false, fuse_ii_loops = true)
be = STADE.cgen_backend_cuda()
kw = (precision = P, warp_atomics = false, shared_private = false, split_reduce = 0)
plan_init = STADE.stade_gpu(gen.initstacks, be; kw...)
plan_gen = STADE.stade_gpu(gen.adjoint, be; kw..., init_hosts = Dict{Symbol,Expr}(plan_init.host.args[1].args[1] => plan_init.host))
plan_init = merge(plan_init, (host = STADE.cgen_shrink_stacks(plan_init.host, plan_gen.dead_stacks, plan_gen.compact_stacks),))
for h in vcat(get(plan_init, :helpers, Expr[]), get(plan_gen, :helpers, Expr[])); Core.eval(Main, h); end
for k in plan_init.kernels; Core.eval(Main, k); end; Core.eval(Main, plan_init.host)
for k in plan_gen.kernels; Core.eval(Main, k); end; Core.eval(Main, plan_gen.host)
initf = getfield(Main, plan_init.host.args[1].args[1]); adjf = getfield(Main, plan_gen.host.args[1].args[1])
TA = Main.CUDA.TArray
Main.CUDA.MAXT[] = name -> 1024
dev = Dict{Symbol,Any}(); cpu = Dict{Symbol,Any}()
for (n, v) in args
    if v isa AbstractArray
        dev[n] = TA(eltype(v) <: AbstractFloat ? P.(v) : copy(v)); cpu[n] = copy(v)
        if n in deps; dev[Symbol(n, "b")] = TA(P.(seed[n])); cpu[Symbol(n, "b")] = copy(seed[n]); else
            eltype(v) <: AbstractFloat && (dev[Symbol(n, "b")] = TA(zeros(P, length(v))); cpu[Symbol(n, "b")] = zeros(length(v))); end
    else
        dev[n] = v; cpu[n] = v
    end
end
for a in get(plan_gen, :fresh, Symbol[]); haskey(dev, a) && fill!(dev[a].data, 0); end
st = Base.invokelatest(initf, [dev[k] for k in paramnames(plan_init.host)]...); st = st isa Tuple ? st : (st,)
for s in st; s isa TA && eltype(s.data) <: AbstractFloat && println("stack eltype ", eltype(s.data)); end
empty!(Main.CUDA.VIOLATIONS)
Base.invokelatest(adjf, [dev[k] for k in paramnames(plan_gen.host)[1:end-length(st)]]..., st...)
# CPU
cm = Module(); Core.eval(cm, gen.initstacks); Core.eval(cm, gen.adjoint)
cst = Base.invokelatest(getfield(cm, gen.initstacks.args[1].args[1]), [cpu[k] for k in paramnames(gen.initstacks)]...); cst = cst isa Tuple ? cst : (cst,)
Base.invokelatest(getfield(cm, gen.adjoint.args[1].args[1]), [cpu[k] for k in paramnames(gen.adjoint)[1:end-length(cst)]]..., cst...)
rl(a, b) = maximum(abs.(a .- b) ./ max.(abs.(a), abs.(b), 1.0))
errs = Dict(k => rl(Float64.(dev[k].data), cpu[k]) for k in keys(dev) if dev[k] isa TA && eltype(dev[k].data) <: AbstractFloat)
types = unique(string(eltype(v.data)) for (_, v) in dev if v isa TA && eltype(v.data) <: AbstractFloat)
nz = sum(count(!=(0.0), dev[Symbol(n, "b")].data) for (n, v) in args if v isa AbstractArray && haskey(dev, Symbol(n, "b")) && !(n in deps))
println("precision ", P, " size ", size_, " device eltypes ", types, " conflicts ", length(Main.CUDA.VIOLATIONS))
println("max error primal outputs ", maximum(errs[n] for n in deps), "   max error gradients ", maximum(errs[Symbol(n, "b")] for (n, v) in args if v isa AbstractArray && eltype(v) <: AbstractFloat && !(n in deps)))
println("nonzero gradient elements ", nz)
println("kernels launched: ", length(unique(Main.CUDA.LAUNCHED)))
