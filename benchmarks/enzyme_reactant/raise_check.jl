# raise_check.jl: check on the CPU backend of Reactant that the kernels of raise_forms.jl compile and give the right gradient.
# The reference is the CPU form of enzyme_ports.jl (host loops with Enzyme), which the earlier check matched to STADE.
# Run: julia --project=ENV raise_check.jl [modes=raise,kernelad] [cases=mpnn_gather:direct,...] [size=tiny]
using Reactant, CUDA, Enzyme, Random, Statistics
using Reactant: Const
here(f...) = joinpath(@__DIR__, f...)
include(here("..", "stade_vs_jax", "tools", "inputs.jl"))
include(here("problem.jl"))
include(here("enzyme_ports.jl"))
include(here("raise_forms.jl"))
rx_gradient(loss, ::Val{NX}, v...) where {NX} = Enzyme.gradient(Enzyme.Reverse, Enzyme.Const(loss), v[1:NX]..., map(Enzyme.Const, v[NX+1:end])...)[1:NX]

opt = Dict("modes" => "raise,kernelad", "cases" => "mpnn_gather:direct,mpnn_gather:tuned,mg2d_poisson:direct,mlp3:direct,transformer_block:direct", "size" => "tiny")
for a in ARGS
    k, v = split(a, "="; limit = 2)
    opt[k] = v
end

function reference(kernel, args, seeds)
    host = Dict{Symbol,Any}(n => (v isa AbstractArray ? copy(v) : v) for (n, v) in args)
    floats = [n for (n, v) in args if cmp_isfloatarr(v)]
    start = Dict(n => (haskey(seeds, n) ? copy(seeds[n]) : zeros(length(host[n]))) for n in floats)
    a = NamedTuple(n => host[n] for (n, _) in args)
    d = NamedTuple(n => start[n] for n in floats)
    ez_gradient!(kernel, :cpu, a, d)
    return Dict(n => start[n] for n in cmp_gradients(kernel))
end

# cases of the forms "fixedblock" and "hostsum" must run in their own process: the change of ez_tid holds for every kernel
(occursin(":fixedblock", opt["cases"]) || occursin(":hostsum", opt["cases"])) && rk_fixed_block()

Reactant.set_default_backend("cpu")
for case in split(opt["cases"], ","), mode in split(opt["modes"], ",")
    kernel, form = String.(split(case, ':'))
    args, seeds = cmp_problem(kernel, opt["size"])
    label = "$kernel $form $mode"
    try
        ref = reference(kernel, args, seeds)
        loss, xs, cs = rk_problem(kernel, form, args, seeds)
        xr = map(Reactant.to_rarray, (xs..., cs...))
        nx = Val(length(xs))
        t = @elapsed fn = if mode == "raise"
            Reactant.@compile sync = true raise = true raise_first = true rx_gradient(loss, nx, xr...)
        else
            Reactant.@compile sync = true optimize = :kernelad rx_gradient(loss, nx, xr...)
        end
        out = fn(loss, nx, xr...)
        wrt = cmp_gradients(kernel)
        g = Dict(n => Array(out[i]) for (i, n) in enumerate(wrt))
        err = cmp_rel_err(g, ref, wrt)
        nz = sum(count(!=(0.0), g[n]) for n in wrt)
        println("RESULT $label ok rel_err=$err nonzero=$nz compile_s=$(round(t; digits = 1))")
    catch e
        println("RESULT $label FAILED $(typeof(e)): ", first(sprint(showerror, e), 900))
    end
    flush(stdout)
end
