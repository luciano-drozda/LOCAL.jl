# problem.jl: inputs, seeds and argument mapping that all variants share. Needs ../stade_vs_jax/tools/inputs.jl (bench_inputs).

# the float arrays that the kernel writes (they get a seed)
cmp_outputs(kernel) = Dict("mpnn_gather" => [:asrc, :adst, :agg, :hout], "mg2d_poisson" => [:u, :f, :r, :t, :nrm], "mlp3" => [:h1, :h2, :y],
                           "transformer_block" => [:mu1, :rs1, :xn1, :qkv, :sc, :den, :att, :x2, :mu2, :rs2, :xn2, :hmid, :y])[kernel]
# the float arrays whose gradient every variant computes (an input that the kernel does not overwrite first)
cmp_gradients(kernel) = Dict("mpnn_gather" => [:h, :ef, :wsrc, :wdst, :wedge, :bmsg, :wuh, :wua, :bupd], "mg2d_poisson" => [:u, :f, :r, :t],
                             "mlp3" => [:x, :w1, :b1, :w2, :b2, :w3, :b3], "transformer_block" => [:x, :gam1, :bet1, :wqkv, :bqkv, :wo, :bo, :gam2, :bet2, :w1, :bf1, :w2, :bf2])[kernel]

cmp_isfloatarr(v) = v isa AbstractArray && eltype(v) <: AbstractFloat

# (args, seeds): the arguments in kernel order and one seed for each output
function cmp_problem(kernel, size)
    args = bench_inputs(kernel, size)
    rng = MersenneTwister(1234)
    out = cmp_outputs(kernel)
    seeds = Dict{Symbol,Vector{Float64}}(n => randn(rng, length(v)) for (n, v) in args if n in out)
    return args, seeds
end

cmp_argnames(f) = [n for n in Base.method_argnames(first(methods(f)))[2:end] if !startswith(string(n), "#")]

# The arguments of a generated adjoint NAME_b: primal arguments by name, NAMEb from grads, the stacks in order.
function cmp_adjoint_args(fb, init, prim::Dict, grads::Dict)
    stacks = init(Any[prim[s] for s in cmp_argnames(init)]...)
    stacks = stacks === nothing ? () : (stacks isa Tuple ? stacks : (stacks,))
    si = 0
    vals = Any[]
    for nm in cmp_argnames(fb)
        s = string(nm)
        if haskey(prim, nm)
            push!(vals, prim[nm])
        elseif occursin("_stack", s)
            si += 1
            push!(vals, stacks[si])
        elseif endswith(s, "b") && haskey(grads, Symbol(s[1:end-1]))
            push!(vals, grads[Symbol(s[1:end-1])])
        else
            error("cannot map the adjoint argument $nm")
        end
    end
    return vals
end

# largest difference over the arrays of names, each relative to the largest reference element of its array
function cmp_rel_err(g, ref, names)
    worst = 0.0
    for n in names
        a, b = Array(g[n]), ref[n]
        top = maximum(abs, b)
        e = maximum(abs.(vec(a) .- vec(b))) / (top > 0 ? top : 1.0)
        worst = max(worst, e)
    end
    return worst
end
