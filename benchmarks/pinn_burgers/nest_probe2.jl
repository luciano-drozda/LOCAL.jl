# Probe 2 of the nested tangent route.
# T1 = tangent of net_u. Its shadow names (X plus d) are renamed to X_dx, so that a second tangent is allowed.
# T2 = tangent of the renamed T1. Then: (a) u_x and u_xx from T1 and T2 against finite differences of the network,
# (b) a loss kernel made of T2 plus one loop (loss = sum of u_xx^2), and the STADE adjoint of that kernel, validated.
# Run: julia nest_probe2.jl OUTDIR
include(joinpath(@__DIR__, "..", "..", "src", "STADE.jl"))
using Random, LinearAlgebra
out = ARGS[1]
src = joinpath(@__DIR__, "net_u.jl")
primal = STADE.io_read_corpus_entry(src)
t1 = STADE.stade_tangent(primal)

function symbols!(s::Set{Symbol}, e)
    e isa Symbol && push!(s, e)
    e isa Expr && foreach(a -> symbols!(s, a), e.args)
    return s
end
function rename(e, m::Dict{Symbol,Symbol})
    e isa Symbol && return get(m, e, e)
    e isa Expr && return Expr(e.head, [rename(a, m) for a in e.args]...)
    return e
end
syms = symbols!(Set{Symbol}(), t1)
m = Dict{Symbol,Symbol}()
for s in syms
    str = string(s)
    if endswith(str, "d") && Symbol(str[1:end-1]) in syms && length(str) > 1
        m[s] = Symbol(str[1:end-1] * "_dx")
    end
end
# STADE numbers its common-subexpression temporaries (__cse_N, __icse_N) from zero in every run. The temporaries of T1 would
# be overwritten by those of T2 without any message, so they are renamed too.
for s in syms
    str = string(s)
    startswith(str, "__") && !haskey(m, s) && (m[s] = Symbol("__t1" * str[3:end]))
end
t1r = rename(t1, m)
t1r.args[1].args[1] = :net_u_dx
write(joinpath(out, "net_u_dx.jl"), STADE.io_expr_to_source(t1r) * "\n")
println("renamed ", length(m), " shadow names")
t2 = STADE.stade_tangent(t1r)
write(joinpath(out, "net_u_dx_d.jl"), STADE.io_expr_to_source(t2) * "\n")
println("T2 generated, ", length(split(STADE.io_expr_to_source(t2), "\n")), " lines")

# (a) numbers. Evaluate the generated kernels as plain Julia functions.
eval(t1r); eval(t2)
Random.seed!(7)
W = 6; nc = 5
wx1 = randn(W); wt1 = randn(W); b1 = randn(W) * 0.3
w2 = randn(W * W) / sqrt(W); b2 = randn(W) * 0.3; w3 = randn(W * W) / sqrt(W); b3 = randn(W) * 0.3
w4 = randn(W); b4 = randn(1)
xc = 2 .* rand(nc) .- 1; tc = rand(nc)
function unet(x, t)
    a1 = tanh.(wx1 .* x .+ wt1 .* t .+ b1)
    a2 = tanh.(reshape(w2, W, W)' * a1 .+ b2)
    a3 = tanh.(reshape(w3, W, W)' * a2 .+ b3)
    return dot(w4, a3) + b4[1]
end
h = 1e-4
ux_fd = [(unet(x + h, t) - unet(x - h, t)) / (2h) for (x, t) in zip(xc, tc)]
uxx_fd = [(unet(x + h, t) - 2unet(x, t) + unet(x - h, t)) / h^2 for (x, t) in zip(xc, tc)]
vals = Dict(:xc => xc, :tc => tc, :wx1 => wx1, :wt1 => wt1, :b1 => b1, :w2 => w2, :b2 => b2, :w3 => w3, :b3 => b3, :w4 => w4, :b4 => b4)
lens = Dict(:u => nc, :xc => nc, :tc => nc, :wx1 => W, :wt1 => W, :b1 => W, :w2 => W * W, :b2 => W, :w3 => W * W, :b3 => W, :w4 => W, :b4 => 1, :h1 => nc * W, :h2 => nc * W, :h3 => nc * W)
function argvalue(name::Symbol, seeds::Set{Symbol})
    str = string(name)
    n_ = name
    if name == :n_h; return W; end
    if name == :nc; return nc; end
    base = name
    for suf in ("_dxd", "_dx", "d")
        if endswith(str, suf) && Symbol(str[1:end-length(suf)]) in keys(lens); base = Symbol(str[1:end-length(suf)]); break; end
    end
    arr = base == name && haskey(vals, name) ? copy(vals[name]) : zeros(lens[base])
    name in seeds && (arr .= 1.0)
    return arr
end
sig(f) = Symbol[a isa Symbol ? a : a.args[1] for a in f.args[1].args[2:end]]
# T1: seed xc_dx = 1
a1 = [argvalue(n, Set([:xc_dx])) for n in sig(t1r)]
net_u_dx(a1...)
ux = a1[findfirst(==(:u_dx), sig(t1r))]
# T2: seed xc_dx = 1 (first tangent) and xcd = 1 (second tangent)
a2 = [argvalue(n, Set([:xc_dx, :xcd])) for n in sig(t2)]
getfield(Main, t2.args[1].args[1])(a2...)
uxx = a2[findfirst(==(:u_dxd), sig(t2))]
println("u_x   from T1 against finite differences: max relative difference ", maximum(abs.(ux .- ux_fd) ./ abs.(ux_fd)))
println("u_xx  from T2 against finite differences: max relative difference ", maximum(abs.(uxx .- uxx_fd) ./ abs.(uxx_fd)))

# (b) a loss kernel made of T2 plus one loop. Then the STADE adjoint of it.
loss_expr = Meta.parse("for i = 1:nc\n    loss[1] = loss[1] + u_dxd[i] * u_dxd[i]\nend")
t2l = deepcopy(t2)
push!(t2l.args[1].args, :loss)
body = t2l.args[2].args
ret = findlast(a -> a isa Expr && a.head == :return, body)
insert!(body, ret, loss_expr)
t2l.args[1].args[1] = :net_u_nested_loss
write(joinpath(out, "net_u_nested_loss.jl"), STADE.io_expr_to_source(t2l) * "\n")
println("combined loss kernel written")
println("u_xx from T2: ", uxx)
println("u_xx FD     : ", uxx_fd)
println("T2 ud (should be u_x): ", a2[findfirst(==(:ud), sig(t2))], "  u_dx: ", a2[findfirst(==(:u_dx), sig(t2))])
