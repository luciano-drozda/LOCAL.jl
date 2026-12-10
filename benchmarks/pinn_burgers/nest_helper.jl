# The nested route of nest_probe2.jl and nest_probe3.jl, with stade_freeze_names in place of the hand-written renaming.
# T1 = tangent of net_u. T1 is frozen (tag p1) and T2 = tangent of the frozen T1. u_x and u_xx are compared with finite differences.
# A loss on u_xx is added to T2, the result is frozen (tag p2), and the four STADE oracles check it with two flag settings.
# Run: julia nest_helper.jl OUTDIR
include(joinpath(@__DIR__, "..", "..", "src", "STADE.jl"))
using Random, LinearAlgebra
out = ARGS[1]
primal = STADE.io_read_corpus_entry(joinpath(@__DIR__, "net_u.jl"))
t1 = STADE.stade_tangent(primal)
msg = try STADE.stade_tangent(t1); "accepted" catch ex; sprint(showerror, ex) end
println("T1 fed back without the freeze: ", first(msg, 150))
fr1 = STADE.stade_freeze_names(t1, "p1")
println("T1 frozen: ", length(fr1.renames), " names renamed")
t2 = STADE.stade_tangent(fr1.expr)
println("T2 generated, ", length(split(STADE.io_expr_to_source(t2), "\n")), " lines")
eval(fr1.expr); eval(t2)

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
rev1 = Dict(v => k for (k, v) in fr1.renames)
# the primal name behind an argument of T1 or T2: undo the freeze, strip one shadow `d` at a time
function base(n::Symbol)
    haskey(lens, n) && return n
    haskey(rev1, n) && return base(rev1[n])
    s = string(n)
    endswith(s, "d") && return base(Symbol(s[1:end-1]))
    error("no base for $n")
end
function argvalue(name::Symbol, seeds::Set{Symbol})
    name == :n_h && return W
    name == :nc && return nc
    b = base(name)
    arr = name == b && haskey(vals, name) ? copy(vals[name]) : zeros(lens[b])
    name in seeds && (arr .= 1.0)
    return arr
end
sig(f) = Symbol[a isa Symbol ? a : a.args[1] for a in f.args[1].args[2:end]]
xd1 = fr1.renames[:xcd]; ud1 = fr1.renames[:ud]; ud1d = Symbol(string(ud1), "d")
a1 = [argvalue(n, Set([xd1])) for n in sig(fr1.expr)]
getfield(Main, fr1.expr.args[1].args[1])(a1...)
ux = a1[findfirst(==(ud1), sig(fr1.expr))]
a2 = [argvalue(n, Set([xd1, :xcd])) for n in sig(t2)]
getfield(Main, t2.args[1].args[1])(a2...)
uxx = a2[findfirst(==(ud1d), sig(t2))]
e1 = maximum(abs.(ux .- ux_fd) ./ abs.(ux_fd)); e2 = maximum(abs.(uxx .- uxx_fd) ./ abs.(uxx_fd))
println("u_x   from T1 against finite differences: max relative difference ", e1)
println("u_xx  from T2 against finite differences: max relative difference ", e2)

# a loss on u_xx added to T2, then frozen, then the oracles
loss_expr = Meta.parse("for i = 1:nc\n    loss[1] = loss[1] + $(ud1d)[i] * $(ud1d)[i]\nend")
t2l = deepcopy(t2)
push!(t2l.args[1].args, :loss)
body = t2l.args[2].args
insert!(body, findlast(a -> a isa Expr && a.head == :return, body), loss_expr)
t2l.args[1].args[1] = :net_u_nested_loss_h
fr2 = STADE.stade_freeze_names(t2l, "p2")
println("loss kernel frozen: ", length(fr2.renames), " names renamed")
path = joinpath(out, "net_u_nested_loss_h.jl")
write(path, STADE.io_expr_to_source(fr2.expr) * "\n")
for (kpp, fil) in ((false, true), (true, false))
    for f in readdir(out); endswith(f, ".yaml") && rm(joinpath(out, f)); end
    Random.seed!(STADE.val_stable_seed("net_u_nested_loss_h"))
    for (name, fn) in (("tangent", STADE.stade_validate_tangent_file), ("adjoint", STADE.stade_validate_adjoint_file),
                       ("hvp", STADE.stade_validate_hvp_file), ("dotprod", STADE.stade_validate_dotprod_file))
        r = try fn(path; trials = 6, keep_push_pop = kpp, fuse_ii_loops = fil, int_lo = 3, int_hi = 5) catch ex; (ok = false, err = first(sprint(showerror, ex), 200)) end
        println("keep_push_pop=$kpp fuse_ii_loops=$fil ", rpad(name, 8), " ok=", r.ok, " max_rel_err=", get(r, :max_rel_err, "-"))
    end
end
