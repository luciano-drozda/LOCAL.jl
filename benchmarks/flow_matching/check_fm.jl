# Checks the flow-matching kernels against independent references. The references are written with matrices and share no code with the kernels.
#   1. fm_loss (plain Julia) against the reference loss.
#   2. The STADE adjoint of fm_loss (GPU flags) against central differences of the REFERENCE loss, for every float input.
#   3. fm_sample_step against the reference Euler step.
#   4. adam_step against the Adam formulas.
# Run: julia check_fm.jl [LOSS_KERNEL_FILE]    (an alternative loss kernel is for the sabotage test or for fm_loss_split.jl; the adjoint is then generated from it)
include(joinpath(@__DIR__, "..", "..", "src", "STADE.jl"))
using Random
Random.seed!(5)
W = 5; nf = 3; nb = 7; din = 2 + 2 * nf
rn(n) = STADE.val_randn(n)
P = Dict{Symbol,Vector{Float64}}(
    :x0 => rn(2nb), :x1 => rn(2nb), :tt => rand(nb), :freq => 2pi .* (1.0:nf),
    :w1 => rn(W * din) ./ sqrt(din), :b1 => 0.3 .* rn(W), :w2 => rn(W * W) ./ sqrt(W), :b2 => 0.3 .* rn(W),
    :w3 => rn(W * W) ./ sqrt(W), :b3 => 0.3 .* rn(W), :w4 => rn(2W) ./ sqrt(W), :b4 => 0.3 .* rn(2), :scale => [1 / (2nb)])
silu(x) = x / (1 + exp(-x))
# reference network: returns the 2 x nb velocity for inputs X (2 x nb) and times t (length nb)
function refnet(P, X, t)
    F = vcat(X, sin.(P[:freq] * t'), cos.(P[:freq] * t'))                   # din x nb
    A1 = silu.(reshape(P[:w1], din, W)' * F .+ P[:b1])
    A2 = silu.(reshape(P[:w2], W, W)' * A1 .+ P[:b2])
    A3 = tanh.(reshape(P[:w3], W, W)' * A2 .+ P[:b3])
    return reshape(P[:w4], W, 2)' * A3 .+ P[:b4]
end
function refloss(P)
    X0 = reshape(P[:x0], 2, nb); X1 = reshape(P[:x1], 2, nb); t = P[:tt]
    Xt = (1 .- t') .* X0 .+ t' .* X1
    R = refnet(P, Xt, t) .- (X1 .- X0)
    return P[:scale][1] * sum(abs2, R)
end
fail = 0
chk(ok, label) = (global fail += ok ? 0 : 1; println(ok ? "ok   " : "FAIL ", label))

# 1. loss value
lossfile = length(ARGS) >= 1 ? ARGS[1] : joinpath(@__DIR__, "fm_loss.jl")
hasvo = occursin(", vo, ", read(lossfile, String))   # fm_loss_split.jl has the scratch array vo for the network output
mod = Module()
Core.eval(mod, STADE.io_read_corpus_entry(lossfile))
function runloss(P)
    loss = zeros(1); feat = zeros(nb * din); h1 = zeros(nb * W); h2 = zeros(nb * W); h3 = zeros(nb * W)
    Base.invokelatest(mod.fm_loss, loss, P[:x0], P[:x1], P[:tt], P[:freq], P[:w1], P[:b1], P[:w2], P[:b2], P[:w3], P[:b3], P[:w4], P[:b4], P[:scale][1], feat, h1, h2, h3, (hasvo ? (zeros(2nb),) : ())..., W, nb, nf)
    return loss[1]
end
lk = runloss(P); lr = refloss(P)
chk(abs(lk - lr) <= 1e-12 * abs(lr), "loss: kernel $lk, reference $lr (relative difference $(abs(lk - lr) / abs(lr)))")

# 2. gradient of the STADE adjoint against central differences of the reference
dir = mktempdir()
STADE.stade_adjoint_file(lossfile, joinpath(dir, "adj.jl"); keep_push_pop = false, fuse_ii_loops = true)
amod = Module()
for e in STADE.io_read_function_exprs(joinpath(dir, "adj.jl")); Core.eval(amod, e); end
name, args = STADE.parse_signature(STADE.io_read_function_exprs(joinpath(dir, "adj.jl"))[2].args[1])
vals = Dict{Symbol,Any}(:loss => zeros(1), :lossb => [1.0], :feat => zeros(nb * din), :h1 => zeros(nb * W), :h2 => zeros(nb * W), :h3 => zeros(nb * W), :vo => zeros(2nb), :vob => zeros(2nb),
                        :featb => zeros(nb * din), :h1b => zeros(nb * W), :h2b => zeros(nb * W), :h3b => zeros(nb * W), :n_h => W, :nb => nb, :n_f => nf, :scale => P[:scale][1], :scaleb => 0.0)
for (k, v) in P; k == :scale && continue; vals[k] = copy(v); vals[Symbol(k, "b")] = zeros(length(v)); end
ret = Base.invokelatest(getfield(amod, name), [vals[a] for a in args]...)
gscale = ret === nothing ? vals[:scaleb] : (ret isa Tuple ? ret[1] : ret)
worst = 0.0
for k in (:x0, :x1, :tt, :freq, :w1, :b1, :w2, :b2, :w3, :b3, :w4, :b4)
    g = vals[Symbol(k, "b")]; fd = similar(g)
    for i in eachindex(g)
        Q = Dict(kk => copy(vv) for (kk, vv) in P)
        h = 1e-5 * max(1.0, abs(P[k][i]))
        Q[k][i] = P[k][i] + h; lp = refloss(Q)
        Q[k][i] = P[k][i] - h; lm = refloss(Q)
        fd[i] = (lp - lm) / (2h)
    end
    err = maximum(abs.(g .- fd)) / (maximum(abs.(fd)) + 1e-12)
    global worst = max(worst, err)
    chk(err < 1e-7, "gradient of $k ($(length(g)) values) against central differences of the reference: $err")
end
Q = Dict(kk => copy(vv) for (kk, vv) in P); h = 1e-5 * P[:scale][1]
Q[:scale][1] = P[:scale][1] + h; lp = refloss(Q); Q[:scale][1] = P[:scale][1] - h; lm = refloss(Q)
chk(abs(gscale - (lp - lm) / (2h)) < 1e-7 * abs(gscale), "gradient of scale: $gscale")

# 3. sampler step
smod = Module(); Core.eval(smod, STADE.io_read_corpus_entry(joinpath(@__DIR__, "fm_sample_step.jl")))
x = rn(2nb); t0 = 0.37; dt = 0.05; xn = zeros(2nb)
Base.invokelatest(smod.fm_sample_step, xn, x, t0, dt, P[:freq], P[:w1], P[:b1], P[:w2], P[:b2], P[:w3], P[:b3], P[:w4], P[:b4], zeros(nb * din), zeros(nb * W), zeros(nb * W), zeros(nb * W), W, nb, nf)
xr = vec(reshape(x, 2, nb) .+ dt .* refnet(P, reshape(x, 2, nb), fill(t0, nb)))
chk(maximum(abs.(xn .- xr)) < 1e-13, "sampler step against the reference: $(maximum(abs.(xn .- xr)))")

# 4. Adam
amod2 = Module(); Core.eval(amod2, STADE.io_read_corpus_entry(joinpath(@__DIR__, "adam_step.jl")))
n = 11; p = rn(n); g = rn(n); m = rn(n); v = abs.(rn(n)); lr_, b1_, b2_, eps_ = 1e-3, 0.9, 0.999, 1e-8; c1 = 1 - b1_^3; c2 = 1 - b2_^3
pr = copy(p); mr = b1_ .* m .+ (1 - b1_) .* g; vr = b2_ .* v .+ (1 - b2_) .* g .^ 2; pr = p .- lr_ .* (mr ./ c1) ./ (sqrt.(vr ./ c2) .+ eps_)
Base.invokelatest(amod2.adam_step, p, g, m, v, n, lr_, b1_, b2_, eps_, c1, c2)
chk(maximum(abs.(p .- pr)) < 1e-15 && maximum(abs.(m .- mr)) < 1e-15 && maximum(abs.(v .- vr)) < 1e-15, "Adam step against the formulas")
println(fail == 0 ? "ALL OK" : "$fail FAILED")
exit(fail == 0 ? 0 : 1)
