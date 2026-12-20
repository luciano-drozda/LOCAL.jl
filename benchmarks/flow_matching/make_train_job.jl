# make_train_job.jl: build job TR1, a V100 training run of the flow-matching model on a toy data set (8 Gaussians on a ring).
# The training step uses only generated CUDA code of STADE: the adjoint of fm_loss.jl, adam_step.jl for the update, and fm_sample_step.jl for the sampling.
# The data, the noise and the times come from CUDA.jl random numbers on the device. The job reports the loss curve, the time per step and three sample metrics
# (the data itself, the untrained network, the trained network): the fraction of samples within 0.3 of a mode, the mean distance to the nearest mode, and the smallest and largest share of a mode.
# Run: julia make_train_job.jl OUTDIR [NB N_H STEPS]
include(joinpath(@__DIR__, "..", "..", "src", "STADE.jl"))
using JSON3
out = ARGS[1]; mkpath(out)
nb = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 8192
nh = length(ARGS) >= 3 ? parse(Int, ARGS[3]) : 128
steps = length(ARGS) >= 4 ? parse(Int, ARGS[4]) : 10000
tmp = mktempdir()
here(f) = joinpath(@__DIR__, f)
cuda(src, name; kw...) = (p = joinpath(tmp, name * "_cuda.jl"); STADE.stade_cuda_file(src, p; kw...); read(p, String))
adj = joinpath(tmp, "fm_loss_b.jl"); STADE.stade_adjoint_file(here("fm_loss.jl"), adj; keep_push_pop = false, fuse_ii_loops = true)
stade_version = "v" * match(r"^version = \"([^\"]+)\""m, read(joinpath(@__DIR__, "..", "..", "Project.toml"), String)).captures[1]
script = "module GB\n" * cuda(adj, "fm_loss_b") * "\nend\nmodule GS\n" * cuda(here("fm_sample_step.jl"), "fm_sample_step") * "\nend\nmodule GA\n" * cuda(here("adam_step.jl"), "adam_step") * "\nend\n" * """
using CUDA, JSON3, Random, Statistics
Random.seed!(7); CUDA.seed!(7)
nb = $nb; n_h = $nh; n_f = 8; d_in = 2 + 2 * n_f; steps = $steps
names = (:w1, :b1, :w2, :b2, :w3, :b3, :w4, :b4)
# initial parameters: weights with 1 / sqrt(fan in), biases 0
init = Dict{Symbol,Vector{Float64}}(:w1 => randn(n_h * d_in) ./ sqrt(d_in), :b1 => zeros(n_h), :w2 => randn(n_h * n_h) ./ sqrt(n_h), :b2 => zeros(n_h),
    :w3 => randn(n_h * n_h) ./ sqrt(n_h), :b3 => zeros(n_h), :w4 => 0.1 .* randn(2n_h) ./ sqrt(n_h), :b4 => zeros(2))
freq = CuArray(2pi .* collect(1.0:n_f))
W = Dict(k => CuArray(init[k]) for k in names)
Gr = Dict(k => CUDA.zeros(Float64, length(init[k])) for k in names)
M1 = Dict(k => CUDA.zeros(Float64, length(init[k])) for k in names)
M2 = Dict(k => CUDA.zeros(Float64, length(init[k])) for k in names)
W0 = Dict(k => copy(W[k]) for k in names)
# adjoint arrays of the data inputs and of the scratch arrays (they must start at zero in each step)
x0 = CUDA.zeros(Float64, 2nb); x1 = CUDA.zeros(Float64, 2nb); tt = CUDA.zeros(Float64, nb)
x0b = CUDA.zeros(Float64, 2nb); x1b = CUDA.zeros(Float64, 2nb); ttb = CUDA.zeros(Float64, nb); freqb = CUDA.zeros(Float64, n_f)
gl = CUDA.zeros(Float64, 1); glb = CuArray([1.0])
feat = CUDA.zeros(Float64, nb * d_in); featb = CUDA.zeros(Float64, nb * d_in)
hs = [CUDA.zeros(Float64, nb * n_h) for _ in 1:6]
scale = 1.0 / (2nb)
fin(x) = isfinite(x) ? x : -1.0   # JSON has no NaN: -1 marks a value that is not finite
const_ring = 2.0; const_sigma = 0.1
function draw!(x0, x1, tt, nb)
    randn!(x0); rand!(tt)
    ang = (2pi / 8) .* floor.(CUDA.rand(Float64, nb) .* 8.0)
    noise = CUDA.randn(Float64, 2nb)
    @views x1[1:2:end] .= const_ring .* cos.(ang) .+ const_sigma .* noise[1:2:end]
    @views x1[2:2:end] .= const_ring .* sin.(ang) .+ const_sigma .* noise[2:2:end]
    return nothing
end
function zero_adjoints!()
    for k in names; fill!(Gr[k], 0.0); end
    fill!(gl, 0.0); fill!(glb, 1.0); fill!(x0b, 0.0); fill!(x1b, 0.0); fill!(ttb, 0.0); fill!(freqb, 0.0); fill!(featb, 0.0)
    for h in hs; fill!(h, 0.0); end
end
function adjoint_step()
    GB.fm_loss_b_cuda(gl, glb, x0, x0b, x1, x1b, tt, ttb, freq, freqb, W[:w1], Gr[:w1], W[:b1], Gr[:b1], W[:w2], Gr[:w2], W[:b2], Gr[:b2], W[:w3], Gr[:w3], W[:b3], Gr[:b3], W[:w4], Gr[:w4], W[:b4], Gr[:b4],
                      scale, 0.0, feat, featb, hs[1], hs[2], hs[3], hs[4], hs[5], hs[6], n_h, nb, n_f)
end
function loss_only(x0, x1, tt)
    fill!(gl, 0.0)
    GB.fm_loss_cuda(gl, x0, x1, tt, freq, W[:w1], W[:b1], W[:w2], W[:b2], W[:w3], W[:b3], W[:w4], W[:b4], scale, feat, hs[1], hs[2], hs[3], n_h, nb, n_f)
    return Array(gl)[1]
end
# a fixed batch to compare the loss before and after the training
draw!(x0, x1, tt, nb)
fx0 = copy(x0); fx1 = copy(x1); ftt = copy(tt)
res = Dict{String,Any}("device" => CUDA.name(CUDA.device()), "stade_version" => "$stade_version", "nb" => nb, "n_h" => n_h, "steps" => steps, "n_f" => n_f, "cuda_version" => string(CUDA.runtime_version()))
res["fixed_batch_loss_untrained"] = fin(loss_only(fx0, fx1, ftt))
function lr_at(step)
    return 2e-3 * (1.0 - 0.95 * (step - 1) / steps)
end
curve = Any[]
acc = 0.0; nacc = 0
CUDA.synchronize(); t_start = time()
for step in 1:steps
    draw!(x0, x1, tt, nb)
    zero_adjoints!()
    adjoint_step()
    lr = lr_at(step); c1 = 1.0 - 0.9^step; c2 = 1.0 - 0.999^step
    for k in names
        GA.adam_step_cuda(W[k], Gr[k], M1[k], M2[k], length(init[k]), lr, 0.9, 0.999, 1e-8, c1, c2)
    end
    if step % 500 == 0 || step == 1
        l = Array(gl)[1]
        push!(curve, Dict("step" => step, "loss" => fin(l), "lr" => lr))
    end
end
CUDA.synchronize(); elapsed = time() - t_start
res["train_seconds"] = elapsed; res["ms_per_step"] = 1000 * elapsed / steps
res["loss_curve"] = curve
res["fixed_batch_loss_trained"] = fin(loss_only(fx0, fx1, ftt))
# sampling: Euler steps from t = 0 (noise) to t = 1 (data)
centers = [(const_ring * cos(2pi * m / 8), const_ring * sin(2pi * m / 8)) for m in 0:7]
function metrics(xh)
    n = length(xh) ÷ 2
    d = zeros(n); m = zeros(Int, n)
    for i in 1:n
        best = Inf; bm = 0
        for (q, c) in enumerate(centers)
            dd = hypot(xh[2i - 1] - c[1], xh[2i] - c[2])
            if dd < best; best = dd; bm = q; end
        end
        d[i] = best; m[i] = bm
    end
    shares = [count(==(q), m) / n for q in 1:8]
    return Dict("fraction_within_0.3" => mean(d .< 0.3), "mean_distance_to_mode" => fin(mean(d)), "min_mode_share" => minimum(shares), "max_mode_share" => maximum(shares), "finite" => all(isfinite, xh))
end
ns = 16384; nsteps = 100
sfeat = CUDA.zeros(Float64, ns * d_in); sh1 = CUDA.zeros(Float64, ns * n_h); sh2 = CUDA.zeros(Float64, ns * n_h); sh3 = CUDA.zeros(Float64, ns * n_h)
function sample(P)
    xa = CUDA.randn(Float64, 2ns); xb = CUDA.zeros(Float64, 2ns)
    dt = 1.0 / nsteps
    for s in 0:nsteps-1
        GS.fm_sample_step_cuda(xb, xa, s * dt, dt, freq, P[:w1], P[:b1], P[:w2], P[:b2], P[:w3], P[:b3], P[:w4], P[:b4], sfeat, sh1, sh2, sh3, n_h, ns, n_f)
        xa, xb = xb, xa
    end
    return Array(xa)
end
# the data itself, from the same generator
dx0 = CUDA.zeros(Float64, 2ns); dx1 = CUDA.zeros(Float64, 2ns); dtt = CUDA.zeros(Float64, ns)
draw!(dx0, dx1, dtt, ns)
res["metrics_data"] = metrics(Array(dx1))
res["metrics_untrained"] = metrics(sample(W0))
res["metrics_trained"] = metrics(sample(W))
res["parameters_changed"] = fin(maximum(maximum(abs.(Array(W[k]) .- Array(W0[k]))) for k in names))
println(JSON3.write(res))
"""
open(joinpath(out, "TR1.json"), "w") do io; JSON3.write(io, Dict("input" => Dict("_script" => script, "_topology" => "gpu_v100"))); end
println("TR1 ", filesize(joinpath(out, "TR1.json")), " bytes")
