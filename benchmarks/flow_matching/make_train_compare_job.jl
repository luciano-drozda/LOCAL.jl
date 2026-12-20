# make_train_compare_job.jl: build job TR2, a V100 training comparison of STADE (generated CUDA code) and JAX 0.12.0 (float64) on the toy task of TR1 (8 Gaussians on a ring).
# JAX runs first, in a subprocess of the virtualenv $WORK/stade_fw_venv (fm_jax_train.py), then STADE trains in the same job, on the same V100.
# Both train 3 seeds, 10000 steps, batch 8192, width 128. Both report the loss curve, the sample metrics of 16384 points (100 Euler steps) and the time per step.
# The time starts after a warm-up step (compile) and ends after a device synchronization. STADE and JAX use random numbers of their own, so the runs are not step for step the same.
# The job also times the parts of one STADE step (draw, reset of the adjoint arrays, adjoint, Adam) and the gradient and the batch of JAX alone.
# The TR1 time (5.0 ms per step) included the compile of the generated kernels. This job does not.
# Run: julia make_train_compare_job.jl OUTDIR [NB N_H STEPS]    (wrap the job with ../contraction_gate/wrap_clean_ld.py before the submission)
using Base64
include(joinpath(@__DIR__, "..", "..", "src", "STADE.jl"))
using JSON3
out = ARGS[1]; mkpath(out)
nb = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 8192
nh = length(ARGS) >= 3 ? parse(Int, ARGS[3]) : 128
steps = length(ARGS) >= 4 ? parse(Int, ARGS[4]) : 10000
seeds = [7, 8, 9]
tmp = mktempdir()
here(f) = joinpath(@__DIR__, f)
cuda(src, name; kw...) = (p = joinpath(tmp, name * "_cuda.jl"); STADE.stade_cuda_file(src, p; kw...); read(p, String))
adj = joinpath(tmp, "fm_loss_b.jl"); STADE.stade_adjoint_file(here("fm_loss.jl"), adj; keep_push_pop = false, fuse_ii_loops = true)
stade_version = "v" * match(r"^version = \"([^\"]+)\""m, read(joinpath(@__DIR__, "..", "..", "Project.toml"), String)).captures[1]
py64 = base64encode(read(here("fm_jax_train.py"), String))
seedstr = join(seeds, ", ")
script = "module GB\n" * cuda(adj, "fm_loss_b") * "\nend\nmodule GS\n" * cuda(here("fm_sample_step.jl"), "fm_sample_step") * "\nend\nmodule GA\n" * cuda(here("adam_step.jl"), "adam_step") * "\nend\n" * """
using CUDA, JSON3, Random, Statistics, Base64
nb = $nb; n_h = $nh; n_f = 8; d_in = 2 + 2 * n_f; steps = $steps; seeds = [$seedstr]
res = Dict{String,Any}("stade_version" => "$stade_version", "nb" => nb, "n_h" => n_h, "steps" => steps, "seeds" => seeds)
# step 1: JAX, before this process holds device memory
work = mktempdir()
pyfile = joinpath(work, "fm_jax_train.py"); write(pyfile, String(base64decode("$py64")))
venv = get(ENV, "WORK", "") * "/stade_fw_venv/bin/python"
if isfile(venv)
    try
        cmd = `env -u LD_LIBRARY_PATH XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_SKIP_CUDA_CONSTRAINTS_CHECK=1 \$venv \$pyfile \$nb \$n_h \$steps \$seeds`
        o = IOBuffer(); e = IOBuffer()
        run(pipeline(cmd, stdout = o, stderr = e))
        lines = filter(!isempty, split(String(take!(o)), '\\n'))
        res["jax"] = JSON3.read(last(lines))
    catch ex
        res["jax_error"] = first(sprint(showerror, ex), 600)
    end
else
    res["jax_error"] = "no python at " * venv
end
# step 2: STADE
res["device"] = CUDA.name(CUDA.device()); res["cuda_version"] = string(CUDA.runtime_version())
names = (:w1, :b1, :w2, :b2, :w3, :b3, :w4, :b4)
freq = CuArray(2pi .* collect(1.0:n_f))
scale = 1.0 / (2nb)
fin(x) = isfinite(x) ? x : -1.0   # JSON has no NaN: -1 marks a value that is not finite
ring = 2.0; sigma = 0.1
x0 = CUDA.zeros(Float64, 2nb); x1 = CUDA.zeros(Float64, 2nb); tt = CUDA.zeros(Float64, nb)
x0b = CUDA.zeros(Float64, 2nb); x1b = CUDA.zeros(Float64, 2nb); ttb = CUDA.zeros(Float64, nb); freqb = CUDA.zeros(Float64, n_f)
gl = CUDA.zeros(Float64, 1); glb = CuArray([1.0])
feat = CUDA.zeros(Float64, nb * d_in); featb = CUDA.zeros(Float64, nb * d_in)
hs = [CUDA.zeros(Float64, nb * n_h) for _ in 1:6]
function draw!(x0, x1, tt, nb)
    randn!(x0); rand!(tt)
    ang = (2pi / 8) .* floor.(CUDA.rand(Float64, nb) .* 8.0)
    noise = CUDA.randn(Float64, 2nb)
    @views x1[1:2:end] .= ring .* cos.(ang) .+ sigma .* noise[1:2:end]
    @views x1[2:2:end] .= ring .* sin.(ang) .+ sigma .* noise[2:2:end]
    return nothing
end
function metrics(xh)
    centers = [(ring * cos(2pi * m / 8), ring * sin(2pi * m / 8)) for m in 0:7]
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
function train_run(seed)
    Random.seed!(seed); CUDA.seed!(seed)
    init = Dict{Symbol,Vector{Float64}}(:w1 => randn(n_h * d_in) ./ sqrt(d_in), :b1 => zeros(n_h), :w2 => randn(n_h * n_h) ./ sqrt(n_h), :b2 => zeros(n_h),
        :w3 => randn(n_h * n_h) ./ sqrt(n_h), :b3 => zeros(n_h), :w4 => 0.1 .* randn(2n_h) ./ sqrt(n_h), :b4 => zeros(2))
    W = Dict(k => CuArray(init[k]) for k in names)
    W0 = Dict(k => copy(W[k]) for k in names)
    Gr = Dict(k => CUDA.zeros(Float64, length(init[k])) for k in names)
    M1 = Dict(k => CUDA.zeros(Float64, length(init[k])) for k in names)
    M2 = Dict(k => CUDA.zeros(Float64, length(init[k])) for k in names)
    zero_adjoints!() = (for k in names; fill!(Gr[k], 0.0); end; fill!(gl, 0.0); fill!(glb, 1.0); fill!(x0b, 0.0); fill!(x1b, 0.0); fill!(ttb, 0.0); fill!(freqb, 0.0); fill!(featb, 0.0); for h in hs; fill!(h, 0.0); end)
    adjoint_step() = GB.fm_loss_b_cuda(gl, glb, x0, x0b, x1, x1b, tt, ttb, freq, freqb, W[:w1], Gr[:w1], W[:b1], Gr[:b1], W[:w2], Gr[:w2], W[:b2], Gr[:b2], W[:w3], Gr[:w3], W[:b3], Gr[:b3], W[:w4], Gr[:w4], W[:b4], Gr[:b4],
                                       scale, 0.0, feat, featb, hs[1], hs[2], hs[3], hs[4], hs[5], hs[6], n_h, nb, n_f)
    function adam!(step)
        lr = 2e-3 * (1.0 - 0.95 * (step - 1) / steps); c1 = 1.0 - 0.9^step; c2 = 1.0 - 0.999^step
        for k in names
            GA.adam_step_cuda(W[k], Gr[k], M1[k], M2[k], length(init[k]), lr, 0.9, 0.999, 1e-8, c1, c2)
        end
    end
    # warm-up (compile of the generated kernels), then the initial state again
    for s in 1:3; draw!(x0, x1, tt, nb); zero_adjoints!(); adjoint_step(); adam!(s); end
    CUDA.synchronize()
    for k in names; copyto!(W[k], W0[k]); fill!(M1[k], 0.0); fill!(M2[k], 0.0); end
    run = Dict{String,Any}("seed" => seed)
    curve = Any[]
    CUDA.synchronize(); t_start = time()
    for step in 1:steps
        draw!(x0, x1, tt, nb); zero_adjoints!(); adjoint_step(); adam!(step)
        if step == 1 || step % 500 == 0
            push!(curve, Dict("step" => step, "loss" => fin(Array(gl)[1])))
        end
    end
    CUDA.synchronize(); elapsed = time() - t_start
    run["train_seconds"] = elapsed; run["ms_per_step"] = 1000 * elapsed / steps; run["loss_curve"] = curve
    run["metrics_untrained"] = metrics(sample(W0)); run["metrics_trained"] = metrics(sample(W))
    if seed == seeds[1]
        # the parts of one step, median of 30 calls, each with a synchronization
        function part(f)
            for _ in 1:5; f(); CUDA.synchronize(); end
            ts = Float64[]
            for _ in 1:30
                CUDA.synchronize(); t = time_ns(); f(); CUDA.synchronize(); push!(ts, (time_ns() - t) / 1e6)
            end
            return median(ts)
        end
        parts = Dict{String,Any}()
        parts["draw_ms"] = part(() -> draw!(x0, x1, tt, nb))
        parts["reset_adjoints_ms"] = part(zero_adjoints!)
        parts["adjoint_ms"] = part(() -> (zero_adjoints!(); adjoint_step())) - parts["reset_adjoints_ms"]
        parts["adam_ms"] = part(() -> adam!(5000))
        run["parts"] = parts
    end
    return run
end
dx0 = CUDA.zeros(Float64, 2ns); dx1 = CUDA.zeros(Float64, 2ns); dtt = CUDA.zeros(Float64, ns)
draw!(dx0, dx1, dtt, ns)
res["metrics_data"] = metrics(Array(dx1))
res["stade_runs"] = [train_run(s) for s in seeds]
println(JSON3.write(res))
"""
open(joinpath(out, "TR2.json"), "w") do io; JSON3.write(io, Dict("input" => Dict("_script" => script, "_topology" => "gpu_v100"))); end
println("TR2 ", filesize(joinpath(out, "TR2.json")), " bytes")
