# make_train_variants_job.jl: build job TR3 (or TR4, see below), a V100 comparison of four variants of the STADE training step on the toy task of TR1 and TR2, with a JAX reference in the same job.
#   V0: as in TR2 (full reset of the adjoint arrays, default cuBLAS work threshold 6.7e7)
#   V1: lean reset. The caller resets only the gradient arrays, the loss, its seed and the adjoint of the input features. The six scratch arrays and the adjoints of x0, x1, tt and freq are not reset.
#   V2: cuBLAS work threshold 4e6 (`cublas = 4_000_000` in stade_cuda_file), full reset
#   V3: V1 and V2 together
# Each variant trains seed 7 for 10000 steps (batch 8192, width 128) and reports the time per step, the parts of the step and the sample metrics.
# The job checks the gradients: three consecutive adjoint calls on one fixed batch with V0, V1 and V2 give the same gradients (lean reset starts each call from the dirty state of the call before).
# JAX (fm_jax_train.py, seed 7) runs first in the same job as a reference.
# With the fifth argument `timing` the job is TR4 instead: no 10000-step training. It times the four variants in rotating blocks of 500 steps (10 rounds, each variant in each position)
# and reports the median, the minimum and the spread of the time per step. TR3 showed an order effect and a spread of 10 % in the time of the same adjoint kernel, so a single run per variant is not enough.
# Run: julia make_train_variants_job.jl OUTDIR [NB N_H STEPS [timing]]    (wrap the job with ../contraction_gate/wrap_clean_ld.py before the submission)
using Base64
include(joinpath(@__DIR__, "..", "..", "src", "STADE.jl"))
using JSON3
out = ARGS[1]; mkpath(out)
nb = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 8192
nh = length(ARGS) >= 3 ? parse(Int, ARGS[3]) : 128
steps = length(ARGS) >= 4 ? parse(Int, ARGS[4]) : 10000
timing_mode = length(ARGS) >= 5 && ARGS[5] == "timing"
jobname = timing_mode ? "TR4" : "TR3"
tmp = mktempdir()
here(f) = joinpath(@__DIR__, f)
cuda(src, name; kw...) = (p = joinpath(tmp, name * "_cuda.jl"); STADE.stade_cuda_file(src, p; kw...); read(p, String))
adj = joinpath(tmp, "fm_loss_b.jl"); STADE.stade_adjoint_file(here("fm_loss.jl"), adj; keep_push_pop = false, fuse_ii_loops = true)
stade_version = "v" * match(r"^version = \"([^\"]+)\""m, read(joinpath(@__DIR__, "..", "..", "Project.toml"), String)).captures[1]
py64 = base64encode(read(here("fm_jax_train.py"), String))
script = "module GB0\n" * cuda(adj, "fm_loss_b0") * "\nend\nmodule GB1\n" * cuda(adj, "fm_loss_b1"; cublas = 4_000_000) * "\nend\nmodule GS\n" * cuda(here("fm_sample_step.jl"), "fm_sample_step") * "\nend\nmodule GA\n" * cuda(here("adam_step.jl"), "adam_step") * "\nend\n" * """
using CUDA, JSON3, Random, Statistics, Base64
nb = $nb; n_h = $nh; n_f = 8; d_in = 2 + 2 * n_f; steps = $steps; seed = 7
res = Dict{String,Any}("stade_version" => "$stade_version", "nb" => nb, "n_h" => n_h, "steps" => steps, "seed" => seed)
# JAX first, before this process holds device memory
work = mktempdir()
pyfile = joinpath(work, "fm_jax_train.py"); write(pyfile, String(base64decode("$py64")))
venv = get(ENV, "WORK", "") * "/stade_fw_venv/bin/python"
if isfile(venv)
    try
        cmd = `env -u LD_LIBRARY_PATH XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_SKIP_CUDA_CONSTRAINTS_CHECK=1 \$venv \$pyfile \$nb \$n_h \$steps \$seed`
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
res["device"] = CUDA.name(CUDA.device()); res["cuda_version"] = string(CUDA.runtime_version())
names = (:w1, :b1, :w2, :b2, :w3, :b3, :w4, :b4)
freq = CuArray(2pi .* collect(1.0:n_f))
scale = 1.0 / (2nb)
fin(x) = isfinite(x) ? x : -1.0   # JSON has no NaN: -1 marks a value that is not finite
ring = 2.0; sigma = 0.1
function draw!(x0, x1, tt)
    randn!(x0); rand!(tt)
    ang = (2pi / 8) .* floor.(CUDA.rand(Float64, nb) .* 8.0)
    noise = CUDA.randn(Float64, 2nb)
    @views x1[1:2:end] .= ring .* cos.(ang) .+ sigma .* noise[1:2:end]
    @views x1[2:2:end] .= ring .* sin.(ang) .+ sigma .* noise[2:2:end]
    return nothing
end
function make_init()
    return Dict{Symbol,Vector{Float64}}(:w1 => randn(n_h * d_in) ./ sqrt(d_in), :b1 => zeros(n_h), :w2 => randn(n_h * n_h) ./ sqrt(n_h), :b2 => zeros(n_h),
        :w3 => randn(n_h * n_h) ./ sqrt(n_h), :b3 => zeros(n_h), :w4 => 0.1 .* randn(2n_h) ./ sqrt(n_h), :b4 => zeros(2))
end
function make_state(init)
    W = Dict(k => CuArray(init[k]) for k in names)
    z(n) = CUDA.zeros(Float64, n)
    return (W = W, W0 = Dict(k => copy(W[k]) for k in names), Gr = Dict(k => z(length(init[k])) for k in names), M1 = Dict(k => z(length(init[k])) for k in names), M2 = Dict(k => z(length(init[k])) for k in names),
            x0 = z(2nb), x1 = z(2nb), tt = z(nb), x0b = z(2nb), x1b = z(2nb), ttb = z(nb), freqb = z(n_f), gl = z(1), glb = CuArray([1.0]), feat = z(nb * d_in), featb = z(nb * d_in),
            hs = [z(nb * n_h) for _ in 1:6], init = init)
end
function reset!(S, lean)
    for k in names; fill!(S.Gr[k], 0.0); end
    fill!(S.gl, 0.0); fill!(S.glb, 1.0); fill!(S.featb, 0.0)
    if !lean
        fill!(S.x0b, 0.0); fill!(S.x1b, 0.0); fill!(S.ttb, 0.0); fill!(S.freqb, 0.0)
        for h in S.hs; fill!(h, 0.0); end
    end
    return nothing
end
adjoint!(M, S) = M.fm_loss_b_cuda(S.gl, S.glb, S.x0, S.x0b, S.x1, S.x1b, S.tt, S.ttb, freq, S.freqb, S.W[:w1], S.Gr[:w1], S.W[:b1], S.Gr[:b1], S.W[:w2], S.Gr[:w2], S.W[:b2], S.Gr[:b2], S.W[:w3], S.Gr[:w3], S.W[:b3], S.Gr[:b3], S.W[:w4], S.Gr[:w4], S.W[:b4], S.Gr[:b4],
                                  scale, 0.0, S.feat, S.featb, S.hs[1], S.hs[2], S.hs[3], S.hs[4], S.hs[5], S.hs[6], n_h, nb, n_f)
function adam!(S, step)
    lr = 2e-3 * (1.0 - 0.95 * (step - 1) / steps); c1 = 1.0 - 0.9^step; c2 = 1.0 - 0.999^step
    for k in names
        GA.adam_step_cuda(S.W[k], S.Gr[k], S.M1[k], S.M2[k], length(S.init[k]), lr, 0.9, 0.999, 1e-8, c1, c2)
    end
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
function median_ms(f)
    for _ in 1:5; f(); CUDA.synchronize(); end
    ts = Float64[]
    for _ in 1:30
        CUDA.synchronize(); t = time_ns(); f(); CUDA.synchronize(); push!(ts, (time_ns() - t) / 1e6)
    end
    return median(ts)
end
function train_variant(label, M, lean)
    Random.seed!(seed); CUDA.seed!(seed)
    S = make_state(make_init())
    # warm-up (compile), then the initial state again
    for s in 1:3; draw!(S.x0, S.x1, S.tt); reset!(S, false); adjoint!(M, S); adam!(S, s); end
    CUDA.synchronize()
    for k in names; copyto!(S.W[k], S.W0[k]); fill!(S.M1[k], 0.0); fill!(S.M2[k], 0.0); end
    run = Dict{String,Any}("label" => label, "lean_reset" => lean)
    curve = Any[]
    CUDA.synchronize(); t_start = time()
    for step in 1:steps
        draw!(S.x0, S.x1, S.tt); reset!(S, lean); adjoint!(M, S); adam!(S, step)
        if step == 1 || step % 500 == 0
            push!(curve, Dict("step" => step, "loss" => fin(Array(S.gl)[1])))
        end
    end
    CUDA.synchronize(); elapsed = time() - t_start
    run["train_seconds"] = elapsed; run["ms_per_step"] = 1000 * elapsed / steps; run["loss_curve"] = curve
    run["metrics_trained"] = metrics(sample(S.W))
    run["parts"] = Dict("draw_ms" => median_ms(() -> draw!(S.x0, S.x1, S.tt)), "reset_ms" => median_ms(() -> reset!(S, lean)), "adjoint_ms" => median_ms(() -> adjoint!(M, S)), "adam_ms" => median_ms(() -> adam!(S, 5000)))
    return run
end
# gradient check: three consecutive calls on one fixed batch
function grad_check()
    Random.seed!(seed); CUDA.seed!(seed)
    init = make_init()
    A = make_state(init); B = make_state(init); C = make_state(init)
    draw!(A.x0, A.x1, A.tt)
    for S in (B, C); copyto!(S.x0, A.x0); copyto!(S.x1, A.x1); copyto!(S.tt, A.tt); end
    reldiff(X, Y) = maximum(maximum(abs.(Array(X.Gr[k]) .- Array(Y.Gr[k]))) / max(maximum(abs.(Array(X.Gr[k]))), 1e-300) for k in names)
    out = Any[]
    for call in 1:3
        reset!(A, false); adjoint!(GB0, A)
        reset!(B, true); adjoint!(GB0, B)
        reset!(C, false); adjoint!(GB1, C)
        CUDA.synchronize()
        push!(out, Dict("call" => call, "lean_vs_full" => reldiff(A, B), "lowthreshold_vs_default" => reldiff(A, C), "loss_full" => Array(A.gl)[1], "loss_lean" => Array(B.gl)[1], "loss_low" => Array(C.gl)[1]))
    end
    return out
end
res["gradient_check"] = try; grad_check(); catch e; sprint(showerror, e); end
res["variants"] = Any[]
for (label, M, lean) in (("V0", GB0, false), ("V1", GB0, true), ("V2", GB1, false), ("V3", GB1, true))
    try; push!(res["variants"], train_variant(label, M, lean)); catch e; push!(res["variants"], Dict("label" => label, "error" => sprint(showerror, e))); end
end
println(JSON3.write(res))
"""
timing_tail = """
# TR4: the four variants in rotating blocks of 500 steps
vs = (("V0", GB0, false), ("V1", GB0, true), ("V2", GB1, false), ("V3", GB1, true))
Random.seed!(seed); CUDA.seed!(seed)
states = [make_state(make_init()) for _ in vs]
for (i, (label, M, lean)) in enumerate(vs)
    S = states[i]
    for s in 1:5; draw!(S.x0, S.x1, S.tt); reset!(S, lean); adjoint!(M, S); adam!(S, s); end
end
CUDA.synchronize()
block = 500; rounds = 10
times = Dict(l => Float64[] for (l, _, _) in vs); positions = Dict(l => Int[] for (l, _, _) in vs)
for r in 1:rounds
    order = [mod1(i + r - 1, length(vs)) for i in 1:length(vs)]
    for (pos, i) in enumerate(order)
        label, M, lean = vs[i]; S = states[i]
        CUDA.synchronize(); t0 = time()
        for step in 1:block; draw!(S.x0, S.x1, S.tt); reset!(S, lean); adjoint!(M, S); adam!(S, 100 + step); end
        CUDA.synchronize()
        push!(times[label], 1000 * (time() - t0) / block); push!(positions[label], pos)
    end
end
res["timing"] = [Dict("label" => l, "median_ms_per_step" => median(times[l]), "min_ms_per_step" => minimum(times[l]), "max_ms_per_step" => maximum(times[l]), "blocks_ms_per_step" => times[l], "positions" => positions[l]) for (l, _, _) in vs]
println(JSON3.write(res))
"""
if timing_mode
    # replace the training loop of the script by the timing loop
    i = findfirst("res[\"variants\"] = Any[]", script)
    script = script[1:first(i)-1] * timing_tail
end
open(joinpath(out, jobname * ".json"), "w") do io; JSON3.write(io, Dict("input" => Dict("_script" => script, "_topology" => "gpu_v100"))); end
println(jobname, " ", filesize(joinpath(out, jobname * ".json")), " bytes")
