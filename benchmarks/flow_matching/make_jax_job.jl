# make_jax_job.jl: build a V100 job that times the gradient of the flow-matching loss in STADE (CUDA adjoint, v0.10.5 or later; the job records the version of Project.toml) and in JAX (float64).
# JAX runs first, in a subprocess of the virtualenv $WORK/stade_fw_venv (the one of ../stade_vs_jax/cluster/setup_jax_venv.sh), so that Julia holds no device memory yet.
# Both frameworks use the same timer: host clock around one call and a device synchronization, 5 warm-up calls, 30 timed calls, median.
# STADE resets its gradient buffers before each call, outside the timer. JAX needs no reset.
# The first case uses the same inputs in both (Julia writes them, JAX reads them). The job compares the JAX gradients with the STADE gradients on that case.
# JAX gradients: all 12 inputs (the independents of STADE: grad_all) and the 8 weights only (grad_weights, what a training step needs).
# The job prints one JSON line. Wrap the payload with ../contraction_gate/wrap_clean_ld.py before submitting.
# Run: julia make_jax_job.jl OUT.json [nb:n_h:n_f ...]   (default: 8192:64:8 65536:128:8 262144:128:8 65536:256:8)
using Base64
include(joinpath(@__DIR__, "..", "..", "src", "STADE.jl"))
using JSON3
out = ARGS[1]
cases = length(ARGS) >= 2 ? ARGS[2:end] : ["8192:64:8", "65536:128:8", "262144:128:8", "65536:256:8"]
tmp = mktempdir()
here(f) = joinpath(@__DIR__, f)
adj = joinpath(tmp, "fm_loss_b.jl"); STADE.stade_adjoint_file(here("fm_loss.jl"), adj; keep_push_pop = false, fuse_ii_loops = true)
p = joinpath(tmp, "fm_loss_b_cuda.jl"); STADE.stade_cuda_file(adj, p)
cuda_text = read(p, String)
py64 = base64encode(read(here("fm_jax.py"), String))
stade_version = "v" * match(r"^version = \"([^\"]+)\""m, read(joinpath(@__DIR__, "..", "..", "Project.toml"), String)).captures[1]
casestr = join(["\"" * c * "\"" for c in cases], ", ")
script = "module GB\n" * cuda_text * "\nend\n" * """
using CUDA, JSON3, Random, Statistics, Base64
res = Dict{String,Any}("stade_version" => "$stade_version", "cases" => [])
function parsecase(s); v = parse.(Int, split(s, ":")); return (nb = v[1], n_h = v[2], n_f = v[3]); end
function draw(c, seed)
    Random.seed!(seed)
    nb, n_h, n_f = c.nb, c.n_h, c.n_f; d_in = 2 + 2 * n_f
    return [:x0 => randn(2nb), :x1 => randn(2nb), :tt => rand(nb), :freq => 2pi .* collect(1.0:n_f), :w1 => randn(n_h * d_in) ./ sqrt(d_in), :b1 => 0.3 .* randn(n_h),
        :w2 => randn(n_h * n_h) ./ sqrt(n_h), :b2 => 0.3 .* randn(n_h), :w3 => randn(n_h * n_h) ./ sqrt(n_h), :b3 => 0.3 .* randn(n_h), :w4 => randn(2n_h) ./ sqrt(n_h), :b4 => 0.3 .* randn(2)]
end
names = ["x0", "x1", "tt", "freq", "w1", "b1", "w2", "b2", "w3", "b3", "w4", "b4"]
cases = parsecase.([$casestr])
# step 1: the inputs of the first case on disk, then JAX (before any device allocation of this process)
work = mktempdir(); indir = joinpath(work, "in"); outdir = joinpath(work, "out"); mkpath(indir); mkpath(outdir)
for (k, v) in draw(cases[1], 2); write(joinpath(indir, string(k) * ".bin"), v); end
pyfile = joinpath(work, "fm_jax.py"); write(pyfile, String(base64decode("$py64")))
venv = get(ENV, "WORK", "") * "/stade_fw_venv/bin/python"
jaxres = nothing
if isfile(venv)
    try
        cmd = `env -u LD_LIBRARY_PATH XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_SKIP_CUDA_CONSTRAINTS_CHECK=1 \$venv \$pyfile \$indir \$outdir \$(["\$(c.nb):\$(c.n_h):\$(c.n_f)" for c in cases])`
        o = IOBuffer(); e = IOBuffer()
        run(pipeline(cmd, stdout = o, stderr = e))
        lines = filter(!isempty, split(String(take!(o)), '\\n'))
        global jaxres = JSON3.read(last(lines))
    catch ex
        res["jax_error"] = first(sprint(showerror, ex), 600)
    end
else
    res["jax_error"] = "no python at " * venv
end
res["jax"] = jaxres === nothing ? nothing : Dict("version" => jaxres.jax, "devices" => collect(jaxres.devices))
# step 2: STADE
res["device"] = CUDA.name(CUDA.device())
function medtime(f, reset!; warm = 5, reps = 30)
    for _ in 1:warm; reset!(); f(); CUDA.synchronize(); end
    ts = Float64[]
    for _ in 1:reps
        reset!(); CUDA.synchronize()
        t = time_ns(); f(); CUDA.synchronize()
        push!(ts, (time_ns() - t) / 1e6)
    end
    sort!(ts)
    return Dict("median_ms" => median(ts), "min_ms" => ts[1], "q1_ms" => quantile(ts, 0.25), "q3_ms" => quantile(ts, 0.75), "n" => length(ts))
end
for (ci, c) in enumerate(cases)
    nb, n_h, n_f = c.nb, c.n_h, c.n_f; d_in = 2 + 2 * n_f
    r = Dict{String,Any}("nb" => nb, "n_h" => n_h, "n_f" => n_f)
    try
        P = ci == 1 ? draw(c, 2) : draw(c, 10 + ci)
        scale = 1.0 / (2nb)
        g = Dict(k => CuArray(v) for (k, v) in P); gb = Dict(k => CUDA.zeros(Float64, length(v)) for (k, v) in P)
        gl = CUDA.zeros(Float64, 1); glb = CuArray([1.0])
        feat = CUDA.zeros(Float64, nb * d_in); featb = CUDA.zeros(Float64, nb * d_in)
        hs = [CUDA.zeros(Float64, nb * n_h) for _ in 1:6]
        reset!() = (for k in keys(gb); fill!(gb[k], 0.0); end; fill!(gl, 0.0); fill!(glb, 1.0); fill!(featb, 0.0); for h in hs; fill!(h, 0.0); end)
        call_adj() = GB.fm_loss_b_cuda(gl, glb, g[:x0], gb[:x0], g[:x1], gb[:x1], g[:tt], gb[:tt], g[:freq], gb[:freq], g[:w1], gb[:w1], g[:b1], gb[:b1], g[:w2], gb[:w2], g[:b2], gb[:b2], g[:w3], gb[:w3], g[:b3], gb[:b3], g[:w4], gb[:w4], g[:b4], gb[:b4], scale, 0.0, feat, featb, hs[1], hs[2], hs[3], hs[4], hs[5], hs[6], n_h, nb, n_f)
        call_loss() = GB.fm_loss_cuda(gl, g[:x0], g[:x1], g[:tt], g[:freq], g[:w1], g[:b1], g[:w2], g[:b2], g[:w3], g[:b3], g[:w4], g[:b4], scale, feat, hs[1], hs[2], hs[3], n_h, nb, n_f)
        reset!(); call_adj(); CUDA.synchronize()
        if ci == 1 && jaxres !== nothing
            worst = Dict{String,Float64}()
            for n in names
                ja = reinterpret(Float64, read(joinpath(outdir, n * ".grad.bin")))
                sa = Array(gb[Symbol(n)])
                worst[n] = maximum(abs.(sa .- ja)) / max(maximum(abs.(ja)), 1e-300)
            end
            r["max_rel_vs_jax"] = maximum(values(worst)); r["rel_vs_jax"] = worst
            r["loss_stade_adjoint"] = Array(gl)[1]; r["loss_jax"] = jaxres.cases[1].loss
        end
        r["adjoint"] = medtime(call_adj, reset!)
        r["primal"] = medtime(call_loss, reset!)
        g = nothing; gb = nothing; hs = nothing; feat = nothing; featb = nothing; GC.gc(); CUDA.reclaim()
    catch ex
        r["error"] = first(sprint(showerror, ex), 600)
    end
    if jaxres !== nothing && ci <= length(jaxres.cases)
        j = jaxres.cases[ci]
        r["jax_primal"] = j.primal; r["jax_grad_all"] = j.grad_all; r["jax_grad_weights"] = j.grad_weights
    end
    push!(res["cases"], r)
end
println(JSON3.write(res))
"""
open(out, "w") do io; JSON3.write(io, Dict("input" => Dict("_script" => script, "_topology" => "gpu_v100"))); end
println(basename(out), " ", filesize(out), " bytes")
