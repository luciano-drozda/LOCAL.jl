# make_step_mem_job.jl: build a V100 job that measures the GPU memory of one TRAINING step of the flow-matching model in JAX and in STADE (phase mem_step of
# ../../benchmark_plan_scaling_and_enzyme.md, memory protocol of ../stade_vs_jax/PROCEDURE.md section 4). It reads no time.
# The step is: draw a batch, reset the adjoint arrays, adjoint of fm_loss (STADE config C: keep_push_pop = false, fuse_ii_loops = true), Adam update. JAX: one jit function (fm_jax_train.py).
# STADE (one process, all cases, after a throwaway pass): settle (GC.gc and CUDA.reclaim twice), mem0, build the inputs, build the rest of the state, first step (compile), settle, 3 steps, read.
#   Readings: driver (CUDA.total_memory - CUDA.free_memory), live bytes (CUDA.used_memory), bytes that one step allocates (CUDA.@allocated), peak_exact = live + that (an upper bound).
#   Check M2: the live bytes after 10 steps and after LEAK steps. Control M1: 100 MB more on the device must raise the live bytes and the driver reading by about 100 MB.
# JAX (one subprocess for each case and label, before STADE touches the GPU): fm_mem_step.py with the labels J (default autotuning) and Ja0 (XLA_FLAGS=--xla_gpu_autotune_level=0).
# The job prints one JSON line. Wrap the payload with ../contraction_gate/wrap_clean_ld.py before the submission.
# Run: julia make_step_mem_job.jl OUT.json LEAK_STEPS [nb:n_h ...]   (default cases: 8192:128 65536:128 262144:128 8192:64 65536:256)
using Base64
include(joinpath(@__DIR__, "..", "..", "src", "STADE.jl"))
using JSON3
out = ARGS[1]
leak = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 10000
cases = length(ARGS) >= 3 ? ARGS[3:end] : ["8192:128", "65536:128", "262144:128", "8192:64", "65536:256"]
tmp = mktempdir()
here(f) = joinpath(@__DIR__, f)
cuda(src, name; kw...) = (p = joinpath(tmp, name * "_cuda.jl"); STADE.stade_cuda_file(src, p; kw...); read(p, String))
adj = joinpath(tmp, "fm_loss_b.jl"); STADE.stade_adjoint_file(here("fm_loss.jl"), adj; keep_push_pop = false, fuse_ii_loops = true)
stade_version = "v" * match(r"^version = \"([^\"]+)\""m, read(joinpath(@__DIR__, "..", "..", "Project.toml"), String)).captures[1]
py_train = base64encode(read(here("fm_jax_train.py"), String)); py_mem = base64encode(read(here("fm_mem_step.py"), String))
casestr = join(["\"" * c * "\"" for c in cases], ", ")
script = "module GB\n" * cuda(adj, "fm_loss_b") * "\nend\nmodule GA\n" * cuda(here("adam_step.jl"), "adam_step") * "\nend\n" * """
using CUDA, JSON3, Random, Statistics, Base64
res = Dict{String,Any}("stade_version" => "$stade_version", "leak_steps" => $leak, "cases" => [], "jax" => [])
cases = [(v = parse.(Int, split(s, ":")); (nb = v[1], n_h = v[2])) for s in [$casestr]]
# step 1: JAX first, so that this process holds no device memory yet. One subprocess for each case and label.
work = mktempdir()
write(joinpath(work, "fm_jax_train.py"), String(base64decode("$py_train"))); write(joinpath(work, "fm_mem_step.py"), String(base64decode("$py_mem")))
venv = get(ENV, "WORK", "") * "/stade_fw_venv/bin/python"
if isfile(venv)
    for c in cases, (label, flags) in (("J", ""), ("Ja0", "--xla_gpu_autotune_level=0"))
        try
            cmd = `env -u LD_LIBRARY_PATH XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_SKIP_CUDA_CONSTRAINTS_CHECK=1 XLA_FLAGS=\$flags \$venv \$(joinpath(work, "fm_mem_step.py")) \$(c.nb) \$(c.n_h) $leak \$label`
            o = IOBuffer(); e = IOBuffer()
            run(pipeline(cmd, stdout = o, stderr = e))
            lines = filter(!isempty, split(String(take!(o)), '\\n'))
            push!(res["jax"], JSON3.read(last(lines)))
        catch ex
            push!(res["jax"], Dict("label" => label, "nb" => c.nb, "n_h" => c.n_h, "error" => first(sprint(showerror, ex), 600)))
        end
    end
else
    res["jax_error"] = "no python at " * venv
end
# step 2: STADE
res["device"] = CUDA.name(CUDA.device()); res["cuda_version"] = string(CUDA.runtime_version()); res["driver_version"] = string(CUDA.driver_version())
names = (:w1, :b1, :w2, :b2, :w3, :b3, :w4, :b4)
n_f = 8; ring = 2.0; sigma = 0.1
drv_mb() = (CUDA.total_memory() - CUDA.free_memory()) / 1e6
live_mb() = CUDA.used_memory() / 1e6
settle() = (GC.gc(); CUDA.reclaim(); GC.gc(); CUDA.reclaim())
function draw!(x0, x1, tt, nb)
    randn!(x0); rand!(tt)
    ang = (2pi / 8) .* floor.(CUDA.rand(Float64, nb) .* 8.0)
    noise = CUDA.randn(Float64, 2nb)
    @views x1[1:2:end] .= ring .* cos.(ang) .+ sigma .* noise[1:2:end]
    @views x1[2:2:end] .= ring .* sin.(ang) .+ sigma .* noise[2:2:end]
    return nothing
end
# one case: returns the readings. The state is local, so it is free after the call.
function mem_case(nb, n_h, leak)
    d_in = 2 + 2 * n_f; scale = 1.0 / (2nb); steps = max(leak, 10)
    r = Dict{String,Any}("nb" => nb, "n_h" => n_h)
    settle(); mem0 = drv_mb(); live0 = live_mb(); r["mem0_driver_mb"] = mem0; r["live0_mb"] = live0
    # inputs: the weights and the batch
    init = Dict{Symbol,Vector{Float64}}(:w1 => randn(n_h * d_in) ./ sqrt(d_in), :b1 => zeros(n_h), :w2 => randn(n_h * n_h) ./ sqrt(n_h), :b2 => zeros(n_h),
        :w3 => randn(n_h * n_h) ./ sqrt(n_h), :b3 => zeros(n_h), :w4 => 0.1 .* randn(2n_h) ./ sqrt(n_h), :b4 => zeros(2))
    W = Dict(k => CuArray(init[k]) for k in names)
    freq = CuArray(2pi .* collect(1.0:n_f))
    x0 = CUDA.zeros(Float64, 2nb); x1 = CUDA.zeros(Float64, 2nb); tt = CUDA.zeros(Float64, nb)
    settle(); r["inputs_driver_mb"] = drv_mb() - mem0; r["inputs_live_mb"] = live_mb() - live0
    # the rest of the state: gradients, Adam moments, adjoint arrays, scratch arrays
    Gr = Dict(k => CUDA.zeros(Float64, length(init[k])) for k in names)
    M1 = Dict(k => CUDA.zeros(Float64, length(init[k])) for k in names)
    M2 = Dict(k => CUDA.zeros(Float64, length(init[k])) for k in names)
    x0b = CUDA.zeros(Float64, 2nb); x1b = CUDA.zeros(Float64, 2nb); ttb = CUDA.zeros(Float64, nb); freqb = CUDA.zeros(Float64, n_f)
    gl = CUDA.zeros(Float64, 1); glb = CuArray([1.0])
    feat = CUDA.zeros(Float64, nb * d_in); featb = CUDA.zeros(Float64, nb * d_in)
    hs = [CUDA.zeros(Float64, nb * n_h) for _ in 1:6]
    settle(); r["setup_driver_mb"] = drv_mb() - mem0; r["setup_live_mb"] = live_mb() - live0
    zero_adjoints!() = (for k in names; fill!(Gr[k], 0.0); end; fill!(gl, 0.0); fill!(glb, 1.0); fill!(x0b, 0.0); fill!(x1b, 0.0); fill!(ttb, 0.0); fill!(freqb, 0.0); fill!(featb, 0.0); for h in hs; fill!(h, 0.0); end)
    adjoint_step() = GB.fm_loss_b_cuda(gl, glb, x0, x0b, x1, x1b, tt, ttb, freq, freqb, W[:w1], Gr[:w1], W[:b1], Gr[:b1], W[:w2], Gr[:w2], W[:b2], Gr[:b2], W[:w3], Gr[:w3], W[:b3], Gr[:b3], W[:w4], Gr[:w4], W[:b4], Gr[:b4],
                                       scale, 0.0, feat, featb, hs[1], hs[2], hs[3], hs[4], hs[5], hs[6], n_h, nb, n_f)
    function adam!(step)
        lr = 2e-3 * (1.0 - 0.95 * (step - 1) / steps); c1 = 1.0 - 0.9^step; c2 = 1.0 - 0.999^step
        for k in names; GA.adam_step_cuda(W[k], Gr[k], M1[k], M2[k], length(init[k]), lr, 0.9, 0.999, 1e-8, c1, c2); end
    end
    one_step(s) = (draw!(x0, x1, tt, nb); zero_adjoints!(); adjoint_step(); adam!(s); nothing)
    r["first_step_s"] = @elapsed (one_step(1); CUDA.synchronize())
    settle()
    for s in 2:4; one_step(s); end
    CUDA.synchronize()
    r["after_driver_mb"] = drv_mb() - mem0; r["after_live_mb"] = live_mb() - live0
    # bytes that one step allocates (inside the generated launcher and the batch draw): the upper bound of the extra peak
    r["alloc_step_mb"] = CUDA.@allocated(one_step(5)) / 1e6; CUDA.synchronize()
    r["peak_exact_mb"] = r["after_live_mb"] + r["alloc_step_mb"]
    # check M2: live bytes after 10 and after leak steps (settled)
    for s in 6:10; one_step(s); end
    CUDA.synchronize(); settle(); r["live_10_mb"] = live_mb() - live0
    for s in 11:leak; one_step(s); end
    CUDA.synchronize(); settle(); r["live_leak_mb"] = live_mb() - live0; r["leak_steps"] = leak
    r["loss_finite"] = isfinite(Array(gl)[1])
    # control M1: 100 MB more
    a = live_mb(); d = drv_mb(); dummy = CUDA.zeros(Float64, 12_500_000); CUDA.synchronize()
    r["m1_live_growth_mb"] = live_mb() - a; r["m1_driver_growth_mb"] = drv_mb() - d
    dummy = nothing
    return r
end
# the throwaway pass loads the code and the libraries, so that their one-time memory is in mem0 of every case
mem_case(1024, 16, 10); settle()
for c in cases
    try
        push!(res["cases"], mem_case(c.nb, c.n_h, $leak))
    catch ex
        push!(res["cases"], Dict("nb" => c.nb, "n_h" => c.n_h, "error" => first(sprint(showerror, ex), 600)))
    end
    settle()
end
println(JSON3.write(res))
"""
open(out, "w") do io; JSON3.write(io, Dict("input" => Dict("_script" => script, "_topology" => "gpu_v100"))); end
println(out, " ", filesize(out), " bytes")
