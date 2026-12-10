# Builds the V100 job payloads of the flow-matching port into OUTDIR.
#   PF1, PF2, PF3: parity of the generated CUDA adjoint (width 3 to 5), HVP (3 to 5) and adjoint (8 to 12) against the CPU, from gen_gpu_parity.jl
#   PF5: CUDA sampler step and CUDA Adam step against the CPU kernels, at a small and at a large size
#   PF6: the CUDA adjoint at a large size (batch 65536, width 128, 8 frequencies): parity against the CPU adjoint, and time of the loss and of the adjoint
# Run: julia make_jobs.jl OUTDIR PARITY_DIR_35 PARITY_DIR_812      (the two directories come from gen_gpu_parity.jl)
include(joinpath(@__DIR__, "..", "..", "src", "STADE.jl"))
using JSON3
out = ARGS[1]; mkpath(out)
payload(name, script) = open(joinpath(out, name * ".json"), "w") do io; JSON3.write(io, Dict("input" => Dict("_script" => script, "_topology" => "gpu_v100"))); end
payload("PF1", read(joinpath(ARGS[2], "parity_adjoint.jl"), String))
payload("PF2", read(joinpath(ARGS[2], "parity_hvp.jl"), String))
payload("PF3", read(joinpath(ARGS[3], "parity_adjoint.jl"), String))

tmp = mktempdir()
cuda(src, name; kw...) = (p = joinpath(tmp, name * "_cuda.jl"); STADE.stade_cuda_file(src, p; kw...); read(p, String))
here(f) = joinpath(@__DIR__, f)
# the CPU adjoint (GPU flags: no stacks) as plain Julia
adj = joinpath(tmp, "fm_loss_b.jl"); STADE.stade_adjoint_file(here("fm_loss.jl"), adj; keep_push_pop = false, fuse_ii_loops = true)
adj_text = read(adj, String)
adj_cuda = cuda(adj, "fm_loss_b")
sample_cuda = cuda(here("fm_sample_step.jl"), "fm_sample_step")
adam_cuda = cuda(here("adam_step.jl"), "adam_step")
wrap(modname, text) = "module $modname\n" * text * "\nend\n"

# PF5: primal parity of the sampler step and the Adam step
pf5 = wrap("GS", sample_cuda) * wrap("GA", adam_cuda) *
      wrap("CS", read(here("fm_sample_step.jl"), String)) * wrap("CA", read(here("adam_step.jl"), String)) * """
using CUDA, JSON3, Random
Random.seed!(1)
function sampler_case(nb, n_h, n_f)
    d_in = 2 + 2 * n_f
    P = (freq = 2pi .* (1.0:n_f), w1 = randn(n_h * d_in) ./ sqrt(d_in), b1 = 0.3 .* randn(n_h), w2 = randn(n_h * n_h) ./ sqrt(n_h), b2 = 0.3 .* randn(n_h),
         w3 = randn(n_h * n_h) ./ sqrt(n_h), b3 = 0.3 .* randn(n_h), w4 = randn(2 * n_h) ./ sqrt(n_h), b4 = 0.3 .* randn(2))
    x = randn(2 * nb); t0 = 0.37; dt = 0.05
    xn_cpu = zeros(2 * nb)
    CS.fm_sample_step(xn_cpu, x, t0, dt, P.freq, P.w1, P.b1, P.w2, P.b2, P.w3, P.b3, P.w4, P.b4, zeros(nb * d_in), zeros(nb * n_h), zeros(nb * n_h), zeros(nb * n_h), n_h, nb, n_f)
    g(a) = CuArray(a)
    xn = CUDA.zeros(Float64, 2 * nb)
    GS.fm_sample_step_cuda(xn, g(x), t0, dt, g(P.freq), g(P.w1), g(P.b1), g(P.w2), g(P.b2), g(P.w3), g(P.b3), g(P.w4), g(P.b4), CUDA.zeros(Float64, nb * d_in), CUDA.zeros(Float64, nb * n_h), CUDA.zeros(Float64, nb * n_h), CUDA.zeros(Float64, nb * n_h), n_h, nb, n_f)
    CUDA.synchronize()
    err = maximum(abs.(Array(xn) .- xn_cpu)) / (maximum(abs.(xn_cpu)) + 1e-300)
    changed = count(!=(0.0), Array(xn))
    return (nb = nb, n_h = n_h, n_f = n_f, rel_err = err, elements_changed = changed)
end
function adam_case(n)
    p = randn(n); g = randn(n); m = randn(n); v = abs.(randn(n))
    pc, mc, vc = copy(p), copy(m), copy(v)
    CA.adam_step(pc, g, mc, vc, n, 1e-3, 0.9, 0.999, 1e-8, 0.271, 0.002997)
    pg, gg, mg, vg = CuArray(p), CuArray(g), CuArray(m), CuArray(v)
    GA.adam_step_cuda(pg, gg, mg, vg, n, 1e-3, 0.9, 0.999, 1e-8, 0.271, 0.002997)
    CUDA.synchronize()
    err = max(maximum(abs.(Array(pg) .- pc)), maximum(abs.(Array(mg) .- mc)), maximum(abs.(Array(vg) .- vc))) / maximum(abs.(pc))
    return (n = n, rel_err = err, elements_changed = count(Array(pg) .!= p))
end
cases = [sampler_case(1000, 32, 4), sampler_case(65536, 128, 8)]
acases = [adam_case(1000), adam_case(1_000_000)]
ok = all(c.rel_err < 1e-12 && c.elements_changed > 0 for c in vcat(collect(cases), collect(acases)))
println(JSON3.write(Dict("ok" => ok, "device" => CUDA.name(CUDA.device()), "sampler" => cases, "adam" => acases)))
"""
payload("PF5", pf5)

# PF6: the CUDA adjoint at a large size, parity against the CPU adjoint and timing
pf6 = wrap("GB", adj_cuda) * wrap("CB", adj_text) * """
using CUDA, JSON3, Random
Random.seed!(2)
nb = 65536; n_h = 128; n_f = 8; d_in = 2 + 2 * n_f
P = Dict{Symbol,Vector{Float64}}(:x0 => randn(2nb), :x1 => randn(2nb), :tt => rand(nb), :freq => 2pi .* (1.0:n_f), :w1 => randn(n_h * d_in) ./ sqrt(d_in), :b1 => 0.3 .* randn(n_h),
    :w2 => randn(n_h * n_h) ./ sqrt(n_h), :b2 => 0.3 .* randn(n_h), :w3 => randn(n_h * n_h) ./ sqrt(n_h), :b3 => 0.3 .* randn(n_h), :w4 => randn(2n_h) ./ sqrt(n_h), :b4 => 0.3 .* randn(2))
order = (:x0, :x1, :tt, :freq, :w1, :b1, :w2, :b2, :w3, :b3, :w4, :b4)
scale = 1.0 / (2nb)
# CPU adjoint
cpu = Dict(k => copy(v) for (k, v) in P); cpub = Dict(k => zeros(length(v)) for (k, v) in P)
loss = zeros(1); lossb = [1.0]
t_cpu = @elapsed CB.fm_loss_b(loss, lossb, cpu[:x0], cpub[:x0], cpu[:x1], cpub[:x1], cpu[:tt], cpub[:tt], cpu[:freq], cpub[:freq], cpu[:w1], cpub[:w1], cpu[:b1], cpub[:b1], cpu[:w2], cpub[:w2], cpu[:b2], cpub[:b2], cpu[:w3], cpub[:w3], cpu[:b3], cpub[:b3], cpu[:w4], cpub[:w4], cpu[:b4], cpub[:b4], scale, 0.0, zeros(nb * d_in), zeros(nb * d_in), zeros(nb * n_h), zeros(nb * n_h), zeros(nb * n_h), zeros(nb * n_h), zeros(nb * n_h), zeros(nb * n_h), n_h, nb, n_f)
# GPU adjoint
g = Dict(k => CuArray(v) for (k, v) in P); gb = Dict(k => CUDA.zeros(Float64, length(v)) for (k, v) in P)
gl = CUDA.zeros(Float64, 1); glb = CuArray([1.0])
feat = CUDA.zeros(Float64, nb * d_in); featb = CUDA.zeros(Float64, nb * d_in)
hs = [CUDA.zeros(Float64, nb * n_h) for _ in 1:6]
call_adj() = GB.fm_loss_b_cuda(gl, glb, g[:x0], gb[:x0], g[:x1], gb[:x1], g[:tt], gb[:tt], g[:freq], gb[:freq], g[:w1], gb[:w1], g[:b1], gb[:b1], g[:w2], gb[:w2], g[:b2], gb[:b2], g[:w3], gb[:w3], g[:b3], gb[:b3], g[:w4], gb[:w4], g[:b4], gb[:b4], scale, 0.0, feat, featb, hs[1], hs[2], hs[3], hs[4], hs[5], hs[6], n_h, nb, n_f)
call_adj(); CUDA.synchronize()
errs = Dict(string(k) => maximum(abs.(Array(gb[k]) .- cpub[k])) / (maximum(abs.(cpub[k])) + 1e-300) for k in order)
changed = sum(count(!=(0.0), Array(gb[k])) for k in order)
loss_err = abs(Array(gl)[1] - loss[1]) / abs(loss[1])
# timing: the adjoint accumulates into the shadows, which does not change the work
function median_ms(f, reps)
    for _ in 1:3; f(); end
    CUDA.synchronize()
    ts = Float64[]
    for _ in 1:reps
        t = CUDA.@elapsed f()
        push!(ts, 1000 * t)
    end
    sort!(ts); return ts[div(length(ts) + 1, 2)]
end
adj_ms = median_ms(call_adj, 20)
call_loss() = (fill!(gl, 0.0); GB.fm_loss_cuda(gl, g[:x0], g[:x1], g[:tt], g[:freq], g[:w1], g[:b1], g[:w2], g[:b2], g[:w3], g[:b3], g[:w4], g[:b4], scale, feat, hs[1], hs[2], hs[3], n_h, nb, n_f))
loss_ms = median_ms(call_loss, 20)
flops_fwd = 2.0 * nb * (d_in * n_h + 2 * n_h * n_h + 2 * n_h)
ok = maximum(values(errs)) < 1e-9 && loss_err < 1e-9 && changed > 0
println(JSON3.write(Dict("ok" => ok, "device" => CUDA.name(CUDA.device()), "nb" => nb, "n_h" => n_h, "n_f" => n_f, "max_rel_err_by_array" => errs, "loss_rel_err" => loss_err,
    "elements_changed" => changed, "adjoint_ms" => adj_ms, "loss_ms" => loss_ms, "forward_gflop" => flops_fwd / 1e9, "adjoint_tflops_if_3x_forward" => 3 * flops_fwd / (adj_ms / 1000) / 1e12,
    "cpu_adjoint_seconds_with_compile" => t_cpu)))
"""
payload("PF6", pf6)
for n in ("PF1", "PF2", "PF3", "PF5", "PF6"); println(n, " ", filesize(joinpath(out, n * ".json")), " bytes"); end
