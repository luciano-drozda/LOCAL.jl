# make_block_job.jl: build a V100 job that times the CUDA adjoint of fm_loss under variants of the block-private seed rule.
# The variants are text patches of the generated CUDA file (STADE.jl is not changed):
#   base   the default (nthread_per_block = 256, private seed kernel needs 4 threads per element of a straight-line array)
#   b512   nthread_per_block = 512
#   b1024  nthread_per_block = 1024
#   rel256 the rule `4 * length(a) <= nthread_per_block` becomes `length(a) <= nthread_per_block` (one thread per element)
# Each variant runs once on zeroed gradients. The gradients are compared with base. The time is the median of REPS synchronized runs.
# The job prints one JSON line. Wrap the payload with ../contraction_gate/wrap_clean_ld.py before submitting.
# Run: julia make_block_job.jl OUT.json [NB NH NF]
include(joinpath(@__DIR__, "..", "..", "src", "STADE.jl"))
using JSON3
out = ARGS[1]
nb = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 65536
nh = length(ARGS) >= 3 ? parse(Int, ARGS[3]) : 128
nf = length(ARGS) >= 4 ? parse(Int, ARGS[4]) : 8
tmp = mktempdir()
here(f) = joinpath(@__DIR__, f)
adj = joinpath(tmp, "fm_loss_b.jl"); STADE.stade_adjoint_file(here("fm_loss.jl"), adj; keep_push_pop = false, fuse_ii_loops = true)
p = joinpath(tmp, "fm_loss_b_cuda.jl"); STADE.stade_cuda_file(adj, p)
cuda_text = read(p, String)
# every patch must change the text, or the variant measures nothing
variants = [
    ("base", cuda_text),
    ("b512", replace(cuda_text, "nthread_per_block = 256" => "nthread_per_block = 512")),
    ("b1024", replace(cuda_text, "nthread_per_block = 256" => "nthread_per_block = 1024")),
    ("rel256", replace(cuda_text, "4 * length(" => "length(")),
]
for (nm, t) in variants[2:end]
    t == cuda_text && error("patch $nm changed nothing")
end
mods = join(["module GV_$(nm)\n" * t * "\nend\n" for (nm, t) in variants], "\n")
names = join([":" * nm for (nm, _) in variants], ", ")
script = mods * """
using CUDA, JSON3, Random, Statistics
Random.seed!(2)
nb = $nb; n_h = $nh; n_f = $nf; d_in = 2 + 2 * n_f
P = Dict{Symbol,Vector{Float64}}(:x0 => randn(2nb), :x1 => randn(2nb), :tt => rand(nb), :freq => 2pi .* (1.0:n_f), :w1 => randn(n_h * d_in) ./ sqrt(d_in), :b1 => 0.3 .* randn(n_h),
    :w2 => randn(n_h * n_h) ./ sqrt(n_h), :b2 => 0.3 .* randn(n_h), :w3 => randn(n_h * n_h) ./ sqrt(n_h), :b3 => 0.3 .* randn(n_h), :w4 => randn(2n_h) ./ sqrt(n_h), :b4 => 0.3 .* randn(2))
scale = 1.0 / (2nb)
g = Dict(k => CuArray(v) for (k, v) in P)
gb = Dict(k => CUDA.zeros(Float64, length(v)) for (k, v) in P)
gl = CUDA.zeros(Float64, 1); glb = CuArray([1.0])
feat = CUDA.zeros(Float64, nb * d_in); featb = CUDA.zeros(Float64, nb * d_in)
hs = [CUDA.zeros(Float64, nb * n_h) for _ in 1:6]
function reset!()
    for k in keys(gb); fill!(gb[k], 0.0); end
    fill!(gl, 0.0); fill!(glb, 1.0); fill!(featb, 0.0)
    for h in hs; fill!(h, 0.0); end
end
mods = Dict(:base => GV_base, :b512 => GV_b512, :b1024 => GV_b1024, :rel256 => GV_rel256)
call(m) = m.fm_loss_b_cuda(gl, glb, g[:x0], gb[:x0], g[:x1], gb[:x1], g[:tt], gb[:tt], g[:freq], gb[:freq], g[:w1], gb[:w1], g[:b1], gb[:b1], g[:w2], gb[:w2], g[:b2], gb[:b2], g[:w3], gb[:w3], g[:b3], gb[:b3], g[:w4], gb[:w4], g[:b4], gb[:b4], scale, 0.0, feat, featb, hs[1], hs[2], hs[3], hs[4], hs[5], hs[6], n_h, nb, n_f)
res = Dict{String,Any}("device" => CUDA.name(CUDA.device()), "nb" => nb, "n_h" => n_h, "n_f" => n_f, "variants" => Dict{String,Any}())
ref = nothing
for nm in [$names]
    r = Dict{String,Any}()
    try
        m = mods[nm]
        reset!(); call(m); CUDA.synchronize()
        snap = Dict(k => Array(v) for (k, v) in gb)
        if ref === nothing
            global ref = snap
            r["max_rel_vs_base"] = 0.0
        else
            worst = 0.0
            for (k, v) in snap
                d = maximum(abs.(v .- ref[k])) / max(maximum(abs.(ref[k])), 1e-300)
                worst = max(worst, d)
            end
            r["max_rel_vs_base"] = worst
        end
        for _ in 1:3; reset!(); call(m); end
        CUDA.synchronize()
        ts = Float64[]
        for _ in 1:21
            reset!(); CUDA.synchronize()
            t = CUDA.@elapsed call(m)
            push!(ts, 1000 * t)
        end
        r["median_ms"] = median(ts); r["min_ms"] = minimum(ts); r["max_ms"] = maximum(ts)
    catch e
        r["error"] = first(sprint(showerror, e), 400)
    end
    res["variants"][string(nm)] = r
end
println(JSON3.write(res))
"""
open(out, "w") do io; JSON3.write(io, Dict("input" => Dict("_script" => script, "_topology" => "gpu_v100"))); end
println(basename(out), " ", filesize(out), " bytes")
