# make_profile_job.jl: build job PF9, a V100 profile of the CUDA adjoint and of the CUDA loss at the PF6 size.
# The job prints one JSON line with the device time per kernel (summed from CUDA.@profile records, per run).
# Name the job PF-something: the login-node poller ignored jobs named PROF*.
# Run: julia make_profile_job.jl OUTDIR [NB NH NF]
include(joinpath(@__DIR__, "..", "..", "src", "STADE.jl"))
using JSON3
out = ARGS[1]; mkpath(out)
nb = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 65536
nh = length(ARGS) >= 3 ? parse(Int, ARGS[3]) : 128
nf = length(ARGS) >= 4 ? parse(Int, ARGS[4]) : 8
tmp = mktempdir()
here(f) = joinpath(@__DIR__, f)
adj = joinpath(tmp, "fm_loss_b.jl"); STADE.stade_adjoint_file(here("fm_loss.jl"), adj; keep_push_pop = false, fuse_ii_loops = true)
p = joinpath(tmp, "fm_loss_b_cuda.jl"); STADE.stade_cuda_file(adj, p)
cuda_text = read(p, String)
script = "module GB\n" * cuda_text * "\nend\n" * """
using CUDA, JSON3, Random
Random.seed!(2)
nb = $nb; n_h = $nh; n_f = $nf; d_in = 2 + 2 * n_f
P = Dict{Symbol,Vector{Float64}}(:x0 => randn(2nb), :x1 => randn(2nb), :tt => rand(nb), :freq => 2pi .* (1.0:n_f), :w1 => randn(n_h * d_in) ./ sqrt(d_in), :b1 => 0.3 .* randn(n_h),
    :w2 => randn(n_h * n_h) ./ sqrt(n_h), :b2 => 0.3 .* randn(n_h), :w3 => randn(n_h * n_h) ./ sqrt(n_h), :b3 => 0.3 .* randn(n_h), :w4 => randn(2n_h) ./ sqrt(n_h), :b4 => 0.3 .* randn(2))
scale = 1.0 / (2nb)
g = Dict(k => CuArray(v) for (k, v) in P); gb = Dict(k => CUDA.zeros(Float64, length(v)) for (k, v) in P)
gl = CUDA.zeros(Float64, 1); glb = CuArray([1.0])
feat = CUDA.zeros(Float64, nb * d_in); featb = CUDA.zeros(Float64, nb * d_in)
hs = [CUDA.zeros(Float64, nb * n_h) for _ in 1:6]
call_adj() = GB.fm_loss_b_cuda(gl, glb, g[:x0], gb[:x0], g[:x1], gb[:x1], g[:tt], gb[:tt], g[:freq], gb[:freq], g[:w1], gb[:w1], g[:b1], gb[:b1], g[:w2], gb[:w2], g[:b2], gb[:b2], g[:w3], gb[:w3], g[:b3], gb[:b3], g[:w4], gb[:w4], g[:b4], gb[:b4], scale, 0.0, feat, featb, hs[1], hs[2], hs[3], hs[4], hs[5], hs[6], n_h, nb, n_f)
call_loss() = (fill!(gl, 0.0); GB.fm_loss_cuda(gl, g[:x0], g[:x1], g[:tt], g[:freq], g[:w1], g[:b1], g[:w2], g[:b2], g[:w3], g[:b3], g[:w4], g[:b4], scale, feat, hs[1], hs[2], hs[3], n_h, nb, n_f))
for _ in 1:3; call_adj(); call_loss(); end
CUDA.synchronize()
function summary_of(f, reps)
    prof = CUDA.@profile begin
        for _ in 1:reps; f(); end
        CUDA.synchronize()
    end
    d = prof.device
    agg = Dict{String,Any}()
    for i in eachindex(d.name)
        nm = d.name[i]
        e = get!(agg, nm, Dict{String,Any}("calls" => 0, "total_ms" => 0.0, "grid" => string(d.grid[i]), "block" => string(d.block[i])))
        e["calls"] += 1
        e["total_ms"] += 1000 * (d.stop[i] - d.start[i])
    end
    rows = [Dict("name" => k, "calls" => v["calls"], "total_ms_per_run" => v["total_ms"] / reps, "grid" => v["grid"], "block" => v["block"]) for (k, v) in agg]
    sort!(rows; by = r -> -r["total_ms_per_run"])
    total = sum(r["total_ms_per_run"] for r in rows)
    return Dict("device_ms_per_run" => total, "kernels" => rows)
end
reps = 5
res = Dict{String,Any}("device" => CUDA.name(CUDA.device()), "nb" => nb, "n_h" => n_h, "n_f" => n_f, "reps" => reps)
res["cuda_version"] = string(CUDA.runtime_version())
try; res["adjoint_profile"] = summary_of(call_adj, reps); catch e; res["adjoint_profile_error"] = sprint(showerror, e); end
try; res["loss_profile"] = summary_of(call_loss, reps); catch e; res["loss_profile_error"] = sprint(showerror, e); end
println(JSON3.write(res))
"""
open(joinpath(out, "PF9.json"), "w") do io; JSON3.write(io, Dict("input" => Dict("_script" => script, "_topology" => "gpu_v100"))); end
println("PF9 ", filesize(joinpath(out, "PF9.json")), " bytes")
