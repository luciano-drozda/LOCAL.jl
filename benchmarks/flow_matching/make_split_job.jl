# make_split_job.jl: build job PF36, a V100 comparison of three forms of the fm_loss output layer (PF35 was the first version of this job with two forms).
#   fused: fm_loss.jl (the loss loop contains the 128-term sum of the output layer)
#   split: fm_loss_split.jl (the output layer has its own loop that writes vo, then the loss loop reads vo)
#   split_lowc: the split form generated with the cuBLAS work threshold lowered to 4e6 (the output layer has 128 * 2 * 65536 = 1.7e7, under the default 6.7e7)
# The job times both CUDA adjoints and both CUDA losses (median of 30 runs, alternating), profiles the split adjoint per kernel, and compares the gradients.
# Run: julia make_split_job.jl OUTDIR [NB NH NF]
include(joinpath(@__DIR__, "..", "..", "src", "STADE.jl"))
using JSON3
out = ARGS[1]; mkpath(out)
nb = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 65536
nh = length(ARGS) >= 3 ? parse(Int, ARGS[3]) : 128
nf = length(ARGS) >= 4 ? parse(Int, ARGS[4]) : 8
tmp = mktempdir()
here(f) = joinpath(@__DIR__, f)
function cuda_text_of(file, tag; kw...)
    adj = joinpath(tmp, "adj_$tag.jl"); STADE.stade_adjoint_file(file, adj; keep_push_pop = false, fuse_ii_loops = true)
    p = joinpath(tmp, "cuda_$tag.jl"); STADE.stade_cuda_file(adj, p; kw...)
    return read(p, String)
end
stade_version = "v" * match(r"^version = \"([^\"]+)\""m, read(joinpath(@__DIR__, "..", "..", "Project.toml"), String)).captures[1]
script = "module GF\n" * cuda_text_of(here("fm_loss.jl"), "fused") * "\nend\nmodule GS\n" * cuda_text_of(here("fm_loss_split.jl"), "split") * "\nend\nmodule GL\n" * cuda_text_of(here("fm_loss_split.jl"), "lowc"; cublas = 4_000_000) * "\nend\n" * """
using CUDA, JSON3, Random, Statistics
Random.seed!(2)
nb = $nb; n_h = $nh; n_f = $nf; d_in = 2 + 2 * n_f
P = Dict{Symbol,Vector{Float64}}(:x0 => randn(2nb), :x1 => randn(2nb), :tt => rand(nb), :freq => 2pi .* (1.0:n_f), :w1 => randn(n_h * d_in) ./ sqrt(d_in), :b1 => 0.3 .* randn(n_h),
    :w2 => randn(n_h * n_h) ./ sqrt(n_h), :b2 => 0.3 .* randn(n_h), :w3 => randn(n_h * n_h) ./ sqrt(n_h), :b3 => 0.3 .* randn(n_h), :w4 => randn(2n_h) ./ sqrt(n_h), :b4 => 0.3 .* randn(2))
scale = 1.0 / (2nb)
g = Dict(k => CuArray(v) for (k, v) in P)
function make_state()
    gb = Dict(k => CUDA.zeros(Float64, length(v)) for (k, v) in P)
    return (gb = gb, gl = CUDA.zeros(Float64, 1), glb = CuArray([1.0]), feat = CUDA.zeros(Float64, nb * d_in), featb = CUDA.zeros(Float64, nb * d_in),
            hs = [CUDA.zeros(Float64, nb * n_h) for _ in 1:6], vo = CUDA.zeros(Float64, 2nb), vob = CUDA.zeros(Float64, 2nb))
end
sf = make_state(); ss = make_state(); sl = make_state()
function reset!(s)
    for k in keys(s.gb); fill!(s.gb[k], 0.0); end
    fill!(s.gl, 0.0); fill!(s.glb, 1.0); fill!(s.featb, 0.0); fill!(s.vob, 0.0)
    for h in s.hs; fill!(h, 0.0); end
end
call_adj(M, s) = M.fm_loss_b_cuda(s.gl, s.glb, g[:x0], s.gb[:x0], g[:x1], s.gb[:x1], g[:tt], s.gb[:tt], g[:freq], s.gb[:freq], g[:w1], s.gb[:w1], g[:b1], s.gb[:b1], g[:w2], s.gb[:w2], g[:b2], s.gb[:b2], g[:w3], s.gb[:w3], g[:b3], s.gb[:b3], g[:w4], s.gb[:w4], g[:b4], s.gb[:b4], scale, 0.0, s.feat, s.featb, s.hs[1], s.hs[2], s.hs[3], s.hs[4], s.hs[5], s.hs[6], s.vo, s.vob, n_h, nb, n_f)
call_adj_fused(M, s) = M.fm_loss_b_cuda(s.gl, s.glb, g[:x0], s.gb[:x0], g[:x1], s.gb[:x1], g[:tt], s.gb[:tt], g[:freq], s.gb[:freq], g[:w1], s.gb[:w1], g[:b1], s.gb[:b1], g[:w2], s.gb[:w2], g[:b2], s.gb[:b2], g[:w3], s.gb[:w3], g[:b3], s.gb[:b3], g[:w4], s.gb[:w4], g[:b4], s.gb[:b4], scale, 0.0, s.feat, s.featb, s.hs[1], s.hs[2], s.hs[3], s.hs[4], s.hs[5], s.hs[6], n_h, nb, n_f)
adj_fused() = call_adj_fused(GF, sf)
adj_split() = call_adj(GS, ss)
adj_lowc() = call_adj(GL, sl)
call_loss(M, s) = (fill!(s.gl, 0.0); M.fm_loss_cuda(s.gl, g[:x0], g[:x1], g[:tt], g[:freq], g[:w1], g[:b1], g[:w2], g[:b2], g[:w3], g[:b3], g[:w4], g[:b4], scale, s.feat, s.hs[1], s.hs[2], s.hs[3], s.vo, n_h, nb, n_f))
loss_fused() = (fill!(sf.gl, 0.0); GF.fm_loss_cuda(sf.gl, g[:x0], g[:x1], g[:tt], g[:freq], g[:w1], g[:b1], g[:w2], g[:b2], g[:w3], g[:b3], g[:w4], g[:b4], scale, sf.feat, sf.hs[1], sf.hs[2], sf.hs[3], n_h, nb, n_f))
loss_split() = call_loss(GS, ss)
loss_lowc() = call_loss(GL, sl)
res = Dict{String,Any}("device" => CUDA.name(CUDA.device()), "stade_version" => "$stade_version", "nb" => nb, "n_h" => n_h, "n_f" => n_f)
res["cuda_version"] = string(CUDA.runtime_version())
# gradients of one run of each form
for _ in 1:3; reset!(sf); adj_fused(); reset!(ss); adj_split(); reset!(sl); adj_lowc(); end
CUDA.synchronize()
reset!(sf); adj_fused(); reset!(ss); adj_split(); reset!(sl); adj_lowc(); CUDA.synchronize()
reldiff(k, t) = (a = Array(sf.gb[k]); b = Array(t.gb[k]); maximum(abs.(a .- b)) / max(maximum(abs.(a)), 1e-300))
res["gradient_max_relative_difference"] = maximum(reldiff(k, ss) for k in keys(P))
res["gradient_max_relative_difference_lowc"] = maximum(reldiff(k, sl) for k in keys(P))
res["loss_value_fused"] = Array(sf.gl)[1]
function timeit(f, s, n)
    ts = Float64[]
    for _ in 1:n
        reset!(s); CUDA.synchronize()
        push!(ts, 1000 * CUDA.@elapsed f())
    end
    return ts
end
tf = Float64[]; ts = Float64[]; lf = Float64[]; ls = Float64[]; tl = Float64[]; ll = Float64[]
for _ in 1:3
    append!(tf, timeit(adj_fused, sf, 10)); append!(ts, timeit(adj_split, ss, 10))
    append!(tl, timeit(adj_lowc, sl, 10))
    append!(lf, timeit(loss_fused, sf, 10)); append!(ls, timeit(loss_split, ss, 10)); append!(ll, timeit(loss_lowc, sl, 10))
end
st(x) = Dict("median_ms" => median(x), "min_ms" => minimum(x), "n" => length(x))
res["adjoint_time_fused"] = st(tf); res["adjoint_time_split"] = st(ts); res["adjoint_time_lowc"] = st(tl); res["loss_time_fused"] = st(lf); res["loss_time_split"] = st(ls); res["loss_time_lowc"] = st(ll)
res["loss_value_split"] = Array(ss.gl)[1]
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
    return Dict("device_ms_per_run" => sum(r["total_ms_per_run"] for r in rows), "kernels" => rows)
end
try; res["adjoint_split_profile"] = summary_of(adj_split, 5); catch e; res["adjoint_split_profile_error"] = sprint(showerror, e); end
try; res["adjoint_lowc_profile"] = summary_of(adj_lowc, 5); catch e; res["adjoint_lowc_profile_error"] = sprint(showerror, e); end
try; res["adjoint_fused_profile"] = summary_of(adj_fused, 5); catch e; res["adjoint_fused_profile_error"] = sprint(showerror, e); end
println(JSON3.write(res))
"""
open(joinpath(out, "PF36.json"), "w") do io; JSON3.write(io, Dict("input" => Dict("_script" => script, "_topology" => "gpu_v100"))); end
println("PF36 ", filesize(joinpath(out, "PF36.json")), " bytes")
