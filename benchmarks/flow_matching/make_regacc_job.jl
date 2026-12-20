# make_regacc_job.jl: build job PS3, a V100 comparison of the fm_loss adjoint with the generated private seed kernels (module GF)
# and with the same kernels patched for register accumulation (module GR).
# The patch (regacc_patch) changes each generated kernel `cuda_kernel_*_a_p!`: a thread adds into a register while its column j stays the same
# and does one shared atomic add when j changes. In a hand copy of the SiLU seed kernel this was 1.9 times faster (PS1, PS2).
# The job times both adjoints (median of 30 runs, alternating), profiles both per kernel and compares the gradients.
# Run: julia make_regacc_job.jl OUTDIR [NB NH NF]
include(joinpath(@__DIR__, "..", "..", "src", "STADE.jl"))
using JSON3
out = ARGS[1]; mkpath(out)
nb = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 65536
nh = length(ARGS) >= 3 ? parse(Int, ARGS[3]) : 128
nf = length(ARGS) >= 4 ? parse(Int, ARGS[4]) : 8
tmp = mktempdir()
here(f) = joinpath(@__DIR__, f)
function cuda_text_of(file, tag)
    adj = joinpath(tmp, "adj_$tag.jl"); STADE.stade_adjoint_file(file, adj; keep_push_pop = false, fuse_ii_loops = true)
    p = joinpath(tmp, "cuda_$tag.jl"); STADE.stade_cuda_file(adj, p)
    return read(p, String)
end
# a kernel with one `CUDA.@atomic __sh_X[j] += E` in a `while __tid <= ...` loop gets a register accumulator
function regacc_patch(text)
    pat = r"function cuda_kernel_fm_loss_b_\d+_a_p!.*?\nend\n"s
    npatched = Ref(0)
    new = replace(text, pat => function (fn)
        m = match(r"CUDA\.@atomic (__sh_\w+)\[j\] \+= (\S+)\n", fn)
        m === nothing && return fn
        sh = m.captures[1]
        npatched[] += 1
        fn = replace(fn, m.match => "if j != __jc\n if __jc != 0\n CUDA.@atomic $(sh)[__jc] += __acc\n end\n __jc = j\n __acc = 0.0\n end\n __acc = __acc + $(m.captures[2])\n")
        fn = replace(fn, "            while __tid <=" => "            __acc = 0.0\n            __jc = 0\n            while __tid <="; count = 1)
        fn = replace(fn, "                __tid = __tid + __pstride\n            end\n" => "                __tid = __tid + __pstride\n            end\n            if __jc != 0\n                CUDA.@atomic $(sh)[__jc] += __acc\n            end\n"; count = 1)
        return fn
    end)
    npatched[] == 3 || error("expected 3 patched seed kernels, got $(npatched[])")
    return new
end
stade_version = "v" * match(r"^version = \"([^\"]+)\""m, read(joinpath(@__DIR__, "..", "..", "Project.toml"), String)).captures[1]
base = cuda_text_of(here("fm_loss.jl"), "base")
script = "module GF\n" * base * "\nend\nmodule GR\n" * regacc_patch(base) * "\nend\n" * """
using CUDA, JSON3, Random, Statistics
Random.seed!(2)
nb = $nb; n_h = $nh; n_f = $nf; d_in = 2 + 2 * n_f
P = Dict{Symbol,Vector{Float64}}(:x0 => randn(2nb), :x1 => randn(2nb), :tt => rand(nb), :freq => 2pi .* (1.0:n_f), :w1 => randn(n_h * d_in) ./ sqrt(d_in), :b1 => 0.3 .* randn(n_h),
    :w2 => randn(n_h * n_h) ./ sqrt(n_h), :b2 => 0.3 .* randn(n_h), :w3 => randn(n_h * n_h) ./ sqrt(n_h), :b3 => 0.3 .* randn(n_h), :w4 => randn(2n_h) ./ sqrt(n_h), :b4 => 0.3 .* randn(2))
scale = 1.0 / (2nb)
g = Dict(k => CuArray(v) for (k, v) in P)
function make_state()
    return (gb = Dict(k => CUDA.zeros(Float64, length(v)) for (k, v) in P), gl = CUDA.zeros(Float64, 1), glb = CuArray([1.0]), feat = CUDA.zeros(Float64, nb * d_in),
            featb = CUDA.zeros(Float64, nb * d_in), hs = [CUDA.zeros(Float64, nb * n_h) for _ in 1:6])
end
sf = make_state(); sr = make_state()
function reset!(s)
    for k in keys(s.gb); fill!(s.gb[k], 0.0); end
    fill!(s.gl, 0.0); fill!(s.glb, 1.0); fill!(s.featb, 0.0)
    for h in s.hs; fill!(h, 0.0); end
end
call_adj(M, s) = M.fm_loss_b_cuda(s.gl, s.glb, g[:x0], s.gb[:x0], g[:x1], s.gb[:x1], g[:tt], s.gb[:tt], g[:freq], s.gb[:freq], g[:w1], s.gb[:w1], g[:b1], s.gb[:b1], g[:w2], s.gb[:w2], g[:b2], s.gb[:b2], g[:w3], s.gb[:w3], g[:b3], s.gb[:b3], g[:w4], s.gb[:w4], g[:b4], s.gb[:b4], scale, 0.0, s.feat, s.featb, s.hs[1], s.hs[2], s.hs[3], s.hs[4], s.hs[5], s.hs[6], n_h, nb, n_f)
adj_f() = call_adj(GF, sf)
adj_r() = call_adj(GR, sr)
res = Dict{String,Any}("device" => CUDA.name(CUDA.device()), "stade_version" => "$stade_version", "nb" => nb, "n_h" => n_h, "n_f" => n_f)
res["cuda_version"] = string(CUDA.runtime_version())
for _ in 1:3; reset!(sf); adj_f(); reset!(sr); adj_r(); end
CUDA.synchronize()
reset!(sf); adj_f(); reset!(sr); adj_r(); CUDA.synchronize()
reldiff(k) = (a = Array(sf.gb[k]); b = Array(sr.gb[k]); maximum(abs.(a .- b)) / max(maximum(abs.(a)), 1e-300))
res["gradient_max_relative_difference"] = maximum(reldiff(k) for k in keys(P))
function timeit(f, s, n)
    ts = Float64[]
    for _ in 1:n
        reset!(s); CUDA.synchronize()
        push!(ts, 1000 * CUDA.@elapsed f())
    end
    return ts
end
tf = Float64[]; tr = Float64[]
for _ in 1:3
    append!(tf, timeit(adj_f, sf, 10)); append!(tr, timeit(adj_r, sr, 10))
end
st(x) = Dict("median_ms" => median(x), "min_ms" => minimum(x), "n" => length(x))
res["adjoint_time_generated"] = st(tf); res["adjoint_time_regacc"] = st(tr)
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
try; res["profile_generated"] = summary_of(adj_f, 5); catch e; res["profile_generated_error"] = sprint(showerror, e); end
try; res["profile_regacc"] = summary_of(adj_r, 5); catch e; res["profile_regacc_error"] = sprint(showerror, e); end
println(JSON3.write(res))
"""
open(joinpath(out, "PS3.json"), "w") do io; JSON3.write(io, Dict("input" => Dict("_script" => script, "_topology" => "gpu_v100"))); end
println("PS3 ", filesize(joinpath(out, "PS3.json")), " bytes")
