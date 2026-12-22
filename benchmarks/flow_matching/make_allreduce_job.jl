# make_allreduce_job.jl: build a multi_node_multi_gpu job that measures MPI.Allreduce! on this cluster (Part A of ../PLAN_scaling_and_enzyme.md, cause of the weak-scaling loss of DD5full).
# DD5full showed that the nine Allreduce calls of the gradients take 22 to 39 % of the step at width 1024 (16.8 MB of gradients, 6.6 ms on two GPUs of one node).
# This job answers four questions for the groups P2n (same node), P2x (two nodes) and P4 (all four ranks):
#   1. How long does the nine-call form of stade_ddp take against one call on one flat array (bucketing)?
#   2. How long does an Allreduce of a device array take against one of a host array (is the device path staged through the host)?
#   3. How does the time of one flat device array grow with its size (latency against bandwidth)?
#   4. What is the copy speed between device and host, and how long does a device to host copy of the gradients plus a host Allreduce plus the copy back take?
# Run: julia make_allreduce_job.jl OUT.json [KEY=VALUE ...]
using Base64
using JSON3
out = ARGS[1]
envd = Dict{String,String}()
for a in ARGS[2:end]   # KEY=VALUE sets an environment variable before MPI.Init, for example UCX_MEMTYPE_CACHE=y
    k, v = split(a, "="; limit = 2); envd[k] = v
end
script = raw"""
using JSON3
cfg = JSON3.read(ARGS[1])
if haskey(cfg, :env)
    for (k, v) in pairs(cfg[:env]); ENV[String(k)] = String(v); end   # for example UCX_MEMTYPE_CACHE = y or JULIA_CUDA_MEMORY_POOL = none, set before CUDA and MPI start
end
using MPI, CUDA, Statistics
MPI.Init()
const WORLD = MPI.COMM_WORLD; const WR = MPI.Comm_rank(WORLD); const WS = MPI.Comm_size(WORLD)
node = MPI.Comm_split_type(WORLD, MPI.COMM_TYPE_SHARED, WR); LR = MPI.Comm_rank(node)
CUDA.device!(LR)
host = gethostname()
nodeids = MPI.Allgather(Int32(hash(host) % 1_000_000_000), WORLD)
res = Dict{String,Any}("world_size" => WS, "mpi_has_cuda" => (try MPI.has_cuda() catch; nothing end), "mpi_library" => (try MPI.MPI_LIBRARY_VERSION_STRING catch; nothing end))
res["env"] = Dict(k => v for (k, v) in ENV if occursin(r"^(UCX|OMPI|OPAL|NCCL|CUDA_VISIBLE|MPI)", k))
diag(cmd) = try read(pipeline(ignorestatus(cmd); stderr = devnull), String) catch e; "error: " * string(e) end
if WR == 0
    res["nvidia_smi_topo"] = diag(`nvidia-smi topo -m`)
    res["ucx_version"] = diag(`ucx_info -v`)
    res["ucx_devices_cuda"] = join(filter(l -> occursin(r"cuda|Transport|gdr", l), split(diag(`ucx_info -d`), "\n")), "\n")
    res["env_set"] = haskey(cfg, :env) ? Dict(String(k) => String(v) for (k, v) in pairs(cfg[:env])) : Dict{String,String}()
end
groups = Vector{Pair{String,Vector{Int}}}()
same = [r for r in 1:WS-1 if nodeids[r + 1] == nodeids[1]]; other = [r for r in 1:WS-1 if nodeids[r + 1] != nodeids[1]]
isempty(same) || push!(groups, "P2n" => [0, same[1]])
isempty(other) || push!(groups, "P2x" => [0, other[1]])
WS >= 4 && push!(groups, "P4" => collect(0:WS-1))
sync() = CUDA.synchronize()
function med(f, comm)
    for _ in 1:3; f(); sync(); end
    ts = Float64[]
    for _ in 1:20
        MPI.Barrier(comm); sync(); t = time_ns(); f(); sync(); push!(ts, (time_ns() - t) / 1e6)
    end
    return median(ts)
end
# sizes (number of Float64) of the nine gradient arrays at width w, as in stade_ddp of fm_loss: w1 w b1 w2 b2 w3 b3 w4 b4 (d_in = 18)
gsizes(w) = [8, w * 18, w, w * w, w, w * w, w, 2w, 2]
out = Dict{String,Any}()
for (nm, rk) in groups
    c = MPI.Comm_split(WORLD, WR in rk ? 0 : nothing, WR)
    if c == MPI.COMM_NULL
        MPI.Barrier(WORLD); continue
    end
    r = Dict{String,Any}()
    P = MPI.Comm_size(c)
    # 3: flat device and host arrays by size
    sw = Dict{String,Any}()
    for mb in (0.01, 0.1, 1.0, 4.0, 16.0, 64.0)
        n = max(1, round(Int, mb * 1e6 / 8))
        a = CUDA.rand(Float64, n); h = rand(Float64, n)
        sw["mb$(mb)"] = Dict("bytes" => 8n, "gpu_ms" => med(() -> MPI.Allreduce!(a, +, c), c), "host_ms" => med(() -> MPI.Allreduce!(h, +, c), c))
        a = nothing; GC.gc(); CUDA.reclaim()
    end
    r["sweep"] = sw
    # 1 and 2 and 4: the gradient set at width 128, 512 and 1024
    for w in (128, 512, 1024)
        sz = gsizes(w); tot = sum(sz)
        arrs = [CUDA.rand(Float64, n) for n in sz]
        flat = CUDA.rand(Float64, tot)
        hflat = rand(Float64, tot)
        hbuf = Array{Float64}(undef, tot)
        rec = Dict{String,Any}("n_arrays" => length(sz), "bytes" => 8 * tot)
        rec["gpu_nine_ms"] = med(() -> (for a in arrs; MPI.Allreduce!(a, +, c); end), c)
        rec["gpu_flat_ms"] = med(() -> MPI.Allreduce!(flat, +, c), c)
        rec["host_flat_ms"] = med(() -> MPI.Allreduce!(hflat, +, c), c)
        rec["staged_ms"] = med(() -> (copyto!(hbuf, flat); MPI.Allreduce!(hbuf, +, c); copyto!(flat, hbuf)), c)
        rec["d2h_ms"] = med(() -> copyto!(hbuf, flat), c)
        rec["h2d_ms"] = med(() -> copyto!(flat, hbuf), c)
        r["w$(w)"] = rec
        arrs = nothing; flat = nothing; GC.gc(); CUDA.reclaim()
    end
    r["size"] = P
    out[nm] = r
    MPI.Barrier(WORLD)
end
res["groups"] = out
# only rank 0 of each group holds its timings, and rank 0 is in all groups
WR == 0 && println(JSON3.write(res))
MPI.Finalize()
"""
driver = "using Base64, MPI\nbody = String(base64decode(\"" * base64encode(script) * "\"))\n" * raw"""
try
    include_string(Main, body, "allreduce_body.jl")
catch e
    msg = sprint(showerror, e, catch_backtrace())
    r = try MPI.Comm_rank(MPI.COMM_WORLD) catch; -1 end
    println(stderr, "RANKERR rank=", r, ": ", first(msg, 2500)); flush(stderr)
    println(stdout, "RANKERR rank=", r, ": ", first(msg, 2500)); flush(stdout)
    sleep(3)
    try MPI.Abort(MPI.COMM_WORLD, 1) catch end
    exit(1)
end
"""
open(out, "w") do io; JSON3.write(io, Dict("input" => Dict{String,Any}("_script" => driver, "_topology" => "multi_node_multi_gpu", "env" => envd))); end
println("wrote $out")
