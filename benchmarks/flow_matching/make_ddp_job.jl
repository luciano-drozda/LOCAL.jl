# make_ddp_job.jl: build a job that measures the data-parallel training step of the flow-matching model with stade_ddp (Part A of ../PLAN_scaling_and_enzyme.md).
# One job runs on one topology with MPI (mpirun, one rank for each GPU): multi_node_multi_gpu (4 A30, 2 ranks for each node) or multi_node_v100 (2 V100, one rank for each node).
# The ranks form groups with MPI.Comm_split: P1 (rank 0), P2n (two ranks of one node), P2x (two ranks of two nodes), P4 (all four). A group exists only if the topology has it.
# Each rank runs the unmodified adjoint of fm_loss.jl (STADE config C: keep_push_pop = false, fuse_ii_loops = true) on its own batch. The generated epilogue of
# stade_ddp_file (per_sample = [:x0, :x1, :tt], mode = :adjoint) zeroes the buffers and sums the gradients with MPI.Allreduce! (nine calls, one for each array).
# The step is: draw a batch, reset (accum, reduced, local, seed), adjoint, Allreduce of the gradients and of the loss, Adam. scale = 1 / (2 * global batch), so the sum is the mean.
# Phases (the input field "phases", a comma list):
#   check  gradient of the group against one adjoint call on the whole global batch (rank 0 of the group). Limit 1e-12 (relative to the largest gradient entry).
#   mem    memory protocol of ../../stade_vs_jax/PROCEDURE.md section 4 for each group and each local batch: settle, mem0, inputs, setup, first step, settle, 3 steps, read. Checks M1 and M2.
#          Readings of every rank: driver (CUDA.total_memory - CUDA.free_memory), live bytes (CUDA.used_memory), bytes that one step allocates (CUDA.@allocated).
#   train  10000 steps of training with the global batch of TR2 (train_steps, train_nb, train_nh), per group: time per step, loss curve, sample metrics, live memory after 10 and after all steps
#   time   time per step in rotating blocks (each group in each position), weak and strong scaling, and the parts of one step (draw, reset, adjoint, allreduce, adam) of every group.
# Input fields (all optional): phases, widths (list of n_h), nb_local (weak, default 8192), nb_strong (global batch of the strong mode, default 32768), block (steps of one block, default 500),
#   rounds (default 10), leak_steps (default 200), check_nh (default 128), check_nb_local (default 2048).
# The job prints one JSON line on rank 0 only. Do not wrap the payload with wrap_clean_ld.py: the multi-node templates start mpirun and the wrapper would start a child Julia for each rank.
# Add clean_ld=1 on the V100 nodes (the job path holds the system cuBLAS of hpc_sdk, which fails on a V100 in the adjoint).
# Run: julia make_ddp_job.jl OUT.json TOPOLOGY [key=value ...]     (for example: julia make_ddp_job.jl SM.json multi_node_multi_gpu phases=check,mem widths=128 block=100 rounds=2)
using Base64
include(joinpath(@__DIR__, "..", "..", "src", "STADE.jl"))
using JSON3
out = ARGS[1]; topology = ARGS[2]
topology in ("multi_node_multi_gpu", "multi_node_v100", "multi_node", "multi_gpu_single_node") || error("unknown topology $topology")
kv = Dict{String,Any}()
for a in ARGS[3:end]
    k, v = split(a, "="; limit = 2)
    kv[k] = k in ("phases",) ? String(v) : (k == "widths" ? parse.(Int, split(v, ",")) : parse(Int, v))
end
tmp = mktempdir()
here(f) = joinpath(@__DIR__, f)
cuda(src, name; kw...) = (p = joinpath(tmp, name * "_cuda.jl"); STADE.stade_cuda_file(src, p; kw...); read(p, String))
adj = joinpath(tmp, "fm_loss_b.jl"); STADE.stade_adjoint_file(here("fm_loss.jl"), adj; keep_push_pop = false, fuse_ii_loops = true)
ddp = joinpath(tmp, "fm_loss_ddp.jl"); roles = STADE.stade_ddp_file(here("fm_loss.jl"), ddp; per_sample = [:x0, :x1, :tt], mode = :adjoint)
stade_version = "v" * match(r"^version = \"([^\"]+)\""m, read(joinpath(@__DIR__, "..", "..", "Project.toml"), String)).captures[1]
body_src = "module GB\n" * cuda(adj, "fm_loss_b") * "\nend\nmodule GS\n" * cuda(here("fm_sample_step.jl"), "fm_sample_step") * "\nend\nmodule GA\n" * cuda(here("adam_step.jl"), "adam_step") * "\nend\nmodule GD\n" * read(ddp, String) * "\nend\n" * """
using MPI, CUDA, JSON3, Random, Statistics
MPI.Init()
const WORLD = MPI.COMM_WORLD; const WR = MPI.Comm_rank(WORLD); const WS = MPI.Comm_size(WORLD)
cfg = JSON3.read(ARGS[1])
getc(k, d) = haskey(cfg, k) ? cfg[k] : d
phases = split(String(getc(:phases, "check,mem,time")), ",")
widths = collect(Int, getc(:widths, [128, 512, 1024]))
nbl = Int(getc(:nb_local, 8192)); nbs = Int(getc(:nb_strong, 32768)); blk = Int(getc(:block, 500)); rounds = Int(getc(:rounds, 10)); leak = Int(getc(:leak_steps, 200))
check_nh = Int(getc(:check_nh, 128)); check_nbl = Int(getc(:check_nb_local, 2048))
node = MPI.Comm_split_type(WORLD, MPI.COMM_TYPE_SHARED, WR); LR = MPI.Comm_rank(node)
CUDA.device!(LR)
logm(s) = WR == 0 && println(stderr, "[ddp] ", s)
res = Dict{String,Any}("topology" => "$topology", "stade_version" => "$stade_version", "world_size" => WS, "widths" => widths, "nb_local" => nbl, "nb_strong" => nbs, "block" => blk, "rounds" => rounds)
res["mpi_has_cuda"] = try MPI.has_cuda() catch; nothing end
res["mpi_library"] = try MPI.MPI_LIBRARY_VERSION_STRING catch; nothing end
host = gethostname()
hosts = MPI.gather(host, WORLD; root = 0)
devs = MPI.gather(CUDA.name(CUDA.device()), WORLD; root = 0)
nodeids = MPI.Allgather(Int32(hash(host) % 1_000_000_000), WORLD)
if WR == 0
    res["hosts"] = hosts; res["devices"] = devs; res["cuda_version"] = string(CUDA.runtime_version()); res["driver_version"] = string(CUDA.driver_version())
end
# groups: name => ranks (0-based world ranks)
groups = Vector{Pair{String,Vector{Int}}}()
push!(groups, "P1" => [0])
same = [r for r in 1:WS-1 if nodeids[r + 1] == nodeids[1]]; other = [r for r in 1:WS-1 if nodeids[r + 1] != nodeids[1]]
isempty(same) || push!(groups, "P2n" => [0, same[1]])
isempty(other) || push!(groups, "P2x" => [0, other[1]])
WS >= 4 && push!(groups, "P" * string(WS) => collect(0:WS-1))
res["groups"] = Dict(first(g) => last(g) for g in groups)
comms = Dict{String,Any}()
for (nm, rk) in groups
    c = MPI.Comm_split(WORLD, WR in rk ? 0 : nothing, WR)
    comms[nm] = c == MPI.COMM_NULL ? nothing : c   # nothing for a rank outside the group
end
gsize(nm) = length(last(first(filter(g -> first(g) == nm, groups))))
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
# the state of one rank for one group: the weights are the same on every rank (same seed), the batch is not
function make_state(nb, n_h, nb_global)
    d_in = 2 + 2 * n_f
    Random.seed!(1234)
    init = Dict{Symbol,Vector{Float64}}(:w1 => randn(n_h * d_in) ./ sqrt(d_in), :b1 => zeros(n_h), :w2 => randn(n_h * n_h) ./ sqrt(n_h), :b2 => zeros(n_h),
        :w3 => randn(n_h * n_h) ./ sqrt(n_h), :b3 => zeros(n_h), :w4 => 0.1 .* randn(2n_h) ./ sqrt(n_h), :b4 => zeros(2))
    W = Dict(k => CuArray(init[k]) for k in names)
    S = Dict{Symbol,Any}(:W => W, :nb => nb, :n_h => n_h, :scale => 1.0 / (2 * nb_global), :init => init)
    S[:freq] = CuArray(2pi .* collect(1.0:n_f)); S[:freqb] = CUDA.zeros(Float64, n_f)
    S[:x0] = CUDA.zeros(Float64, 2nb); S[:x1] = CUDA.zeros(Float64, 2nb); S[:tt] = CUDA.zeros(Float64, nb)
    S[:Gr] = Dict(k => CUDA.zeros(Float64, length(init[k])) for k in names)
    S[:M1] = Dict(k => CUDA.zeros(Float64, length(init[k])) for k in names); S[:M2] = Dict(k => CUDA.zeros(Float64, length(init[k])) for k in names)
    S[:x0b] = CUDA.zeros(Float64, 2nb); S[:x1b] = CUDA.zeros(Float64, 2nb); S[:ttb] = CUDA.zeros(Float64, nb)
    S[:gl] = CUDA.zeros(Float64, 1); S[:glb] = CuArray([1.0])
    S[:feat] = CUDA.zeros(Float64, nb * d_in); S[:featb] = CUDA.zeros(Float64, nb * d_in)
    S[:hs] = [CUDA.zeros(Float64, nb * n_h) for _ in 1:6]   # h1, h1b, h2, h2b, h3, h3b in the order of the adjoint signature
    return S
end
function reset!(S)
    G = S[:Gr]; hs = S[:hs]
    GD.fm_loss_b_reset_accum!(S[:freqb], G[:w1], G[:b1], G[:w2], G[:b2], G[:w3], G[:b3], G[:w4], G[:b4])
    GD.fm_loss_b_reset_reduced!(S[:gl])
    GD.fm_loss_b_reset_local!(S[:x0b], S[:x1b], S[:ttb], S[:featb], hs[2], hs[4], hs[6])
    fill!(S[:glb], 1.0)
    return nothing
end
function adjoint!(S)
    W = S[:W]; G = S[:Gr]; hs = S[:hs]
    GB.fm_loss_b_cuda(S[:gl], S[:glb], S[:x0], S[:x0b], S[:x1], S[:x1b], S[:tt], S[:ttb], S[:freq], S[:freqb], W[:w1], G[:w1], W[:b1], G[:b1], W[:w2], G[:w2], W[:b2], G[:b2], W[:w3], G[:w3], W[:b3], G[:b3], W[:w4], G[:w4], W[:b4], G[:b4],
                      S[:scale], 0.0, S[:feat], S[:featb], hs[1], hs[2], hs[3], hs[4], hs[5], hs[6], S[:n_h], S[:nb], n_f)
end
function allreduce!(S, comm)
    G = S[:Gr]
    GD.fm_loss_b_allreduce_accum!(S[:freqb], G[:w1], G[:b1], G[:w2], G[:b2], G[:w3], G[:b3], G[:w4], G[:b4], S[:nb], comm)
    GD.fm_loss_b_allreduce_reduced!(S[:gl], comm)
end
function adam!(S, step, steps)
    lr = 2e-3 * (1.0 - 0.95 * (step - 1) / steps); c1 = 1.0 - 0.9^step; c2 = 1.0 - 0.999^step
    for k in names; GA.adam_step_cuda(S[:W][k], S[:Gr][k], S[:M1][k], S[:M2][k], length(S[:init][k]), lr, 0.9, 0.999, 1e-8, c1, c2); end
end
function ddp_step!(S, comm, step, steps)
    draw!(S[:x0], S[:x1], S[:tt], S[:nb]); reset!(S); adjoint!(S)
    (comm === nothing || MPI.Comm_size(comm) == 1) || allreduce!(S, comm)   # the group of one rank has no communication
    adam!(S, step, steps)
    return nothing
end
sync() = CUDA.synchronize()
# the local batch of a group (weak: nbl for every group. strong: nbs divided by the group size)
local_nb(nm, mode) = mode == "weak" ? nbl : div(nbs, gsize(nm))
global_nb(nm, mode) = mode == "weak" ? nbl * gsize(nm) : nbs
# ------------------------------------------------------------------ phase check
if "check" in phases
    chk = Any[]
    for (nm, rk) in groups
        gsize(nm) < 2 && continue
        MPI.Barrier(WORLD)
        r = Dict{String,Any}("group" => nm, "n_h" => check_nh, "nb_local" => check_nbl)
        try
            comm = comms[nm]
            if comm !== nothing
                P = gsize(nm); nbg = P * check_nbl; me = MPI.Comm_rank(comm)
                S = make_state(check_nbl, check_nh, nbg)
                # the global batch is drawn on the host with one seed, rank r takes the block r
                Random.seed!(99); gx0 = randn(2nbg); gx1 = randn(2nbg); gtt = rand(nbg)
                rng = 1 + me * 2check_nbl : (me + 1) * 2check_nbl; rt = 1 + me * check_nbl : (me + 1) * check_nbl
                copyto!(S[:x0], gx0[rng]); copyto!(S[:x1], gx1[rng]); copyto!(S[:tt], gtt[rt])
                reset!(S); GD.fm_loss_b_check_replicas(S[:freq], S[:W][:w1], S[:W][:b1], S[:W][:w2], S[:W][:b2], S[:W][:w3], S[:W][:b3], S[:W][:w4], S[:W][:b4], S[:glb], comm)
                adjoint!(S); allreduce!(S, comm); sync()
                if me == 0
                    R = make_state(nbg, check_nh, nbg)
                    copyto!(R[:x0], gx0); copyto!(R[:x1], gx1); copyto!(R[:tt], gtt)
                    reset!(R); adjoint!(R); sync()
                    err = Dict{String,Any}()
                    for k in names
                        a = Array(S[:Gr][k]); b = Array(R[:Gr][k])
                        err[string(k)] = maximum(abs.(a .- b)) / max(maximum(abs.(b)), 1e-300)
                    end
                    err["loss"] = abs(Array(S[:gl])[1] - Array(R[:gl])[1]) / max(abs(Array(R[:gl])[1]), 1e-300)
                    r["rel_err"] = err; r["max_rel_err"] = maximum(values(err)); r["loss_ddp"] = Array(S[:gl])[1]; r["nonzero"] = maximum(abs.(Array(R[:Gr][:w2]))) > 0
                end
            end
        catch ex
            r["error"] = first(sprint(showerror, ex), 800)
        end
        r["rank"] = WR
        all = MPI.gather(JSON3.write(r), WORLD; root = 0)
        WR == 0 && push!(chk, [JSON3.read(s) for s in all])
        settle()
    end
    res["check"] = chk
end
# ------------------------------------------------------------------ phase mem
function mem_case(nm, nb, n_h, nbg, comm)
    r = Dict{String,Any}("group" => nm, "nb" => nb, "n_h" => n_h, "rank" => WR)
    settle(); mem0 = drv_mb(); live0 = live_mb(); r["mem0_driver_mb"] = mem0; r["live0_mb"] = live0
    S = make_state(nb, n_h, nbg)
    settle(); r["setup_driver_mb"] = drv_mb() - mem0; r["setup_live_mb"] = live_mb() - live0
    me = MPI.Comm_rank(comm)
    steps = max(leak, 10)
    r["first_step_s"] = @elapsed (ddp_step!(S, comm, 1, steps); sync())
    MPI.Barrier(comm); settle()
    GD.fm_loss_b_check_replicas(S[:freq], S[:W][:w1], S[:W][:b1], S[:W][:w2], S[:W][:b2], S[:W][:w3], S[:W][:b3], S[:W][:w4], S[:W][:b4], S[:glb], comm)
    for s in 2:4; ddp_step!(S, comm, s, steps); end
    sync()
    r["after_driver_mb"] = drv_mb() - mem0; r["after_live_mb"] = live_mb() - live0
    r["alloc_step_mb"] = CUDA.@allocated(ddp_step!(S, comm, 5, steps)) / 1e6; sync()
    r["peak_exact_mb"] = r["setup_live_mb"] + r["alloc_step_mb"]   # old reading: live setup + bytes of one step. after_live_mb is read before a settle, so it holds garbage of the steps 2 to 4.
    for s in 6:10; ddp_step!(S, comm, s, steps); end
    sync(); settle(); r["live_10_mb"] = live_mb() - live0
    for s in 11:steps; ddp_step!(S, comm, s, steps); end
    sync(); settle(); r["live_leak_mb"] = live_mb() - live0; r["leak_steps"] = steps
    r["loss_finite"] = isfinite(Array(S[:gl])[1])
    a = live_mb(); d = drv_mb(); dummy = CUDA.zeros(Float64, 12_500_000); sync()
    r["m1_live_growth_mb"] = live_mb() - a; r["m1_driver_growth_mb"] = drv_mb() - d
    dummy = nothing
    return r
end
if "mem" in phases
    memr = Any[]
    # throwaway pass: loads the code, the libraries and the MPI buffers, so that their one-time memory is in mem0 of every case
    for (nm, rk) in groups
        MPI.Barrier(WORLD)
        comms[nm] === nothing || (S = make_state(512, 16, 512 * gsize(nm)); for s in 1:3; ddp_step!(S, comms[nm], s, 10); end; sync(); S = nothing)
        settle()
    end
    for n_h in widths
        seen = Set{Tuple{String,Int}}()
        for mode in ("weak", "strong"), (nm, rk) in groups
            nb = local_nb(nm, mode); (nm, nb) in seen && continue; push!(seen, (nm, nb))
            MPI.Barrier(WORLD)
            r = Dict{String,Any}("group" => nm, "nb" => nb, "n_h" => n_h, "rank" => WR, "mode" => mode)
            comm = comms[nm]
            if comm !== nothing
                try r = mem_case(nm, nb, n_h, global_nb(nm, mode), comm); r["mode"] = mode
                catch ex; r["error"] = first(sprint(showerror, ex), 600); end
            end
            all = MPI.gather(JSON3.write(r), WORLD; root = 0)
            WR == 0 && push!(memr, [JSON3.read(s) for s in all])
            settle()
        end
    end
    res["mem"] = memr   # every rank gives a record, a rank outside the group gives one without readings
end
# ------------------------------------------------------------------ phase time
function median_ms(f, comm)
    for _ in 1:3; f(); sync(); end
    ts = Float64[]
    for _ in 1:20
        comm === nothing || MPI.Barrier(comm)
        sync(); t = time_ns(); f(); sync(); push!(ts, (time_ns() - t) / 1e6)
    end
    return median(ts)
end
if "time" in phases
    timer = Any[]
    for n_h in widths, mode in ("weak", "strong")
        # one state for each group, all alive together (the memory is checked in the phase mem)
        states = Dict{String,Any}()
        for (nm, rk) in groups
            comms[nm] === nothing && continue
            states[nm] = make_state(local_nb(nm, mode), n_h, global_nb(nm, mode))
        end
        steps_total = blk * rounds * 10
        for (nm, rk) in groups
            MPI.Barrier(WORLD)
            comms[nm] === nothing && continue
            for s in 1:3; ddp_step!(states[nm], comms[nm], s, steps_total); end   # warm-up and compile
            sync()
        end
        times = Dict(nm => Float64[] for (nm, _) in groups); pos = Dict(nm => Int[] for (nm, _) in groups); ng = length(groups)
        for round in 1:rounds
            order = [groups[mod(round + i - 2, ng) + 1] for i in 1:ng]   # each group in each position
            for (p, (nm, rk)) in enumerate(order)
                MPI.Barrier(WORLD)
                comm = comms[nm]; comm === nothing && continue
                S = states[nm]; MPI.Barrier(comm); sync(); t0 = time()
                for s in 1:blk; ddp_step!(S, comm, 100 + s, steps_total); end
                sync(); push!(times[nm], 1000 * (time() - t0) / blk); push!(pos[nm], p)
            end
        end
        # the parts of one step, every group
        parts = Dict{String,Any}()
        for (nm, rk) in groups
            MPI.Barrier(WORLD)
            comm = comms[nm]; comm === nothing && continue
            S = states[nm]
            pr = Dict{String,Any}()
            pr["draw_ms"] = median_ms(() -> draw!(S[:x0], S[:x1], S[:tt], S[:nb]), comm)
            pr["reset_ms"] = median_ms(() -> reset!(S), comm)
            pr["adjoint_ms"] = median_ms(() -> adjoint!(S), comm)
            pr["allreduce_ms"] = MPI.Comm_size(comm) > 1 ? median_ms(() -> allreduce!(S, comm), comm) : 0.0
            pr["adam_ms"] = median_ms(() -> adam!(S, 5000, steps_total), comm)
            parts[nm] = pr
            GD.fm_loss_b_check_replicas(S[:freq], S[:W][:w1], S[:W][:b1], S[:W][:w2], S[:W][:b2], S[:W][:w3], S[:W][:b3], S[:W][:w4], S[:W][:b4], S[:glb], comm)
        end
        rec = Dict{String,Any}("n_h" => n_h, "mode" => mode, "rank" => WR, "blocks_ms_per_step" => times, "positions" => pos, "parts" => parts,
                               "nb_local" => Dict(nm => local_nb(nm, mode) for (nm, _) in groups), "nb_global" => Dict(nm => global_nb(nm, mode) for (nm, _) in groups))
        all = MPI.gather(JSON3.write(rec), WORLD; root = 0)
        WR == 0 && push!(timer, [JSON3.read(s) for s in all])
        states = nothing; settle()
    end
    res["time"] = timer
end
# ------------------------------------------------------------------ phase train
# Training with the global batch of TR2 (train_nb = 8192) divided over the group, 10000 steps, width 128. Same data, schedule and metrics as TR1 and TR2. Every rank draws its own batch.
if "train" in phases
    tsteps = Int(getc(:train_steps, 10000)); nbt = Int(getc(:train_nb, 8192)); nht = Int(getc(:train_nh, 128))
    centers = [(ring * cos(2pi * m / 8), ring * sin(2pi * m / 8)) for m in 0:7]
    function metrics(xh)
        n = length(xh) ÷ 2
        d = zeros(n); mm = zeros(Int, n)
        for i in 1:n
            best = Inf; bm = 0
            for (q, c) in enumerate(centers)
                dd = hypot(xh[2i - 1] - c[1], xh[2i] - c[2])
                if dd < best; best = dd; bm = q; end
            end
            d[i] = best; mm[i] = bm
        end
        shares = [count(==(q), mm) / n for q in 1:8]
        return Dict("fraction_within_0.3" => mean(d .< 0.3), "mean_distance_to_mode" => mean(d), "min_mode_share" => minimum(shares), "max_mode_share" => maximum(shares), "finite" => all(isfinite, xh))
    end
    ns = 16384; nsamp = 100; d_in = 2 + 2 * n_f
    sfeat = CUDA.zeros(Float64, ns * d_in); sh1 = CUDA.zeros(Float64, ns * nht); sh2 = CUDA.zeros(Float64, ns * nht); sh3 = CUDA.zeros(Float64, ns * nht)
    function sample(Wd, fr)
        xa = CUDA.randn(Float64, 2ns); xb = CUDA.zeros(Float64, 2ns); dt = 1.0 / nsamp
        for s in 0:nsamp-1
            GS.fm_sample_step_cuda(xb, xa, s * dt, dt, fr, Wd[:w1], Wd[:b1], Wd[:w2], Wd[:b2], Wd[:w3], Wd[:b3], Wd[:w4], Wd[:b4], sfeat, sh1, sh2, sh3, nht, ns, n_f)
            xa, xb = xb, xa
        end
        return Array(xa)
    end
    trr = Any[]
    for (nm, rk) in groups
        MPI.Barrier(WORLD)
        comm = comms[nm]; comm === nothing && continue
        P = gsize(nm); me = MPI.Comm_rank(comm)
        CUDA.seed!(7000 + WR)
        S = make_state(div(nbt, P), nht, nbt)
        W0 = Dict(k => copy(S[:W][k]) for k in names)
        rec = Dict{String,Any}("group" => nm, "size" => P, "nb_local" => div(nbt, P), "nb_global" => nbt, "n_h" => nht, "steps" => tsteps, "rank" => WR)
        try
            settle(); live0 = live_mb()
            curve = Any[]
            for step in 1:10; ddp_step!(S, comm, step, tsteps); end
            sync(); settle(); rec["live_10_mb"] = live_mb() - live0
            MPI.Barrier(comm); sync(); t0 = time()
            for step in 11:tsteps
                ddp_step!(S, comm, step, tsteps)
                if step % 500 == 0
                    sync(); l = Array(S[:gl])[1]; push!(curve, Dict("step" => step, "loss" => l))
                end
            end
            sync(); rec["ms_per_step"] = 1000 * (time() - t0) / (tsteps - 10)
            settle(); rec["live_end_mb"] = live_mb() - live0; rec["loss_curve"] = curve
            GD.fm_loss_b_check_replicas(S[:freq], S[:W][:w1], S[:W][:b1], S[:W][:w2], S[:W][:b2], S[:W][:w3], S[:W][:b3], S[:W][:w4], S[:W][:b4], S[:glb], comm)
            if me == 0
                dx0 = CUDA.zeros(Float64, 2ns); dx1 = CUDA.zeros(Float64, 2ns); dtt = CUDA.zeros(Float64, ns); draw!(dx0, dx1, dtt, ns)
                rec["metrics_data"] = metrics(Array(dx1)); rec["metrics_untrained"] = metrics(sample(W0, S[:freq])); rec["metrics_trained"] = metrics(sample(S[:W], S[:freq]))
                rec["parameters_changed"] = maximum(maximum(abs.(Array(S[:W][k]) .- Array(W0[k]))) for k in names)
            end
        catch ex
            rec["error"] = first(sprint(showerror, ex), 800)
        end
        all = MPI.gather(JSON3.write(rec), comm; root = 0)   # the group communicator: ranks outside the group do not reach this line
        WR == 0 && push!(trr, [JSON3.read(x) for x in all])
        S = nothing; settle()
    end
    res["train"] = trr
end
MPI.Barrier(WORLD)
WR == 0 && println(JSON3.write(res))
MPI.Finalize()
"""
# The body runs inside include_string, so that the error of one rank is printed short and the other ranks stop (the stderr excerpt of the relay keeps only 4000 characters at each end).
driver = "using Base64, MPI\nbody = String(base64decode(\"" * base64encode(body_src) * "\"))\n" * raw"""
try
    include_string(Main, body, "ddp_body.jl")
catch e
    bt = catch_backtrace()
    msg = sprint(showerror, e, bt)
    r = try MPI.Comm_rank(MPI.COMM_WORLD) catch; -1 end
    println(stderr, "RANKERR rank=", r, ": ", first(msg, 2500)); flush(stderr)
    println(stdout, "RANKERR rank=", r, ": ", first(msg, 2500)); flush(stdout)
    sleep(3)
    try MPI.Abort(MPI.COMM_WORLD, 1) catch end
    exit(1)
end
"""
if get(kv, "clean_ld", 0) == 1
    # Run again with a library path without the system cuBLAS (the job path of the V100 nodes holds hpc_sdk math_libs, see ../contraction_gate/results/PF21.json). The new image has the same process, so mpirun still sees one rank. The MPI libraries stay on the path.
    ldfix = raw"""
if get(ENV, "STADE_LD_CLEAN", "") != "1"
    keep(p) = occursin(r"comm_libs|hpcx|ompi|ucx|hdf5|nccl", p) || !occursin(r"hpc_sdk|nvidia|cuda", p)
    ENV["LD_LIBRARY_PATH"] = join(filter(keep, split(get(ENV, "LD_LIBRARY_PATH", ""), ':')), ':')
    ENV["STADE_LD_CLEAN"] = "1"
    argv = String[Base.julia_cmd().exec..., "--startup-file=no", "--project=" * Base.active_project(), PROGRAM_FILE, ARGS...]
    ccall(:execv, Cint, (Cstring, Ptr{Cstring}), argv[1], [argv; C_NULL])
    error("execv failed")
end
"""
    driver = ldfix * driver
end
script = driver
open(out, "w") do io; JSON3.write(io, Dict("input" => merge(Dict{String,Any}("_script" => script, "_topology" => topology), kv))); end
println(out, " ", filesize(out), " bytes; roles: ", length(roles))
