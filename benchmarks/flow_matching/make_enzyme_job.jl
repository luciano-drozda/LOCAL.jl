# make_enzyme_job.jl: build a one-GPU job that compares STADE with Enzyme.jl on the flow-matching loss (Part B of ../PLAN_scaling_and_enzyme.md).
# Variants: STADE (generated CUDA adjoint of fm_loss.jl, config C), E1 (Enzyme.jl on CUDA.jl kernels, ports of the loops) and E2 (Enzyme.jl on CuArray operations). See fm_enzyme.jl.
# Reactant has its own job (the CUDA artifact of Reactant_jll must be on the depot first).
# The gradient of E1 and E2 covers the weights only. STADE also gives the adjoint of x0, x1, tt and freq. The timed region of every variant holds the reset of the gradient buffers and the call.
# Phases (input field "phases"): check (gradient of E1 and E2 against STADE and against central differences), time (two rounds in reverse order, 4 warm-up calls and 30 timed calls), mem (reduced protocol: all variants in one process).
# Input fields: sizes (list of "nb:n_h", default 512:16), phases, calls (default 30), n_f (default 8).
# Run: julia make_enzyme_job.jl OUT.json [sizes=512:16,8192:128] [phases=check,time,mem] [calls=30] [variants=STADE,E1,E2] [rounds=2]. One process runs one variant (a crash of one variant does not stop the job). Wrap the payload with ../contraction_gate/wrap_clean_ld.py (V100 job path).
include(joinpath(@__DIR__, "..", "..", "src", "STADE.jl"))
using JSON3
out = ARGS[1]
kv = Dict{String,Any}()
for a in ARGS[2:end]
    k, v = split(a, "="; limit = 2)
    kv[k] = k in ("sizes", "variants") ? String.(split(v, ",")) : (k == "phases" ? String(v) : parse(Int, v))
end
tmp = mktempdir()
here(f) = joinpath(@__DIR__, f)
adj = joinpath(tmp, "fm_loss_b.jl"); STADE.stade_adjoint_file(here("fm_loss.jl"), adj; keep_push_pop = false, fuse_ii_loops = true)
cu = joinpath(tmp, "fm_loss_b_cuda.jl"); STADE.stade_cuda_file(adj, cu)
stade_version = "v" * match(r"^version = \"([^\"]+)\"$"m, read(joinpath(@__DIR__, "..", "..", "Project.toml"), String)).captures[1]
script = "module GB\n" * read(cu, String) * "\nend\n" * """
using CUDA, Enzyme, JSON3, Random, Statistics, Pkg
""" * read(here("fm_enzyme.jl"), String) * raw"""
cfg = JSON3.read(ARGS[1])
getc(k, d) = haskey(cfg, k) ? cfg[k] : d
names = (:w1, :b1, :w2, :b2, :w3, :b3, :w4, :b4)
sync() = CUDA.synchronize()
settle() = (GC.gc(); CUDA.reclaim(); GC.gc(); CUDA.reclaim())
drv_mb() = (CUDA.total_memory() - CUDA.free_memory()) / 1e6
errtxt(e, bt = nothing) = first(sprint(showerror, e), 700) * (bt === nothing ? "" : " BT: " * first(sprint(Base.show_backtrace, bt), 2500))

# One variant on one size in this process (a failure of one variant must not stop the others, so the parent starts one process for each variant).
function run_child(nb, n_h, n_f, variant, phases, calls, heap_mb)
    d_in = 2 + 2 * n_f
    rec = Dict{String,Any}("nb" => nb, "n_h" => n_h, "n_f" => n_f, "variant" => variant)
    Random.seed!(1234)
    init = Dict{Symbol,Vector{Float64}}(:w1 => randn(n_h * d_in) ./ sqrt(d_in), :b1 => 0.1 .* randn(n_h), :w2 => randn(n_h * n_h) ./ sqrt(n_h), :b2 => 0.1 .* randn(n_h),
        :w3 => randn(n_h * n_h) ./ sqrt(n_h), :b3 => 0.1 .* randn(n_h), :w4 => 0.1 .* randn(2n_h) ./ sqrt(n_h), :b4 => 0.1 .* randn(2))
    W = Dict(k => CuArray(init[k]) for k in names)
    freq = CuArray(2pi .* collect(1.0:n_f))
    x0 = CuArray(randn(2nb)); x1 = CuArray(randn(2nb)); tt = CuArray(rand(nb))
    scale = 1.0 / (2nb)
    Gr = Dict(k => CUDA.zeros(Float64, length(init[k])) for k in names)
    x0b = CUDA.zeros(Float64, 2nb); x1b = CUDA.zeros(Float64, 2nb); ttb = CUDA.zeros(Float64, nb); freqb = CUDA.zeros(Float64, n_f)
    gl = CUDA.zeros(Float64, 1); glb = CuArray([1.0])
    feat = CUDA.zeros(Float64, nb * d_in); featb = CUDA.zeros(Float64, nb * d_in)
    hs = [CUDA.zeros(Float64, nb * n_h) for _ in 1:6]
    function stade_gradient!()
        for k in names; fill!(Gr[k], 0.0); end
        fill!(gl, 0.0); fill!(glb, 1.0); fill!(x0b, 0.0); fill!(x1b, 0.0); fill!(ttb, 0.0); fill!(freqb, 0.0); fill!(featb, 0.0)
        for h in hs; fill!(h, 0.0); end
        GB.fm_loss_b_cuda(gl, glb, x0, x0b, x1, x1b, tt, ttb, freq, freqb, W[:w1], Gr[:w1], W[:b1], Gr[:b1], W[:w2], Gr[:w2], W[:b2], Gr[:b2], W[:w3], Gr[:w3], W[:b3], Gr[:b3], W[:w4], Gr[:w4], W[:b4], Gr[:b4],
                          scale, 0.0, feat, featb, hs[1], hs[2], hs[3], hs[4], hs[5], hs[6], n_h, nb, n_f)
        return nothing
    end
    S = enz_state(nb, n_h, n_f, W, freq, x0, x1, tt)
    local f
    if variant == "STADE"
        f = stade_gradient!
    elseif variant == "E1"
        f = () -> enz_gradient!(S, scale)
    elseif variant == "E2"
        enz_forward!(S, scale); sync()
        F = reshape(S[:feat], d_in, nb); T = reshape(x1, 2, nb) .- reshape(x0, 2, nb)
        f = () -> enz_tensor_gradient!(S, F, T, scale)
    else
        error("unknown variant $variant")
    end
    # Enzyme in a kernel allocates its cache with malloc on the device heap. The default heap is 8 MB.
    rec["heap_limit_default_bytes"] = try CUDA.limit(CUDA.LIMIT_MALLOC_HEAP_SIZE) catch e; "n/a" end
    if variant != "STADE"
        try CUDA.limit!(CUDA.LIMIT_MALLOC_HEAP_SIZE, heap_mb * 1024 * 1024) catch e; rec["heap_set_error"] = errtxt(e) end
    end
    rec["heap_limit_bytes"] = try CUDA.limit(CUDA.LIMIT_MALLOC_HEAP_SIZE) catch e; "n/a" end
    # reference gradient of STADE
    stade_gradient!(); sync()
    gs = Dict(k => Array(Gr[k]) for k in names)
    top = maximum(maximum(abs.(gs[k])) for k in names)
    rec["stade_nonzero"] = top > 0
    rec["first_call_s"] = @elapsed (f(); sync())
    if "check" in phases
        chk = Dict{String,Any}()
        f(); sync()
        g = variant == "STADE" ? Gr : S[:G]
        gv = Dict(k => Array(g[k]) for k in names)
        chk["elements_changed"] = sum(count(!=(0.0), gv[k]) for k in names)
        chk["max_rel_err_vs_stade"] = maximum(maximum(abs.(gv[k] .- gs[k])) for k in names) / max(top, 1e-300)
        chk["per_array"] = Dict(string(k) => maximum(abs.(gv[k] .- gs[k])) / max(top, 1e-300) for k in names)
        # central differences of the loss of the forward kernels at a few entries
        if variant == "STADE"
            loss_of() = (enz_forward!(S, scale); sync(); Array(S[:loss])[1])
            fd = Any[]
            for (k, idxs) in ((:w1, [1, 7, 13]), (:w2, [1, 5, n_h + 3]), (:w4, [1, 2, n_h + 1]), (:b2, [1, 2]))
                for ix in idxs
                    ix <= length(init[k]) || continue
                    h = 1e-6; v0 = Array(W[k])[ix]
                    CUDA.@allowscalar W[k][ix] = v0 + h; lp = loss_of()
                    CUDA.@allowscalar W[k][ix] = v0 - h; lm = loss_of()
                    CUDA.@allowscalar W[k][ix] = v0
                    push!(fd, Dict("array" => string(k), "index" => ix, "fd" => (lp - lm) / (2h), "stade" => gs[k][ix], "rel_err" => abs((lp - lm) / (2h) - gs[k][ix]) / max(abs(gs[k][ix]), 1e-12)))
                end
            end
            chk["central_differences"] = fd; chk["central_max_rel_err"] = maximum(x["rel_err"] for x in fd)
        end
        rec["check"] = chk
    end
    if "time" in phases
        for _ in 1:4; f(); end; sync()
        ts = Float64[]
        for _ in 1:calls
            sync(); t = time_ns(); f(); sync(); push!(ts, (time_ns() - t) / 1e6)
        end
        sort!(ts)
        rec["time"] = Dict("median_ms" => median(ts), "q1_ms" => ts[max(1, div(length(ts), 4))], "q3_ms" => ts[min(length(ts), div(3 * length(ts), 4) + 1)], "min_ms" => ts[1], "max_ms" => ts[end], "n" => length(ts))
    end
    if "mem" in phases
        settle(); d0 = drv_mb(); l0 = CUDA.used_memory() / 1e6
        for _ in 1:3; f(); end; sync()
        a = CUDA.@allocated(f()); sync()
        rec["mem"] = Dict("alloc_one_call_mb" => a / 1e6, "live_now_mb" => CUDA.used_memory() / 1e6, "live_delta_since_start_mb" => CUDA.used_memory() / 1e6 - l0, "driver_delta_mb" => drv_mb() - d0, "driver_total_mb" => drv_mb())
    end
    return rec
end

if haskey(cfg, :child)
    c = cfg[:child]
    rec = try
        run_child(Int(c[:nb]), Int(c[:n_h]), Int(c[:n_f]), String(c[:variant]), split(String(c[:phases]), ","), Int(c[:calls]), Int(c[:heap_mb]))
    catch e
        Dict("error" => errtxt(e, catch_backtrace()), "variant" => String(c[:variant]), "nb" => Int(c[:nb]), "n_h" => Int(c[:n_h]))
    end
    println("CHILD ", JSON3.write(rec))
else
    phases = String(getc(:phases, "check,time,mem"))
    sizes = [Tuple(parse.(Int, split(String(s), ':'))) for s in getc(:sizes, ["512:16"])]
    calls = Int(getc(:calls, 30)); n_f = Int(getc(:n_f, 8))
    variants = collect(String.(getc(:variants, ["STADE", "E1", "E2"])))
    rounds = Int(getc(:rounds, 2)); heap_mb = Int(getc(:heap_mb, 2048))
    res = Dict{String,Any}("gpu" => CUDA.name(CUDA.device()), "cuda_runtime" => string(CUDA.runtime_version()), "driver" => string(CUDA.driver_version()), "stade_version" => "__STADE_VERSION__", "julia" => string(VERSION))
    res["versions"] = Dict(string(v.name) => string(v.version) for (_, v) in Pkg.dependencies() if v.name in ("Enzyme", "EnzymeCore", "Enzyme_jll", "CUDA", "CUDACore", "GPUCompiler", "LLVM"))
    res["runs"] = Any[]
    # round 1 runs the variants in the given order, round 2 in the reverse order. The check and the memory phases run in round 1 only.
    for (nb, n_h) in sizes, rnd in 1:rounds, v in (isodd(rnd) ? variants : reverse(variants))
        ph = rnd == 1 ? phases : "time"
        cc = Dict("child" => Dict("nb" => nb, "n_h" => n_h, "n_f" => n_f, "variant" => v, "phases" => ph, "calls" => calls, "heap_mb" => heap_mb))
        outf = joinpath(get(ENV, "WORK", "/tmp"), "enz_child_" * string(getpid()) * ".out")
        errf = joinpath(get(ENV, "WORK", "/tmp"), "enz_child_" * string(getpid()) * ".err")
        t0 = time()
        proc = run(pipeline(ignorestatus(`$(Base.julia_cmd()) --startup-file=no --project=$(Base.active_project()) $PROGRAM_FILE $(JSON3.write(cc))`); stdout = outf, stderr = errf); wait = true)
        lines = filter(l -> startswith(l, "CHILD "), split(read(outf, String), '\n'))
        r = Dict{String,Any}("size" => "$nb:$n_h", "variant" => v, "round" => rnd, "exit_code" => proc.exitcode, "seconds" => time() - t0)
        if isempty(lines)
            er = read(errf, String)
            r["error"] = "no result line. stderr tail: " * last(er, min(length(er), 1500))
        else
            r["result"] = JSON3.read(lines[end][7:end])
        end
        push!(res["runs"], r)
        println(stderr, "[enzyme job] ", nb, ":", n_h, " round ", rnd, " ", v, " exit ", proc.exitcode, " ", round(time() - t0; digits = 1), " s")
    end
    println(JSON3.write(res))
end
"""
script = replace(script, "__STADE_VERSION__" => stade_version)
open(out, "w") do io; JSON3.write(io, Dict("input" => merge(Dict{String,Any}("_script" => script, "_topology" => "gpu_v100"), kv))); end
println("wrote $out, $(filesize(out)) bytes")
