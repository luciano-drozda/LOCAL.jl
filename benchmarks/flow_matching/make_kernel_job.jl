# make_kernel_job.jl: build a V100 job that compares the STADE CUDA adjoint of fm_loss.jl kernel by kernel under different package sets.
# Each variant is a temporary copy of an environment, as in the bisect mode of make_reactant_job.jl: "old" (before the Enzyme and Reactant install),
# "new" (current), or "new:PKG+PKG2" (current with the manifest entries of PKG taken from the old one). The user environment and depot stay unchanged.
# For each variant the job records: the call-only time, the device time per kernel (CUDA.@profile), the registers and local memory of each kernel after
# the driver compiled it, and the optimized LLVM IR and PTX of each kernel (a base64 tar.gz in the result).
# Two more variants test the atomics. "relaxed" is the current environment, with each CUDA.@atomic of the generated code replaced by an atomicrmw with
# monotonic ordering. "latest" is a new temporary environment with the newest CUDA.jl that the resolver accepts, without Enzyme and Reactant.
# The first variant saves its gradient. The other variants record their largest relative difference from it. rounds=2 reverses the order in round 2.
# Run: julia make_kernel_job.jl OUT.json [nb=262144] [n_h=128] [variants=old/new/new:GPUCompiler+NVPTX_LLVM_Backend_jll] [rounds=1] [code=1]. Wrap the payload with ../contraction_gate/wrap_clean_ld.py.
include(joinpath(@__DIR__, "..", "..", "src", "STADE.jl"))
using JSON3
out = ARGS[1]
kv = Dict{String,Any}("nb" => 262144, "n_h" => 128, "variants" => "old/new/new:GPUCompiler+NVPTX_LLVM_Backend_jll", "rounds" => 1, "code" => 1)
for a in ARGS[2:end]
    k, v = split(a, "="; limit = 2)
    kv[k] = k == "variants" ? String(v) : parse(Int, v)
end
tmp = mktempdir()
here(f) = joinpath(@__DIR__, f)
adj = joinpath(tmp, "fm_loss_b.jl"); STADE.stade_adjoint_file(here("fm_loss.jl"), adj; keep_push_pop = false, fuse_ii_loops = true)
cu = joinpath(tmp, "fm_loss_b_cuda.jl"); STADE.stade_cuda_file(adj, cu)

# the relaxed form of the atomics: the same statements, with the ordering written in the LLVM IR
relaxed_head = raw"""
macro __rlx(ex)
    ex.head in (:(+=), :(-=)) && ex.args[1].head === :ref && length(ex.args[1].args) == 2 || error("unexpected atomic form: $ex")
    a, i = ex.args[1].args
    v = ex.head === :(+=) ? ex.args[2] : :(-($(ex.args[2])))
    return esc(:(__rlx_add!(pointer($a, Int($i)), $v)))
end
@inline __rlx_add!(p::Core.LLVMPtr{Float64,1}, v::Float64) = Base.llvmcall(\"\"\"
    %p = bitcast i8 addrspace(1)* %0 to double addrspace(1)*
    %r = atomicrmw fadd double addrspace(1)* %p, double %1 syncscope("device") monotonic
    ret void\"\"\", Cvoid, Tuple{Core.LLVMPtr{Float64,1},Float64}, p, v)
@inline __rlx_add!(p::Core.LLVMPtr{Float64,3}, v::Float64) = Base.llvmcall(\"\"\"
    %p = bitcast i8 addrspace(3)* %0 to double addrspace(3)*
    %r = atomicrmw fadd double addrspace(3)* %p, double %1 syncscope("device") monotonic
    ret void\"\"\", Cvoid, Tuple{Core.LLVMPtr{Float64,3},Float64}, p, v)
"""
cuda_text = read(cu, String)
natomic = count("CUDA.@atomic", cuda_text)
natomic > 0 || error("no CUDA.@atomic in the generated code")
relaxed_text = replace(cuda_text, "CUDA.@atomic" => "@__rlx")

child_tail = raw"""
using CUDA, JSON3, Random, Statistics, Base64, Serialization
errtxt(e) = first(sprint(showerror, e), 1500)
function run(nb, n_h, n_f, dump, ref, save)
    d_in = 2 + 2 * n_f
    Random.seed!(1234)
    init = Dict{Symbol,Vector{Float64}}(:w1 => randn(n_h * d_in) ./ sqrt(d_in), :b1 => 0.1 .* randn(n_h), :w2 => randn(n_h * n_h) ./ sqrt(n_h), :b2 => 0.1 .* randn(n_h),
        :w3 => randn(n_h * n_h) ./ sqrt(n_h), :b3 => 0.1 .* randn(n_h), :w4 => 0.1 .* randn(2n_h) ./ sqrt(n_h), :b4 => 0.1 .* randn(2))
    names = (:w1, :b1, :w2, :b2, :w3, :b3, :w4, :b4)
    W = Dict(k => CuArray(init[k]) for k in names)
    x0 = CuArray(randn(2nb)); x1 = CuArray(randn(2nb)); tt = CuArray(rand(nb)); freq = CuArray(2pi .* collect(1.0:n_f)); scale = 1.0 / (2nb)
    Gr = Dict(k => CUDA.zeros(Float64, length(init[k])) for k in names)
    x0b = CUDA.zeros(Float64, 2nb); x1b = CUDA.zeros(Float64, 2nb); ttb = CUDA.zeros(Float64, nb); freqb = CUDA.zeros(Float64, n_f)
    gl = CUDA.zeros(Float64, 1); glb = CuArray([1.0])
    feat = CUDA.zeros(Float64, nb * d_in); featb = CUDA.zeros(Float64, nb * d_in)
    hs = [CUDA.zeros(Float64, nb * n_h) for _ in 1:6]
    function reset!()
        for k in names; fill!(Gr[k], 0.0); end
        fill!(gl, 0.0); fill!(glb, 1.0); fill!(x0b, 0.0); fill!(x1b, 0.0); fill!(ttb, 0.0); fill!(freqb, 0.0); fill!(featb, 0.0)
        for h in hs; fill!(h, 0.0); end
        CUDA.synchronize()
        return nothing
    end
    function call!()
        GB.fm_loss_b_cuda(gl, glb, x0, x0b, x1, x1b, tt, ttb, freq, freqb, W[:w1], Gr[:w1], W[:b1], Gr[:b1], W[:w2], Gr[:w2], W[:b2], Gr[:b2], W[:w3], Gr[:w3], W[:b3], Gr[:b3], W[:w4], Gr[:w4], W[:b4], Gr[:b4],
                          scale, 0.0, feat, featb, hs[1], hs[2], hs[3], hs[4], hs[5], hs[6], n_h, nb, n_f)
        CUDA.synchronize()
        return nothing
    end
    rec = Dict{String,Any}("device" => CUDA.name(CUDA.device()), "driver" => string(CUDA.driver_version()), "runtime" => string(CUDA.runtime_version()))
    reset!()
    rec["cuda_jl"] = string(pkgversion(CUDA))
    # the first call compiles every kernel: dump the code there
    try
        CUDA.@device_code dir = dump call!()
    catch e
        rec["dump_error"] = errtxt(e)
    end
    reset!(); call!()
    g = Dict(k => Array(Gr[k]) for k in names)
    top = maximum(maximum(abs.(g[k])) for k in names)
    rec["grad_max_abs"] = top
    if save
        serialize(ref, g)
    elseif isfile(ref)
        g0 = deserialize(ref)
        rec["max_rel_diff_vs_first"] = maximum(maximum(abs.(g[k] .- g0[k])) for k in names) / max(top, 1e-300)
    end
    for _ in 1:3; reset!(); call!(); end
    ts = Float64[]
    for _ in 1:30
        reset!(); t = time_ns(); call!(); push!(ts, (time_ns() - t) / 1e6)
    end
    rec["call_ms"] = median(ts)
    reps = 5
    try
        reset!()
        prof = CUDA.@profile begin
            for _ in 1:reps; call!(); end
        end
        d = prof.device
        agg = Dict{String,Any}()
        for i in eachindex(d.name)
            e = get!(agg, d.name[i], Dict{String,Any}("calls" => 0, "total_ms" => 0.0, "grid" => string(d.grid[i]), "block" => string(d.block[i])))
            e["calls"] += 1
            e["total_ms"] += 1000 * (d.stop[i] - d.start[i])
        end
        rec["kernels"] = [Dict("name" => k, "calls_per_run" => v["calls"] / reps, "ms_per_run" => v["total_ms"] / reps, "grid" => v["grid"], "block" => v["block"]) for (k, v) in agg]
    catch e
        rec["profile_error"] = errtxt(e)
    end
    # registers and local memory (spills and stack) of each kernel, after the driver compiled the PTX
    api = isdefined(CUDA, :attributes) ? CUDA : CUDA.CUDACore
    attrs = Dict{String,Any}()
    files = isdir(dump) ? readdir(dump) : String[]
    for f in files
        endswith(f, ".asm") || continue
        try
            ptx = read(joinpath(dump, f), String)
            m = match(r"\.entry\s+([A-Za-z0-9_$]+)", ptx)
            m === nothing && continue
            fn = CUDA.CuFunction(CUDA.CuModule(ptx), String(m.captures[1]))
            a = api.attributes(fn)
            attrs[f] = Dict("entry" => String(m.captures[1]), "regs" => Int(a[api.FUNC_ATTRIBUTE_NUM_REGS]), "local_bytes" => Int(a[api.FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES]),
                            "ptx_lines" => count('\n', ptx))
        catch e
            attrs[f] = Dict("error" => first(errtxt(e), 300))
        end
    end
    rec["attributes"] = attrs
    # atomics in the PTX of all kernels, by instruction name
    ops = Dict{String,Int}()
    for f in files
        endswith(f, ".asm") || continue
        for m in eachmatch(r"\b(?:atom|red)(?:\.[a-z0-9_]+)+", read(joinpath(dump, f), String))
            ops[m.match] = get(ops, m.match, 0) + 1
        end
    end
    rec["ptx_atomics"] = ops
    # keep the optimized IR and the PTX
    for f in files
        endswith(f, ".asm") || endswith(f, ".opt.ll") || rm(joinpath(dump, f))
    end
    tgz = dump * ".tgz"
    e2 = copy(ENV); delete!(e2, "LD_LIBRARY_PATH"); delete!(e2, "LD_PRELOAD")
    Base.run(setenv(`tar czf $tgz -C $dump .`, e2))
    c.code == 1 && (rec["code_tgz_b64"] = base64encode(read(tgz)))
    return rec
end
c = JSON3.read(ARGS[1])
rec = try
    run(Int(c.nb), Int(c.n_h), 8, String(c.dump), String(c.ref), Bool(c.save))
catch e
    Dict("error" => errtxt(e))
end
println("CHILD ", JSON3.write(rec))
"""
child = "module GB\n" * cuda_text * "\nend\n" * child_tail
child_relaxed = "module GB\n" * relaxed_head * relaxed_text * "\nend\n" * child_tail

outer = raw"""
using JSON3, TOML
cfg = JSON3.read(ARGS[1])
dir = mktempdir(get(ENV, "WORK", tempdir()))
write(joinpath(dir, "child.jl"), raw\"\"\"__CHILD__\"\"\")
write(joinpath(dir, "child_relaxed.jl"), raw\"\"\"__RELAXED__\"\"\")
cur = dirname(Base.active_project())
files = Dict("new" => ("Project.toml", "Manifest.toml"), "old" => ("Project.toml.bak_before_enzyme_reactant", "Manifest.toml.bak_before_enzyme_reactant"))
manifest(base) = TOML.parsefile(joinpath(cur, files[base][2]))
res = Dict{String,Any}("julia" => string(VERSION), "nb" => Int(cfg.nb), "n_h" => Int(cfg.n_h), "variants" => Any[])
names = String.(split(String(cfg.variants), '/'))
envs = Dict{String,Any}()
for (i, name) in enumerate(names)
    r = Dict{String,Any}("variant" => name)
    env = copy(ENV); env["JULIA_PKG_PRECOMPILE_AUTO"] = "0"
    if name == "relaxed" || name == "new"
        envs[name] = (cur, env, r)
        continue
    end
    d = joinpath(dir, "env_$i"); mkpath(d)
    depot = joinpath(dir, "depot_$i"); mkpath(depot)
    env["JULIA_DEPOT_PATH"] = join(vcat(depot, DEPOT_PATH), ':')
    cp(joinpath(cur, "LocalPreferences.toml"), joinpath(d, "LocalPreferences.toml"))
    if name == "latest"
        pre = copy(env); delete!(pre, "LD_LIBRARY_PATH"); delete!(pre, "LD_PRELOAD")
        e = joinpath(dir, "pkg.err")
        p = run(pipeline(ignorestatus(setenv(`$(Base.julia_cmd()) --startup-file=no --project=$d -e "import Pkg; Pkg.UPDATED_REGISTRY_THIS_SESSION[] = true; Pkg.add(map(string, [:CUDA, :CUDA_Runtime_jll, :JSON3]))"`, pre)); stdout = e, stderr = e))
        if p.exitcode != 0
            t = read(e, String); r["error"] = "Pkg.add failed: " * last(t, min(length(t), 1500))
            envs[name] = (nothing, env, r)
            continue
        end
        m = TOML.parsefile(joinpath(d, "Manifest.toml"))
    else
        base, pkgs = occursin(':', name) ? (String(split(name, ':')[1]), String.(split(split(name, ':')[2], '+'))) : (name, String[])
        cp(joinpath(cur, files[base][1]), joinpath(d, "Project.toml"))
        m = manifest(base); other = manifest(base == "new" ? "old" : "new")
        for n in pkgs
            m["deps"][n] = other["deps"][n]
        end
        open(joinpath(d, "Manifest.toml"), "w") do io; TOML.print(io, m); end
    end
    r["versions"] = Dict(n => get(m["deps"][n][1], "version", "") for n in ("CUDA", "GPUCompiler", "NVPTX_LLVM_Backend_jll", "LLVM", "GPUArrays") if haskey(m["deps"], n))
    envs[name] = (d, env, r)
end
for rnd in 1:Int(cfg.rounds), name in (isodd(rnd) ? names : reverse(names))
    d, env, info = envs[name]
    d === nothing && (rnd == 1 && push!(res["variants"], info); continue)
    r = copy(info); r["round"] = rnd
    first_run = rnd == 1 && name == names[1]
    cc = JSON3.write(Dict("nb" => Int(cfg.nb), "n_h" => Int(cfg.n_h), "dump" => joinpath(dir, "dump_$(name)_$rnd" |> x -> replace(x, r"[:+]" => "_")),
                          "ref" => joinpath(dir, "ref.bin"), "save" => first_run, "code" => rnd == 1 ? Int(cfg.code) : 0))
    o = joinpath(dir, "o"); e = joinpath(dir, "e")
    child = joinpath(dir, name == "relaxed" ? "child_relaxed.jl" : "child.jl")
    p = run(pipeline(ignorestatus(setenv(`$(Base.julia_cmd()) --startup-file=no --project=$d $child $cc`, env)); stdout = o, stderr = e))
    lines = filter(l -> startswith(l, "CHILD "), split(read(o, String), '\n'))
    r["exit_code"] = p.exitcode
    if isempty(lines)
        t = read(e, String); r["error"] = "no result line. stderr tail: " * last(t, min(length(t), 2000))
    else
        r["result"] = JSON3.read(lines[end][7:end])
    end
    push!(res["variants"], r)
    println(stderr, "[kernels] ", name, " round ", rnd, " exit ", p.exitcode)
end
rm(dir; recursive = true, force = true)
println(JSON3.write(res))
"""
# the relaxed child holds triple quotes (its LLVM IR), so both children go into the outer script as escaped strings
script = replace(outer, "raw\"\"\"__CHILD__\"\"\"" => repr(child), "raw\"\"\"__RELAXED__\"\"\"" => repr(child_relaxed))
Meta.parseall(script).args[end] isa Expr && Meta.parseall(script).args[end].head in (:error, :incomplete) && error("outer script does not parse")
for c in (child, child_relaxed)
    any(x -> x isa Expr && x.head in (:error, :incomplete), Meta.parseall(c).args) && error("child script does not parse")
end
open(out, "w") do io; JSON3.write(io, Dict("input" => merge(Dict{String,Any}("_script" => script, "_topology" => "gpu_v100"), kv))); end
println("wrote $out, $(filesize(out)) bytes")
