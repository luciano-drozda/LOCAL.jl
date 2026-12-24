# make_reactant_job.jl: build a one-GPU job that compares STADE with Reactant (XLA plus Enzyme-JaX) on the flow-matching loss (Part B of ../PLAN_scaling_and_enzyme.md).
# Variants: STADE (generated CUDA adjoint of fm_loss.jl, config C) and R (the tensor form of the same loss, compiled with Reactant.@compile, gradient with Enzyme.gradient).
# STADE has two times: reset and call (a training step needs both), and call only (the reset is outside the timer, as in the runtime protocol of ../stade_vs_jax/PROCEDURE.md).
# R computes the gradient of the weights only. STADE also gives the adjoint of x0, x1, tt and freq. Both compute the features (sin, cos, interpolation) inside the timed call.
# One process runs one variant on one size. The order in round 2 is reversed. The STADE process of round 1 saves its gradient. The R process compares with it.
# The R process runs without LD_LIBRARY_PATH (system libcurl and CUDA libraries stay out) and with XLA preallocation off, so that the allocator statistics show the real use.
# The R process runs in the shared environment @reactant (Reactant, Reactant_jll, Enzyme, JSON3) when that folder exists, with no other environment on its load path.
# STADE runs in the environment of the job. Without @reactant, both run in the environment of the job.
# Run: julia make_reactant_job.jl OUT.json [sizes=512:16,8192:128] [calls=30] [topology=gpu_v100] [envab=1] [bisect=new:PKG/old:PKG] [budget_min=100]. Wrap the payload with ../contraction_gate/wrap_clean_ld.py.
include(joinpath(@__DIR__, "..", "..", "src", "STADE.jl"))
using JSON3
out = ARGS[1]
kv = Dict{String,Any}()
for a in ARGS[2:end]
    k, v = split(a, "="; limit = 2)
    kv[k] = k == "sizes" ? String.(split(v, ",")) : (k in ("topology", "bisect") ? String(v) : parse(Int, v))
end
topology = pop!(kv, "topology", "gpu_v100")
tmp = mktempdir()
here(f) = joinpath(@__DIR__, f)
adj = joinpath(tmp, "fm_loss_b.jl"); STADE.stade_adjoint_file(here("fm_loss.jl"), adj; keep_push_pop = false, fuse_ii_loops = true)
cu = joinpath(tmp, "fm_loss_b_cuda.jl"); STADE.stade_cuda_file(adj, cu)
stade_version = "v" * match(r"^version = \"([^\"]+)\"$"m, read(joinpath(@__DIR__, "..", "..", "Project.toml"), String)).captures[1]

# data of one size: the same code in both processes, so the numbers are the same
data_src = raw"""
names = (:w1, :b1, :w2, :b2, :w3, :b3, :w4, :b4)
function make_data(nb, n_h, n_f)
    d_in = 2 + 2 * n_f
    Random.seed!(1234)
    init = Dict{Symbol,Vector{Float64}}(:w1 => randn(n_h * d_in) ./ sqrt(d_in), :b1 => 0.1 .* randn(n_h), :w2 => randn(n_h * n_h) ./ sqrt(n_h), :b2 => 0.1 .* randn(n_h),
        :w3 => randn(n_h * n_h) ./ sqrt(n_h), :b3 => 0.1 .* randn(n_h), :w4 => 0.1 .* randn(2n_h) ./ sqrt(n_h), :b4 => 0.1 .* randn(2))
    x0 = randn(2nb); x1 = randn(2nb); tt = rand(nb)
    return init, x0, x1, tt, 2pi .* collect(1.0:n_f), 1.0 / (2nb)
end
function time_calls(f, calls; reset! = () -> nothing)
    for _ in 1:4; reset!(); f(); end
    ts = Float64[]
    for _ in 1:calls
        reset!(); t = time_ns(); f(); push!(ts, (time_ns() - t) / 1e6)
    end
    sort!(ts)
    return Dict("median_ms" => median(ts), "q1_ms" => ts[max(1, div(length(ts), 4))], "q3_ms" => ts[min(length(ts), div(3 * length(ts), 4) + 1)], "min_ms" => ts[1], "max_ms" => ts[end], "n" => length(ts))
end
errtxt(e) = first(sprint(showerror, e), 1800)
"""

stade_src = "module GB\n" * read(cu, String) * "\nend\nusing CUDA, JSON3, Random, Statistics, Serialization\n" * data_src * raw"""
function run(nb, n_h, n_f, calls, ref, save)
    init, x0h, x1h, tth, freqh, scale = make_data(nb, n_h, n_f)
    d_in = 2 + 2 * n_f
    W = Dict(k => CuArray(init[k]) for k in names)
    x0, x1, tt, freq = CuArray(x0h), CuArray(x1h), CuArray(tth), CuArray(freqh)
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
    gradient!() = (reset!(); call!())
    first_call = @elapsed gradient!()    # with the compilation of the kernels
    g = Dict(k => Array(Gr[k]) for k in names)
    save && serialize(ref, g)
    t = time_calls(gradient!, calls)    # reset and call
    tc = time_calls(call!, calls; reset! = reset!)    # call only: the reset is outside the timer (runtime protocol)
    GC.gc(); CUDA.reclaim()
    base = CUDA.used_memory()
    a = CUDA.@allocated(gradient!())
    return Dict("time" => t, "time_call" => tc, "first_call_s" => first_call, "mem" => Dict("base_mb" => base / 1e6, "alloc_one_call_mb" => a / 1e6, "peak_bound_mb" => (base + a) / 1e6), "driver" => string(CUDA.driver_version()), "gpu" => CUDA.name(CUDA.device()), "host" => gethostname(), "cuda_jl" => string(pkgversion(CUDA)), "loaded" => Dict(string(k.name) => string(pkgversion(m)) for (k, m) in Base.loaded_modules if k.name in ("CUDA", "CUDACore", "GPUCompiler", "LLVM", "NVPTX_LLVM_Backend_jll", "CUDA_Compiler_jll", "CUDA_Runtime_jll", "CUDA_Driver_jll", "cuBLAS")), "cuda_runtime" => string(CUDA.runtime_version()))
end
c = JSON3.read(ARGS[1])
rec = try
    run(Int(c.nb), Int(c.n_h), Int(c.n_f), Int(c.calls), String(c.ref), Bool(c.save))
catch e
    Dict("error" => errtxt(e))
end
println("CHILD ", JSON3.write(rec))
"""

react_src = "using Reactant, Enzyme, JSON3, Random, Statistics, Serialization\n" * data_src * raw"""
function fm_loss_r(w1, b1, w2, b2, w3, b3, w4, b4, x0, x1, tt, freq, scale, nb, n_h, n_f)
    d_in = 2 + 2 * n_f
    X0 = reshape(x0, 2, nb); X1 = reshape(x1, 2, nb); tr = reshape(tt, 1, nb)
    A = freq .* tr
    F = vcat((1.0 .- tr) .* X0 .+ tr .* X1, sin.(A), cos.(A))
    H1 = reshape(w1, d_in, n_h)' * F .+ b1
    H1 = H1 ./ (1.0 .+ exp.(-H1))
    H2 = reshape(w2, n_h, n_h)' * H1 .+ b2
    H2 = H2 ./ (1.0 .+ exp.(-H2))
    H3 = tanh.(reshape(w3, n_h, n_h)' * H2 .+ b3)
    V = reshape(w4, n_h, 2)' * H3 .+ b4
    R = V .- (X1 .- X0)
    return scale * sum(R .* R)
end
function grad_r(w1, b1, w2, b2, w3, b3, w4, b4, x0, x1, tt, freq, scale, nb, n_h, n_f)
    g = Enzyme.gradient(Enzyme.Reverse, Enzyme.Const(fm_loss_r), w1, b1, w2, b2, w3, b3, w4, b4,
                        Enzyme.Const(x0), Enzyme.Const(x1), Enzyme.Const(tt), Enzyme.Const(freq), Enzyme.Const(scale), Enzyme.Const(nb), Enzyme.Const(n_h), Enzyme.Const(n_f))
    return g[1], g[2], g[3], g[4], g[5], g[6], g[7], g[8]
end
stats() = (s = Reactant.XLA.allocatorstats(); Dict("in_use_mb" => s.bytes_in_use / 1e6, "peak_mb" => s.peak_bytes_in_use / 1e6))
function run(nb, n_h, n_f, calls, ref)
    Reactant.set_default_backend("gpu")
    init, x0h, x1h, tth, freqh, scale = make_data(nb, n_h, n_f)
    args = ((Reactant.to_rarray(init[k]) for k in names)..., Reactant.to_rarray(x0h), Reactant.to_rarray(x1h), Reactant.to_rarray(tth), Reactant.to_rarray(freqh))
    rec = Dict{String,Any}("eltype" => string(eltype(args[1])), "device" => string(first(Reactant.devices())), "mem_args" => stats())
    rec["compile_s"] = @elapsed (f = Reactant.@compile sync = true grad_r(args..., scale, nb, n_h, n_f))
    rec["mem_compiled"] = stats()
    call() = (g = f(args..., scale, nb, n_h, n_f); foreach(Reactant.synchronize, g); g)
    rec["first_call_s"] = @elapsed (g = call())
    gr = [Array(x) for x in g]
    if isfile(ref)
        gs = deserialize(ref)
        top = maximum(maximum(abs.(gs[k])) for k in names)
        rec["stade_nonzero"] = top > 0
        rec["max_rel_err_vs_stade"] = maximum(maximum(abs.(gr[i] .- gs[k])) for (i, k) in enumerate(names)) / max(top, 1e-300)
        rec["elements_nonzero"] = sum(count(!=(0.0), x) for x in gr)
    else
        rec["no_reference"] = true
    end
    g = nothing; GC.gc()
    rec["time"] = time_calls(call, calls)
    GC.gc()
    call()
    rec["mem_end"] = stats()
    return rec
end
c = JSON3.read(ARGS[1])
rec = try
    run(Int(c.nb), Int(c.n_h), Int(c.n_f), Int(c.calls), String(c.ref))
catch e
    Dict("error" => errtxt(e))
end
println("CHILD ", JSON3.write(rec))
"""

outer = raw"""
using JSON3, Pkg, TOML
cfg = JSON3.read(ARGS[1])
getc(k, d) = haskey(cfg, k) ? cfg[k] : d
sizes = [Tuple(parse.(Int, split(String(s), ':'))) for s in getc(:sizes, ["512:16"])]
calls = Int(getc(:calls, 30)); n_f = Int(getc(:n_f, 8))
dir = mktempdir(get(ENV, "WORK", tempdir()))
src = Dict("STADE" => raw\"\"\"__STADE__\"\"\", "R" => raw\"\"\"__REACT__\"\"\")
for (k, s) in src; write(joinpath(dir, "child_$k.jl"), s); end
res = Dict{String,Any}("stade_version" => "__VERSION__", "julia" => string(VERSION), "runs" => Any[])
res["versions"] = Dict(string(v.name) => string(v.version) for (_, v) in Pkg.dependencies() if v.name in ("Reactant", "Reactant_jll", "Enzyme", "CUDA"))
here_env = dirname(Base.active_project())
renv = joinpath(dirname(here_env), "reactant")
isfile(joinpath(renv, "Project.toml")) || (renv = here_env)
res["reactant_env"] = renv
if renv != here_env
    deps = TOML.parsefile(joinpath(renv, "Manifest.toml"))["deps"]
    res["reactant_versions"] = Dict(n => string(deps[n][1]["version"]) for n in ("Reactant", "Reactant_jll", "Enzyme", "GPUCompiler", "LLVM") if haskey(deps, n))
end
# bisect = "new:PKG/old:PKG+PKG2": STADE under the old environment, under the current one, and under swapped copies. "new:PKG" is a copy of the current environment with the
# manifest entry of PKG taken from the old one. "old:PKG" is the reverse. The resolver is not used, so one package moves alone (it can fail to load, and that is recorded).
# Each copy has its own temporary depot for new caches. The environments and the depot of the user stay unchanged.
if !isempty(String(getc(:bisect, "")))
    cur = dirname(Base.active_project())
    deadline = time() + 60 * Int(getc(:budget_min, 100))
    files = Dict("new" => ("Project.toml", "Manifest.toml"), "old" => ("Project.toml.bak_before_enzyme_reactant", "Manifest.toml.bak_before_enzyme_reactant"))
    manifest(base) = TOML.parsefile(joinpath(cur, files[base][2]))
    specs = String.(split(String(getc(:bisect, "")), '/'))
    envnames = vcat("old", "new", specs)
    envs = Dict{String,String}(); runenvs = Dict{String,Dict{String,String}}(); res["envs"] = Dict{String,Any}()
    for (i, name) in enumerate(envnames)
        info = Dict{String,Any}()
        base, pkgs = occursin(':', name) ? (String(split(name, ':')[1]), String.(split(split(name, ':')[2], '+'))) : (name, String[])
        d = joinpath(dir, "env_$i"); mkpath(d)
        cp(joinpath(cur, files[base][1]), joinpath(d, "Project.toml"))
        cp(joinpath(cur, "LocalPreferences.toml"), joinpath(d, "LocalPreferences.toml"))
        m = manifest(base); other = manifest(base == "new" ? "old" : "new")
        for n in pkgs
            info["swap " * n] = [get(m["deps"][n][1], "version", ""), get(other["deps"][n][1], "version", "")]
            m["deps"][n] = other["deps"][n]
        end
        open(joinpath(d, "Manifest.toml"), "w") do io; TOML.print(io, m); end
        depot = joinpath(dir, "depot_$i"); mkpath(depot)
        env = copy(ENV); env["JULIA_DEPOT_PATH"] = join(vcat(depot, DEPOT_PATH), ':'); env["JULIA_PKG_PRECOMPILE_AUTO"] = "0"
        pre = copy(env); delete!(pre, "LD_LIBRARY_PATH"); delete!(pre, "LD_PRELOAD")
        e = joinpath(dir, "pkg.err")
        ok = false
        info["precompile_s"] = @elapsed begin
            p = run(pipeline(ignorestatus(setenv(`$(Base.julia_cmd()) --startup-file=no --project=$d -e "using CUDA, JSON3, Random, Statistics, Serialization"`, pre)); stdout = e, stderr = e, append = false))
            ok = p.exitcode == 0
        end
        if ok
            envs[name] = d; runenvs[name] = env
        else
            t = read(e, String); info["error"] = first(t, min(length(t), 900))
        end
        res["envs"][name] = info
        println(stderr, "[bisect] env ", name, " ok=", ok)
    end
    ready = filter(n -> haskey(envs, n), envnames)
    for rnd in 1:2, (nb, n_h) in sizes, name in (rnd == 1 ? ready : reverse(ready))
        time() > deadline && continue
        cc = JSON3.write(Dict("nb" => nb, "n_h" => n_h, "n_f" => n_f, "calls" => calls, "ref" => joinpath(dir, "ref.bin"), "save" => false))
        o = joinpath(dir, "o"); e = joinpath(dir, "e")
        p = run(pipeline(ignorestatus(setenv(`$(Base.julia_cmd()) --startup-file=no --project=$(envs[name]) $(joinpath(dir, "child_STADE.jl")) $cc`, runenvs[name])); stdout = o, stderr = e))
        lines = filter(l -> startswith(l, "CHILD "), split(read(o, String), '\n'))
        r = Dict{String,Any}("size" => "$nb:$n_h", "variant" => name, "round" => rnd, "exit_code" => p.exitcode)
        if isempty(lines)
            t = read(e, String); r["error"] = "no result line. stderr tail: " * last(t, min(length(t), 1500))
        else
            r["result"] = JSON3.read(lines[end][7:end])
        end
        push!(res["runs"], r)
        println(stderr, "[bisect] ", nb, ":", n_h, " round ", rnd, " ", name, " exit ", p.exitcode)
    end
    res["skipped_for_time"] = 2 * length(sizes) * length(ready) - length(res["runs"])
    rm(dir; recursive = true, force = true)
    println(JSON3.write(res))
    exit()
end
# envab = 1: no Reactant. STADE runs under the current environment and under a copy of the environment from before the Enzyme and Reactant install (the .bak files).
envab = Int(getc(:envab, 0)) == 1
oldenv = joinpath(dir, "oldenv")
if envab
    cur = dirname(Base.active_project()); mkpath(oldenv)
    cp(joinpath(cur, "Project.toml.bak_before_enzyme_reactant"), joinpath(oldenv, "Project.toml"))
    cp(joinpath(cur, "Manifest.toml.bak_before_enzyme_reactant"), joinpath(oldenv, "Manifest.toml"))
    cp(joinpath(cur, "LocalPreferences.toml"), joinpath(oldenv, "LocalPreferences.toml"))
    e0 = copy(ENV); delete!(e0, "LD_LIBRARY_PATH"); delete!(e0, "LD_PRELOAD")
    res["oldenv_instantiate_exit"] = run(ignorestatus(setenv(`$(Base.julia_cmd()) --startup-file=no --project=$oldenv -e "import Pkg; Pkg.instantiate()"`, e0))).exitcode
end
pair = envab ? ["STADE", "STADEOLD"] : ["STADE", "R"]
for (nb, n_h) in sizes, rnd in 1:2, v in (isodd(rnd) ? pair : reverse(pair))
    ref = joinpath(dir, "ref_$(nb)_$(n_h).bin")
    env = copy(ENV)
    if v == "R"
        delete!(env, "LD_LIBRARY_PATH"); delete!(env, "LD_PRELOAD"); env["XLA_REACTANT_GPU_PREALLOCATE"] = "false"
        renv == here_env || (env["JULIA_LOAD_PATH"] = "@:@stdlib")
    end
    cc = JSON3.write(Dict("nb" => nb, "n_h" => n_h, "n_f" => n_f, "calls" => calls, "ref" => ref, "save" => rnd == 1))
    o = joinpath(dir, "o"); e = joinpath(dir, "e"); t0 = time()
    proj = v == "STADEOLD" ? oldenv : (v == "R" ? renv : here_env)
    src_name = v == "STADEOLD" ? "STADE" : v
    p = run(pipeline(ignorestatus(setenv(`$(Base.julia_cmd()) --startup-file=no --project=$proj $(joinpath(dir, "child_$src_name.jl")) $cc`, env)); stdout = o, stderr = e))
    lines = filter(l -> startswith(l, "CHILD "), split(read(o, String), '\n'))
    r = Dict{String,Any}("size" => "$nb:$n_h", "variant" => v, "round" => rnd, "exit_code" => p.exitcode, "term_signal" => p.termsignal, "seconds" => time() - t0)
    if isempty(lines)
        t = read(e, String); r["error"] = "no result line. stderr tail: " * last(t, min(length(t), 1500))
    else
        r["result"] = JSON3.read(lines[end][7:end])
    end
    push!(res["runs"], r)
    println(stderr, "[reactant job] ", nb, ":", n_h, " round ", rnd, " ", v, " exit ", p.exitcode, " ", round(time() - t0; digits = 1), " s")
end
rm(dir; recursive = true, force = true)
println(JSON3.write(res))
"""
script = replace(outer, "__STADE__" => stade_src, "__REACT__" => react_src, "__VERSION__" => stade_version)
occursin("\"\"\"", stade_src * react_src) && error("a child source holds a triple quote")
open(out, "w") do io; JSON3.write(io, Dict("input" => merge(Dict{String,Any}("_script" => script, "_topology" => topology), kv))); end
println("wrote $out, $(filesize(out)) bytes")
