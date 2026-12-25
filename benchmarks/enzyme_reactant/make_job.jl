# make_job.jl: build a one-GPU job that compares STADE with Enzyme.jl and Reactant on loop kernels (Part B of ../PLAN_scaling_and_enzyme.md).
# Variants: STADE_C (keep_push_pop=false, fuse_ii_loops=true), STADE_A (also primal_outputs=false and fresh_gradient=true),
# Enzyme (CUDA.jl kernels of enzyme_ports.jl; for mpnn_gather also Enzyme_tuned and Enzyme_unrolled), Enzyme_storefree (ez_storefree.jl), Reactant (array forms of tensor_forms.jl, compiled with Reactant.@compile).
# Kernel raising (raise_forms.jl): the variants raise.FORM (raise=true, raise_first=true) and kernelad.FORM (optimize=:kernelad) give the
# CUDA.jl kernels of enzyme_ports.jl to Reactant. Forms: direct; tuned (mpnn_gather); fixedblock and hostsum (mg2d_poisson).
# The item atomic_sum:nN raises one CUDA.@atomic sum of N squares (variant raise.direct only). A variant that fails is not run again.
# One process runs one variant on one size. Round 2 runs the variants in the reverse order. The first STADE_C run of an item that ends saves its gradient, the later runs compare with it.
# Every variant computes the gradient of sum(seed .* output). The reset of the arrays is outside the timer.
# STADE and Enzyme run in the environment of the job. Reactant runs in a temporary copy of the shared environment @reactant, with NNlib added to the copy.
# Run: julia make_job.jl OUT.json items=mpnn_gather:bench_1e5,mpnn_gather:bench_1e6 [variants=...] [rounds=2] [calls=30] [child_s=900] [budget_min=110]
# Wrap the payload with ../contraction_gate/wrap_clean_ld.py.
include(joinpath(@__DIR__, "..", "..", "src", "STADE.jl"))
using JSON3
out = ARGS[1]
cfg = Dict{String,Any}("variants" => ["STADE_C", "STADE_A", "Enzyme", "Reactant"], "rounds" => 2, "calls" => 30, "child_s" => 900, "budget_min" => 110)
for a in ARGS[2:end]
    k, v = split(a, "="; limit = 2)
    cfg[k] = k in ("items", "variants") ? String.(split(v, ",")) : parse(Int, v)
end
items = cfg["items"]
kernels = filter(!=("atomic_sum"), unique(String(split(i, ':')[1]) for i in items))
here(f...) = joinpath(@__DIR__, f...)
kit = here("..", "stade_vs_jax")
kernel_file(k) = first(p for p in (joinpath(kit, "kernels", s, k * ".jl") for s in ("solvers", "nn")) if isfile(p))
stade_version = "v" * match(r"^version = \"([^\"]+)\"$"m, read(here("..", "..", "Project.toml"), String)).captures[1]

# the generated file without its package manager lines
strip_pkg(txt) = join(filter(l -> !occursin(r"^import Pkg\s*$|^haskey\(Pkg", l), split(txt, "\n")), "\n")
tmp = mktempdir()
modules = IOBuffer()
for k in kernels, (cfg_name, po, fresh) in (("C", true, false), ("A", false, true))
    b = joinpath(tmp, "$(k)_$(cfg_name)_b.jl"); c = joinpath(tmp, "$(k)_$(cfg_name)_cuda.jl")
    STADE.stade_adjoint_file(kernel_file(k), b; keep_push_pop = false, fuse_ii_loops = true, primal_outputs = po)
    STADE.stade_cuda_file(b, c; (fresh ? (fresh_gradient = true,) : NamedTuple())...)
    println(modules, "module G", cfg_name, "_", k, "\n", strip_pkg(read(c, String)), "\nend")
end

common = read(joinpath(kit, "tools", "inputs.jl"), String) * "\n" * read(here("problem.jl"), String) * raw"""
errtxt(e) = first(sprint(showerror, e), 1800)
function quartiles(ts)
    s = sort(ts)
    return Dict("median_ms" => median(s), "q1_ms" => s[max(1, div(length(s), 4))], "q3_ms" => s[min(length(s), div(3 * length(s), 4) + 1)], "min_ms" => s[1], "n" => length(s))
end
# warm-up and timed calls by the time of one warm call; the timed loop stops after 180 s
function time_calls(f, calls; reset! = () -> nothing)
    reset!(); probe = @elapsed f()
    warm, n = probe < 1 ? (4, calls) : probe <= 5 ? (2, min(10, calls)) : (1, min(5, calls))
    for _ in 1:warm; reset!(); f(); end
    ts = Float64[]; t0 = time()
    for _ in 1:n
        reset!(); t = time_ns(); f(); push!(ts, (time_ns() - t) / 1e6)
        time() - t0 > 180 && break
    end
    return quartiles(ts)
end
"""

julia_child = String(take!(modules)) * "\nusing CUDA, Enzyme, JSON3, Random, Statistics, Serialization, LinearAlgebra\n" * common * read(here("enzyme_ports.jl"), String) * read(here("ez_storefree.jl"), String) * raw"""
function run_child(kernel, size, variant, ref, save, calls, heap_mb)
    rec = Dict{String,Any}()
    args, seeds = cmp_problem(kernel, size)
    host = Dict{Symbol,Any}(args)
    floats = [n for (n, v) in args if cmp_isfloatarr(v)]
    start = Dict{Symbol,Vector{Float64}}(n => (haskey(seeds, n) ? seeds[n] : zeros(length(host[n]))) for n in floats)
    A = Dict{Symbol,Any}(n => (v isa AbstractArray ? CuArray(v) : v) for (n, v) in args)
    G = Dict{Symbol,Any}(n => CuArray(start[n]) for n in floats)
    reset!() = (for n in floats; copyto!(A[n], host[n]); copyto!(G[n], start[n]); end; CUDA.synchronize())
    steps = nothing
    if variant in ("Enzyme_tuned", "Enzyme_unrolled")
        CUDA.limit!(CUDA.LIMIT_MALLOC_HEAP_SIZE, heap_mb * 1024 * 1024)
        a = NamedTuple(n => A[n] for (n, _) in args)
        d = NamedTuple(n => G[n] for n in floats)
        dst = CuArray(reduce(vcat, [fill(v, host[:rowptr][v+1] - host[:rowptr][v]) for v in 1:host[:nn]]))
        grad!, stepsf = variant == "Enzyme_tuned" ? (ez_mpnn_tuned_gradient!, ez_mpnn_tuned_steps) : (ez_mpnn_unrolled_gradient!, ez_mpnn_unrolled_steps)
        call! = () -> (grad!(:cuda, a, d, dst); CUDA.synchronize())
        steps = () -> stepsf(:cuda, a, d, dst)
    elseif variant == "Enzyme_storefree"
        # no CUDA.limit!: the device heap keeps its default size, so a cache of the inner loops would not fit
        a = NamedTuple(n => A[n] for (n, _) in args)
        d = NamedTuple(n => G[n] for n in floats)
        call! = () -> (ez_sf_gradient!(kernel, :cuda, a, d); CUDA.synchronize())
        steps = () -> ez_sf_stepsfor(kernel, :cuda, a, d)
    elseif variant == "Enzyme"
        # Enzyme in a kernel allocates its cache with malloc on the device heap. The default heap is 8 MB.
        CUDA.limit!(CUDA.LIMIT_MALLOC_HEAP_SIZE, heap_mb * 1024 * 1024)
        a = NamedTuple(n => A[n] for (n, _) in args)
        d = NamedTuple(n => G[n] for n in floats)
        call! = () -> (ez_gradient!(kernel, :cuda, a, d); CUDA.synchronize())
        kernel == "mpnn_gather" && (steps = () -> ez_mpnn_steps(:cuda, a, d))
    else
        m = getfield(Main, Symbol(variant == "STADE_C" ? "GC_" : "GA_", kernel))
        fb = getfield(m, Symbol(kernel, "_b_cuda")); init = getfield(m, Symbol("initstacks_", kernel, "_b_cuda"))
        vals = Base.invokelatest(cmp_adjoint_args, fb, init, A, G)
        call! = () -> (Base.invokelatest(fb, vals...); CUDA.synchronize())
    end
    reset!()
    rec["first_call_s"] = @elapsed call!()
    reset!(); call!()
    outputs = cmp_outputs(kernel); wrt = cmp_gradients(kernel)
    g = Dict(n => Array(G[n]) for n in wrt)
    rec["elements_nonzero"] = sum(count(!=(0.0), g[n]) for n in wrt)
    after = Dict(n => Array(A[n]) for n in outputs)
    if variant == "STADE_C"
        # the primal, and a central difference of sum(seed .* output) along one random direction
        m = getfield(Main, Symbol("GC_", kernel)); prim = getfield(m, Symbol(kernel, "_cuda"))
        pcall!() = (Base.invokelatest(prim, (A[n] for (n, _) in args)...); CUDA.synchronize())
        reset!(); pcall!()
        ref_out = Dict(n => Array(A[n]) for n in outputs)
        rec["outputs_after_gradient_vs_primal"] = maximum(cmp_rel_err(after, ref_out, [n]) for n in outputs)
        rng = MersenneTwister(7)
        dirs = Dict(n => randn(rng, length(host[n])) for n in wrt)
        if kernel == "mg2d_poisson"   # the direction keeps the zero frames: it moves only the entries that are not zero in u and f
            for n in wrt
                dirs[n] .*= host[:u] .!= 0
            end
        end
        h = 1e-6
        function loss(s)
            reset!()
            for n in wrt
                copyto!(A[n], host[n] .+ s .* dirs[n])
            end
            pcall!()
            return sum(dot(seeds[n], Array(A[n])) for n in outputs)
        end
        fd = (loss(h) - loss(-h)) / (2h)
        ad = sum(dot(g[n], dirs[n]) for n in wrt)
        rec["central_difference_rel_err"] = abs(fd - ad) / max(abs(ad), 1e-300)
        rec["primal_time"] = time_calls(pcall!, calls; reset! = reset!)
        save && serialize(ref, (g, ref_out))
    end
    if isfile(ref)
        gs, ref_out = deserialize(ref)
        rec["max_rel_err_vs_stade"] = cmp_rel_err(g, gs, wrt)
        rec["outputs_rel_err_vs_stade_primal"] = Dict(string(n) => cmp_rel_err(after, ref_out, [n]) for n in outputs)
    else
        rec["no_reference"] = true
    end
    rec["time"] = time_calls(call!, calls; reset! = reset!)
    if rec["time"]["median_ms"] < 1000
        ev = Float64[]
        for _ in 1:10
            reset!(); push!(ev, 1e3 * (CUDA.@elapsed call!()))
        end
        rec["time_events"] = quartiles(ev)
    end
    if steps !== nothing
        # the time of each loop of one gradient call (CUDA events)
        reset!()
        rec["per_loop_ms"] = [Dict("loop" => name, "ms" => 1e3 * (CUDA.@elapsed f())) for (name, f) in steps()]
    end
    GC.gc(); CUDA.reclaim()
    base = CUDA.used_memory()
    reset!(); a = CUDA.@allocated(call!())
    rec["mem"] = Dict("live_mb" => base / 1e6, "alloc_one_call_mb" => a / 1e6, "driver_used_mb" => (CUDA.total_memory() - CUDA.free_memory()) / 1e6)
    return rec
end
c = JSON3.read(ARGS[1])
rec = try
    run_child(String(c.kernel), String(c.size), String(c.variant), String(c.ref), Bool(c.save), Int(c.calls), Int(c.heap_mb))
catch e
    Dict("error" => errtxt(e))
end
println("CHILD ", JSON3.write(rec))
"""

reactant_child = "using Reactant, Enzyme, NNlib, JSON3, Random, Statistics, Serialization\n" * common *
                 replace(read(here("tensor_forms.jl"), String), r"^using NNlib$"m => "") * read(here("reactant_variant.jl"), String) * raw"""
stats() = (s = Reactant.XLA.allocatorstats(); Dict("in_use_mb" => s.bytes_in_use / 1e6, "peak_mb" => s.peak_bytes_in_use / 1e6))
function run_child(kernel, size, ref, calls)
    Reactant.set_default_backend("gpu")
    rec = Dict{String,Any}()
    args, seeds = cmp_problem(kernel, size)
    loss, xs, cs, idx = rx_problem(kernel, args, seeds)
    xr = map(Reactant.to_rarray, (xs..., cs..., idx...))
    nx = Val(length(xs))
    rec["device"] = string(first(Reactant.devices()))
    rec["mem_args"] = stats()
    rec["compile_s"] = @elapsed (fn = Reactant.@compile sync = true rx_gradient(loss, nx, xr...))
    call!() = (out = fn(loss, nx, xr...); foreach(Reactant.synchronize, out); out)
    rec["first_call_s"] = @elapsed (out = call!())
    wrt = cmp_gradients(kernel)
    g = Dict(n => Array(out[i]) for (i, n) in enumerate(wrt))
    rec["elements_nonzero"] = sum(count(!=(0.0), g[n]) for n in wrt)
    rec["eltype"] = string(eltype(g[wrt[1]]))
    if isfile(ref)
        gs, _ = deserialize(ref)
        rec["max_rel_err_vs_stade"] = cmp_rel_err(g, gs, wrt)
    else
        rec["no_reference"] = true
    end
    out = nothing; GC.gc()
    rec["time"] = time_calls(() -> (call!(); nothing), calls)
    GC.gc(); call!()
    rec["mem"] = stats()
    return rec
end
c = JSON3.read(ARGS[1])
rec = try
    run_child(String(c.kernel), String(c.size), String(c.ref), Int(c.calls))
catch e
    Dict("error" => errtxt(e))
end
println("CHILD ", JSON3.write(rec))
"""

raise_child = "using Reactant, Enzyme, CUDA, JSON3, Random, Statistics, Serialization\nusing Reactant: Const\n" * common *
              read(here("enzyme_ports.jl"), String) * read(here("raise_forms.jl"), String) * read(here("reactant_variant.jl"), String) * raw"""
# the CPU backend has no allocator statistics
stats() = try
    s = Reactant.XLA.allocatorstats()
    Dict{String,Any}("in_use_mb" => s.bytes_in_use / 1e6, "peak_mb" => s.peak_bytes_in_use / 1e6)
catch e
    Dict{String,Any}("error" => errtxt(e))
end

function sum_kernel!(nrm, r, n)
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    i <= n && (CUDA.@atomic nrm[1] += r[i] * r[i])
    return nothing
end
sum_run!(nrm, r) = (@cuda threads = 256 blocks = cld(length(r), 256) sum_kernel!(nrm, r, length(r)); nothing)

function run_child(kernel, size, variant, ref, calls)
    mode, form = String.(split(variant, '.'))
    Reactant.set_default_backend("gpu")
    rec = Dict{String,Any}("cuda_functional" => CUDA.functional(), "device" => string(first(Reactant.devices())))
    if kernel == "atomic_sum"
        n = parse(Int, size[2:end])
        r = collect(1.0:n) ./ n
        nrm = Reactant.to_rarray([0.0]); xr = Reactant.to_rarray(r)
        Reactant.@jit raise = true raise_first = true sum_run!(nrm, xr)
        rec["sum_raised"] = Array(nrm)[1]; rec["sum_expected"] = sum(abs2, r)
        return rec
    end
    args, seeds = cmp_problem(kernel, size)
    loss, xs, cs = rk_problem(kernel, form, args, seeds)
    xr = map(Reactant.to_rarray, (xs..., cs...))
    nx = Val(length(xs))
    rec["mem_args"] = stats()
    rec["compile_s"] = @elapsed begin
        fn = if mode == "raise"
            Reactant.@compile sync = true raise = true raise_first = true rx_gradient(loss, nx, xr...)
        else
            Reactant.@compile sync = true optimize = :kernelad rx_gradient(loss, nx, xr...)
        end
    end
    call!() = (out = Base.invokelatest(fn, loss, nx, xr...); foreach(Reactant.synchronize, out); out)
    rec["first_call_s"] = @elapsed (out = call!())
    wrt = cmp_gradients(kernel)
    g = Dict(n => Array(out[i]) for (i, n) in enumerate(wrt))
    rec["elements_nonzero"] = sum(count(!=(0.0), g[n]) for n in wrt)
    rec["eltype"] = string(eltype(g[wrt[1]]))
    if isfile(ref)
        gs, _ = deserialize(ref)
        rec["max_rel_err_vs_stade"] = cmp_rel_err(g, gs, wrt)
        rec["rel_err_by_array"] = Dict(string(n) => cmp_rel_err(g, gs, [n]) for n in wrt)
    else
        rec["no_reference"] = true
    end
    out = nothing; GC.gc()
    rec["time"] = time_calls(() -> (call!(); nothing), calls)
    GC.gc(); call!()
    rec["mem"] = stats()
    return rec
end
c = JSON3.read(ARGS[1])
# these forms change the thread index of every kernel; the change is its own top level statement, before the trace
endswith(String(c.variant), r"fixedblock|hostsum") && rk_fixed_block()
rec = try
    run_child(String(c.kernel), String(c.size), String(c.variant), String(c.ref), Int(c.calls))
catch e
    Dict("error" => errtxt(e))
end
println("CHILD ", JSON3.write(rec))
"""

outer = raw"""
using JSON3, Pkg, TOML, CUDA
cfg = JSON3.read(ARGS[1])
items = String.(cfg.items); variants = String.(cfg.variants)
rounds = Int(cfg.rounds); calls = Int(cfg.calls); child_s = Int(cfg.child_s); deadline = time() + 60 * Int(cfg.budget_min)
heap_mb = haskey(cfg, :heap_mb) ? Int(cfg.heap_mb) : 2048
dir = mktempdir(get(ENV, "WORK", tempdir()))
write(joinpath(dir, "child_julia.jl"), raw\"\"\"__JULIA__\"\"\")
write(joinpath(dir, "child_reactant.jl"), raw\"\"\"__REACTANT__\"\"\")
write(joinpath(dir, "child_raise.jl"), raw\"\"\"__RAISE__\"\"\")
res = Dict{String,Any}("stade_version" => "__VERSION__", "julia" => string(VERSION), "gpu" => CUDA.name(CUDA.device()), "host" => gethostname(), "driver" => string(CUDA.driver_version()), "cuda_runtime" => string(CUDA.runtime_version()), "runs" => Any[])
res["versions"] = Dict(string(v.name) => string(v.version) for (_, v) in Pkg.dependencies() if v.name in ("CUDA", "Enzyme", "Enzyme_jll", "GPUCompiler", "LLVM"))
here_env = dirname(Base.active_project())
renv = joinpath(dirname(here_env), "reactant")
rtmp = joinpath(dir, "renv")
raising = any(v -> occursin('.', v), variants)
uses_renv(v) = v == "Reactant" || occursin('.', v)
# the forms of raise_forms.jl that exist for a kernel
function applies(kernel, v)
    kernel == "atomic_sum" && return v == "raise.direct"
    occursin('.', v) || return true
    form = split(v, '.')[2]
    return form == "direct" || (form == "tuned" && kernel == "mpnn_gather") || (form == "fixedblock" && kernel != "mpnn_gather") || (form == "hostsum" && kernel == "mg2d_poisson")
end
if any(uses_renv, variants)
    e0 = copy(ENV); delete!(e0, "LD_LIBRARY_PATH"); delete!(e0, "LD_PRELOAD"); e0["JULIA_LOAD_PATH"] = "@:@stdlib"
    log = joinpath(dir, "pkg.log")
    # no quote in this code: the text is inside a raw string of the job builder
    specs = "Pkg.PackageSpec(name = String(:NNlib))" * (raising ? ", Pkg.PackageSpec(name = String(:CUDA), version = string(VersionNumber(6, 4, 1)))" : "")
    # CUDA 6.4.1 needs an older indirect package, so PRESERVE_ALL can fail to resolve
    attempts = Any[]
    for level in ("PRESERVE_ALL", "PRESERVE_DIRECT")
        rm(rtmp; force = true, recursive = true); mkpath(rtmp)
        for f in ("Project.toml", "Manifest.toml", "LocalPreferences.toml")
            isfile(joinpath(renv, f)) && (cp(joinpath(renv, f), joinpath(rtmp, f)); chmod(joinpath(rtmp, f), 0o644))
        end
        code = "import Pkg; Pkg.add([$specs]; preserve = Pkg.$level)"
        p = run(pipeline(ignorestatus(setenv(`$(Base.julia_cmd()) --startup-file=no --project=$rtmp -e $code`, e0)); stdout = log, stderr = log))
        push!(attempts, Dict("level" => level, "exit" => p.exitcode, "head" => p.exitcode == 0 ? "" : first(read(log, String), 2500)))
        p.exitcode == 0 && break
    end
    res["renv_attempts"] = attempts
    res["renv_add_exit"] = attempts[end]["exit"]
    if isfile(joinpath(rtmp, "Manifest.toml"))
        deps = TOML.parsefile(joinpath(rtmp, "Manifest.toml"))["deps"]
        res["reactant_versions"] = Dict(n => string(deps[n][1]["version"]) for n in ("Reactant", "Reactant_jll", "Enzyme", "NNlib", "CUDA", "GPUCompiler", "GPUArraysCore", "GPUArrays", "LLVM") if haskey(deps, n))
    end
end
failed = Set{Tuple{String,String}}()
for item in items
    kernel, size = String.(split(item, ':'))
    ref = joinpath(dir, "ref_$(kernel)_$(size).bin")
    for rnd in 1:rounds, v in (isodd(rnd) ? variants : reverse(variants))
        applies(kernel, v) || continue
        r = Dict{String,Any}("kernel" => kernel, "size" => size, "variant" => v, "round" => rnd)
        push!(res["runs"], r)
        if time() > deadline
            r["skipped"] = "job time budget"
            continue
        end
        if (item, v) in failed
            r["skipped"] = "failed in an earlier round"
            continue
        end
        env = copy(ENV)
        if uses_renv(v)
            delete!(env, "LD_LIBRARY_PATH"); delete!(env, "LD_PRELOAD"); env["XLA_REACTANT_GPU_PREALLOCATE"] = "false"; env["JULIA_LOAD_PATH"] = "@:@stdlib"
        end
        child = v == "Reactant" ? "child_reactant.jl" : occursin('.', v) ? "child_raise.jl" : "child_julia.jl"
        proj = uses_renv(v) ? rtmp : here_env
        cc = JSON3.write(Dict("kernel" => kernel, "size" => size, "variant" => v, "ref" => ref, "save" => !isfile(ref), "calls" => calls, "heap_mb" => heap_mb))
        o = joinpath(dir, "o"); e = joinpath(dir, "e"); t0 = time()
        p = run(pipeline(ignorestatus(setenv(`$(Base.julia_cmd()) --startup-file=no --project=$proj $(joinpath(dir, child)) $cc`, env)); stdout = o, stderr = e); wait = false)
        while process_running(p) && time() - t0 < child_s
            sleep(1)
        end
        if process_running(p)
            kill(p, Base.SIGKILL); r["time_limit_s"] = child_s
        end
        wait(p)
        r["exit_code"] = p.exitcode; r["term_signal"] = p.termsignal; r["seconds"] = time() - t0
        lines = filter(l -> startswith(l, "CHILD "), split(read(o, String), '\n'))
        if isempty(lines)
            t = read(e, String); r["error"] = "no result line. stderr head: " * first(t, 900) * " ... tail: " * last(t, 900)
        else
            r["result"] = JSON3.read(lines[end][7:end])
        end
        (!haskey(r, "result") || haskey(r["result"], "error")) && push!(failed, (item, v))
        println(stderr, "[job] ", item, " round ", rnd, " ", v, " exit ", p.exitcode, " ", round(time() - t0; digits = 1), " s")
        # the partial result also goes to a file, in case the job reaches its time limit
        write(joinpath(get(ENV, "WORK", tempdir()), "enzyme_reactant_partial.json"), JSON3.write(res))
    end
end
rm(dir; recursive = true, force = true)
println(JSON3.write(res))
"""
occursin("\"\"\"", julia_child * reactant_child * raise_child) && error("a child source holds a triple quote")
script = replace(outer, "__JULIA__" => julia_child, "__REACTANT__" => reactant_child, "__RAISE__" => raise_child, "__VERSION__" => stade_version)
open(out, "w") do io
    JSON3.write(io, Dict("input" => merge(Dict{String,Any}("_script" => script, "_topology" => get(ENV, "TOPOLOGY", "gpu_v100")), cfg)))
end
# the child sources next to the payload, for a syntax check
write(out * ".julia_child.jl", julia_child); write(out * ".reactant_child.jl", reactant_child); write(out * ".raise_child.jl", raise_child)
println("wrote $out, $(filesize(out)) bytes")
