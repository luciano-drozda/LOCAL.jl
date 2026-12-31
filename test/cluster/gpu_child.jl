# gpu_child.jl ROOT STADE_PATH MODE FIRST LAST DEADLINE OUT   (started by gpu_parent.jl, see README.md)
# Compiles the CUDA adjoint and HVP of random kernels, runs them on the device and compares each result with the CPU code of the same kernel.
# MODE seeds: seeds FIRST..LAST. MODE list: the seeds of FIRST, a comma-separated list. MODE corpus: the files of random-corpus, FIRST is a name filter.
# With RK_DRY=1 the CPU stand-in replaces CUDA: a test of this harness on a machine without a GPU. It compiles no kernel.
const root, stade_path, mode_, first_, last_, deadline_, outpath = ARGS
const DRY = get(ENV, "RK_DRY", "") == "1"
const t0 = time()
using Random
if !DRY
    using CUDA
    CUDA.allowscalar(false)
end
println("T using ", round(Int, time() - t0))
include(stade_path)
include(joinpath(root, "test", "random_lib.jl"))

# Julia can segfault after it frees a throwaway module that a function was built in (see validate_gather_stencil.jl)
const VG_KEEP = Module[]
vg_module(name) = (m = Module(name); push!(VG_KEEP, m); m)

function vg_gpu(out, field, small)
    backend = STADE.cgen_backend_cuda(); opts = rk_gpu_options(small)
    pinit = STADE.stade_gpu(out.initstacks, backend; opts...)
    pgen = STADE.stade_gpu(getfield(out, field), backend; init_hosts = Dict{Symbol,Expr}(pinit.host.args[1].args[1] => pinit.host), opts...)
    host = STADE.cgen_shrink_stacks(pinit.host, pgen.dead_stacks, pgen.compact_stacks)
    mod = vg_module(:RandomGpu)
    Core.eval(mod, :(using Main.CUDA))
    DRY && Core.eval(mod, :(const CuArray = CUDA.TArray))
    foreach(x -> Core.eval(mod, x), vcat(pinit.helpers, pgen.helpers, pinit.kernels, Expr[host], pgen.kernels, Expr[pgen.host]))
    return (init = Core.eval(mod, host.args[1].args[1]), gen = Core.eval(mod, pgen.host.args[1].args[1]))
end

function vg_cpu(out, field)
    mod = vg_module(:RandomCpu)
    return (init = Core.eval(mod, out.initstacks), gen = Core.eval(mod, getfield(out, field)))
end

vg_up(v) = v isa AbstractArray ? Main.CUDA.CuArray(Array(v)) : v
vg_down(v) = v isa Main.CUDA.CuArray ? Array(v) : v

# every argument after the run, and the return value
function vg_call(fns, names, ints, vals, args, device)
    up = device ? vg_up : identity
    stacks = STADE.val_init_stacks(fns.init, Any[up(haskey(ints, n) ? ints[n] : deepcopy(vals[n])) for n in names])
    call = Any[up(deepcopy(a)) for a in args]
    ret = Base.invokelatest(fns.gen, call..., stacks...)
    device && !DRY && Main.CUDA.synchronize()
    return Any[(device ? Any[vg_down(a) for a in call] : call)..., ret]
end

# the largest difference relative to the size of the values. Inf for a different shape, NaN stays NaN
function vg_gap(g, c)
    c === nothing && return 0.0
    if c isa Tuple || (c isa AbstractArray && eltype(c) === Any)
        length(g) == length(c) || return Inf
        worst = 0.0
        for (x, y) in zip(g, c)
            d = vg_gap(x, y); (isnan(d) || d > worst) && (worst = d); isnan(worst) && break
        end
        return worst
    end
    if c isa AbstractArray
        size(g) == size(c) || return Inf
        eltype(c) <: AbstractFloat || return g == c ? 0.0 : Inf
        isempty(c) && return 0.0
        top = maximum(abs, c)
        return maximum(abs.(g .- c) ./ (1 .+ abs.(c) .+ 1e-3 * top))
    end
    c isa Integer && return g == c ? 0.0 : Inf
    return abs(g - c) / (1 + abs(c))
end

vg_finite(x) = x === nothing ? true : x isa Number ? isfinite(x) : all(vg_finite, x)

function vg_large_inputs(seed, args)
    rng = Random.Xoshiro(seed + 32452843)
    n = DRY ? rand(rng, 34:40) : rand(rng, 257:1100); m = DRY ? rand(rng, 5:7) : rand(rng, 33:70)
    len = :m in args ? n * m : n
    ints = Dict{Symbol,Any}(); values = Dict{Symbol,Any}()
    for a in args
        a === :n && (ints[a] = n)
        a === :m && (ints[a] = m)
        a === :nt && (ints[a] = rand(rng, 1:3))
        a === :k0 && (ints[a] = rand(rng, 1:n))
        a in (:a, :b, :y, :z) && (values[a] = 2 .* rand(rng, len) .- 1)
        a === :s && (values[a] = 2 .* rand(rng, 1) .- 1)
        a === :c && (values[a] = 2 * rand(rng) - 1)
        a === :idx && (values[a] = rand(rng, 1:n, n))
        a === :perm && (values[a] = randperm(rng, n))
    end
    return ints, values
end

vg_line(e) = first(replace(sprint(showerror, e), r"\s+" => " "), 300)

# one kernel: "status|config=result|..." with result ok, shared_primal, nonfinite, refused, wrong(..) or crash(..)
function vg_check(expr, seed)
    kernel = STADE.parse_kernel(expr)
    ints, values = rk_inputs(seed, kernel.sig.args)
    status, ref = rk_reference(seed, kernel, expr, ints, values, vg_module(:RandomKernel))
    status === :ok || return string(status)
    rows = String[]
    sets = Any[]
    for (label, (si, sv)) in (("small", (ints, values)), ("large", vg_large_inputs(seed, kernel.sig.args)))
        x0 = STADE.val_flatten(kernel, sv)
        rng = Random.Xoshiro(seed + 49979687)
        w = label == "small" ? ref.w : STADE.val_randn(rng, length(x0))
        v = label == "small" ? ref.v : STADE.val_randn(rng, length(x0))
        primal = try rk_primal_shares(expr, kernel.sig.args, si, sv) catch e; return "primal_error|" * vg_line(e) end
        push!(sets, (label = label, ints = si, values = sv, x0 = x0, w = w, v = v, shared = !isempty(primal)))
    end
    seen = Dict{Symbol,Any}()
    for (mode, field) in ((:gpu, :adjoint), (:gpu_hvp, :hvp)), fuse in (false, true)
        name = string(mode, fuse ? "_fuse" : "")
        out = try
            rk_generate((mode, false, fuse), expr)
        catch e
            whole = sprint(showerror, e)
            push!(rows, name * (any(p -> occursin(p, whole), rk_refusals()) ? "=refused" : "=crash(generate: $(vg_line(e)))"))
            continue
        end
        code = Base.remove_linenums!(deepcopy(Expr(:block, out.initstacks, getfield(out, field))))
        fuse && get(seen, mode, nothing) == code && continue
        seen[mode] = code
        gpu, cpu = try
            (vg_gpu(out, field, iseven(seed)), vg_cpu(out, field))
        catch e
            push!(rows, name * "=crash(build: $(vg_line(e)))"); continue
        end
        names = Symbol[a for a in out.initstacks.args[1].args[2:end]]
        for s in sets
            tag = name * "_" * s.label
            stage = "cpu"
            try
                vals = STADE.val_unflatten(kernel, s.ints, s.values, s.x0)
                bars = STADE.val_unflatten(kernel, s.ints, s.values, copy(s.w))
                args = mode === :gpu ? STADE.val_adjoint_call_args(kernel.sig, s.ints, vals, bars, ()) :
                       STADE.val_hvp_call_args(kernel.sig, s.ints, vals, bars, STADE.val_unflatten(kernel, s.ints, s.values, copy(s.v)),
                                               STADE.val_zeros_like(kernel, s.values), ())
                want = vg_call(cpu, names, s.ints, vals, args, false)
                vg_finite(want) || (push!(rows, tag * "=nonfinite"); continue)
                stage = "gpu"
                got = vg_call(gpu, names, s.ints, vals, args, true)
                gap = vg_gap(got, want)
                push!(rows, tag * (gap <= 1e-8 ? "=ok" : s.shared ? "=shared_primal" : "=wrong(largest relative difference $gap)"))
            catch e
                e isa InterruptException && rethrow()
                push!(rows, tag * "=crash($stage: $(vg_line(e)))")
            end
        end
    end
    return "ok|" * join(rows, "|")
end

function vg_main()
    DRY || println("device: ", Main.CUDA.name(Main.CUDA.device()))
    println("T ready ", round(Int, time() - t0), " ", mode_); flush(stdout)
    items = if mode_ == "list"
        [(s, () -> rk_kernel(parse(Int, s)).expr, parse(Int, s)) for s in split(first_, ",")]
    elseif mode_ == "seeds"
        [(string(s), () -> rk_kernel(s).expr, s) for s in parse(Int, first_):parse(Int, last_)]
    else
        dir = joinpath(root, "test", "random-corpus")
        [(string(f, "#", s), () -> STADE.io_read_corpus_entry(joinpath(dir, f)), s)
         for f in sort(readdir(dir)) if endswith(f, ".jl") && occursin(first_, f) for s in (1, 2)]
    end
    open(outpath, "a") do io
        for (k, (label, expr, seed)) in enumerate(items)
            time() > parse(Float64, deadline_) && break
            println(io, "START ", label); flush(io)
            line = try vg_check(expr(), seed) catch e; "harness_error|" * vg_line(e) end
            println(io, "DONE ", label, " ", line); flush(io)
            println("T done ", label, " ", round(Int, time() - t0)); flush(stdout)
            k % 20 == 0 && (GC.gc(); DRY || Main.CUDA.reclaim())
        end
    end
end
vg_main()
