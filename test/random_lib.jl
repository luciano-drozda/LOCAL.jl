# random_lib.jl
#
# Random kernels that obey skill-stade, and the checks of their derivatives. Include STADE.jl first. Plan: claude/plan-random-kernel-tester.md.
# The primal is the truth: each derivative is compared with a reference that comes from it, and only the primal can discard a kernel.
# A kernel is a sequence of one to three blocks over shared arrays, so that loops interact (a later block writes what an earlier one reads).
using Random

rk_pick(rng, v) = v[rand(rng, 1:length(v))]

rk_shapes() = [:elem, :fused, :stencil, :reduce, :gather, :scatter_add, :scatter_perm]

# ---- generator ----

# a smooth expression over `leaves`; max and min are kinks, which the primal-only smoothness test discards when a draw sits on one
function rk_expr(rng, leaves, depth)
    (depth <= 0 || rand(rng) < 0.25) && return deepcopy(rk_pick(rng, leaves))
    a = rk_expr(rng, leaves, depth - 1)
    r = rand(rng, 1:14)
    r == 1 && return :(sin($a))
    r == 2 && return :(cos($a))
    r == 3 && return :(tanh($a))
    r == 4 && return :(exp(-($a * $a)))
    r == 5 && return :(sqrt(1.0 + $a * $a))
    r == 6 && return :(log(1.0 + $a * $a))
    b = rk_expr(rng, leaves, depth - 1)
    r == 7 && return :($a + $b)
    r == 8 && return :($a - $b)
    r <= 10 && return :($a * $b)
    r == 11 && return :($a / (1.0 + $b * $b))
    r == 12 && return :(max($a, $b))
    r == 13 && return :(min($a, $b))
    return :(abs($a))
end

rk_has_ref(e) = e isa Expr && (e.head === :ref || any(rk_has_ref, e.args))
rk_reads(e, x) = e == x || (e isa Expr && any(a -> rk_reads(a, x), e.args))

# a right-hand side that reads at least one of the array elements in `reads`
function rk_rhs(rng, reads, extra = Any[]; depth = 3)
    e = rk_expr(rng, vcat(Any[deepcopy(r) for r in reads], Any[:c, 0.5], extra), depth)
    return rk_has_ref(e) ? e : :($e * $(deepcopy(rk_pick(rng, reads))))
end

# one block: its statements. `st` carries what earlier blocks did (a reduction exists, the arrays read so far)
function rk_block(rng, kind::Symbol, k::Int, st)
    sources = [:a, :b, :y, :z]; targets = [:y, :z, :a]
    t = rk_pick(rng, targets)
    others = filter(!=(t), sources)
    sum1 = st.reduced[] && kind !== :reduce ? Any[:(s[1])] : Any[]
    if kind === :elem
        r1 = :($(rk_pick(rng, sources))[i]); r2 = :($(rk_pick(rng, sources))[i])
        v = rand(rng, 1:3)
        body = if v == 1
            Any[:($t[i] = $(rk_rhs(rng, [r1, r2], sum1)))]
        elseif v == 2
            Any[:($t[i] = $t[i] + $(rk_rhs(rng, [r1, r2], sum1)))]
        else
            u = Symbol(:u, k); w = Symbol(:w, k)
            Any[:($u = $r1), :($w = $(rk_expr(rng, Any[u, r2, :c], 2)) + $u), :($t[i] = $(rk_expr(rng, Any[u, w, :c], 2)) * $w)]
        end
        return Any[Expr(:for, :(i = 1:n), Expr(:block, body...))]
    elseif kind === :fused
        s1 = rk_pick(rng, sources); s2 = rk_pick(rng, others); s3 = rk_pick(rng, others)
        acc = rand(rng) < 0.3
        reads = acc ? Any[:($s2[i]), :($s3[j])] : Any[:($s1[k]), :($s2[i]), :($s3[j])]
        rhs = rk_rhs(rng, reads, sum1)
        w = rand(rng) < 0.5 ? :k : :((i - 1) * m + j)
        assign = acc ? :($t[k] = $t[k] + $rhs) : :($t[$w] = $rhs)
        return Any[Expr(:for, :(k = 1:n * m), Expr(:block, :(i = div(k - 1, m) + 1), :(j = mod(k - 1, m) + 1), assign))]
    elseif kind === :stencil
        s = rk_pick(rng, others)
        inner = rk_rhs(rng, [:($s[i - 1]), :($s[i]), :($s[i + 1])], sum1)
        return Any[:($t[1] = $(rk_rhs(rng, [:($s[1])]; depth = 1))), :($t[n] = $(rk_rhs(rng, [:($s[n])]; depth = 1))),
                   Expr(:for, :(i = 2:n - 1), Expr(:block, :($t[i] = $inner)))]
    elseif kind === :reduce
        reads = Any[:($(rk_pick(rng, sources))[i]), :($(rk_pick(rng, sources))[i])]
        st.reduced[] = true
        return Any[Expr(:for, :(i = 1:n), Expr(:block, :(s[1] = s[1] + $(rk_rhs(rng, reads)))))]
    elseif kind === :gather
        src = rk_pick(rng, others); other = rk_pick(rng, sources)
        rhs = rk_rhs(rng, [:($src[j]), :($other[i])], sum1)
        # the gathered element must be read: an index that nothing uses is not an index, and STADE would type `idx` as a float array
        rk_reads(rhs, :($src[j])) || (rhs = :($rhs + $src[j]))
        assign = rand(rng) < 0.3 && other !== t ? :($t[i] = $t[i] + $rhs) : :($t[i] = $rhs)
        return Any[Expr(:for, :(i = 1:n), Expr(:block, :(j = idx[i]), assign))]
    else
        reads = Any[:($(rk_pick(rng, others))[i]), :($(rk_pick(rng, others))[i])]
        rhs = rk_rhs(rng, reads, sum1)
        # a plain write goes through a permutation (the contract STADE trusts); an accumulation may repeat an index
        index = kind === :scatter_add ? :(idx[i]) : :(perm[i])
        assign = kind === :scatter_add ? :($t[j] = $t[j] + $rhs) : :($t[j] = $rhs)
        return Any[Expr(:for, :(i = 1:n), Expr(:block, :(j = $index), assign))]
    end
end

rk_refs!(acc::Vector{Any}, e) = (e isa Expr && (e.head === :ref ? push!(acc, e) : foreach(a -> rk_refs!(acc, a), e.args)); acc)

# local temporaries in the body of a loop, a value that the reverse sweep needs: `u = <element>; w = sin(u) * u`, then the value written uses both.
# fuse_ii_loops acts on such locals only. The last statement of the body is the array assignment; of an accumulation only the addend changes
function rk_add_temps!(rng, loop, k)
    body = loop.args[2].args
    assign = body[end]
    lhs, rhs = assign.args
    accumulate = rhs isa Expr && rhs.head === :call && rhs.args[1] === :+ && length(rhs.args) == 3 && rhs.args[2] == lhs
    addend = accumulate ? rhs.args[3] : rhs
    refs = rk_refs!(Any[], addend)
    isempty(refs) && return loop
    r = rk_pick(rng, refs)
    u = Symbol(:u, k); w = Symbol(:w, k)
    op = rk_pick(rng, [:sin, :cos, :tanh])
    new = :($addend * $w + $u)
    insert!(body, length(body), :($u = $r))
    insert!(body, length(body), :($w = $op($u) * $u))
    body[end] = :($lhs = $(accumulate ? :($lhs + $new) : new))
    return loop
end

function rk_symbols!(acc::Set{Symbol}, e)
    e isa Symbol && return push!(acc, e)
    e isa Expr || return acc
    foreach(x -> rk_symbols!(acc, x), e.args)
    return acc
end

# the arrays a statement writes
function rk_written!(acc::Set{Symbol}, e)
    e isa Expr || return acc
    e.head === :(=) && e.args[1] isa Expr && e.args[1].head === :ref && push!(acc, e.args[1].args[1])
    foreach(x -> rk_written!(acc, x), e.args)
    return acc
end

# the kernel of one seed: (expr, shapes of its blocks, features)
function rk_kernel(seed::Int)
    rng = Random.Xoshiro(seed)
    shapes = Symbol[rk_pick(rng, rk_shapes()) for _ in 1:rand(rng, 1:3)]
    st = (reduced = Ref(false),)
    stmts = Any[]; features = Set{Symbol}(shapes); seen = Set{Symbol}()
    for (k, kind) in enumerate(shapes)
        block = rk_block(rng, kind, k, st)
        # the last statement of a block is its loop (a stencil has its two boundary statements before it)
        if rand(rng) < 0.4 && !any(s -> s isa Expr && s.head === :(=) && s.args[1] === Symbol(:u, k), block[end].args[2].args)
            rk_add_temps!(rng, block[end], k)
            push!(features, :temps)
        end
        written = Set{Symbol}(); foreach(s -> rk_written!(written, s), block)
        isempty(intersect(written, seen)) || push!(features, :write_after_use)
        foreach(s -> rk_symbols!(seen, s), block)
        append!(stmts, block)
    end
    args = Symbol[a for a in (:a, :b, :y, :z, :s, :idx, :perm, :c, :n, :m) if a in seen]
    expr = Expr(:function, Expr(:call, :rk, args...), Expr(:block, stmts..., :(return nothing)))
    return (expr = Base.remove_linenums!(expr), shapes = shapes, features = features)
end

rk_kind(a::Symbol) = a in (:n, :m) ? :scalar_int : a in (:idx, :perm) ? :array_int : a === :c ? :scalar_float : :array_float

# the inputs of one seed. n = 2 empties the interior loop of a stencil
function rk_inputs(seed::Int, args)
    rng = Random.Xoshiro(seed + 104729)
    n = rand(rng, 2:5); m = rand(rng, 2:4)
    len = :m in args ? n * m : n
    ints = Dict{Symbol,Any}(); values = Dict{Symbol,Any}()
    for a in args
        a === :n && (ints[a] = n)
        a === :m && (ints[a] = m)
        a in (:a, :b, :y, :z) && (values[a] = 2 .* rand(rng, len) .- 1)
        a === :s && (values[a] = 2 .* rand(rng, 1) .- 1)
        a === :c && (values[a] = 2 * rand(rng) - 1)
        a === :idx && (values[a] = rand(rng, 1:n, n))
        a === :perm && (values[a] = randperm(rng, n))
    end
    return ints, values
end

# ---- configurations and results ----

# (mode, keep_push_pop, fuse_ii_loops). The tangent ignores the flags and the split adjoint fixes them
rk_configs() = vcat([(:tangent, true, false)],
                    [(:adjoint, kpp, fuse) for kpp in (true, false) for fuse in (false, true)],
                    [(:hvp, kpp, fuse) for kpp in (true, false) for fuse in (false, true)],
                    [(:split, false, false)])

rk_name(cfg) = cfg[1] in (:tangent, :split) ? String(cfg[1]) : string(cfg[1], cfg[2] ? "" : " nopp", cfg[3] ? " fuse" : "")

# the documented refusals. Any other error is a crash
rk_refusals() = ["must be restored", "no trip count", "cannot size the stacks"]

rk_first_line(e) = first(first(split(sprint(showerror, e), "\n")), 200)

rk_row(cfg, result, oracle = "", detail = "") = (config = rk_name(cfg), result = result, oracle = oracle, detail = detail)

rk_close(a, fd, atol, rtol) = length(a) == length(fd) && all(abs.(a .- fd) .<= atol .+ rtol .* abs.(fd))

rk_gap(a, fd) = length(a) == length(fd) ? string("largest difference ", isempty(a) ? 0.0 : maximum(abs.(a .- fd))) : "lengths $(length(a)) and $(length(fd))"

rk_dot(u, v) = isempty(u) ? 0.0 : sum(u .* v)

# ---- the reference, from the primal only ----

# the primal with a record of each write: after `t[i] = ...` it appends the new t[i] to the history of that element
function rk_trace(e)
    e isa Expr || return e
    if e.head === :(=) && e.args[1] isa Expr && e.args[1].head === :ref
        name, index = e.args[1].args
        return Expr(:block, e, :(push!(__h[$(QuoteNode(name))][$index], $name[$index])))
    end
    return Expr(e.head, map(rk_trace, e.args)...)
end

# every value that each element of each float array holds during the primal
function rk_history(expr, ints, values, mod)
    args = expr.args[1].args[2:end]
    fn = Core.eval(mod, Expr(:function, Expr(:call, :rk_traced, args..., :__h), rk_trace(expr.args[2])))
    history = Dict{Symbol,Any}(a => [Float64[x] for x in values[a]] for a in args if get(values, a, nothing) isa Vector{Float64})
    Base.invokelatest(fn, Any[haskey(ints, a) ? ints[a] : deepcopy(values[a]) for a in args]..., history)
    return history
end

# (status, data): status is :ok, :invalid, :no_signal, :large or :nonsmooth
function rk_reference(seed::Int, kernel, expr, ints, values, mod)
    obs = Core.eval(mod, STADE.val_primal_observing_expr(kernel, expr))
    x0 = STADE.val_flatten(kernel, values)
    F = x -> STADE.val_call_primal_observed(obs, kernel, ints, STADE.val_unflatten(kernel, ints, values, x))
    y0 = try F(x0) catch e; return (:invalid, rk_first_line(e)) end
    y0 == x0 && return (:no_signal, "")
    all(v -> isfinite(v) && abs(v) < 1e4, y0) || return (:large, "")
    rng = Random.Xoshiro(seed + 15485863)
    h = 1e-6
    # smooth means that the forward and the backward difference agree
    for _ in 1:3
        d = randn(rng, length(x0))
        forward = (F(x0 .+ h .* d) .- y0) ./ h
        backward = (y0 .- F(x0 .- h .* d)) ./ h
        maximum(abs.(forward .- backward)) <= 1e-3 * (1 + maximum(abs.(forward))) || return (:nonsmooth, "")
    end
    w = randn(rng, length(x0)); v = randn(rng, length(x0))
    gradient = similar(x0)
    for i in eachindex(x0)
        xp = copy(x0); xp[i] += h; xm = copy(x0); xm[i] -= h
        gradient[i] = rk_dot(w, F(xp) .- F(xm)) / (2h)
    end
    jv = (F(x0 .+ h .* v) .- F(x0 .- h .* v)) ./ (2h)
    return (:ok, (x0 = x0, y0 = y0, w = w, v = v, gradient = gradient, jv = jv, h = h, history = rk_history(expr, ints, values, mod)))
end

# ---- the checks of the generated code ----

# runs an adjoint at x with the seed w: (gradient, arrays of the primal after the run)
function rk_run_adjoint(fn, init, stack_names, kernel, ints, values, x, w)
    sig = kernel.sig
    vals = STADE.val_unflatten(kernel, ints, values, x)
    seed = STADE.val_unflatten(kernel, ints, values, copy(w))
    stacks = STADE.val_init_stacks(init, Any[haskey(ints, n) ? ints[n] : deepcopy(vals[n]) for n in stack_names])
    call = STADE.val_adjoint_call_args(sig, ints, vals, seed, stacks)
    ret = Base.invokelatest(fn, call...)
    return rk_unpack(sig, call, ret)
end

function rk_unpack(sig, call, ret)
    scalars = [a for a in sig.args if sig.kinds[a] == :scalar_float]
    of = Dict(zip(scalars, isempty(scalars) ? () : (length(scalars) == 1 ? (ret,) : ret)))
    gradient = Dict{Symbol,Any}(); primal = Dict{Symbol,Any}()
    pos = 1
    for a in sig.args
        k = sig.kinds[a]
        if k in (:scalar_float, :array_float)
            gradient[a] = k == :scalar_float ? of[a] : call[pos + 1]
            k == :array_float && (primal[a] = call[pos])
            pos += 2
        else
            pos += 1
        end
    end
    return gradient, primal
end

# An element may end at its input, at an intermediate value or at its final value: the reverse sweep pops saved values back. It must be a value that the
# primal gave it. A sweep that applies an accumulation a second time leaves another value, while the gradient can still be right
function rk_state_ok(ref, primal)
    for (a, v) in primal, i in eachindex(v)
        any(x -> abs(x - v[i]) <= 1e-10 * (1 + abs(x)), ref.history[a][i]) || return false
    end
    return true
end

function rk_check_tangent(out, kernel, ref, ints, values, mod)
    fn = Core.eval(mod, out)
    vals = STADE.val_unflatten(kernel, ints, values, ref.x0)
    dvals = STADE.val_unflatten(kernel, ints, values, copy(ref.v))
    jv = STADE.val_call_tangent(fn, kernel, ints, vals, dvals)
    rk_close(jv, ref.jv, 1e-6, 1e-5) || return (:wrong, "tangent_fd", rk_gap(jv, ref.jv), jv)
    return (:ok, "", "", jv)
end

function rk_check_adjoint(out, kernel, ref, ints, values, mod, jv)
    fn = Core.eval(mod, out.adjoint); init = Core.eval(mod, out.initstacks)
    names = Symbol[a for a in out.initstacks.args[1].args[2:end]]
    gradient, primal = rk_run_adjoint(fn, init, names, kernel, ints, values, ref.x0, ref.w)
    g = STADE.val_flatten(kernel, gradient)
    rk_close(g, ref.gradient, 1e-6, 1e-5) || return (:wrong, "adjoint_fd", rk_gap(g, ref.gradient))
    rk_state_ok(ref, primal) || return (:wrong, "state", "an array element holds a value that the primal never gave it")
    if jv !== nothing
        lhs = rk_dot(ref.w, jv); rhs = rk_dot(g, ref.v)
        abs(lhs - rhs) <= 1e-9 * max(abs(lhs), abs(rhs), 1.0) || return (:wrong, "dot", "$lhs and $rhs")
    end
    return (:ok, "", "")
end

# the reference of an HVP is a difference of the adjoint of the same flags, which the adjoint check compares with the primal
function rk_check_hvp(out, adj, kernel, ref, ints, values, mod)
    fn = Core.eval(mod, adj.adjoint); init = Core.eval(mod, adj.initstacks)
    names = Symbol[a for a in adj.initstacks.args[1].args[2:end]]
    grad(x) = STADE.val_flatten(kernel, rk_run_adjoint(fn, init, names, kernel, ints, values, x, ref.w)[1])
    want = (grad(ref.x0 .+ ref.h .* ref.v) .- grad(ref.x0 .- ref.h .* ref.v)) ./ (2 * ref.h)
    hfn = Core.eval(mod, out.hvp); hinit = Core.eval(mod, out.initstacks)
    hnames = Symbol[a for a in out.initstacks.args[1].args[2:end]]
    vals = STADE.val_unflatten(kernel, ints, values, ref.x0)
    seed = STADE.val_unflatten(kernel, ints, values, copy(ref.w))
    dvals = STADE.val_unflatten(kernel, ints, values, copy(ref.v))
    dseed = STADE.val_zeros_like(kernel, values)
    hv = STADE.val_call_hv(hfn, hinit, kernel, ints, vals, seed, dvals, dseed; stack_arg_names = hnames)
    rk_close(hv, want, 1e-5, 1e-4) || return (:wrong, "hvp_fd", rk_gap(hv, want))
    return (:ok, "", "")
end

function rk_check_split(out, kernel, ref, ints, values, mod)
    sig = kernel.sig
    init = Core.eval(mod, out.initstacks); fwd = Core.eval(mod, out.forward); bwd = Core.eval(mod, out.backward)
    names = Symbol[a for a in out.initstacks.args[1].args[2:end]]
    carry = out.carry_init === nothing ? () : Base.invokelatest(Core.eval(mod, out.carry_init))
    vals = STADE.val_unflatten(kernel, ints, values, ref.x0)
    seed = STADE.val_unflatten(kernel, ints, values, copy(ref.w))
    stacks = STADE.val_init_stacks(init, Any[haskey(ints, n) ? ints[n] : deepcopy(vals[n]) for n in names])
    call = STADE.val_adjoint_call_args(sig, ints, vals, seed, stacks)
    Base.invokelatest(fwd, call..., carry...)
    ret = Base.invokelatest(bwd, call..., carry...)
    gradient, primal = rk_unpack(sig, call, ret)
    g = STADE.val_flatten(kernel, gradient)
    rk_close(g, ref.gradient, 1e-6, 1e-5) || return (:wrong, "adjoint_fd", rk_gap(g, ref.gradient))
    rk_state_ok(ref, primal) || return (:wrong, "state", "an array element holds a value that the primal never gave it")
    return (:ok, "", "")
end

# STADE's own call for one configuration
function rk_generate(cfg, expr)
    mode, kpp, fuse = cfg
    mode === :tangent && return STADE.stade_tangent(expr)
    mode === :adjoint && return STADE.stade_adjoint(expr; keep_push_pop = kpp, fuse_ii_loops = fuse)
    mode === :hvp && return STADE.stade_hvp(expr; keep_push_pop = kpp, fuse_ii_loops = fuse)
    return STADE.stade_adjoint_split(expr)
end

# all configurations of one seed: (status, rows, expr, features, detail). status is :ok when the kernel was checked, else why it was not
function rk_seed(seed::Int; configs = rk_configs())
    k = rk_kernel(seed)
    none(status, detail) = (status = status, rows = NamedTuple[], expr = k.expr, features = k.features, detail = detail)
    mod = Module(:RandomKernel)
    kernel = try STADE.parse_kernel(k.expr) catch e; return none(:parse, rk_first_line(e)) end
    # the inputs are drawn by the kind the generator meant: another kind from STADE is a defect of one of the two
    wrong_kind = [a for a in kernel.sig.args if kernel.sig.kinds[a] != rk_kind(a)]
    isempty(wrong_kind) || return none(:invalid, "STADE types $(join(wrong_kind, ", ")) differently from the generator")
    ints, values = rk_inputs(seed, kernel.sig.args)
    status, ref = rk_reference(seed, kernel, k.expr, ints, values, mod)
    status === :ok || return none(status, ref)
    rows = NamedTuple[]; jv = nothing; adjoints = Dict{Tuple{Bool,Bool},Any}()
    for cfg in configs
        mode, kpp, fuse = cfg
        out = try
            rk_generate(cfg, k.expr)
        catch e
            line = rk_first_line(e); whole = sprint(showerror, e)
            refused = !kpp && any(p -> occursin(p, whole), rk_refusals())
            push!(rows, rk_row(cfg, refused ? :refused : :crash, "generate", line))
            continue
        end
        try
            if mode === :tangent
                result, oracle, detail, jv = rk_check_tangent(out, kernel, ref, ints, values, mod)
            elseif mode === :adjoint
                adjoints[(kpp, fuse)] = out
                result, oracle, detail = rk_check_adjoint(out, kernel, ref, ints, values, mod, jv)
            elseif mode === :hvp
                # without an adjoint of the same flags there is no reference
                haskey(adjoints, (kpp, fuse)) || (push!(rows, rk_row(cfg, :no_reference)); continue)
                result, oracle, detail = rk_check_hvp(out, adjoints[(kpp, fuse)], kernel, ref, ints, values, mod)
            else
                result, oracle, detail = rk_check_split(out, kernel, ref, ints, values, mod)
            end
            push!(rows, rk_row(cfg, result, oracle, detail))
        catch e
            e isa InterruptException && rethrow()
            push!(rows, rk_row(cfg, :crash, "run", rk_first_line(e)))
        end
    end
    # did the fusion act on this kernel at all? Without this a run could pass with the fused paths never taken
    plain = get(adjoints, (true, false), nothing); fused = get(adjoints, (true, true), nothing)
    plain !== nothing && fused !== nothing && Base.remove_linenums!(deepcopy(plain.adjoint)) != Base.remove_linenums!(deepcopy(fused.adjoint)) &&
        push!(k.features, :fuse_changes)
    return (status = :ok, rows = rows, expr = k.expr, features = k.features, detail = "")
end

rk_failed(r) = r.status in (:parse, :invalid) || any(x -> x.result in (:wrong, :crash), r.rows)

# the text of a failing seed: the source, the input and the failures. A seed alone is not enough across Julia versions
function rk_report(seed::Int, r)
    io = IOBuffer()
    println(io, "# seed ", seed, "   status ", r.status, " ", r.detail)
    println(io, string(r.expr))
    ints, values = rk_inputs(seed, r.expr.args[1].args[2:end])
    println(io, "# ints: ", sort(collect(ints); by = first))
    println(io, "# values: ", sort(collect(values); by = first))
    for x in r.rows
        x.result in (:wrong, :crash) && println(io, "# ", x.config, ": ", x.result, " ", x.oracle, " ", x.detail)
    end
    return String(take!(io))
end
