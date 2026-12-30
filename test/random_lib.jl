# random_lib.jl
#
# Random kernels that obey skill-stade, and the checks of their derivatives. Include STADE.jl first. Plan: claude/plan-random-kernel-tester.md.
# The primal is the truth: each derivative is compared with a reference that comes from it, and only the primal can discard a kernel.
# A kernel is a sequence of one to three blocks over shared arrays, so that loops interact (a later block writes what an earlier one reads).
using Random

# the CPU stand-in for CUDA.jl that runs the GPU code (it needs STADE in Main). Loaded here so that its methods exist before any caller runs
isdefined(Main, :CUDA) || Base.include(Main, joinpath(@__DIR__, "ownership_shim.jl"))

rk_pick(rng, v) = v[rand(rng, 1:length(v))]

# level 1 of the plan: order-free loops. Levels 2 and 3: carried values, harder indices, integer state, branches, `while`
rk_shapes() = [:elem, :fused, :stencil, :reduce, :gather, :scatter_add, :scatter_perm,
               :recur, :affine, :divmod, :overlap,
               :counter, :int_carried, :swap, :arg_assign, :branch, :while_loop, :int_write, :nest]

# what a run must see in accepted kernels: the shapes and the modifiers
rk_wanted() = vcat(rk_shapes(), [:temps, :write_after_use, :fuse_changes, :time, :live_temp, :local_sum, :reversed, :stride, :two_reach, :self_read,
                                    :if_wrap, :while_time, :outer_time, :scalar_across, :loopvar_scalar, :nested_bounds, :nested_while])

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

# local temporaries before one array assignment of a loop, a value that the reverse sweep needs: `u = <element>; w = sin(u) * u`, then the value written
# uses both. fuse_ii_loops acts on such locals only, so this is what lets it act on a loop. Of an accumulation only the addend changes
function rk_add_temps!(rng, block, k)
    places = [(list, i) for (list, i) in rk_assigns!(Any[], Expr(:block, block...)) if list[i].args[1].args[1] !== :idx]
    isempty(places) && return false
    list, i = rk_pick(rng, places)
    lhs, rhs = list[i].args
    accumulate = rhs isa Expr && rhs.head === :call && rhs.args[1] === :+ && length(rhs.args) == 3 && rhs.args[2] == lhs
    addend = accumulate ? rhs.args[3] : rhs
    refs = [r for r in rk_refs!(Any[], addend) if r.args[1] !== :idx]
    isempty(refs) && return false
    u = Symbol(:tu, k); w = Symbol(:tw, k)
    op = rk_pick(rng, [:sin, :cos, :tanh])
    new = :($addend * $w + $u)
    list[i] = :($lhs = $(accumulate ? :($lhs + $new) : new))
    insert!(list, i, :($w = $op($u) * $u))
    insert!(list, i, :($u = $(rk_pick(rng, refs))))
    return true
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

# `for v = range` with the given body statements
rk_for(v, range, body...) = Expr(:for, Expr(:(=), v, range), Expr(:block, body...))
rk_if(cond, yes, no = nothing) = no === nothing ? Expr(:if, cond, Expr(:block, yes...)) : Expr(:if, cond, Expr(:block, yes...), Expr(:block, no...))
rk_while(cond, body...) = Expr(:while, cond, Expr(:block, body...))

# one block of level 2 or 3. `k` makes its local names unique. A local that lives across iterations is set before its loop, as Julia scoping asks
function rk_block_hard(rng, kind::Symbol, k::Int, st, features)
    sources = [:a, :b, :y, :z]
    t = rk_pick(rng, [:y, :z, :a])
    s1, s2 = shuffle(rng, filter(!=(t), sources))[1:2]
    sum1 = vcat(st.reduced[] ? Any[:(s[1])] : Any[], st.scalars)
    isempty(st.scalars) || rand(rng) < 0.5 || push!(features, :scalar_across)
    u, v, w, p, q, r, o = (Symbol(x, k) for x in (:u, :v, :w, :p, :q, :r, :o))
    rhs(reads, extra = Any[]; depth = 2) = rk_rhs(rng, reads, vcat(sum1, extra); depth = depth)
    one(x) = :($x[i])
    # an element read through `p` must be read, else STADE types the integer behind `p` as a float
    through(reads) = (e = rhs(reads); rk_reads(e, reads[1]) ? e : :($e + $(reads[1])))
    add(target, e) = :($target = $target + $e)
    tag(f) = push!(features, f)
    form(n) = rand(rng, 1:n)
    if kind === :recur
        f = form(5)
        f == 1 && return Any[:($u = c), rk_for(:i, :(1:n), :($u = tanh($u * $(one(s1)) + $(one(s2)))), add(one(t), :($u * $(one(s1)))))]
        f == 2 && return Any[rk_for(:i, :(2:n), :($t[i] = tanh($t[i - 1] * $(one(s1)) + $t[i])))]
        f == 3 && return Any[rk_for(:i, :(2:n - 1), :($t[i] = $(rhs([:($t[i - 1]), :($t[i + 1]), one(s1)]))))]
        if f == 4
            tag(:live_temp)
            return Any[:($u = $s1[1]), rk_for(:i, :(1:n), :($t[i] = $(rhs([one(s1)], Any[u]))), :($u = sin($(one(s2)) * $u + $(one(s1)))))]
        end
        tag(:local_sum)
        return Any[:($w = 0.0), rk_for(:i, :(1:n), :($w = $w + $(rhs([one(s1), one(s2)])))), rk_for(:i, :(1:n), add(one(t), :(sin($w) * $(one(s1)))))]
    elseif kind === :affine
        f = form(6)
        f == 1 && return Any[rk_for(:i, :(1:n - 1), :($t[i] = $(rhs([:($s1[i + 1]), one(s1), one(t)]))))]
        f == 2 && return Any[rk_for(:i, :(1:n - 1), :($t[i + 1] = $(rhs([one(s1), one(t)]))))]
        f == 3 && return Any[rk_for(:i, :(1:div(n, 2)), :($t[2 * i] = $(rhs([:($t[2 * i - 1]), :($s1[2 * i])]))))]
        if f == 4
            tag(:stride)
            return Any[rk_for(:i, :(1:2:n), :($t[i] = $(rhs([one(s1), one(t)]))))]
        end
        tag(:reversed)
        if f == 5
            src = rand(rng) < 0.5 ? t : s1
            return Any[rk_for(:i, :(1:n), :($t[n + 1 - i] = $(rhs([one(src), one(s2)]))))]
        end
        return Any[rk_for(:i, :(n - 1:-1:1), :($t[i] = tanh($t[i + 1] * $(one(s1)) + $(one(t)))))]
    elseif kind === :divmod
        f = form(5)
        half = :(div(i - 1, 2) + 1); next = :(mod(i, n) + 1); twice = :(mod(2 * i, n) + 1)
        f == 2 && return Any[rk_for(:i, :(1:n), :($p = $next), :($t[i] = $(through([:($s1[$p]), one(s1), one(s2)]))))]
        f == 3 && return Any[rk_for(:i, :(1:n), :($p = $next), add(:($t[$p]), rhs([one(s1), one(s2)])))]
        tag(:two_reach)
        f == 1 && return Any[rk_for(:i, :(1:n), :($p = $half), add(:($t[$p]), rhs([one(s1), :($s2[$p])])))]
        f == 4 && return Any[rk_for(:i, :(1:n), :($p = $twice), :($t[$p] = $(rhs([one(s1), one(s2)]))))]
        return Any[rk_for(:i, :(1:n), :($p = $half), :($t[$p] = $(rhs([one(s1), :($s2[$p])]))))]
    elseif kind === :overlap
        tag(:two_reach)
        f = form(8)
        # an accumulation that reads the array it adds to, at an index that can equal the target
        if f >= 5
            tag(:self_read)
            f == 5 && return Any[rk_for(:i, :(1:n), add(one(t), through([:($t[1]), one(s1)])))]
            f == 6 && return Any[rk_for(:i, :(1:n), :($p = idx[i]), add(one(t), through([:($t[$p]), one(s1)])))]
            f == 7 && return Any[rk_for(:i, :(1:n), :($p = idx[i]), add(:($t[$p]), through([one(t), one(s1)])))]
            return Any[rk_for(:i, :(1:n), add(:($t[1]), through([one(t), one(s1)])))]
        end
        # one element written by every pass: the last pass wins
        f == 1 && return Any[rk_for(:i, :(1:n), :($t[1] = $(rhs([one(s1), one(s2)]))))]
        # each pass writes its element and the next one
        f == 2 && return Any[rk_for(:i, :(1:n - 1), :($t[i] = $(rhs([one(s1), one(s2)]))), :($t[i + 1] = $(rhs([one(s2)]))))]
        flat = rand(rng) < 0.5 ? :(i + j - 1) : :((i - 1) * 2 + j)
        body = Any[:(i = div(k - 1, m) + 1), :(j = mod(k - 1, m) + 1), :($p = $flat)]
        push!(body, rand(rng) < 0.5 ? add(:($t[$p]), rhs([:($s1[k]), :($s2[i])])) : :($t[$p] = $(rhs([:($s1[k]), :($s2[j])]))))
        return Any[rk_for(:k, :(1:n * m), body...)]
    elseif kind === :counter
        step = rand(rng, 1:2)
        bump = :($o = $o + $step)
        rand(rng) < 0.7 && (bump = rk_if(:($(one(s2)) > c), Any[bump]); tag(:branch))
        stmts = Any[:($o = 0), rk_for(:i, :(1:n), bump, :($p = mod($o, n) + 1), add(:($t[$p]), rhs([one(s1), :($s2[$p])])))]
        rand(rng) < 0.5 && push!(stmts, add(:(s[1]), :($o * $t[1])))
        return stmts
    elseif kind === :int_carried
        if rand(rng) < 0.5
            return Any[:($p = 1), rk_for(:i, :(1:n), add(:($t[$p]), rhs([one(s1), :($s2[$p])])), :($p = mod($p + i, n) + 1))]
        end
        # the integer is read, then assigned: its value is that of the iteration before
        return Any[:($o = 0), rk_for(:i, :(1:n), :($p = $o + 1), :($o = mod($(rand(rng, 1:3)) * i, n)), :($t[$p] = $(rhs([:($t[$p]), one(s1)]))))]
    elseif kind === :swap
        f = form(3)
        f == 1 && return Any[:($p = 1), :($q = n),
                             rk_for(:i, :(1:n), add(:($t[$p]), rhs([:($s1[$q]), one(s2)])), :($o = $p), :($p = $q), :($q = $o))]
        f == 2 && return Any[:($u = $s1[1]), :($v = $s2[1]),
                             rk_for(:i, :(1:n), :($t[i] = $u * $(one(s1)) + $v), :($w = $u), :($u = sin($v * $(one(s2)))), :($v = $w))]
        return Any[rk_for(:i, :(1:n), :($w = $(one(t))), :($t[i] = $(one(s1)) * c), :($s1[i] = $w))]
    elseif kind === :arg_assign
        tag(:arg_assign)
        f = form(3)
        f == 1 && return Any[rk_for(:i, :(1:n), :($t[i] = $(rhs([one(s1)], Any[:c]))), :(c = tanh(c + $(one(s1)))))]
        f == 2 && return Any[:(c = sin(c * $s1[1])), rk_for(:i, :(1:n), add(one(t), rhs([one(s1), one(s2)], Any[:c])))]
        return Any[rk_for(:i, :(1:n), add(:($t[k0]), rhs([one(s1), :($s2[k0])])), :(k0 = mod(k0 + $(rand(rng, 0:1)), n) + 1))]
    elseif kind === :branch
        f = form(5)
        cond = rk_pick(rng, Any[:($(one(s1)) > c), :($(one(s1)) * $(one(s2)) > 0.1), :($(one(t)) > c)])
        f == 1 && return Any[rk_for(:i, :(1:n), rk_if(cond, Any[:($t[i] = $(rhs([one(s1), one(t)])))], Any[:($t[i] = $(rhs([one(s2)])))]))]
        f == 2 && return Any[rk_for(:i, :(1:n), rk_if(cond, Any[add(one(t), rhs([one(s1), one(s2)]))]))]
        f == 3 && return Any[rk_for(:i, :(1:n), :($u = $(one(s1))), rk_if(:($u > c), Any[:($u = sin($u) * $u)]), :($t[i] = $u * $(one(s2))))]
        f == 4 && return Any[rk_if(:(c > 0.0), Any[rk_for(:i, :(1:n), :($t[i] = $(rhs([one(s1), one(t)]))))],
                                   Any[rk_for(:i, :(1:n), add(one(t), rhs([one(s2)])))])]
        return Any[rk_for(:i, :(1:n), :($p = idx[i]), rk_if(:($p > 1), Any[add(one(t), through([:($s1[$p]), one(s2)]))]))]
    elseif kind === :while_loop
        f = form(5)
        # a while in a while, with an index that both carry
        if f == 5
            tag(:nested_while)
            return Any[:($p = 1), :($o = 0), :($r = div(n, 1)),
                       rk_while(:($o < 2), :($o = $o + 1), :($q = 0),
                                rk_while(:($q < $r), :($q = $q + 1), add(:($t[$p]), rhs([:($s1[$q]), :($s2[$p])])), :($p = mod($p, n) + 1)))]
        end
        f == 1 && return Any[:($o = div(n, 1)), :($q = 1), rk_while(:($q <= $o), add(:($t[$q]), rhs([:($s1[$q]), :($s2[$q])])), :($q = $q + 1))]
        # the trip count of these depends on the values
        f == 2 && return Any[:($o = div(n, 1)), :($u = abs($s1[1]) + 1.5), :($q = 0),
                             rk_while(:($u > 1.0 && $q < $o), :($q = $q + 1), :($u = $u * (0.6 + 0.3 * tanh($s2[$q]))), add(:($t[$q]), :($u * $s1[$q])))]
        f == 3 && return Any[rk_for(:i, :(1:n), :($r = $(one(s1)) * $(one(s1)) + 0.7), rk_while(:($r > 0.5), :($r = 0.6 * $r)),
                                    :($t[i] = $r * $(one(s2))))]
        return Any[:($o = div(n, 1)), :($u = c), :($q = 1), rk_while(:($q <= $o), :($u = sin($u + $s1[$q])), :($q = $q + 1)), add(:($t[1]), :($u * $s2[1]))]
    elseif kind === :nest
        # a loop in a loop that is not flattened
        f = form(7)
        inner(range, body...) = rk_for(:j, range, body...)
        f == 1 && return Any[rk_for(:i, :(1:n), :($w = 0.0), inner(:(1:n), :($w = $w + $(rhs([:($s1[j]), one(s2)])))), :($t[i] = sin($w)))]
        f == 2 && return Any[rk_for(:i, :(1:n), inner(:(1:i), add(one(t), rhs([:($s1[j]), one(s2)]))))]
        f == 3 && return Any[rk_for(:i, :(1:n), :($u = $(one(s1))), inner(:(1:m), :($u = tanh($u * $(one(s2)) + c))), add(one(t), :($u * $(one(s1)))))]
        # the inner bound is read from an integer array, which the loop may rewrite
        if f == 4
            body = Any[:($p = idx[i]), :($w = 0.0), inner(:(1:$p), :($w = $w + $(rhs([:($s1[j]), one(s2)])))), add(one(t), :($w * $w))]
            rand(rng) < 0.5 && push!(body, :(idx[i] = mod(idx[i], n) + 1))
            return Any[rk_for(:i, :(1:n), body...)]
        end
        # a scalar bound with the name of a loop variable, next to a loop with that variable
        if f == 6
            tag(:loopvar_scalar)
            return Any[rk_for(:k, :(1:2), rk_for(:i, :(1:n), :($t[i] = $(rhs([one(s1), one(t)])))), :(i = mod(k, n) + 1),
                              inner(:(1:i), add(:($t[j]), rhs([:($s1[j]), :($s2[j])]))))]
        end
        # a loop with a reassigned bound in another one
        if f == 7
            tag(:nested_bounds)
            last = inner(:(1:$q), add(:($t[j]), rhs([:($s1[k]), :($s2[j])])))
            rand(rng) < 0.3 && (last = rk_if(:($s2[k] > c), Any[last]); tag(:branch))
            return Any[rk_for(:i, :(1:n), :($p = mod(i, n) + 1), rk_for(:k, :(1:$p), :($q = mod(k, $p) + 1), last))]
        end
        return Any[rk_for(:i, :(1:n), inner(:(1:n), add(:($t[j]), rhs([:($s1[i]), :($s2[j])]))))]
    else # :int_write
        # an integer array that is read and then rewritten
        new = rk_pick(rng, Any[:(mod(idx[i], n) + 1), :(mod(idx[i] + i, n) + 1), :(n + 1 - idx[i])])
        write = :(idx[i] = $new)
        rand(rng) < 0.4 && (write = rk_if(:($(one(s2)) > c), Any[write]); tag(:branch))
        return Any[rk_for(:i, :(1:n), :($p = idx[i]), add(one(t), through([:($s1[$p]), one(s2)])), write)]
    end
end

# ---- modifiers: they change a block that is already written, so that features meet ----

# every `for` of a statement, inner ones included
rk_fors!(acc::Vector{Expr}, e) = (e isa Expr && (e.head === :for && push!(acc, e); foreach(a -> rk_fors!(acc, a), e.args)); acc)

# the places (statement list, position) of the array assignments inside loops
function rk_assigns!(acc, e, inside = false)
    e isa Expr || return acc
    for (i, a) in enumerate(e.args)
        inside && e.head === :block && a isa Expr && a.head === :(=) && a.args[1] isa Expr && a.args[1].head === :ref && push!(acc, (e.args, i))
        rk_assigns!(acc, a, inside || e.head === :for)
    end
    return acc
end

# one array assignment of a loop goes under a condition on the data
function rk_if_wrap!(rng, block)
    places = rk_assigns!(Any[], Expr(:block, block...))
    isempty(places) && return false
    list, i = rk_pick(rng, places)
    x = rk_pick(rng, [:a, :b, :y, :z])
    list[i] = rk_if(:($x[1] > $(rk_pick(rng, Any[:c, 0.0]))), Any[list[i]])
    return true
end

# one loop runs in the other order: another program, and a valid one
function rk_reverse!(rng, block)
    loops = [f for f in rk_fors!(Expr[], Expr(:block, block...)) if (r = f.args[1].args[2]; length(r.args) == 3)]
    isempty(loops) && return false
    loop = rk_pick(rng, loops)
    lo, hi = loop.args[1].args[2].args[2:3]
    loop.args[1].args[2] = :($hi:-1:$lo)
    return true
end

# a time loop around statements, counted or `while`. `k` makes its names unique
function rk_time(rng, k, stmts, features)
    tk = Symbol(:tk, k); tn = Symbol(:tn, k)
    push!(features, :time)
    rand(rng) < 0.75 && return Any[rk_for(tk, :(1:nt), stmts...)]
    push!(features, :while_time)
    return Any[:($tn = div(nt, 1)), :($tk = 1), rk_while(:($tk <= $tn), stmts..., :($tk = $tk + 1))]
end

# the kernel of one seed: (expr, shapes of its blocks, features)
function rk_kernel(seed::Int)
    rng = Random.Xoshiro(seed)
    shapes = Symbol[rk_pick(rng, rk_shapes()) for _ in 1:rand(rng, 1:3)]
    st = (reduced = Ref(false), scalars = Any[])
    stmts = Any[]; features = Set{Symbol}(shapes); seen = Set{Symbol}()
    for (k, kind) in enumerate(shapes)
        level1 = findfirst(==(kind), rk_shapes()) <= 7
        block = level1 ? rk_block(rng, kind, k, st) : rk_block_hard(rng, kind, k, st, features)
        rand(rng) < 0.4 && rk_add_temps!(rng, block, k) && push!(features, :temps)
        kind === :branch && push!(features, :branch)
        rand(rng) < 0.12 && rk_if_wrap!(rng, block) && push!(features, :if_wrap)
        rand(rng) < 0.12 && rk_reverse!(rng, block) && push!(features, :reversed)
        # a time loop around the block; nt = 0 makes it run no pass
        if rand(rng) < 0.2
            block = rk_time(rng, k, block, features)
        else
            # a float that this block leaves at function scope: later blocks may read it
            for x in block
                x isa Expr && x.head === :(=) && x.args[1] in (Symbol(:u, k), Symbol(:w, k)) && push!(st.scalars, x.args[1])
            end
        end
        written = Set{Symbol}(); foreach(s -> rk_written!(written, s), block)
        isempty(intersect(written, seen)) || push!(features, :write_after_use)
        foreach(s -> rk_symbols!(seen, s), block)
        append!(stmts, block)
    end
    # all blocks in one time loop: a block then reads what a later block wrote in the pass before
    if length(shapes) > 1 && rand(rng) < 0.12
        stmts = rk_time(rng, 0, stmts, features)
        push!(features, :outer_time)
    end
    used = Set{Symbol}(); foreach(x -> rk_symbols!(used, x), stmts)
    args = Symbol[a for a in (:a, :b, :y, :z, :s, :idx, :perm, :c, :n, :m, :nt, :k0) if a in used]
    expr = Expr(:function, Expr(:call, :rk, args...), Expr(:block, stmts..., :(return nothing)))
    return (expr = Base.remove_linenums!(expr), shapes = shapes, features = features)
end

rk_kind(a::Symbol) = a in (:n, :m, :nt, :k0) ? :scalar_int : a in (:idx, :perm) ? :array_int : a === :c ? :scalar_float : :array_float

# the inputs of one seed. n = 2 empties the interior loop of a stencil
function rk_inputs(seed::Int, args)
    rng = Random.Xoshiro(seed + 104729)
    n = rand(rng, 2:5); m = rand(rng, 2:4)
    len = :m in args ? n * m : n
    ints = Dict{Symbol,Any}(); values = Dict{Symbol,Any}()
    for a in args
        a === :n && (ints[a] = n)
        a === :m && (ints[a] = m)
        a === :nt && (ints[a] = rand(rng, 0:3))
        a === :k0 && (ints[a] = rand(rng, 1:n))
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
                    [(:split, false, false)],
                    [(mode, false, fuse) for mode in (:gpu, :gpu_hvp) for fuse in (false, true)])

rk_name(cfg) = cfg[1] in (:tangent, :split) ? String(cfg[1]) :
               string(cfg[1], cfg[2] || cfg[1] in (:gpu, :gpu_hvp) ? "" : " nopp", cfg[3] ? " fuse" : "")     # GPU code is always `nopp`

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
        # an integer array has no history
        return Expr(:block, e, :(haskey(__h, $(QuoteNode(name))) && push!(__h[$(QuoteNode(name))][$index], $name[$index])))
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
    all(v -> isfinite(v) && abs(v) < 1e3, y0) || return (:large, "")
    rng = Random.Xoshiro(seed + 15485863)
    h = 1e-6
    # smooth means that the forward and the backward difference agree
    w = STADE.val_randn(rng, length(x0)); v = STADE.val_randn(rng, length(x0))
    for d in (v, STADE.val_randn(rng, length(x0)), STADE.val_randn(rng, length(x0)))
        forward = (F(x0 .+ h .* d) .- y0) ./ h
        backward = (y0 .- F(x0 .- h .* d)) ./ h
        maximum(abs.(forward .- backward)) <= 1e-3 * (1 + maximum(abs.(forward))) || return (:nonsmooth, "")
    end
    gradient = similar(x0)
    for i in eachindex(x0)
        xp = copy(x0); xp[i] += h; xm = copy(x0); xm[i] -= h
        yp = F(xp); ym = F(xm)
        forward = (yp .- y0) ./ h; backward = (y0 .- ym) ./ h
        maximum(abs.(forward .- backward)) <= 1e-3 * (1 + maximum(abs.(forward))) || return (:nonsmooth, "")
        gradient[i] = rk_dot(w, yp .- ym) / (2h)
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

# ---- the GPU code, run on the CPU shim ----

# the options of stade_gpu: none, so what a user gets; or each size limit at its lowest, so that the passes for large arrays act on a small one
rk_gpu_options(small::Bool) = small ? (split_reduce = 4, split_min_inner = 0, split_max_out = 10^9, contraction = 1, row_block = 1, col_block = 1,
                                       coarsen = 2, coarsen_min = 0, coarsen_fill = 0, reduction_threshold = 0) : NamedTuple()

# the CUDA host functions of an adjoint or an HVP, in a module of their own
function rk_gpu_build(gen_expr, init_expr, small::Bool)
    backend = STADE.cgen_backend_cuda(); opts = rk_gpu_options(small)
    pinit = STADE.stade_gpu(init_expr, backend; opts...)
    pgen = STADE.stade_gpu(gen_expr, backend; init_hosts = Dict{Symbol,Expr}(pinit.host.args[1].args[1] => pinit.host), opts...)
    host = STADE.cgen_shrink_stacks(pinit.host, pgen.dead_stacks, pgen.compact_stacks)
    mod = Module(:RandomGpu)
    Core.eval(mod, :(using Main.CUDA; const CuArray = CUDA.TArray))
    foreach(x -> Core.eval(mod, x), vcat(pinit.helpers, pgen.helpers, pinit.kernels, Expr[host], pgen.kernels, Expr[pgen.host]))
    return (init = Core.eval(mod, host.args[1].args[1]), gen = Core.eval(mod, pgen.host.args[1].args[1]))
end

rk_to_device(v) = v isa AbstractArray ? Main.CUDA.TArray(Array(v)) : v
rk_to_host(v) = v isa Main.CUDA.TArray ? Array(v) : v

# runs a built function: `args` are the host values of the kernel arguments. Returns (the arguments after the run, the return value)
function rk_gpu_call(fns, stack_names, ints, vals, args)
    stacks = STADE.val_init_stacks(fns.init, Any[rk_to_device(haskey(ints, n) ? ints[n] : deepcopy(vals[n])) for n in stack_names])
    call = Any[rk_to_device(a) for a in args]
    ret = Base.invokelatest(fns.gen, call..., stacks...)
    return (Any[rk_to_host(a) for a in call], ret)
end

# The arrays in which two iterations of one run of a loop plain-write one element, so that the primal's own result depends on their order. An addition
# into the element is not a plain write. The primal runs here with every plain write recorded: STADE takes no part in this
function rk_primal_shares(expr::Expr, args::Vector{Symbol}, ints, values)
    log = Dict{Any,Tuple{Int,Int}}(); shared = Set{Symbol}(); count = Ref(0)
    tick() = (count[] += 1)
    function note(name, at, run, it)
        old = get(log, (name, at), nothing)
        old !== nothing && old[1] == run && old[2] != it && push!(shared, name)
        log[(name, at)] = (run, it)
        return nothing
    end
    adds(lhs, rhs) = rhs isa Expr && rhs.head === :call && ((rhs.args[1] === :+ && lhs in rhs.args[2:end]) || (rhs.args[1] === :- && rhs.args[2] == lhs))
    function walk(e, loop)
        e isa Expr || return e
        if e.head in (:for, :while)
            run = gensym(:run); it = gensym(:it)
            body = Expr(:block, :($it = $tick()), walk(e.args[2], (run, it)))
            return Expr(:block, :($run = $tick()), Expr(e.head, e.args[1], body))
        end
        plain = (e.head === :(=) && !adds(e.args[1], e.args[2])) || e.head in (:(*=), :(/=), :(^=))
        if loop !== nothing && plain && e.args[1] isa Expr && e.args[1].head === :ref
            lhs = e.args[1]
            return Expr(:block, :($note($(QuoteNode(lhs.args[1])), ($(lhs.args[2:end]...),), $(loop[1]), $(loop[2]))), e)
        end
        return Expr(e.head, Any[walk(a, loop) for a in e.args]...)
    end
    f = Core.eval(Module(:RandomPrimal), walk(expr, nothing))
    Base.invokelatest(f, Any[haskey(ints, a) ? ints[a] : deepcopy(values[a]) for a in args]...)
    return shared
end

# `run()` under two thread orders, with the shim's record of every access. Returns (:ok, "", "") or the first failure: a shared element, or `run`'s own.
# A shared element of an array in `primal`, or of its derivative arrays, is the primal's own: `:shared_primal`, and no value is compared
function rk_gpu_orders(run, seed::Int, primal::Set{Symbol})
    own = Set(string(a, suffix) for a in primal for suffix in ("", "b", "d", "bd"))
    shim = Main.CUDA
    shim.RNG[] = Random.Xoshiro(seed)
    for order in (:ascending, :shuffled)
        shim.ORDER[] = order
        empty!(shim.VIOLATIONS)
        outcome = try run() finally shim.ORDER[] = :ascending end
        if !isempty(shim.VIOLATIONS)
            others = [v for v in shim.VIOLATIONS if !(string(v.array) in own)]
            v = first(isempty(others) ? shim.VIOLATIONS : others)
            detail = "$(v.kind) on `$(v.array)` in $(v.kernel), element $(v.example_index), $(order) order"
            return (isempty(others) ? :shared_primal : :wrong, "ownership", detail)
        end
        outcome[1] === :ok || return (outcome[1], outcome[2], "$(outcome[3]), $(order) order")
    end
    return (:ok, "", "")
end

function rk_check_gpu(out, kernel, ref, ints, values, seed::Int, small::Bool, primal::Set{Symbol})
    fns = rk_gpu_build(out.adjoint, out.initstacks, small)
    names = Symbol[a for a in out.initstacks.args[1].args[2:end]]
    return rk_gpu_orders(seed, primal) do
        vals = STADE.val_unflatten(kernel, ints, values, ref.x0)
        bars = STADE.val_unflatten(kernel, ints, values, copy(ref.w))
        call, ret = rk_gpu_call(fns, names, ints, vals, STADE.val_adjoint_call_args(kernel.sig, ints, vals, bars, ()))
        gradient, primal = rk_unpack(kernel.sig, call, ret)
        g = STADE.val_flatten(kernel, gradient)
        rk_close(g, ref.gradient, 1e-6, 1e-5) || return (:wrong, "gpu_fd", rk_gap(g, ref.gradient))
        rk_state_ok(ref, primal) || return (:wrong, "state", "an array element holds a value that the primal never gave it")
        return (:ok, "", "")
    end
end

# the reference is a difference of the CPU adjoint of the same flags
function rk_check_gpu_hvp(out, adj, kernel, ref, ints, values, mod, seed::Int, small::Bool, primal::Set{Symbol})
    fn = Core.eval(mod, adj.adjoint); init = Core.eval(mod, adj.initstacks)
    anames = Symbol[a for a in adj.initstacks.args[1].args[2:end]]
    grad(x) = STADE.val_flatten(kernel, rk_run_adjoint(fn, init, anames, kernel, ints, values, x, ref.w)[1])
    want = (grad(ref.x0 .+ ref.h .* ref.v) .- grad(ref.x0 .- ref.h .* ref.v)) ./ (2 * ref.h)
    fns = rk_gpu_build(out.hvp, out.initstacks, small)
    names = Symbol[a for a in out.initstacks.args[1].args[2:end]]
    return rk_gpu_orders(seed, primal) do
        sig = kernel.sig
        vals = STADE.val_unflatten(kernel, ints, values, ref.x0)
        args = STADE.val_hvp_call_args(sig, ints, vals, STADE.val_unflatten(kernel, ints, values, copy(ref.w)),
                                       STADE.val_unflatten(kernel, ints, values, copy(ref.v)), STADE.val_zeros_like(kernel, values), ())
        call, ret = rk_gpu_call(fns, names, ints, vals, args)
        # the second derivatives come after the adjoint's own arguments: a (tangent, result) pair for each float argument
        floats = [a for a in sig.args if sig.kinds[a] in (:scalar_float, :array_float)]
        lead = length(sig.args) + length(floats)
        scalars = [a for a in sig.args if sig.kinds[a] === :scalar_float]
        hv = Dict{Symbol,Any}(a => sig.kinds[a] === :scalar_float ? ret[2 * findfirst(==(a), scalars)] : call[lead + 2i] for (i, a) in enumerate(floats))
        flat = STADE.val_flatten(kernel, hv)
        rk_close(flat, want, 1e-5, 1e-4) || return (:wrong, "gpu_hvp_fd", rk_gap(flat, want))
        return (:ok, "", "")
    end
end

# STADE's own call for one configuration
function rk_generate(cfg, expr)
    mode, kpp, fuse = cfg
    mode === :tangent && return STADE.stade_tangent(expr)
    mode === :adjoint && return STADE.stade_adjoint(expr; keep_push_pop = kpp, fuse_ii_loops = fuse)
    mode in (:hvp, :gpu_hvp) && return STADE.stade_hvp(expr; keep_push_pop = kpp, fuse_ii_loops = fuse)
    mode === :gpu && return STADE.stade_adjoint(expr; keep_push_pop = kpp, fuse_ii_loops = fuse)
    return STADE.stade_adjoint_split(expr)
end

# all configurations of one seed: (status, rows, expr, features, detail). status is :ok when the kernel was checked, else why it was not
function rk_seed(seed::Int; configs = rk_configs())
    k = rk_kernel(seed)
    return rk_check(k.expr, seed; configs = configs, features = k.features)
end

# the same for one kernel. `seed` draws its inputs; its arguments must have the names of the generator
function rk_check(expr::Expr, seed::Int; configs = rk_configs(), features = Set{Symbol}())
    k = (expr = expr, features = features)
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
    primal = any(c -> c[1] in (:gpu, :gpu_hvp), configs) ? rk_primal_shares(k.expr, kernel.sig.args, ints, values) : Set{Symbol}()
    ran = Dict{Symbol,Any}()      # per GPU mode: the code that ran last and its outcome. Fusion often gives the same code, which then runs once
    for cfg in configs
        mode, kpp, fuse = cfg
        out = try
            rk_generate(cfg, k.expr)
        catch e
            line = rk_first_line(e); whole = sprint(showerror, e)
            reason = kpp ? nothing : findfirst(p -> occursin(p, whole), rk_refusals())
            push!(rows, rk_row(cfg, reason === nothing ? :crash : :refused, reason === nothing ? "generate" : rk_refusals()[reason], line))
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
                reference = get(adjoints, (kpp, fuse), get(adjoints, (true, fuse), nothing))
                reference === nothing && (push!(rows, rk_row(cfg, :no_reference)); continue)
                result, oracle, detail = rk_check_hvp(out, reference, kernel, ref, ints, values, mod)
            elseif mode === :split
                result, oracle, detail = rk_check_split(out, kernel, ref, ints, values, mod)
            else
                # half of the seeds take the default options
                small = iseven(seed)
                reference = get(adjoints, (kpp, fuse), nothing)
                mode === :gpu_hvp && reference === nothing && (push!(rows, rk_row(cfg, :no_reference)); continue)
                code = Base.remove_linenums!(deepcopy(Expr(:block, out.initstacks, mode === :gpu ? out.adjoint : out.hvp)))
                last = get(ran, mode, nothing)
                if last !== nothing && last[1] == code
                    result, oracle, detail = last[2]
                elseif mode === :gpu
                    result, oracle, detail = rk_check_gpu(out, kernel, ref, ints, values, seed, small, primal)
                else
                    result, oracle, detail = rk_check_gpu_hvp(out, reference, kernel, ref, ints, values, mod, seed, small, primal)
                end
                ran[mode] = (code, (result, oracle, detail))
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
