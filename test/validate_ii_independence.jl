isdefined(Main, :STADE) || include(joinpath(@__DIR__, "..", "src", "STADE.jl"))
using Logging

# test/ii-corpus holds the guard kernels that the GPU corpus cannot: the GPU stage still runs their loops one thread per index
function ii_test_path(name)
    path = joinpath(@__DIR__, "val-corpus", name * ".jl")
    return isfile(path) ? path : joinpath(@__DIR__, "ii-corpus", name * ".jl")
end
ii_test_plan(name) = sort(string.(values(STADE.agen_ii_plan(STADE.parse_kernel(STADE.io_read_corpus_entry(ii_test_path(name)))))))

# "" when the adjoint and the HVP with fuse_ii_loops pass the finite-difference and dot-product oracles in both stack modes
function ii_test_gradient(name::String)
    for (mode, check) in (("adjoint", STADE.stade_validate_adjoint_file), ("hvp", STADE.stade_validate_hvp_file)), kpp in (true, false)
        yaml = tempname() * ".yaml"
        ok = try
            with_logger(() -> check(ii_test_path(name); trials = 4, int_lo = 4, int_hi = 5, keep_push_pop = kpp, fuse_ii_loops = true,
                                    yaml_path = yaml).ok, NullLogger())
        catch e
            return "$mode keep_push_pop=$kpp: " * first(sprint(showerror, e), 120)
        finally
            rm(yaml; force = true)
        end
        ok || return "$mode keep_push_pop=$kpp: wrong"
    end
    return ""
end

# whether the proof accepts the first loop of a kernel given as text
function ii_test_proof(text::String)
    kernel = STADE.parse_kernel(Meta.parse(text))
    loop = kernel.body[findfirst(st -> st.kind == :for, kernel.body)]
    return STADE.ii_iterations_independent(kernel.body, loop)
end

"""
    validate_ii_independence()

Regression gate for what `fuse_ii_loops` must prove before it reorders a loop. No GPU needed.

Every fused kind runs a loop's adjoint in forward order, so no two iterations may share an element of an array the loop writes. An
`:independent` loop also runs its adjoint at the forward position, so nothing later may write what it touches. The other kinds
rebuild the loop's locals at the backward position, so their sources must still be there.

  1. PROOF: index shapes the proof accepts and refuses.
  2. PLAN: what the `ii_*` guard kernels classify.
  3. GRADIENT: adjoint and HVP of the same kernels, with fusing on.
  4. SABOTAGE: in a fresh process each condition is removed, and the kernel written for it must then fail.
"""
function validate_ii_independence()
    bad = 0
    check(ok, msg) = (println(rpad(ok ? "ok" : "FAIL", 6), msg); ok || (bad += 1))

    # 1. PROOF. `idx` is a permutation by the contract of a gathered write.
    wrap(head, lines) = "function k(x, y, idx, n, m)\n" * head * "\n        a = x[i]\n" * lines * "\n    end\n    return nothing\nend"
    loop(lines; head = "for i = 1:n") = wrap("    " * head, lines)
    proofs = [
        ("one element per iteration", loop("y[i] = a"), true),
        ("a gathered write", loop("j = idx[i]\ny[j] = a"), true),
        ("a gathered update", loop("j = idx[i]\ny[j] = y[j] * a"), true),
        ("a sum into one element", loop("y[1] = y[1] + a"), true),
        ("a product into one element", loop("y[1] = y[1] * a"), false),
        ("a sum that the loop also reads", loop("y[1] = y[1] + a\ny[i + 1] = y[1] * a"), false),
        ("one element for every iteration", loop("y[1] = a"), false),
        ("neighbours overlap", loop("y[i] = a\ny[i + 1] = a"), false),
        ("a stride that holds its block", loop("y[2 * i - 1] = a\ny[2 * i] = a"), true),
        ("a stride shorter than its block", loop("y[2 * i] = a\ny[2 * i + 2] = a"), false),
        ("a stride of the step", loop("y[i] = a\ny[i + 1] = a"; head = "for i = 1:2:n"), true),
        ("an index of the loop variable times zero", loop("j = i - i + 1\ny[j] = a"), false),
        ("a row of a matrix", loop("for j = 1:m\ny[(i - 1) * m + j] = a\nend"), true),
        ("rows that overlap", loop("for j = 1:m\ny[(i - 1) * n + j] = a\nend"), false),
        ("a name read before its assignment", loop("k = o\no = i\ny[k + 1] = a"), false),
    ]
    for (what, text, want) in proofs
        src = want || !occursin("k = o\n", text) ? text : replace(text, "    for i" => "    o = 0\n    for i")
        check(ii_test_proof(src) == want, "proof: " * what * (want ? " is accepted" : " is refused"))
    end

    # 2. PLAN
    expected = Dict(
        "ii_shared_elem" => String[], "ii_time_inplace" => String[], "ii_later_copy" => String[], "ii_moving_bound" => String[],
        "ii_digit_alias" => String[], "ii_later_write" => ["recompute"], "ii_index_forms" => fill("independent", 5),
    )
    for (name, want) in sort(collect(expected))
        got = ii_test_plan(name)
        check(got == want, "plan $name: " * (got == want ? "$(length(got)) loops as expected" : "got $got, want $want"))
    end

    # 3. GRADIENT
    for name in sort(collect(keys(expected)))
        msg = ii_test_gradient(name)
        check(isempty(msg), "gradient $name" * (isempty(msg) ? "" : ": " * msg))
    end

    # 4. SABOTAGE
    stade_src = read(joinpath(@__DIR__, "..", "src", "STADE.jl"), String)
    self = @__FILE__
    function sabotaged(old, new, name)
        count(old, stade_src) == 1 || return "patch text not found exactly once"
        tmp = tempname() * ".jl"
        write(tmp, replace(stade_src, old => new))
        script = "include($(repr(tmp))); include($(repr(self))); println(\"RESULT [\", ii_test_gradient($(repr(name))), \"]\")"
        out = try read(`$(Base.julia_cmd()) --startup-file=no -e $script`, String) catch; "" end
        rm(tmp; force = true)
        m = match(r"RESULT \[(.*)\]"s, out)
        m === nothing && return "no result"
        return isempty(m.captures[1]) ? "not caught" : "caught"
    end
    sab = [
        ("two iterations may share an element", "function ii_iterations_independent(kernel_body, stmt, only = nothing)\n", "function ii_iterations_independent(kernel_body, stmt, only = nothing)\n    return true\n", "ii_shared_elem"),
        ("a later write does not stop the forward position", "function ii_forward_fusion_safe(kernel, stmt, active_map)\n", "function ii_forward_fusion_safe(kernel, stmt, active_map)\n    return true\n", "ii_later_write"),
        ("the sources of a recompute are not checked", "function ii_backward_rebuildable(kernel, stmt, vars, restored, active_map, sites, exempt)\n", "function ii_backward_rebuildable(kernel, stmt, vars, restored, active_map, sites, exempt)\n    return true\n", "ii_later_copy"),
        ("any later write counts as saved", "!get(sites, agen_site_key(body, idx), false) && return false", "false && return false", "ii_later_copy"),
        ("a bound may move with the loop variable", "(ii_poly_uses(lo, env.var) || ii_poly_uses(hi, env.var)) && return nothing", "", "ii_moving_bound"),
        ("a digit may move with an inner loop", "any(x -> ii_atom_uses(digit, x[1]), env.ctx) && return Any[]", "", "ii_digit_alias"),
        ("a negative value is split into digits", "high in known && ii_never_negative(a[2], env, lo, hi) && (grew |= learn!(a[2]))", "high in known && (grew |= learn!(a[2]))", "ii_digit_alias"),
    ]
    for (what, old, new, name) in sab
        r = sabotaged(old, new, name)
        check(r == "caught", "sabotage \"$what\": $name $r")
    end
    println("\n", bad == 0 ? "all independence checks passed" : "*** $bad independence check(s) failed ***")
    return bad
end

if abspath(PROGRAM_FILE) == @__FILE__
    exit(validate_ii_independence() == 0 ? 0 : 1)
end
