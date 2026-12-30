# validate_stack_order.jl
#
# The forward sweep saves values on stacks, and the reverse sweep takes them in the reverse order. A value saved for a loop (its reassigned bound, or a
# carried integer at the top of a `while` iteration) is taken before the loop body is replayed. When the body saves on the same stack, the value of the
# outer loop must go on the stack after the values of the body. Else the gradient is wrong, with no error.
#   - units: adjoint and split against differences of the primal; HVP against differences of the tangent.
#   - SABOTAGE: each rule of the push order, removed.
#   julia validate_stack_order.jl
include(joinpath(@__DIR__, "sabotage_run.jl"))
include(joinpath(@__DIR__, "validate_accum_alias.jl"))      # aa_check; loads STADE

so_inner() = "for j = 1:q\n z[j] = sin(z[j]) * b[k]\n end"
so_carry(open_, close_) = "k = 1\n t = 0\n while t < 2\n t = t + 1\n $open_ s = 0\n while s < 3\n s = s + 1\n y[k] = sin(y[k]) * a[s]\n k = mod(k, n) + 1\n end\n $close_ end"

# label => (argument list, body)
so_kernels() = [
    "two reassigned bounds" => ("b, z, n", "for i = 1:n\n w = mod(i, 3) + 1\n for k = 1:w\n q = mod(k, 2) + 1\n $(so_inner())\n end\n end"),
    "two reassigned bounds in a time loop" => ("b, y, z, n", "for t = 1:2\n for i = 1:n\n z[i] = y[i] * z[i]\n w = mod(i, 3) + 1\n for k = 1:w\n q = mod(k, 2) + 1\n $(so_inner())\n end\n end\n end"),
    "three reassigned bounds" => ("b, z, n", "for i = 1:n\n w = mod(i, 3) + 1\n for k = 1:w\n q = mod(k, 2) + 1\n for j = 1:q\n r = mod(j + i, 3)\n for l = 1:r\n z[l] = sin(z[l]) * b[k]\n end\n end\n end\n end"),
    "the body changes its own bound" => ("b, z, n", "w = 2\n for i = 1:n\n for k = 1:w\n q = mod(k + i, 3)\n $(so_inner())\n w = mod(w, 3) + 1\n end\n z[i] = z[i] * w\n end"),
    "the inner loop under an if" => ("b, z, n", "for i = 1:n\n w = mod(i, 3) + 1\n for k = 1:w\n if b[k] > 0.0\n q = mod(k, 2) + 1\n $(so_inner())\n end\n end\n end"),
    "a while between the two loops" => ("b, z, n", "for i = 1:n\n w = mod(i, 3) + 1\n for k = 1:w\n c = 0\n while c < 2\n c = c + 1\n q = mod(k + c, 3)\n $(so_inner())\n end\n end\n end"),
    "two whiles with one carried index" => ("a, y, n", so_carry("", "")),
    "a for between the two whiles" => ("a, y, n", so_carry("for m = 1:2\n", "end\n")),
    "an if between the two whiles" => ("a, y, n", so_carry("if t > 0\n", "end\n")),
]

function validate_stack_order(; phases = (:units, :sabotage))
    bad = 0
    check(ok, msg) = (println(rpad(ok ? "ok" : "FAIL", 6), msg); ok || (bad += 1))
    if :units in phases
        println("-- units")
        for (label, (args, body)) in so_kernels()
            wrong = try Base.invokelatest(aa_check, args, body) catch e; e isa InterruptException && rethrow(); [first(split(sprint(showerror, e), '\n'))] end
            check(isempty(wrong), label * (isempty(wrong) ? "" : ": " * join(wrong, ", ")))
        end
    end
    if :sabotage in phases
        println("-- sabotage")
        src = read(get(ENV, "STADE_SRC", joinpath(@__DIR__, "..", "src", "STADE.jl")), String)
        cases = [("a loop bound is pushed before the body", "if !(agen_use_stack_push(ectx, nm) && agen_body_pushes_bound(stmt.body, reassigned))", "if true",
                  "two reassigned bounds"),
                 ("a bound that the body changes is pushed late", "if bv in agen_collect_reassigned(stmt.body, true)", "if false", "the body changes its own bound"),
                 ("a loop under an if is not seen",
                  "st.kind == :if && (agen_body_pushes_bound(st.then, reassigned) || agen_body_pushes_bound(st.els, reassigned)) && return true", "",
                  "the inner loop under an if"),
                 ("a loop under a while is not seen", "st.kind in (:for, :while) && agen_body_pushes_bound(", "st.kind == :for && agen_body_pushes_bound(",
                  "a while between the two loops"),
                 ("a carried integer is pushed at the top", "if agen_body_carries(stmt.body, cv, kinds, agen_itbr_vars(stacks))", "if false",
                  "two whiles with one carried index"),
                 ("a while under a for is not seen", "st.kind in (:for, :while) && agen_body_carries(", "st.kind == :while && agen_body_carries(",
                  "a for between the two whiles"),
                 ("a while under an if is not seen",
                  "st.kind == :if && (agen_body_carries(st.then, v, kinds, itbr) || agen_body_carries(st.els, v, kinds, itbr)) && return true", "",
                  "an if between the two whiles")]
        mktempdir() do tmp
            for (label, old, new, target) in cases       # target: the one kernel that must see the edit
                n = length(findall(old, src))
                n == 1 || (check(false, "sabotage \"$label\": anchor found $n times"); continue)
                get(ENV, "SAB_ANCHORS_ONLY", "") == "1" && (check(true, "anchor \"$label\": found once"); continue)
                path = joinpath(tmp, "STADE_sab.jl")
                write(path, replace(src, old => new; count = 1))
                script = """
                    include($(repr(path)))
                    include($(repr(@__FILE__)))
                    for (label, (args, body)) in so_kernels()
                        label == $(repr(target)) || continue
                        wrong = try Base.invokelatest(aa_check, args, body) catch e; [sprint(showerror, e)] end
                        isempty(wrong) || println("FAIL  ", label)
                    end
                    println("RESULT 0")
                """
                check(startswith(sab_read(script), "RESULT 1"), "sabotage \"$label\": `$target` fails")
            end
        end
    end
    println(bad == 0 ? "all stack order checks passed" : "*** $bad stack order check(s) failed ***")
    return bad
end

if abspath(PROGRAM_FILE) == @__FILE__
    validate_stack_order() == 0 || exit(1)
end
