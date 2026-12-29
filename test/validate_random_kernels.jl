# validate_random_kernels.jl
#
# The random-kernel tester on fixed seeds (random_lib.jl, random_run.jl), and the proof that it can fail: planted errors in copies of STADE.jl.
#   - campaign: the failures of the fixed seeds equal the rows of random_known.tsv. A new row fails, and so does a row that no longer appears.
#     Every block shape appears in an accepted kernel, and every configuration has a kernel that passes.
#   - runner: a process that dies gives `died` for its seed.
#   - sabotage: each planted error makes the named check fail on some seed.
isdefined(Main, :sab_read) || include(joinpath(@__DIR__, "sabotage_run.jl"))
include(joinpath(@__DIR__, "random_run.jl"))

function rk_known(path = joinpath(@__DIR__, "random_known.tsv"))
    rows = [split(l, '\t') for l in eachline(path) if !isempty(l) && !startswith(l, "#")]
    return [(parse(Int, r[1]), String(r[2]), String(r[3])) for r in rows]
end

function validate_random_kernels(; seeds::Int = 100, phases = (:campaign, :runner, :sabotage))
    bad = 0
    check(ok, msg) = (println(rpad(ok ? "ok" : "FAIL", 6), msg); ok || (bad += 1))
    if :campaign in phases
        println("-- campaign")
        out = mktempdir()
        c = rk_campaign(1, seeds, out)
        found = rk_failures(c); known = [k for k in rk_known() if k[1] <= seeds]
        fresh = setdiff(found, known); gone = setdiff(known, found)
        check(isempty(fresh), "no new failure in $seeds seeds" * (isempty(fresh) ? "" : ": $(first(fresh, 5))"))
        foreach(s -> println(read(joinpath(out, "fail_$s.jl"), String)), first([s for s in unique(first.(fresh)) if isfile(joinpath(out, "fail_$s.jl"))], 2))
        check(isempty(gone), "every known failure still appears" * (isempty(gone) ? "" : ": remove $(first(gone, 5)) from random_known.tsv"))
        shapes = ["elem", "fused", "stencil", "reduce", "gather", "scatter_add", "scatter_perm", "write_after_use", "temps", "fuse_changes"]
        absent = [s for s in shapes if get(c.features, s, 0) == 0]
        check(isempty(absent), "every shape appears in an accepted kernel" * (isempty(absent) ? "" : ": not $(join(absent, ", "))"))
        passed = Set(x.config for x in c.rows if x.result === :ok)
        check(length(passed) == 10, "each of the 10 configurations passes on some kernel ($(length(passed)) do)")
    end
    lib = joinpath(@__DIR__, "random_lib.jl")
    real = joinpath(rk_root(), "src", "STADE.jl")
    if :runner in phases
        println("-- runner")
        mktempdir() do tmp
            dies = joinpath(tmp, "STADE_dies.jl")
            write(dies, read(real, String) * "\nSTADE.eval(:(stade_tangent(e::Expr) = ccall(:raise, Cint, (Cint,), 9)))\n")
            c = rk_campaign(1, 2, joinpath(tmp, "out"); src = dies)
            check(c.died == [1, 2] && length(rk_failures(c)) == 2, "a process that dies gives `died` for its seed, and the next seed runs")
        end
    end
    if :sabotage in phases
        println("-- sabotage")
        text = read(real, String)
        tangent = [(:tangent, true, false)]
        fusion = [(:adjoint, true, false), (:adjoint, true, true)]
        second = [(:adjoint, true, false), (:hvp, true, false)]
        # each case names the check that must see it
        cases = [
            ("the derivative of sin has the wrong sign", "return [Expr(:call, :cos, args[1])]", "return [der_neg(Expr(:call, :cos, args[1]))]",
             "tangent_fd", tangent),
            ("a later write does not stop a forward fusion", "any(v -> v in later, read_floats) && return false", "false", "adjoint_fd", fusion),
            ("a fused loop repeats its array writes at the backward position", "        agen_ii_recompute_stmts(stmt.body) :\n",
             "        agen_forward_body(stmt.body, kinds, active_map, local_value_needed, reassigned, stacks, exempt; ectx = local_ectx, lin_body = lin_stmt.body, unsafe = unsafe) :\n",
             "state", fusion),
            ("the second derivative drops the array elements", "return Expr(:ref, shadow_of[expr.args[1]], expr.args[2:end]...)", "return 0.0",
             "hvp_fd", second),
        ]
        mktempdir() do tmp
            for (label, old, new, oracle, configs) in cases
                n = length(findall(old, text))
                if n != 1
                    check(false, "sabotage \"$label\": anchor found $n times")
                    continue
                end
                get(ENV, "SAB_ANCHORS_ONLY", "") == "1" && (check(true, "anchor \"$label\": found once"); continue)
                path = joinpath(tmp, "STADE_sab.jl")
                write(path, replace(text, old => new; count = 1))
                script = """
                    include($(repr(path)))
                    include($(repr(lib)))
                    for seed in 1:100
                        r = rk_seed(seed; configs = $(repr(configs)))
                        any(x -> x.result === :wrong && x.oracle == $(repr(oracle)), r.rows) || continue
                        println("FAIL  seed ", seed)
                    end
                    println("RESULT 0")
                """
                check(startswith(sab_read(script), "RESULT 1"), "sabotage \"$label\": $oracle sees it")
            end
        end
    end
    println(bad == 0 ? "all random kernel checks passed" : "*** $bad random kernel check(s) failed ***")
    return bad
end

if abspath(PROGRAM_FILE) == @__FILE__
    validate_random_kernels() == 0 || exit(1)
end
