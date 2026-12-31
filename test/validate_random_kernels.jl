# validate_random_kernels.jl
#
# The random-kernel tester on fixed seeds (random_lib.jl, random_run.jl), and the proof that it can fail: planted errors in copies of STADE.jl.
#   - campaign: the failures of the fixed seeds equal the rows of random_known.tsv. A new row fails, and so does a row that no longer appears.
#     Every shape and modifier of rk_wanted() appears in an accepted kernel, and every configuration has a kernel that passes.
#   - shared: a primal that writes one element from two iterations gives `shared_primal` on the GPU code, not a failure.
#   - corpus: the kernels that the tester found, kept by hand. Each one of random-corpus/ (fixed) passes, and each one of random-defects/ (open) fails as its
#     rows of random_known.tsv say. The other validators walk every *-corpus directory, so a kernel that does not work yet must not be in one.
#   - runner: a process that dies gives `died` for its seed.
#   - long: the long run (random_long.jl) merges its child processes, and its report shows a kernel for a planted failure.
#   - sabotage: each planted error makes the named check fail on some seed.
isdefined(Main, :sab_read) || include(joinpath(@__DIR__, "sabotage_run.jl"))
include(joinpath(@__DIR__, "random_run.jl"))
include(joinpath(@__DIR__, "random_long.jl"))
isdefined(Main, :STADE) || include(joinpath(@__DIR__, "..", "src", "STADE.jl"))
include(joinpath(@__DIR__, "random_lib.jl"))      # here to choose the fixed seeds; the checks run in child processes

function rk_known(path = joinpath(@__DIR__, "random_known.tsv"))
    rows = [split(l, '\t') for l in eachline(path) if !isempty(l) && !startswith(l, "#")]
    return [(String(r[1]), String(r[2]), String(r[3])) for r in rows]      # (seed or name of a corpus kernel, configuration, oracle)
end

# (name, configuration, oracle) of every failure of the adopted kernels
function rk_corpus(dirs = [joinpath(@__DIR__, d) for d in ("random-corpus", "random-defects")])
    out = Tuple{String,String,String}[]
    # git keeps no empty folder: with no open defect, random-defects/ is absent
    for dir in filter(isdir, dirs), f in sort(readdir(dir))
        endswith(f, ".jl") || continue
        ex = only(x for x in Meta.parseall(read(joinpath(dir, f), String)).args if x isa Expr && x.head === :function)
        ex = Base.remove_linenums!(ex)
        r = Base.invokelatest(rk_check, ex, 1)
        name = chopsuffix(f, ".jl")
        r.status === :ok || push!(out, (String(name), "-", string(r.status)))
        append!(out, [(String(name), x.config, x.oracle) for x in r.rows if x.result in (:wrong, :crash)])
        # an even seed takes the other GPU options (coarsen = 2, forced reductions). Its inputs need not suit the kernel, so only the rows count
        even = Base.invokelatest(rk_check, ex, 2; configs = [c for c in rk_configs() if c[1] in (:gpu, :gpu_hvp) || (c[1] === :adjoint && !c[2])])
        append!(out, [(String(name), x.config, x.oracle) for x in even.rows if x.result in (:wrong, :crash)])
    end
    return out
end

# the features of a seed whose kernel the tester accepts, else none. Only the primal runs, so this is cheap
rk_accepted_features(seed) = (r = rk_seed(seed; configs = []); r.status === :ok ? r.features : Set{Symbol}())

# the first `n` seeds, and for each feature that their accepted kernels lack the first later seed that has it
function rk_fixed_seeds(n::Int)
    seeds = collect(1:n)
    have = union((rk_accepted_features(s) for s in seeds)...)
    for f in rk_wanted()
        (f in have || f === :fuse_changes) && continue       # :fuse_changes needs generated code, and about a quarter of the kernels have it
        s = n + 1
        while !(f in rk_accepted_features(s))
            s += 1
        end
        push!(seeds, s); union!(have, rk_accepted_features(s))
    end
    return seeds
end

# a flattened loop whose plain write collides: `i + j - 1` is one element for several `k`
rk_colliding() = Base.remove_linenums!(:(function rk(a, y, n, m)
    for k = 1:n * m
        i = div(k - 1, m) + 1
        j = mod(k - 1, m) + 1
        p = i + j - 1
        a[p] = y[k] * y[k]
    end
    return nothing
end))

function validate_random_kernels(; n::Int = 60, phases = (:campaign, :corpus, :shared, :runner, :long, :sabotage))
    bad = 0
    check(ok, msg) = (println(rpad(ok ? "ok" : "FAIL", 6), msg); ok || (bad += 1))
    if :campaign in phases
        println("-- campaign")
        out = mktempdir()
        seeds = rk_fixed_seeds(n)
        c = rk_campaign(seeds, out)
        found = [(string(f[1]), f[2], f[3]) for f in rk_failures(c)]; known = [k for k in rk_known() if tryparse(Int, k[1]) in seeds]
        fresh = setdiff(found, known); gone = setdiff(known, found)
        check(isempty(fresh), "no new failure in $(length(seeds)) seeds" * (isempty(fresh) ? "" : ": $(first(fresh, 5))"))
        foreach(s -> println(read(joinpath(out, "fail_$s.jl"), String)), first([s for s in unique(first.(fresh)) if isfile(joinpath(out, "fail_$s.jl"))], 2))
        check(isempty(gone), "every known failure still appears" * (isempty(gone) ? "" : ": remove $(first(gone, 5)) from random_known.tsv"))
        absent = [s for s in string.(rk_wanted()) if get(c.features, s, 0) == 0]
        check(isempty(absent), "every feature appears in an accepted kernel" * (isempty(absent) ? "" : ": not $(join(absent, ", "))"))
        passed = Set(x.config for x in c.rows if x.result === :ok)
        check(length(passed) == 14, "each of the 14 configurations passes on some kernel ($(length(passed)) do)")
    end
    if :corpus in phases
        println("-- corpus")
        found = rk_corpus(); known = [k for k in rk_known() if tryparse(Int, k[1]) === nothing]
        fresh = setdiff(found, known); gone = setdiff(known, found)
        check(isempty(fresh), "no new failure in the adopted kernels" * (isempty(fresh) ? "" : ": $fresh"))
        check(isempty(gone), "every known defect is still there ($(length(unique(first.(known)))) kernels)" *
              (isempty(gone) ? "" : ": fixed? remove $gone from random_known.tsv"))
    end
    if :shared in phases
        println("-- shared")
        ex = rk_colliding()
        r = Base.invokelatest(rk_check, ex, 1)
        gpu = [x.result for x in r.rows if startswith(x.config, "gpu")]
        check(gpu == fill(:shared_primal, 4) && !rk_failed(r), "a primal with a colliding plain write: the 4 GPU configurations say shared_primal ($gpu)")
    end
    lib = joinpath(@__DIR__, "random_lib.jl")
    real = joinpath(rk_root(), "src", "STADE.jl")
    if :runner in phases
        println("-- runner")
        mktempdir() do tmp
            dies = joinpath(tmp, "STADE_dies.jl")
            write(dies, read(real, String) * "\nSTADE.eval(:(stade_tangent(e::Expr) = ccall(:raise, Cint, (Cint,), 9)))\n")
            c = rk_campaign([1, 2], joinpath(tmp, "out"); src = dies)
            check(c.died == [1, 2] && length(rk_failures(c)) == 2, "a process that dies gives `died` for its seed, and the next seed runs")
        end
    end
    if :long in phases
        println("-- long")
        mktempdir() do tmp
            clean = joinpath(tmp, "clean")
            n = rk_long(1, 6, clean; src = real, jobs = 2, block = 3)
            report = read(joinpath(clean, "report.md"), String)
            check(n == 0 && occursin("(6 run)", report) && occursin("\nNone.", report), "the long run reports six seeds of two processes and no failure")
            broken = joinpath(tmp, "STADE_broken.jl")
            write(broken, read(real, String) * "\nSTADE.eval(:(stade_tangent(e::Expr) = error(\"planted\")))\n")
            out = joinpath(tmp, "broken")
            n = rk_long(1, 6, out; src = broken, jobs = 2, block = 3)
            report = read(joinpath(out, "report.md"), String)
            check(n > 0 && occursin("tangent: generate", report) && occursin("```julia\n# seed ", report) && occursin("function rk(", report),
                  "the report of the long run shows a kernel for a planted failure")
        end
    end
    if :sabotage in phases
        println("-- sabotage")
        text = read(real, String)
        tangent = [(:tangent, true, false)]
        fusion = [(:adjoint, true, false), (:adjoint, true, true)]
        second = [(:adjoint, true, false), (:hvp, true, false)]
        device = [(:gpu, false, false)]
        device_second = [(:adjoint, false, false), (:gpu_hvp, false, false)]
        halved = ("function cgen_atomic_add(backend, target, other)\n",
                  "function cgen_atomic_add(backend, target, other)\n    other = Expr(:call, :*, 0.5, other)\n")
        forced = [(:gpu, false, false)]
        # each case names the check that must see it, and a seed that did when the case was written: it is tried first
        cases = [
            ("the derivative of sin has the wrong sign", "return [Expr(:call, :cos, args[1])]", "return [der_neg(Expr(:call, :cos, args[1]))]",
             "tangent_fd", tangent, 1),
            ("a later write does not stop a forward fusion", "any(v -> v in later, read_floats) && return false", "false", "adjoint_fd", fusion, 1),
            ("a fused loop repeats its array writes at the backward position", "        agen_ii_recompute_stmts(stmt.body) :\n",
             "        agen_forward_body(stmt.body, kinds, active_map, local_value_needed, reassigned, stacks, exempt; ectx = local_ectx, lin_body = lin_stmt.body, unsafe = unsafe) :\n",
             "state", fusion, 1),
            ("the second derivative drops the array elements", "return Expr(:ref, shadow_of[expr.args[1]], expr.args[2:end]...)", "return 0.0",
             "hvp_fd", second, 1),
            # the two defects of v0.13.0 and v0.13.1, put back
            ("two iterations may share an element of a fused loop", "function ii_iterations_independent(kernel_body, stmt, only = nothing)\n",
             "function ii_iterations_independent(kernel_body, stmt, only = nothing)\n    return true\n", "adjoint_fd", fusion, 116),
            ("an integer read before its block assigns it is not restored", "get(kinds, v, :none) == :scalar_int && push!(unsafe, v)", "nothing",
             "adjoint_fd", [(:adjoint, true, false)], 7),
            # the GPU code: two planted shared writes, and two wrong values without one
            ("an atomic add of the GPU code is a plain add", "function cgen_atomic_add(backend, target, other)\n",
             "function cgen_atomic_add(backend, target, other)\n    return Expr(:(+=), target, other)\n", "ownership", device, 6),
            ("the GPU code sees no overlap between the writes of two threads", "function cgen_race_write_arrays(body::Vector{NamedTuple}, thread_var::Symbol)\n",
             "function cgen_race_write_arrays(body::Vector{NamedTuple}, thread_var::Symbol)\n    return Set{Symbol}()\n", "ownership", device, 89),
            ("an atomic add of the GPU code adds half", halved..., "gpu_fd", device, 6),
            ("an atomic add of the GPU HVP adds half", halved..., "gpu_hvp_fd", device_second, 6),
            # the defect of v0.18.1, put back: the probe of a coarsened kernel gets an element for the box
            ("the probe of a kernel gets an element of a boxed scalar",
             "x isa Expr && !launches(x) ? Expr(x.head, Any[sub(a) for a in x.args]...) : x\n    uses(x) = x isa Symbol ? x in vars : x isa Expr && !launches(x) && any(uses, x.args)",
             "x isa Expr ? Expr(x.head, Any[sub(a) for a in x.args]...) : x\n    uses(x) = x isa Symbol ? x in vars : x isa Expr && any(uses, x.args)",
             "run", forced, [270, 100674]),      # one seed for Julia 1.10 and one for 1.11: a seed gives another kernel there
        ]
        mktempdir() do tmp
            for (label, old, new, oracle, configs, hint) in cases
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
                    for seed in vcat($hint, 1:300)
                        r = rk_seed(seed; configs = $(repr(configs)))
                        any(x -> x.result in (:wrong, :crash) && x.oracle == $(repr(oracle)), r.rows) || continue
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
