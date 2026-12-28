# validate_exit_codes.jl
#
# A test that prints "NOT OK" and exits with code 0 passes in a job that reads the exit code. 21 tests did that until v0.14.3.
# No validate_*.jl may drop the value of a validate_* call at its top level. This script reads the files and runs none of them.

# the names of the validate_* calls whose value the top-level statement `e` drops
function ec_dropped(e, acc = String[])
    e isa Expr || return acc
    if e.head === :call
        e.args[1] isa Symbol && startswith(string(e.args[1]), "validate_") && push!(acc, string(e.args[1]))
    elseif e.head in (:toplevel, :block, :for, :while, :let, :try)
        foreach(a -> ec_dropped(a, acc), e.args)
    elseif e.head in (:if, :elseif, :&&, :||)   # the first argument is a condition: its value is used
        foreach(a -> ec_dropped(a, acc), e.args[2:end])
    end
    return acc
end

function validate_exit_codes(dir::String = @__DIR__)
    files = sort(filter(f -> startswith(f, "validate_") && endswith(f, ".jl"), readdir(dir)))
    bad = 0
    for f in files
        calls = ec_dropped(Meta.parseall(read(joinpath(dir, f), String); filename = f))
        isempty(calls) && continue
        bad += 1
        println("NOT OK ", f, ": the value of ", join(unique(calls), ", "), " is dropped, so a failed check does not set the exit code")
    end
    println(bad == 0 ? "all $(length(files)) test files use the value of their validate_* calls" : "$bad of $(length(files)) test files NOT OK")
    return isempty(files) ? 1 : bad
end

# the shapes that caught the defect, and the two that are correct
function ec_selftest()
    bad = 0
    for (src, want) in (("validate_a()", 1), ("abspath(PROGRAM_FILE) == (@__FILE__) && validate_a(; phases = (:units,))", 1),
                        ("for x in 1:2\n validate_a(x)\nend", 1), ("if true\n validate_a()\nend", 1),
                        ("validate_a() == 0 || exit(1)", 0), ("if true\n exit(validate_a() ? 0 : 1)\nend", 0))
        got = length(ec_dropped(Meta.parseall(src)))
        got == want || (bad += 1; println("NOT OK self-test: ", repr(src), " gives ", got, ", expected ", want))
    end
    return bad
end

if abspath(PROGRAM_FILE) == @__FILE__
    exit(ec_selftest() + validate_exit_codes() == 0 ? 0 : 1)
end
