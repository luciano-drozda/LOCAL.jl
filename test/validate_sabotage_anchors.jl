# validate_sabotage_anchors.jl: every sabotage case of every validator still finds its anchor in src/STADE.jl exactly once.
#
# A sabotage case is a tuple of string literals (label, anchor, replacement). The validator replaces the anchor in the source of STADE and checks that its own
# checks fail. When STADE.jl changes, an anchor can match zero or two places. The validator then reports "anchor found N times", but only after a run of
# minutes or hours, and only in a run that includes the sabotage. This test finds such an anchor in seconds, with no kernel run.
#
# The test reads each file of the test folder with the Julia parser. It collects the tuples whose three first elements are string literals, in the files that
# apply a sabotage to STADE.jl (the files that contain the words "anchor found"). A tuple with an interpolated string is counted as dynamic and not checked.
#
# Run:  julia validate_sabotage_anchors.jl
# Exit code 0 when every anchor matches once, 1 otherwise.

# the tuples of three string literals in an expression: (label, anchor, replacement) with the line of the file
function sab_collect_cases!(out, ex, line = 0)
    ex isa LineNumberNode && return
    ex isa Expr || return
    if ex.head === :tuple && length(ex.args) == 3 && all(a -> a isa String, ex.args) && !isempty(ex.args[2])
        push!(out, (label = ex.args[1], anchor = ex.args[2], replacement = ex.args[3]))
    end
    for a in ex.args
        sab_collect_cases!(out, a, line)
    end
    return nothing
end

# Tuples of three strings that are not sabotage cases of STADE.jl: test data of the fixed-point validator (name, kernel source, text) and the two direct cases of the
# adjoint contraction (name, first line, guard) that go to a kernel text, not to STADE.jl. Each pair is (file, label).
sab_not_cases() = [("validate_adjoint_contraction.jl", "the flat index is offset"), ("validate_adjoint_contraction.jl", "the guard is not the product of the sizes"),
                   ("validate_fixedpoint.jl", "part_solve1"), ("validate_fixedpoint.jl", "fp-corpus"), ("validate_fixedpoint.jl", "counted-corpus"),
                   ("validate_fixedpoint.jl", "inactive-read-corpus")]

# the cases of one file: the text must parse, and the file must apply a sabotage ("anchor found")
function sab_file_cases(text::String)
    occursin("anchor found", text) || return nothing
    out = NamedTuple{(:label, :anchor, :replacement), Tuple{String, String, String}}[]
    sab_collect_cases!(out, Meta.parseall(text))
    return out
end

# the problems of a set of files against the text of STADE: one line per anchor that does not match once
function sab_problems(stade::String, files::Vector{Pair{String, String}})
    problems = String[]
    ncases = 0
    for (name, text) in files
        cases = sab_file_cases(text)
        cases === nothing && continue
        for c in cases
            length(c.anchor) >= 8 || continue          # a short string is not an anchor: it can be a name or a keyword
            c.anchor == c.replacement && continue
            (name, c.label) in sab_not_cases() && continue
            ncases += 1
            n = count(c.anchor, stade)
            n == 1 || push!(problems, "$name: \"$(c.label)\": anchor found $n times")
        end
    end
    return (problems = problems, ncases = ncases)
end

function validate_sabotage_anchors(dir::String = @__DIR__)
    stade = read(joinpath(dir, "..", "src", "STADE.jl"), String)
    bad = 0
    check(c, msg) = c ? println("ok   ", msg) : (bad += 1; println("FAIL ", msg))

    # 1. the finder on synthetic text: an anchor that is present once, absent, and present twice
    syn = "alpha = 1\nbeta = 2\ngamma = 3\ngamma = 3\n"
    files = ["a.jl" => "x = [(\"one\", \"alpha = 1\", \"alpha = 9\"), (\"two\", \"delta = 4\", \"delta = 5\"), (\"three\", \"gamma = 3\", \"gamma = 4\")]\n# anchor found\n"]
    r = sab_problems(syn, files)
    check(r.ncases == 3, "synthetic: three cases are found")
    check(length(r.problems) == 2 && any(occursin("two", p) && occursin("0 times", p) for p in r.problems) && any(occursin("three", p) && occursin("2 times", p) for p in r.problems),
          "synthetic: an absent anchor and a doubled anchor are reported, a single one is not")
    check(isempty(sab_problems(syn, ["a.jl" => "x = [(\"one\", \"alpha = 1\", \"alpha = 9\")]\n# anchor found\n"]).problems), "synthetic: no problem when every anchor matches once")
    check(sab_problems(syn, ["a.jl" => "x = [(\"two\", \"delta = 4\", \"delta = 5\")]\n"]).ncases == 0, "synthetic: a file without \"anchor found\" is not read")
    check(sab_problems(syn, ["a.jl" => "x = [(\"two\", \"d\$(1)\", \"e\")]\n# anchor found\n"]).ncases == 0, "synthetic: an interpolated string is not an anchor")
    check(sab_problems(syn, ["a.jl" => "x = [(\"s\", \"a\", \"b\")]\n# anchor found\n"]).ncases == 0, "synthetic: a string shorter than 8 characters is not an anchor")

    # 2. the real files against the real STADE.jl
    names = sort(filter(f -> startswith(f, "validate_") && endswith(f, ".jl") && f != "validate_sabotage_anchors.jl", readdir(dir)))
    files = [f => read(joinpath(dir, f), String) for f in names]
    real = sab_problems(stade, files)
    for p in real.problems
        println("FAIL ", p)
    end
    bad += length(real.problems)
    check(real.ncases >= 300, "the finder reads at least 300 sabotage cases ($(real.ncases) found)")

    # an exclusion must name a label that is still in its file: a renamed label would hide a real case
    for (f, label) in sab_not_cases()
        text = get(Dict(files), f, "")
        check(occursin("\"$label\"", text), "the excluded case \"$label\" is still in $f")
    end

    # 3. a sabotage of the test itself: a copy of STADE.jl without one anchor must be reported
    victim = nothing
    for (name, text) in files
        cases = sab_file_cases(text)
        cases === nothing && continue
        i = findfirst(c -> length(c.anchor) >= 8 && c.anchor != c.replacement && count(c.anchor, stade) == 1, cases)
        i === nothing || (victim = cases[i]; break)
    end
    if victim === nothing
        check(false, "a case exists for the sabotage of the test")
    else
        broken = replace(stade, victim.anchor => "")
        after = sab_problems(broken, files)
        check(any(occursin(victim.label, p) && occursin("0 times", p) for p in after.problems), "sabotage: an anchor removed from STADE.jl is reported (\"$(victim.label)\")")
        doubled = stade * "\n" * victim.anchor
        after2 = sab_problems(doubled, files)
        check(any(occursin(victim.label, p) && occursin("2 times", p) for p in after2.problems), "sabotage: an anchor present twice is reported")
    end

    println("\n", bad == 0 ? "all sabotage anchors match once" : "*** $bad NOT OK ***")
    return bad
end

abspath(PROGRAM_FILE) == abspath(@__FILE__) && exit(validate_sabotage_anchors() == 0 ? 0 : 1)
