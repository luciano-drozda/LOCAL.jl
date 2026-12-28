# validate_sabotage_anchors.jl: every sabotage case of every validator still finds its anchor in src/STADE.jl.
#
# A sabotage case replaces an anchor in the source of STADE with another text and checks that its own checks then fail. When STADE.jl changes, an anchor can
# match zero or two places. The validator then reports it only after a run of minutes or hours, and only in a run that includes the sabotage. This test finds
# such an anchor in seconds, with no kernel run.
#
# The test reads, with the Julia parser, each file of the test folder that rewrites STADE.jl. The validators write a case in four ways:
#   - a tuple whose three first elements are string literals: (label, anchor, replacement, ...),
#   - a list of edits [(anchor, replacement), ...], in a file that applies them with "for (old, new) in",
#   - a variable that holds the anchor and goes to count(...) or findall(...) on the source of STADE,
#   - a direct call of a function whose name starts with "sab", with the anchor and the replacement as string literals.
# An anchor in an edit list can be a variable that holds one string literal. A computed anchor (join, interpolation) is not checked.
#
# It also checks the shared runner (sabotage_run.jl): a sabotaged copy that does not load must not count as caught.
#
# Run:  julia validate_sabotage_anchors.jl
# Exit code 0 when every anchor matches the expected number of times (one, except where the validator asks for another count), 1 otherwise.

include(joinpath(@__DIR__, "sabotage_run.jl"))

# names bound to one string literal in a file (`nothing` when a name gets two different strings)
function sab_collect_strings!(env, ex)
    ex isa Expr || return env
    if ex.head === :(=) && ex.args[1] isa Symbol && ex.args[2] isa String
        s = ex.args[1]
        env[s] = haskey(env, s) && env[s] != ex.args[2] ? nothing : ex.args[2]
    end
    foreach(a -> sab_collect_strings!(env, a), ex.args)
    return env
end

sab_string(x, env) = x isa String ? x : x isa Symbol ? get(env, x, nothing) : nothing

sab_is_pair(x) = x isa Expr && x.head === :tuple && length(x.args) == 2

function sab_push!(out, label, anchor, replacement)
    (anchor === nothing || isempty(anchor)) || push!(out, (label = label, anchor = anchor, replacement = replacement === nothing ? "" : replacement))
    return nothing
end

# the cases in an expression; `label` is the first string of the closest tuple around it
function sab_collect_cases!(out, ex, env, edits::Bool, label = "")
    ex isa Expr || return
    args = ex.args
    if ex.head === :tuple
        !isempty(args) && args[1] isa String && (label = args[1])
        length(args) >= 3 && all(a -> a isa String, args[1:3]) && sab_push!(out, args[1], args[2], args[3])
    elseif ex.head === :vect && edits && !isempty(args) && all(sab_is_pair, args)
        for p in args
            sab_push!(out, label, sab_string(p.args[1], env), sab_string(p.args[2], env))
        end
    elseif ex.head === :call && args[1] in (:count, :findall) && length(args) == 3 && args[2] isa Symbol && args[3] in (:src, :text, :stade_src)
        sab_push!(out, string(args[2]), sab_string(args[2], env), "")
    elseif ex.head === :call && args[1] isa Symbol && startswith(string(args[1]), "sab") && length(args) >= 3 && args[2] isa String && args[3] isa String
        sab_push!(out, string(args[1]), args[2], args[3])
    end
    for a in args
        sab_collect_cases!(out, a, env, edits, label)
    end
    return nothing
end

# Strings that look like a case and are not an anchor in STADE.jl: test data, kernel text rewritten in the test, and definitions that replace a function.
# Each pair is (file, label).
sab_not_cases() = [("validate_adjoint_contraction.jl", "the flat index is offset"), ("validate_adjoint_contraction.jl", "the guard is not the product of the sizes"),
                   ("validate_adjoint_contraction.jl", "an operand is also a target"), ("validate_adjoint_contraction.jl", "a temporary has a parameter's name"),
                   ("validate_adjoint_contraction.jl", "a temporary is read after the loop"), ("validate_adjoint_contraction.jl", "the target index does not read the loop variable"),
                   ("validate_adjoint_contraction.jl", "reversed threads"), ("validate_adjoint_contraction.jl", "reversed threads, the index offset"),
                   ("validate_array_snapshot.jl", "asnap_readbefore"), ("validate_array_snapshot.jl", "asnap_ok"),
                   ("validate_checkpoint.jl", "ck_solve"), ("validate_checkpoint_corpus.jl", "--zero"), ("validate_checkpoint_corpus.jl", "val-corpus"),
                   ("validate_contraction.jl", "the column is changed after its decode"), ("validate_jacc_contraction.jl", "threadIdx"),
                   ("validate_remat.jl", "nested writes never clear the earlier definition"), ("validate_remat.jl", "nested int writes never void block-local ints"),
                   ("validate_remat.jl", "xv5_stack"),
                   ("validate_reserved_names.jl", "__inl_inner_1_3_middle_c1"), ("validate_reserved_names.jl", "__inl_h_1_1_x"),
                   ("validate_reserved_names.jl", "__inl_h"), ("validate_reserved_names.jl", "val-corpus"),
                   ("validate_fixedpoint.jl", "part_solve1"), ("validate_fixedpoint.jl", "fp-corpus"), ("validate_fixedpoint.jl", "counted-corpus"),
                   ("validate_fixedpoint.jl", "inactive-read-corpus")]

# an anchor matches once, except where the validator asks for two matches, or replaces every match
function sab_matches(file, n)
    file == "validate_liveout.jl" && return n == 2
    file == "validate_checkpoint_hvp.jl" && return n >= 1
    return n == 1
end

# the cases of one file, or `nothing` for a file that does not rewrite STADE.jl
function sab_file_cases(text::String)
    (occursin("STADE.jl", text) || occursin("STADE_SRC", text)) && occursin("replace(", text) || return nothing
    ex = Meta.parseall(text)
    out = NamedTuple{(:label, :anchor, :replacement), Tuple{String, String, String}}[]
    sab_collect_cases!(out, ex, sab_collect_strings!(Dict{Symbol, Any}(), ex), occursin("for (old, new) in", text))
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
            sab_matches(name, n) || push!(problems, "$name: \"$(c.label)\": anchor found $n times")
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
    mark = "\nt = replace(read(\"STADE.jl\", String), a => b)\n"
    one(body) = sab_problems(syn, ["a.jl" => body * mark])
    r = one("x = [(\"one\", \"alpha = 1\", \"alpha = 9\"), (\"two\", \"delta = 4\", \"delta = 5\"), (\"three\", \"gamma = 3\", \"gamma = 4\")]")
    check(r.ncases == 3, "synthetic: three cases are found")
    check(length(r.problems) == 2 && any(occursin("two", p) && occursin("0 times", p) for p in r.problems) && any(occursin("three", p) && occursin("2 times", p) for p in r.problems),
          "synthetic: an absent anchor and a doubled anchor are reported, a single one is not")
    check(length(one("x = [(\"four\", \"delta = 4\", \"delta = 5\", [\"k\"])]").problems) == 1, "synthetic: a tuple of four elements is a case")
    r = one("g = \"delta = 4\"\nx = [(\"edits\", [(g, \"\"), (\"alpha = 1\", \"\")], \"k\")]\nfor (old, new) in x end")
    check(r.ncases == 2 && length(r.problems) == 1 && occursin("edits", r.problems[1]), "synthetic: an edit list is read, also an anchor held in a variable")
    check(length(one("old = \"delta = 4\"\ncount(old, src) == 1").problems) == 1, "synthetic: an anchor in a variable that goes to count is read")
    check(length(one("sabotaged(\"delta = 4\", \"delta = 5\")").problems) == 1, "synthetic: the strings of a direct sabotage call are read")
    check(isempty(one("x = [(\"one\", \"alpha = 1\", \"alpha = 9\")]").problems), "synthetic: no problem when every anchor matches once")
    check(sab_problems(syn, ["a.jl" => "x = [(\"two\", \"delta = 4\", \"delta = 5\")]\n"]).ncases == 0, "synthetic: a file that does not rewrite STADE.jl is not read")
    check(one("x = [(\"two\", \"d\$(1)\", \"e\")]").ncases == 0, "synthetic: an interpolated string is not an anchor")
    check(one("x = [(\"s\", \"a\", \"b\")]").ncases == 0, "synthetic: a string shorter than 8 characters is not an anchor")

    # 2. the runner of the sabotaged scripts: a copy that does not load is not a caught case, an error in a check is one
    mktempdir() do tmp
        broken = joinpath(tmp, "broken.jl"); write(broken, "function f(\n")
        sound = joinpath(tmp, "sound.jl"); write(sound, "g() = 1\n")
        # the runner prints a FAIL line for this case, which would read as a failure of this file
        out = redirect_stdout(() -> sab_read("include($(repr(broken)))\nprintln(\"RESULT 1\")"), devnull)
        check(out == "RESULT 0\n", "runner: a sabotaged copy that does not load is not caught")
        check(sab_read("include($(repr(sound)))\nmissing_function()") == "ERR", "runner: an error after the copy has loaded is a catch")
        quiet(script) = redirect_stdout(() -> sab_read(script), devnull)
        die = "ccall(:raise, Cint, (Cint,), 9)"
        check(quiet("include($(repr(sound)))\n$die") == "RESULT 0\n", "runner: a run that is killed twice is not caught")
        check(quiet("include($(repr(sound)))\nexit(3)") == "RESULT 0\n", "runner: a run that exits with no Julia error is not caught")
        once = joinpath(tmp, "once")
        check(quiet("isfile($(repr(once))) || (touch($(repr(once))); $die)\nprintln(\"RESULT 1\")") == "RESULT 1\n", "runner: a run that is killed once runs again")
        out = withenv("SAB_NOFF" => "1") do
            quiet("println(\"FAIL x\"); flush(stdout)\n$die")
        end
        check(out == "RESULT 1\n", "runner: a FAIL line before a death is a catch")
    end

    # 3. the real files against the real STADE.jl
    names = sort(filter(f -> startswith(f, "validate_") && endswith(f, ".jl") && f != "validate_sabotage_anchors.jl", readdir(dir)))
    files = [f => read(joinpath(dir, f), String) for f in names]
    real = sab_problems(stade, files)
    for p in real.problems
        println("FAIL ", p)
    end
    bad += length(real.problems)
    check(real.ncases >= 800, "the finder reads at least 800 sabotage cases ($(real.ncases) found)")

    # an exclusion must name a label that is still in its file: a renamed label would hide a real case
    for (f, label) in sab_not_cases()
        text = get(Dict(files), f, "")
        check(occursin("\"$label\"", text), "the excluded case \"$label\" is still in $f")
    end

    # 4. a sabotage of the test itself: a copy of STADE.jl without one anchor must be reported
    victim = nothing
    for (name, text) in files
        cases = sab_file_cases(text)
        (cases === nothing || !sab_matches(name, 1) || sab_matches(name, 2)) && continue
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

    println("\n", bad == 0 ? "all sabotage anchors match" : "*** $bad NOT OK ***")
    return bad
end

abspath(PROGRAM_FILE) == abspath(@__FILE__) && exit(validate_sabotage_anchors() == 0 ? 0 : 1)
