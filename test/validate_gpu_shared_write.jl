# A loop whose threads write one element must not run one GPU thread per index. Needs no GPU: it asks the gate and reads the generated code.
#   julia validate_gpu_shared_write.jl [--no-sabotage]
const STADE_PATH = get(ENV, "STADE_PATH", joinpath(@__DIR__, "..", "src", "STADE.jl"))
include(STADE_PATH)
using Logging

# name => loop of a kernel `(x, y, idx, n, m, d)`; `a = x[i]` is in scope after the first line.
outer(body; head = "for i = 1:n") = "function k(x, y, idx, n, m, d)\n    $head\n        a = x[i]\n$body\n    end\n    return nothing\nend\n"
rows(index; inner = "1:m") = "        for j = $inner\n            y[$index] = a * a\n        end"

const RACY = [
    "diagonal"      => outer(rows("i + j")),
    "short_stride"  => outer(rows("(i - 1) * 2 + j")),
    "same_row"      => outer(rows("j + 0 * i")),
    "digit_join"    => outer(rows("div(i + j - 1, 3) * 3 + mod(i + j - 1, 3) + 1"; inner = "1:3")),
    "halved"        => outer("        y[div(i - 1, 2) + 1] = a * a"),
    "halved_name"   => outer("        k = div(i - 1, 2) + 1\n        y[k] = a * a"),
    "halved_guard"  => outer("        if a > 0.0\n            y[div(i - 1, 2) + 1] = a * a\n        end"),
    "halved_down"   => outer("        y[div(i - 1, 2) + 1] = a * a"; head = "for i = n:-1:1"),
    "times_zero"    => outer("        y[i * 0 + 1] = a * a"),
    "modded_name"   => outer("        k = mod(i - 1, 7) + 1\n        y[k] = a * a"),
    "first_two"     => outer("        k = i\n        if i <= 2\n            k = 1\n        end\n        y[k] = a * a"),
    "literal_radix" => "function k(x, y, idx, n, m, d)\n    w = 3\n    for i = 1:n\n        a = x[i]\n        for j = 1:2\n            y[div(i + j - 1, w) * w + mod(i + j - 1, w) + 1] = a * a\n        end\n    end\n    return nothing\nend\n",
    "counted"       => outer("        k = 0\n        for j = 1:2\n            k = k + 1\n            y[i + k] = a * a\n        end"),
]

const SAFE = [
    "plain"         => outer("        y[i] = a * a"),
    "reversed"      => outer("        y[n - i + 1] = a * a"),
    "descending"    => outer("        y[i] = a * a"; head = "for i = n:-1:1"),
    "block"         => outer(rows("(i - 1) * d + j"; inner = "1:d")),
    "row_major"     => outer(rows("(i - 1) * m + j")),
    "column"        => outer(rows("(j - 1) * n + i")),
    "fixed_stride"  => outer(rows("(i - 1) * 100 + j"; inner = "1:100")),
    "pairs"         => outer("        k = 2 * i - 1\n        y[k] = a * a\n        y[k + 1] = a"),
    "gathered"      => outer("        k = idx[i]\n        y[k] = a * a"),
    "halved_sum"    => outer("        k = div(i - 1, 2) + 1\n        y[k] = y[k] + a * a"),
    "flat_nest"     => "function k(x, y, idx, n, m, d)\n    for p = 1:n * m\n        i = div(p - 1, m) + 1\n        j = mod(p - 1, m) + 1\n        y[(i - 1) * m + j] = x[p]\n    end\n    return nothing\nend\n",
]

function gate_reason(src)
    f = tempname() * ".jl"
    write(f, src)
    kernel = STADE.parse_kernel(STADE.io_read_corpus_entry(f))
    loop = first(st for st in kernel.body if st.kind == :for)
    consts = Dict{Symbol,Any}(st.lhs => st.rhs for st in kernel.body if st.kind == :assign && st.lhs isa Symbol && st.rhs isa Number)
    gate = STADE.cgen_split_loop_gate(loop.body, loop.var, consts; protect = Set{Symbol}(kernel.sig.args), bounds = (loop.lo, loop.step, loop.hi))
    return gate.reason
end

checks = Ref(0)
failed = String[]
function expect(label, ok)
    checks[] += 1
    ok || push!(failed, label)
    println(ok ? "ok    " : "FAIL  ", label)
end

for (name, src) in RACY
    expect("$name is not one thread per index", gate_reason(src) != :ok)
end
for (name, src) in SAFE
    r = gate_reason(src)
    expect("$name stays one thread per index" * (r == :ok ? "" : " (reason $r)"), r == :ok)
end

# End to end: the generated adjoint keeps the diagonal's outer loop on the host, and runs the halved loop on one device thread.
for (name, marks) in (("diagonal", ("for i = ", "for i = ")), ("halved_name", ("cuda_serial_", "range = 1 ")))
    f = tempname() * ".jl"
    write(f, Dict(RACY)[name])
    code = with_logger(() -> STADE.stade_adjoint(STADE.io_read_corpus_entry(f); keep_push_pop = false).adjoint, NullLogger())
    for ((bk, mk), mark) in zip((("cuda", () -> STADE.stade_gpu(code, STADE.cgen_backend_cuda())), ("jacc", () -> STADE.stade_jacc(code))), marks)
        host = string(Base.remove_linenums!(with_logger(() -> mk(), NullLogger()).host))
        expect("$name adjoint, $bk host has `$mark`", occursin(mark, host))
    end
end

let f = joinpath(@__DIR__, "val-corpus", "ii_digit_alias.jl")
    code = with_logger(() -> STADE.stade_adjoint(STADE.io_read_corpus_entry(f); keep_push_pop = false).adjoint, NullLogger())
    host = string(Base.remove_linenums!(with_logger(() -> STADE.stade_gpu(code, STADE.cgen_backend_cuda()), NullLogger()).host))
    expect("ii_digit_alias runs its forward loops on one device thread or on the host", count("cuda_serial_", host) + count("for i = 1:n", host) >= 2)
end

if !("--no-sabotage" in ARGS)
    # each rule, switched off in a copy of STADE.jl, must make this file fail
    text = read(STADE_PATH, String)
    for (label, old, new) in (
            ("the detector", "cgen_write_shared_proven(body, loopvar, bounds, known_consts)\n    isempty(shared)", "Set{Symbol}()\n    isempty(shared)"),
            ("the atomic-update exemption", "findfirst(x -> x == st.lhs, cgen_flatten_sum(st.rhs)) === nothing || continue", ""),
            ("unknown locals", "(e in bound ? nothing : (0, Dict{Symbol,Int}(e => 1)))", "(0, Dict{Symbol,Int}(e => 1))"),
            ("decided conditions", "c = cgen_shared_cond(st.cond, env, bound)", "c = nothing"),
            ("literal constants", "if v isa Integer && !(k in bound))", "if false)"),
            ("descending loops", "down = b !== nothing", "down = false && b !== nothing"))
        copy_path = tempname() * ".jl"
        @assert count(old, text) == 1 "sabotage anchor `$label` not found once"
        write(copy_path, replace(text, old => new))
        cmd = addenv(`$(Base.julia_cmd()) --startup-file=no $(@__FILE__) --no-sabotage`, "STADE_PATH" => copy_path)
        expect("switching off $label is caught", !success(pipeline(cmd; stdout = devnull, stderr = devnull)))
    end
end

println(checks[], " checks")
if isempty(failed)
    println("all shared-write checks passed")
else
    println(length(failed), " NOT OK: ", join(failed, "; "))
    exit(1)
end
