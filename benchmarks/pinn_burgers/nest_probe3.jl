# Probe 3: the adjoint of a loss made of the second tangent. Run: julia nest_probe3.jl OUTDIR
# Before the adjoint, the names of the file written by nest_probe2.jl are frozen: every shadow name (X plus d) becomes X_d2
# and every temporary that begins with two underscores gets a new prefix, as nest_probe2.jl did before the second tangent.
include(joinpath(@__DIR__, "..", "..", "src", "STADE.jl"))
out = ARGS[1]
e = STADE.io_read_corpus_entry(joinpath(out, "net_u_nested_loss.jl"))
function symbols!(s::Set{Symbol}, x)
    x isa Symbol && push!(s, x)
    x isa Expr && foreach(a -> symbols!(s, a), x.args)
    return s
end
function rename(x, m::Dict{Symbol,Symbol})
    x isa Symbol && return get(m, x, x)
    x isa Expr && return Expr(x.head, [rename(a, m) for a in x.args]...)
    return x
end
syms = symbols!(Set{Symbol}(), e)
m = Dict{Symbol,Symbol}()
for s in syms
    str = string(s)
    if endswith(str, "d") && length(str) > 1 && Symbol(str[1:end-1]) in syms
        m[s] = Symbol(str[1:end-1] * "_d2")
    end
end
for s in syms
    str = string(s)
    startswith(str, "__") && !haskey(m, s) && (m[s] = Symbol("__t2" * str[3:end]))
end
f = rename(e, m)
f.args[1].args[1] = :net_u_nested_loss_f
write(joinpath(out, "net_u_nested_loss_f.jl"), STADE.io_expr_to_source(f) * "\n")
println("frozen: ", length(m), " names renamed")
