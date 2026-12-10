# Probe 1 of the nested tangent route: can stade_tangent read its own output?
include(joinpath(@__DIR__, "..", "..", "src", "STADE.jl"))
out = ARGS[1]
src = joinpath(@__DIR__, "net_u.jl")
STADE.stade_tangent_file(src, joinpath(out, "net_u_d.jl"))
println("T1 written")
try
    STADE.stade_tangent_file(joinpath(out, "net_u_d.jl"), joinpath(out, "net_u_dd.jl"))
    println("T2 written directly from T1")
catch e
    println("T2 direct: ", sprint(showerror, e)[1:min(end, 500)])
end
