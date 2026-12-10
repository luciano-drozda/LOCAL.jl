# Runs the four STADE oracles (tangent, adjoint, HVP by finite differences, and the exact dot-product identity) on a flow-matching kernel.
# Run: julia validate_stade.jl DIR KEEP_PUSH_POP FUSE_II_LOOPS [INT_LO INT_HI]   (DIR holds a copy of the kernel; env KERNEL selects it, default fm_loss; the baseline .yaml is written there)
include(joinpath(@__DIR__, "..", "..", "src", "STADE.jl"))
using Random
dir = ARGS[1]; kpp = parse(Bool, ARGS[2]); fil = parse(Bool, ARGS[3])
lo = length(ARGS) >= 4 ? parse(Int, ARGS[4]) : 3; hi = length(ARGS) >= 5 ? parse(Int, ARGS[5]) : 5
kname = get(ENV, "KERNEL", "fm_loss")
path = joinpath(dir, kname * ".jl")
for f in readdir(dir); endswith(f, ".yaml") && rm(joinpath(dir, f)); end
Random.seed!(STADE.val_stable_seed(kname))
println("flags: keep_push_pop=$kpp fuse_ii_loops=$fil int range $lo:$hi")
for (name, fn) in (("tangent", STADE.stade_validate_tangent_file), ("adjoint", STADE.stade_validate_adjoint_file),
                   ("hvp", STADE.stade_validate_hvp_file), ("dotprod", STADE.stade_validate_dotprod_file))
    t = @elapsed r = try
        name == "dotprod" ? fn(path; trials = 8, keep_push_pop = kpp, fuse_ii_loops = fil, int_lo = lo, int_hi = hi) :
                            fn(path; trials = 8, keep_push_pop = kpp, fuse_ii_loops = fil, int_lo = lo, int_hi = hi)
    catch e
        (status = :error, err = sprint(showerror, e)[1:min(end, 400)])
    end
    println(rpad(name, 8), " ", r, "  (", round(t, digits = 1), " s)")
end
