# Generates the adjoint (GPU target flags), then the CUDA text and the offload report. Run: julia gen_and_report.jl OUTDIR
include(joinpath(@__DIR__, "..", "..", "src", "STADE.jl"))
out = ARGS[1]; mkpath(out)
src = joinpath(@__DIR__, "burgers_pinn.jl")
STADE.stade_adjoint_file(src, joinpath(out, "burgers_pinn_b.jl"); keep_push_pop = false, fuse_ii_loops = true)
STADE.stade_tangent_file(src, joinpath(out, "burgers_pinn_d.jl"))
println("adjoint lines: ", countlines(joinpath(out, "burgers_pinn_b.jl")), "  tangent lines: ", countlines(joinpath(out, "burgers_pinn_d.jl")))
STADE.stade_gpu_report_file(joinpath(out, "burgers_pinn_b.jl"))
