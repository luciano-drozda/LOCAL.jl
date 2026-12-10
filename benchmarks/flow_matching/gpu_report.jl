# Prints the offload decisions of the CUDA code generator for a generated adjoint (or primal) file. Run: julia gpu_report.jl FILE.jl
include(joinpath(@__DIR__, "..", "..", "src", "STADE.jl"))
recs = STADE.stade_gpu_report_file(ARGS[1])
println(length(recs), " decisions")
for r in recs; println(r); end
