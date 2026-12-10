# Writes a self-contained GPU parity script for the adjoint (and the HVP) of burgers_pinn.jl. It runs the generated CUDA code against the CPU adjoint.
# Run: julia gen_gpu_parity.jl DIR INT_LO INT_HI    (DIR must hold burgers_pinn.jl; the baseline .gpu.yaml is written there)
include(joinpath(@__DIR__, "..", "..", "src", "STADE.jl"))
using Random
dir = ARGS[1]; lo = parse(Int, ARGS[2]); hi = parse(Int, ARGS[3])
src = joinpath(dir, "burgers_pinn.jl")
for mode in (:adjoint, :hvp)
    Random.seed!(STADE.val_stable_seed("burgers_pinn"))
    r = STADE.stade_validate_cuda_file(src, joinpath(dir, "parity_$(mode).jl"); mode = mode, keep_push_pop = false, fuse_ii_loops = true, int_lo = lo, int_hi = hi, trials = 3)
    println(mode, ": ", r)
end
