# Float64 CPU primal of unet2 on the Float32-rounded inputs of each benchmark size: how many ReLU outputs lie just above zero (candidates for a flip in Float32)?
using Random
include(joinpath(@__DIR__, "..", "..", "tools", "inputs.jl"))
include(bench_kernel_path("unet2"))
relu_outs = [:ea1, :ea2, :eb1, :eb2, :bn1, :bn2, :da1, :da2, :fa1, :fa2]
for sz in ["bench_c16_n256", "bench_c32_n128", "bench_c64_n64", "bench_c128_n32"]
    args = bench_inputs("unet2", sz)
    args = Pair{Symbol,Any}[n => (v isa AbstractArray && eltype(v) <: AbstractFloat ? Float64.(Float32.(v)) : v) for (n, v) in args]
    d = Dict{Symbol,Any}(args)
    nm = Base.method_argnames(first(methods(unet2)))[2:end]
    unet2([d[n] for n in nm]...)
    pos = Float64[]; 
    for o in relu_outs; append!(pos, filter(>(0.0), d[o])); end
    sort!(pos)
    println(sz, ": positive ReLU outputs ", length(pos), ", smallest five ", pos[1:5], ", count below 1e-6: ", count(<(1e-6), pos), ", below 1e-5: ", count(<(1e-5), pos))
end
