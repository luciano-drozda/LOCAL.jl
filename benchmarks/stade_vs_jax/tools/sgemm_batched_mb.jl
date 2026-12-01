# Micro-benchmark: the 16 per-position products of a Winograd F(2x2,3x3) layer in Float32 on the GPU.
# For each layer size and each product (forward, gradient of the filters, gradient of the input blocks):
#   one cublasSgemmStridedBatched call for the 16 positions, against 16 separate sgemm calls.
# Shapes are the column-major shapes of the STADE row-major layout (see conv3x3w.jl): forward m=tt n=cout k=cin; dU m=cin n=cout k=tt; dV m=tt n=cin k=cout.
# Also: the call that STADE emits today for a Float32 batched product (cublasDgemmStridedBatched) on Float32 data.
using CUDA
using CUDA.CUBLAS
function med(f, reps)
    f(); CUDA.synchronize()
    ev = Float64[]; wall = Float64[]
    for _ in 1:reps
        t0 = time_ns()
        e = CUDA.@elapsed f()
        CUDA.synchronize()
        push!(wall, (time_ns() - t0) / 1e3)
        push!(ev, e * 1e6)
    end
    sort!(ev); sort!(wall)
    (gpu_us = ev[div(length(ev), 2) + 1], wall_us = wall[div(length(wall), 2) + 1])
end
function bench(m, n, k, ta, tb)
    nb = 16
    A = CUDA.rand(Float32, ta == 'N' ? m : k, ta == 'N' ? k : m, nb)
    B = CUDA.rand(Float32, tb == 'N' ? k : n, tb == 'N' ? n : k, nb)
    C = CUDA.zeros(Float32, m, n, nb)
    fb = () -> CUBLAS.gemm_strided_batched!(ta, tb, 1f0, A, B, 0f0, C)
    fs = () -> for p in 1:nb
        CUBLAS.gemm!(ta, tb, 1f0, view(A, :, :, p), view(B, :, :, p), 0f0, view(C, :, :, p))
    end
    rb = med(fb, 100); rs = med(fs, 100)
    # check: batched against the loop
    C1 = copy(C); fs(); C2 = copy(C); fb(); err = maximum(abs.(Array(C) .- Array(C2))) / max(1f-30, maximum(abs.(Array(C2))))
    flop = 2.0 * m * n * k * nb
    (batched_gpu_us = rb.gpu_us, batched_wall_us = rb.wall_us, loop_gpu_us = rs.gpu_us, loop_wall_us = rs.wall_us, gflops_batched = flop / (rb.gpu_us * 1e3), relerr = err)
end
out = Dict{String,Any}("device" => CUDA.name(CUDA.device()), "cuda" => string(CUDA.runtime_version()), "results" => Any[])
sizes = [("n256_c16", 128 * 128, 16, 16), ("n128_c32", 64 * 64, 32, 32), ("n64_c64", 32 * 32, 64, 64), ("n32_c128", 16 * 16, 128, 128)]
for (nm, tt, cin, cout) in sizes
    for (kind, m, n, k, ta, tb) in (("forward", tt, cout, cin, 'N', 'N'), ("dU", cin, cout, tt, 'T', 'N'), ("dV", tt, cin, cout, 'N', 'T'))
        r = bench(m, n, k, ta, tb)
        push!(out["results"], merge(Dict{String,Any}("size" => nm, "kind" => kind, "m" => m, "n" => n, "k" => k), Dict{String,Any}(string(a) => b for (a, b) in pairs(r))))
    end
end
# what STADE emits for a Float32 batched product today
chk = Dict{String,Any}()
try
    tt, cout, cin, nb = 256, 128, 128, 16
    V = CUDA.rand(Float32, tt, cin, nb); U = CUDA.rand(Float32, cin, cout, nb); M = CUDA.zeros(Float32, tt, cout, nb)
    CUBLAS.cublasDgemmStridedBatched(CUBLAS.handle(), CUBLAS.CUBLAS_OP_N, CUBLAS.CUBLAS_OP_N, tt, cout, cin, 1.0f0, pointer(V, 1), tt, cin * tt, pointer(U, 1), cin, cout * cin, 0.0f0, pointer(M, 1), tt, cout * tt, nb)
    CUDA.synchronize()
    ref = CUDA.zeros(Float32, tt, cout, nb); CUBLAS.gemm_strided_batched!('N', 'N', 1f0, V, U, 0f0, ref)
    chk["outcome"] = "ran"; chk["relerr_vs_sgemm"] = maximum(abs.(Array(M) .- Array(ref))) / maximum(abs.(Array(ref)))
catch e
    chk["outcome"] = "error"; chk["error"] = first(sprint(showerror, e), 400)
end
out["dgemm_batched_on_float32"] = chk
js(x::AbstractString) = "\"" * replace(x, "\\" => "\\\\", "\"" => "\\\"", "\n" => " ") * "\""
js(x::Real) = isfinite(x) ? string(x) : "null"
js(x::Dict) = "{" * join([js(string(k)) * ":" * js(v) for (k, v) in x], ",") * "}"
js(x::AbstractVector) = "[" * join([js(v) for v in x], ",") * "]"
println(js(out))
