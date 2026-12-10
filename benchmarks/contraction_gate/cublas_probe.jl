# cublas_probe.jl: Phase 1 of claude/plan-contraction-gate.md. The job script (one JSON line on stdout) tests the cuBLAS gemm of the adjoint weight gradient
# for narrow shapes, in two child processes: one with the library path of the job, one with every CUDA system path removed from LD_LIBRARY_PATH.
# Shape: C (M x N) += A (M x K) * B (N x K)^T, the call 'N','T' of the generated code (M = number of inputs of a layer, N = width, K = batch).
# Run by a job (payload built by make_probe_job.jl). Each case reports ok or the error text, and the largest relative error against a CPU product of the same data.
const CHILD = raw"""
using CUDA, JSON3, Random, Libdl, LinearAlgebra
Random.seed!(7)
function one(M, N, K)
    A = randn(M, K); B = randn(N, K); C0 = randn(M, N)
    dA = CuArray(A); dB = CuArray(B); dC = CuArray(C0)
    try
        CUDA.CUBLAS.gemm!('N', 'T', 1.0, view(dA, 1:M, :), view(dB, 1:N, :), 1.0, view(dC, 1:M, :))
        CUDA.synchronize()
        ref = C0 .+ A * B'
        err = maximum(abs.(Array(dC) .- ref)) / maximum(abs.(ref))
        return Dict("M" => M, "N" => N, "K" => K, "ok" => err < 1e-10, "rel_err" => err)
    catch e
        return Dict("M" => M, "N" => N, "K" => K, "ok" => false, "error" => first(split(sprint(showerror, e), "\n")))
    end
end
cases = Any[]
for K in (4096, 16384, 65536), M in (16, 17, 18, 32, 64, 128)
    push!(cases, one(M, 128, K))
end
# the same shapes in the order of the forward call: a wide gemm first, as the generated adjoint does
push!(cases, one(128, 128, 65536))
cub = [basename(p) * " <- " * dirname(p) for p in Libdl.dllist() if occursin("cublas", p)]
println(JSON3.write(Dict("cases" => cases, "cublas_libs" => cub, "ld_library_path" => get(ENV, "LD_LIBRARY_PATH", ""), "runtime" => string(CUDA.runtime_version()))))
"""
function run_child(tag, env)
    f = tempname() * ".jl"; write(f, CHILD)
    cmd = setenv(`$(Base.julia_cmd()) --startup-file=no --project=$(Base.active_project()) $f`, env)
    out = IOBuffer(); err = IOBuffer()
    proc = run(pipeline(ignorestatus(cmd); stdout = out, stderr = err))
    lines = filter(l -> startswith(l, "{"), split(String(take!(out)), "\n"))
    return (tag, isempty(lines) ? "null" : String(last(lines)), proc.exitcode, String(take!(err))[max(1, end - 600):end])
end
env0 = Dict{String,String}(ENV)
ld = get(ENV, "LD_LIBRARY_PATH", "")
clean = join(filter(p -> !occursin(r"hpc_sdk|nvidia|cuda"i, p), split(ld, ":")), ":")
env1 = copy(env0); env1["LD_LIBRARY_PATH"] = clean
r0 = run_child("job_path", env0)
r1 = run_child("no_cuda_system_path", env1)
esc(s) = replace(replace(replace(s, "\\" => "\\\\"), "\"" => "\\\""), "\n" => "\\n")
parts = ["\"" * r[1] * "\":{\"exit\":" * string(r[3]) * ",\"result\":" * r[2] * ",\"stderr_tail\":\"" * esc(r[4]) * "\"}" for r in (r0, r1)]
println("{" * join(parts, ",") * "}")
