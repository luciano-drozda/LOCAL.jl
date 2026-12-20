# make_seed_job.jl: build job PS1 (PS2 is the same job with registers, local memory and a reversed second pass), a V100 micro-benchmark of the seed kernel of a hidden layer of fm_loss (the block-private kernel `fm_loss_b_7_a_p`).
# The kernels are hand copies of the generated kernel. The variants show where the time goes:
#   A: as generated (one shared atomic add per element, tile loop with 5120 blocks)
#   B: A without the shared atomic add (a bound for the atomic cost, the bias gradient is wrong)
#   C: register accumulation: a thread adds into a register and flushes to shared memory when its column changes
#   D: the same loads and stores as A with no activation and no atomic add (a bound for the memory traffic)
#   E: A with no cap on the blocks (one element per thread)
# Each runs for the tanh layer (kind 1) and the SiLU layer (kind 2). The job checks A and C against each other.
# Run: julia make_seed_job.jl OUTDIR [NB NH]
using JSON3
out = ARGS[1]; mkpath(out)
nb = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 65536
nh = length(ARGS) >= 3 ? parse(Int, ARGS[3]) : 128
stade_version = "v" * match(r"^version = \"([^\"]+)\""m, read(joinpath(@__DIR__, "..", "..", "Project.toml"), String)).captures[1]
script = """
module MB
using CUDA
@inline dact(::Val{1}, s, g) = (1.0 - tanh(s) ^ 2) * g
@inline function dact(::Val{2}, s, g)
    sg = 1.0 / (1.0 + exp(-s))
    return sg * (1.0 + s * (1.0 - sg)) * g
end
# variant A (atomic = true) and B (atomic = false)
function kAB!(::Val{K}, ::Val{AT}, b, bb, cfs, hb, ctg, n_h, nb) where {K, AT}
    @inbounds begin
        tid = (blockIdx().x - 1) * blockDim().x + threadIdx().x
        ln = length(bb)
        sh = CuDynamicSharedArray(Float64, ln)
        for q = threadIdx().x:blockDim().x:ln
            sh[q] = 0.0
        end
        sync_threads()
        stride = gridDim().x * blockDim().x
        n = nb * n_h
        while tid <= n
            j = mod(tid - 1, n_h) + 1
            s = b[j] + cfs[tid]
            g = hb[tid]
            hb[tid] = 0.0
            sb = dact(Val(K), s, g)
            ctg[tid] = sb
            if AT
                CUDA.@atomic sh[j] += sb
            end
            tid = tid + stride
        end
        sync_threads()
        for q = threadIdx().x:blockDim().x:ln
            CUDA.@atomic bb[q] += sh[q]
        end
        return nothing
    end
end
# variant C: register accumulation
function kC!(::Val{K}, b, bb, cfs, hb, ctg, n_h, nb) where {K}
    @inbounds begin
        tid = (blockIdx().x - 1) * blockDim().x + threadIdx().x
        ln = length(bb)
        sh = CuDynamicSharedArray(Float64, ln)
        for q = threadIdx().x:blockDim().x:ln
            sh[q] = 0.0
        end
        sync_threads()
        stride = gridDim().x * blockDim().x
        n = nb * n_h
        acc = 0.0
        jc = 0
        while tid <= n
            j = mod(tid - 1, n_h) + 1
            s = b[j] + cfs[tid]
            g = hb[tid]
            hb[tid] = 0.0
            sb = dact(Val(K), s, g)
            ctg[tid] = sb
            if j != jc
                if jc != 0
                    CUDA.@atomic sh[jc] += acc
                end
                jc = j
                acc = 0.0
            end
            acc = acc + sb
            tid = tid + stride
        end
        if jc != 0
            CUDA.@atomic sh[jc] += acc
        end
        sync_threads()
        for q = threadIdx().x:blockDim().x:ln
            CUDA.@atomic bb[q] += sh[q]
        end
        return nothing
    end
end
# variant D: the memory traffic of A and nothing else
function kD!(b, cfs, hb, ctg, n_h, nb)
    @inbounds begin
        tid = (blockIdx().x - 1) * blockDim().x + threadIdx().x
        stride = gridDim().x * blockDim().x
        n = nb * n_h
        while tid <= n
            j = mod(tid - 1, n_h) + 1
            ctg[tid] = (b[j] + cfs[tid]) * hb[tid]
            hb[tid] = 0.0
            tid = tid + stride
        end
        return nothing
    end
end
end
using CUDA, JSON3, Random, Statistics
Random.seed!(3)
nb = $nb; n_h = $nh; n = nb * n_h
b = CuArray(0.3 .* randn(n_h)); cfs = CuArray(randn(n)); hb0 = CuArray(randn(n))
hb = copy(hb0); ctg = CUDA.zeros(Float64, n); bb = CUDA.zeros(Float64, n_h)
res = Dict{String,Any}("device" => CUDA.name(CUDA.device()), "stade_version" => "$stade_version", "nb" => nb, "n_h" => n_h, "elements" => n)
res["cuda_version"] = string(CUDA.runtime_version())
nthr = 256
function launch(name, K, blocks)
    if name == "A"; @cuda threads = nthr blocks = blocks shmem = 8 * n_h MB.kAB!(Val(K), Val(true), b, bb, cfs, hb, ctg, n_h, nb)
    elseif name == "B"; @cuda threads = nthr blocks = blocks shmem = 8 * n_h MB.kAB!(Val(K), Val(false), b, bb, cfs, hb, ctg, n_h, nb)
    elseif name == "C"; @cuda threads = nthr blocks = blocks shmem = 8 * n_h MB.kC!(Val(K), b, bb, cfs, hb, ctg, n_h, nb)
    elseif name == "D"; @cuda threads = nthr blocks = blocks MB.kD!(b, cfs, hb, ctg, n_h, nb)
    end
    return nothing
end
function timeit(name, K, blocks)
    ts = Float64[]
    for r in 1:53
        copyto!(hb, hb0); fill!(bb, 0.0); CUDA.synchronize()
        t = 1000 * CUDA.@elapsed launch(name, K, blocks)
        r > 3 && push!(ts, t)
    end
    return Dict("median_ms" => median(ts), "min_ms" => minimum(ts), "blocks" => blocks)
end
full = cld(n, nthr)
function kinfo(name, K)
    k = if name == "A"; @cuda launch = false MB.kAB!(Val(K), Val(true), b, bb, cfs, hb, ctg, n_h, nb)
        elseif name == "B"; @cuda launch = false MB.kAB!(Val(K), Val(false), b, bb, cfs, hb, ctg, n_h, nb)
        elseif name == "C"; @cuda launch = false MB.kC!(Val(K), b, bb, cfs, hb, ctg, n_h, nb)
        else @cuda launch = false MB.kD!(b, cfs, hb, ctg, n_h, nb) end
    return Dict("registers" => CUDA.registers(k), "local_bytes" => CUDA.memory(k).local, "shared_bytes" => CUDA.memory(k).shared)
end
for K in (1, 2)
    kr = Dict{String,Any}()
    for (name, blocks, label) in (("A", 5120, "A"), ("B", 5120, "B"), ("C", 5120, "C"), ("D", 5120, "D"), ("A", full, "E"))
        try; kr[label] = timeit(name, K, blocks); catch e; kr[label] = Dict("error" => sprint(showerror, e)); end
    end
    # second pass in the reverse order, to see an order effect
    for (name, blocks, label) in (("D", 5120, "D2"), ("C", 5120, "C2"), ("B", 5120, "B2"), ("A", 5120, "A2"))
        try; kr[label] = timeit(name, K, blocks); catch e; kr[label] = Dict("error" => sprint(showerror, e)); end
    end
    for nm in ("A", "B", "C", "D")
        try; kr["info_" * nm] = kinfo(nm, K); catch e; kr["info_" * nm] = Dict("error" => sprint(showerror, e)); end
    end
    # A and C against each other (the same inputs)
    try
        copyto!(hb, hb0); fill!(bb, 0.0); launch("A", K, 5120); CUDA.synchronize(); ba = Array(bb); ga = Array(ctg)
        copyto!(hb, hb0); fill!(bb, 0.0); launch("C", K, 5120); CUDA.synchronize(); bc = Array(bb); gc = Array(ctg)
        kr["check_A_C_bias_relative_difference"] = maximum(abs.(ba .- bc)) / maximum(abs.(ba))
        kr["check_A_C_ctg_max_difference"] = maximum(abs.(ga .- gc))
    catch e; kr["check_error"] = sprint(showerror, e); end
    res["kind_" * string(K)] = kr
end
println(JSON3.write(res))
"""
open(joinpath(out, "PS2.json"), "w") do io; JSON3.write(io, Dict("input" => Dict("_script" => script, "_topology" => "gpu_v100"))); end
println("PS2 ", filesize(joinpath(out, "PS2.json")), " bytes")
