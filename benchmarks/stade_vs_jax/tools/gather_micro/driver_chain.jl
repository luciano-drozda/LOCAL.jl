# Chain micro-benchmark: K steps of the adjoint of the weighted Jacobi sweep of grid 1, as in the solver (X and Y swap their roles).
# It is the "_script" of a gpu_v100 payload. It prints one JSON line (the last line of the output).
using CUDA
using JSON3
CUDA.allowscalar(false)

#@@CORE@@

#@@GENERATED@@

function k_gather!(fb, tb, ub, hh, ld, n)
    q = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    if q > ld * ld
        return nothing
    end
    @inbounds gupdate!(fb, tb, ub, hh, ld, n, q)
    return nothing
end
function k_zero!(ub, ld, n)
    q = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    if q > ld * ld
        return nothing
    end
    @inbounds gzero!(ub, ld, n, q)
    return nothing
end
function k_fused!(fb, out, inn, hh, ld, n)
    q = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    if q > ld * ld
        return nothing
    end
    @inbounds gfused!(fb, out, inn, hh, ld, n, q)
    return nothing
end

const NTHREAD = 256
# step A: reads X, adds into Y, zeroes the interior of X. Step B: the same with X and Y exchanged. `out` is the array that is added into, `inn` the one that is read.
step_atomic!(fb, out, inn, hh, ld, n) = @cuda threads = NTHREAD blocks = max(1, cld(n * n, NTHREAD)) k_atomic!(fb, hh, ld, n, 0, out, inn)
step_plain!(fb, out, inn, hh, ld, n) = @cuda threads = NTHREAD blocks = max(1, cld(n * n, NTHREAD)) k_plain!(fb, hh, ld, n, 0, out, inn)
function step_gather_zero!(fb, out, inn, hh, ld, n)
    @cuda threads = NTHREAD blocks = cld(ld * ld, NTHREAD) k_gather!(fb, out, inn, hh, ld, n)
    @cuda threads = NTHREAD blocks = cld(ld * ld, NTHREAD) k_zero!(inn, ld, n)
end
step_fused!(fb, out, inn, hh, ld, n) = @cuda threads = NTHREAD blocks = cld(ld * ld, NTHREAD) k_fused!(fb, out, inn, hh, ld, n)

const FORMS = [("atomic_scatter", step_atomic!, false), ("plain_scatter", step_plain!, false),
               ("gather_zero", step_gather_zero!, false), ("gather_fused", step_fused!, true)]

function chain!(step!, fb, X, Y, hh, ld, n, K)
    for k in 1:K
        if isodd(k); step!(fb, Y, X, hh, ld, n); else; step!(fb, X, Y, hh, ld, n); end
    end
end

function stats(ts)
    s = sort(ts); m = length(s)
    return Dict("median_us" => 1e6 * s[(m + 1) ÷ 2], "min_us" => 1e6 * s[1], "q1_us" => 1e6 * s[max(1, m ÷ 4)], "q3_us" => 1e6 * s[min(m, (3 * m) ÷ 4 + 1)], "max_us" => 1e6 * s[end], "n" => m)
end

K = haskey(ENV, "GM_K") ? parse(Int, ENV["GM_K"]) : 30
res = Dict{String,Any}("device" => CUDA.name(CUDA.device()), "cuda_jl" => (try string(pkgversion(CUDA)) catch; "unknown" end), "julia" => string(VERSION),
                       "driver" => string(CUDA.driver_version()), "runtime" => string(CUDA.runtime_version()), "K" => K, "sizes" => Any[])
for n in parse.(Int, split(get(ENV, "GM_SIZES", "511,1023,2047"), ","))
    ld = n + 2; N = ld * ld; hh = Float32(1 / ((n + 1)^2))
    ent = Dict{String,Any}("n" => n, "ld" => ld, "cells" => N, "forms" => Dict{String,Any}())
    fb0 = rand(Float32, N); X0 = rand(Float32, N); Y0 = rand(Float32, N)
    for j in 1:n, i in 1:n; Y0[j * ld + i + 1] = 0.0f0; end        # the interior of Y is zero at the start, as in the solver
    dfb0, dX0, dY0 = CuArray(fb0), CuArray(X0), CuArray(Y0)
    dfb, dX, dY = similar(dfb0), similar(dX0), similar(dY0)
    reset!() = (copyto!(dfb, dfb0); copyto!(dX, dX0); copyto!(dY, dY0); CUDA.synchronize())
    rfb = Float64.(fb0); rX = Float64.(X0); rY = Float64.(Y0)
    ref_chain!(rfb, rX, rY, Float64(hh), ld, n, K)
    for (name, step!, fused) in FORMS
        f = Dict{String,Any}()
        reset!(); chain!(step!, dfb, dX, dY, hh, ld, n, K); CUDA.synchronize()
        if fused   # the array read by the last step still holds its interior: zero it for the comparison
            last_in = isodd(K) ? dX : dY
            @cuda threads = NTHREAD blocks = cld(ld * ld, NTHREAD) k_zero!(last_in, ld, n); CUDA.synchronize()
        end
        f["relL1_fb"] = relL1(Array(dfb), rfb); f["relL1_X"] = relL1(Array(dX), rX); f["relL1_Y"] = relL1(Array(dY), rY)
        f["relmax_fb"] = relmax(Array(dfb), rfb); f["relmax_X"] = relmax(Array(dX), rX); f["relmax_Y"] = relmax(Array(dY), rY)
        nrep = n >= 1023 ? 40 : 100
        for _ in 1:3; reset!(); chain!(step!, dfb, dX, dY, hh, ld, n, K); end
        ts = Float64[]
        for _ in 1:nrep
            reset!()
            push!(ts, CUDA.@elapsed chain!(step!, dfb, dX, dY, hh, ld, n, K))
        end
        st = stats(ts); f["chain_time"] = st; f["per_step_median_us"] = st["median_us"] / K; f["per_step_min_us"] = st["min_us"] / K
        ent["forms"][name] = f
    end
    push!(res["sizes"], ent)
    CUDA.unsafe_free!(dfb0); CUDA.unsafe_free!(dX0); CUDA.unsafe_free!(dY0); CUDA.unsafe_free!(dfb); CUDA.unsafe_free!(dX); CUDA.unsafe_free!(dY)
end
println(JSON3.write(res))
