# Chain micro-benchmark: K steps of the adjoint of the weighted Jacobi sweep of grid 1, as in the solver (X and Y swap their roles).
# It is the "_script" of a gpu_v100 payload. It prints one JSON line (the last line of the output).
using CUDA
using JSON3
CUDA.allowscalar(false)

# Core of the gather micro-benchmark: the cell function of the gather form and the Float64 reference. No CUDA code in this part.
# The kernel is the adjoint of the weighted Jacobi sweep t -> u of grid 1 of mg2d_poisson (generated kernel cuda_kernel_mg2d_poisson_b_67!):
#   for each interior cell p: c = 0.2 * ub[p]; ub[p] = 0; tb[p], tb[p-1], tb[p+1], tb[p-ld], tb[p+ld] += c; fb[p] += hh * c
# Cell (i, j), 0 <= i, j <= n + 1, is at index q = j * ld + i + 1 with ld = n + 2. The cells with 1 <= i, j <= n are the interior.

# Reference in Float64: the scatter, in order. ub is read before it is set to 0, and no other cell reads it.
function ref_scatter!(fb, tb, ub, hh, ld, n)
    for j in 1:n, i in 1:n
        p = j * ld + i + 1
        c = 0.2 * ub[p]
        ub[p] = 0.0
        tb[p] += c; tb[p - 1] += c; tb[p + 1] += c; tb[p - ld] += c; tb[p + ld] += c
        fb[p] += hh * c
    end
    return nothing
end

# Gather form for one cell q (frame cells included): the sum of the old ub of the interior cells whose scatter reaches q, and the own value.
# The frame cells of ub hold values too, so the interior test of every contributor is needed.
@inline function gcell(ub, ld, n, q)
    z = zero(eltype(ub))
    i = mod(q - 1, ld); j = div(q - 1, ld)
    in_i = (i >= 1) & (i <= n); in_j = (j >= 1) & (j <= n)
    s = z; own = z
    if in_i & in_j
        own = ub[q]; s += own
    end
    if (i >= 2) & (i <= n + 1) & in_j; s += ub[q - 1]; end
    if (i <= n - 1) & in_j; s += ub[q + 1]; end
    if (j >= 2) & (j <= n + 1) & in_i; s += ub[q - ld]; end
    if (j <= n - 1) & in_i; s += ub[q + ld]; end
    return s, own
end

# The update of one cell in the gather form. ub is not changed here: another cell may still read it.
@inline function gupdate!(fb, tb, ub, hh, ld, n, q)
    s, own = gcell(ub, ld, n, q)
    c = oftype(hh, 0.2)
    tb[q] += c * s
    fb[q] += hh * (c * own)
    return nothing
end

# Zero of the interior of ub (the cell q is interior)
@inline function gzero!(ub, ld, n, q)
    i = mod(q - 1, ld); j = div(q - 1, ld)
    if (i >= 1) & (i <= n) & (j >= 1) & (j <= n)
        ub[q] = zero(eltype(ub))
    end
    return nothing
end

# CPU version of the gather form (for the test of the logic)
function cpu_gather!(fb, tb, ub, hh, ld, n)
    for q in 1:ld * ld; gupdate!(fb, tb, ub, hh, ld, n, q); end
    for q in 1:ld * ld; gzero!(ub, ld, n, q); end
    return nothing
end

# Relative L1 error and largest absolute error (divided by the largest absolute reference value)
relL1(a, ref) = sum(abs.(Float64.(a) .- ref)) / max(sum(abs.(ref)), 1e-300)
relmax(a, ref) = maximum(abs.(Float64.(a) .- ref)) / max(maximum(abs.(ref)), 1e-300)

# ---- chain form (the sweeps run one after the other, X and Y swap their roles) ----
# In the generated code the step A (kernel b_67) adds into Y and zeroes the interior of X. The next step B (kernel b_68) adds into X and zeroes the interior of Y.
# In the gather form the zero is fused into the next kernel that writes the array: out[q] = (interior ? 0 : out[q]) + 0.2 * S(in)[q].
# This needs the interior of `out` to be zero at the start of the chain, as it is in the solver.
@inline function gfused!(fb, out, inn, hh, ld, n, q)
    s, own = gcell(inn, ld, n, q)
    c = oftype(hh, 0.2)
    i = mod(q - 1, ld); j = div(q - 1, ld)
    base = ((i >= 1) & (i <= n) & (j >= 1) & (j <= n)) ? zero(eltype(out)) : out[q]
    out[q] = base + c * s
    fb[q] += hh * (c * own)
    return nothing
end

# Float64 reference of a chain of K steps (A, B, A, B, ...): the scatter form, in order
function ref_chain!(fb, X, Y, hh, ld, n, K)
    for k in 1:K
        if isodd(k); ref_scatter!(fb, Y, X, hh, ld, n); else ref_scatter!(fb, X, Y, hh, ld, n); end
    end
    return nothing
end

# CPU chain in the fused gather form (test of the logic)
function cpu_chain_fused!(fb, X, Y, hh, ld, n, K)
    for k in 1:K
        out, inn = isodd(k) ? (Y, X) : (X, Y)
        # one step reads `inn` and `out` (frame only) and writes `out`; the cells do not read `out` of other cells, so the order does not matter
        for q in 1:ld * ld; gfused!(fb, out, inn, hh, ld, n, q); end
    end
    return nothing
end


# ---- generated kernel (copy of cuda_kernel_mg2d_poisson_b_67! of the script T), and the same with plain adds ----
function k_atomic!(fb, hh1, ld1, n1, o1, tb, ub)
    @inbounds begin
            __tid = ((blockIdx()).x - 1) * (blockDim()).x + (threadIdx()).x
            if __tid > div(1 - n1 * n1, -1) + 1
                return nothing
            end
            idx = n1 * n1 + (__tid - 1) * -1
            __icse_86 = idx - 1
            i = mod(__icse_86, n1) + 1
            j = div(__icse_86, n1) + 1
            p = o1 + j * ld1 + i + 1
            __oldb_0 = ub[p]
            ub[p] = 0.0f0
            __cse_87 = 0.2f0__oldb_0
            CUDA.@atomic tb[p] += __cse_87
            CUDA.@atomic tb[p - 1] += __cse_87
            CUDA.@atomic tb[p + 1] += __cse_87
            CUDA.@atomic tb[p - ld1] += __cse_87
            CUDA.@atomic tb[p + ld1] += __cse_87
            CUDA.@atomic fb[p] += hh1 * __cse_87
            return nothing
        end
end

function k_plain!(fb, hh1, ld1, n1, o1, tb, ub)
    @inbounds begin
            __tid = ((blockIdx()).x - 1) * (blockDim()).x + (threadIdx()).x
            if __tid > div(1 - n1 * n1, -1) + 1
                return nothing
            end
            idx = n1 * n1 + (__tid - 1) * -1
            __icse_86 = idx - 1
            i = mod(__icse_86, n1) + 1
            j = div(__icse_86, n1) + 1
            p = o1 + j * ld1 + i + 1
            __oldb_0 = ub[p]
            ub[p] = 0.0f0
            __cse_87 = 0.2f0__oldb_0
            tb[p] += __cse_87
            tb[p - 1] += __cse_87
            tb[p + 1] += __cse_87
            tb[p - ld1] += __cse_87
            tb[p + ld1] += __cse_87
            fb[p] += hh1 * __cse_87
            return nothing
        end
end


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
