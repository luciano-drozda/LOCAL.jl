# Micro-benchmark of one kernel of the multigrid adjoint: the generated scatter form and hand-written gather forms.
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


# ---- gather kernels (threads over all (n+2)^2 cells, frame included) ----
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

const NTHREAD = 256

# the forms; each one takes the three device arrays and the sizes
function run_atomic!(fb, tb, ub, hh, ld, n)
    @cuda threads = NTHREAD blocks = max(1, cld(n * n, NTHREAD)) k_atomic!(fb, hh, ld, n, 0, tb, ub)
end
function run_plain!(fb, tb, ub, hh, ld, n)
    @cuda threads = NTHREAD blocks = max(1, cld(n * n, NTHREAD)) k_plain!(fb, hh, ld, n, 0, tb, ub)
end
function run_gather!(fb, tb, ub, hh, ld, n)           # gather only: ub keeps its old values
    @cuda threads = NTHREAD blocks = cld(ld * ld, NTHREAD) k_gather!(fb, tb, ub, hh, ld, n)
end
function run_gather_zero!(fb, tb, ub, hh, ld, n)      # gather and then the zero of the interior of ub
    @cuda threads = NTHREAD blocks = cld(ld * ld, NTHREAD) k_gather!(fb, tb, ub, hh, ld, n)
    @cuda threads = NTHREAD blocks = cld(ld * ld, NTHREAD) k_zero!(ub, ld, n)
end
function run_gather32!(fb, tb, ub, hh, ld, n)         # the same as run_gather! with Int32 index arithmetic
    @cuda threads = NTHREAD blocks = cld(ld * ld, NTHREAD) k_gather!(fb, tb, ub, hh, Int32(ld), Int32(n))
end
function run_gather32_zero!(fb, tb, ub, hh, ld, n)
    @cuda threads = NTHREAD blocks = cld(ld * ld, NTHREAD) k_gather!(fb, tb, ub, hh, Int32(ld), Int32(n))
    @cuda threads = NTHREAD blocks = cld(ld * ld, NTHREAD) k_zero!(ub, Int32(ld), Int32(n))
end

const FORMS = [("atomic_scatter", run_atomic!, true), ("plain_scatter", run_plain!, true),
               ("gather", run_gather!, false), ("gather_zero", run_gather_zero!, true),
               ("gather32", run_gather32!, false), ("gather32_zero", run_gather32_zero!, true)]

function stats(ts)
    s = sort(ts); m = length(s)
    return Dict("median_us" => 1e6 * s[(m + 1) ÷ 2], "min_us" => 1e6 * s[1], "q1_us" => 1e6 * s[max(1, m ÷ 4)], "q3_us" => 1e6 * s[min(m, (3 * m) ÷ 4 + 1)], "max_us" => 1e6 * s[end], "n" => m)
end

res = Dict{String,Any}("device" => CUDA.name(CUDA.device()), "cuda_jl" => (try string(pkgversion(CUDA)) catch; "unknown" end), "julia" => string(VERSION),
                       "driver" => string(CUDA.driver_version()), "runtime" => string(CUDA.runtime_version()), "sizes" => Any[])
for n in parse.(Int, split(get(ENV, "GM_SIZES", "255,511,1023,2047"), ","))
    ld = n + 2; N = ld * ld; hh = Float32(1 / ((n + 1)^2))
    ent = Dict{String,Any}("n" => n, "ld" => ld, "cells" => N, "forms" => Dict{String,Any}())
    # inputs: random, frame cells of ub non-zero as well
    fb0 = rand(Float32, N); tb0 = rand(Float32, N); ub0 = rand(Float32, N)
    dfb0, dtb0, dub0 = CuArray(fb0), CuArray(tb0), CuArray(ub0)
    dfb, dtb, dub = similar(dfb0), similar(dtb0), similar(dub0)
    reset!() = (copyto!(dfb, dfb0); copyto!(dtb, dtb0); copyto!(dub, dub0); CUDA.synchronize())
    # Float64 reference on the CPU (the same Float32 inputs, converted)
    rfb = Float64.(fb0); rtb = Float64.(tb0); rub = Float64.(ub0)
    ref_scatter!(rfb, rtb, rub, Float64(hh), ld, n)
    for (name, run!, zeroes_ub) in FORMS
        f = Dict{String,Any}("zeroes_ub" => zeroes_ub)
        # error against the reference (one call)
        reset!(); run!(dfb, dtb, dub, hh, ld, n); CUDA.synchronize()
        f["relL1_fb"] = relL1(Array(dfb), rfb); f["relL1_tb"] = relL1(Array(dtb), rtb)
        f["relmax_fb"] = relmax(Array(dfb), rfb); f["relmax_tb"] = relmax(Array(dtb), rtb)
        # ub is compared only for the forms that zero it; the others must keep ub as it was
        if zeroes_ub
            f["relL1_ub"] = relL1(Array(dub), rub); f["relmax_ub"] = relmax(Array(dub), rub)
        else
            f["ub_unchanged"] = Array(dub) == ub0
        end
        # time: the arrays are reset before each call (not timed); the time is the one between two events around the launch(es)
        nrep = haskey(ENV, "GM_REPS") ? parse(Int, ENV["GM_REPS"]) : (n >= 1023 ? 200 : 400)
        for _ in 1:5; reset!(); run!(dfb, dtb, dub, hh, ld, n); end
        ts = Float64[]
        for _ in 1:nrep
            reset!()
            push!(ts, CUDA.@elapsed run!(dfb, dtb, dub, hh, ld, n))
        end
        f["time"] = stats(ts)
        ent["forms"][name] = f
    end
    # the same with the plain copy only, to show the cost of the reset that is not timed (a copy of three arrays)
    ts = Float64[]; for _ in 1:50; push!(ts, CUDA.@elapsed(copyto!(dfb, dfb0))); end
    ent["copy_one_array_us"] = 1e6 * sort(ts)[25]
    push!(res["sizes"], ent)
    CUDA.unsafe_free!(dfb0); CUDA.unsafe_free!(dtb0); CUDA.unsafe_free!(dub0); CUDA.unsafe_free!(dfb); CUDA.unsafe_free!(dtb); CUDA.unsafe_free!(dub)
end
println(JSON3.write(res))
