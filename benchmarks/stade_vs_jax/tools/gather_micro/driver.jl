# Micro-benchmark of one kernel of the multigrid adjoint: the generated scatter form and hand-written gather forms.
# It is the "_script" of a gpu_v100 payload. It prints one JSON line (the last line of the output).
using CUDA
using JSON3
CUDA.allowscalar(false)

#@@CORE@@

#@@GENERATED@@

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
