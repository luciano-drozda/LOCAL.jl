# Micro-benchmark of the level-1 kernels of the multigrid adjoint that remain slow after the gather rewrite.
# It is the "_script" of a gpu_v100 payload. It prints one JSON line (the last line of the output).
# Part 1: the gather kernel of the script L (reads ub at 5 places, adds into tb) and variants of it.
# Part 2: the fold kernel of the script M (the gather of part 1 with the zero of ub and the update of fb folded in) and variants of it.
# Part 3: two floor kernels. They show what the memory system allows for the same traffic.
using CUDA
using JSON3
CUDA.allowscalar(false)

#@@CORE@@

#@@GENERATED@@

# Number of interior points: a run-time integer, or Val{N} (a constant for the compiler)
@inline nval(n::Integer) = n
@inline nval(::Val{N}) where {N} = N

# Contribution of the five cells around q (memory index, 1-based) in the compact form. s is the sum of the five source values that the
# scatter reaches q from, where the source cell has to be interior. Same rule as the nested tests of the generated kernel.
@inline function gsum(src, ld, n, i, j, q)
    z = zero(eltype(src))
    s = z
    in_i = (i >= 1) & (i <= n); in_j = (j >= 1) & (j <= n)
    @inbounds begin
        if in_i & (j <= n - 1); s += src[q + ld]; end            # contributor above (i, j + 1)
        if (i <= n - 1) & in_j; s += src[q + 1]; end             # contributor (i + 1, j)
        if in_i & in_j; s += src[q]; end                         # the cell itself
        if (i >= 2) & (i <= n + 1) & in_j; s += src[q - 1]; end  # contributor (i - 1, j)
        if in_i & (j >= 2) & (j <= n + 1); s += src[q - ld]; end # contributor (i, j - 1)
    end
    return s
end

# G2: the gather kernel, one thread for each memory element of the range of the generated kernel, compact tests. nv: Int or Val
function k_g2!(tb, ub, nv)
    n = nval(nv); ld = n + 2
    q = 1 + (blockIdx().x - 1) * blockDim().x + threadIdx().x     # q = 2 ... ld * (n + 1) + n + 1
    if q > ld * (n + 1) + n + 1
        return nothing
    end
    u = q - 1; i = mod(u, ld); j = div(u, ld)
    @inbounds tb[q] = tb[q] + 0.2f0 * gsum(ub, ld, n, i, j, q)
    return nothing
end

# G3: the same with a 2D launch: x covers the columns i = 0 ... ld - 1, y covers the rows j = 0 ... ld - 1. No mod and no div.
function k_g3!(tb, ub, nv)
    n = nval(nv); ld = n + 2
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x - 1
    j = blockIdx().y - 1
    if i >= ld
        return nothing
    end
    q = j * ld + i + 1
    @inbounds tb[q] = tb[q] + 0.2f0 * gsum(ub, ld, n, i, j, q)
    return nothing
end

# Fold kernels. F2: 1D, compact tests. The own cell of ub, if interior, goes to fb and is set to zero, then the gathered sum of tb is added.
function k_f2!(fb, hh, ub, tb, nv)
    n = nval(nv); ld = n + 2
    q = 1 + (blockIdx().x - 1) * blockDim().x + threadIdx().x
    if q > ld * (n + 1) + n + 1
        return nothing
    end
    u = q - 1; i = mod(u, ld); j = div(u, ld)
    @inbounds begin
        interior = (i >= 1) & (i <= n) & (j >= 1) & (j <= n)
        old = ub[q]
        if interior
            fb[q] = fb[q] + hh * (0.2f0 * old)
            old = zero(old)
        end
        ub[q] = old + 0.2f0 * gsum(tb, ld, n, i, j, q)
    end
    return nothing
end

function k_f3!(fb, hh, ub, tb, nv)
    n = nval(nv); ld = n + 2
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x - 1
    j = blockIdx().y - 1
    if i >= ld
        return nothing
    end
    q = j * ld + i + 1
    @inbounds begin
        interior = (i >= 1) & (i <= n) & (j >= 1) & (j <= n)
        old = ub[q]
        if interior
            fb[q] = fb[q] + hh * (0.2f0 * old)
            old = zero(old)
        end
        ub[q] = old + 0.2f0 * gsum(tb, ld, n, i, j, q)
    end
    return nothing
end

# R3: the residual kernel of the script L (zero of the interior of ub, own term into fb) as a 2D launch over the interior, plain add.
# One thread owns the cell, so no atomic add is needed.
function k_r3!(fb, hh, ub, nv)
    n = nval(nv); ld = n + 2
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    j = blockIdx().y
    if i > n
        return nothing
    end
    p = j * ld + i + 1
    @inbounds begin
        old = ub[p]
        ub[p] = zero(old)
        fb[p] = fb[p] + hh * (0.2f0 * old)
    end
    return nothing
end

# ---- probes of the residual kernel (timing only, except pf which has the function of the residual kernel) ----
# 2D launch over the interior; the arguments differ in what the thread reads and writes.
macro pinterior(body)   # defines i, j, p for the interior cell of the thread; the body uses them
    esc(quote
        n = nval(nv); ld = n + 2
        i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
        j = blockIdx().y
        if i > n
            return nothing
        end
        p = j * ld + i + 1
        $body
        return nothing
    end)
end
k_pa!(fb, hh, ub, nv) = @pinterior(@inbounds fb[p] = fb[p] + hh * (0.2f0 * ub[p]))            # reads ub, read-modify-write of fb
k_pb!(fb, hh, ub, nv) = @pinterior(@inbounds ub[p] = 0.0f0 * ub[p])                           # read-modify-write of ub
k_pc!(fb, hh, ub, nv) = @pinterior(@inbounds ub[p] = 0.0f0)                                   # write of ub only
k_ph!(tb, ub, nv) = @pinterior(@inbounds tb[p] = tb[p] + ub[p])                               # the traffic of the gather, interior threads only
# the residual kernel with rows of n + 1 elements (aligned for n = 2047) instead of ld = n + 2
function k_pe!(fb, hh, ub, nv)
    n = nval(nv)
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    j = blockIdx().y
    if i > n
        return nothing
    end
    p = j * (n + 1) + i
    @inbounds begin
        old = ub[p]; ub[p] = zero(old); fb[p] = fb[p] + hh * (0.2f0 * old)
    end
    return nothing
end
# the residual kernel as a 1D launch over all ld * ld cells with the interior test (same function as the generated kernel)
function k_pf!(fb, hh, ub, nv)
    n = nval(nv); ld = n + 2
    q = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    if q > ld * ld
        return nothing
    end
    u = q - 1; i = mod(u, ld); j = div(u, ld)
    if (i >= 1) & (i <= n) & (j >= 1) & (j <= n)
        @inbounds begin
            old = ub[q]; ub[q] = zero(old); fb[q] = fb[q] + hh * (0.2f0 * old)
        end
    end
    return nothing
end

# more probes of the residual kernel (timing only)
const PADFB = Ref{Any}(nothing)     # an array of N + 16384 elements, so that fb can be read at an offset
function k_pg!(fb, hh, ub, nv, ::Val{K}) where {K}    # the residual kernel with fb at an offset of K elements
    n = nval(nv); ld = n + 2
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    j = blockIdx().y
    if i > n
        return nothing
    end
    p = j * ld + i + 1
    @inbounds begin
        old = ub[p]; ub[p] = zero(old); fb[p + K] = fb[p + K] + hh * (0.2f0 * old)
    end
    return nothing
end
k_pi!(fb, hh, ub, nv) = @pinterior(@inbounds begin; old = ub[p]; f0 = fb[p]; ub[p] = zero(old); fb[p] = f0 + hh * (0.2f0 * old); end)   # both loads before the stores
k_pj!(fb, hh, ub, nv) = @pinterior(@inbounds begin; old = ub[p]; ub[p] = zero(old); fb[p] = hh * (0.2f0 * old); end)                       # fb written, not read
k_pk!(fb, hh, ub, tb, nv) = @pinterior(@inbounds begin; old = ub[p]; tb[p] = zero(old); fb[p] = fb[p] + hh * (0.2f0 * old); end)           # the zero goes to a third array

# what is written to ub in the residual kernel: Val(0) zero, Val(1) one, Val(2) the value just read, Val(3) half of it, Val(4) zero but after the update of fb
@inline wval(::Val{0}, old) = zero(old)
@inline wval(::Val{1}, old) = one(old)
@inline wval(::Val{2}, old) = old
@inline wval(::Val{3}, old) = 0.5f0 * old
function k_pm!(fb, hh, ub, nv, ::Val{M}) where {M}
    n = nval(nv); ld = n + 2
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    j = blockIdx().y
    if i > n
        return nothing
    end
    p = j * ld + i + 1
    @inbounds begin
        old = ub[p]
        if M == 4
            fb[p] = fb[p] + hh * (0.2f0 * old)
            ub[p] = zero(old)
        else
            ub[p] = wval(Val(M), old)
            fb[p] = fb[p] + hh * (0.2f0 * old)
        end
    end
    return nothing
end

# Floor kernels. R2 reads two arrays and writes one over the cells of the array, 1D launch (the traffic of the gather: tb read, ub read, tb written).
function k_r2!(tb, ub, nv)
    n = nval(nv); ld = n + 2
    q = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    if q > ld * ld
        return nothing
    end
    @inbounds tb[q] = tb[q] + ub[q]
    return nothing
end
# R5: the five-point sum without any test, 2D launch, interior threads only. The result is wrong at the frame. Time only.
function k_r5!(tb, ub, nv)
    n = nval(nv); ld = n + 2
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    j = blockIdx().y
    if i > n
        return nothing
    end
    q = j * ld + i + 1
    @inbounds tb[q] = tb[q] + 0.2f0 * (ub[q] + ub[q - 1] + ub[q + 1] + ub[q - ld] + ub[q + ld])
    return nothing
end

# ---- launch helpers ----
ng(n) = (n + 2) * (n + 1) + n                   # threads of the generated gather kernel: memory elements 2 ... ld * (n + 1) + n + 1
cb(a, T) = max(1, cld(a, T))
# 1D launch: macro l1(T, nthreads, call). 2D launch: l2(T, nx, ny, call), x covers nx columns, y covers ny rows.
# (macros, so that the launch is written out in each variant; the CPU stand-in does not accept a splatted argument list)
macro l1(T, nthreads, call)
    esc(:(@cuda threads = $T blocks = cb($nthreads, $T) $call))
end
macro l2(T, nx, ny, call)
    esc(:(@cuda threads = $T blocks = (cb($nx, $T), $ny) $call))
end

# ---- the variants. Each one is a function (fb, tb, ub, hh, n) -> launch. part "g": result in tb. part "f": result in ub and fb. ----
const FORMS = Any[]
add!(name, part, kind, f) = push!(FORMS, (name = name, part = part, kind = kind, f = f))
#@@VARIANTS@@
for T in (128, 256, 512)
    add!("g2_compact_1d_T$T", "g", "hand_runtime", (fb, tb, ub, hh, n) -> @l1(T, ng(n), k_g2!(tb, ub, n)))
    add!("g2c_compact_1d_const_T$T", "g", "hand_const", (fb, tb, ub, hh, n) -> @l1(T, ng(n), k_g2!(tb, ub, Val(n))))
    add!("g3_compact_2d_T$T", "g", "hand_runtime", (fb, tb, ub, hh, n) -> @l2(T, n + 2, n + 2, k_g3!(tb, ub, n)))
    add!("g3c_compact_2d_const_T$T", "g", "hand_const", (fb, tb, ub, hh, n) -> @l2(T, n + 2, n + 2, k_g3!(tb, ub, Val(n))))
    add!("f2_compact_1d_T$T", "f", "hand_runtime", (fb, tb, ub, hh, n) -> @l1(T, ng(n), k_f2!(fb, hh, ub, tb, n)))
    add!("f2c_compact_1d_const_T$T", "f", "hand_const", (fb, tb, ub, hh, n) -> @l1(T, ng(n), k_f2!(fb, hh, ub, tb, Val(n))))
    add!("f3_compact_2d_T$T", "f", "hand_runtime", (fb, tb, ub, hh, n) -> @l2(T, n + 2, n + 2, k_f3!(fb, hh, ub, tb, n)))
    add!("f3c_compact_2d_const_T$T", "f", "hand_const", (fb, tb, ub, hh, n) -> @l2(T, n + 2, n + 2, k_f3!(fb, hh, ub, tb, Val(n))))
end
add!("r3_plain_2d_T256", "r", "hand_runtime", (fb, tb, ub, hh, n) -> @l2(256, n, n, k_r3!(fb, hh, ub, n)))
add!("r3_plain_2d_T128", "r", "hand_runtime", (fb, tb, ub, hh, n) -> @l2(128, n, n, k_r3!(fb, hh, ub, n)))
add!("r3c_plain_2d_const_T256", "r", "hand_const", (fb, tb, ub, hh, n) -> @l2(256, n, n, k_r3!(fb, hh, ub, Val(n))))
add!("pa_read_ub_rmw_fb_T256", "probe", "probe", (fb, tb, ub, hh, n) -> @l2(256, n, n, k_pa!(fb, hh, ub, n)))
add!("pb_rmw_ub_T256", "probe", "probe", (fb, tb, ub, hh, n) -> @l2(256, n, n, k_pb!(fb, hh, ub, n)))
add!("pc_write_ub_T256", "probe", "probe", (fb, tb, ub, hh, n) -> @l2(256, n, n, k_pc!(fb, hh, ub, n)))
add!("ph_gather_traffic_interior_T256", "probe", "probe", (fb, tb, ub, hh, n) -> @l2(256, n, n, k_ph!(tb, ub, n)))
add!("pe_residual_rows_n_plus_1_T256", "probe", "probe", (fb, tb, ub, hh, n) -> @l2(256, n, n, k_pe!(fb, hh, ub, n)))
add!("pf_residual_1d_all_cells_T256", "r", "hand_runtime", (fb, tb, ub, hh, n) -> @l1(256, (n + 2) * (n + 2), k_pf!(fb, hh, ub, n)))
for K in (0, 32, 256, 1024, 4096, 16384)
    add!("pg_fb_offset_$(K)_T256", "probe", "probe", (fb, tb, ub, hh, n) -> @l2(256, n, n, k_pg!(PADFB[], hh, ub, n, Val(K))))
end
add!("pi_loads_first_T256", "probe", "probe", (fb, tb, ub, hh, n) -> @l2(256, n, n, k_pi!(fb, hh, ub, n)))
add!("pj_fb_write_only_T256", "probe", "probe", (fb, tb, ub, hh, n) -> @l2(256, n, n, k_pj!(fb, hh, ub, n)))
add!("pk_zero_to_third_array_T256", "probe", "probe", (fb, tb, ub, hh, n) -> @l2(256, n, n, k_pk!(fb, hh, ub, tb, n)))
for M in (0, 1, 2, 3, 4)
    add!("pm_write_mode_$(M)_T256", "probe", "probe", (fb, tb, ub, hh, n) -> @l2(256, n, n, k_pm!(fb, hh, ub, n, Val(M))))
end
# floors (not exact): same traffic as the gather, without the tests
for T in (128, 256)
    add!("r2_floor_two_in_one_out_T$T", "floor", "floor", (fb, tb, ub, hh, n) -> @l1(T, (n + 2) * (n + 2), k_r2!(tb, ub, n)))
    add!("r5_floor_5point_2d_T$T", "floor", "floor", (fb, tb, ub, hh, n) -> @l2(T, n, n, k_r5!(tb, ub, n)))
end

# the variants whose kernels hold constants for one n are added for that n
function forms_for(n)
    fl = copy(FORMS)
    add2!(name, part, kind, f) = push!(fl, (name = name, part = part, kind = kind, f = f))
#@@CONSTVARIANTS@@
    return fl
end
# the oracle of the fold part: the generated fold kernel of the script M, 256 threads
run_fold_oracle!(fb, tb, ub, hh, n) = @l1(256, ng(n), k_f0!(fb, hh, n + 2, n, 0, tb, ub))
run_scat_oracle!(fb, tb, ub, hh, n) = @l1(256, n * n, k_s0!(fb, hh, n + 2, n, 0, tb, ub))
run_res_oracle!(fb, tb, ub, hh, n) = @l1(256, n * n, k_r0!(fb, hh, n + 2, n, 0, ub))

function stats(ts)
    s = sort(ts); m = length(s)
    return Dict("median_us" => 1e6 * s[(m + 1) ÷ 2], "min_us" => 1e6 * s[1], "q1_us" => 1e6 * s[max(1, m ÷ 4)], "q3_us" => 1e6 * s[min(m, (3 * m) ÷ 4 + 1)], "max_us" => 1e6 * s[end], "n" => m)
end

res = Dict{String,Any}("device" => CUDA.name(CUDA.device()), "cuda_jl" => (try string(pkgversion(CUDA)) catch; "unknown" end), "julia" => string(VERSION),
                       "driver" => string(CUDA.driver_version()), "runtime" => string(CUDA.runtime_version()), "sizes" => Any[])
const NCHAIN = parse(Int, get(ENV, "GM_CHAIN", "20"))
for n in parse.(Int, split(get(ENV, "GM_SIZES", "511,1023,2047"), ","))
    ld = n + 2; N = ld * ld; hh = Float32(1 / ((n + 1)^2))
    ent = Dict{String,Any}("n" => n, "ld" => ld, "cells" => N, "forms" => Dict{String,Any}())
    fb0 = rand(Float32, N); tb0 = rand(Float32, N); ub0 = rand(Float32, N)      # the frame cells hold values too
    dfb0, dtb0, dub0 = CuArray(fb0), CuArray(tb0), CuArray(ub0)
    dfb, dtb, dub = similar(dfb0), similar(dtb0), similar(dub0)
    PADFB[] = CuArray(rand(Float32, N + 16384))
    reset!() = (copyto!(dfb, dfb0); copyto!(dtb, dtb0); copyto!(dub, dub0); CUDA.synchronize())
    # Float64 reference of the gather part (tb += scatter of ub), from core.jl
    rfb = Float64.(fb0); rtb = Float64.(tb0); rub = Float64.(ub0)
    ref_scatter!(rfb, rtb, rub, Float64(hh), ld, n)
    # oracle of the fold part: the generated fold kernel of the script M, one call
    reset!(); run_fold_oracle!(dfb, dtb, dub, hh, n); CUDA.synchronize()
    ofb, oub = Array(dfb), Array(dub)
    reset!(); run_res_oracle!(dfb, dtb, dub, hh, n); CUDA.synchronize()
    rofb, roub = Array(dfb), Array(dub)
    reset!(); run_scat_oracle!(dfb, dtb, dub, hh, n); CUDA.synchronize()
    sofb, sotb, soub = Array(dfb), Array(dtb), Array(dub)
    for fm in forms_for(n)
        f = Dict{String,Any}("part" => fm.part, "kind" => fm.kind)
        reset!(); fm.f(dfb, dtb, dub, hh, n); CUDA.synchronize()
        if fm.part == "g"
            f["relL1_tb_vs_float64"] = relL1(Array(dtb), rtb)
        elseif fm.part == "f"
            f["relL1_ub_vs_oracle"] = relL1(Array(dub), Float64.(oub)); f["relL1_fb_vs_oracle"] = relL1(Array(dfb), Float64.(ofb))
        elseif fm.part == "s"
            f["relL1_ub_vs_oracle"] = relL1(Array(dub), Float64.(soub)); f["relL1_fb_vs_oracle"] = relL1(Array(dfb), Float64.(sofb)); f["relL1_tb_vs_oracle"] = relL1(Array(dtb), Float64.(sotb))
        elseif fm.part == "r"
            f["relL1_ub_vs_oracle"] = relL1(Array(dub), Float64.(roub)); f["relL1_fb_vs_oracle"] = relL1(Array(dfb), Float64.(rofb))
        end
        reps = n >= 1023 ? 100 : 200
        for _ in 1:5; fm.f(dfb, dtb, dub, hh, n); end
        CUDA.synchronize()
        # one launch between two events, the arrays are reset before it (the reset is not timed): cold caches
        ts = Float64[]
        for _ in 1:reps
            reset!()
            push!(ts, CUDA.@elapsed fm.f(dfb, dtb, dub, hh, n))
        end
        f["time_one"] = stats(ts)
        # NCHAIN launches one after the other, no reset: the time of one launch in a loop of calls, as in the solver
        ts = Float64[]
        for _ in 1:30
            tt = CUDA.@elapsed begin
                for _ in 1:NCHAIN
                    fm.f(dfb, dtb, dub, hh, n)
                end
            end
            push!(ts, tt / NCHAIN)
        end
        f["time_chain"] = stats(ts)
        ent["forms"][fm.name] = f
    end
    push!(res["sizes"], ent)
    CUDA.unsafe_free!(dfb0); CUDA.unsafe_free!(dtb0); CUDA.unsafe_free!(dub0); CUDA.unsafe_free!(dfb); CUDA.unsafe_free!(dtb); CUDA.unsafe_free!(dub)
end
println(JSON3.write(res))
