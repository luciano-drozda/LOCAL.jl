# Micro-benchmark of unet2 convolution layers 2, 4, 7 and 9 (V100, float64).
# Variants: the plain STADE kernel, the six STADE twins (forced by a direct launch), im2col + cuBLAS dgemm, and cuDNN if it loads.
using CUDA, Statistics, LinearAlgebra
CUDA.allowscalar(false)
const CB = CUDA.CUBLAS
include(joinpath(KDIR, "kernels.jl"))
include(joinpath(KDIR, "kernels_v1.jl"))

# twin name => (pixels per block, output channels per block, shared memory bytes); threads are 16 x 16
const TW = Dict("n16" => (16, 64, 10496), "n32" => (32, 64, 12544), "m16" => (64, 16, 10496), "m32" => (64, 32, 12544), "t" => (64, 64, 16640), "g32" => (32, 32, 8448))
const EXTRA = Dict("n16" => 2304, "n32" => 4608, "m16" => 9216, "m32" => 9216, "t" => 9216, "g32" => 4608)
const TWN = ["n16", "n32", "m16", "m32", "t", "g32"]

# unfold: U[pix + P * (k - 1)], k = ((ci - 1) * 3 + ky - 1) * 3 + kx, clamped padding; channels [1, ca] come from a (side sa, optional 2x upsampling), the rest from b (side sb)
function unfold_kernel!(U, a, b, P, side, K, ca, sa, upa, sb)
    idx = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    if idx <= P * K
        pix = (idx - 1) % P
        k = (idx - 1) ÷ P
        kx = k % 3
        ky = (k ÷ 3) % 3
        ci = k ÷ 9
        px = pix % side
        py = pix ÷ side
        yy = min(max(py + ky - 1, 0), side - 1)
        xx = min(max(px + kx - 1, 0), side - 1)
        if ci < ca
            ys = upa == 2 ? yy ÷ 2 : yy
            xs = upa == 2 ? xx ÷ 2 : xx
            @inbounds U[idx] = a[(ci * sa + ys) * sa + xs + 1]
        else
            @inbounds U[idx] = b[((ci - ca) * sb + yy) * sb + xx + 1]
        end
    end
    return nothing
end
# unfold with a grid over (pixel, k): the decode of k is uniform in a block, Int32 arithmetic, power-of-two side by shifts
function unfold2_kernel!(U, a, b, P::Int32, sh::Int32, ca::Int32, sa::Int32, upa::Int32, sb::Int32)
    pix = (blockIdx().x - Int32(1)) * Int32(256) + threadIdx().x - Int32(1)
    k = blockIdx().y - Int32(1)
    if pix < P
        kx = k % Int32(3)
        ky = (k ÷ Int32(3)) % Int32(3)
        ci = k ÷ Int32(9)
        px = pix & ((Int32(1) << sh) - Int32(1))
        py = pix >> sh
        side = Int32(1) << sh
        yy = min(max(py + ky - Int32(1), Int32(0)), side - Int32(1))
        xx = min(max(px + kx - Int32(1), Int32(0)), side - Int32(1))
        if ci < ca
            ys = upa == Int32(2) ? yy >> Int32(1) : yy
            xs = upa == Int32(2) ? xx >> Int32(1) : xx
            @inbounds v = a[(ci * sa + ys) * sa + xs + Int32(1)]
        else
            @inbounds v = b[((ci - ca) * sb + yy) * sb + xx + Int32(1)]
        end
        @inbounds U[Int64(k) * Int64(P) + Int64(pix) + 1] = v
    end
    return nothing
end
# epilogue: bias, snapshot store of the pre-activation value, relu
function epi_kernel!(out, S, C, bs, bo, P, MP)
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    if i <= MP
        oc = (i - 1) ÷ P + 1
        @inbounds v = C[i] + bs[bo + oc]
        @inbounds S[i] = v
        @inbounds out[i] = max(v, 0.0)
    end
    return nothing
end

function elapsed_us(f, reps)
    f(); f()
    return CUDA.@elapsed(for _ in 1:reps; f(); end) / reps * 1e6
end

function layer_case(L, c, n)
    c0 = 3; co = 1
    c2 = 2c; c4 = 4c; n2 = n ÷ 2; n4 = n ÷ 4
    wo = Dict{Int,Int}(); bo = Dict{Int,Int}()
    cin = (c0, c, c, c2, c2, c4, c4 + c2, c2, c2 + c, c); cout = (c, c, c2, c2, c4, c4, c2, c2, c, c)
    w = 0; b = 0
    for l in 1:10
        wo[l] = w; bo[l] = b
        w += 9 * cin[l] * cout[l]; b += cout[l]
    end
    wts = CUDA.rand(Float64, w + c * co) .- 0.5
    bs = CUDA.rand(Float64, b + co) .- 0.5
    # (kernel number, output channels M, output side, input a: channels, side, upsampling; input b: channels, side)
    spec = Dict(1 => (1, c, n, c0, n, 1, 0, n), 2 => (2, c, n, c, n, 1, 0, n), 3 => (4, c2, n2, c, n2, 1, 0, n2), 4 => (5, c2, n2, c2, n2, 1, 0, n2),
                5 => (7, c4, n4, c2, n4, 1, 0, n4), 6 => (8, c4, n4, c4, n4, 1, 0, n4), 7 => (9, c2, n2, c4, n4, 2, c2, n2), 8 => (10, c2, n2, c2, n2, 1, 0, n2),
                9 => (11, c, n, c2, n2, 2, c, n), 10 => (12, c, n, c, n, 1, 0, n))[L]
    kn, M, side, ca, sa, upa, cb, sb = spec
    P = side * side; K = 9 * (ca + cb)
    A = CUDA.rand(Float64, ca * sa * sa) .- 0.5
    B = cb > 0 ? CUDA.rand(Float64, cb * sb * sb) .- 0.5 : A
    out = CUDA.zeros(Float64, M * P); S = CUDA.zeros(Float64, M * P)
    # the argument list of each kernel
    args = L == 1 ? (bo[1], bs, c, c0, out, A, n, S, wo[1], wts) :
           L == 2 ? (bo[2], bs, c, A, out, n, S, wo[2], wts) :
           L == 3 ? (bo[3], bs, c, c2, out, n2, A, S, wo[3], wts) :
           L == 4 ? (bo[4], bs, c2, A, out, n2, S, wo[4], wts) :
           L == 5 ? (out, bo[5], bs, c2, c4, n4, A, S, wo[5], wts) :
           L == 6 ? (A, out, bo[6], bs, c4, n4, S, wo[6], wts) :
           L == 7 ? (A, bo[7], bs, c2, c4, out, B, n2, n4, S, wo[7], wts) :
           L == 8 ? (bo[8], bs, c2, A, out, n2, S, wo[8], wts) :
           L == 9 ? (bo[9], bs, c, c2, A, B, out, n, n2, S, wo[9], wts) :
                    (bo[10], bs, c, A, out, n, S, wo[10], wts)
    gflop = 2.0 * M * P * K / 1e9
    res = Dict{String,Any}("layer" => L, "c" => c, "n" => n, "M" => M, "P" => P, "K" => K, "gflop" => gflop)
    fn(name) = getfield(Main, Symbol("cuda_kernel_unet2_b_$(kn)$(name)!"))
    thunks = Pair{String,Function}[]
    # the plain kernel and its reference output
    fplain = fn("")
    kp = @cuda launch = false fplain(args...)
    thr = min(256, CUDA.maxthreads(kp))
    push!(thunks, "plain" => () -> (@cuda threads = thr blocks = cld(M * P, thr) fplain(args...)))
    for t in TWN
        tn, tm, sh = TW[t]
        if tm > M || tn > P
            res["skipped_twin_" * t] = "tile larger than the output"
            continue
        end
        f = fn("_" * (t == "t" ? "" : t * "_") * "t")
        gx = cld(P, tn); gy = cld(M, tm)
        push!(thunks, "twin_" * t => () -> (@cuda threads = (16, 16) blocks = (gx, gy) shmem = sh f(args...)))
        if L in (7, 9)
            f1 = getfield(Main, Symbol("cuda_kernel_unet2_b_$(kn)_$(t)_v1!"))
            push!(thunks, "v1_" * t => () -> (@cuda threads = (16, 16) blocks = (gx, gy) shmem = sh + EXTRA[t] f1(args...)))
        end
    end
    # im2col + cuBLAS
    U = CUDA.zeros(Float64, P * K); C = CUDA.zeros(Float64, M * P)
    lw = wo[L]; bo_l = bo[L]
    Um = reshape(U, P, K); Wm = reshape(view(wts, lw + 1:lw + K * M), K, M); Cm = reshape(C, P, M)
    f_unf() = @cuda threads = 256 blocks = cld(P * K, 256) unfold_kernel!(U, A, B, P, side, K, ca, sa, upa, sb)
    shs = Int32(trailing_zeros(side))
    f_unf2() = @cuda threads = 256 blocks = (cld(P, 256), K) unfold2_kernel!(U, A, B, Int32(P), shs, Int32(ca), Int32(sa), Int32(upa), Int32(sb))
    f_gem() = CB.gemm!('N', 'N', 1.0, Um, Wm, 0.0, Cm)
    ch = min(P, 4096)
    f_gemb() = CB.cublasDgemmStridedBatched(CB.handle(), CB.CUBLAS_OP_N, CB.CUBLAS_OP_N, ch, M, K, 1.0, pointer(U), P, ch, pointer(wts, lw + 1), K, 0, 0.0, pointer(C), P, ch, P ÷ ch)
    f_epi() = @cuda threads = 256 blocks = cld(M * P, 256) epi_kernel!(out, S, C, bs, bo_l, P, M * P)
    push!(thunks, "im2col_unfold" => f_unf)
    push!(thunks, "im2col_unfold2" => f_unf2)
    push!(thunks, "gemm_full" => f_gem)
    push!(thunks, "gemm_batched" => f_gemb)
    push!(thunks, "im2col_epi" => f_epi)
    push!(thunks, "im2col_total" => () -> (f_unf2(); f_gemb(); f_epi()))
    push!(thunks, "im2col_total_batched" => () -> (f_unf2(); f_gemb(); f_epi()))
    # the same tile engine on a dense product of the same shape (no gather): C(P x M) = U(P x K) * W(K x M)
    Cd = CUDA.zeros(Float64, M * P); Wv = view(wts, lw + 1:lw + K * M)
    dense_args = (Cd, K, M, P, U, Wv)
    kpd = @cuda launch = false cuda_kernel_dense_1!(dense_args...)
    thd = min(256, CUDA.maxthreads(kpd))
    push!(thunks, "dense_plain" => () -> (@cuda threads = thd blocks = cld(M * P, thd) cuda_kernel_dense_1!(dense_args...)))
    for (t, fd) in (("n16", cuda_kernel_dense_1_n16_t!), ("n32", cuda_kernel_dense_1_n32_t!), ("t", cuda_kernel_dense_1_t!))
        tn, tm, sh = TW[t]
        (tm > M || tn > P) && continue
        gx = cld(P, tn); gy = cld(M, tm)
        push!(thunks, "dense_" * t => () -> (@cuda threads = (16, 16) blocks = (gx, gy) shmem = sh fd(dense_args...)))
    end
    # correctness against the plain kernel
    errs = Dict{String,Any}()
    thunks[1][2](); CUDA.synchronize()
    ref = Array(out); rmax = maximum(abs, ref)
    for (name, f) in thunks
        (startswith(name, "twin_") || startswith(name, "v1_") || startswith(name, "im2col_total")) || continue
        try
            fill!(out, 0.0); f(); CUDA.synchronize()
            errs[name] = maximum(abs.(Array(out) .- ref)) / rmax
        catch e
            errs[name] = "error: " * sprint(showerror, e)[1:min(end, 160)]
        end
    end
    thunks[findfirst(p -> p.first == "dense_plain", thunks)][2](); CUDA.synchronize()
    dref = Array(Cd); dmax = maximum(abs, dref)
    for (name, f) in thunks
        startswith(name, "dense_") && name != "dense_plain" || continue
        try
            fill!(Cd, 0.0); f(); CUDA.synchronize()
            errs[name] = maximum(abs.(Array(Cd) .- dref)) / dmax
        catch e
            errs[name] = "error: " * sprint(showerror, e)[1:min(end, 160)]
        end
    end
    res["relerr"] = errs
    res["nonzero"] = count(!iszero, ref)
    # timing: five rounds, the order rotated at every round
    times = Dict{String,Vector{Float64}}(nm => Float64[] for (nm, _) in thunks)
    nt = length(thunks)
    for r in 1:5
        for j in 1:nt
            nm, f = thunks[mod(j + r - 2, nt) + 1]
            try
                push!(times[nm], elapsed_us(f, 20))
            catch e
                res["error_" * nm] = sprint(showerror, e)[1:min(end, 160)]
            end
        end
    end
    # cold: the L2 cache is flushed with a write of 64 MB before each launch
    flush = CUDA.zeros(Float64, 8_000_000)
    cold = Dict{String,Float64}()
    for (nm, f) in thunks
        (startswith(nm, "twin_") || startswith(nm, "v1_") || nm == "plain") || continue
        try
            f(); CUDA.synchronize()
            v = Float64[]
            for _ in 1:9
                fill!(flush, 1.0); CUDA.synchronize()
                push!(v, CUDA.@elapsed(f()) * 1e6)
            end
            cold[nm] = median(v)
        catch e
        end
    end
    res["cold_us"] = cold
    res["us"] = Dict{String,Any}(nm => (isempty(v) ? "none" : Dict("median" => median(v), "min" => minimum(v), "max" => maximum(v))) for (nm, v) in times)
    # cuDNN, if it loads
    res["cudnn"] = Main.CUDNN_OK[] ? try
        cin_tot = ca + cb
        x = CUDA.rand(Float64, side, side, cin_tot, 1); wk = CUDA.rand(Float64, 3, 3, cin_tot, M)
        f_dnn() = Main.cuDNN.cudnnConvolutionForward(wk, x; padding = 1)
        v = [elapsed_us(f_dnn, 20) for _ in 1:5]
        Dict("median" => median(v), "min" => minimum(v), "max" => maximum(v))
    catch e
        "error: " * sprint(showerror, e)[1:min(end, 200)]
    end : "cuDNN not available"
    CUDA.unsafe_free!(U); CUDA.unsafe_free!(C)
    return res
end

const CUDNN_OK = Ref(false)
const CUDNN_MSG = Ref("")
try
    @eval Main using cuDNN
    CUDNN_OK[] = true
catch e
    CUDNN_MSG[] = sprint(showerror, e)[1:min(end, 200)]
end

function js(x)
    x isa Dict ? "{" * join(["\"$k\":" * js(v) for (k, v) in x], ",") * "}" :
    x isa AbstractString ? "\"" * replace(x, "\"" => "'", "\n" => " ", "\\" => "/") * "\"" :
    x isa AbstractFloat ? (isfinite(x) ? string(x) : "null") : string(x)
end
function main()
    rs = Any[]
    for (c, n) in ((16, 256), (32, 128), (64, 64), (128, 32))
        for L in (7, 9)
            try push!(rs, layer_case(L, c, n)); catch e
                push!(rs, Dict("layer" => L, "c" => c, "n" => n, "error" => sprint(showerror, e)[1:min(end, 300)]))
            end
            GC.gc(); CUDA.reclaim()
        end
    end
    println("[" * join(js.(rs), ",") * "]")
end
main()
