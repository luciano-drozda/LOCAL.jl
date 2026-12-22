# fm_enzyme.jl: Enzyme.jl ports of the flow-matching loss fm_loss.jl (Part B of ../PLAN_scaling_and_enzyme.md). Not a STADE kernel. The job builder make_enzyme_job.jl includes this file in the job script.
# Variant E1: the loops of fm_loss.jl as CUDA.jl kernels, one thread for each fused index. Enzyme differentiates each kernel in reverse mode (autodiff_deferred, Duplicated arrays). The chain of the layers is written by hand:
#   the forward kernels run in order, then the adjoint kernels run in the reverse order. The activations stay in the arrays feat, h1, h2, h3 (as in STADE), so the memory of the activations is the same.
#   The data x0, x1, tt are Const: only the weights have a gradient (the training case). STADE also computes the adjoint of x0, x1, tt and freq. This favors Enzyme in the time and the memory.
# Variant E2: the same loss written with CuArray operations (matrix products on cuBLAS, broadcasts). Enzyme.jl differentiates it on the host side.
# The layouts of the weights are those of fm_loss.jl: w1 is d_in x n_h in column-major order (row j of the kernel is column j here), w2 and w3 are n_h x n_h, w4 is n_h x 2.

@inline enz_tid() = (blockIdx().x - 1) * blockDim().x + threadIdx().x

function enz_feat1!(feat, x0, x1, tt, nb, d_in)
    idx = enz_tid()
    if idx <= nb * 2
        i = div(idx - 1, 2) + 1
        c = mod(idx - 1, 2) + 1
        @inbounds feat[(i - 1) * d_in + c] = (1.0 - tt[i]) * x0[idx] + tt[i] * x1[idx]
    end
    return nothing
end

function enz_feat2!(feat, tt, freq, nb, n_f, d_in)
    idx = enz_tid()
    if idx <= nb * n_f
        i = div(idx - 1, n_f) + 1
        q = mod(idx - 1, n_f) + 1
        @inbounds feat[(i - 1) * d_in + 2 + q] = sin(freq[q] * tt[i])
        @inbounds feat[(i - 1) * d_in + 2 + n_f + q] = cos(freq[q] * tt[i])
    end
    return nothing
end

function enz_layer_silu!(h, a, w, b, nb, n_h, n_in)
    idx = enz_tid()
    if idx <= nb * n_h
        i = div(idx - 1, n_h) + 1
        j = mod(idx - 1, n_h) + 1
        @inbounds s = b[j]
        for k = 1:n_in
            @inbounds s += w[(j - 1) * n_in + k] * a[(i - 1) * n_in + k]
        end
        @inbounds h[idx] = s / (1.0 + exp(-s))
    end
    return nothing
end

function enz_layer_tanh!(h, a, w, b, nb, n_h, n_in)
    idx = enz_tid()
    if idx <= nb * n_h
        i = div(idx - 1, n_h) + 1
        j = mod(idx - 1, n_h) + 1
        @inbounds s = b[j]
        for k = 1:n_in
            @inbounds s += w[(j - 1) * n_in + k] * a[(i - 1) * n_in + k]
        end
        @inbounds h[idx] = tanh(s)
    end
    return nothing
end

function enz_out!(loss, h3, w4, b4, x0, x1, scale, nb, n_h)
    idx = enz_tid()
    if idx <= nb * 2
        i = div(idx - 1, 2) + 1
        c = mod(idx - 1, 2) + 1
        @inbounds v = b4[c]
        for k = 1:n_h
            @inbounds v += w4[(c - 1) * n_h + k] * h3[(i - 1) * n_h + k]
        end
        @inbounds r = v - (x1[idx] - x0[idx])
        CUDA.@atomic loss[1] += scale * r * r
    end
    return nothing
end

# one kernel that runs the reverse mode of f on the arguments (Duplicated or Const)
function enz_ad_kernel!(f, args...)
    Enzyme.autodiff_deferred(Enzyme.Reverse, Const(f), Const, args...)
    return nothing
end
enz_launch(f, n, args...) = @cuda threads = 256 blocks = cld(n, 256) f(args...)

# state of E1: the arrays of the forward pass and their shadows
function enz_state(nb, n_h, n_f, W, freq, x0, x1, tt)
    d_in = 2 + 2 * n_f
    S = Dict{Symbol,Any}(:nb => nb, :n_h => n_h, :n_f => n_f, :d_in => d_in, :W => W, :freq => freq, :x0 => x0, :x1 => x1, :tt => tt)
    S[:feat] = CUDA.zeros(Float64, nb * d_in)
    for k in (:h1, :h2, :h3); S[k] = CUDA.zeros(Float64, nb * n_h); S[Symbol(:d, k)] = CUDA.zeros(Float64, nb * n_h); end
    S[:loss] = CUDA.zeros(Float64, 1); S[:dloss] = CUDA.zeros(Float64, 1)
    S[:G] = Dict(k => CUDA.zeros(Float64, length(W[k])) for k in keys(W))
    return S
end

function enz_forward!(S, scale)
    nb, n_h, n_f, d_in, W = S[:nb], S[:n_h], S[:n_f], S[:d_in], S[:W]
    fill!(S[:loss], 0.0)
    enz_launch(enz_feat1!, 2nb, S[:feat], S[:x0], S[:x1], S[:tt], nb, d_in)
    enz_launch(enz_feat2!, nb * n_f, S[:feat], S[:tt], S[:freq], nb, n_f, d_in)
    enz_launch(enz_layer_silu!, nb * n_h, S[:h1], S[:feat], W[:w1], W[:b1], nb, n_h, d_in)
    enz_launch(enz_layer_silu!, nb * n_h, S[:h2], S[:h1], W[:w2], W[:b2], nb, n_h, n_h)
    enz_launch(enz_layer_tanh!, nb * n_h, S[:h3], S[:h2], W[:w3], W[:b3], nb, n_h, n_h)
    enz_launch(enz_out!, 2nb, S[:loss], S[:h3], W[:w4], W[:b4], S[:x0], S[:x1], scale, nb, n_h)
    return nothing
end

# the gradient of the weights: forward pass, then the adjoint kernels in the reverse order
function enz_gradient!(S, scale)
    nb, n_h, n_f, d_in, W, G = S[:nb], S[:n_h], S[:n_f], S[:d_in], S[:W], S[:G]
    enz_forward!(S, scale)
    for k in keys(G); fill!(G[k], 0.0); end
    for k in (:dh1, :dh2, :dh3); fill!(S[k], 0.0); end
    fill!(S[:dloss], 1.0)
    D = (a, da) -> Duplicated(a, da)
    enz_launch(enz_ad_kernel!, 2nb, enz_out!, D(S[:loss], S[:dloss]), D(S[:h3], S[:dh3]), D(W[:w4], G[:w4]), D(W[:b4], G[:b4]), Const(S[:x0]), Const(S[:x1]), Const(scale), Const(nb), Const(n_h))
    enz_launch(enz_ad_kernel!, nb * n_h, enz_layer_tanh!, D(S[:h3], S[:dh3]), D(S[:h2], S[:dh2]), D(W[:w3], G[:w3]), D(W[:b3], G[:b3]), Const(nb), Const(n_h), Const(n_h))
    enz_launch(enz_ad_kernel!, nb * n_h, enz_layer_silu!, D(S[:h2], S[:dh2]), D(S[:h1], S[:dh1]), D(W[:w2], G[:w2]), D(W[:b2], G[:b2]), Const(nb), Const(n_h), Const(n_h))
    enz_launch(enz_ad_kernel!, nb * n_h, enz_layer_silu!, D(S[:h1], S[:dh1]), Const(S[:feat]), D(W[:w1], G[:w1]), D(W[:b1], G[:b1]), Const(nb), Const(n_h), Const(d_in))
    return nothing
end

# variant E2: CuArray operations. F is d_in x nb (the features), T is 2 x nb (the target velocity)
function enz_loss_tensor(w1, b1, w2, b2, w3, b3, w4, b4, F, T, scale, n_h, d_in)
    H1 = reshape(w1, d_in, n_h)' * F .+ b1
    H1 = H1 ./ (1.0 .+ exp.(-H1))
    H2 = reshape(w2, n_h, n_h)' * H1 .+ b2
    H2 = H2 ./ (1.0 .+ exp.(-H2))
    H3 = tanh.(reshape(w3, n_h, n_h)' * H2 .+ b3)
    V = reshape(w4, n_h, 2)' * H3 .+ b4
    R = V .- T
    return scale * sum(R .* R)
end

function enz_tensor_gradient!(S, F, T, scale)
    W, G = S[:W], S[:G]
    for k in keys(G); fill!(G[k], 0.0); end
    Enzyme.autodiff(Enzyme.Reverse, enz_loss_tensor, Active,
                    Duplicated(W[:w1], G[:w1]), Duplicated(W[:b1], G[:b1]), Duplicated(W[:w2], G[:w2]), Duplicated(W[:b2], G[:b2]),
                    Duplicated(W[:w3], G[:w3]), Duplicated(W[:b3], G[:b3]), Duplicated(W[:w4], G[:w4]), Duplicated(W[:b4], G[:b4]),
                    Const(F), Const(T), Const(scale), Const(S[:n_h]), Const(S[:d_in]))
    return nothing
end
