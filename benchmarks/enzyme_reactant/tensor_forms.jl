# tensor_forms.jl: array-operation forms of the loop kernels, for Reactant. Not STADE kernels.
# Reactant traces whole-array operations (XLA). The loops of the kernels are written as matrix products, gather, scatter and slices,
# in the same way as the JAX functions of ../stade_vs_jax/reference/jax_ref.py. A kernel layout (v - 1) * m + k is the
# column-major m x n matrix (k, v). No function changes its inputs.
using NNlib

relu_(x) = max.(x, zero(eltype(x)))

# mpnn_gather: src and dst are the sender and the receiver of each edge
function tf_mpnn(h, ef, wsrc, wdst, wedge, bmsg, wuh, wua, bupd, src, dst, nn, nf, nm)
    H = reshape(h, nf, nn)
    asrc = reshape(wsrc, nm, nf) * H
    adst = reshape(wdst, nm, nf) * H
    msg = relu_(asrc[:, src] .+ adst[:, dst] .+ bmsg .+ reshape(wedge, nm, 4) * reshape(ef, 4, :))
    agg = NNlib.scatter(+, msg, dst; dstsize = (nm, nn))
    hout = relu_(reshape(wuh, nf, nf) * H .+ reshape(wua, nf, nm) * agg .+ bupd)
    return vec(asrc), vec(adst), vec(agg), vec(hout)
end

# mg2d_poisson: every grid is a padded (n + 2) x (n + 2) matrix; the frame of a grid keeps its value
tf_inner(x) = x[2:end-1, 2:end-1]
tf_nb(x) = x[1:end-2, 2:end-1] .+ x[3:end, 2:end-1] .+ x[2:end-1, 1:end-2] .+ x[2:end-1, 3:end]
tf_put(x, v) = (y = copy(x); y[2:end-1, 2:end-1] = v; y)
tf_smooth(src, f, hh) = 0.2 .* tf_inner(src) .+ 0.2 .* (tf_nb(src) .+ hh .* tf_inner(f))
tf_resid(u, f, hh) = tf_inner(f) .- (4.0 .* tf_inner(u) .- tf_nb(u)) ./ hh

# full weighting of a padded grid: interior of the next coarser grid
function tf_restrict(r)
    nc = div(size(r, 1) - 3, 2)
    s(di, dj) = r[3+di:2:2*nc+1+di, 3+dj:2:2*nc+1+dj]
    return 0.0625 .* (s(-1, -1) .+ s(-1, 1) .+ s(1, -1) .+ s(1, 1)) .+ 0.125 .* (s(-1, 0) .+ s(1, 0) .+ s(0, -1) .+ s(0, 1)) .+ 0.25 .* s(0, 0)
end

# linear interpolation along the first axis of a padded array (m + 2 rows) to 2m + 1 rows
function tf_up1(c)
    m = size(c, 1) - 2
    k = size(c, 2)
    odd = 0.5 .* (c[1:end-1, :] .+ c[2:end, :])
    pair = reshape(vcat(reshape(odd[1:m, :], 1, m, k), reshape(c[2:end-1, :], 1, m, k)), 2 * m, k)
    return vcat(pair, odd[m+1:m+1, :])
end
tf_prolong(uc) = permutedims(tf_up1(permutedims(tf_up1(uc))))

function tf_mg2d(u0, f0, r0, t0, nf, ncyc, npre, npost, ncs, nlev = 8)
    n = [nf]
    for _ in 2:nlev
        push!(n, div(n[end] - 1, 2))
    end
    o = [0]
    for l in 1:nlev-1
        push!(o, o[end] + (n[l] + 2)^2)
    end
    hh = [1.0 / ((nf + 1) * (nf + 1))]
    for _ in 2:nlev
        push!(hh, hh[end] * 4.0)
    end
    split(x) = Any[reshape(x[o[l]+1:o[l]+(n[l]+2)^2], n[l] + 2, n[l] + 2) for l in 1:nlev]
    u, f, r, t = split(u0), split(f0), split(r0), split(t0)
    function pairs(l, count)
        for _ in 1:count
            t[l] = tf_put(t[l], tf_smooth(u[l], f[l], hh[l]))
            u[l] = tf_put(u[l], tf_smooth(t[l], f[l], hh[l]))
        end
    end
    zero_(l) = (u[l] = tf_put(u[l], 0.0 .* tf_inner(u[l])))
    for _ in 1:ncyc
        for l in 1:nlev-1
            l > 1 && zero_(l)
            pairs(l, npre)
            r[l] = tf_put(r[l], tf_resid(u[l], f[l], hh[l]))
            f[l+1] = tf_put(f[l+1], tf_restrict(r[l]))
        end
        zero_(nlev)
        pairs(nlev, ncs)
        for l in nlev-1:-1:1
            t[l] = tf_put(t[l], tf_inner(u[l]) .+ tf_prolong(u[l+1]))
            u[l] = tf_put(u[l], tf_smooth(t[l], f[l], hh[l]))
            pairs(l, npost)
        end
    end
    res = tf_resid(u[1], f[1], hh[1])
    r[1] = tf_put(r[1], res)
    cat_(xs) = vcat(Tuple(vec(x) for x in xs)...)
    return cat_(u), cat_(f), cat_(r), cat_(t), sum(abs2, res)
end

# mlp3
function tf_mlp3(x, w1, b1, w2, b2, w3, b3, n0, n1, n2, n3)
    h1 = tanh.(reshape(w1, n1, n0) * x .+ b1)
    h2 = tanh.(reshape(w2, n2, n1) * h1 .+ b2)
    y = reshape(w3, n3, n2) * h2 .+ b3
    return h1, h2, y
end

# layer norm of the columns of X
function tf_ln(X, gam, bet)
    mu = sum(X; dims = 1) ./ size(X, 1)
    C = X .- mu
    rs = 1.0 ./ sqrt.(sum(C .* C; dims = 1) ./ size(X, 1) .+ 0.00001)
    return vec(mu), vec(rs), C .* rs .* gam .+ bet
end

# transformer_block: a sequence is the column-major d x tt matrix; the scores of head h are the tt x tt matrix (u, t)
function tf_transformer(x, gam1, bet1, wqkv, bqkv, wo, bo, gam2, bet2, w1, bf1, w2, bf2, tt, d, nh, dff)
    dh = div(d, nh)
    X = reshape(x, d, tt)
    mu1, rs1, XN1 = tf_ln(X, gam1, bet1)
    QKV = reshape(wqkv, 3 * d, d) * XN1 .+ bqkv
    part(k) = permutedims(reshape(QKV[k*d+1:(k+1)*d, :], dh, nh, tt), (1, 3, 2))   # (dh, tt, nh)
    Q, K, V = part(0), part(1), part(2)
    S = exp.(NNlib.batched_mul(permutedims(K, (2, 1, 3)), Q) .* (1.0 / sqrt(dh * 1.0)))   # (u, t, h)
    den = sum(S; dims = 1)                                                                 # (1, t, h)
    Att = reshape(permutedims(NNlib.batched_mul(V, S) ./ den, (1, 3, 2)), d, tt)
    X2 = reshape(wo, d, d) * Att .+ X .+ bo
    mu2, rs2, XN2 = tf_ln(X2, gam2, bet2)
    Z = reshape(w1, dff, d) * XN2 .+ bf1
    H = 0.5 .* Z .* (1.0 .+ tanh.(0.7978845608028654 .* (Z .+ 0.044715 .* Z .* Z .* Z)))
    Y = reshape(w2, d, dff) * H .+ X2 .+ bf2
    return mu1, rs1, vec(XN1), vec(QKV), vec(S), vec(den), vec(Att), vec(X2), mu2, rs2, vec(XN2), vec(H), vec(Y)
end
