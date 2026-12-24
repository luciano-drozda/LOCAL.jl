# ez_storefree.jl: a second Enzyme.jl port of the kernels that have loops inside an iteration (mpnn_gather, mlp3, transformer_block).
# The function that Enzyme differentiates computes the value of one iteration and writes no array. The kernel writes the output outside Enzyme.
# Enzyme can then read an input again in the reverse pass, and it does not have to save each value of the inner loop on the device heap.
# It uses ez_primal and ez_dup of enzyme_ports.jl. Not STADE kernels.

# seed times value: the reverse of this function with seed 1 is the vector-Jacobian product with the seed.
# The branch on a NaN seed is never taken. Without it, Julia infers no return type for the device array types (it infers on the host,
# where a device load always throws), and autodiff_deferred then fails to compile for an Active return.
@inline function ez_w1(val, s1, idx, args::Vararg{Any,N}) where {N}
    isnan(s1) && return 0.0
    return s1 * val(idx, args...)
end
@inline function ez_w2(val, s1, s2, idx, args::Vararg{Any,N}) where {N}
    isnan(s1) && return 0.0
    v = val(idx, args...)
    return s1 * v[1] + s2 * v[2]
end

# one thread: the forward part and the reverse part of one iteration, for one or two outputs
@inline function ez_fwd1(idx, val, o1, args::Vararg{Any,N}) where {N}
    v = val(idx, args...)
    @inbounds o1[idx] = v
    return nothing
end
@inline function ez_fwd2(idx, val, o1, o2, args::Vararg{Any,N}) where {N}
    v = val(idx, args...)
    @inbounds o1[idx] = v[1]
    @inbounds o2[idx] = v[2]
    return nothing
end
@inline function ez_rev1(idx, val, g1, dargs::Vararg{Any,N}) where {N}
    @inbounds s1 = g1[idx]
    @inbounds g1[idx] = 0.0
    Enzyme.autodiff_deferred(Enzyme.Reverse, Const(ez_w1), Active, Const(val), Const(s1), Const(idx), dargs...)
    return nothing
end
@inline function ez_rev2(idx, val, g1, g2, dargs::Vararg{Any,N}) where {N}
    @inbounds s1 = g1[idx]
    @inbounds s2 = g2[idx]
    @inbounds g1[idx] = 0.0
    @inbounds g2[idx] = 0.0
    Enzyme.autodiff_deferred(Enzyme.Reverse, Const(ez_w2), Active, Const(val), Const(s1), Const(s2), Const(idx), dargs...)
    return nothing
end

# one loop: (value function, trip count, outputs, shadows of the outputs, arguments, shadows of the arguments)
ez_sf_forward(backend, (val, n, outs, gouts, args, shadows)) = ez_primal(backend, length(outs) == 1 ? ez_fwd1 : ez_fwd2, n, (val, outs..., args...))
ez_sf_reverse(backend, (val, n, outs, gouts, args, shadows)) = ez_primal(backend, length(outs) == 1 ? ez_rev1 : ez_rev2, n, (val, gouts..., map(ez_dup, args, shadows)...))

# the steps of one gradient call in execution order, as (name, function): all forward loops, then all reverse loops
function ez_sf_steps(backend, names, loops)
    fwd = [(names[i], () -> ez_sf_forward(backend, loops[i])) for i in eachindex(loops)]
    rev = [("adjoint of " * names[i], () -> ez_sf_reverse(backend, loops[i])) for i in reverse(eachindex(loops))]
    return Tuple(vcat(fwd, rev))
end

# ---------------------------------------------------------------- mpnn_gather
@inline function ez_mpnn1_v(idx, h, wsrc, wdst, nf, nm)
    @inbounds begin
        k = mod(idx - 1, nm) + 1
        v = div(idx - 1, nm) + 1
        ssrc = 0.0
        sdst = 0.0
        for f = 1:nf
            hv = h[(v - 1) * nf + f]
            ssrc += hv * wsrc[(f - 1) * nm + k]
            sdst += hv * wdst[(f - 1) * nm + k]
        end
    end
    return (ssrc, sdst)
end

@inline function ez_mpnn2_v(idx, asrc, adst, ef, src, rowptr, wedge, bmsg, nm)
    @inbounds begin
        k = mod(idx - 1, nm) + 1
        v = div(idx - 1, nm) + 1
        sa = 0.0
        for e = rowptr[v]:rowptr[v + 1] - 1
            j = src[e]
            u = asrc[(j - 1) * nm + k] + adst[idx] + bmsg[k]
            u += ef[(e - 1) * 4 + 1] * wedge[k]
            u += ef[(e - 1) * 4 + 2] * wedge[nm + k]
            u += ef[(e - 1) * 4 + 3] * wedge[2 * nm + k]
            u += ef[(e - 1) * 4 + 4] * wedge[3 * nm + k]
            sa += max(u, 0.0)
        end
    end
    return sa
end

@inline function ez_mpnn3_v(idx, h, agg, wuh, wua, bupd, nf, nm)
    @inbounds begin
        o = mod(idx - 1, nf) + 1
        v = div(idx - 1, nf) + 1
        su = bupd[o]
        for f = 1:nf
            su += h[(v - 1) * nf + f] * wuh[(f - 1) * nf + o]
        end
        for k = 1:nm
            su += agg[(v - 1) * nm + k] * wua[(k - 1) * nf + o]
        end
    end
    return max(su, 0.0)
end

function ez_sf_mpnn(backend, a, d)
    nn, nf, nm = a.nn, a.nf, a.nm
    N = nothing
    loops = (
        (ez_mpnn1_v, nn * nm, (a.asrc, a.adst), (d.asrc, d.adst), (a.h, a.wsrc, a.wdst, nf, nm), (d.h, d.wsrc, d.wdst, N, N)),
        (ez_mpnn2_v, nn * nm, (a.agg,), (d.agg,), (a.asrc, a.adst, a.ef, a.src, a.rowptr, a.wedge, a.bmsg, nm), (d.asrc, d.adst, d.ef, N, N, d.wedge, d.bmsg, N)),
        (ez_mpnn3_v, nn * nf, (a.hout,), (d.hout,), (a.h, a.agg, a.wuh, a.wua, a.bupd, nf, nm), (d.h, d.agg, d.wuh, d.wua, d.bupd, N, N)),
    )
    return ez_sf_steps(backend, ("projections", "messages", "update"), loops)
end

# ---------------------------------------------------------------- mlp3
@inline function ez_dense_v(j, x, w, b, nout, nin)
    @inbounds s = b[j]
    for i = 1:nin
        @inbounds s += w[(i - 1) * nout + j] * x[i]
    end
    return s
end
@inline ez_dense_tanh_v(j, x, w, b, nout, nin) = tanh(ez_dense_v(j, x, w, b, nout, nin))

function ez_sf_mlp3(backend, a, d)
    n0, n1, n2, n3 = a.n0, a.n1, a.n2, a.n3
    N = nothing
    loops = (
        (ez_dense_tanh_v, n1, (a.h1,), (d.h1,), (a.x, a.w1, a.b1, n1, n0), (d.x, d.w1, d.b1, N, N)),
        (ez_dense_tanh_v, n2, (a.h2,), (d.h2,), (a.h1, a.w2, a.b2, n2, n1), (d.h1, d.w2, d.b2, N, N)),
        (ez_dense_v, n3, (a.y,), (d.y,), (a.h2, a.w3, a.b3, n3, n2), (d.h2, d.w3, d.b3, N, N)),
    )
    return ez_sf_steps(backend, ("layer 1", "layer 2", "layer 3"), loops)
end

# ---------------------------------------------------------------- transformer_block
@inline function ez_ln_stats_v(t, x, d)
    sm = 0.0
    for c = 1:d
        @inbounds sm += x[(t - 1) * d + c]
    end
    mean1 = sm / d
    sv = 0.0
    for c = 1:d
        @inbounds sv += (x[(t - 1) * d + c] - mean1) * (x[(t - 1) * d + c] - mean1)
    end
    return (mean1, 1.0 / sqrt(sv / d + 0.00001))
end

@inline function ez_ln_apply_v(idx, x, mu, rs, gam, bet, d)
    c = mod(idx - 1, d) + 1
    t = div(idx - 1, d) + 1
    @inbounds return (x[idx] - mu[t]) * rs[t] * gam[c] + bet[c]
end

@inline function ez_qkv_v(idx, xn1, wqkv, bqkv, d, d3)
    o = mod(idx - 1, d3) + 1
    t = div(idx - 1, d3) + 1
    @inbounds sq = bqkv[o]
    for c = 1:d
        @inbounds sq += xn1[(t - 1) * d + c] * wqkv[(c - 1) * d3 + o]
    end
    return sq
end

@inline function ez_scores_v(idx, qkv, scale, tt, d, dh, d3)
    u = mod(idx - 1, tt) + 1
    t = mod(div(idx - 1, tt), tt) + 1
    h = div(idx - 1, tt * tt) + 1
    ss = 0.0
    for c = 1:dh
        @inbounds ss += qkv[(t - 1) * d3 + (h - 1) * dh + c] * qkv[(u - 1) * d3 + d + (h - 1) * dh + c]
    end
    return exp(ss * scale)
end

@inline function ez_den_v(idx, sc, tt)
    sd = 0.0
    for u = 1:tt
        @inbounds sd += sc[(idx - 1) * tt + u]
    end
    return sd
end

@inline function ez_att_v(idx, sc, qkv, den, tt, d, dh, d3)
    c = mod(idx - 1, d) + 1
    t = div(idx - 1, d) + 1
    h = div(c - 1, dh) + 1
    sa = 0.0
    for u = 1:tt
        @inbounds sa += sc[((h - 1) * tt + t - 1) * tt + u] * qkv[(u - 1) * d3 + 2 * d + c]
    end
    @inbounds return sa / den[(h - 1) * tt + t]
end

@inline function ez_proj_v(idx, x, att, wo, bo, d)
    o = mod(idx - 1, d) + 1
    t = div(idx - 1, d) + 1
    @inbounds sp = bo[o] + x[idx]
    for c = 1:d
        @inbounds sp += att[(t - 1) * d + c] * wo[(c - 1) * d + o]
    end
    return sp
end

@inline function ez_ffn_in_v(idx, xn2, w1, bf1, d, dff)
    f = mod(idx - 1, dff) + 1
    t = div(idx - 1, dff) + 1
    @inbounds sh = bf1[f]
    for c = 1:d
        @inbounds sh += xn2[(t - 1) * d + c] * w1[(c - 1) * dff + f]
    end
    return 0.5 * sh * (1.0 + tanh(0.7978845608028654 * (sh + 0.044715 * sh * sh * sh)))
end

@inline function ez_ffn_out_v(idx, x2, hmid, w2, bf2, d, dff)
    o = mod(idx - 1, d) + 1
    t = div(idx - 1, d) + 1
    @inbounds sy = bf2[o] + x2[idx]
    for f = 1:dff
        @inbounds sy += hmid[(t - 1) * dff + f] * w2[(f - 1) * d + o]
    end
    return sy
end

function ez_sf_transformer(backend, a, g)
    tt, d, nh, dff = a.tt, a.d, a.nh, a.dff
    d3 = 3 * d
    dh = div(d, nh)
    scale = 1.0 / sqrt(dh * 1.0)
    N = nothing
    loops = (
        (ez_ln_stats_v, tt, (a.mu1, a.rs1), (g.mu1, g.rs1), (a.x, d), (g.x, N)),
        (ez_ln_apply_v, tt * d, (a.xn1,), (g.xn1,), (a.x, a.mu1, a.rs1, a.gam1, a.bet1, d), (g.x, g.mu1, g.rs1, g.gam1, g.bet1, N)),
        (ez_qkv_v, tt * d3, (a.qkv,), (g.qkv,), (a.xn1, a.wqkv, a.bqkv, d, d3), (g.xn1, g.wqkv, g.bqkv, N, N)),
        (ez_scores_v, nh * tt * tt, (a.sc,), (g.sc,), (a.qkv, scale, tt, d, dh, d3), (g.qkv, N, N, N, N, N)),
        (ez_den_v, nh * tt, (a.den,), (g.den,), (a.sc, tt), (g.sc, N)),
        (ez_att_v, tt * d, (a.att,), (g.att,), (a.sc, a.qkv, a.den, tt, d, dh, d3), (g.sc, g.qkv, g.den, N, N, N, N)),
        (ez_proj_v, tt * d, (a.x2,), (g.x2,), (a.x, a.att, a.wo, a.bo, d), (g.x, g.att, g.wo, g.bo, N)),
        (ez_ln_stats_v, tt, (a.mu2, a.rs2), (g.mu2, g.rs2), (a.x2, d), (g.x2, N)),
        (ez_ln_apply_v, tt * d, (a.xn2,), (g.xn2,), (a.x2, a.mu2, a.rs2, a.gam2, a.bet2, d), (g.x2, g.mu2, g.rs2, g.gam2, g.bet2, N)),
        (ez_ffn_in_v, tt * dff, (a.hmid,), (g.hmid,), (a.xn2, a.w1, a.bf1, d, dff), (g.xn2, g.w1, g.bf1, N, N)),
        (ez_ffn_out_v, tt * d, (a.y,), (g.y,), (a.x2, a.hmid, a.w2, a.bf2, d, dff), (g.x2, g.hmid, g.w2, g.bf2, N, N)),
    )
    names = ("norm 1 statistics", "norm 1", "qkv", "scores", "denominator", "attention", "projection", "norm 2 statistics", "norm 2", "feed-forward in", "feed-forward out")
    return ez_sf_steps(backend, names, loops)
end

ez_sf_stepsfor(kernel, backend, a, d) = kernel == "mpnn_gather" ? ez_sf_mpnn(backend, a, d) : kernel == "mlp3" ? ez_sf_mlp3(backend, a, d) :
                                        kernel == "transformer_block" ? ez_sf_transformer(backend, a, d) : error("no store-free port of $kernel")
ez_sf_gradient!(kernel, backend, a, d) = (foreach(s -> s[2](), ez_sf_stepsfor(kernel, backend, a, d)); nothing)
