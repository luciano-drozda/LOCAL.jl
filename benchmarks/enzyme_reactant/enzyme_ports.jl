# enzyme_ports.jl: Enzyme.jl ports of loop kernels of ../stade_vs_jax/kernels, for the comparison with STADE. Not STADE kernels.
# Each loop of a kernel is one "body" function of (idx, arguments): the same statements as in the kernel, for one iteration.
#   backend :cuda  one CUDA.jl thread for each idx. Enzyme differentiates the device kernel in reverse mode (autodiff_deferred).
#   backend :cpu   a host loop over idx. Enzyme differentiates the body. Only for the checks on a machine without a GPU.
# The chain of the loops is written by hand: the loops run in order, then their adjoints run in the reverse order.
# A store that overwrites an element moves the adjoint of that element to the stored value and sets it to zero (Enzyme does this).

# ---------------------------------------------------------------- the two launch forms
@inline ez_tid() = (blockIdx().x - 1) * blockDim().x + threadIdx().x

@inline function ez_device(body::F, n, args::Vararg{Any,N}) where {F,N}
    idx = ez_tid()
    idx <= n && body(idx, args...)
    return nothing
end

function ez_device_adjoint(body::F, n, dargs::Vararg{Any,N}) where {F,N}
    Enzyme.autodiff_deferred(Enzyme.Reverse, Const(ez_device), Const, Const(body), Const(n), dargs...)
    return nothing
end

# a record of one loop: (body, trip count, primal arguments, shadow arguments). shadow === nothing marks a Const argument.
ez_dup(a, da) = da === nothing ? Const(a) : Duplicated(a, da)

function ez_primal(backend, body, n, args)
    if backend == :cpu
        for idx in 1:n
            body(idx, args...)
        end
    else
        @cuda threads = 256 blocks = cld(n, 256) ez_device(body, n, args...)
    end
    return nothing
end

function ez_adjoint(backend, body, n, args, shadows)
    dargs = map(ez_dup, args, shadows)
    if backend == :cpu
        for idx in n:-1:1
            Enzyme.autodiff(Enzyme.Reverse, Const(body), Const, Const(idx), dargs...)
        end
    else
        @cuda threads = 256 blocks = cld(n, 256) ez_device_adjoint(body, n, dargs...)
    end
    return nothing
end

# ---------------------------------------------------------------- mpnn_gather: three loops
@inline function ez_mpnn1(idx, asrc, adst, h, wsrc, wdst, nf, nm)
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
        asrc[idx] = ssrc
        adst[idx] = sdst
    end
    return nothing
end

@inline function ez_mpnn2(idx, agg, asrc, adst, ef, src, rowptr, wedge, bmsg, nm)
    @inbounds begin
        k = mod(idx - 1, nm) + 1
        v = div(idx - 1, nm) + 1
        lo = rowptr[v]
        hi = rowptr[v + 1] - 1
        sa = 0.0
        for e = lo:hi
            j = src[e]
            u = asrc[(j - 1) * nm + k] + adst[idx] + bmsg[k]
            u += ef[(e - 1) * 4 + 1] * wedge[k]
            u += ef[(e - 1) * 4 + 2] * wedge[nm + k]
            u += ef[(e - 1) * 4 + 3] * wedge[2 * nm + k]
            u += ef[(e - 1) * 4 + 4] * wedge[3 * nm + k]
            sa += max(u, 0.0)
        end
        agg[idx] = sa
    end
    return nothing
end

@inline function ez_mpnn3(idx, hout, h, agg, wuh, wua, bupd, nf, nm)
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
        hout[idx] = max(su, 0.0)
    end
    return nothing
end

# a: NamedTuple of the kernel arguments; d: NamedTuple of the shadows of the float arrays. The shadows of the outputs hold the seeds.
# The steps of one gradient call in execution order, as (name, function).
function ez_mpnn_steps(backend, a, d)
    nn, nf, nm = a.nn, a.nf, a.nm
    a1 = (a.asrc, a.adst, a.h, a.wsrc, a.wdst, nf, nm)
    s1 = (d.asrc, d.adst, d.h, d.wsrc, d.wdst, nothing, nothing)
    a2 = (a.agg, a.asrc, a.adst, a.ef, a.src, a.rowptr, a.wedge, a.bmsg, nm)
    s2 = (d.agg, d.asrc, d.adst, d.ef, nothing, nothing, d.wedge, d.bmsg, nothing)
    a3 = (a.hout, a.h, a.agg, a.wuh, a.wua, a.bupd, nf, nm)
    s3 = (d.hout, d.h, d.agg, d.wuh, d.wua, d.bupd, nothing, nothing)
    # the adjoint of the last loop computes hout and propagates its seed, so the last loop has no separate primal run
    return (("projections", () -> ez_primal(backend, ez_mpnn1, nn * nm, a1)),
            ("messages", () -> ez_primal(backend, ez_mpnn2, nn * nm, a2)),
            ("adjoint of update", () -> ez_adjoint(backend, ez_mpnn3, nn * nf, a3, s3)),
            ("adjoint of messages", () -> ez_adjoint(backend, ez_mpnn2, nn * nm, a2, s2)),
            ("adjoint of projections", () -> ez_adjoint(backend, ez_mpnn1, nn * nm, a1, s1)))
end
ez_mpnn_gradient!(backend, a, d) = (foreach(s -> s[2](), ez_mpnn_steps(backend, a, d)); nothing)

# ---- a port of mpnn_gather that is written for Enzyme: the loop lengths are compile-time constants (Val), so Enzyme needs no
# cache from the device heap, and the messages are one thread for each edge and component (scatter with an atomic add), with no loop.
@inline function ez_mpnn1_t(idx, asrc, adst, h, wsrc, wdst, ::Val{NF}, nm) where {NF}
    @inbounds begin
        k = mod(idx - 1, nm) + 1
        v = div(idx - 1, nm) + 1
        ssrc = 0.0
        sdst = 0.0
        for f = 1:NF
            hv = h[(v - 1) * NF + f]
            ssrc += hv * wsrc[(f - 1) * nm + k]
            sdst += hv * wdst[(f - 1) * nm + k]
        end
        asrc[idx] = ssrc
        adst[idx] = sdst
    end
    return nothing
end

@inline function ez_message(idx, agg, asrc, adst, ef, src, dst, wedge, bmsg, nm)
    @inbounds begin
        k = mod(idx - 1, nm) + 1
        e = div(idx - 1, nm) + 1
        j = src[e]
        v = dst[e]
        u = asrc[(j - 1) * nm + k] + adst[(v - 1) * nm + k] + bmsg[k]
        u += ef[(e - 1) * 4 + 1] * wedge[k]
        u += ef[(e - 1) * 4 + 2] * wedge[nm + k]
        u += ef[(e - 1) * 4 + 3] * wedge[2 * nm + k]
        u += ef[(e - 1) * 4 + 4] * wedge[3 * nm + k]
        ez_addat!(agg, (v - 1) * nm + k, max(u, 0.0))
    end
    return nothing
end
@inline ez_addat!(a::Array, i, v) = (@inbounds a[i] += v; nothing)
@inline ez_addat!(a, i, v) = (CUDA.@atomic a[i] += v; nothing)

@inline function ez_clear(idx, x)
    @inbounds x[idx] = 0.0
    return nothing
end

@inline function ez_mpnn3_t(idx, hout, h, agg, wuh, wua, bupd, ::Val{NF}, ::Val{NM}) where {NF,NM}
    @inbounds begin
        o = mod(idx - 1, NF) + 1
        v = div(idx - 1, NF) + 1
        su = bupd[o]
        for f = 1:NF
            su += h[(v - 1) * NF + f] * wuh[(f - 1) * NF + o]
        end
        for k = 1:NM
            su += agg[(v - 1) * NM + k] * wua[(k - 1) * NF + o]
        end
        hout[idx] = max(su, 0.0)
    end
    return nothing
end

# dst: the receiver of each edge
function ez_mpnn_tuned_steps(backend, a, d, dst)
    nn, nf, nm = a.nn, a.nf, a.nm
    ne = length(a.src)
    vf, vm = Val(Int(nf)), Val(Int(nm))
    a1 = (a.asrc, a.adst, a.h, a.wsrc, a.wdst, vf, nm)
    s1 = (d.asrc, d.adst, d.h, d.wsrc, d.wdst, nothing, nothing)
    a0 = (a.agg,)
    s0 = (d.agg,)
    a2 = (a.agg, a.asrc, a.adst, a.ef, a.src, dst, a.wedge, a.bmsg, nm)
    s2 = (d.agg, d.asrc, d.adst, d.ef, nothing, nothing, d.wedge, d.bmsg, nothing)
    a3 = (a.hout, a.h, a.agg, a.wuh, a.wua, a.bupd, vf, vm)
    s3 = (d.hout, d.h, d.agg, d.wuh, d.wua, d.bupd, nothing, nothing)
    return (("projections", () -> ez_primal(backend, ez_mpnn1_t, nn * nm, a1)),
            ("clear", () -> ez_primal(backend, ez_clear, nn * nm, a0)),
            ("messages", () -> ez_primal(backend, ez_message, ne * nm, a2)),
            ("adjoint of update", () -> ez_adjoint(backend, ez_mpnn3_t, nn * nf, a3, s3)),
            ("adjoint of messages", () -> ez_adjoint(backend, ez_message, ne * nm, a2, s2)),
            ("adjoint of clear", () -> ez_adjoint(backend, ez_clear, nn * nm, a0, s0)),
            ("adjoint of projections", () -> ez_adjoint(backend, ez_mpnn1_t, nn * nm, a1, s1)))
end
ez_mpnn_tuned_gradient!(backend, a, d, dst) = (foreach(s -> s[2](), ez_mpnn_tuned_steps(backend, a, d, dst)); nothing)

# ---- the same port with the loops of the two other steps unrolled at compile time (straight-line code, so Enzyme has no loop cache)
@generated function ez_mpnn1_u(idx, asrc, adst, h, wsrc, wdst, ::Val{NF}, nm) where {NF}
    terms = [quote
                 hv = h[(v - 1) * NF + $f]
                 ssrc += hv * wsrc[($f - 1) * nm + k]
                 sdst += hv * wdst[($f - 1) * nm + k]
             end for f in 1:NF]
    return quote
        @inbounds begin
            k = mod(idx - 1, nm) + 1
            v = div(idx - 1, nm) + 1
            ssrc = 0.0
            sdst = 0.0
            $(terms...)
            asrc[idx] = ssrc
            adst[idx] = sdst
        end
        return nothing
    end
end

@generated function ez_mpnn3_u(idx, hout, h, agg, wuh, wua, bupd, ::Val{NF}, ::Val{NM}) where {NF,NM}
    hterms = [:(su += h[(v - 1) * NF + $f] * wuh[($f - 1) * NF + o]) for f in 1:NF]
    aterms = [:(su += agg[(v - 1) * NM + $k] * wua[($k - 1) * NF + o]) for k in 1:NM]
    return quote
        @inbounds begin
            o = mod(idx - 1, NF) + 1
            v = div(idx - 1, NF) + 1
            su = bupd[o]
            $(hterms...)
            $(aterms...)
            hout[idx] = max(su, 0.0)
        end
        return nothing
    end
end

# the tuned steps with the two unrolled bodies
function ez_mpnn_unrolled_steps(backend, a, d, dst)
    nn, nf, nm = a.nn, a.nf, a.nm
    vf, vm = Val(Int(nf)), Val(Int(nm))
    a1 = (a.asrc, a.adst, a.h, a.wsrc, a.wdst, vf, nm)
    s1 = (d.asrc, d.adst, d.h, d.wsrc, d.wdst, nothing, nothing)
    a3 = (a.hout, a.h, a.agg, a.wuh, a.wua, a.bupd, vf, vm)
    s3 = (d.hout, d.h, d.agg, d.wuh, d.wua, d.bupd, nothing, nothing)
    t = ez_mpnn_tuned_steps(backend, a, d, dst)
    return (("projections", () -> ez_primal(backend, ez_mpnn1_u, nn * nm, a1)), t[2], t[3],
            ("adjoint of update", () -> ez_adjoint(backend, ez_mpnn3_u, nn * nf, a3, s3)), t[5], t[6],
            ("adjoint of projections", () -> ez_adjoint(backend, ez_mpnn1_u, nn * nm, a1, s1)))
end
ez_mpnn_unrolled_gradient!(backend, a, d, dst) = (foreach(s -> s[2](), ez_mpnn_unrolled_steps(backend, a, d, dst)); nothing)

# ---------------------------------------------------------------- mg2d_poisson: sweeps, residual, restriction, zero, correction, norm
@inline function ez_point(idx, n, ld, o)
    i = mod(idx - 1, n) + 1
    j = div(idx - 1, n) + 1
    return o + j * ld + i + 1
end

@inline function ez_smooth(idx, dst, src, f, n, ld, o, hh)
    p = ez_point(idx, n, ld, o)
    @inbounds dst[p] = 0.2 * src[p] + 0.2 * (src[p - 1] + src[p + 1] + src[p - ld] + src[p + ld] + hh * f[p])
    return nothing
end

@inline function ez_resid(idx, r, u, f, n, ld, o, hh)
    p = ez_point(idx, n, ld, o)
    @inbounds r[p] = f[p] - (4.0 * u[p] - (u[p - 1] + u[p + 1] + u[p - ld] + u[p + ld])) / hh
    return nothing
end

@inline function ez_restrict(idx, f, r, nc, ldc, oc, ld, o)
    i = mod(idx - 1, nc) + 1
    j = div(idx - 1, nc) + 1
    q = oc + j * ldc + i + 1
    pf = o + (2 * j) * ld + 2 * i + 1
    @inbounds f[q] = 0.0625 * (r[pf - ld - 1] + r[pf - ld + 1] + r[pf + ld - 1] + r[pf + ld + 1]) + 0.125 * (r[pf - 1] + r[pf + 1] + r[pf - ld] + r[pf + ld]) + 0.25 * r[pf]
    return nothing
end

@inline function ez_zero(idx, u, n, ld, o)
    @inbounds u[ez_point(idx, n, ld, o)] = 0.0
    return nothing
end

@inline function ez_correct(idx, t, u, n, ld, o, ldc, oc)
    i = mod(idx - 1, n) + 1
    j = div(idx - 1, n) + 1
    p = o + j * ld + i + 1
    ic0 = div(i, 2)
    ic1 = div(i + 1, 2)
    jc0 = div(j, 2)
    jc1 = div(j + 1, 2)
    @inbounds t[p] = u[p] + 0.25 * (u[oc + jc0 * ldc + ic0 + 1] + u[oc + jc0 * ldc + ic1 + 1] + u[oc + jc1 * ldc + ic0 + 1] + u[oc + jc1 * ldc + ic1 + 1])
    return nothing
end

@inline function ez_resnorm(idx, r, nrm, u, f, n, ld, o, hh)
    p = ez_point(idx, n, ld, o)
    @inbounds res = f[p] - (4.0 * u[p] - (u[p - 1] + u[p + 1] + u[p - ld] + u[p + ld])) / hh
    @inbounds r[p] = res
    ez_add!(nrm, res * res)
    return nothing
end
# an atomic add on the device, a plain add on the host
@inline ez_add!(a::Array, v) = (a[1] += v; nothing)
@inline ez_add!(a, v) = (CUDA.@atomic a[1] += v; nothing)

# The loops of one call in execution order, as (body, trip count, arguments, shadows).
function ez_mg_loops(a, d, nlev = 8)
    u, f, r, t = a.u, a.f, a.r, a.t
    du, df, dr, dt = d.u, d.f, d.r, d.t
    n = [a.nf]
    for _ in 2:nlev
        push!(n, div(n[end] - 1, 2))
    end
    ld = n .+ 2
    o = [0]
    for l in 1:nlev-1
        push!(o, o[end] + ld[l]^2)
    end
    hh = [1.0 / ((a.nf + 1) * (a.nf + 1))]
    for _ in 2:nlev
        push!(hh, hh[end] * 4.0)
    end
    loops = Any[]
    add(body, m, args, shadows) = push!(loops, (body, m, args, shadows))
    smooth(dst, ddst, src, dsrc, l) = add(ez_smooth, n[l]^2, (dst, src, f, n[l], ld[l], o[l], hh[l]), (ddst, dsrc, df, nothing, nothing, nothing, nothing))
    pairs(l, count) = for _ in 1:count
        smooth(t, dt, u, du, l)
        smooth(u, du, t, dt, l)
    end
    zero(l) = add(ez_zero, n[l]^2, (u, n[l], ld[l], o[l]), (du, nothing, nothing, nothing))
    for _ in 1:a.ncyc
        for l in 1:nlev-1
            l > 1 && zero(l)
            pairs(l, a.npre)
            add(ez_resid, n[l]^2, (r, u, f, n[l], ld[l], o[l], hh[l]), (dr, du, df, nothing, nothing, nothing, nothing))
            add(ez_restrict, n[l+1]^2, (f, r, n[l+1], ld[l+1], o[l+1], ld[l], o[l]), (df, dr, nothing, nothing, nothing, nothing, nothing))
        end
        zero(nlev)
        pairs(nlev, a.ncs)
        for l in nlev-1:-1:1
            add(ez_correct, n[l]^2, (t, u, n[l], ld[l], o[l], ld[l+1], o[l+1]), (dt, du, nothing, nothing, nothing, nothing, nothing))
            smooth(u, du, t, dt, l)
            pairs(l, a.npost)
        end
    end
    add(ez_resnorm, n[1]^2, (r, a.nrm, u, f, n[1], ld[1], o[1], hh[1]), (dr, d.nrm, du, df, nothing, nothing, nothing, nothing))
    return loops
end

function ez_mg_gradient!(backend, a, d)
    fill!(a.nrm, 0.0)
    loops = ez_mg_loops(a, d)
    for i in 1:length(loops)-1
        body, m, args, _ = loops[i]
        ez_primal(backend, body, m, args)
    end
    # the adjoint of the last loop computes r and nrm and propagates their seeds
    for i in length(loops):-1:1
        body, m, args, shadows = loops[i]
        ez_adjoint(backend, body, m, args, shadows)
    end
    # nrm was set to zero at the start of the kernel: the seed of nrm does not go further
    fill!(d.nrm, 0.0)
    return nothing
end

# ---------------------------------------------------------------- mlp3: three dense layers, one thread for each output of a layer
@inline function ez_dense_tanh(j, h, x, w, b, nout, nin)
    @inbounds s = b[j]
    for i = 1:nin
        @inbounds s += w[(i - 1) * nout + j] * x[i]
    end
    @inbounds h[j] = tanh(s)
    return nothing
end

@inline function ez_dense(j, y, x, w, b, nout, nin)
    @inbounds s = b[j]
    for i = 1:nin
        @inbounds s += w[(i - 1) * nout + j] * x[i]
    end
    @inbounds y[j] = s
    return nothing
end

function ez_mlp3_gradient!(backend, a, d)
    n0, n1, n2, n3 = a.n0, a.n1, a.n2, a.n3
    a1 = (a.h1, a.x, a.w1, a.b1, n1, n0); s1 = (d.h1, d.x, d.w1, d.b1, nothing, nothing)
    a2 = (a.h2, a.h1, a.w2, a.b2, n2, n1); s2 = (d.h2, d.h1, d.w2, d.b2, nothing, nothing)
    a3 = (a.y, a.h2, a.w3, a.b3, n3, n2); s3 = (d.y, d.h2, d.w3, d.b3, nothing, nothing)
    ez_primal(backend, ez_dense_tanh, n1, a1)
    ez_primal(backend, ez_dense_tanh, n2, a2)
    ez_adjoint(backend, ez_dense, n3, a3, s3)
    ez_adjoint(backend, ez_dense_tanh, n2, a2, s2)
    ez_adjoint(backend, ez_dense_tanh, n1, a1, s1)
    return nothing
end

# ---------------------------------------------------------------- transformer_block: the eleven loops of the kernel
@inline function ez_ln_stats(t, mu, rs, x, d)
    sm = 0.0
    for c = 1:d
        @inbounds sm += x[(t - 1) * d + c]
    end
    mean1 = sm / d
    sv = 0.0
    for c = 1:d
        @inbounds sv += (x[(t - 1) * d + c] - mean1) * (x[(t - 1) * d + c] - mean1)
    end
    @inbounds mu[t] = mean1
    @inbounds rs[t] = 1.0 / sqrt(sv / d + 0.00001)
    return nothing
end

@inline function ez_ln_apply(idx, xn, x, mu, rs, gam, bet, d)
    c = mod(idx - 1, d) + 1
    t = div(idx - 1, d) + 1
    @inbounds xn[idx] = (x[idx] - mu[t]) * rs[t] * gam[c] + bet[c]
    return nothing
end

@inline function ez_qkv(idx, qkv, xn1, wqkv, bqkv, d, d3)
    o = mod(idx - 1, d3) + 1
    t = div(idx - 1, d3) + 1
    @inbounds sq = bqkv[o]
    for c = 1:d
        @inbounds sq += xn1[(t - 1) * d + c] * wqkv[(c - 1) * d3 + o]
    end
    @inbounds qkv[idx] = sq
    return nothing
end

@inline function ez_scores(idx, sc, qkv, scale, tt, d, dh, d3)
    u = mod(idx - 1, tt) + 1
    t = mod(div(idx - 1, tt), tt) + 1
    h = div(idx - 1, tt * tt) + 1
    ss = 0.0
    for c = 1:dh
        @inbounds ss += qkv[(t - 1) * d3 + (h - 1) * dh + c] * qkv[(u - 1) * d3 + d + (h - 1) * dh + c]
    end
    @inbounds sc[idx] = exp(ss * scale)
    return nothing
end

@inline function ez_den(idx, den, sc, tt)
    sd = 0.0
    for u = 1:tt
        @inbounds sd += sc[(idx - 1) * tt + u]
    end
    @inbounds den[idx] = sd
    return nothing
end

@inline function ez_att(idx, att, sc, qkv, den, tt, d, dh, d3)
    c = mod(idx - 1, d) + 1
    t = div(idx - 1, d) + 1
    h = div(c - 1, dh) + 1
    sa = 0.0
    for u = 1:tt
        @inbounds sa += sc[((h - 1) * tt + t - 1) * tt + u] * qkv[(u - 1) * d3 + 2 * d + c]
    end
    @inbounds att[idx] = sa / den[(h - 1) * tt + t]
    return nothing
end

@inline function ez_proj(idx, x2, x, att, wo, bo, d)
    o = mod(idx - 1, d) + 1
    t = div(idx - 1, d) + 1
    @inbounds sp = bo[o] + x[idx]
    for c = 1:d
        @inbounds sp += att[(t - 1) * d + c] * wo[(c - 1) * d + o]
    end
    @inbounds x2[idx] = sp
    return nothing
end

@inline function ez_ffn_in(idx, hmid, xn2, w1, bf1, d, dff)
    f = mod(idx - 1, dff) + 1
    t = div(idx - 1, dff) + 1
    @inbounds sh = bf1[f]
    for c = 1:d
        @inbounds sh += xn2[(t - 1) * d + c] * w1[(c - 1) * dff + f]
    end
    @inbounds hmid[idx] = 0.5 * sh * (1.0 + tanh(0.7978845608028654 * (sh + 0.044715 * sh * sh * sh)))
    return nothing
end

@inline function ez_ffn_out(idx, y, x2, hmid, w2, bf2, d, dff)
    o = mod(idx - 1, d) + 1
    t = div(idx - 1, d) + 1
    @inbounds sy = bf2[o] + x2[idx]
    for f = 1:dff
        @inbounds sy += hmid[(t - 1) * dff + f] * w2[(f - 1) * d + o]
    end
    @inbounds y[idx] = sy
    return nothing
end

function ez_transformer_gradient!(backend, a, g)
    tt, d, nh, dff = a.tt, a.d, a.nh, a.dff
    d3 = 3 * d
    dh = div(d, nh)
    scale = 1.0 / sqrt(dh * 1.0)
    N = nothing
    loops = (
        (ez_ln_stats, tt, (a.mu1, a.rs1, a.x, d), (g.mu1, g.rs1, g.x, N)),
        (ez_ln_apply, tt * d, (a.xn1, a.x, a.mu1, a.rs1, a.gam1, a.bet1, d), (g.xn1, g.x, g.mu1, g.rs1, g.gam1, g.bet1, N)),
        (ez_qkv, tt * d3, (a.qkv, a.xn1, a.wqkv, a.bqkv, d, d3), (g.qkv, g.xn1, g.wqkv, g.bqkv, N, N)),
        (ez_scores, nh * tt * tt, (a.sc, a.qkv, scale, tt, d, dh, d3), (g.sc, g.qkv, N, N, N, N, N)),
        (ez_den, nh * tt, (a.den, a.sc, tt), (g.den, g.sc, N)),
        (ez_att, tt * d, (a.att, a.sc, a.qkv, a.den, tt, d, dh, d3), (g.att, g.sc, g.qkv, g.den, N, N, N, N)),
        (ez_proj, tt * d, (a.x2, a.x, a.att, a.wo, a.bo, d), (g.x2, g.x, g.att, g.wo, g.bo, N)),
        (ez_ln_stats, tt, (a.mu2, a.rs2, a.x2, d), (g.mu2, g.rs2, g.x2, N)),
        (ez_ln_apply, tt * d, (a.xn2, a.x2, a.mu2, a.rs2, a.gam2, a.bet2, d), (g.xn2, g.x2, g.mu2, g.rs2, g.gam2, g.bet2, N)),
        (ez_ffn_in, tt * dff, (a.hmid, a.xn2, a.w1, a.bf1, d, dff), (g.hmid, g.xn2, g.w1, g.bf1, N, N)),
        (ez_ffn_out, tt * d, (a.y, a.x2, a.hmid, a.w2, a.bf2, d, dff), (g.y, g.x2, g.hmid, g.w2, g.bf2, N, N)),
    )
    for i in 1:length(loops)-1
        ez_primal(backend, loops[i][1], loops[i][2], loops[i][3])
    end
    for i in length(loops):-1:1
        ez_adjoint(backend, loops[i]...)
    end
    return nothing
end

ez_gradient!(kernel, backend, a, d) = kernel == "mpnn_gather" ? ez_mpnn_gradient!(backend, a, d) : kernel == "mg2d_poisson" ? ez_mg_gradient!(backend, a, d) :
                                      kernel == "mlp3" ? ez_mlp3_gradient!(backend, a, d) : kernel == "transformer_block" ? ez_transformer_gradient!(backend, a, d) : error("unknown kernel $kernel")
