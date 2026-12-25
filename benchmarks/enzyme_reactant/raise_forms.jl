# raise_forms.jl: the CUDA.jl kernels of enzyme_ports.jl, unchanged, as the input of Reactant. Needs enzyme_ports.jl and problem.jl.
# Reactant traces the host function below. Each @cuda launch in it becomes part of the program that Reactant compiles and differentiates.
#   form "direct"  the kernels of the direct port (one kernel for each loop of the STADE kernel)
#   form "tuned"   mpnn_gather only: the tuned port (messages are one thread for each edge, scatter with CUDA.@atomic)
#   form "fixedblock"  the direct port with one change: the thread index uses the literal block size 256 in place of blockDim().x.
#                      Call rk_fixed_block() at top level before the program is traced. Raising refuses the unchanged mg2d_poisson,
#                      and the unchanged mlp3 and transformer_block at full size.
#   form "hostsum"     mg2d_poisson only: "fixedblock", and the last loop writes r without its atomic sum. The norm is a sum of r outside
#                      the kernels. Raising keeps one term of the atomic sum, so the norm and the gradient are wrong without this change.

# 256 is the threads value of ez_primal
rk_fixed_block() = @eval @inline ez_tid() = (blockIdx().x - 1) * 256 + threadIdx().x

rk_run!(loops) = (foreach(l -> ez_primal(:cuda, l[1], l[2], l[3]), loops); nothing)

function rk_forward!(::Val{:mpnn_gather}, ::Union{Val{:direct},Val{:fixedblock}}, p, extra)
    nn, nf, nm = p.nn, p.nf, p.nm
    ez_primal(:cuda, ez_mpnn1, nn * nm, (p.asrc, p.adst, p.h, p.wsrc, p.wdst, nf, nm))
    ez_primal(:cuda, ez_mpnn2, nn * nm, (p.agg, p.asrc, p.adst, p.ef, p.src, p.rowptr, p.wedge, p.bmsg, nm))
    ez_primal(:cuda, ez_mpnn3, nn * nf, (p.hout, p.h, p.agg, p.wuh, p.wua, p.bupd, nf, nm))
    return nothing
end

# extra: (dst,), the receiver of each edge
function rk_forward!(::Val{:mpnn_gather}, ::Val{:tuned}, p, extra)
    nn, nf, nm = p.nn, p.nf, p.nm
    ne = length(p.src)
    dst = extra[1]
    ez_primal(:cuda, ez_mpnn1_t, nn * nm, (p.asrc, p.adst, p.h, p.wsrc, p.wdst, Val(Int(nf)), nm))
    ez_primal(:cuda, ez_clear, nn * nm, (p.agg,))
    ez_primal(:cuda, ez_message, ne * nm, (p.agg, p.asrc, p.adst, p.ef, p.src, dst, p.wedge, p.bmsg, nm))
    ez_primal(:cuda, ez_mpnn3_t, nn * nf, (p.hout, p.h, p.agg, p.wuh, p.wua, p.bupd, Val(Int(nf)), Val(Int(nm))))
    return nothing
end

function rk_forward!(::Val{:mg2d_poisson}, ::Union{Val{:direct},Val{:fixedblock}}, p, extra)
    fill!(p.nrm, 0.0)
    # p also stands for the shadows: rk_run! reads only the body, the trip count and the arguments
    rk_run!(ez_mg_loops(p, p))
    return nothing
end

function rk_forward!(::Val{:mg2d_poisson}, ::Val{:hostsum}, p, extra)
    fill!(p.nrm, 0.0)
    loops = ez_mg_loops(p, p)
    rk_run!(loops[1:end-1])
    _, m, args, _ = loops[end]
    r, _, u, f, n, ld, o, hh = args
    ez_primal(:cuda, ez_resid, m, (r, u, f, n, ld, o, hh))
    # grid 1 is at the start of r, and its frame holds zeros
    p.nrm .= sum(abs2, r[1:ld*ld])
    return nothing
end

function rk_forward!(::Val{:mlp3}, ::Union{Val{:direct},Val{:fixedblock}}, p, extra)
    n0, n1, n2, n3 = p.n0, p.n1, p.n2, p.n3
    ez_primal(:cuda, ez_dense_tanh, n1, (p.h1, p.x, p.w1, p.b1, n1, n0))
    ez_primal(:cuda, ez_dense_tanh, n2, (p.h2, p.h1, p.w2, p.b2, n2, n1))
    ez_primal(:cuda, ez_dense, n3, (p.y, p.h2, p.w3, p.b3, n3, n2))
    return nothing
end

# the eleven loops of ez_transformer_gradient!, primal only
function rk_forward!(::Val{:transformer_block}, ::Union{Val{:direct},Val{:fixedblock}}, p, extra)
    tt, d, nh, dff = p.tt, p.d, p.nh, p.dff
    d3 = 3 * d
    dh = div(d, nh)
    scale = 1.0 / sqrt(dh * 1.0)
    ez_primal(:cuda, ez_ln_stats, tt, (p.mu1, p.rs1, p.x, d))
    ez_primal(:cuda, ez_ln_apply, tt * d, (p.xn1, p.x, p.mu1, p.rs1, p.gam1, p.bet1, d))
    ez_primal(:cuda, ez_qkv, tt * d3, (p.qkv, p.xn1, p.wqkv, p.bqkv, d, d3))
    ez_primal(:cuda, ez_scores, nh * tt * tt, (p.sc, p.qkv, scale, tt, d, dh, d3))
    ez_primal(:cuda, ez_den, nh * tt, (p.den, p.sc, tt))
    ez_primal(:cuda, ez_att, tt * d, (p.att, p.sc, p.qkv, p.den, tt, d, dh, d3))
    ez_primal(:cuda, ez_proj, tt * d, (p.x2, p.x, p.att, p.wo, p.bo, d))
    ez_primal(:cuda, ez_ln_stats, tt, (p.mu2, p.rs2, p.x2, d))
    ez_primal(:cuda, ez_ln_apply, tt * d, (p.xn2, p.x2, p.mu2, p.rs2, p.gam2, p.bet2, d))
    ez_primal(:cuda, ez_ffn_in, tt * dff, (p.hmid, p.xn2, p.w1, p.bf1, d, dff))
    ez_primal(:cuda, ez_ffn_out, tt * d, (p.y, p.x2, p.hmid, p.w2, p.bf2, d, dff))
    return nothing
end

# v: the NX differentiated arrays, the NS seeds (order of cmp_outputs), the NR other arrays, then the extra arrays of the form
function rk_value(kernel, form, ::Val{NAMES}, scalars, outs, ::Val{NX}, ::Val{NS}, ::Val{NR}, v...) where {NAMES,NX,NS,NR}
    arrays = (ntuple(i -> v[i], Val(NX))..., ntuple(i -> v[NX+NS+i], Val(NR))...)
    seeds = ntuple(i -> v[NX+i], Val(NS))
    extra = v[NX+NS+NR+1:end]
    # the kernels write into copies, so the arguments stay as they are
    p = merge(scalars, NamedTuple{NAMES}(map(copy, arrays)))
    rk_forward!(kernel, form, p, extra)
    return sum(map((n, s) -> sum(getfield(p, n) .* s), outs, seeds))
end

# (loss, differentiated host arrays, other host arrays), the shape that rx_gradient takes
function rk_problem(kernel, form, args, seeds)
    a = Dict(args)
    wrt = cmp_gradients(kernel)
    outs = Tuple(cmp_outputs(kernel))
    rest = [n for (n, v) in args if v isa AbstractArray && !(n in wrt)]
    scalars = NamedTuple(n => v for (n, v) in args if !(v isa AbstractArray))
    extra = form == "tuned" ? (reduce(vcat, [fill(v, a[:rowptr][v+1] - a[:rowptr][v]) for v in 1:a[:nn]]),) : ()
    names, nx, ns, nr = Val(Tuple(vcat(wrt, rest))), Val(length(wrt)), Val(length(outs)), Val(length(rest))
    k, f = Val(Symbol(kernel)), Val(Symbol(form))
    loss = (v...) -> rk_value(k, f, names, scalars, outs, nx, ns, nr, v...)
    xs = Tuple(a[n] for n in wrt)
    cs = (Tuple(seeds[n] for n in outs)..., Tuple(a[n] for n in rest)..., extra...)
    return loss, xs, cs
end
