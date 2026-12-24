# reactant_variant.jl: the Reactant form of the gradient of each loop kernel. Needs tensor_forms.jl and problem.jl.
# The gradient is that of sum(seed .* output) over the outputs, with respect to the arrays of cmp_gradients(kernel).

# (gradient function, arguments on the host). The function takes the differentiated arrays first.
function rx_problem(kernel, args, seeds)
    a = Dict(args)
    xs = Tuple(a[n] for n in cmp_gradients(kernel))
    cs = Tuple(seeds[n] for n in cmp_outputs(kernel))
    if kernel == "mpnn_gather"
        nn, nf, nm = a[:nn], a[:nf], a[:nm]
        dst = reduce(vcat, [fill(v, a[:rowptr][v+1] - a[:rowptr][v]) for v in 1:nn])
        loss = (h, ef, wsrc, wdst, wedge, bmsg, wuh, wua, bupd, sasrc, sadst, sagg, shout, src, dst) -> begin
            asrc, adst, agg, hout = tf_mpnn(h, ef, wsrc, wdst, wedge, bmsg, wuh, wua, bupd, src, dst, nn, nf, nm)
            sum(asrc .* sasrc) + sum(adst .* sadst) + sum(agg .* sagg) + sum(hout .* shout)
        end
        idx = (a[:src], dst)
    elseif kernel == "mg2d_poisson"
        nf, ncyc, npre, npost, ncs = a[:nf], a[:ncyc], a[:npre], a[:npost], a[:ncs]
        loss = (u, f, r, t, su, sf, sr, st, sn) -> begin
            u2, f2, r2, t2, nrm = tf_mg2d(u, f, r, t, nf, ncyc, npre, npost, ncs)
            sum(u2 .* su) + sum(f2 .* sf) + sum(r2 .* sr) + sum(t2 .* st) + nrm * sum(sn)
        end
        idx = ()
    elseif kernel == "mlp3"
        n0, n1, n2, n3 = a[:n0], a[:n1], a[:n2], a[:n3]
        loss = (x, w1, b1, w2, b2, w3, b3, s1, s2, sy) -> begin
            h1, h2, y = tf_mlp3(x, w1, b1, w2, b2, w3, b3, n0, n1, n2, n3)
            sum(h1 .* s1) + sum(h2 .* s2) + sum(y .* sy)
        end
        idx = ()
    elseif kernel == "transformer_block"
        tt, d, nh, dff = a[:tt], a[:d], a[:nh], a[:dff]
        loss = (x, gam1, bet1, wqkv, bqkv, wo, bo, gam2, bet2, w1, bf1, w2, bf2, seed...) -> begin
            out = tf_transformer(x, gam1, bet1, wqkv, bqkv, wo, bo, gam2, bet2, w1, bf1, w2, bf2, tt, d, nh, dff)
            sum(map((o, s) -> sum(o .* s), out, seed))
        end
        idx = ()
    else
        error("unknown kernel $kernel")
    end
    return loss, xs, cs, idx
end

rx_gradient(loss, ::Val{NX}, v...) where {NX} = Enzyme.gradient(Enzyme.Reverse, Const(loss), v[1:NX]..., map(Const, v[NX+1:end])...)[1:NX]
