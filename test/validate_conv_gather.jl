include(joinpath(@__DIR__, "sabotage_run.jl"))
# ==================== validate_conv_gather.jl =====================
# Checks the opt-in route STADE_CONV_GATHER=1 / the stade_gpu keyword `conv_gather` (v0.6.65): the forward twin of a convolution reads the weights with a linear index and the
# input through a table of window offsets that each block builds in shared memory (see cgen_gather_prepare in src/STADE.jl).
#
#   julia validate_conv_gather.jl           units, end to end, sabotage
#   validate_conv_gather(; phases = (:units, :end))
#
#   - cgen_gather_affine: the sum shapes it accepts (checked by evaluating both sides) and the shapes it refuses (a product of two targets, a target inside a function call);
#   - cgen_gather_prepare on the descriptors of a convolution and of a skip convolution (two segments): the plan has one A index and one table for each segment; a weight layout whose
#     coefficients are not the strides of the nest refuses the A rewrite and keeps the table; an input index whose channel coefficient reads the column refuses the table and keeps
#     the A rewrite; the emitted size of shared memory grows by one table per segment (9 offsets x the tile width x 8 bytes) and the tile counts do not change;
#   - end to end on the CPU shim: with the gather on, every twin of the plan (the 64 x 64 tile, the tiles of 16 and 32 rows or columns, the tile of 32 x 32) reads a table, the outputs
#     agree with the twins without it (to 1e-12) and with the plain kernel, the shim reports no conflict and the outputs are not all zero;
#   - the keyword: false with the variable on is the default plan; true with the variable off is the gather plan; the default plan is the same text as the keyword false; with precision
#     Float32 the gather is off (the tables are Float64 integers: a Float32 cannot hold an index of 2^24 or more).
# SABOTAGE edits of the generator, each of which one check must catch. Four guards have no entry because the code cannot reach them: the test that the channel stride is the window size
# (it holds by construction of the nest), the test that no raw k is left in an index (every k of an index sits in a decode atom), the test that the rest of the B index reads only the
# parameters, the column and the window offsets (the classification of the operands has refused any other variable before), and the 48 KB limit of the tables (the largest tile with
# its two tables takes 26 KB).

isdefined(Main, :STADE) || include(joinpath(@__DIR__, "..", "src", "STADE.jl"))
isdefined(Main, :conv_sources) || include(joinpath(@__DIR__, "validate_conv_contraction.jl"))
using Random

# a convolution whose weights are stored in the order [oc][ky][kx][ci]: the weight index is not linear in the flat index of the window and the channel
const CG_W2 = """function cgw(img, w1, b1, a1, n, c0, c)
    for i1 = 1:c * n * n
        px1 = mod(i1 - 1, n) + 1
        py1 = mod(div(i1 - 1, n), n) + 1
        oc1 = div(i1 - 1, n * n) + 1
        s1 = b1[oc1]
        for ci = 1:c0
            for ky = 1:3
                for kx = 1:3
                    yy = min(max(py1 + ky - 2, 1), n)
                    xx = min(max(px1 + kx - 2, 1), n)
                    s1 += w1[(((oc1 - 1) * 3 + ky - 1) * 3 + kx - 1) * c0 + ci] * img[((ci - 1) * n + yy - 1) * n + xx]
                end
            end
        end
        a1[i1] = max(s1, 0.0)
    end
    return nothing
end"""
# the same, with the window stored column first: every coefficient of the weight index is a whole number, and none is the stride of its loop
const CG_W3 = replace(replace(CG_W2, "function cgw(" => "function cgx("), "w1[(((oc1 - 1) * 3 + ky - 1) * 3 + kx - 1) * c0 + ci]" => "w1[((oc1 - 1) * c0 + ci - 1) * 9 + (kx - 1) * 3 + ky]")
function cg_wargs(sd; n = 9, c0 = 3, c = 5)
    r = Random.Xoshiro(sd)
    return Any[STADE.val_randn(r, c0 * n * n), STADE.val_randn(r, 9 * c * c0), STADE.val_randn(r, c), zeros(c * n * n), n, c0, c]
end

# one run of the plan through the shim, with the variable and the keyword as given
function cg_run(src, entry, args, contraction; gather = nothing)
    old = get(ENV, "STADE_CONV_GATHER", nothing)
    try
        ENV["STADE_CONV_GATHER"] = gather === nothing ? "0" : gather ? "1" : "0"
        return con_run(src, entry, args, contraction)
    finally
        old === nothing ? delete!(ENV, "STADE_CONV_GATHER") : (ENV["STADE_CONV_GATHER"] = old)
    end
end
cg_text(r) = join(string.(r.plan.kernels), "\n")
# the twin kernels of a plan (the tile kernels of the convolution)
cg_twins(r) = [k for k in r.plan.kernels if k.head === :function && occursin(r"_t!$", string(k.args[1].args[1]))]

# the descriptor of the convolution of a source, from the plain kernel as the contraction pass reads it (before the @inbounds block)
function cg_desc(src)
    plan = STADE.stade_gpu(Meta.parse(src), STADE.cgen_backend_cuda(); warp_atomics = false, shared_private = false, inbounds = false, split_reduce = 0, contraction = 0)
    for k in plan.kernels
        k.head === :function || continue
        d = STADE.cgen_contraction_kernel(k; cmin = 1)
        d !== nothing && get(d, :convk, false) && return d
    end
    return nothing
end

# both sides of `e = sum(coef * target) + rest` evaluated at random values of the symbols
function cg_eval_affine(e, targets, free)
    r = Random.Xoshiro(7)
    aff = STADE.cgen_gather_affine(e, targets)
    aff === nothing && return nothing
    ok = true
    for _ in 1:20
        vals = Dict{Symbol,Int}(s => rand(r, 1:9) for s in vcat(targets, free))
        ev(x) = x isa Symbol ? vals[x] : x isa Expr ? (x.head === :call ? getfield(Base, x.args[1] === :div ? :div : x.args[1])(map(ev, x.args[2:end])...) : error("head")) : x
        lhs = ev(e)
        rhs = sum(ev(aff[1][j]) * vals[targets[j]] for j in eachindex(targets)) + ev(aff[2])
        ok &= lhs == rhs
    end
    return ok
end

function cg_unit_checks()
    bad = 0
    check(ok, msg) = (println(rpad(ok ? "ok" : "FAIL", 6), msg); ok || (bad += 1))
    P(s) = Meta.parse(s)
    T2 = [:g1, :g2]
    check(cg_eval_affine(P("(((g1 - 1) * s + h) - 1) * s + w"), [:g1], [:s, :h, :w]) === true, "affine: nested sums and products with the target at the lowest level")
    check(cg_eval_affine(P("((q + g1) - 1) * 9 + (g2 - 1) * 3"), T2, [:q]) === true, "affine: two targets with literal coefficients")
    check(cg_eval_affine(P("a - (g1 - 2) * b"), [:g1], [:a, :b]) === true, "affine: a difference with the target on the right")
    check(cg_eval_affine(P("-(g1 + a)"), [:g1], [:a]) === nothing, "affine: a unary minus is refused (no rule for it)")
    check(STADE.cgen_gather_affine(P("g1 * g2"), T2) === nothing, "affine: a product of two targets is refused")
    check(STADE.cgen_gather_affine(P("min(g1, 4) + a"), [:g1]) === nothing, "affine: a target inside a function call is refused")
    check(STADE.cgen_gather_affine(P("div(g1, 2) + 1"), [:g1]) === nothing, "affine: a target in a division is refused")
    check(STADE.cgen_gather_affine(P("g1 * (g2 + 1)"), T2) === nothing, "affine: a product whose factors both mention a target is refused")
    r0 = STADE.cgen_gather_affine(P("a + b"), [:g1])
    check(r0 !== nothing && r0[1] == Any[0] && r0[2] == P("a + b"), "affine: an expression without the target is all rest")
    # ---- the plan of a convolution and of a skip convolution
    S = conv_sources(flag = true)
    d1 = cg_desc(S.fwd)
    p1 = d1 === nothing ? nothing : STADE.cgen_gather_prepare(d1)
    check(p1 !== nothing && p1.a !== nothing && p1.b !== nothing && length(p1.a) == 1 && length(p1.b) == 1 && p1.b[1].T == 9, "plan: the convolution has one weight index and one table of 9 offsets")
    ds = cg_desc(SKIP_SRC)
    ps = ds === nothing ? nothing : STADE.cgen_gather_prepare(ds)
    check(ps !== nothing && length(ps.a) == 2 && length(ps.b) == 2 && all(t -> t.T == 9, ps.b), "plan: the skip convolution has two weight indices and two tables")
    if ps !== nothing && d1 !== nothing
        # the weight index of a segment is the old one with the decode replaced: at k = 1 (the first channel and window offset) it is the same value
        loc = Dict(:oc => 3, :c1 => 4, :c2 => 5, :n => 6, :n2 => 3, :__ct_kf => 1)
        ev(x) = x isa Symbol ? loc[x] : x isa Expr ? getfield(Base, x.args[1])(map(ev, x.args[2:end])...) : x
        old = ev(ds.A.segs[1].idx); new = ev(ps.a[1])
        check(old == new, "plan: the first weight index at k = 1 reads the old element ($old, $new)")
        loc[:__ct_kf] = 11
        check(ev(ds.A.segs[1].idx) == ev(ps.a[1]), "plan: the first weight index at k = 11 reads the old element")
        loc[:__ct_kf] = 5
        check(ev(ds.A.segs[2].idx) == ev(ps.a[2]), "plan: the second weight index at k = 5 reads the old element")
    end
    # a weight layout that is not linear in k keeps the table only
    dw = cg_desc(CG_W2)
    pw = dw === nothing ? nothing : STADE.cgen_gather_prepare(dw)
    check(pw !== nothing && pw.a === nothing && pw.b !== nothing, "plan: weights stored as [oc][ky][kx][ci] keep no linear index and keep the table")
    dx = cg_desc(CG_W3)
    px3 = dx === nothing ? nothing : STADE.cgen_gather_prepare(dx)
    check(px3 !== nothing && px3.a === nothing && px3.b !== nothing, "plan: weights with whole-number coefficients that are not the strides keep no linear index")
    # a channel coefficient that reads the column keeps the weights only
    if d1 !== nothing
        at = d1.cnest[1][1].atom; px = d1.colpre[1].args[1]
        d2 = merge(d1, (B = merge(d1.B, (idx = Expr(:call, :+, d1.B.idx, Expr(:call, :*, at, px)),)),))
        p2 = STADE.cgen_gather_prepare(d2)
        check(p2 !== nothing && p2.b === nothing && p2.a !== nothing, "plan: a channel coefficient that reads the column keeps the weight index and drops the table")
        # no nest information: no plan
        check(STADE.cgen_gather_prepare(merge(d1, (cnest = Any[],))) === nothing && STADE.cgen_gather_prepare(merge(d1, (colpre = Any[],))) === nothing, "plan: no nest, or no variable derived from the column, gives no plan")
        # a reversed loop gives no plan
        rv = Any[merge(l, (rev = true,)) for l in d1.cnest[1]]
        check(STADE.cgen_gather_prepare(merge(d1, (cnest = Any[rv],))) === nothing, "plan: a reversed nest gives no plan")
    end
    # ---- the emitted kernel: one table of 9 x TN doubles more for each segment, the same tile counts
    for (label, d, nseg) in (("convolution", d1, 1), ("skip convolution", ds, 2))
        d === nothing && continue
        e0 = STADE.cgen_contraction_emit(d; cmin = 64); e1 = STADE.cgen_contraction_emit(d; cmin = 64, gather = true)
        check(e1.shmem - e0.shmem == 8 * 9 * 64 * nseg, "$label: the shared memory grows by $nseg table(s) of 9 x 64 doubles ($(e1.shmem - e0.shmem) bytes)")
        check(e1.cond == e0.cond && e1.want == e0.want && e1.okt == e0.okt && e1.can == e0.can, "$label: the conditions that choose the twin are the same with the gather")
        n16 = STADE.cgen_contraction_emit(d; cmin = 64, bn = 16); n16g = STADE.cgen_contraction_emit(d; cmin = 64, bn = 16, gather = true)
        check(n16g.shmem - n16.shmem == 8 * 9 * 16 * nseg, "$label: a tile of 16 columns grows by tables of 16 columns")
        check(!occursin("unsafe_trunc", string(e0.kdef)) && occursin("unsafe_trunc", string(e1.kdef)), "$label: the table is read only with the gather")
    end
    return bad
end

function cg_end_checks()
    bad = 0
    check(ok, msg) = (println(rpad(ok ? "ok" : "FAIL", 6), msg); ok || (bad += 1))
    S = conv_sources(flag = true)
    cases = Any[("convolution n=10 c0=3 c=5 co=4", S.fwd, :cvk, conv_fargs(1), 7), ("convolution n=7 c0=2 c=9 co=3", S.fwd, :cvk, conv_fargs(1; n = 7, c0 = 2, c = 9, co = 3), 7),
                ("convolution n=12 c0=1 c=16 co=2", S.fwd, :cvk, conv_fargs(1; n = 12, c0 = 1, c = 16, co = 2), 7),
                ("skip n=8 c1=3 c2=2 co=5", SKIP_SRC, :cvs, skip_fargs(3), 5), ("skip n=10 c1=5 c2=9 co=4", SKIP_SRC, :cvs, skip_fargs(3; n = 10, c1 = 5, c2 = 9, co = 4), 5),
                ("skip n=16 c1=16 c2=16 co=16", SKIP_SRC, :cvs, skip_fargs(3; n = 16, c1 = 16, c2 = 16, co = 16), 5),
                ("weights [oc][ky][kx][ci]", CG_W2, :cgw, cg_wargs(5), 4), ("weights [oc][ci][kx][ky]", CG_W3, :cgx, cg_wargs(6), 4)]
    for (label, src, entry, args, iout) in cases
        try
            a = cg_run(src, entry, args, 1; gather = true); b = cg_run(src, entry, args, 1; gather = false); c = cg_run(src, entry, args, 0)
            tw = cg_twins(a)
            # every twin of the plan reads a table (the twin of every tile shape), except for the weights that are not linear: they keep the table too
            alltab = !isempty(tw) && all(k -> occursin("unsafe_trunc", string(k)), tw)
            check(con_relerr(a, b) <= 1e-12 && con_relerr(a, c) <= 1e-12 && isempty(a.conflicts) && any(x != 0 for x in a.outs[iout]) && count(conv_is_twin, a.launched) >= 1 && alltab,
                  "$label: $(length(tw)) twins all read a table, outputs agree with the twins without it ($(round(con_relerr(a, b), sigdigits = 2))) and with the plain kernel ($(round(con_relerr(a, c), sigdigits = 2)))")
        catch e
            check(false, "$label: error " * first(split(sprint(showerror, e), "\n")))
        end
    end
    # the weights that are not linear in k keep their old index; the others read the new one
    wa = cg_run(CG_W2, :cgw, cg_wargs(5), 1; gather = true); ca = cg_run(S.fwd, :cvk, conv_fargs(1), 1; gather = true)
    check(!occursin("(__ct_kf - 1)]", cg_text(wa)) && occursin("(__ct_kf - 1)]", cg_text(ca)), "the weight index is rewritten only where it is linear in k")
    # the keyword and the variable
    cuda = STADE.cgen_backend_cuda()
    plan(; kw...) = STADE.stade_gpu(Meta.parse(S.fwd), cuda; warp_atomics = false, shared_private = false, inbounds = true, split_reduce = 0, contraction = 1, kw...)
    txt(p) = join(string.(p.kernels), "\n") * string(p.host)
    old = get(ENV, "STADE_CONV_GATHER", nothing)
    try
        ENV["STADE_CONV_GATHER"] = "0"
        pd = txt(plan()); pf = txt(plan(conv_gather = false)); pt = txt(plan(conv_gather = true))
        ENV["STADE_CONV_GATHER"] = "1"
        pe = txt(plan()); pv = txt(plan(conv_gather = false)); p32 = txt(plan(conv_gather = true, precision = Float32))
        check(pd == pf && pd == pv, "keyword false is the default plan, with the variable off or on")
        check(pt == pe && pt != pd && occursin("unsafe_trunc", pt) && !occursin("unsafe_trunc", pd), "keyword true is the plan of the variable on, and it reads tables")
        check(!occursin("unsafe_trunc", p32), "with precision Float32 the gather stays off")
        ENV["STADE_CONV_GATHER"] = "0"
        pc = STADE.stade_cuda(Meta.parse(S.fwd); warp_atomics = false, shared_private = false, split_reduce = 0, contraction = 1, inbounds = true, conv_gather = true)
        check(occursin("unsafe_trunc", join(string.(pc.kernels), "\n")), "stade_cuda passes the keyword on")
    finally
        old === nothing ? delete!(ENV, "STADE_CONV_GATHER") : (ENV["STADE_CONV_GATHER"] = old)
    end
    return bad
end

function validate_conv_gather(; phases = (:units, :end, :sabotage), slice = 1:typemax(Int))
    bad = 0
    if :units in phases
        println("-- units")
        bad += cg_unit_checks()
    end
    if :end in phases
        println("-- end to end")
        bad += cg_end_checks()
    end
    if :sabotage in phases
        println("-- sabotage")
        check(ok, msg) = (println(rpad(ok ? "ok" : "FAIL", 6), msg); ok || (bad += 1))
        text = read(joinpath(abspath(joinpath(@__DIR__, "..")), "src", "STADE.jl"), String)
        cases = [
            ("the sum of the strides is left out of the weight index", "ssum = sum(Int(l.stride) for l in ns)", "ssum = 0"),
            ("a weight index with other coefficients than the strides is accepted", "&& aa[1][j] == ns[j].stride, 1:n)", "&& true, 1:n)"),
            ("the channel coefficient is left out of the table", "val = C isa Integer && C == 0 ? ab[2] : Expr(:call, :+, ab[2], C)", "val = ab[2]"),
            ("a channel coefficient that reads the column is accepted", "issubset(cgen_split_vars(ab[1][1]), params) && issubset(cgen_split_vars(ab[2])", "issubset(cgen_split_vars(ab[2])"),
            ("a product of two targets is accepted", "ma && mb && return nothing", "ma && mb && false"),
            ("a reversed nest is accepted", "(n >= 2 && !any(l -> l.rev, ns)) || return nothing", "(n >= 2) || return nothing"),
            ("the second table overlaps the first", "goff(s) = nt * TS + (s == 1 ? 0 : sum(gb[i].T for i in 1:s-1) * TN)", "goff(s) = nt * TS"),
            ("the shared array does not hold the tables", "call(:CuDynamicSharedArray, :Float64, nt * TS + gtab)", "call(:CuDynamicSharedArray, :Float64, nt * TS)"),
            ("the launch does not give the tables shared memory", "shmem = 8 * (nt * TS + gtab))", "shmem = 8 * nt * TS)"),
            ("the table is read at the wrong window offset", "call(:mod, gkm1, tp.T), TN)", "call(:mod, gkm1, tp.T), TN + 1)"),
            ("the channel of the table read is not multiplied by its coefficient", "cmul(tp.C, call(:div, gkm1, tp.T))", "call(:div, gkm1, tp.T)"),
            ("the window offsets are decoded with the wrong stride", "call(:mod, l.stride == 1 ? :__ct_gt : call(:div, :__ct_gt, l.stride), l.hi)", "call(:mod, :__ct_gt, l.hi)"),
            ("the tiles count the operands after the rewrite", "okt = call(:>=, tiles, cld(cgen_contraction_tiles(d0, cmin; area = TM * TN), 4))", "okt = call(:>=, tiles, cld(cgen_contraction_tiles(d, cmin; area = TM * TN), 4))"),
            ("the twin is chosen by the rewritten operands", "want = call(:>=, tiles, cgen_contraction_tiles(d0, cmin; area = TM * TN))", "want = call(:>=, tiles, cgen_contraction_tiles(d, cmin; area = TM * TN))"),
            ("the forward twin ignores the keyword", "fwd[nm] = cgen_contraction_emit(d; cmin, gather = conv_gather)", "fwd[nm] = cgen_contraction_emit(d; cmin)"),
            ("the twins with 16 or 32 rows ignore the keyword", "string(\"_m\", bm, \"_t!\"))),)); cmin, bm, gather = conv_gather))", "string(\"_m\", bm, \"_t!\"))),)); cmin, bm))"),
            ("the twin of 32 x 32 tiles ignores the keyword", "\"_g32_t!\")),)); cmin, bn = 32, bm = 32, gather = conv_gather)", "\"_g32_t!\")),)); cmin, bn = 32, bm = 32)"),
            ("the twins with 16 or 32 columns ignore the keyword", "string(\"_n\", bn, \"_t!\"))),)); cmin, bn, gather = conv_gather))", "string(\"_n\", bn, \"_t!\"))),)); cmin, bn))"),
            ("stade_gpu leaves the gather on for Float32", "conv_gather = conv_gather && p === Float64))", "conv_gather = conv_gather))"),
            ("stade_gpu does not pass the keyword on", "keep_forward, cublas_batched, conv_gather = conv_gather && p === Float64))", "keep_forward, cublas_batched))"),
            ("stade_cuda does not pass the keyword on", "keep_forward, cublas_batched, conv_gather, skip_empty, row_block, col_block, serial_loops, glue_kernels)\nstade_amdgpu(", "keep_forward, cublas_batched, skip_empty, row_block, col_block, serial_loops, glue_kernels)\nstade_amdgpu("),
            ("the decode atoms are not recorded", "decs === nothing || push!(decs, (hi = loops[j].hi", "decs === nothing || false && push!(decs, (hi = loops[j].hi"),
            ("the tables are used without a barrier", "        push!(body, call(:sync_threads))\n    end\n    # the variables derived from the column", "    end\n    # the variables derived from the column"),
        ]
        mktempdir() do tmp
            for (label, old, new) in cases[intersect(eachindex(cases), slice)]
                n = length(findall(old, text))
                if n != 1
                    check(false, "sabotage \"$label\": anchor found $n times")
                    continue
                end
                path = joinpath(tmp, "STADE_sab.jl")
                write(path, replace(text, old => new; count = 1))
                script = """
                    include($(repr(path)))
                    cd($(repr(@__DIR__)))
                    include($(repr(joinpath(@__DIR__, "validate_conv_gather.jl"))))
                    n = sab_phase_sum($(repr("validate_conv_gather.jl")), $(repr(label)), [cg_unit_checks, cg_end_checks])
                    println("RESULT ", n)
                """
                out = sab_read(script)
                m = match(r"RESULT (\d+)", out)
                caught = out == "ERR" || m === nothing || parse(Int, m.captures[1]) > 0
                check(caught, "sabotage \"$label\": " * (caught ? "a check fails" : "NOT CAUGHT"))
            end
        end
    end
    println("\n", bad == 0 ? "all conv gather checks passed" : "*** $bad conv gather check(s) failed ***")
    return bad
end

if abspath(PROGRAM_FILE) == (@__FILE__)
    exit(validate_conv_gather() == 0 ? 0 : 1)
end
