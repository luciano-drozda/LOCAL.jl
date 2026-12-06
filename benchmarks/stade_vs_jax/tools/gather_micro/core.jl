# Core of the gather micro-benchmark: the cell function of the gather form and the Float64 reference. No CUDA code in this part.
# The kernel is the adjoint of the weighted Jacobi sweep t -> u of grid 1 of mg2d_poisson (generated kernel cuda_kernel_mg2d_poisson_b_67!):
#   for each interior cell p: c = 0.2 * ub[p]; ub[p] = 0; tb[p], tb[p-1], tb[p+1], tb[p-ld], tb[p+ld] += c; fb[p] += hh * c
# Cell (i, j), 0 <= i, j <= n + 1, is at index q = j * ld + i + 1 with ld = n + 2. The cells with 1 <= i, j <= n are the interior.

# Reference in Float64: the scatter, in order. ub is read before it is set to 0, and no other cell reads it.
function ref_scatter!(fb, tb, ub, hh, ld, n)
    for j in 1:n, i in 1:n
        p = j * ld + i + 1
        c = 0.2 * ub[p]
        ub[p] = 0.0
        tb[p] += c; tb[p - 1] += c; tb[p + 1] += c; tb[p - ld] += c; tb[p + ld] += c
        fb[p] += hh * c
    end
    return nothing
end

# Gather form for one cell q (frame cells included): the sum of the old ub of the interior cells whose scatter reaches q, and the own value.
# The frame cells of ub hold values too, so the interior test of every contributor is needed.
@inline function gcell(ub, ld, n, q)
    z = zero(eltype(ub))
    i = mod(q - 1, ld); j = div(q - 1, ld)
    in_i = (i >= 1) & (i <= n); in_j = (j >= 1) & (j <= n)
    s = z; own = z
    if in_i & in_j
        own = ub[q]; s += own
    end
    if (i >= 2) & (i <= n + 1) & in_j; s += ub[q - 1]; end
    if (i <= n - 1) & in_j; s += ub[q + 1]; end
    if (j >= 2) & (j <= n + 1) & in_i; s += ub[q - ld]; end
    if (j <= n - 1) & in_i; s += ub[q + ld]; end
    return s, own
end

# The update of one cell in the gather form. ub is not changed here: another cell may still read it.
@inline function gupdate!(fb, tb, ub, hh, ld, n, q)
    s, own = gcell(ub, ld, n, q)
    c = oftype(hh, 0.2)
    tb[q] += c * s
    fb[q] += hh * (c * own)
    return nothing
end

# Zero of the interior of ub (the cell q is interior)
@inline function gzero!(ub, ld, n, q)
    i = mod(q - 1, ld); j = div(q - 1, ld)
    if (i >= 1) & (i <= n) & (j >= 1) & (j <= n)
        ub[q] = zero(eltype(ub))
    end
    return nothing
end

# CPU version of the gather form (for the test of the logic)
function cpu_gather!(fb, tb, ub, hh, ld, n)
    for q in 1:ld * ld; gupdate!(fb, tb, ub, hh, ld, n, q); end
    for q in 1:ld * ld; gzero!(ub, ld, n, q); end
    return nothing
end

# Relative L1 error and largest absolute error (divided by the largest absolute reference value)
relL1(a, ref) = sum(abs.(Float64.(a) .- ref)) / max(sum(abs.(ref)), 1e-300)
relmax(a, ref) = maximum(abs.(Float64.(a) .- ref)) / max(maximum(abs.(ref)), 1e-300)

# ---- chain form (the sweeps run one after the other, X and Y swap their roles) ----
# In the generated code the step A (kernel b_67) adds into Y and zeroes the interior of X. The next step B (kernel b_68) adds into X and zeroes the interior of Y.
# In the gather form the zero is fused into the next kernel that writes the array: out[q] = (interior ? 0 : out[q]) + 0.2 * S(in)[q].
# This needs the interior of `out` to be zero at the start of the chain, as it is in the solver.
@inline function gfused!(fb, out, inn, hh, ld, n, q)
    s, own = gcell(inn, ld, n, q)
    c = oftype(hh, 0.2)
    i = mod(q - 1, ld); j = div(q - 1, ld)
    base = ((i >= 1) & (i <= n) & (j >= 1) & (j <= n)) ? zero(eltype(out)) : out[q]
    out[q] = base + c * s
    fb[q] += hh * (c * own)
    return nothing
end

# Float64 reference of a chain of K steps (A, B, A, B, ...): the scatter form, in order
function ref_chain!(fb, X, Y, hh, ld, n, K)
    for k in 1:K
        if isodd(k); ref_scatter!(fb, Y, X, hh, ld, n); else ref_scatter!(fb, X, Y, hh, ld, n); end
    end
    return nothing
end

# CPU chain in the fused gather form (test of the logic)
function cpu_chain_fused!(fb, X, Y, hh, ld, n, K)
    for k in 1:K
        out, inn = isodd(k) ? (Y, X) : (X, Y)
        # one step reads `inn` and `out` (frame only) and writes `out`; the cells do not read `out` of other cells, so the order does not matter
        for q in 1:ld * ld; gfused!(fb, out, inn, hh, ld, n, q); end
    end
    return nothing
end
