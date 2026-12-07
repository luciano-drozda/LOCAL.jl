# Micro-benchmark of the level-1 kernels of the multigrid adjoint that remain slow after the gather rewrite.
# It is the "_script" of a gpu_v100 payload. It prints one JSON line (the last line of the output).
# Part 1: the gather kernel of the script L (reads ub at 5 places, adds into tb) and variants of it.
# Part 2: the fold kernel of the script M (the gather of part 1 with the zero of ub and the update of fb folded in) and variants of it.
# Part 3: two floor kernels. They show what the memory system allows for the same traffic.
using CUDA
using JSON3
CUDA.allowscalar(false)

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


# ---- kernels copied from the generated scripts ----
# G: gather kernel b_67 of the script L (adds the five-point sum of ub into tb)
function k_g0!(ld1, n1, o1, tb, ub)
    @inbounds begin
            __tid = ((blockIdx()).x - 1) * (blockDim()).x + (threadIdx()).x
            if __tid > div((((ld1 + o1) + 1) + n1 + ld1 * (div(n1 * n1 - 1, max(n1, 1)) + 1)) - (o1 + 2), 1) + 1
                return nothing
            end
            __gf_1 = (o1 + 2) + (__tid - 1)
            __ga_tb = 0.0f0
            __gh_tb = 0
            __gu_1 = __gf_1 + (-o1 - 1)
            __gd1_1 = mod(__gu_1, ld1)
            __gd1_2 = div(__gu_1, ld1)
            if __gd1_1 >= 1
                if __gd1_1 <= n1
                    if __gd1_2 >= 0
                        if (__gd1_1 - 1) + __gd1_2 * n1 + 1 <= n1 * n1
                            __ow_ub_g1_1 = ub[__gf_1 + ld1]
                            __oldb_0_g1_1 = __ow_ub_g1_1
                            __cse_87_g1_1 = 0.2f0__oldb_0_g1_1
                            __ga_tb = __ga_tb + __cse_87_g1_1
                            __gh_tb = 1
                        end
                    end
                end
            end
            if __gd1_1 >= 0
                if __gd1_1 <= n1 - 1
                    if __gd1_2 >= 1
                        if __gd1_1 + (__gd1_2 - 1) * n1 + 1 <= n1 * n1
                            __ow_ub_g1_2 = ub[__gf_1 + 1]
                            __oldb_0_g1_2 = __ow_ub_g1_2
                            __cse_87_g1_2 = 0.2f0__oldb_0_g1_2
                            __ga_tb = __ga_tb + __cse_87_g1_2
                            __gh_tb = 1
                        end
                    end
                end
            end
            if __gd1_1 >= 1
                if __gd1_1 <= n1
                    if __gd1_2 >= 1
                        if (__gd1_1 - 1) + (__gd1_2 - 1) * n1 + 1 <= n1 * n1
                            __ow_ub_g1_3 = ub[__gf_1]
                            __oldb_0_g1_3 = __ow_ub_g1_3
                            __cse_87_g1_3 = 0.2f0__oldb_0_g1_3
                            __ga_tb = __ga_tb + __cse_87_g1_3
                            __gh_tb = 1
                        end
                    end
                end
            end
            if __gd1_1 >= 2
                if __gd1_1 <= n1 + 1
                    if __gd1_2 >= 1
                        if (__gd1_1 - 2) + (__gd1_2 - 1) * n1 + 1 <= n1 * n1
                            __ow_ub_g1_4 = ub[__gf_1 + -1]
                            __oldb_0_g1_4 = __ow_ub_g1_4
                            __cse_87_g1_4 = 0.2f0__oldb_0_g1_4
                            __ga_tb = __ga_tb + __cse_87_g1_4
                            __gh_tb = 1
                        end
                    end
                end
            end
            if __gd1_1 >= 1
                if __gd1_1 <= n1
                    if __gd1_2 >= 2
                        if (__gd1_1 - 1) + (__gd1_2 - 2) * n1 + 1 <= n1 * n1
                            __ow_ub_g1_5 = ub[__gf_1 + -ld1]
                            __oldb_0_g1_5 = __ow_ub_g1_5
                            __cse_87_g1_5 = 0.2f0__oldb_0_g1_5
                            __ga_tb = __ga_tb + __cse_87_g1_5
                            __gh_tb = 1
                        end
                    end
                end
            end
            if __gh_tb > 0
                tb[__gf_1] = tb[__gf_1] + __ga_tb
            end
            return nothing
        end
end
# F: fold kernel b_68 of the script M (gather of tb into ub, with the zero of ub and the update of fb)
function k_f0!(fb, hh1, ld1, n1, o1, tb, ub)
    @inbounds begin
            __tid = ((blockIdx()).x - 1) * (blockDim()).x + (threadIdx()).x
            if __tid > div((((ld1 + o1) + 1) + n1 + ld1 * (div(n1 * n1 - 1, max(n1, 1)) + 1)) - (o1 + 2), 1) + 1
                return nothing
            end
            __gf_2 = (o1 + 2) + (__tid - 1)
            __ga_ub = 0.0f0
            __gh_ub = 0
            __gu_2 = __gf_2 + (-o1 - 1)
            __gd2_1 = mod(__gu_2, ld1)
            __gd2_2 = div(__gu_2, ld1)
            if __gd2_1 >= 1
                if __gd2_1 <= n1
                    if __gd2_2 >= 1
                        if (__gd2_1 - 1) + (__gd2_2 - 1) * n1 + 1 <= n1 * n1
                            __oldb_0_z2 = ub[__gf_2]
                            ub[__gf_2] = 0.0f0
                            __cse_87_z2 = 0.2f0__oldb_0_z2
                            fb[__gf_2] = fb[__gf_2] + hh1 * __cse_87_z2
                        end
                    end
                end
            end
            if __gd2_1 >= 1
                if __gd2_1 <= n1
                    if __gd2_2 >= 0
                        if (__gd2_1 - 1) + __gd2_2 * n1 + 1 <= n1 * n1
                            __ow_tb_g2_1 = tb[__gf_2 + ld1]
                            __oldb_0_g2_1 = __ow_tb_g2_1
                            __cse_89_g2_1 = 0.2f0__oldb_0_g2_1
                            __ga_ub = __ga_ub + __cse_89_g2_1
                            __gh_ub = 1
                        end
                    end
                end
            end
            if __gd2_1 >= 0
                if __gd2_1 <= n1 - 1
                    if __gd2_2 >= 1
                        if __gd2_1 + (__gd2_2 - 1) * n1 + 1 <= n1 * n1
                            __ow_tb_g2_2 = tb[__gf_2 + 1]
                            __oldb_0_g2_2 = __ow_tb_g2_2
                            __cse_89_g2_2 = 0.2f0__oldb_0_g2_2
                            __ga_ub = __ga_ub + __cse_89_g2_2
                            __gh_ub = 1
                        end
                    end
                end
            end
            if __gd2_1 >= 1
                if __gd2_1 <= n1
                    if __gd2_2 >= 1
                        if (__gd2_1 - 1) + (__gd2_2 - 1) * n1 + 1 <= n1 * n1
                            __ow_tb_g2_3 = tb[__gf_2]
                            __oldb_0_g2_3 = __ow_tb_g2_3
                            __cse_89_g2_3 = 0.2f0__oldb_0_g2_3
                            __ga_ub = __ga_ub + __cse_89_g2_3
                            __gh_ub = 1
                        end
                    end
                end
            end
            if __gd2_1 >= 2
                if __gd2_1 <= n1 + 1
                    if __gd2_2 >= 1
                        if (__gd2_1 - 2) + (__gd2_2 - 1) * n1 + 1 <= n1 * n1
                            __ow_tb_g2_4 = tb[__gf_2 + -1]
                            __oldb_0_g2_4 = __ow_tb_g2_4
                            __cse_89_g2_4 = 0.2f0__oldb_0_g2_4
                            __ga_ub = __ga_ub + __cse_89_g2_4
                            __gh_ub = 1
                        end
                    end
                end
            end
            if __gd2_1 >= 1
                if __gd2_1 <= n1
                    if __gd2_2 >= 2
                        if (__gd2_1 - 1) + (__gd2_2 - 2) * n1 + 1 <= n1 * n1
                            __ow_tb_g2_5 = tb[__gf_2 + -ld1]
                            __oldb_0_g2_5 = __ow_tb_g2_5
                            __cse_89_g2_5 = 0.2f0__oldb_0_g2_5
                            __ga_ub = __ga_ub + __cse_89_g2_5
                            __gh_ub = 1
                        end
                    end
                end
            end
            if __gh_ub > 0
                ub[__gf_2] = ub[__gf_2] + __ga_ub
            end
            return nothing
        end
end
# R: residual kernel b_68 of the script L (zero of ub and the own term of fb, one atomic add): the second kernel of the split in L
function k_r0!(fb, hh1, ld1, n1, o1, ub)
    @inbounds begin
            __tid = ((blockIdx()).x - 1) * (blockDim()).x + (threadIdx()).x
            if __tid > div(1 - n1 * n1, -1) + 1
                return nothing
            end
            __gr_1 = n1 * n1 + (__tid - 1) * -1
            __icse_86 = __gr_1 - 1
            i = mod(__icse_86, n1) + 1
            j = div(__icse_86, n1) + 1
            p = o1 + j * ld1 + i + 1
            __oldb_0 = ub[p]
            ub[p] = 0.0f0
            __cse_87 = 0.2f0__oldb_0
            CUDA.@atomic fb[p] += hh1 * __cse_87
            return nothing
        end
end
# scatter kernel b_67 of the script T (the control), and the variants with the store of the zero at the end of the kernel
function k_s0!(fb, hh1, ld1, n1, o1, tb, ub)
    @inbounds begin
            __tid = ((blockIdx()).x - 1) * (blockDim()).x + (threadIdx()).x
            if __tid > div(1 - n1 * n1, -1) + 1
                return nothing
            end
            idx = n1 * n1 + (__tid - 1) * -1
            __icse_86 = idx - 1
            i = mod(__icse_86, n1) + 1
            j = div(__icse_86, n1) + 1
            p = o1 + j * ld1 + i + 1
            __oldb_0 = ub[p]
            ub[p] = 0.0f0
            __cse_87 = 0.2f0__oldb_0
            CUDA.@atomic tb[p] += __cse_87
            CUDA.@atomic tb[p - 1] += __cse_87
            CUDA.@atomic tb[p + 1] += __cse_87
            CUDA.@atomic tb[p - ld1] += __cse_87
            CUDA.@atomic tb[p + ld1] += __cse_87
            CUDA.@atomic fb[p] += hh1 * __cse_87
            return nothing
        end
end
function k_s0e!(fb, hh1, ld1, n1, o1, tb, ub)
    @inbounds begin
            __tid = ((blockIdx()).x - 1) * (blockDim()).x + (threadIdx()).x
            if __tid > div(1 - n1 * n1, -1) + 1
                return nothing
            end
            idx = n1 * n1 + (__tid - 1) * -1
            __icse_86 = idx - 1
            i = mod(__icse_86, n1) + 1
            j = div(__icse_86, n1) + 1
            p = o1 + j * ld1 + i + 1
            __oldb_0 = ub[p]
            __cse_87 = 0.2f0__oldb_0
            CUDA.@atomic tb[p] += __cse_87
            CUDA.@atomic tb[p - 1] += __cse_87
            CUDA.@atomic tb[p + 1] += __cse_87
            CUDA.@atomic tb[p - ld1] += __cse_87
            CUDA.@atomic tb[p + ld1] += __cse_87
            CUDA.@atomic fb[p] += hh1 * __cse_87
            ub[p] = 0.0f0
            return nothing
        end
end
function k_r0e!(fb, hh1, ld1, n1, o1, ub)
    @inbounds begin
            __tid = ((blockIdx()).x - 1) * (blockDim()).x + (threadIdx()).x
            if __tid > div(1 - n1 * n1, -1) + 1
                return nothing
            end
            __gr_1 = n1 * n1 + (__tid - 1) * -1
            __icse_86 = __gr_1 - 1
            i = mod(__icse_86, n1) + 1
            j = div(__icse_86, n1) + 1
            p = o1 + j * ld1 + i + 1
            __oldb_0 = ub[p]
            __cse_87 = 0.2f0__oldb_0
            CUDA.@atomic fb[p] += hh1 * __cse_87
            ub[p] = 0.0f0
            return nothing
        end
end
function k_r0pe!(fb, hh1, ld1, n1, o1, ub)
    @inbounds begin
            __tid = ((blockIdx()).x - 1) * (blockDim()).x + (threadIdx()).x
            if __tid > div(1 - n1 * n1, -1) + 1
                return nothing
            end
            __gr_1 = n1 * n1 + (__tid - 1) * -1
            __icse_86 = __gr_1 - 1
            i = mod(__icse_86, n1) + 1
            j = div(__icse_86, n1) + 1
            p = o1 + j * ld1 + i + 1
            __oldb_0 = ub[p]
            __cse_87 = 0.2f0__oldb_0
            fb[p] += hh1 * __cse_87
            ub[p] = 0.0f0
            return nothing
        end
end
# bisection variants (same arguments as the generated kernels)
function k_g0m!(ld1, n1, o1, tb, ub)
    @inbounds begin
            __tid = ((blockIdx()).x - 1) * (blockDim()).x + (threadIdx()).x
            if __tid > div((((ld1 + o1) + 1) + n1 + ld1 * (div(n1 * n1 - 1, max(n1, 1)) + 1)) - (o1 + 2), 1) + 1
                return nothing
            end
            __gf_1 = (o1 + 2) + (__tid - 1)
            __ga_tb = 0.0f0
            __gh_tb = 0
            __gu_1 = __gf_1 + (-o1 - 1)
            __gd1_1 = mod(__gu_1, ld1)
            __gd1_2 = div(__gu_1, ld1)
            if (__gd1_1 >= 1) & (__gd1_1 <= n1) & (__gd1_2 >= 0) & ((__gd1_1 - 1) + __gd1_2 * n1 + 1 <= n1 * n1)
                            __ow_ub_g1_1 = ub[__gf_1 + ld1]
                            __oldb_0_g1_1 = __ow_ub_g1_1
                            __cse_87_g1_1 = 0.2f0__oldb_0_g1_1
                            __ga_tb = __ga_tb + __cse_87_g1_1
                            __gh_tb = 1
            end
            if (__gd1_1 >= 0) & (__gd1_1 <= n1 - 1) & (__gd1_2 >= 1) & (__gd1_1 + (__gd1_2 - 1) * n1 + 1 <= n1 * n1)
                            __ow_ub_g1_2 = ub[__gf_1 + 1]
                            __oldb_0_g1_2 = __ow_ub_g1_2
                            __cse_87_g1_2 = 0.2f0__oldb_0_g1_2
                            __ga_tb = __ga_tb + __cse_87_g1_2
                            __gh_tb = 1
            end
            if (__gd1_1 >= 1) & (__gd1_1 <= n1) & (__gd1_2 >= 1) & ((__gd1_1 - 1) + (__gd1_2 - 1) * n1 + 1 <= n1 * n1)
                            __ow_ub_g1_3 = ub[__gf_1]
                            __oldb_0_g1_3 = __ow_ub_g1_3
                            __cse_87_g1_3 = 0.2f0__oldb_0_g1_3
                            __ga_tb = __ga_tb + __cse_87_g1_3
                            __gh_tb = 1
            end
            if (__gd1_1 >= 2) & (__gd1_1 <= n1 + 1) & (__gd1_2 >= 1) & ((__gd1_1 - 2) + (__gd1_2 - 1) * n1 + 1 <= n1 * n1)
                            __ow_ub_g1_4 = ub[__gf_1 + -1]
                            __oldb_0_g1_4 = __ow_ub_g1_4
                            __cse_87_g1_4 = 0.2f0__oldb_0_g1_4
                            __ga_tb = __ga_tb + __cse_87_g1_4
                            __gh_tb = 1
            end
            if (__gd1_1 >= 1) & (__gd1_1 <= n1) & (__gd1_2 >= 2) & ((__gd1_1 - 1) + (__gd1_2 - 2) * n1 + 1 <= n1 * n1)
                            __ow_ub_g1_5 = ub[__gf_1 + -ld1]
                            __oldb_0_g1_5 = __ow_ub_g1_5
                            __cse_87_g1_5 = 0.2f0__oldb_0_g1_5
                            __ga_tb = __ga_tb + __cse_87_g1_5
                            __gh_tb = 1
            end
            if __gh_tb > 0
                tb[__gf_1] = tb[__gf_1] + __ga_tb
            end
            return nothing
        end
end
function k_f0m!(fb, hh1, ld1, n1, o1, tb, ub)
    @inbounds begin
            __tid = ((blockIdx()).x - 1) * (blockDim()).x + (threadIdx()).x
            if __tid > div((((ld1 + o1) + 1) + n1 + ld1 * (div(n1 * n1 - 1, max(n1, 1)) + 1)) - (o1 + 2), 1) + 1
                return nothing
            end
            __gf_2 = (o1 + 2) + (__tid - 1)
            __ga_ub = 0.0f0
            __gh_ub = 0
            __gu_2 = __gf_2 + (-o1 - 1)
            __gd2_1 = mod(__gu_2, ld1)
            __gd2_2 = div(__gu_2, ld1)
            if (__gd2_1 >= 1) & (__gd2_1 <= n1) & (__gd2_2 >= 1) & ((__gd2_1 - 1) + (__gd2_2 - 1) * n1 + 1 <= n1 * n1)
                            __oldb_0_z2 = ub[__gf_2]
                            ub[__gf_2] = 0.0f0
                            __cse_87_z2 = 0.2f0__oldb_0_z2
                            fb[__gf_2] = fb[__gf_2] + hh1 * __cse_87_z2
            end
            if (__gd2_1 >= 1) & (__gd2_1 <= n1) & (__gd2_2 >= 0) & ((__gd2_1 - 1) + __gd2_2 * n1 + 1 <= n1 * n1)
                            __ow_tb_g2_1 = tb[__gf_2 + ld1]
                            __oldb_0_g2_1 = __ow_tb_g2_1
                            __cse_89_g2_1 = 0.2f0__oldb_0_g2_1
                            __ga_ub = __ga_ub + __cse_89_g2_1
                            __gh_ub = 1
            end
            if (__gd2_1 >= 0) & (__gd2_1 <= n1 - 1) & (__gd2_2 >= 1) & (__gd2_1 + (__gd2_2 - 1) * n1 + 1 <= n1 * n1)
                            __ow_tb_g2_2 = tb[__gf_2 + 1]
                            __oldb_0_g2_2 = __ow_tb_g2_2
                            __cse_89_g2_2 = 0.2f0__oldb_0_g2_2
                            __ga_ub = __ga_ub + __cse_89_g2_2
                            __gh_ub = 1
            end
            if (__gd2_1 >= 1) & (__gd2_1 <= n1) & (__gd2_2 >= 1) & ((__gd2_1 - 1) + (__gd2_2 - 1) * n1 + 1 <= n1 * n1)
                            __ow_tb_g2_3 = tb[__gf_2]
                            __oldb_0_g2_3 = __ow_tb_g2_3
                            __cse_89_g2_3 = 0.2f0__oldb_0_g2_3
                            __ga_ub = __ga_ub + __cse_89_g2_3
                            __gh_ub = 1
            end
            if (__gd2_1 >= 2) & (__gd2_1 <= n1 + 1) & (__gd2_2 >= 1) & ((__gd2_1 - 2) + (__gd2_2 - 1) * n1 + 1 <= n1 * n1)
                            __ow_tb_g2_4 = tb[__gf_2 + -1]
                            __oldb_0_g2_4 = __ow_tb_g2_4
                            __cse_89_g2_4 = 0.2f0__oldb_0_g2_4
                            __ga_ub = __ga_ub + __cse_89_g2_4
                            __gh_ub = 1
            end
            if (__gd2_1 >= 1) & (__gd2_1 <= n1) & (__gd2_2 >= 2) & ((__gd2_1 - 1) + (__gd2_2 - 2) * n1 + 1 <= n1 * n1)
                            __ow_tb_g2_5 = tb[__gf_2 + -ld1]
                            __oldb_0_g2_5 = __ow_tb_g2_5
                            __cse_89_g2_5 = 0.2f0__oldb_0_g2_5
                            __ga_ub = __ga_ub + __cse_89_g2_5
                            __gh_ub = 1
            end
            if __gh_ub > 0
                ub[__gf_2] = ub[__gf_2] + __ga_ub
            end
            return nothing
        end
end
function k_r0p!(fb, hh1, ld1, n1, o1, ub)
    @inbounds begin
            __tid = ((blockIdx()).x - 1) * (blockDim()).x + (threadIdx()).x
            if __tid > div(1 - n1 * n1, -1) + 1
                return nothing
            end
            __gr_1 = n1 * n1 + (__tid - 1) * -1
            __icse_86 = __gr_1 - 1
            i = mod(__icse_86, n1) + 1
            j = div(__icse_86, n1) + 1
            p = o1 + j * ld1 + i + 1
            __oldb_0 = ub[p]
            ub[p] = 0.0f0
            __cse_87 = 0.2f0__oldb_0
            fb[p] += hh1 * __cse_87
            return nothing
        end
end
function k_f0m_n1023!(fb, hh1, tb, ub)
    @inbounds begin
            __tid = ((blockIdx()).x - 1) * (blockDim()).x + (threadIdx()).x
            if __tid > div((((1025 + 0) + 1) + 1023 + 1025 * (div(1023 * 1023 - 1, max(1023, 1)) + 1)) - (0 + 2), 1) + 1
                return nothing
            end
            __gf_2 = (0 + 2) + (__tid - 1)
            __ga_ub = 0.0f0
            __gh_ub = 0
            __gu_2 = __gf_2 + (-0 - 1)
            __gd2_1 = mod(__gu_2, 1025)
            __gd2_2 = div(__gu_2, 1025)
            if (__gd2_1 >= 1) & (__gd2_1 <= 1023) & (__gd2_2 >= 1) & ((__gd2_1 - 1) + (__gd2_2 - 1) * 1023 + 1 <= 1023 * 1023)
                            __oldb_0_z2 = ub[__gf_2]
                            ub[__gf_2] = 0.0f0
                            __cse_87_z2 = 0.2f0__oldb_0_z2
                            fb[__gf_2] = fb[__gf_2] + hh1 * __cse_87_z2
            end
            if (__gd2_1 >= 1) & (__gd2_1 <= 1023) & (__gd2_2 >= 0) & ((__gd2_1 - 1) + __gd2_2 * 1023 + 1 <= 1023 * 1023)
                            __ow_tb_g2_1 = tb[__gf_2 + 1025]
                            __oldb_0_g2_1 = __ow_tb_g2_1
                            __cse_89_g2_1 = 0.2f0__oldb_0_g2_1
                            __ga_ub = __ga_ub + __cse_89_g2_1
                            __gh_ub = 1
            end
            if (__gd2_1 >= 0) & (__gd2_1 <= 1023 - 1) & (__gd2_2 >= 1) & (__gd2_1 + (__gd2_2 - 1) * 1023 + 1 <= 1023 * 1023)
                            __ow_tb_g2_2 = tb[__gf_2 + 1]
                            __oldb_0_g2_2 = __ow_tb_g2_2
                            __cse_89_g2_2 = 0.2f0__oldb_0_g2_2
                            __ga_ub = __ga_ub + __cse_89_g2_2
                            __gh_ub = 1
            end
            if (__gd2_1 >= 1) & (__gd2_1 <= 1023) & (__gd2_2 >= 1) & ((__gd2_1 - 1) + (__gd2_2 - 1) * 1023 + 1 <= 1023 * 1023)
                            __ow_tb_g2_3 = tb[__gf_2]
                            __oldb_0_g2_3 = __ow_tb_g2_3
                            __cse_89_g2_3 = 0.2f0__oldb_0_g2_3
                            __ga_ub = __ga_ub + __cse_89_g2_3
                            __gh_ub = 1
            end
            if (__gd2_1 >= 2) & (__gd2_1 <= 1023 + 1) & (__gd2_2 >= 1) & ((__gd2_1 - 2) + (__gd2_2 - 1) * 1023 + 1 <= 1023 * 1023)
                            __ow_tb_g2_4 = tb[__gf_2 + -1]
                            __oldb_0_g2_4 = __ow_tb_g2_4
                            __cse_89_g2_4 = 0.2f0__oldb_0_g2_4
                            __ga_ub = __ga_ub + __cse_89_g2_4
                            __gh_ub = 1
            end
            if (__gd2_1 >= 1) & (__gd2_1 <= 1023) & (__gd2_2 >= 2) & ((__gd2_1 - 1) + (__gd2_2 - 2) * 1023 + 1 <= 1023 * 1023)
                            __ow_tb_g2_5 = tb[__gf_2 + -1025]
                            __oldb_0_g2_5 = __ow_tb_g2_5
                            __cse_89_g2_5 = 0.2f0__oldb_0_g2_5
                            __ga_ub = __ga_ub + __cse_89_g2_5
                            __gh_ub = 1
            end
            if __gh_ub > 0
                ub[__gf_2] = ub[__gf_2] + __ga_ub
            end
            return nothing
        end
end
function k_g0m_n1023!(tb, ub)
    @inbounds begin
            __tid = ((blockIdx()).x - 1) * (blockDim()).x + (threadIdx()).x
            if __tid > div((((1025 + 0) + 1) + 1023 + 1025 * (div(1023 * 1023 - 1, max(1023, 1)) + 1)) - (0 + 2), 1) + 1
                return nothing
            end
            __gf_1 = (0 + 2) + (__tid - 1)
            __ga_tb = 0.0f0
            __gh_tb = 0
            __gu_1 = __gf_1 + (-0 - 1)
            __gd1_1 = mod(__gu_1, 1025)
            __gd1_2 = div(__gu_1, 1025)
            if (__gd1_1 >= 1) & (__gd1_1 <= 1023) & (__gd1_2 >= 0) & ((__gd1_1 - 1) + __gd1_2 * 1023 + 1 <= 1023 * 1023)
                            __ow_ub_g1_1 = ub[__gf_1 + 1025]
                            __oldb_0_g1_1 = __ow_ub_g1_1
                            __cse_87_g1_1 = 0.2f0__oldb_0_g1_1
                            __ga_tb = __ga_tb + __cse_87_g1_1
                            __gh_tb = 1
            end
            if (__gd1_1 >= 0) & (__gd1_1 <= 1023 - 1) & (__gd1_2 >= 1) & (__gd1_1 + (__gd1_2 - 1) * 1023 + 1 <= 1023 * 1023)
                            __ow_ub_g1_2 = ub[__gf_1 + 1]
                            __oldb_0_g1_2 = __ow_ub_g1_2
                            __cse_87_g1_2 = 0.2f0__oldb_0_g1_2
                            __ga_tb = __ga_tb + __cse_87_g1_2
                            __gh_tb = 1
            end
            if (__gd1_1 >= 1) & (__gd1_1 <= 1023) & (__gd1_2 >= 1) & ((__gd1_1 - 1) + (__gd1_2 - 1) * 1023 + 1 <= 1023 * 1023)
                            __ow_ub_g1_3 = ub[__gf_1]
                            __oldb_0_g1_3 = __ow_ub_g1_3
                            __cse_87_g1_3 = 0.2f0__oldb_0_g1_3
                            __ga_tb = __ga_tb + __cse_87_g1_3
                            __gh_tb = 1
            end
            if (__gd1_1 >= 2) & (__gd1_1 <= 1023 + 1) & (__gd1_2 >= 1) & ((__gd1_1 - 2) + (__gd1_2 - 1) * 1023 + 1 <= 1023 * 1023)
                            __ow_ub_g1_4 = ub[__gf_1 + -1]
                            __oldb_0_g1_4 = __ow_ub_g1_4
                            __cse_87_g1_4 = 0.2f0__oldb_0_g1_4
                            __ga_tb = __ga_tb + __cse_87_g1_4
                            __gh_tb = 1
            end
            if (__gd1_1 >= 1) & (__gd1_1 <= 1023) & (__gd1_2 >= 2) & ((__gd1_1 - 1) + (__gd1_2 - 2) * 1023 + 1 <= 1023 * 1023)
                            __ow_ub_g1_5 = ub[__gf_1 + -1025]
                            __oldb_0_g1_5 = __ow_ub_g1_5
                            __cse_87_g1_5 = 0.2f0__oldb_0_g1_5
                            __ga_tb = __ga_tb + __cse_87_g1_5
                            __gh_tb = 1
            end
            if __gh_tb > 0
                tb[__gf_1] = tb[__gf_1] + __ga_tb
            end
            return nothing
        end
end
function k_r0p_n1023!(fb, hh1, ub)
    @inbounds begin
            __tid = ((blockIdx()).x - 1) * (blockDim()).x + (threadIdx()).x
            if __tid > div(1 - 1023 * 1023, -1) + 1
                return nothing
            end
            __gr_1 = 1023 * 1023 + (__tid - 1) * -1
            __icse_86 = __gr_1 - 1
            i = mod(__icse_86, 1023) + 1
            j = div(__icse_86, 1023) + 1
            p = 0 + j * 1025 + i + 1
            __oldb_0 = ub[p]
            ub[p] = 0.0f0
            __cse_87 = 0.2f0__oldb_0
            fb[p] += hh1 * __cse_87
            return nothing
        end
end
function k_r0_n1023!(fb, hh1, ub)
    @inbounds begin
            __tid = ((blockIdx()).x - 1) * (blockDim()).x + (threadIdx()).x
            if __tid > div(1 - 1023 * 1023, -1) + 1
                return nothing
            end
            __gr_1 = 1023 * 1023 + (__tid - 1) * -1
            __icse_86 = __gr_1 - 1
            i = mod(__icse_86, 1023) + 1
            j = div(__icse_86, 1023) + 1
            p = 0 + j * 1025 + i + 1
            __oldb_0 = ub[p]
            ub[p] = 0.0f0
            __cse_87 = 0.2f0__oldb_0
            CUDA.@atomic fb[p] += hh1 * __cse_87
            return nothing
        end
end
function k_f0m_n2047!(fb, hh1, tb, ub)
    @inbounds begin
            __tid = ((blockIdx()).x - 1) * (blockDim()).x + (threadIdx()).x
            if __tid > div((((2049 + 0) + 1) + 2047 + 2049 * (div(2047 * 2047 - 1, max(2047, 1)) + 1)) - (0 + 2), 1) + 1
                return nothing
            end
            __gf_2 = (0 + 2) + (__tid - 1)
            __ga_ub = 0.0f0
            __gh_ub = 0
            __gu_2 = __gf_2 + (-0 - 1)
            __gd2_1 = mod(__gu_2, 2049)
            __gd2_2 = div(__gu_2, 2049)
            if (__gd2_1 >= 1) & (__gd2_1 <= 2047) & (__gd2_2 >= 1) & ((__gd2_1 - 1) + (__gd2_2 - 1) * 2047 + 1 <= 2047 * 2047)
                            __oldb_0_z2 = ub[__gf_2]
                            ub[__gf_2] = 0.0f0
                            __cse_87_z2 = 0.2f0__oldb_0_z2
                            fb[__gf_2] = fb[__gf_2] + hh1 * __cse_87_z2
            end
            if (__gd2_1 >= 1) & (__gd2_1 <= 2047) & (__gd2_2 >= 0) & ((__gd2_1 - 1) + __gd2_2 * 2047 + 1 <= 2047 * 2047)
                            __ow_tb_g2_1 = tb[__gf_2 + 2049]
                            __oldb_0_g2_1 = __ow_tb_g2_1
                            __cse_89_g2_1 = 0.2f0__oldb_0_g2_1
                            __ga_ub = __ga_ub + __cse_89_g2_1
                            __gh_ub = 1
            end
            if (__gd2_1 >= 0) & (__gd2_1 <= 2047 - 1) & (__gd2_2 >= 1) & (__gd2_1 + (__gd2_2 - 1) * 2047 + 1 <= 2047 * 2047)
                            __ow_tb_g2_2 = tb[__gf_2 + 1]
                            __oldb_0_g2_2 = __ow_tb_g2_2
                            __cse_89_g2_2 = 0.2f0__oldb_0_g2_2
                            __ga_ub = __ga_ub + __cse_89_g2_2
                            __gh_ub = 1
            end
            if (__gd2_1 >= 1) & (__gd2_1 <= 2047) & (__gd2_2 >= 1) & ((__gd2_1 - 1) + (__gd2_2 - 1) * 2047 + 1 <= 2047 * 2047)
                            __ow_tb_g2_3 = tb[__gf_2]
                            __oldb_0_g2_3 = __ow_tb_g2_3
                            __cse_89_g2_3 = 0.2f0__oldb_0_g2_3
                            __ga_ub = __ga_ub + __cse_89_g2_3
                            __gh_ub = 1
            end
            if (__gd2_1 >= 2) & (__gd2_1 <= 2047 + 1) & (__gd2_2 >= 1) & ((__gd2_1 - 2) + (__gd2_2 - 1) * 2047 + 1 <= 2047 * 2047)
                            __ow_tb_g2_4 = tb[__gf_2 + -1]
                            __oldb_0_g2_4 = __ow_tb_g2_4
                            __cse_89_g2_4 = 0.2f0__oldb_0_g2_4
                            __ga_ub = __ga_ub + __cse_89_g2_4
                            __gh_ub = 1
            end
            if (__gd2_1 >= 1) & (__gd2_1 <= 2047) & (__gd2_2 >= 2) & ((__gd2_1 - 1) + (__gd2_2 - 2) * 2047 + 1 <= 2047 * 2047)
                            __ow_tb_g2_5 = tb[__gf_2 + -2049]
                            __oldb_0_g2_5 = __ow_tb_g2_5
                            __cse_89_g2_5 = 0.2f0__oldb_0_g2_5
                            __ga_ub = __ga_ub + __cse_89_g2_5
                            __gh_ub = 1
            end
            if __gh_ub > 0
                ub[__gf_2] = ub[__gf_2] + __ga_ub
            end
            return nothing
        end
end
function k_g0m_n2047!(tb, ub)
    @inbounds begin
            __tid = ((blockIdx()).x - 1) * (blockDim()).x + (threadIdx()).x
            if __tid > div((((2049 + 0) + 1) + 2047 + 2049 * (div(2047 * 2047 - 1, max(2047, 1)) + 1)) - (0 + 2), 1) + 1
                return nothing
            end
            __gf_1 = (0 + 2) + (__tid - 1)
            __ga_tb = 0.0f0
            __gh_tb = 0
            __gu_1 = __gf_1 + (-0 - 1)
            __gd1_1 = mod(__gu_1, 2049)
            __gd1_2 = div(__gu_1, 2049)
            if (__gd1_1 >= 1) & (__gd1_1 <= 2047) & (__gd1_2 >= 0) & ((__gd1_1 - 1) + __gd1_2 * 2047 + 1 <= 2047 * 2047)
                            __ow_ub_g1_1 = ub[__gf_1 + 2049]
                            __oldb_0_g1_1 = __ow_ub_g1_1
                            __cse_87_g1_1 = 0.2f0__oldb_0_g1_1
                            __ga_tb = __ga_tb + __cse_87_g1_1
                            __gh_tb = 1
            end
            if (__gd1_1 >= 0) & (__gd1_1 <= 2047 - 1) & (__gd1_2 >= 1) & (__gd1_1 + (__gd1_2 - 1) * 2047 + 1 <= 2047 * 2047)
                            __ow_ub_g1_2 = ub[__gf_1 + 1]
                            __oldb_0_g1_2 = __ow_ub_g1_2
                            __cse_87_g1_2 = 0.2f0__oldb_0_g1_2
                            __ga_tb = __ga_tb + __cse_87_g1_2
                            __gh_tb = 1
            end
            if (__gd1_1 >= 1) & (__gd1_1 <= 2047) & (__gd1_2 >= 1) & ((__gd1_1 - 1) + (__gd1_2 - 1) * 2047 + 1 <= 2047 * 2047)
                            __ow_ub_g1_3 = ub[__gf_1]
                            __oldb_0_g1_3 = __ow_ub_g1_3
                            __cse_87_g1_3 = 0.2f0__oldb_0_g1_3
                            __ga_tb = __ga_tb + __cse_87_g1_3
                            __gh_tb = 1
            end
            if (__gd1_1 >= 2) & (__gd1_1 <= 2047 + 1) & (__gd1_2 >= 1) & ((__gd1_1 - 2) + (__gd1_2 - 1) * 2047 + 1 <= 2047 * 2047)
                            __ow_ub_g1_4 = ub[__gf_1 + -1]
                            __oldb_0_g1_4 = __ow_ub_g1_4
                            __cse_87_g1_4 = 0.2f0__oldb_0_g1_4
                            __ga_tb = __ga_tb + __cse_87_g1_4
                            __gh_tb = 1
            end
            if (__gd1_1 >= 1) & (__gd1_1 <= 2047) & (__gd1_2 >= 2) & ((__gd1_1 - 1) + (__gd1_2 - 2) * 2047 + 1 <= 2047 * 2047)
                            __ow_ub_g1_5 = ub[__gf_1 + -2049]
                            __oldb_0_g1_5 = __ow_ub_g1_5
                            __cse_87_g1_5 = 0.2f0__oldb_0_g1_5
                            __ga_tb = __ga_tb + __cse_87_g1_5
                            __gh_tb = 1
            end
            if __gh_tb > 0
                tb[__gf_1] = tb[__gf_1] + __ga_tb
            end
            return nothing
        end
end
function k_r0p_n2047!(fb, hh1, ub)
    @inbounds begin
            __tid = ((blockIdx()).x - 1) * (blockDim()).x + (threadIdx()).x
            if __tid > div(1 - 2047 * 2047, -1) + 1
                return nothing
            end
            __gr_1 = 2047 * 2047 + (__tid - 1) * -1
            __icse_86 = __gr_1 - 1
            i = mod(__icse_86, 2047) + 1
            j = div(__icse_86, 2047) + 1
            p = 0 + j * 2049 + i + 1
            __oldb_0 = ub[p]
            ub[p] = 0.0f0
            __cse_87 = 0.2f0__oldb_0
            fb[p] += hh1 * __cse_87
            return nothing
        end
end
function k_r0_n2047!(fb, hh1, ub)
    @inbounds begin
            __tid = ((blockIdx()).x - 1) * (blockDim()).x + (threadIdx()).x
            if __tid > div(1 - 2047 * 2047, -1) + 1
                return nothing
            end
            __gr_1 = 2047 * 2047 + (__tid - 1) * -1
            __icse_86 = __gr_1 - 1
            i = mod(__icse_86, 2047) + 1
            j = div(__icse_86, 2047) + 1
            p = 0 + j * 2049 + i + 1
            __oldb_0 = ub[p]
            ub[p] = 0.0f0
            __cse_87 = 0.2f0__oldb_0
            CUDA.@atomic fb[p] += hh1 * __cse_87
            return nothing
        end
end
# constants for n = 1023
function k_g0_n1023!(tb, ub)
    @inbounds begin
            __tid = ((blockIdx()).x - 1) * (blockDim()).x + (threadIdx()).x
            if __tid > div((((1025 + 0) + 1) + 1023 + 1025 * (div(1023 * 1023 - 1, max(1023, 1)) + 1)) - (0 + 2), 1) + 1
                return nothing
            end
            __gf_1 = (0 + 2) + (__tid - 1)
            __ga_tb = 0.0f0
            __gh_tb = 0
            __gu_1 = __gf_1 + (-0 - 1)
            __gd1_1 = mod(__gu_1, 1025)
            __gd1_2 = div(__gu_1, 1025)
            if __gd1_1 >= 1
                if __gd1_1 <= 1023
                    if __gd1_2 >= 0
                        if (__gd1_1 - 1) + __gd1_2 * 1023 + 1 <= 1023 * 1023
                            __ow_ub_g1_1 = ub[__gf_1 + 1025]
                            __oldb_0_g1_1 = __ow_ub_g1_1
                            __cse_87_g1_1 = 0.2f0__oldb_0_g1_1
                            __ga_tb = __ga_tb + __cse_87_g1_1
                            __gh_tb = 1
                        end
                    end
                end
            end
            if __gd1_1 >= 0
                if __gd1_1 <= 1023 - 1
                    if __gd1_2 >= 1
                        if __gd1_1 + (__gd1_2 - 1) * 1023 + 1 <= 1023 * 1023
                            __ow_ub_g1_2 = ub[__gf_1 + 1]
                            __oldb_0_g1_2 = __ow_ub_g1_2
                            __cse_87_g1_2 = 0.2f0__oldb_0_g1_2
                            __ga_tb = __ga_tb + __cse_87_g1_2
                            __gh_tb = 1
                        end
                    end
                end
            end
            if __gd1_1 >= 1
                if __gd1_1 <= 1023
                    if __gd1_2 >= 1
                        if (__gd1_1 - 1) + (__gd1_2 - 1) * 1023 + 1 <= 1023 * 1023
                            __ow_ub_g1_3 = ub[__gf_1]
                            __oldb_0_g1_3 = __ow_ub_g1_3
                            __cse_87_g1_3 = 0.2f0__oldb_0_g1_3
                            __ga_tb = __ga_tb + __cse_87_g1_3
                            __gh_tb = 1
                        end
                    end
                end
            end
            if __gd1_1 >= 2
                if __gd1_1 <= 1023 + 1
                    if __gd1_2 >= 1
                        if (__gd1_1 - 2) + (__gd1_2 - 1) * 1023 + 1 <= 1023 * 1023
                            __ow_ub_g1_4 = ub[__gf_1 + -1]
                            __oldb_0_g1_4 = __ow_ub_g1_4
                            __cse_87_g1_4 = 0.2f0__oldb_0_g1_4
                            __ga_tb = __ga_tb + __cse_87_g1_4
                            __gh_tb = 1
                        end
                    end
                end
            end
            if __gd1_1 >= 1
                if __gd1_1 <= 1023
                    if __gd1_2 >= 2
                        if (__gd1_1 - 1) + (__gd1_2 - 2) * 1023 + 1 <= 1023 * 1023
                            __ow_ub_g1_5 = ub[__gf_1 + -1025]
                            __oldb_0_g1_5 = __ow_ub_g1_5
                            __cse_87_g1_5 = 0.2f0__oldb_0_g1_5
                            __ga_tb = __ga_tb + __cse_87_g1_5
                            __gh_tb = 1
                        end
                    end
                end
            end
            if __gh_tb > 0
                tb[__gf_1] = tb[__gf_1] + __ga_tb
            end
            return nothing
        end
end
function k_f0_n1023!(fb, hh1, tb, ub)
    @inbounds begin
            __tid = ((blockIdx()).x - 1) * (blockDim()).x + (threadIdx()).x
            if __tid > div((((1025 + 0) + 1) + 1023 + 1025 * (div(1023 * 1023 - 1, max(1023, 1)) + 1)) - (0 + 2), 1) + 1
                return nothing
            end
            __gf_2 = (0 + 2) + (__tid - 1)
            __ga_ub = 0.0f0
            __gh_ub = 0
            __gu_2 = __gf_2 + (-0 - 1)
            __gd2_1 = mod(__gu_2, 1025)
            __gd2_2 = div(__gu_2, 1025)
            if __gd2_1 >= 1
                if __gd2_1 <= 1023
                    if __gd2_2 >= 1
                        if (__gd2_1 - 1) + (__gd2_2 - 1) * 1023 + 1 <= 1023 * 1023
                            __oldb_0_z2 = ub[__gf_2]
                            ub[__gf_2] = 0.0f0
                            __cse_87_z2 = 0.2f0__oldb_0_z2
                            fb[__gf_2] = fb[__gf_2] + hh1 * __cse_87_z2
                        end
                    end
                end
            end
            if __gd2_1 >= 1
                if __gd2_1 <= 1023
                    if __gd2_2 >= 0
                        if (__gd2_1 - 1) + __gd2_2 * 1023 + 1 <= 1023 * 1023
                            __ow_tb_g2_1 = tb[__gf_2 + 1025]
                            __oldb_0_g2_1 = __ow_tb_g2_1
                            __cse_89_g2_1 = 0.2f0__oldb_0_g2_1
                            __ga_ub = __ga_ub + __cse_89_g2_1
                            __gh_ub = 1
                        end
                    end
                end
            end
            if __gd2_1 >= 0
                if __gd2_1 <= 1023 - 1
                    if __gd2_2 >= 1
                        if __gd2_1 + (__gd2_2 - 1) * 1023 + 1 <= 1023 * 1023
                            __ow_tb_g2_2 = tb[__gf_2 + 1]
                            __oldb_0_g2_2 = __ow_tb_g2_2
                            __cse_89_g2_2 = 0.2f0__oldb_0_g2_2
                            __ga_ub = __ga_ub + __cse_89_g2_2
                            __gh_ub = 1
                        end
                    end
                end
            end
            if __gd2_1 >= 1
                if __gd2_1 <= 1023
                    if __gd2_2 >= 1
                        if (__gd2_1 - 1) + (__gd2_2 - 1) * 1023 + 1 <= 1023 * 1023
                            __ow_tb_g2_3 = tb[__gf_2]
                            __oldb_0_g2_3 = __ow_tb_g2_3
                            __cse_89_g2_3 = 0.2f0__oldb_0_g2_3
                            __ga_ub = __ga_ub + __cse_89_g2_3
                            __gh_ub = 1
                        end
                    end
                end
            end
            if __gd2_1 >= 2
                if __gd2_1 <= 1023 + 1
                    if __gd2_2 >= 1
                        if (__gd2_1 - 2) + (__gd2_2 - 1) * 1023 + 1 <= 1023 * 1023
                            __ow_tb_g2_4 = tb[__gf_2 + -1]
                            __oldb_0_g2_4 = __ow_tb_g2_4
                            __cse_89_g2_4 = 0.2f0__oldb_0_g2_4
                            __ga_ub = __ga_ub + __cse_89_g2_4
                            __gh_ub = 1
                        end
                    end
                end
            end
            if __gd2_1 >= 1
                if __gd2_1 <= 1023
                    if __gd2_2 >= 2
                        if (__gd2_1 - 1) + (__gd2_2 - 2) * 1023 + 1 <= 1023 * 1023
                            __ow_tb_g2_5 = tb[__gf_2 + -1025]
                            __oldb_0_g2_5 = __ow_tb_g2_5
                            __cse_89_g2_5 = 0.2f0__oldb_0_g2_5
                            __ga_ub = __ga_ub + __cse_89_g2_5
                            __gh_ub = 1
                        end
                    end
                end
            end
            if __gh_ub > 0
                ub[__gf_2] = ub[__gf_2] + __ga_ub
            end
            return nothing
        end
end
# constants for n = 2047
function k_g0_n2047!(tb, ub)
    @inbounds begin
            __tid = ((blockIdx()).x - 1) * (blockDim()).x + (threadIdx()).x
            if __tid > div((((2049 + 0) + 1) + 2047 + 2049 * (div(2047 * 2047 - 1, max(2047, 1)) + 1)) - (0 + 2), 1) + 1
                return nothing
            end
            __gf_1 = (0 + 2) + (__tid - 1)
            __ga_tb = 0.0f0
            __gh_tb = 0
            __gu_1 = __gf_1 + (-0 - 1)
            __gd1_1 = mod(__gu_1, 2049)
            __gd1_2 = div(__gu_1, 2049)
            if __gd1_1 >= 1
                if __gd1_1 <= 2047
                    if __gd1_2 >= 0
                        if (__gd1_1 - 1) + __gd1_2 * 2047 + 1 <= 2047 * 2047
                            __ow_ub_g1_1 = ub[__gf_1 + 2049]
                            __oldb_0_g1_1 = __ow_ub_g1_1
                            __cse_87_g1_1 = 0.2f0__oldb_0_g1_1
                            __ga_tb = __ga_tb + __cse_87_g1_1
                            __gh_tb = 1
                        end
                    end
                end
            end
            if __gd1_1 >= 0
                if __gd1_1 <= 2047 - 1
                    if __gd1_2 >= 1
                        if __gd1_1 + (__gd1_2 - 1) * 2047 + 1 <= 2047 * 2047
                            __ow_ub_g1_2 = ub[__gf_1 + 1]
                            __oldb_0_g1_2 = __ow_ub_g1_2
                            __cse_87_g1_2 = 0.2f0__oldb_0_g1_2
                            __ga_tb = __ga_tb + __cse_87_g1_2
                            __gh_tb = 1
                        end
                    end
                end
            end
            if __gd1_1 >= 1
                if __gd1_1 <= 2047
                    if __gd1_2 >= 1
                        if (__gd1_1 - 1) + (__gd1_2 - 1) * 2047 + 1 <= 2047 * 2047
                            __ow_ub_g1_3 = ub[__gf_1]
                            __oldb_0_g1_3 = __ow_ub_g1_3
                            __cse_87_g1_3 = 0.2f0__oldb_0_g1_3
                            __ga_tb = __ga_tb + __cse_87_g1_3
                            __gh_tb = 1
                        end
                    end
                end
            end
            if __gd1_1 >= 2
                if __gd1_1 <= 2047 + 1
                    if __gd1_2 >= 1
                        if (__gd1_1 - 2) + (__gd1_2 - 1) * 2047 + 1 <= 2047 * 2047
                            __ow_ub_g1_4 = ub[__gf_1 + -1]
                            __oldb_0_g1_4 = __ow_ub_g1_4
                            __cse_87_g1_4 = 0.2f0__oldb_0_g1_4
                            __ga_tb = __ga_tb + __cse_87_g1_4
                            __gh_tb = 1
                        end
                    end
                end
            end
            if __gd1_1 >= 1
                if __gd1_1 <= 2047
                    if __gd1_2 >= 2
                        if (__gd1_1 - 1) + (__gd1_2 - 2) * 2047 + 1 <= 2047 * 2047
                            __ow_ub_g1_5 = ub[__gf_1 + -2049]
                            __oldb_0_g1_5 = __ow_ub_g1_5
                            __cse_87_g1_5 = 0.2f0__oldb_0_g1_5
                            __ga_tb = __ga_tb + __cse_87_g1_5
                            __gh_tb = 1
                        end
                    end
                end
            end
            if __gh_tb > 0
                tb[__gf_1] = tb[__gf_1] + __ga_tb
            end
            return nothing
        end
end
function k_f0_n2047!(fb, hh1, tb, ub)
    @inbounds begin
            __tid = ((blockIdx()).x - 1) * (blockDim()).x + (threadIdx()).x
            if __tid > div((((2049 + 0) + 1) + 2047 + 2049 * (div(2047 * 2047 - 1, max(2047, 1)) + 1)) - (0 + 2), 1) + 1
                return nothing
            end
            __gf_2 = (0 + 2) + (__tid - 1)
            __ga_ub = 0.0f0
            __gh_ub = 0
            __gu_2 = __gf_2 + (-0 - 1)
            __gd2_1 = mod(__gu_2, 2049)
            __gd2_2 = div(__gu_2, 2049)
            if __gd2_1 >= 1
                if __gd2_1 <= 2047
                    if __gd2_2 >= 1
                        if (__gd2_1 - 1) + (__gd2_2 - 1) * 2047 + 1 <= 2047 * 2047
                            __oldb_0_z2 = ub[__gf_2]
                            ub[__gf_2] = 0.0f0
                            __cse_87_z2 = 0.2f0__oldb_0_z2
                            fb[__gf_2] = fb[__gf_2] + hh1 * __cse_87_z2
                        end
                    end
                end
            end
            if __gd2_1 >= 1
                if __gd2_1 <= 2047
                    if __gd2_2 >= 0
                        if (__gd2_1 - 1) + __gd2_2 * 2047 + 1 <= 2047 * 2047
                            __ow_tb_g2_1 = tb[__gf_2 + 2049]
                            __oldb_0_g2_1 = __ow_tb_g2_1
                            __cse_89_g2_1 = 0.2f0__oldb_0_g2_1
                            __ga_ub = __ga_ub + __cse_89_g2_1
                            __gh_ub = 1
                        end
                    end
                end
            end
            if __gd2_1 >= 0
                if __gd2_1 <= 2047 - 1
                    if __gd2_2 >= 1
                        if __gd2_1 + (__gd2_2 - 1) * 2047 + 1 <= 2047 * 2047
                            __ow_tb_g2_2 = tb[__gf_2 + 1]
                            __oldb_0_g2_2 = __ow_tb_g2_2
                            __cse_89_g2_2 = 0.2f0__oldb_0_g2_2
                            __ga_ub = __ga_ub + __cse_89_g2_2
                            __gh_ub = 1
                        end
                    end
                end
            end
            if __gd2_1 >= 1
                if __gd2_1 <= 2047
                    if __gd2_2 >= 1
                        if (__gd2_1 - 1) + (__gd2_2 - 1) * 2047 + 1 <= 2047 * 2047
                            __ow_tb_g2_3 = tb[__gf_2]
                            __oldb_0_g2_3 = __ow_tb_g2_3
                            __cse_89_g2_3 = 0.2f0__oldb_0_g2_3
                            __ga_ub = __ga_ub + __cse_89_g2_3
                            __gh_ub = 1
                        end
                    end
                end
            end
            if __gd2_1 >= 2
                if __gd2_1 <= 2047 + 1
                    if __gd2_2 >= 1
                        if (__gd2_1 - 2) + (__gd2_2 - 1) * 2047 + 1 <= 2047 * 2047
                            __ow_tb_g2_4 = tb[__gf_2 + -1]
                            __oldb_0_g2_4 = __ow_tb_g2_4
                            __cse_89_g2_4 = 0.2f0__oldb_0_g2_4
                            __ga_ub = __ga_ub + __cse_89_g2_4
                            __gh_ub = 1
                        end
                    end
                end
            end
            if __gd2_1 >= 1
                if __gd2_1 <= 2047
                    if __gd2_2 >= 2
                        if (__gd2_1 - 1) + (__gd2_2 - 2) * 2047 + 1 <= 2047 * 2047
                            __ow_tb_g2_5 = tb[__gf_2 + -2049]
                            __oldb_0_g2_5 = __ow_tb_g2_5
                            __cse_89_g2_5 = 0.2f0__oldb_0_g2_5
                            __ga_ub = __ga_ub + __cse_89_g2_5
                            __gh_ub = 1
                        end
                    end
                end
            end
            if __gh_ub > 0
                ub[__gf_2] = ub[__gf_2] + __ga_ub
            end
            return nothing
        end
end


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
add!("g0_generated_T128", "g", "generated_runtime", (fb, tb, ub, hh, n) -> @l1(128, ng(n), k_g0!(n + 2, n, 0, tb, ub)))
add!("f0_generated_T128", "f", "generated_runtime", (fb, tb, ub, hh, n) -> @l1(128, ng(n), k_f0!(fb, hh, n + 2, n, 0, tb, ub)))
add!("g0_generated_T256", "g", "generated_runtime", (fb, tb, ub, hh, n) -> @l1(256, ng(n), k_g0!(n + 2, n, 0, tb, ub)))
add!("f0_generated_T256", "f", "generated_runtime", (fb, tb, ub, hh, n) -> @l1(256, ng(n), k_f0!(fb, hh, n + 2, n, 0, tb, ub)))
add!("g0_generated_T512", "g", "generated_runtime", (fb, tb, ub, hh, n) -> @l1(512, ng(n), k_g0!(n + 2, n, 0, tb, ub)))
add!("f0_generated_T512", "f", "generated_runtime", (fb, tb, ub, hh, n) -> @l1(512, ng(n), k_f0!(fb, hh, n + 2, n, 0, tb, ub)))
add!("r0_generated_T256", "r", "generated_runtime", (fb, tb, ub, hh, n) -> @l1(256, n * n, k_r0!(fb, hh, n + 2, n, 0, ub)))
add!("s0_T_scatter_generated_T256", "s", "generated_runtime", (fb, tb, ub, hh, n) -> @l1(256, n * n, k_s0!(fb, hh, n + 2, n, 0, tb, ub)))
add!("s0e_T_scatter_zero_last_T256", "s", "generated_variant", (fb, tb, ub, hh, n) -> @l1(256, n * n, k_s0e!(fb, hh, n + 2, n, 0, tb, ub)))
add!("r0e_residual_zero_last_T256", "r", "generated_variant", (fb, tb, ub, hh, n) -> @l1(256, n * n, k_r0e!(fb, hh, n + 2, n, 0, ub)))
add!("r0pe_residual_plain_zero_last_T256", "r", "generated_variant", (fb, tb, ub, hh, n) -> @l1(256, n * n, k_r0pe!(fb, hh, n + 2, n, 0, ub)))
add!("g0m_generated_variant_T256", "g", "generated_variant", (fb, tb, ub, hh, n) -> @l1(256, ng(n), k_g0m!(n + 2, n, 0, tb, ub)))
add!("f0m_generated_variant_T256", "f", "generated_variant", (fb, tb, ub, hh, n) -> @l1(256, ng(n), k_f0m!(fb, hh, n + 2, n, 0, tb, ub)))
add!("r0p_generated_plain_T256", "r", "generated_variant", (fb, tb, ub, hh, n) -> @l1(256, n * n, k_r0p!(fb, hh, n + 2, n, 0, ub)))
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
    n == 1023 && add2!("f0mc_generated_variant_const_T256", "f", "generated_const", (fb, tb, ub, hh, n) -> @l1(256, ng(n), k_f0m_n1023!(fb, hh, tb, ub)))
    n == 1023 && add2!("g0mc_generated_variant_const_T256", "g", "generated_const", (fb, tb, ub, hh, n) -> @l1(256, ng(n), k_g0m_n1023!(tb, ub)))
    n == 1023 && add2!("r0c_generated_const_T256", "r", "generated_const", (fb, tb, ub, hh, n) -> @l1(256, n * n, k_r0_n1023!(fb, hh, ub)))
    n == 1023 && add2!("r0pc_generated_plain_const_T256", "r", "generated_const", (fb, tb, ub, hh, n) -> @l1(256, n * n, k_r0p_n1023!(fb, hh, ub)))
    n == 2047 && add2!("f0mc_generated_variant_const_T256", "f", "generated_const", (fb, tb, ub, hh, n) -> @l1(256, ng(n), k_f0m_n2047!(fb, hh, tb, ub)))
    n == 2047 && add2!("g0mc_generated_variant_const_T256", "g", "generated_const", (fb, tb, ub, hh, n) -> @l1(256, ng(n), k_g0m_n2047!(tb, ub)))
    n == 2047 && add2!("r0c_generated_const_T256", "r", "generated_const", (fb, tb, ub, hh, n) -> @l1(256, n * n, k_r0_n2047!(fb, hh, ub)))
    n == 2047 && add2!("r0pc_generated_plain_const_T256", "r", "generated_const", (fb, tb, ub, hh, n) -> @l1(256, n * n, k_r0p_n2047!(fb, hh, ub)))
    n == 1023 && add2!("g0c_generated_const_T128", "g", "generated_const", (fb, tb, ub, hh, n) -> @l1(128, ng(n), k_g0_n1023!(tb, ub)))
    n == 1023 && add2!("f0c_generated_const_T128", "f", "generated_const", (fb, tb, ub, hh, n) -> @l1(128, ng(n), k_f0_n1023!(fb, hh, tb, ub)))
    n == 1023 && add2!("g0c_generated_const_T256", "g", "generated_const", (fb, tb, ub, hh, n) -> @l1(256, ng(n), k_g0_n1023!(tb, ub)))
    n == 1023 && add2!("f0c_generated_const_T256", "f", "generated_const", (fb, tb, ub, hh, n) -> @l1(256, ng(n), k_f0_n1023!(fb, hh, tb, ub)))
    n == 1023 && add2!("g0c_generated_const_T512", "g", "generated_const", (fb, tb, ub, hh, n) -> @l1(512, ng(n), k_g0_n1023!(tb, ub)))
    n == 1023 && add2!("f0c_generated_const_T512", "f", "generated_const", (fb, tb, ub, hh, n) -> @l1(512, ng(n), k_f0_n1023!(fb, hh, tb, ub)))
    n == 2047 && add2!("g0c_generated_const_T128", "g", "generated_const", (fb, tb, ub, hh, n) -> @l1(128, ng(n), k_g0_n2047!(tb, ub)))
    n == 2047 && add2!("f0c_generated_const_T128", "f", "generated_const", (fb, tb, ub, hh, n) -> @l1(128, ng(n), k_f0_n2047!(fb, hh, tb, ub)))
    n == 2047 && add2!("g0c_generated_const_T256", "g", "generated_const", (fb, tb, ub, hh, n) -> @l1(256, ng(n), k_g0_n2047!(tb, ub)))
    n == 2047 && add2!("f0c_generated_const_T256", "f", "generated_const", (fb, tb, ub, hh, n) -> @l1(256, ng(n), k_f0_n2047!(fb, hh, tb, ub)))
    n == 2047 && add2!("g0c_generated_const_T512", "g", "generated_const", (fb, tb, ub, hh, n) -> @l1(512, ng(n), k_g0_n2047!(tb, ub)))
    n == 2047 && add2!("f0c_generated_const_T512", "f", "generated_const", (fb, tb, ub, hh, n) -> @l1(512, ng(n), k_f0_n2047!(fb, hh, tb, ub)))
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
