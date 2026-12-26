# burgers2d_multi_inline(u, v, un, vn, n, npairs)
#
# The computation of burgers2d_multi with the local floats (uc, vc, upos, uneg, vpos, vneg) written out in the two statements of each cell loop.
# Reason: STADE saves the old value of a local float that a loop body assigns. In an adjoint with two cell loops in sequence, that save ties each
# iteration to the one before it, and the GPU stage runs the loop on one thread. This form has no local float, so the cell loops are kernels.
# The integer index locals are not saved.
#
# u: x velocity, length n^2, x index fastest, input and final state
# v: y velocity, length n^2, input and final state
# un: scratch x velocity, length n^2, overwritten
# vn: scratch y velocity, length n^2, overwritten
# n: number of cells per direction
# npairs: number of (u -> un, un -> u) pairs of steps
function burgers2d_multi_inline(u, v, un, vn, n, npairs)
    # the pair loop carries the velocity from one pass to the next
    for t = 1:npairs
        # u -> un
        for idx = 1:n * n
            i = mod(idx - 1, n) + 1
            j = div(idx - 1, n) + 1
            im = mod(i - 2, n) + 1
            ip = mod(i, n) + 1
            jm = mod(j - 2, n) + 1
            jp = mod(j, n) + 1
            iw = (j - 1) * n + im
            ie = (j - 1) * n + ip
            is = (jm - 1) * n + i
            inn = (jp - 1) * n + i
            # upwind advection (the positive part of the speed looks west/south, the negative part east/north) and diffusion
            un[idx] = u[idx] - 0.1 * (max(u[idx], 0.0) * (u[idx] - u[iw]) + min(u[idx], 0.0) * (u[ie] - u[idx]) + max(v[idx], 0.0) * (u[idx] - u[is]) + min(v[idx], 0.0) * (u[inn] - u[idx])) + 0.05 * (u[iw] + u[ie] + u[is] + u[inn] - 4.0 * u[idx])
            vn[idx] = v[idx] - 0.1 * (max(u[idx], 0.0) * (v[idx] - v[iw]) + min(u[idx], 0.0) * (v[ie] - v[idx]) + max(v[idx], 0.0) * (v[idx] - v[is]) + min(v[idx], 0.0) * (v[inn] - v[idx])) + 0.05 * (v[iw] + v[ie] + v[is] + v[inn] - 4.0 * v[idx])
        end
        # un -> u
        for idx = 1:n * n
            i = mod(idx - 1, n) + 1
            j = div(idx - 1, n) + 1
            im = mod(i - 2, n) + 1
            ip = mod(i, n) + 1
            jm = mod(j - 2, n) + 1
            jp = mod(j, n) + 1
            iw = (j - 1) * n + im
            ie = (j - 1) * n + ip
            is = (jm - 1) * n + i
            inn = (jp - 1) * n + i
            # upwind advection (the positive part of the speed looks west/south, the negative part east/north) and diffusion
            u[idx] = un[idx] - 0.1 * (max(un[idx], 0.0) * (un[idx] - un[iw]) + min(un[idx], 0.0) * (un[ie] - un[idx]) + max(vn[idx], 0.0) * (un[idx] - un[is]) + min(vn[idx], 0.0) * (un[inn] - un[idx])) + 0.05 * (un[iw] + un[ie] + un[is] + un[inn] - 4.0 * un[idx])
            v[idx] = vn[idx] - 0.1 * (max(un[idx], 0.0) * (vn[idx] - vn[iw]) + min(un[idx], 0.0) * (vn[ie] - vn[idx]) + max(vn[idx], 0.0) * (vn[idx] - vn[is]) + min(vn[idx], 0.0) * (vn[inn] - vn[idx])) + 0.05 * (vn[iw] + vn[ie] + vn[is] + vn[inn] - 4.0 * vn[idx])
        end
    end
    return nothing
end
