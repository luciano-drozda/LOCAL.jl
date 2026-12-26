# burgers2d_multi(u, v, un, vn, n, npairs)
#
# The time loop of burgers2d_step inside the kernel: 2 * npairs explicit steps of the 2D viscous Burgers equations (periodic grid, first-order upwind),
# ping-pong between (u, v) and (un, vn). The kernel is nonlinear, so the adjoint saves a tape in the time loop: it is the case for checkpoint = true.
# The pair loop carries the velocity from one pass to the next, so it stays sequential. Each inner loop is one launch.
#
# u: x velocity, length n^2, x index fastest, input and final state
# v: y velocity, length n^2, input and final state
# un: scratch x velocity, length n^2, overwritten
# vn: scratch y velocity, length n^2, overwritten
# n: number of cells per direction
# npairs: number of (u -> un, un -> u) pairs of steps
function burgers2d_multi(u, v, un, vn, n, npairs)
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
            uc = u[idx]
            vc = v[idx]
            # upwind weights: the positive part of the speed looks west/south, the negative part east/north
            upos = max(uc, 0.0)
            uneg = min(uc, 0.0)
            vpos = max(vc, 0.0)
            vneg = min(vc, 0.0)
            un[idx] = uc - 0.1 * (upos * (uc - u[iw]) + uneg * (u[ie] - uc) + vpos * (uc - u[is]) + vneg * (u[inn] - uc)) + 0.05 * (u[iw] + u[ie] + u[is] + u[inn] - 4.0 * uc)
            vn[idx] = vc - 0.1 * (upos * (vc - v[iw]) + uneg * (v[ie] - vc) + vpos * (vc - v[is]) + vneg * (v[inn] - vc)) + 0.05 * (v[iw] + v[ie] + v[is] + v[inn] - 4.0 * vc)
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
            uc = un[idx]
            vc = vn[idx]
            # upwind weights: the positive part of the speed looks west/south, the negative part east/north
            upos = max(uc, 0.0)
            uneg = min(uc, 0.0)
            vpos = max(vc, 0.0)
            vneg = min(vc, 0.0)
            u[idx] = uc - 0.1 * (upos * (uc - un[iw]) + uneg * (un[ie] - uc) + vpos * (uc - un[is]) + vneg * (un[inn] - uc)) + 0.05 * (un[iw] + un[ie] + un[is] + un[inn] - 4.0 * uc)
            v[idx] = vc - 0.1 * (upos * (vc - vn[iw]) + uneg * (vn[ie] - vc) + vpos * (vc - vn[is]) + vneg * (vn[inn] - vc)) + 0.05 * (vn[iw] + vn[ie] + vn[is] + vn[inn] - 4.0 * vc)
        end
    end
    return nothing
end
