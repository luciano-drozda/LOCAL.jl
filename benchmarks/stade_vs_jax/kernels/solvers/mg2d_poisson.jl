# mg2d_poisson(u, f, r, t, nrm, nf, ncyc, npre, npost, ncs)
#
# Geometric multigrid solver of the 2D Poisson equation -laplace(u) = f on the unit square, u = 0 on the boundary.
# ncyc V-cycles, 8 grids, 5-point stencil, vertex-centered grids with nf = 2^k - 1 interior points per direction.
# Relaxation: weighted Jacobi with omega = 0.8, written to a second array, so every sweep is an independent loop.
# Restriction: full weighting. Prolongation: bilinear. Residual norm of the last iterate at the end.
# Every grid has a frame of zeros (one point wide), so the stencils need no branch at the boundary.
# All grids sit one after the other in each of the arrays u, f, r, t. Grid l has n_l x n_l interior points, row length n_l + 2,
# and starts at offset o_l; the point (i, j), 1 <= i, j <= n_l, of grid l is at index o_l + j * (n_l + 2) + i + 1. The grids are
# numbered from the finest (l = 1, n_1 = nf) to the coarsest, and n_(l+1) = (n_l - 1) / 2.
#
# u: solution. On grid 1 the initial guess on entry, the iterate on exit. The other grids hold the corrections (scratch). Frame must be 0.
# f: right-hand side. Grid 1 is the input. The other grids are written (restricted residuals). Frame must be 0.
# r: residual, scratch. Frame must be 0.
# t: second relaxation array, scratch. Frame must be 0.
# nrm: length-1 output, nrm[1] = sum of the squared residual of the final iterate on grid 1
# nf: interior points per direction on grid 1; nf + 1 must be divisible by 2^7 = 128
# ncyc: number of V-cycles
# npre: number of relaxation pairs (two sweeps each) before the restriction on every grid but the coarsest
# npost: number of relaxation pairs after the first post-relaxation sweep, which starts from the corrected iterate
# ncs: number of relaxation pairs on the coarsest grid
function mg2d_poisson(u, f, r, t, nrm, nf, ncyc, npre, npost, ncs)
    # sizes, offsets and squared mesh widths of every grid, assigned once, before the loops
    # squared mesh width of grid 1, h = 1 / (nf + 1)
    hh1 = 1.0 / ((nf + 1) * (nf + 1))
    n1 = nf
    ld1 = n1 + 2
    o1 = 0
    n2 = div(n1 - 1, 2)
    ld2 = n2 + 2
    o2 = o1 + ld1 * ld1
    hh2 = hh1 * 4.0
    n3 = div(n2 - 1, 2)
    ld3 = n3 + 2
    o3 = o2 + ld2 * ld2
    hh3 = hh2 * 4.0
    n4 = div(n3 - 1, 2)
    ld4 = n4 + 2
    o4 = o3 + ld3 * ld3
    hh4 = hh3 * 4.0
    n5 = div(n4 - 1, 2)
    ld5 = n5 + 2
    o5 = o4 + ld4 * ld4
    hh5 = hh4 * 4.0
    n6 = div(n5 - 1, 2)
    ld6 = n6 + 2
    o6 = o5 + ld5 * ld5
    hh6 = hh5 * 4.0
    n7 = div(n6 - 1, 2)
    ld7 = n7 + 2
    o7 = o6 + ld6 * ld6
    hh7 = hh6 * 4.0
    n8 = div(n7 - 1, 2)
    ld8 = n8 + 2
    o8 = o7 + ld7 * ld7
    hh8 = hh7 * 4.0
    # one V-cycle per pass; the iterate of the pass before is the initial guess of the next, so this loop stays sequential
    for cyc = 1:ncyc
        # ---- down leg: relax, residual, restrict
        # grid 1
        # relaxation pairs: sweep s + 1 reads what sweep s wrote, so this loop stays sequential
        for s = 1:npre
            # weighted Jacobi sweep u -> t, level 1
            for idx = 1:n1 * n1
                i = mod(idx - 1, n1) + 1
                j = div(idx - 1, n1) + 1
                p = o1 + j * ld1 + i + 1
                t[p] = 0.2 * u[p] + 0.2 * (u[p - 1] + u[p + 1] + u[p - ld1] + u[p + ld1] + hh1 * f[p])
            end
            # weighted Jacobi sweep t -> u, level 1
            for idx = 1:n1 * n1
                i = mod(idx - 1, n1) + 1
                j = div(idx - 1, n1) + 1
                p = o1 + j * ld1 + i + 1
                u[p] = 0.2 * t[p] + 0.2 * (t[p - 1] + t[p + 1] + t[p - ld1] + t[p + ld1] + hh1 * f[p])
            end
        end
        # residual, grid 1
        for idx = 1:n1 * n1
            i = mod(idx - 1, n1) + 1
            j = div(idx - 1, n1) + 1
            p = o1 + j * ld1 + i + 1
            r[p] = f[p] - (4.0 * u[p] - (u[p - 1] + u[p + 1] + u[p - ld1] + u[p + ld1])) / hh1
        end
        # full weighting of the residual of grid 1 gives the right-hand side of grid 2
        for idx = 1:n2 * n2
            i = mod(idx - 1, n2) + 1
            j = div(idx - 1, n2) + 1
            q = o2 + j * ld2 + i + 1
            pf = o1 + (2 * j) * ld1 + 2 * i + 1
            f[q] = 0.0625 * (r[pf - ld1 - 1] + r[pf - ld1 + 1] + r[pf + ld1 - 1] + r[pf + ld1 + 1]) + 0.125 * (r[pf - 1] + r[pf + 1] + r[pf - ld1] + r[pf + ld1]) + 0.25 * r[pf]
        end
        # grid 2
        # zero initial guess of the correction, grid 2
        for idx = 1:n2 * n2
            i = mod(idx - 1, n2) + 1
            j = div(idx - 1, n2) + 1
            p = o2 + j * ld2 + i + 1
            u[p] = 0.0
        end
        # relaxation pairs: sweep s + 1 reads what sweep s wrote, so this loop stays sequential
        for s = 1:npre
            # weighted Jacobi sweep u -> t, level 2
            for idx = 1:n2 * n2
                i = mod(idx - 1, n2) + 1
                j = div(idx - 1, n2) + 1
                p = o2 + j * ld2 + i + 1
                t[p] = 0.2 * u[p] + 0.2 * (u[p - 1] + u[p + 1] + u[p - ld2] + u[p + ld2] + hh2 * f[p])
            end
            # weighted Jacobi sweep t -> u, level 2
            for idx = 1:n2 * n2
                i = mod(idx - 1, n2) + 1
                j = div(idx - 1, n2) + 1
                p = o2 + j * ld2 + i + 1
                u[p] = 0.2 * t[p] + 0.2 * (t[p - 1] + t[p + 1] + t[p - ld2] + t[p + ld2] + hh2 * f[p])
            end
        end
        # residual, grid 2
        for idx = 1:n2 * n2
            i = mod(idx - 1, n2) + 1
            j = div(idx - 1, n2) + 1
            p = o2 + j * ld2 + i + 1
            r[p] = f[p] - (4.0 * u[p] - (u[p - 1] + u[p + 1] + u[p - ld2] + u[p + ld2])) / hh2
        end
        # full weighting of the residual of grid 2 gives the right-hand side of grid 3
        for idx = 1:n3 * n3
            i = mod(idx - 1, n3) + 1
            j = div(idx - 1, n3) + 1
            q = o3 + j * ld3 + i + 1
            pf = o2 + (2 * j) * ld2 + 2 * i + 1
            f[q] = 0.0625 * (r[pf - ld2 - 1] + r[pf - ld2 + 1] + r[pf + ld2 - 1] + r[pf + ld2 + 1]) + 0.125 * (r[pf - 1] + r[pf + 1] + r[pf - ld2] + r[pf + ld2]) + 0.25 * r[pf]
        end
        # grid 3
        # zero initial guess of the correction, grid 3
        for idx = 1:n3 * n3
            i = mod(idx - 1, n3) + 1
            j = div(idx - 1, n3) + 1
            p = o3 + j * ld3 + i + 1
            u[p] = 0.0
        end
        # relaxation pairs: sweep s + 1 reads what sweep s wrote, so this loop stays sequential
        for s = 1:npre
            # weighted Jacobi sweep u -> t, level 3
            for idx = 1:n3 * n3
                i = mod(idx - 1, n3) + 1
                j = div(idx - 1, n3) + 1
                p = o3 + j * ld3 + i + 1
                t[p] = 0.2 * u[p] + 0.2 * (u[p - 1] + u[p + 1] + u[p - ld3] + u[p + ld3] + hh3 * f[p])
            end
            # weighted Jacobi sweep t -> u, level 3
            for idx = 1:n3 * n3
                i = mod(idx - 1, n3) + 1
                j = div(idx - 1, n3) + 1
                p = o3 + j * ld3 + i + 1
                u[p] = 0.2 * t[p] + 0.2 * (t[p - 1] + t[p + 1] + t[p - ld3] + t[p + ld3] + hh3 * f[p])
            end
        end
        # residual, grid 3
        for idx = 1:n3 * n3
            i = mod(idx - 1, n3) + 1
            j = div(idx - 1, n3) + 1
            p = o3 + j * ld3 + i + 1
            r[p] = f[p] - (4.0 * u[p] - (u[p - 1] + u[p + 1] + u[p - ld3] + u[p + ld3])) / hh3
        end
        # full weighting of the residual of grid 3 gives the right-hand side of grid 4
        for idx = 1:n4 * n4
            i = mod(idx - 1, n4) + 1
            j = div(idx - 1, n4) + 1
            q = o4 + j * ld4 + i + 1
            pf = o3 + (2 * j) * ld3 + 2 * i + 1
            f[q] = 0.0625 * (r[pf - ld3 - 1] + r[pf - ld3 + 1] + r[pf + ld3 - 1] + r[pf + ld3 + 1]) + 0.125 * (r[pf - 1] + r[pf + 1] + r[pf - ld3] + r[pf + ld3]) + 0.25 * r[pf]
        end
        # grid 4
        # zero initial guess of the correction, grid 4
        for idx = 1:n4 * n4
            i = mod(idx - 1, n4) + 1
            j = div(idx - 1, n4) + 1
            p = o4 + j * ld4 + i + 1
            u[p] = 0.0
        end
        # relaxation pairs: sweep s + 1 reads what sweep s wrote, so this loop stays sequential
        for s = 1:npre
            # weighted Jacobi sweep u -> t, level 4
            for idx = 1:n4 * n4
                i = mod(idx - 1, n4) + 1
                j = div(idx - 1, n4) + 1
                p = o4 + j * ld4 + i + 1
                t[p] = 0.2 * u[p] + 0.2 * (u[p - 1] + u[p + 1] + u[p - ld4] + u[p + ld4] + hh4 * f[p])
            end
            # weighted Jacobi sweep t -> u, level 4
            for idx = 1:n4 * n4
                i = mod(idx - 1, n4) + 1
                j = div(idx - 1, n4) + 1
                p = o4 + j * ld4 + i + 1
                u[p] = 0.2 * t[p] + 0.2 * (t[p - 1] + t[p + 1] + t[p - ld4] + t[p + ld4] + hh4 * f[p])
            end
        end
        # residual, grid 4
        for idx = 1:n4 * n4
            i = mod(idx - 1, n4) + 1
            j = div(idx - 1, n4) + 1
            p = o4 + j * ld4 + i + 1
            r[p] = f[p] - (4.0 * u[p] - (u[p - 1] + u[p + 1] + u[p - ld4] + u[p + ld4])) / hh4
        end
        # full weighting of the residual of grid 4 gives the right-hand side of grid 5
        for idx = 1:n5 * n5
            i = mod(idx - 1, n5) + 1
            j = div(idx - 1, n5) + 1
            q = o5 + j * ld5 + i + 1
            pf = o4 + (2 * j) * ld4 + 2 * i + 1
            f[q] = 0.0625 * (r[pf - ld4 - 1] + r[pf - ld4 + 1] + r[pf + ld4 - 1] + r[pf + ld4 + 1]) + 0.125 * (r[pf - 1] + r[pf + 1] + r[pf - ld4] + r[pf + ld4]) + 0.25 * r[pf]
        end
        # grid 5
        # zero initial guess of the correction, grid 5
        for idx = 1:n5 * n5
            i = mod(idx - 1, n5) + 1
            j = div(idx - 1, n5) + 1
            p = o5 + j * ld5 + i + 1
            u[p] = 0.0
        end
        # relaxation pairs: sweep s + 1 reads what sweep s wrote, so this loop stays sequential
        for s = 1:npre
            # weighted Jacobi sweep u -> t, level 5
            for idx = 1:n5 * n5
                i = mod(idx - 1, n5) + 1
                j = div(idx - 1, n5) + 1
                p = o5 + j * ld5 + i + 1
                t[p] = 0.2 * u[p] + 0.2 * (u[p - 1] + u[p + 1] + u[p - ld5] + u[p + ld5] + hh5 * f[p])
            end
            # weighted Jacobi sweep t -> u, level 5
            for idx = 1:n5 * n5
                i = mod(idx - 1, n5) + 1
                j = div(idx - 1, n5) + 1
                p = o5 + j * ld5 + i + 1
                u[p] = 0.2 * t[p] + 0.2 * (t[p - 1] + t[p + 1] + t[p - ld5] + t[p + ld5] + hh5 * f[p])
            end
        end
        # residual, grid 5
        for idx = 1:n5 * n5
            i = mod(idx - 1, n5) + 1
            j = div(idx - 1, n5) + 1
            p = o5 + j * ld5 + i + 1
            r[p] = f[p] - (4.0 * u[p] - (u[p - 1] + u[p + 1] + u[p - ld5] + u[p + ld5])) / hh5
        end
        # full weighting of the residual of grid 5 gives the right-hand side of grid 6
        for idx = 1:n6 * n6
            i = mod(idx - 1, n6) + 1
            j = div(idx - 1, n6) + 1
            q = o6 + j * ld6 + i + 1
            pf = o5 + (2 * j) * ld5 + 2 * i + 1
            f[q] = 0.0625 * (r[pf - ld5 - 1] + r[pf - ld5 + 1] + r[pf + ld5 - 1] + r[pf + ld5 + 1]) + 0.125 * (r[pf - 1] + r[pf + 1] + r[pf - ld5] + r[pf + ld5]) + 0.25 * r[pf]
        end
        # grid 6
        # zero initial guess of the correction, grid 6
        for idx = 1:n6 * n6
            i = mod(idx - 1, n6) + 1
            j = div(idx - 1, n6) + 1
            p = o6 + j * ld6 + i + 1
            u[p] = 0.0
        end
        # relaxation pairs: sweep s + 1 reads what sweep s wrote, so this loop stays sequential
        for s = 1:npre
            # weighted Jacobi sweep u -> t, level 6
            for idx = 1:n6 * n6
                i = mod(idx - 1, n6) + 1
                j = div(idx - 1, n6) + 1
                p = o6 + j * ld6 + i + 1
                t[p] = 0.2 * u[p] + 0.2 * (u[p - 1] + u[p + 1] + u[p - ld6] + u[p + ld6] + hh6 * f[p])
            end
            # weighted Jacobi sweep t -> u, level 6
            for idx = 1:n6 * n6
                i = mod(idx - 1, n6) + 1
                j = div(idx - 1, n6) + 1
                p = o6 + j * ld6 + i + 1
                u[p] = 0.2 * t[p] + 0.2 * (t[p - 1] + t[p + 1] + t[p - ld6] + t[p + ld6] + hh6 * f[p])
            end
        end
        # residual, grid 6
        for idx = 1:n6 * n6
            i = mod(idx - 1, n6) + 1
            j = div(idx - 1, n6) + 1
            p = o6 + j * ld6 + i + 1
            r[p] = f[p] - (4.0 * u[p] - (u[p - 1] + u[p + 1] + u[p - ld6] + u[p + ld6])) / hh6
        end
        # full weighting of the residual of grid 6 gives the right-hand side of grid 7
        for idx = 1:n7 * n7
            i = mod(idx - 1, n7) + 1
            j = div(idx - 1, n7) + 1
            q = o7 + j * ld7 + i + 1
            pf = o6 + (2 * j) * ld6 + 2 * i + 1
            f[q] = 0.0625 * (r[pf - ld6 - 1] + r[pf - ld6 + 1] + r[pf + ld6 - 1] + r[pf + ld6 + 1]) + 0.125 * (r[pf - 1] + r[pf + 1] + r[pf - ld6] + r[pf + ld6]) + 0.25 * r[pf]
        end
        # grid 7
        # zero initial guess of the correction, grid 7
        for idx = 1:n7 * n7
            i = mod(idx - 1, n7) + 1
            j = div(idx - 1, n7) + 1
            p = o7 + j * ld7 + i + 1
            u[p] = 0.0
        end
        # relaxation pairs: sweep s + 1 reads what sweep s wrote, so this loop stays sequential
        for s = 1:npre
            # weighted Jacobi sweep u -> t, level 7
            for idx = 1:n7 * n7
                i = mod(idx - 1, n7) + 1
                j = div(idx - 1, n7) + 1
                p = o7 + j * ld7 + i + 1
                t[p] = 0.2 * u[p] + 0.2 * (u[p - 1] + u[p + 1] + u[p - ld7] + u[p + ld7] + hh7 * f[p])
            end
            # weighted Jacobi sweep t -> u, level 7
            for idx = 1:n7 * n7
                i = mod(idx - 1, n7) + 1
                j = div(idx - 1, n7) + 1
                p = o7 + j * ld7 + i + 1
                u[p] = 0.2 * t[p] + 0.2 * (t[p - 1] + t[p + 1] + t[p - ld7] + t[p + ld7] + hh7 * f[p])
            end
        end
        # residual, grid 7
        for idx = 1:n7 * n7
            i = mod(idx - 1, n7) + 1
            j = div(idx - 1, n7) + 1
            p = o7 + j * ld7 + i + 1
            r[p] = f[p] - (4.0 * u[p] - (u[p - 1] + u[p + 1] + u[p - ld7] + u[p + ld7])) / hh7
        end
        # full weighting of the residual of grid 7 gives the right-hand side of grid 8
        for idx = 1:n8 * n8
            i = mod(idx - 1, n8) + 1
            j = div(idx - 1, n8) + 1
            q = o8 + j * ld8 + i + 1
            pf = o7 + (2 * j) * ld7 + 2 * i + 1
            f[q] = 0.0625 * (r[pf - ld7 - 1] + r[pf - ld7 + 1] + r[pf + ld7 - 1] + r[pf + ld7 + 1]) + 0.125 * (r[pf - 1] + r[pf + 1] + r[pf - ld7] + r[pf + ld7]) + 0.25 * r[pf]
        end
        # ---- coarsest grid (8): relaxation from a zero guess instead of a direct solve
        # zero initial guess, grid 8
        for idx = 1:n8 * n8
            i = mod(idx - 1, n8) + 1
            j = div(idx - 1, n8) + 1
            p = o8 + j * ld8 + i + 1
            u[p] = 0.0
        end
        # relaxation pairs: sweep s + 1 reads what sweep s wrote, so this loop stays sequential
        for s = 1:ncs
            # weighted Jacobi sweep u -> t, level 8
            for idx = 1:n8 * n8
                i = mod(idx - 1, n8) + 1
                j = div(idx - 1, n8) + 1
                p = o8 + j * ld8 + i + 1
                t[p] = 0.2 * u[p] + 0.2 * (u[p - 1] + u[p + 1] + u[p - ld8] + u[p + ld8] + hh8 * f[p])
            end
            # weighted Jacobi sweep t -> u, level 8
            for idx = 1:n8 * n8
                i = mod(idx - 1, n8) + 1
                j = div(idx - 1, n8) + 1
                p = o8 + j * ld8 + i + 1
                u[p] = 0.2 * t[p] + 0.2 * (t[p - 1] + t[p + 1] + t[p - ld8] + t[p + ld8] + hh8 * f[p])
            end
        end
        # ---- up leg: prolong the correction, relax
        # grid 7
        # bilinear prolongation of the correction of grid 8, added to the iterate of grid 7; written to t, which the next sweep reads
        for idx = 1:n7 * n7
            i = mod(idx - 1, n7) + 1
            j = div(idx - 1, n7) + 1
            p = o7 + j * ld7 + i + 1
            # coarse neighbours below and above (equal for an even fine index, so the weights are 1/2 + 1/2); index 0 and n + 1 are the frame
            ic0 = div(i, 2)
            ic1 = div(i + 1, 2)
            jc0 = div(j, 2)
            jc1 = div(j + 1, 2)
            q00 = o8 + jc0 * ld8 + ic0 + 1
            q10 = o8 + jc0 * ld8 + ic1 + 1
            q01 = o8 + jc1 * ld8 + ic0 + 1
            q11 = o8 + jc1 * ld8 + ic1 + 1
            t[p] = u[p] + 0.25 * (u[q00] + u[q10] + u[q01] + u[q11])
        end
        # weighted Jacobi sweep t -> u, level 7
        for idx = 1:n7 * n7
            i = mod(idx - 1, n7) + 1
            j = div(idx - 1, n7) + 1
            p = o7 + j * ld7 + i + 1
            u[p] = 0.2 * t[p] + 0.2 * (t[p - 1] + t[p + 1] + t[p - ld7] + t[p + ld7] + hh7 * f[p])
        end
        # relaxation pairs: sweep s + 1 reads what sweep s wrote, so this loop stays sequential
        for s = 1:npost
            # weighted Jacobi sweep u -> t, level 7
            for idx = 1:n7 * n7
                i = mod(idx - 1, n7) + 1
                j = div(idx - 1, n7) + 1
                p = o7 + j * ld7 + i + 1
                t[p] = 0.2 * u[p] + 0.2 * (u[p - 1] + u[p + 1] + u[p - ld7] + u[p + ld7] + hh7 * f[p])
            end
            # weighted Jacobi sweep t -> u, level 7
            for idx = 1:n7 * n7
                i = mod(idx - 1, n7) + 1
                j = div(idx - 1, n7) + 1
                p = o7 + j * ld7 + i + 1
                u[p] = 0.2 * t[p] + 0.2 * (t[p - 1] + t[p + 1] + t[p - ld7] + t[p + ld7] + hh7 * f[p])
            end
        end
        # grid 6
        # bilinear prolongation of the correction of grid 7, added to the iterate of grid 6; written to t, which the next sweep reads
        for idx = 1:n6 * n6
            i = mod(idx - 1, n6) + 1
            j = div(idx - 1, n6) + 1
            p = o6 + j * ld6 + i + 1
            # coarse neighbours below and above (equal for an even fine index, so the weights are 1/2 + 1/2); index 0 and n + 1 are the frame
            ic0 = div(i, 2)
            ic1 = div(i + 1, 2)
            jc0 = div(j, 2)
            jc1 = div(j + 1, 2)
            q00 = o7 + jc0 * ld7 + ic0 + 1
            q10 = o7 + jc0 * ld7 + ic1 + 1
            q01 = o7 + jc1 * ld7 + ic0 + 1
            q11 = o7 + jc1 * ld7 + ic1 + 1
            t[p] = u[p] + 0.25 * (u[q00] + u[q10] + u[q01] + u[q11])
        end
        # weighted Jacobi sweep t -> u, level 6
        for idx = 1:n6 * n6
            i = mod(idx - 1, n6) + 1
            j = div(idx - 1, n6) + 1
            p = o6 + j * ld6 + i + 1
            u[p] = 0.2 * t[p] + 0.2 * (t[p - 1] + t[p + 1] + t[p - ld6] + t[p + ld6] + hh6 * f[p])
        end
        # relaxation pairs: sweep s + 1 reads what sweep s wrote, so this loop stays sequential
        for s = 1:npost
            # weighted Jacobi sweep u -> t, level 6
            for idx = 1:n6 * n6
                i = mod(idx - 1, n6) + 1
                j = div(idx - 1, n6) + 1
                p = o6 + j * ld6 + i + 1
                t[p] = 0.2 * u[p] + 0.2 * (u[p - 1] + u[p + 1] + u[p - ld6] + u[p + ld6] + hh6 * f[p])
            end
            # weighted Jacobi sweep t -> u, level 6
            for idx = 1:n6 * n6
                i = mod(idx - 1, n6) + 1
                j = div(idx - 1, n6) + 1
                p = o6 + j * ld6 + i + 1
                u[p] = 0.2 * t[p] + 0.2 * (t[p - 1] + t[p + 1] + t[p - ld6] + t[p + ld6] + hh6 * f[p])
            end
        end
        # grid 5
        # bilinear prolongation of the correction of grid 6, added to the iterate of grid 5; written to t, which the next sweep reads
        for idx = 1:n5 * n5
            i = mod(idx - 1, n5) + 1
            j = div(idx - 1, n5) + 1
            p = o5 + j * ld5 + i + 1
            # coarse neighbours below and above (equal for an even fine index, so the weights are 1/2 + 1/2); index 0 and n + 1 are the frame
            ic0 = div(i, 2)
            ic1 = div(i + 1, 2)
            jc0 = div(j, 2)
            jc1 = div(j + 1, 2)
            q00 = o6 + jc0 * ld6 + ic0 + 1
            q10 = o6 + jc0 * ld6 + ic1 + 1
            q01 = o6 + jc1 * ld6 + ic0 + 1
            q11 = o6 + jc1 * ld6 + ic1 + 1
            t[p] = u[p] + 0.25 * (u[q00] + u[q10] + u[q01] + u[q11])
        end
        # weighted Jacobi sweep t -> u, level 5
        for idx = 1:n5 * n5
            i = mod(idx - 1, n5) + 1
            j = div(idx - 1, n5) + 1
            p = o5 + j * ld5 + i + 1
            u[p] = 0.2 * t[p] + 0.2 * (t[p - 1] + t[p + 1] + t[p - ld5] + t[p + ld5] + hh5 * f[p])
        end
        # relaxation pairs: sweep s + 1 reads what sweep s wrote, so this loop stays sequential
        for s = 1:npost
            # weighted Jacobi sweep u -> t, level 5
            for idx = 1:n5 * n5
                i = mod(idx - 1, n5) + 1
                j = div(idx - 1, n5) + 1
                p = o5 + j * ld5 + i + 1
                t[p] = 0.2 * u[p] + 0.2 * (u[p - 1] + u[p + 1] + u[p - ld5] + u[p + ld5] + hh5 * f[p])
            end
            # weighted Jacobi sweep t -> u, level 5
            for idx = 1:n5 * n5
                i = mod(idx - 1, n5) + 1
                j = div(idx - 1, n5) + 1
                p = o5 + j * ld5 + i + 1
                u[p] = 0.2 * t[p] + 0.2 * (t[p - 1] + t[p + 1] + t[p - ld5] + t[p + ld5] + hh5 * f[p])
            end
        end
        # grid 4
        # bilinear prolongation of the correction of grid 5, added to the iterate of grid 4; written to t, which the next sweep reads
        for idx = 1:n4 * n4
            i = mod(idx - 1, n4) + 1
            j = div(idx - 1, n4) + 1
            p = o4 + j * ld4 + i + 1
            # coarse neighbours below and above (equal for an even fine index, so the weights are 1/2 + 1/2); index 0 and n + 1 are the frame
            ic0 = div(i, 2)
            ic1 = div(i + 1, 2)
            jc0 = div(j, 2)
            jc1 = div(j + 1, 2)
            q00 = o5 + jc0 * ld5 + ic0 + 1
            q10 = o5 + jc0 * ld5 + ic1 + 1
            q01 = o5 + jc1 * ld5 + ic0 + 1
            q11 = o5 + jc1 * ld5 + ic1 + 1
            t[p] = u[p] + 0.25 * (u[q00] + u[q10] + u[q01] + u[q11])
        end
        # weighted Jacobi sweep t -> u, level 4
        for idx = 1:n4 * n4
            i = mod(idx - 1, n4) + 1
            j = div(idx - 1, n4) + 1
            p = o4 + j * ld4 + i + 1
            u[p] = 0.2 * t[p] + 0.2 * (t[p - 1] + t[p + 1] + t[p - ld4] + t[p + ld4] + hh4 * f[p])
        end
        # relaxation pairs: sweep s + 1 reads what sweep s wrote, so this loop stays sequential
        for s = 1:npost
            # weighted Jacobi sweep u -> t, level 4
            for idx = 1:n4 * n4
                i = mod(idx - 1, n4) + 1
                j = div(idx - 1, n4) + 1
                p = o4 + j * ld4 + i + 1
                t[p] = 0.2 * u[p] + 0.2 * (u[p - 1] + u[p + 1] + u[p - ld4] + u[p + ld4] + hh4 * f[p])
            end
            # weighted Jacobi sweep t -> u, level 4
            for idx = 1:n4 * n4
                i = mod(idx - 1, n4) + 1
                j = div(idx - 1, n4) + 1
                p = o4 + j * ld4 + i + 1
                u[p] = 0.2 * t[p] + 0.2 * (t[p - 1] + t[p + 1] + t[p - ld4] + t[p + ld4] + hh4 * f[p])
            end
        end
        # grid 3
        # bilinear prolongation of the correction of grid 4, added to the iterate of grid 3; written to t, which the next sweep reads
        for idx = 1:n3 * n3
            i = mod(idx - 1, n3) + 1
            j = div(idx - 1, n3) + 1
            p = o3 + j * ld3 + i + 1
            # coarse neighbours below and above (equal for an even fine index, so the weights are 1/2 + 1/2); index 0 and n + 1 are the frame
            ic0 = div(i, 2)
            ic1 = div(i + 1, 2)
            jc0 = div(j, 2)
            jc1 = div(j + 1, 2)
            q00 = o4 + jc0 * ld4 + ic0 + 1
            q10 = o4 + jc0 * ld4 + ic1 + 1
            q01 = o4 + jc1 * ld4 + ic0 + 1
            q11 = o4 + jc1 * ld4 + ic1 + 1
            t[p] = u[p] + 0.25 * (u[q00] + u[q10] + u[q01] + u[q11])
        end
        # weighted Jacobi sweep t -> u, level 3
        for idx = 1:n3 * n3
            i = mod(idx - 1, n3) + 1
            j = div(idx - 1, n3) + 1
            p = o3 + j * ld3 + i + 1
            u[p] = 0.2 * t[p] + 0.2 * (t[p - 1] + t[p + 1] + t[p - ld3] + t[p + ld3] + hh3 * f[p])
        end
        # relaxation pairs: sweep s + 1 reads what sweep s wrote, so this loop stays sequential
        for s = 1:npost
            # weighted Jacobi sweep u -> t, level 3
            for idx = 1:n3 * n3
                i = mod(idx - 1, n3) + 1
                j = div(idx - 1, n3) + 1
                p = o3 + j * ld3 + i + 1
                t[p] = 0.2 * u[p] + 0.2 * (u[p - 1] + u[p + 1] + u[p - ld3] + u[p + ld3] + hh3 * f[p])
            end
            # weighted Jacobi sweep t -> u, level 3
            for idx = 1:n3 * n3
                i = mod(idx - 1, n3) + 1
                j = div(idx - 1, n3) + 1
                p = o3 + j * ld3 + i + 1
                u[p] = 0.2 * t[p] + 0.2 * (t[p - 1] + t[p + 1] + t[p - ld3] + t[p + ld3] + hh3 * f[p])
            end
        end
        # grid 2
        # bilinear prolongation of the correction of grid 3, added to the iterate of grid 2; written to t, which the next sweep reads
        for idx = 1:n2 * n2
            i = mod(idx - 1, n2) + 1
            j = div(idx - 1, n2) + 1
            p = o2 + j * ld2 + i + 1
            # coarse neighbours below and above (equal for an even fine index, so the weights are 1/2 + 1/2); index 0 and n + 1 are the frame
            ic0 = div(i, 2)
            ic1 = div(i + 1, 2)
            jc0 = div(j, 2)
            jc1 = div(j + 1, 2)
            q00 = o3 + jc0 * ld3 + ic0 + 1
            q10 = o3 + jc0 * ld3 + ic1 + 1
            q01 = o3 + jc1 * ld3 + ic0 + 1
            q11 = o3 + jc1 * ld3 + ic1 + 1
            t[p] = u[p] + 0.25 * (u[q00] + u[q10] + u[q01] + u[q11])
        end
        # weighted Jacobi sweep t -> u, level 2
        for idx = 1:n2 * n2
            i = mod(idx - 1, n2) + 1
            j = div(idx - 1, n2) + 1
            p = o2 + j * ld2 + i + 1
            u[p] = 0.2 * t[p] + 0.2 * (t[p - 1] + t[p + 1] + t[p - ld2] + t[p + ld2] + hh2 * f[p])
        end
        # relaxation pairs: sweep s + 1 reads what sweep s wrote, so this loop stays sequential
        for s = 1:npost
            # weighted Jacobi sweep u -> t, level 2
            for idx = 1:n2 * n2
                i = mod(idx - 1, n2) + 1
                j = div(idx - 1, n2) + 1
                p = o2 + j * ld2 + i + 1
                t[p] = 0.2 * u[p] + 0.2 * (u[p - 1] + u[p + 1] + u[p - ld2] + u[p + ld2] + hh2 * f[p])
            end
            # weighted Jacobi sweep t -> u, level 2
            for idx = 1:n2 * n2
                i = mod(idx - 1, n2) + 1
                j = div(idx - 1, n2) + 1
                p = o2 + j * ld2 + i + 1
                u[p] = 0.2 * t[p] + 0.2 * (t[p - 1] + t[p + 1] + t[p - ld2] + t[p + ld2] + hh2 * f[p])
            end
        end
        # grid 1
        # bilinear prolongation of the correction of grid 2, added to the iterate of grid 1; written to t, which the next sweep reads
        for idx = 1:n1 * n1
            i = mod(idx - 1, n1) + 1
            j = div(idx - 1, n1) + 1
            p = o1 + j * ld1 + i + 1
            # coarse neighbours below and above (equal for an even fine index, so the weights are 1/2 + 1/2); index 0 and n + 1 are the frame
            ic0 = div(i, 2)
            ic1 = div(i + 1, 2)
            jc0 = div(j, 2)
            jc1 = div(j + 1, 2)
            q00 = o2 + jc0 * ld2 + ic0 + 1
            q10 = o2 + jc0 * ld2 + ic1 + 1
            q01 = o2 + jc1 * ld2 + ic0 + 1
            q11 = o2 + jc1 * ld2 + ic1 + 1
            t[p] = u[p] + 0.25 * (u[q00] + u[q10] + u[q01] + u[q11])
        end
        # weighted Jacobi sweep t -> u, level 1
        for idx = 1:n1 * n1
            i = mod(idx - 1, n1) + 1
            j = div(idx - 1, n1) + 1
            p = o1 + j * ld1 + i + 1
            u[p] = 0.2 * t[p] + 0.2 * (t[p - 1] + t[p + 1] + t[p - ld1] + t[p + ld1] + hh1 * f[p])
        end
        # relaxation pairs: sweep s + 1 reads what sweep s wrote, so this loop stays sequential
        for s = 1:npost
            # weighted Jacobi sweep u -> t, level 1
            for idx = 1:n1 * n1
                i = mod(idx - 1, n1) + 1
                j = div(idx - 1, n1) + 1
                p = o1 + j * ld1 + i + 1
                t[p] = 0.2 * u[p] + 0.2 * (u[p - 1] + u[p + 1] + u[p - ld1] + u[p + ld1] + hh1 * f[p])
            end
            # weighted Jacobi sweep t -> u, level 1
            for idx = 1:n1 * n1
                i = mod(idx - 1, n1) + 1
                j = div(idx - 1, n1) + 1
                p = o1 + j * ld1 + i + 1
                u[p] = 0.2 * t[p] + 0.2 * (t[p - 1] + t[p + 1] + t[p - ld1] + t[p + ld1] + hh1 * f[p])
            end
        end
    end
    # ---- residual of the final iterate on grid 1 and its squared norm
    nrm[1] = 0.0
    # residual and squared norm (an accumulation into a length-1 array)
    for idx = 1:n1 * n1
        i = mod(idx - 1, n1) + 1
        j = div(idx - 1, n1) + 1
        p = o1 + j * ld1 + i + 1
        res = f[p] - (4.0 * u[p] - (u[p - 1] + u[p + 1] + u[p - ld1] + u[p + ld1])) / hh1
        r[p] = res
        nrm[1] += res * res
    end
    return nothing
end
