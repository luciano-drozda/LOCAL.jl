# frame3d_jacobi(u, t, f, n, ld, ld2, o, nsweep)
#
# Jacobi relaxation of a 3D Poisson problem on a box with a frame of zeros. The probe kernel of the plan "isolate the atomic cost":
# a 3D stencil with a non-periodic linear index with run-time strides, so that the gather rewrite of STADE can be tested on this form.
# The cell (i, j, k), 1 <= i, j, k <= n, is at the index p = o + k * ld2 + j * ld + i + 1. The frame (one point wide) holds zeros and is never written.
#
# u: solution, iterate on exit. The frame must be 0.
# t: second relaxation array, scratch. The frame must be 0.
# f: right-hand side. The frame must be 0.
# n: interior points per direction
# ld: row length, n + 2
# ld2: plane length, ld * ld
# o: offset of the first cell of the grid in the arrays
# nsweep: number of sweep pairs
function frame3d_jacobi(u, t, f, n, ld, ld2, o, nsweep)
    # squared mesh width, assigned once before the loops (an Int argument gives no scalar adjoint to carry)
    hh = 1.0 / ((n + 1) * (n + 1))
    nn = n * n
    for s = 1:nsweep
        # weighted Jacobi sweep u -> t, one independent loop over the flattened box
        for idx = 1:n * nn
            i = mod(idx - 1, n) + 1
            j = mod(div(idx - 1, n), n) + 1
            k = div(idx - 1, nn) + 1
            p = o + k * ld2 + j * ld + i + 1
            t[p] = 0.1 * u[p] + 0.15 * (u[p - 1] + u[p + 1] + u[p - ld] + u[p + ld] + u[p - ld2] + u[p + ld2] + hh * f[p])
        end
        # weighted Jacobi sweep t -> u
        for idx = 1:n * nn
            i = mod(idx - 1, n) + 1
            j = mod(div(idx - 1, n), n) + 1
            k = div(idx - 1, nn) + 1
            p = o + k * ld2 + j * ld + i + 1
            u[p] = 0.1 * t[p] + 0.15 * (t[p - 1] + t[p + 1] + t[p - ld] + t[p + ld] + t[p - ld2] + t[p + ld2] + hh * f[p])
        end
    end
    return nothing
end
