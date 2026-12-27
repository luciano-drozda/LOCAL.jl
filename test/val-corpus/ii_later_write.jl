# ii_later_write(x, s, y, w, c, n)
#
# Guard kernel for fuse_ii_loops' forward position: an :independent loop runs its adjoint before the adjoints of everything that
# follows it. Here the first loop reads s and a later loop writes s, the second writes w and a later loop overwrites it, and the
# tiled pair reads a scalar that each tile assigns.
#
# x: input array of length 3 * n
# s: array of length n, read and then overwritten
# y: output array of length 3 * n
# w: output array of length n, written twice
# z: output array of length 3 * n
# c: input array of length 3
# n: number of points
function ii_later_write(x, s, y, w, z, c, n)
    for i = 1:n
        a = x[i]
        b = s[i]
        y[i] = a * a * b
    end
    for i = 1:n
        s[i] = 2.0 * x[i]
    end
    for i = 1:n
        d = x[i]
        w[i] = d * d
    end
    for i = 1:n
        w[i] = 0.5 * x[i]
    end
    # one scalar per tile, assigned outside the loop that reads it
    h = 1.0
    for t = 1:3
        h = h * c[t]
        o = (t - 1) * n
        for i = 1:n
            e = x[o + i]
            z[o + i] = z[o + i] + e * e * h
        end
    end
    return nothing
end
