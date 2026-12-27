# ii_later_copy(x, z, y, out, n)
#
# Guard kernel for the fused kinds that stay at the backward position: they rebuild the loop's locals there, from x. A later
# copy overwrites x, and nothing saves the old values, because no adjoint of the primal statements needs them.
#
# x: array of length n, read and then overwritten
# z: input array of length n
# y: output array of length n
# out: output array of length 2
# n: number of points
function ii_later_copy(x, z, y, out, n)
    s = 0.0
    for i = 1:n
        a = x[i]
        s = s + a * a
    end
    out[1] = s
    q = 0.0
    for i = 1:n
        b = x[i]
        y[i] = b * b
        q = q + b * b
    end
    out[2] = q
    for i = 1:n
        x[i] = z[i]
    end
    return nothing
end
