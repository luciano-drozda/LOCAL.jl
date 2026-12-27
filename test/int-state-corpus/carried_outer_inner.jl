# carried_outer_inner(x, n, out)
#
# An offset that the outer loop carries and the inner loop reads.
#
# x: input array
# n: number of iterations
# out: length-1 output array; out[1] receives the sum
function carried_outer_inner(x, n, out)
    s = 0.0
    off = 0
    for i = 1:n
        k = off
        off = i
        for j = 1:2
            a = x[k + j]
            s += sin(a * a) * j
        end
    end
    out[1] = s
    return nothing
end
