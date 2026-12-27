# carried_delayed(x, n, out)
#
# An index that is one iteration late: k takes the old offset before the offset moves.
#
# x: input array
# n: number of iterations
# out: length-1 output array; out[1] receives the sum
function carried_delayed(x, n, out)
    s = 0.0
    off = 0
    for i = 1:n
        # the value of the previous iteration
        k = off
        off = i
        a = x[k + 1]
        s += sin(a * a) * i
    end
    out[1] = s
    return nothing
end
