# carried_previous(x, n, out)
#
# The previous index, kept in an integer and used to gather.
#
# x: input array
# n: number of iterations
# out: length-1 output array; out[1] receives the sum
function carried_previous(x, n, out)
    s = 0.0
    q = 1
    for i = 1:n
        j = q
        q = i + 1
        a = x[j]
        s += a * a * x[i]
    end
    out[1] = s
    return nothing
end
