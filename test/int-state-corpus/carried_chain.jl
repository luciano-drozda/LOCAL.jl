# carried_chain(x, n, out)
#
# A two-step delay line of integers.
#
# x: input array
# n: number of iterations
# out: length-1 output array; out[1] receives the sum
function carried_chain(x, n, out)
    s = 0.0
    p = 1
    q = 1
    for i = 1:n
        k = p
        p = q
        q = i + 1
        a = x[k]
        s += sin(a) * a * i
    end
    out[1] = s
    return nothing
end
