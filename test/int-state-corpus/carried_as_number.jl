# carried_as_number(x, n, out)
#
# The carried integer enters the arithmetic as a number.
#
# x: input array
# n: number of iterations
# out: length-1 output array; out[1] receives the sum
function carried_as_number(x, n, out)
    s = 0.0
    q = 1
    for i = 1:n
        j = q
        q = i + 1
        a = x[i]
        s += a * x[j] * j
    end
    out[1] = s
    return nothing
end
