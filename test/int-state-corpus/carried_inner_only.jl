# carried_inner_only(x, n, out)
#
# The inner loop carries the integer. The outer loop sets it again each time.
#
# x: input array
# n: number of iterations
# out: length-1 output array; out[1] receives the sum
function carried_inner_only(x, n, out)
    s = 0.0
    for i = 1:n
        q = 1
        for j = 1:n
            k = q
            q = j + 1
            a = x[k]
            s += a * a * x[j]
        end
    end
    out[1] = s
    return nothing
end
