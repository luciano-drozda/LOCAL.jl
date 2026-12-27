# carried_in_if(x, n, out)
#
# The offset moves only under a condition on the data.
#
# x: input array
# n: number of iterations
# out: length-1 output array; out[1] receives the sum
function carried_in_if(x, n, out)
    s = 0.0
    off = 0
    for i = 1:n
        a = x[i]
        k = off
        if a > 0.5
            off = i
            b = x[k + 1]
            s += sin(a * b)
        end
    end
    out[1] = s
    return nothing
end
