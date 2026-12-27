# carried_argument(x, m, out)
#
# No loop: an integer argument is read and then assigned.
#
# x: input array
# m: index of the first read, assigned again below
# out: length-1 output array; out[1] receives the sum
function carried_argument(x, m, out)
    k = m
    m = 3
    a = x[k]
    b = x[m]
    out[1] = sin(a * a) + b * b * b
    return nothing
end
