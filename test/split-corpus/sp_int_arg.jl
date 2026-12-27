# sp_int_arg(x, m, out)
#
# An integer argument is read and then assigned: the backward half needs the new value, which only the forward half made.
#
# x: input array
# m: index of the first read, raised by one below
# out: length-1 output array; out[1] receives the sum
function sp_int_arg(x, m, out)
    k = m
    m = m + 1
    a = x[k]
    b = x[m]
    out[1] = sin(a * a) + b * b * b
    return nothing
end
