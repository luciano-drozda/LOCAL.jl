# gpu_shared_half(x, y, n)
#
# Two iterations write one element through a named index (k = div(i - 1, 2) + 1).
#
# x: input array of length n
# y: output array of length n
# n: number of points
function gpu_shared_half(x, y, n)
    for i = 1:n
        a = x[i]
        k = div(i - 1, 2) + 1
        y[k] = sin(a * a)
    end
    return nothing
end
