# gpu_shared_diagonal(x, y, n, m)
#
# Two outer iterations write one element (y[i + j]), so the outer loop cannot run one GPU thread per index.
# The last write wins: the order of i matters.
#
# x: input array of length n
# y: output array of length n + m
# n: number of points in x
# m: width of each write
function gpu_shared_diagonal(x, y, n, m)
    for i = 1:n
        a = x[i]
        for j = 1:m
            y[i + j] = sin(a * a)
        end
    end
    return nothing
end
