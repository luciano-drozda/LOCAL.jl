# gpu_shared_stride(x, y, n, m)
#
# Rows of width m written 2 apart: rows share elements when m > 2.
#
# x: input array of length n
# y: output array of length 2 * n + m
# n: number of rows
# m: width of each row
function gpu_shared_stride(x, y, n, m)
    for i = 1:n
        a = x[i]
        for j = 1:m
            y[(i - 1) * 2 + j] = sin(a * a)
        end
    end
    return nothing
end
