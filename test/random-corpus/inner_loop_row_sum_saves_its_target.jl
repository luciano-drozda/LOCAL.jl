# inner_loop_row_sum_saves_its_target(a, y, b, s, n, m)
#
# The outer loop is flattened and an inner loop adds into one element of its row. Two outer iterations share y[i] (v0.17.1).
#
# a: output of length n*m, one term added to each element
# y: array of length n*m, read by the first loop, then added to
# b: the n by m values, row by row
# s: length-1 output, the sum of the squares of y
# n: number of rows
# m: number of columns
function inner_loop_row_sum_saves_its_target(a, y, b, s, n, m)
    for q = 1:n * m
        a[q] = a[q] + y[q] * y[q]
    end
    for k = 1:n * m
        i = div(k - 1, m) + 1
        for d = 1:2
            y[i] = y[i] + b[k] * b[k]
        end
    end
    for q = 1:n * m
        s[1] = s[1] + y[q] * y[q]
    end
    return nothing
end
