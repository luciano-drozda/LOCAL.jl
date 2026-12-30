# flat_row_sum_saves_its_target(a, y, b, s, n, m)
#
# A row sum written as one flattened loop, after a loop that reads y. The adjoint saves the old y[i] while other iterations of the row add to it, so
# the loop runs in one thread (v0.17.1). Before, the addition became a plain store and two threads of one row lost updates.
#
# a: output of length n, one term added to each element
# y: array of length n, read by the first loop, then each row is added to it
# b: the n by m values, row by row
# s: length-1 output, the sum of the squares of y
# n: number of rows
# m: number of columns
function flat_row_sum_saves_its_target(a, y, b, s, n, m)
    for i = 1:n
        a[i] = a[i] + y[i] * y[i]
    end
    for k = 1:n * m
        i = div(k - 1, m) + 1
        y[i] = y[i] + b[k] * b[k]
    end
    for i = 1:n
        s[1] = s[1] + y[i] * y[i]
    end
    return nothing
end
