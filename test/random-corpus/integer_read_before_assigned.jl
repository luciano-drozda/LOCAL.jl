# integer_read_before_assigned(a, c, n)
#
# o1 carries the index from one iteration to the next: p1 reads it before the block assigns it. Before v0.13.1 the adjoint restored it wrongly.
#
# a: array of length n, updated in place
# c: scale factor
# n: number of iterations
function integer_read_before_assigned(a, c, n)
    o1 = 0
    # o1 holds the value of the previous iteration
    for i = 1:n
        p1 = o1 + 1
        o1 = mod(i, n)
        a[p1] = c * a[p1]
    end
    return nothing
end
