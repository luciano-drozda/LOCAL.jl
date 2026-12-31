# split_reassigned_scalar(a, b, c, n)
#
# The kernel assigns a new value to its scalar argument c and uses it after that. Before v0.13.1 the backward half of the split adjoint used the
# old value.
#
# a: array of length n, updated in place
# b: input of length n
# c: scalar, replaced before the loop
# n: number of iterations
function split_reassigned_scalar(a, b, c, n)
    c = sin(c * b[1])
    # independent update with the new c
    for i = 1:n
        a[i] = a[i] + c * b[i]
    end
    return nothing
end
