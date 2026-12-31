# two_threads_add_to_halves(a, b, c, n)
#
# Two iterations add to one element, a[div(i - 1, 2) + 1], after a loop that reads a. Before v0.14.0 the CUDA adjoint ran one thread for each
# iteration and the threads shared the element.
#
# a: array of length n, updated in place
# b: input of length n
# c: scale factor
# n: number of iterations
function two_threads_add_to_halves(a, b, c, n)
    for i = 1:n
        a[i] = a[i] + tanh(c * (c - a[i]))
    end
    # the additions commute, two iterations for each element
    for i = 1:n
        p = div(i - 1, 2) + 1
        a[p] = a[p] + exp(-(c * c)) * b[i]
    end
    return nothing
end
