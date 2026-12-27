# ii_time_inplace(u, v, n, nt)
#
# Guard kernel for fuse_ii_loops: a time loop around a pointwise update in place. The inner loop's iterations are independent,
# the time loop's are not (every step writes the same u[i]). Fusing the time loop, or running the inner loop's adjoint before
# the later steps' adjoints, gives a wrong gradient.
#
# u: state array of length n, updated in place
# v: accumulator array of length n
# n: number of points
# nt: number of time steps
function ii_time_inplace(u, v, n, nt)
    for t = 1:nt
        for i = 1:n
            a = u[i]
            u[i] = 0.3 * a * u[i]
            b = a * a
            v[i] = v[i] + b * b * u[i]
        end
    end
    return nothing
end
