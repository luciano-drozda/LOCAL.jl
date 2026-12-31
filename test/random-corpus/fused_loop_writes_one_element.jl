# fused_loop_writes_one_element(a, z, n)
#
# Every iteration writes z[1], so the last one gives the value and the order matters. fuse_ii_loops reordered such a loop before v0.13.0.
#
# a: input of length n
# z: output of length n, only z[1] is written
# n: number of iterations
function fused_loop_writes_one_element(a, z, n)
    # order-dependent: each iteration overwrites z[1]
    for i = 1:n
        u = a[i]
        w = tanh(u) * u
        z[1] = 0.5 * a[i] * w + u
    end
    return nothing
end
