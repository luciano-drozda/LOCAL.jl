# Fixed in v0.16.2. keep_push_pop = false sized and indexed the stacks of the inner loop with a value of the scalar `i` of the second loop, not with the
# loop variable `i` of the first one (BoundsError, seed 14065). The inner loop is triangular, so keep_push_pop = false now refuses this kernel by name.
function loop_variable_is_also_a_scalar(a, y, z, n)
    for t = 1:2
        for i = 1:n
            for j = 1:i
                a[i] = a[i] + y[j]
            end
        end
        for k = 1:n
            i = k
            z[k] = a[i] * a[i]
        end
    end
    return nothing
end
