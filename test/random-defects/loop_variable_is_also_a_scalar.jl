# keep_push_pop = false: the stacks of the inner loop are sized and indexed with a value of the scalar `i` of the second loop, not with the loop
# variable `i` of the first one, so the run stops with BoundsError (found v0.16.0, seed 14065). Without the scalar, STADE refuses this kernel.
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
