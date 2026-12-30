# The trip count of each loop with a reassigned bound goes on tripcount_stack before the loop. When two such loops are nested, the backward sweep of
# the outer one pops a trip count of the inner one. The gradient is wrong, with no error (found v0.16.2). keep_push_pop = false is right without the
# loop on `t`, because it then reads trip counts from tables.
function two_retired_bounds_nested(b, y, z, n)
    for t = 1:2
        for i = 1:n
            z[i] = y[i] * z[i]
            w = mod(i, 3) + 1
            for k = 1:w
                q = mod(k, 2) + 1
                for j = 1:q
                    z[j] = sin(z[j]) * b[k]
                end
            end
        end
    end
    return nothing
end
