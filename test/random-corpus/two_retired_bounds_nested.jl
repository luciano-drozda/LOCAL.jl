# Fixed in v0.16.3. The trip count of each loop with a reassigned bound went on tripcount_stack before the loop. With two such loops nested, the
# backward sweep of the outer one popped a trip count of the inner one: a wrong gradient with no error (found v0.16.2).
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
