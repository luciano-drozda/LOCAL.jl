# keep_push_pop = false: initstacks_* replays `u = sin(u)` without `u = y[i]`, so it stops with UndefVarError (found v0.16.0, seed 16683).
# It needs a local assigned twice, and a later loop whose bound is read from an array.
function sizing_replays_half_a_local(a, b, y, z, idx, n)
    for i = 1:n
        u = y[i]
        u = sin(u)
        z[i] = u * a[i]
    end
    for i = 1:n
        q = idx[i]
        for j = 1:q
            z[i] = z[i] + b[j]
        end
    end
    return nothing
end
