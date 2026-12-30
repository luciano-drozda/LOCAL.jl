# Fixed in v0.16.2. initstacks_* replayed `u = sin(u)` without `u = y[i]` (UndefVarError, seed 16683).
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
