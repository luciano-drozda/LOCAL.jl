# a loop inside a branch, then a top-level loop, sharing one local
function local_iffirst(u, x, v, y, n)
    if n > 1
        for i = 1:n
            a = x[i]
            y[i] = y[i] + a * a * a
        end
    end
    for i = 1:n
        a = u[i]
        v[i] = v[i] + a * a
    end
    return nothing
end
