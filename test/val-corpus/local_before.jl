# the definition reads a running scalar before the loop updates it
function local_before(u, v, n)
    c = 1.5
    for i = 1:n
        a = u[i] * c
        v[i] = v[i] + a * a * u[i]
        c = u[i]
    end
    for i = 1:n
        u[i] = sin(v[i])
    end
    return nothing
end
