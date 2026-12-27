# the needed local is written twice and its second write reads an array the loop writes: neither it nor its user is replayed
function local_reuse(u, y, z, n)
    for i = 1:n
        d = u[i]
        y[i] = y[i] + d * d * u[i]
        d = y[i]
        b = d + 1.0
        z[i] = z[i] + b * b * d
    end
    for i = 1:n
        u[i] = sin(z[i])
    end
    return nothing
end
