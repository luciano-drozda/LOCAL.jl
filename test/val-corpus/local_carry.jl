# q carries from one time step to the next; a is local to the cell loop
function local_carry(u, v, n, nt)
    q = 1.5
    for t = 1:nt
        for i = 1:n
            a = u[i]
            v[i] = v[i] + q + a * a * u[i]
        end
        for i = 1:n
            u[i] = sin(v[i])
        end
        q = u[1]
    end
    return nothing
end
