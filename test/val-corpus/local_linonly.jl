# the source array is read only linearly, then overwritten by a later loop
function local_linonly(u, y, n, nt)
    for t = 1:nt
        for i = 1:n
            a = u[i]
            y[i] = y[i] + a * a
        end
        for i = 1:n
            u[i] = sin(y[i])
        end
    end
    return nothing
end
