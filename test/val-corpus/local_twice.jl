# a is local to each cell loop and written twice in it: its old value is saved. The loop before the time loop reads, in its reverse, the value
# of a that the time loop's first write saved, so a checkpoint keeps a
function local_twice(u, v, n, nt)
    for i = 1:n
        a = u[i]
        v[i] = v[i] + a * a * u[i]
        a = sin(v[i])
        v[i] = v[i] + a * a
    end
    for t = 1:nt
        for i = 1:n
            a = u[i]
            v[i] = v[i] + a * a * u[i]
            a = sin(v[i])
            v[i] = v[i] + a * a
        end
        for i = 1:n
            u[i] = sin(v[i])
        end
    end
    return nothing
end
