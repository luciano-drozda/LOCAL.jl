# upwind steps through locals, ping-pong between two arrays in a time loop
function local_chain(u, w, n, nt)
    for t = 1:nt
        for i = 1:n
            im = mod(i - 2, n) + 1
            uc = u[i]
            p = max(uc, 0.0)
            w[i] = uc - 0.1 * p * (uc - u[im])
        end
        for i = 1:n
            im = mod(i - 2, n) + 1
            uc = w[i]
            p = max(uc, 0.0)
            u[i] = uc - 0.1 * p * (uc - w[im])
        end
    end
    return nothing
end
