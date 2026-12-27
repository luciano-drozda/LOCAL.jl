# a rebuilt local needs a second one that is used only linearly and has no save of its own
function local_deps(u, w, n, nt)
    for t = 1:nt
        for i = 1:n
            d = u[i] + u[n + 1 - i]
            b = d + 1.0
            w[i] = w[i] + b * b * u[i]
        end
        for i = 1:n
            u[i] = sin(w[i])
        end
    end
    return nothing
end
