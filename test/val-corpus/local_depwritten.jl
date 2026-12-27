# b depends on a, whose source array the loop overwrites
function local_depwritten(u, v, n)
    for i = 1:n
        a = u[i]
        u[i] = 0.3 * a * u[i]
        b = a * a
        v[i] = v[i] + b * b * u[i]
    end
    return nothing
end
