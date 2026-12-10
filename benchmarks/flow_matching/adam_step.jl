# adam_step(p, g, m, v, n, lr, beta1, beta2, eps, c1, c2)
#
# One Adam update of n parameters. The moments m and v change in place.
#
# p: parameters, length n, updated in place
# g: gradient of the loss, length n
# m: first moment, length n, updated in place
# v: second moment, length n, updated in place
# n: number of parameters
# lr: learning rate
# beta1: decay of the first moment
# beta2: decay of the second moment
# eps: small number that keeps the division finite
# c1: bias correction of the first moment, 1 - beta1^step
# c2: bias correction of the second moment, 1 - beta2^step
function adam_step(p, g, m, v, n, lr, beta1, beta2, eps, c1, c2)
    # every parameter is independent of the others
    for i = 1:n
        mm = beta1 * m[i] + (1.0 - beta1) * g[i]
        vv = beta2 * v[i] + (1.0 - beta2) * g[i] * g[i]
        m[i] = mm
        v[i] = vv
        p[i] = p[i] - lr * (mm / c1) / (sqrt(vv / c2) + eps)
    end
    return nothing
end
