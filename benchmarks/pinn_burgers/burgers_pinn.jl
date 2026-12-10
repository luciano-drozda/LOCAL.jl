# burgers_pinn(loss, xc, tc, xb, tb, uref, wx1, wt1, b1, w2, b2, w3, b3, w4, b4, nu, wc, wb,
#              h1, h1x, h1t, h1xx, h2, h2x, h2t, h2xx, h3, h3x, h3t, h3xx, g1, g2, g3, n_h, nc, nb)
#
# Loss of a physics-informed neural network for the 1D viscous Burgers equation
#   u_t + u u_x - nu u_xx = 0
# The network u(x, t) is a tanh MLP, 2 -> n_h -> n_h -> n_h -> 1.
# Each neuron carries a jet (value, d/dx, d/dt, d^2/dx^2) through the layers by hand,
# because a PDE residual needs derivatives of the network with respect to its inputs.
# The loss is wc * sum of the squared residuals at the collocation points
# plus wb * sum of the squared misfits at the initial and boundary points.
# STADE then differentiates this loss with respect to the weights.
#
# loss: length-1 output array, accumulated in place
# xc, tc: collocation points, length nc each
# xb, tb: initial and boundary points, length nb each
# uref: values of u at the initial and boundary points, length nb
# wx1, wt1, b1: first layer (weights of x and t, bias), length n_h each
# w2, b2: second layer, w2 is n_h * n_h row-major, b2 is n_h
# w3, b3: third layer, same layout as the second layer
# w4, b4: output layer, w4 is n_h, b4 is length 1
# nu: viscosity
# wc, wb: weights of the residual loss and of the initial and boundary loss
# h1, h1x, h1t, h1xx: first-layer activation and its jet at the collocation points, length nc * n_h, scratch
# h2 ..., h3 ...: the same for the second and the third layer
# g1, g2, g3: activations at the initial and boundary points, length nb * n_h each, scratch
# n_h: width of the hidden layers
# nc: number of collocation points
# nb: number of initial and boundary points
function burgers_pinn(loss, xc, tc, xb, tb, uref, wx1, wt1, b1, w2, b2, w3, b3, w4, b4, nu, wc, wb, h1, h1x, h1t, h1xx, h2, h2x, h2t, h2xx, h3, h3x, h3t, h3xx, g1, g2, g3, n_h, nc, nb)
    # first layer at the collocation points, one thread per (point, neuron)
    for idx = 1:nc * n_h
        i = div(idx - 1, n_h) + 1
        j = mod(idx - 1, n_h) + 1
        s = wx1[j] * xc[i] + wt1[j] * tc[i] + b1[j]
        h = tanh(s)
        d = 1.0 - h * h
        h1[idx] = h
        h1x[idx] = d * wx1[j]
        h1t[idx] = d * wt1[j]
        # the preactivation is linear in x, so its second derivative is zero
        h1xx[idx] = -2.0 * h * d * wx1[j] * wx1[j]
    end
    # second layer: the jets of the preactivation are linear in the jets of the layer before
    for idx = 1:nc * n_h
        i = div(idx - 1, n_h) + 1
        j = mod(idx - 1, n_h) + 1
        s = b2[j]
        sx = 0.0
        st = 0.0
        sxx = 0.0
        for k = 1:n_h
            wv = w2[(j - 1) * n_h + k]
            s += wv * h1[(i - 1) * n_h + k]
            sx += wv * h1x[(i - 1) * n_h + k]
            st += wv * h1t[(i - 1) * n_h + k]
            sxx += wv * h1xx[(i - 1) * n_h + k]
        end
        h = tanh(s)
        d = 1.0 - h * h
        h2[idx] = h
        h2x[idx] = d * sx
        h2t[idx] = d * st
        # chain rule of the second derivative of tanh
        h2xx[idx] = d * sxx - 2.0 * h * d * sx * sx
    end
    # third layer
    for idx = 1:nc * n_h
        i = div(idx - 1, n_h) + 1
        j = mod(idx - 1, n_h) + 1
        s = b3[j]
        sx = 0.0
        st = 0.0
        sxx = 0.0
        for k = 1:n_h
            wv = w3[(j - 1) * n_h + k]
            s += wv * h2[(i - 1) * n_h + k]
            sx += wv * h2x[(i - 1) * n_h + k]
            st += wv * h2t[(i - 1) * n_h + k]
            sxx += wv * h2xx[(i - 1) * n_h + k]
        end
        h = tanh(s)
        d = 1.0 - h * h
        h3[idx] = h
        h3x[idx] = d * sx
        h3t[idx] = d * st
        h3xx[idx] = d * sxx - 2.0 * h * d * sx * sx
    end
    # output layer is linear, then the Burgers residual and its squared sum
    for i = 1:nc
        u = b4[1]
        ux = 0.0
        ut = 0.0
        uxx = 0.0
        for k = 1:n_h
            wv = w4[k]
            u += wv * h3[(i - 1) * n_h + k]
            ux += wv * h3x[(i - 1) * n_h + k]
            ut += wv * h3t[(i - 1) * n_h + k]
            uxx += wv * h3xx[(i - 1) * n_h + k]
        end
        r = ut + u * ux - nu * uxx
        loss[1] = loss[1] + wc * r * r
    end
    # initial and boundary points need the value only
    for idx = 1:nb * n_h
        i = div(idx - 1, n_h) + 1
        j = mod(idx - 1, n_h) + 1
        g1[idx] = tanh(wx1[j] * xb[i] + wt1[j] * tb[i] + b1[j])
    end
    for idx = 1:nb * n_h
        i = div(idx - 1, n_h) + 1
        j = mod(idx - 1, n_h) + 1
        s = b2[j]
        for k = 1:n_h
            s += w2[(j - 1) * n_h + k] * g1[(i - 1) * n_h + k]
        end
        g2[idx] = tanh(s)
    end
    for idx = 1:nb * n_h
        i = div(idx - 1, n_h) + 1
        j = mod(idx - 1, n_h) + 1
        s = b3[j]
        for k = 1:n_h
            s += w3[(j - 1) * n_h + k] * g2[(i - 1) * n_h + k]
        end
        g3[idx] = tanh(s)
    end
    for i = 1:nb
        u = b4[1]
        for k = 1:n_h
            u += w4[k] * g3[(i - 1) * n_h + k]
        end
        loss[1] = loss[1] + wb * (u - uref[i]) * (u - uref[i])
    end
    return nothing
end
