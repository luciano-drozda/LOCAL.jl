# net_u(u, xc, tc, wx1, wt1, b1, w2, b2, w3, b3, w4, b4, h1, h2, h3, n_h, nc)
#
# Value of the tanh MLP 2 -> n_h -> n_h -> n_h -> 1 at nc points (x, t). Plain network, no jets.
# It is the input of the nested tangent test: STADE differentiates it twice to get u_x and u_xx.
#
# u: output, length nc
# xc, tc: points, length nc each
# wx1, wt1, b1: first layer, length n_h each
# w2, b2: second layer, w2 is n_h * n_h row-major
# w3, b3: third layer, same layout
# w4, b4: output layer, w4 is n_h, b4 is length 1
# h1, h2, h3: activations, length nc * n_h each, scratch
# n_h: hidden width
# nc: number of points
function net_u(u, xc, tc, wx1, wt1, b1, w2, b2, w3, b3, w4, b4, h1, h2, h3, n_h, nc)
    for idx = 1:nc * n_h
        i = div(idx - 1, n_h) + 1
        j = mod(idx - 1, n_h) + 1
        h1[idx] = tanh(wx1[j] * xc[i] + wt1[j] * tc[i] + b1[j])
    end
    for idx = 1:nc * n_h
        i = div(idx - 1, n_h) + 1
        j = mod(idx - 1, n_h) + 1
        s = b2[j]
        for k = 1:n_h
            s += w2[(j - 1) * n_h + k] * h1[(i - 1) * n_h + k]
        end
        h2[idx] = tanh(s)
    end
    for idx = 1:nc * n_h
        i = div(idx - 1, n_h) + 1
        j = mod(idx - 1, n_h) + 1
        s = b3[j]
        for k = 1:n_h
            s += w3[(j - 1) * n_h + k] * h2[(i - 1) * n_h + k]
        end
        h3[idx] = tanh(s)
    end
    for i = 1:nc
        s = b4[1]
        for k = 1:n_h
            s += w4[k] * h3[(i - 1) * n_h + k]
        end
        u[i] = s
    end
    return nothing
end
