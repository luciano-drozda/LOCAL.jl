# fm_sample_step(xn, x, t0, dt, freq, w1, b1, w2, b2, w3, b3, w4, b4, feat, h1, h2, h3, n_h, nb, n_f)
#
# One Euler step of the flow: xn = x + dt * v(x, t0), with the velocity network of fm_loss. All samples share the time t0.
#
# xn: output array, the samples after the step, length 2*nb
# x: input samples, length 2*nb, sample i at positions 2*i-1 and 2*i
# t0: time of the step
# dt: step size
# freq, w1, b1, w2, b2, w3, b3, w4, b4: network parameters, as in fm_loss
# feat: scratch array for the network input, length nb*(2 + 2*n_f)
# h1, h2, h3: scratch arrays for the hidden layers, length nb*n_h
# n_h: width of the hidden layers
# nb: number of samples
# n_f: number of time frequencies
function fm_sample_step(xn, x, t0, dt, freq, w1, b1, w2, b2, w3, b3, w4, b4, feat, h1, h2, h3, n_h, nb, n_f)
    d_in = 2 + 2 * n_f
    # network input: the sample and the Fourier features of t0
    for idx = 1:nb * 2
        i = div(idx - 1, 2) + 1
        c = mod(idx - 1, 2) + 1
        feat[(i - 1) * d_in + c] = x[idx]
    end
    for idx = 1:nb * n_f
        i = div(idx - 1, n_f) + 1
        q = mod(idx - 1, n_f) + 1
        feat[(i - 1) * d_in + 2 + q] = sin(freq[q] * t0)
        feat[(i - 1) * d_in + 2 + n_f + q] = cos(freq[q] * t0)
    end
    # first hidden layer (SiLU)
    for idx = 1:nb * n_h
        i = div(idx - 1, n_h) + 1
        j = mod(idx - 1, n_h) + 1
        s = b1[j]
        for k = 1:d_in
            s += w1[(j - 1) * d_in + k] * feat[(i - 1) * d_in + k]
        end
        h1[idx] = s / (1.0 + exp(-s))
    end
    # second hidden layer (SiLU)
    for idx = 1:nb * n_h
        i = div(idx - 1, n_h) + 1
        j = mod(idx - 1, n_h) + 1
        s = b2[j]
        for k = 1:n_h
            s += w2[(j - 1) * n_h + k] * h1[(i - 1) * n_h + k]
        end
        h2[idx] = s / (1.0 + exp(-s))
    end
    # third hidden layer (tanh)
    for idx = 1:nb * n_h
        i = div(idx - 1, n_h) + 1
        j = mod(idx - 1, n_h) + 1
        s = b3[j]
        for k = 1:n_h
            s += w3[(j - 1) * n_h + k] * h2[(i - 1) * n_h + k]
        end
        h3[idx] = tanh(s)
    end
    # linear output and the Euler update
    for idx = 1:nb * 2
        i = div(idx - 1, 2) + 1
        c = mod(idx - 1, 2) + 1
        v = b4[c]
        for k = 1:n_h
            v += w4[(c - 1) * n_h + k] * h3[(i - 1) * n_h + k]
        end
        xn[idx] = x[idx] + dt * v
    end
    return nothing
end
