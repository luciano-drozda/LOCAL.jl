# conv3x3(x, wt, bs, y, n, cin, cout)
#
# One 3x3 convolution with replicate padding, bias and relu, direct form (one thread per output element, x fastest).
# The loop is the one of the layers of unet2.
#
# x: input, length cin * n * n, channel-major
# wt: weights, length cout * cin * 9, layout [out channel][in channel][ky][kx]
# bs: bias, length cout
# y: output, length cout * n * n, filled in place
# n: image side
# cin: input channels
# cout: output channels
function conv3x3(x, wt, bs, y, n, cin, cout)
    for idx = 1:cout * n * n
        px = mod(idx - 1, n) + 1
        py = mod(div(idx - 1, n), n) + 1
        oc = div(idx - 1, n * n) + 1
        s = bs[oc]
        for ci = 1:cin
            for ky = 1:3
                for kx = 1:3
                    yy = min(max(py + ky - 2, 1), n)
                    xx = min(max(px + kx - 2, 1), n)
                    s += wt[((oc - 1) * cin + ci - 1) * 9 + (ky - 1) * 3 + kx] * x[((ci - 1) * n + yy - 1) * n + xx]
                end
            end
        end
        y[idx] = max(s, 0.0)
    end
    return nothing
end
