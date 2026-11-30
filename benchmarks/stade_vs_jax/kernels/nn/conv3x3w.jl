# conv3x3w(x, wt, bs, uu, vv, mm, y, n, cin, cout)
#
# The layer of conv3x3 with the Winograd algorithm F(2x2, 3x3): each 2x2 block of outputs (a tile) needs a 4x4 block of inputs, and the
# multiplications of a tile go from 36 to 16 for each pair of channels. Four stages:
#  1. transform of each 3x3 filter into 16 numbers (uu),
#  2. transform of each 4x4 block of the input into 16 numbers (vv),
#  3. for each of the 16 positions, one matrix product of the transformed filters (cout x cin) and blocks (cin x tt), into mm,
#  4. transform of the 16 products of a tile back into 2x2 outputs, with bias and relu (y).
# The blocks are read with the index clamped to the image (replicate padding), as in conv3x3. The image side n is even.
# Stage 3 is written as 16 loops, one for each position, so that each loop is one matrix product.
#
# x: input, length cin * n * n, channel-major
# wt: weights, length cout * cin * 9, layout [out channel][in channel][ky][kx]
# bs: bias, length cout
# uu: transformed filters, length 16 * cout * cin, layout [position][out channel][in channel], filled in place
# vv: transformed input blocks, length 16 * cin * tt with tt = (n / 2)^2, layout [position][in channel][tile], filled in place
# mm: products, length 16 * cout * tt, layout [position][out channel][tile], filled in place
# y: output, length cout * n * n, filled in place
# n: image side
# cin: input channels
# cout: output channels
function conv3x3w(x, wt, bs, uu, vv, mm, y, n, cin, cout)
    h = div(n, 2)
    tt = h * h
    nu = cout * cin
    nv = cin * tt
    nm = cout * tt
    # stage 1: filter transform U = G g G^T
    for ia = 1:cout * cin
        gb = (ia - 1) * 9
        g11 = wt[gb + 1]
        g12 = wt[gb + 2]
        g13 = wt[gb + 3]
        g21 = wt[gb + 4]
        g22 = wt[gb + 5]
        g23 = wt[gb + 6]
        g31 = wt[gb + 7]
        g32 = wt[gb + 8]
        g33 = wt[gb + 9]
        r21 = 0.5 * (g11 + g21 + g31)
        r22 = 0.5 * (g12 + g22 + g32)
        r23 = 0.5 * (g13 + g23 + g33)
        r31 = 0.5 * (g11 - g21 + g31)
        r32 = 0.5 * (g12 - g22 + g32)
        r33 = 0.5 * (g13 - g23 + g33)
        uu[0 * nu + ia] = g11
        uu[1 * nu + ia] = 0.5 * (g11 + g12 + g13)
        uu[2 * nu + ia] = 0.5 * (g11 - g12 + g13)
        uu[3 * nu + ia] = g13
        uu[4 * nu + ia] = r21
        uu[5 * nu + ia] = 0.5 * (r21 + r22 + r23)
        uu[6 * nu + ia] = 0.5 * (r21 - r22 + r23)
        uu[7 * nu + ia] = r23
        uu[8 * nu + ia] = r31
        uu[9 * nu + ia] = 0.5 * (r31 + r32 + r33)
        uu[10 * nu + ia] = 0.5 * (r31 - r32 + r33)
        uu[11 * nu + ia] = r33
        uu[12 * nu + ia] = g31
        uu[13 * nu + ia] = 0.5 * (g31 + g32 + g33)
        uu[14 * nu + ia] = 0.5 * (g31 - g32 + g33)
        uu[15 * nu + ia] = g33
    end
    # stage 2: input transform V = B^T d B for the 4x4 block of each tile
    for ib = 1:cin * tt
        tl = mod(ib - 1, tt) + 1
        ci = div(ib - 1, tt) + 1
        ty = div(tl - 1, h) + 1
        tx = mod(tl - 1, h) + 1
        y0 = min(max(2 * ty - 2, 1), n)
        y1 = min(max(2 * ty - 1, 1), n)
        y2 = min(max(2 * ty, 1), n)
        y3 = min(max(2 * ty + 1, 1), n)
        x0 = min(max(2 * tx - 2, 1), n)
        x1 = min(max(2 * tx - 1, 1), n)
        x2 = min(max(2 * tx, 1), n)
        x3 = min(max(2 * tx + 1, 1), n)
        cb = (ci - 1) * n
        d00 = x[(cb + y0 - 1) * n + x0]
        d01 = x[(cb + y0 - 1) * n + x1]
        d02 = x[(cb + y0 - 1) * n + x2]
        d03 = x[(cb + y0 - 1) * n + x3]
        d10 = x[(cb + y1 - 1) * n + x0]
        d11 = x[(cb + y1 - 1) * n + x1]
        d12 = x[(cb + y1 - 1) * n + x2]
        d13 = x[(cb + y1 - 1) * n + x3]
        d20 = x[(cb + y2 - 1) * n + x0]
        d21 = x[(cb + y2 - 1) * n + x1]
        d22 = x[(cb + y2 - 1) * n + x2]
        d23 = x[(cb + y2 - 1) * n + x3]
        d30 = x[(cb + y3 - 1) * n + x0]
        d31 = x[(cb + y3 - 1) * n + x1]
        d32 = x[(cb + y3 - 1) * n + x2]
        d33 = x[(cb + y3 - 1) * n + x3]
        t00 = d00 - d20
        t10 = d10 + d20
        t20 = d20 - d10
        t30 = d10 - d30
        t01 = d01 - d21
        t11 = d11 + d21
        t21 = d21 - d11
        t31 = d11 - d31
        t02 = d02 - d22
        t12 = d12 + d22
        t22 = d22 - d12
        t32 = d12 - d32
        t03 = d03 - d23
        t13 = d13 + d23
        t23 = d23 - d13
        t33 = d13 - d33
        vv[0 * nv + ib] = t00 - t02
        vv[1 * nv + ib] = t01 + t02
        vv[2 * nv + ib] = t02 - t01
        vv[3 * nv + ib] = t01 - t03
        vv[4 * nv + ib] = t10 - t12
        vv[5 * nv + ib] = t11 + t12
        vv[6 * nv + ib] = t12 - t11
        vv[7 * nv + ib] = t11 - t13
        vv[8 * nv + ib] = t20 - t22
        vv[9 * nv + ib] = t21 + t22
        vv[10 * nv + ib] = t22 - t21
        vv[11 * nv + ib] = t21 - t23
        vv[12 * nv + ib] = t30 - t32
        vv[13 * nv + ib] = t31 + t32
        vv[14 * nv + ib] = t32 - t31
        vv[15 * nv + ib] = t31 - t33
    end
    # stage 3: one matrix product for each of the 16 positions, summed over the input channels
    for im0 = 1:cout * tt
        tl0 = mod(im0 - 1, tt) + 1
        oc0 = div(im0 - 1, tt) + 1
        acc0 = 0.0
        for ci0 = 1:cin
            acc0 += uu[0 * nu + (oc0 - 1) * cin + ci0] * vv[0 * nv + (ci0 - 1) * tt + tl0]
        end
        mm[0 * nm + im0] = acc0
    end
    for im1 = 1:cout * tt
        tl1 = mod(im1 - 1, tt) + 1
        oc1 = div(im1 - 1, tt) + 1
        acc1 = 0.0
        for ci1 = 1:cin
            acc1 += uu[1 * nu + (oc1 - 1) * cin + ci1] * vv[1 * nv + (ci1 - 1) * tt + tl1]
        end
        mm[1 * nm + im1] = acc1
    end
    for im2 = 1:cout * tt
        tl2 = mod(im2 - 1, tt) + 1
        oc2 = div(im2 - 1, tt) + 1
        acc2 = 0.0
        for ci2 = 1:cin
            acc2 += uu[2 * nu + (oc2 - 1) * cin + ci2] * vv[2 * nv + (ci2 - 1) * tt + tl2]
        end
        mm[2 * nm + im2] = acc2
    end
    for im3 = 1:cout * tt
        tl3 = mod(im3 - 1, tt) + 1
        oc3 = div(im3 - 1, tt) + 1
        acc3 = 0.0
        for ci3 = 1:cin
            acc3 += uu[3 * nu + (oc3 - 1) * cin + ci3] * vv[3 * nv + (ci3 - 1) * tt + tl3]
        end
        mm[3 * nm + im3] = acc3
    end
    for im4 = 1:cout * tt
        tl4 = mod(im4 - 1, tt) + 1
        oc4 = div(im4 - 1, tt) + 1
        acc4 = 0.0
        for ci4 = 1:cin
            acc4 += uu[4 * nu + (oc4 - 1) * cin + ci4] * vv[4 * nv + (ci4 - 1) * tt + tl4]
        end
        mm[4 * nm + im4] = acc4
    end
    for im5 = 1:cout * tt
        tl5 = mod(im5 - 1, tt) + 1
        oc5 = div(im5 - 1, tt) + 1
        acc5 = 0.0
        for ci5 = 1:cin
            acc5 += uu[5 * nu + (oc5 - 1) * cin + ci5] * vv[5 * nv + (ci5 - 1) * tt + tl5]
        end
        mm[5 * nm + im5] = acc5
    end
    for im6 = 1:cout * tt
        tl6 = mod(im6 - 1, tt) + 1
        oc6 = div(im6 - 1, tt) + 1
        acc6 = 0.0
        for ci6 = 1:cin
            acc6 += uu[6 * nu + (oc6 - 1) * cin + ci6] * vv[6 * nv + (ci6 - 1) * tt + tl6]
        end
        mm[6 * nm + im6] = acc6
    end
    for im7 = 1:cout * tt
        tl7 = mod(im7 - 1, tt) + 1
        oc7 = div(im7 - 1, tt) + 1
        acc7 = 0.0
        for ci7 = 1:cin
            acc7 += uu[7 * nu + (oc7 - 1) * cin + ci7] * vv[7 * nv + (ci7 - 1) * tt + tl7]
        end
        mm[7 * nm + im7] = acc7
    end
    for im8 = 1:cout * tt
        tl8 = mod(im8 - 1, tt) + 1
        oc8 = div(im8 - 1, tt) + 1
        acc8 = 0.0
        for ci8 = 1:cin
            acc8 += uu[8 * nu + (oc8 - 1) * cin + ci8] * vv[8 * nv + (ci8 - 1) * tt + tl8]
        end
        mm[8 * nm + im8] = acc8
    end
    for im9 = 1:cout * tt
        tl9 = mod(im9 - 1, tt) + 1
        oc9 = div(im9 - 1, tt) + 1
        acc9 = 0.0
        for ci9 = 1:cin
            acc9 += uu[9 * nu + (oc9 - 1) * cin + ci9] * vv[9 * nv + (ci9 - 1) * tt + tl9]
        end
        mm[9 * nm + im9] = acc9
    end
    for im10 = 1:cout * tt
        tl10 = mod(im10 - 1, tt) + 1
        oc10 = div(im10 - 1, tt) + 1
        acc10 = 0.0
        for ci10 = 1:cin
            acc10 += uu[10 * nu + (oc10 - 1) * cin + ci10] * vv[10 * nv + (ci10 - 1) * tt + tl10]
        end
        mm[10 * nm + im10] = acc10
    end
    for im11 = 1:cout * tt
        tl11 = mod(im11 - 1, tt) + 1
        oc11 = div(im11 - 1, tt) + 1
        acc11 = 0.0
        for ci11 = 1:cin
            acc11 += uu[11 * nu + (oc11 - 1) * cin + ci11] * vv[11 * nv + (ci11 - 1) * tt + tl11]
        end
        mm[11 * nm + im11] = acc11
    end
    for im12 = 1:cout * tt
        tl12 = mod(im12 - 1, tt) + 1
        oc12 = div(im12 - 1, tt) + 1
        acc12 = 0.0
        for ci12 = 1:cin
            acc12 += uu[12 * nu + (oc12 - 1) * cin + ci12] * vv[12 * nv + (ci12 - 1) * tt + tl12]
        end
        mm[12 * nm + im12] = acc12
    end
    for im13 = 1:cout * tt
        tl13 = mod(im13 - 1, tt) + 1
        oc13 = div(im13 - 1, tt) + 1
        acc13 = 0.0
        for ci13 = 1:cin
            acc13 += uu[13 * nu + (oc13 - 1) * cin + ci13] * vv[13 * nv + (ci13 - 1) * tt + tl13]
        end
        mm[13 * nm + im13] = acc13
    end
    for im14 = 1:cout * tt
        tl14 = mod(im14 - 1, tt) + 1
        oc14 = div(im14 - 1, tt) + 1
        acc14 = 0.0
        for ci14 = 1:cin
            acc14 += uu[14 * nu + (oc14 - 1) * cin + ci14] * vv[14 * nv + (ci14 - 1) * tt + tl14]
        end
        mm[14 * nm + im14] = acc14
    end
    for im15 = 1:cout * tt
        tl15 = mod(im15 - 1, tt) + 1
        oc15 = div(im15 - 1, tt) + 1
        acc15 = 0.0
        for ci15 = 1:cin
            acc15 += uu[15 * nu + (oc15 - 1) * cin + ci15] * vv[15 * nv + (ci15 - 1) * tt + tl15]
        end
        mm[15 * nm + im15] = acc15
    end
    # stage 4: inverse transform Y = A^T m A of each tile, bias, relu
    for io = 1:cout * tt
        tl4 = mod(io - 1, tt) + 1
        oc4 = div(io - 1, tt) + 1
        ty4 = div(tl4 - 1, h) + 1
        tx4 = mod(tl4 - 1, h) + 1
        m00 = mm[0 * nm + io]
        m01 = mm[1 * nm + io]
        m02 = mm[2 * nm + io]
        m03 = mm[3 * nm + io]
        m10 = mm[4 * nm + io]
        m11 = mm[5 * nm + io]
        m12 = mm[6 * nm + io]
        m13 = mm[7 * nm + io]
        m20 = mm[8 * nm + io]
        m21 = mm[9 * nm + io]
        m22 = mm[10 * nm + io]
        m23 = mm[11 * nm + io]
        m30 = mm[12 * nm + io]
        m31 = mm[13 * nm + io]
        m32 = mm[14 * nm + io]
        m33 = mm[15 * nm + io]
        p00 = m00 + m10 + m20
        p10 = m10 - m20 - m30
        p01 = m01 + m11 + m21
        p11 = m11 - m21 - m31
        p02 = m02 + m12 + m22
        p12 = m12 - m22 - m32
        p03 = m03 + m13 + m23
        p13 = m13 - m23 - m33
        b4 = bs[oc4]
        yo = ((oc4 - 1) * n + 2 * ty4 - 2) * n + 2 * tx4 - 1
        y[yo] = max(p00 + p01 + p02 + b4, 0.0)
        y[yo + 1] = max(p01 - p02 - p03 + b4, 0.0)
        y[yo + n] = max(p10 + p11 + p12 + b4, 0.0)
        y[yo + n + 1] = max(p11 - p12 - p13 + b4, 0.0)
    end
    return nothing
end
