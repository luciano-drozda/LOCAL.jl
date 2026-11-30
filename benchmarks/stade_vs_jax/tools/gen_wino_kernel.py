"""Writes kernels/nn/conv3x3.jl (direct form) and kernels/nn/conv3x3w.jl (Winograd F(2x2,3x3)) of one 3x3 convolution layer with replicate padding, bias and relu.
Usage: python3 gen_wino_kernel.py OUTDIR
The two kernels compute the same layer. The Winograd kernel has four stages (see its header). Stage 3 is written as 16 loops, one for each position of the
4x4 transformed block, because the code generator of STADE sees a matrix product (cout x cin times cin x tt) in each of them and sends it to the tiled kernel or to cuBLAS.
A single loop over (output channel, position, tile) with the position computed from the loop index is not recognized (checked with work/wino/gpu2.jl)."""
import sys, os

DIRECT = '''# conv3x3(x, wt, bs, y, n, cin, cout)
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
'''

HEAD = '''# conv3x3w(x, wt, bs, uu, vv, mm, y, n, cin, cout)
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
'''

def stage1():
    L = ["    # stage 1: filter transform U = G g G^T", "    for ia = 1:cout * cin", "        gb = (ia - 1) * 9"]
    for i in range(3):
        for j in range(3):
            L.append(f"        g{i+1}{j+1} = wt[gb + {3*i+j+1}]")
    for j in range(3):
        L.append(f"        r2{j+1} = 0.5 * (g1{j+1} + g2{j+1} + g3{j+1})")
    for j in range(3):
        L.append(f"        r3{j+1} = 0.5 * (g1{j+1} - g2{j+1} + g3{j+1})")
    rows = [("g11", "g12", "g13"), ("r21", "r22", "r23"), ("r31", "r32", "r33"), ("g31", "g32", "g33")]
    p = 0
    for (a, b, c) in rows:
        outs = [a, f"0.5 * ({a} + {b} + {c})", f"0.5 * ({a} - {b} + {c})", c]
        for o in outs:
            L.append(f"        uu[{p} * nu + ia] = {o}"); p += 1
    L.append("    end")
    return L

def stage2():
    L = ["    # stage 2: input transform V = B^T d B for the 4x4 block of each tile", "    for ib = 1:cin * tt",
         "        tl = mod(ib - 1, tt) + 1", "        ci = div(ib - 1, tt) + 1", "        ty = div(tl - 1, h) + 1", "        tx = mod(tl - 1, h) + 1"]
    for k, off in enumerate((-2, -1, 0, 1)):
        o = f"2 * ty {'+' if off >= 0 else '-'} {abs(off)}" if off else "2 * ty"
        L.append(f"        y{k} = min(max({o}, 1), n)")
    for k, off in enumerate((-2, -1, 0, 1)):
        o = f"2 * tx {'+' if off >= 0 else '-'} {abs(off)}" if off else "2 * tx"
        L.append(f"        x{k} = min(max({o}, 1), n)")
    L.append("        cb = (ci - 1) * n")
    for i in range(4):
        for j in range(4):
            L.append(f"        d{i}{j} = x[(cb + y{i} - 1) * n + x{j}]")
    for j in range(4):
        L.append(f"        t0{j} = d0{j} - d2{j}"); L.append(f"        t1{j} = d1{j} + d2{j}")
        L.append(f"        t2{j} = d2{j} - d1{j}"); L.append(f"        t3{j} = d1{j} - d3{j}")
    p = 0
    for i in range(4):
        outs = [f"t{i}0 - t{i}2", f"t{i}1 + t{i}2", f"t{i}2 - t{i}1", f"t{i}1 - t{i}3"]
        for o in outs:
            L.append(f"        vv[{p} * nv + ib] = {o}"); p += 1
    L.append("    end")
    return L

def stage3():
    L = ["    # stage 3: one matrix product for each of the 16 positions, summed over the input channels"]
    for p in range(16):
        L += [f"    for im{p} = 1:cout * tt",
              f"        tl{p} = mod(im{p} - 1, tt) + 1",
              f"        oc{p} = div(im{p} - 1, tt) + 1",
              f"        acc{p} = 0.0",
              f"        for ci{p} = 1:cin",
              f"            acc{p} += uu[{p} * nu + (oc{p} - 1) * cin + ci{p}] * vv[{p} * nv + (ci{p} - 1) * tt + tl{p}]",
              "        end",
              f"        mm[{p} * nm + im{p}] = acc{p}",
              "    end"]
    return L

def stage4():
    L = ["    # stage 4: inverse transform Y = A^T m A of each tile, bias, relu", "    for io = 1:cout * tt",
         "        tl4 = mod(io - 1, tt) + 1", "        oc4 = div(io - 1, tt) + 1", "        ty4 = div(tl4 - 1, h) + 1", "        tx4 = mod(tl4 - 1, h) + 1"]
    for p in range(16):
        L.append(f"        m{p // 4}{p % 4} = mm[{p} * nm + io]")
    for j in range(4):
        L.append(f"        p0{j} = m0{j} + m1{j} + m2{j}"); L.append(f"        p1{j} = m1{j} - m2{j} - m3{j}")
    L += ["        b4 = bs[oc4]", "        yo = ((oc4 - 1) * n + 2 * ty4 - 2) * n + 2 * tx4 - 1",
          "        y[yo] = max(p00 + p01 + p02 + b4, 0.0)", "        y[yo + 1] = max(p01 - p02 - p03 + b4, 0.0)",
          "        y[yo + n] = max(p10 + p11 + p12 + b4, 0.0)", "        y[yo + n + 1] = max(p11 - p12 - p13 + b4, 0.0)", "    end"]
    return L

def main(out):
    os.makedirs(out, exist_ok=True)
    open(os.path.join(out, "conv3x3.jl"), "w").write(DIRECT)
    body = HEAD + "\n".join(stage1() + stage2() + stage3() + stage4()) + "\n    return nothing\nend\n"
    open(os.path.join(out, "conv3x3w.jl"), "w").write(body)

main(sys.argv[1])
