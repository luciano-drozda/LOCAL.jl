#!/usr/bin/env python3
"""Writes kernels/solvers/mg2d_poisson.jl: a geometric multigrid V-cycle solver of the 2D Poisson equation, in the STADE kernel style (skill-stade).

Usage: python3 tools/gen_mg2d_kernel.py [OUT.jl]      (default: kernels/solvers/mg2d_poisson.jl)

The kernel has a fixed number of levels (NLEV). The size and offset of every level are scalars that the kernel assigns once, before any loop,
so the generated code has no stack for a bound that changes inside a level loop (skill-stade, rule 4, exception). Each level has its own loops.
Every grid sweep is one iteration-independent loop over the flattened grid (rule 2). Gauss-Seidel is not used: weighted Jacobi writes to a second array.
"""
import os, sys

NLEV = 8
H = os.path.dirname(os.path.abspath(__file__))
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(H, "..", "kernels", "solvers", "mg2d_poisson.jl")
L = range(1, NLEV + 1)
out = []
def w(s=""): out.append(s)

def grid_loop(l, lines, comment=None, ind="    "):
    n, ld, o = f"n{l}", f"ld{l}", f"o{l}"
    if comment: w(f"{ind}# {comment}")
    w(f"{ind}for idx = 1:{n} * {n}")
    w(f"{ind}    i = mod(idx - 1, {n}) + 1")
    w(f"{ind}    j = div(idx - 1, {n}) + 1")
    w(f"{ind}    p = {o} + j * {ld} + i + 1")
    for s in lines: w(f"{ind}    {s}")
    w(f"{ind}end")

def stencil(a, l):  # sum of the four neighbours of p in array a
    return f"{a}[p - 1] + {a}[p + 1] + {a}[p - ld{l}] + {a}[p + ld{l}]"

def sweep(l, src, dst, ind="    "):
    # weighted Jacobi, omega = 0.8: dst = 0.2 src + 0.2 (sum of the neighbours + h^2 f)
    grid_loop(l, [f"{dst}[p] = 0.2 * {src}[p] + 0.2 * ({stencil(src, l)} + hh{l} * f[p])"], f"weighted Jacobi sweep {src} -> {dst}, level {l}", ind)

def smooth_pairs(l, count, ind="    "):
    w(f"{ind}# relaxation pairs: sweep s + 1 reads what sweep s wrote, so this loop stays sequential")
    w(f"{ind}for s = 1:{count}")
    sweep(l, "u", "t", ind + "    ")
    sweep(l, "t", "u", ind + "    ")
    w(f"{ind}end")

w("# mg2d_poisson(u, f, r, t, nrm, nf, ncyc, npre, npost, ncs)")
w("#")
w(f"# Geometric multigrid solver of the 2D Poisson equation -laplace(u) = f on the unit square, u = 0 on the boundary.")
w(f"# ncyc V-cycles, {NLEV} grids, 5-point stencil, vertex-centered grids with nf = 2^k - 1 interior points per direction.")
w("# Relaxation: weighted Jacobi with omega = 0.8, written to a second array, so every sweep is an independent loop.")
w("# Restriction: full weighting. Prolongation: bilinear. Residual norm of the last iterate at the end.")
w("# Every grid has a frame of zeros (one point wide), so the stencils need no branch at the boundary.")
w("# All grids sit one after the other in each of the arrays u, f, r, t. Grid l has n_l x n_l interior points, row length n_l + 2,")
w("# and starts at offset o_l; the point (i, j), 1 <= i, j <= n_l, of grid l is at index o_l + j * (n_l + 2) + i + 1. The grids are")
w("# numbered from the finest (l = 1, n_1 = nf) to the coarsest, and n_(l+1) = (n_l - 1) / 2.")
w("#")
w("# u: solution. On grid 1 the initial guess on entry, the iterate on exit. The other grids hold the corrections (scratch). Frame must be 0.")
w("# f: right-hand side. Grid 1 is the input. The other grids are written (restricted residuals). Frame must be 0.")
w("# r: residual, scratch. Frame must be 0.")
w("# t: second relaxation array, scratch. Frame must be 0.")
w("# nrm: length-1 output, nrm[1] = sum of the squared residual of the final iterate on grid 1")
w("# nf: interior points per direction on grid 1; nf + 1 must be divisible by 2^7 = 128")
w("# ncyc: number of V-cycles")
w("# npre: number of relaxation pairs (two sweeps each) before the restriction on every grid but the coarsest")
w("# npost: number of relaxation pairs after the first post-relaxation sweep, which starts from the corrected iterate")
w("# ncs: number of relaxation pairs on the coarsest grid")
w("function mg2d_poisson(u, f, r, t, nrm, nf, ncyc, npre, npost, ncs)")
w("    # sizes, offsets and squared mesh widths of every grid, assigned once, before the loops")
w("    # squared mesh width of grid 1, h = 1 / (nf + 1)")
w("    hh1 = 1.0 / ((nf + 1) * (nf + 1))")
w("    n1 = nf")
w("    ld1 = n1 + 2")
w("    o1 = 0")
for l in range(2, NLEV + 1):
    w(f"    n{l} = div(n{l-1} - 1, 2)")
    w(f"    ld{l} = n{l} + 2")
    w(f"    o{l} = o{l-1} + ld{l-1} * ld{l-1}")
    w(f"    hh{l} = hh{l-1} * 4.0")
w("    # one V-cycle per pass; the iterate of the pass before is the initial guess of the next, so this loop stays sequential")
w("    for cyc = 1:ncyc")
w("        # ---- down leg: relax, residual, restrict")
for l in range(1, NLEV):
    w(f"        # grid {l}")
    if l > 1:
        grid_loop(l, ["u[p] = 0.0"], f"zero initial guess of the correction, grid {l}", "        ")
    smooth_pairs(l, "npre", "        ")
    grid_loop(l, [f"r[p] = f[p] - (4.0 * u[p] - ({stencil('u', l)})) / hh{l}"], f"residual, grid {l}", "        ")
    c = l + 1
    w(f"        # full weighting of the residual of grid {l} gives the right-hand side of grid {c}")
    w(f"        for idx = 1:n{c} * n{c}")
    w(f"            i = mod(idx - 1, n{c}) + 1")
    w(f"            j = div(idx - 1, n{c}) + 1")
    w(f"            q = o{c} + j * ld{c} + i + 1")
    w(f"            pf = o{l} + (2 * j) * ld{l} + 2 * i + 1")
    w(f"            f[q] = 0.0625 * (r[pf - ld{l} - 1] + r[pf - ld{l} + 1] + r[pf + ld{l} - 1] + r[pf + ld{l} + 1]) + 0.125 * (r[pf - 1] + r[pf + 1] + r[pf - ld{l}] + r[pf + ld{l}]) + 0.25 * r[pf]")
    w("        end")
w(f"        # ---- coarsest grid ({NLEV}): relaxation from a zero guess instead of a direct solve")
grid_loop(NLEV, ["u[p] = 0.0"], f"zero initial guess, grid {NLEV}", "        ")
smooth_pairs(NLEV, "ncs", "        ")
w("        # ---- up leg: prolong the correction, relax")
for l in range(NLEV - 1, 0, -1):
    c = l + 1
    w(f"        # grid {l}")
    w(f"        # bilinear prolongation of the correction of grid {c}, added to the iterate of grid {l}; written to t, which the next sweep reads")
    w(f"        for idx = 1:n{l} * n{l}")
    w(f"            i = mod(idx - 1, n{l}) + 1")
    w(f"            j = div(idx - 1, n{l}) + 1")
    w(f"            p = o{l} + j * ld{l} + i + 1")
    w("            # coarse neighbours below and above (equal for an even fine index, so the weights are 1/2 + 1/2); index 0 and n + 1 are the frame")
    w("            ic0 = div(i, 2)")
    w("            ic1 = div(i + 1, 2)")
    w("            jc0 = div(j, 2)")
    w("            jc1 = div(j + 1, 2)")
    w(f"            q00 = o{c} + jc0 * ld{c} + ic0 + 1")
    w(f"            q10 = o{c} + jc0 * ld{c} + ic1 + 1")
    w(f"            q01 = o{c} + jc1 * ld{c} + ic0 + 1")
    w(f"            q11 = o{c} + jc1 * ld{c} + ic1 + 1")
    w("            t[p] = u[p] + 0.25 * (u[q00] + u[q10] + u[q01] + u[q11])")
    w("        end")
    sweep(l, "t", "u", "        ")
    smooth_pairs(l, "npost", "        ")
w("    end")
w("    # ---- residual of the final iterate on grid 1 and its squared norm")
w("    nrm[1] = 0.0")
grid_loop(1, ["res = f[p] - (4.0 * u[p] - (" + stencil("u", 1) + ")) / hh1", "r[p] = res", "nrm[1] += res * res"], "residual and squared norm (an accumulation into a length-1 array)")
w("    return nothing")
w("end")
open(OUT, "w").write("\n".join(out) + "\n")
print("wrote", OUT, len(out), "lines")
