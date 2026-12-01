#!/usr/bin/env python3
"""Writes kernels/solvers/euler3d_step.jl: one finite-volume step of the 3D compressible Euler equations in the STADE kernel style (skill-stade).

Usage: python3 tools/gen_euler3d_kernel.py [OUT.jl]      (default: kernels/solvers/euler3d_step.jl)

It is the 3D version of euler2d_step: MUSCL reconstruction with the minmod limiter, Rusanov flux, forward Euler, periodic grid, gather form.
Each cell reads a 13-cell cross (two cells each way along every axis), rebuilds the limited slopes of the cells it needs, computes the six face fluxes
and writes only itself. The generator only expands the repeated text. The kernel file is the STADE input.
"""
import os, sys

H = os.path.dirname(os.path.abspath(__file__))
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(H, "..", "kernels", "solvers", "euler3d_step.jl")
F = ["r", "mx", "my", "mz", "E"]                        # conserved fields: density, three momenta, total energy
ARR = {"r": "rho", "mx": "mx", "my": "my", "mz": "mz", "E": "ener"}
NEW = {"r": "rhon", "mx": "mxn", "my": "myn", "mz": "mzn", "E": "enern"}
AX = {"x": "mx", "y": "my", "z": "mz"}                  # momentum field along each axis
out = []
def w(s=""): out.append(s)
I = "        "

w("# euler3d_step(rho, mx, my, mz, ener, rhon, mxn, myn, mzn, enern, n)")
w("#")
w("# One finite-volume step of the 3D compressible Euler equations (ideal gas, gamma = 1.4) on an")
w("# n x n x n periodic grid: MUSCL reconstruction of the conserved variables with the minmod limiter,")
w("# Rusanov flux, forward Euler in time. dt/dx = 0.08 is a literal.")
w("# Written for GPU use, in gather form: each cell reads a 13-cell cross (two cells each way along every axis),")
w("# rebuilds the limited slopes of its own and its six neighbors' cells, computes the six face fluxes")
w("# and writes only itself. Slopes and face fluxes are recomputed per cell, which trades arithmetic for the")
w("# absence of scatter-accumulate writes in the primal. The limiter is written with sign/min/abs, so the loop has no branch.")
w("# The text is written by tools/gen_euler3d_kernel.py.")
w("#")
w("# rho: density, length n^3, x index fastest, values above 0.5")
w("# mx: x momentum, length n^3")
w("# my: y momentum, length n^3")
w("# mz: z momentum, length n^3")
w("# ener: total energy, length n^3, with pressure above 0.3")
w("# rhon: density at the new time level, length n^3, filled in place")
w("# mxn: x momentum at the new time level, length n^3, filled in place")
w("# myn: y momentum at the new time level, length n^3, filled in place")
w("# mzn: z momentum at the new time level, length n^3, filled in place")
w("# enern: total energy at the new time level, length n^3, filled in place")
w("# n: number of cells per direction")
w("function euler3d_step(rho, mx, my, mz, ener, rhon, mxn, myn, mzn, enern, n)")
w("    nn = n * n")
w("    # one loop over all cells; i, j, k recovered with div/mod")
w("    for idx = 1:n * nn")
w(I + "i = mod(idx - 1, n) + 1")
w(I + "j = mod(div(idx - 1, n), n) + 1")
w(I + "k = div(idx - 1, nn) + 1")
w(I + "# two cells each way along every axis, periodic")
for v, (m1, m2, p1, p2) in (("i", ("iw", "iww", "ie", "iee")), ("j", ("js", "jss", "jn", "jnn")), ("k", ("ks", "kss", "kn", "knn"))):
    w(I + f"{m1} = mod({v} - 2, n) + 1")
    w(I + f"{m2} = mod({v} - 3, n) + 1")
    w(I + f"{p1} = mod({v}, n) + 1")
    w(I + f"{p2} = mod({v} + 1, n) + 1")
w(I + "bj = (j - 1) * n")
w(I + "bk = (k - 1) * nn")
w(I + "bkj = bk + bj")
w(I + "# linear indices of the 12 neighbors")
suf = {"x": ("ww", "w", "e", "ee"), "y": ("ss", "s", "n", "nn"), "z": ("ll", "l", "h", "hh")}
idxexpr = {
    "x": {"ww": "bkj + iww", "w": "bkj + iw", "e": "bkj + ie", "ee": "bkj + iee"},
    "y": {"ss": "bk + (jss - 1) * n + i", "s": "bk + (js - 1) * n + i", "n": "bk + (jn - 1) * n + i", "nn": "bk + (jnn - 1) * n + i"},
    "z": {"ll": "(kss - 1) * nn + bj + i", "l": "(ks - 1) * nn + bj + i", "h": "(kn - 1) * nn + bj + i", "hh": "(knn - 1) * nn + bj + i"},
}
for ax in "xyz":
    for s in suf[ax]:
        w(I + f"p{s} = {idxexpr[ax][s]}")
w(I + "# the 13 cells of the cross")
allcells = ["c"] + [s for ax in "xyz" for s in suf[ax]]
for c in allcells:
    for q in F:
        ref = "idx" if c == "c" else f"p{c}"
        w(I + f"{q}_{c} = {ARR[q]}[{ref}]")

# slopes along each axis for the cells (m1, c, p1)
SL = {}   # (axis, 'm'|'c'|'p', field) -> variable
for ax in "xyz":
    ww_, w_, e_, ee_ = suf[ax]
    seq = [ww_, w_, "c", e_, ee_]
    w(I + f"# limited slopes along {ax}: cells {w_}, c, {e_}")
    for q in F:
        for t in range(4):
            w(I + f"d{ax}{t+1}_{q} = {q}_{seq[t+1]} - {q}_{seq[t]}")
        for lab, a, b in (("m", 1, 2), ("c", 2, 3), ("p", 3, 4)):
            nm = f"s{ax}{lab}_{q}"
            w(I + f"{nm} = 0.5 * (sign(d{ax}{a}_{q}) + sign(d{ax}{b}_{q})) * min(abs(d{ax}{a}_{q}), abs(d{ax}{b}_{q}))")
            SL[(ax, lab, q)] = nm

G = {}   # (face, component) -> variable name; components: 0 mass, 1 mx, 2 my, 3 mz, 4 energy
def face(ax, side):
    """Face between cells (a, b) along ax: side 'lo' = (m1, c), 'hi' = (c, p1)."""
    ww_, w_, e_, ee_ = suf[ax]
    if side == "lo": a, b, sa, sb = w_, "c", "m", "c"
    else: a, b, sa, sb = "c", e_, "c", "p"
    fn = f"f{ax}{side}"
    w(I + f"# face {fn}: reconstructed left and right states, then the Rusanov flux along {ax}")
    for q in F:
        w(I + f"{fn}_{q}L = {q}_{a} + 0.5 * {SL[(ax, sa, q)]}")
    for q in F:
        w(I + f"{fn}_{q}R = {q}_{b} - 0.5 * {SL[(ax, sb, q)]}")
    mn = AX[ax]  # normal momentum field name, e.g. mx
    tang = [m for m in ("mx", "my", "mz") if m != mn]
    for s in "LR":
        w(I + f"{fn}_u{s} = {fn}_{mn}{s} / {fn}_r{s}")
        w(I + f"{fn}_p{s} = 0.4 * ({fn}_E{s} - 0.5 * ({fn}_mx{s} * {fn}_mx{s} + {fn}_my{s} * {fn}_my{s} + {fn}_mz{s} * {fn}_mz{s}) / {fn}_r{s})")
        w(I + f"{fn}_c{s} = sqrt(1.4 * {fn}_p{s} / {fn}_r{s})")
        w(I + f"{fn}_Fn{s} = {fn}_{mn}{s} * {fn}_u{s} + {fn}_p{s}")
        w(I + f"{fn}_Ft1{s} = {fn}_{tang[0]}{s} * {fn}_u{s}")
        w(I + f"{fn}_Ft2{s} = {fn}_{tang[1]}{s} * {fn}_u{s}")
        w(I + f"{fn}_FE{s} = ({fn}_E{s} + {fn}_p{s}) * {fn}_u{s}")
    w(I + f"{fn}_a = max(abs({fn}_uL) + {fn}_cL, abs({fn}_uR) + {fn}_cR)")
    w(I + f"{fn}_G0 = 0.5 * ({fn}_{mn}L + {fn}_{mn}R) - 0.5 * {fn}_a * ({fn}_rR - {fn}_rL)")
    comp = {mn: ("Fn", mn), tang[0]: ("Ft1", tang[0]), tang[1]: ("Ft2", tang[1])}
    for m in ("mx", "my", "mz"):
        fk, mf = comp[m]
        w(I + f"{fn}_G{m} = 0.5 * ({fn}_{fk}L + {fn}_{fk}R) - 0.5 * {fn}_a * ({fn}_{mf}R - {fn}_{mf}L)")
    w(I + f"{fn}_GE = 0.5 * ({fn}_FEL + {fn}_FER) - 0.5 * {fn}_a * ({fn}_ER - {fn}_EL)")
    return fn

faces = {}
for ax in "xyz":
    for side in ("lo", "hi"):
        faces[(ax, side)] = face(ax, side)

w(I + "# update: minus the net flux through the six faces")
comp_name = {"r": "G0", "mx": "Gmx", "my": "Gmy", "mz": "Gmz", "E": "GE"}
for q in F:
    terms = " + ".join(f"{faces[(ax, 'hi')]}_{comp_name[q]} - {faces[(ax, 'lo')]}_{comp_name[q]}" for ax in "xyz")
    w(I + f"{NEW[q]}[idx] = {q}_c - 0.08 * ({terms})")
w("    end")
w("    return nothing")
w("end")
open(OUT, "w").write("\n".join(out) + "\n")
print("wrote", OUT, len(out), "lines")
