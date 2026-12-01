#!/usr/bin/env python3
"""Physics checks of the kernel euler3d_step (JAX twin of reference/jax_ref.py; it agrees with the STADE kernel to 1e-15, see tools/dump_case.jl and reference/parity_jax.py).
Checks (Float64):
  1. A uniform state with a constant velocity does not change.
  2. The sums of density, the three momenta and the energy over the periodic grid do not change (relative change below 1e-13).
  3. The step commutes with a permutation of the axes: swap the x and z axes of the arrays and the fields mx and mz, and the result is the swapped result.
Sabotage cases (each must make a check FAIL): pressure without the mz term, a wrong tangent momentum in the x flux, a flux difference with the wrong sign.
Usage: python3 tools/test_euler3d.py"""
import os, sys
import numpy as np
import jax; jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "reference"))
import jax_ref as J

N = 9
rng = np.random.default_rng(3)
def state():
    rho = rng.uniform(0.8, 1.2, N**3); u, v, w = (rng.uniform(-0.3, 0.3, N**3) for _ in range(3)); p = rng.uniform(0.8, 1.2, N**3)
    return dict(rho=rho, mx=rho * u, my=rho * v, mz=rho * w, ener=p / 0.4 + 0.5 * rho * (u**2 + v**2 + w**2), n=N)
NAMES = (("rho", "rhon"), ("mx", "mxn"), ("my", "myn"), ("mz", "mzn"), ("ener", "enern"))
def run(a, f=None): return {k: np.asarray(v) for k, v in (f or J.euler3d_step)(a).items()}

def checks(f=None):
    bad = []
    a = state(); r = run(a, f)
    # 1. uniform flow
    one = np.ones(N**3); b = dict(rho=one, mx=0.2 * one, my=-0.1 * one, mz=0.3 * one, ener=2.5 * one + 0.5 * (0.2**2 + 0.1**2 + 0.3**2), n=N)
    rb = run(b, f)
    e1 = max(np.abs(rb[nn] - b[k]).max() for k, nn in NAMES)
    if e1 > 1e-13: bad.append(f"uniform flow changes by {e1:.1e}")
    # 2. conservation
    e2 = max(abs(r[nn].sum() - a[k].sum()) / abs(a[k].sum()) for k, nn in NAMES)
    if e2 > 1e-13: bad.append(f"conservation error {e2:.1e}")
    # 3. axis permutation (x <-> z)
    sw = lambda x: np.swapaxes(x.reshape(N, N, N), 0, 2).reshape(-1)
    c = dict(rho=sw(a["rho"]), mx=sw(a["mz"]), my=sw(a["my"]), mz=sw(a["mx"]), ener=sw(a["ener"]), n=N)
    rc = run(c, f)
    e3 = max(np.abs(rc["rhon"] - sw(r["rhon"])).max(), np.abs(rc["mxn"] - sw(r["mzn"])).max(), np.abs(rc["myn"] - sw(r["myn"])).max(),
             np.abs(rc["mzn"] - sw(r["mxn"])).max(), np.abs(rc["enern"] - sw(r["enern"])).max())
    if e3 > 1e-13: bad.append(f"axis permutation differs by {e3:.1e}")
    return bad, (e1, e2, e3)

def with_patch(name):
    """Return a copy of the flux function with one deliberate error."""
    src = J._euler3_flux
    if name == "pressure without mz":
        def fl(UL, UR, axis):
            U2L = [UL[0], UL[1], UL[2], UL[3] * 0.0 + UL[3], UL[4] + 0.5 * UL[3] ** 2 / UL[0]]
            U2R = [UR[0], UR[1], UR[2], UR[3] * 0.0 + UR[3], UR[4] + 0.5 * UR[3] ** 2 / UR[0]]
            return src(U2L, U2R, axis)
    elif name == "wrong tangent momentum in the x flux":
        def fl(UL, UR, axis):
            G = src(UL, UR, axis)
            return [G[0], G[1], G[3], G[2], G[4]] if axis == 2 else G
    else:
        def fl(UL, UR, axis):
            G = src(UL, UR, axis)
            return [g * (-1.0 if (i == 4 and axis == 0) else 1.0) for i, g in enumerate(G)]
    def f(a):
        old = J._euler3_flux; J._euler3_flux = fl
        try: return J.euler3d_step(a)
        finally: J._euler3_flux = old
    return f

bad, e = checks()
print("main checks: uniform %.1e  conservation %.1e  axis permutation %.1e" % e, "-> " + ("PASS" if not bad else "FAIL " + "; ".join(bad)))
ok = not bad
for name in ("pressure without mz", "wrong tangent momentum in the x flux", "wrong sign of the z energy flux"):
    b2, _ = checks(with_patch(name))
    print(f"sabotage '{name}':", "caught (" + "; ".join(b2) + ")" if b2 else "NOT CAUGHT"); ok = ok and bool(b2)
sys.exit(0 if ok else 1)
