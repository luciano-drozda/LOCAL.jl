#!/usr/bin/env python3
"""Checks that the multigrid kernel mg2d_poisson is a solver: the residual norm drops by a factor of 0.2 or better in every V-cycle.
The JAX function of reference/jax_ref.py is used. It agrees with the STADE kernel to 1e-14 (tools/dump_case.jl and reference/parity_jax.py, size small).
Usage: python3 tools/test_mg2d_convergence.py
Sabotage cases (each must make the check FAIL): prolongation with half weight, a restriction twice too large, 3 coarse sweeps instead of 16 on the 15 x 15 grid."""
import os, sys
os.environ["BENCH_DTYPE"] = "float64"
import numpy as np, jax.numpy as jnp
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "reference"))
import jax_ref as J

def inputs(nf, ncyc, ncs):
    nl = [nf]
    for _ in range(7): nl.append((nl[-1] - 1) // 2)
    S = sum((x + 2) ** 2 for x in nl); ld = nf + 2
    f = np.zeros(S); f[:ld * ld].reshape(ld, ld)[1:-1, 1:-1] = np.random.default_rng(0).standard_normal((nf, nf))
    return {"u": jnp.zeros(S), "f": jnp.asarray(f), "r": jnp.zeros(S), "t": jnp.zeros(S), "nrm": jnp.zeros(1), "nf": nf, "ncyc": ncyc, "npre": 1, "npost": 1, "ncs": ncs}

def factors(nf, ncs, ncyc=4):
    res = [float(J.mg2d_poisson(inputs(nf, c, ncs))["nrm"][0]) ** 0.5 for c in range(ncyc + 1)]
    return [res[i + 1] / res[i] for i in range(ncyc)]

def check(label, cases):
    worst = 0.0
    for nf, ncs in cases:
        fa = factors(nf, ncs); worst = max(worst, max(fa))
        print(f"  {label} nf={nf} ncs={ncs} factors", " ".join(f"{x:.3f}" for x in fa))
    return worst <= 0.2

cases = [(255, 16), (511, 16), (1023, 16)]
ok = check("main", cases)
print("main check", "ok" if ok else "FAILED")
sab = []
orig_prolong, orig_restrict = J._mg_prolong, J._mg_restrict
J._mg_prolong = lambda uc: 0.5 * orig_prolong(uc)
sab.append(("half prolongation", not check("sab1", cases[:1])))
J._mg_prolong = orig_prolong
J._mg_restrict = lambda rp: 2.0 * orig_restrict(rp)
sab.append(("restriction twice too large", not check("sab2", cases[:1])))
J._mg_restrict = orig_restrict
sab.append(("3 coarse sweeps on a 15 x 15 grid", not check("sab3", [(2047, 3)])))
for name, caught in sab: print("sabotage", name, "caught" if caught else "NOT CAUGHT")
sys.exit(0 if ok and all(c for _, c in sab) else 1)
