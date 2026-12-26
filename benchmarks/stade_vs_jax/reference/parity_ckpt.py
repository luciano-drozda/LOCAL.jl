"""Check C2 of PLAN_checkpoint_memory.md: the three JAX forms of burgers2d_multi (no jax.checkpoint, one level, two levels) give the same gradient.
   python parity_ckpt.py CASEDIR
CASEDIR is written by tools/dump_case.jl (it gives the inputs and the cotangent)."""
import os, sys
import numpy as np
import jax, jax.numpy as jnp
sys.path.insert(0, os.path.dirname(__file__))
from jax_ref import FUNCS
from parity_common import load, rel

meta, args, out, seed, grad = load(sys.argv[1])
f = FUNCS["burgers2d_multi"]
P = args["npairs"]


def gradient():
    def g(u, v):
        r = f({**args, "u": u, "v": v})
        return r["u"], r["v"]
    y, vjp = jax.vjp(g, jnp.asarray(args["u"]), jnp.asarray(args["v"]))
    return [np.asarray(x) for x in vjp((jnp.asarray(seed["u"]), jnp.asarray(seed["v"])))]


bad = 0
os.environ["JAX_CKPT"] = "none"
ref = gradient()
assert max(np.abs(x).max() for x in ref) > 0, "the reference gradient is zero"
# K = 1, a divisor of P, a length that leaves a remainder, and more than P
for mode, k in [("step", 1), ("nested", 1), ("nested", 4), ("nested", 5), ("nested", P), ("nested", P + 3)]:
    os.environ["JAX_CKPT"], os.environ["JAX_CKPT_K"] = mode, str(k)
    e = max(rel(x, y) for x, y in zip(gradient(), ref))
    ok = e <= 1e-12
    bad += not ok
    print(f"{'PASS' if ok else 'FAIL'} C2 {mode} K={k} P={P}: {e:.2e}")
sys.exit(1 if bad else 0)
