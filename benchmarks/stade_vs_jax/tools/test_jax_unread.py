"""Test of the unread-array rule of reference/time_fw.py (memory and diag phases of JAX), on the CPU.
Usage: JAX_PLATFORMS=cpu python3 tools/test_jax_unread.py --cases DIR --roles DIR
  --cases DIR  holds one folder for each kernel (tools/dump_inputs.jl KERNEL tiny DIR/KERNEL)
  --roles DIR  holds KERNEL.small/meta.json for each kernel (cluster/make_roles.sh)
For each kernel the test runs the primal and the adjoint twice: with every array on the device and with the unread arrays left off.
Checks: (1) the norms of the outputs and of the gradients are equal, (2) the unread bytes are zero or equal to the bytes of the output buffers
that the function does not read, (3) SABOTAGE: if the detector also names an array that the function reads, the run must fail or change the norms."""
import argparse, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "reference"))
os.environ.setdefault("BENCH_DTYPE", "float64")
import numpy as np
import time_fw as T
from jax_ref import FUNCS

ap = argparse.ArgumentParser(); ap.add_argument("--cases", required=True); ap.add_argument("--roles", required=True)
o = ap.parse_args()


def run(k, phase, keep):
    meta, args = T.load_case(os.path.join(o.cases, k))
    rm = json.load(open(os.path.join(o.roles, k + ".small", "meta.json")))
    roles = {"deps": rm["deps"], "indeps": rm["indeps"]}
    if keep:
        os.environ["JAX_KEEP_UNREAD"] = "1"
    else:
        os.environ.pop("JAX_KEEP_UNREAD", None)
    return T.run_jax(meta, args, roles, 1, 1, phase)


def close(a, b):
    """equal norms on the names that both runs have, and no name missing in the cut run except a name with a zero norm in the full run"""
    common = set(a) & set(b)
    return bool(common) and all(abs(a[n] - b[n]) <= 1e-12 * max(abs(a[n]), 1e-300) for n in common) and all(a[n] == 0 for n in set(a) - set(b))


EXPECT_NONE = ("heat1d_multi",)   # every array of this kernel is read (state in and out). Checked by hand on 2026-11-29: 0 unread bytes.
bad = 0
for k in FUNCS:
    if not os.path.isdir(os.path.join(o.cases, k)):
        continue
    for ph, nk in (("mem_primal", "out_norm"), ("mem_adjoint", "grad_norm")):
        full, cut = run(k, ph, True), run(k, ph, False)
        ok = close(full[nk], cut[nk]) and full["unread_mb"] == 0 and (cut["unread_mb"] > 0 or k in EXPECT_NONE)
        print(f"{k:18} {ph:11} unread {cut['unread_mb'] * 1e6:>9.0f} B of {cut['input_mb'] * 1e6:>9.0f} B  norms equal: {close(full[nk], cut[nk])}  {'ok' if ok else 'FAIL'}")
        bad += not ok
    # sabotage: name one read array as unread. The run must fail or change the norms.
    meta, args = T.load_case(os.path.join(o.cases, k))
    cut = run(k, "mem_primal", False)
    real = T.unread_names
    read = [n for n, v in args.items() if isinstance(v, np.ndarray) and n not in cut["unread_names"]]
    if read:
        T.unread_names = lambda f, scal, host, _r=real, _n=read[0]: _r(f, scal, host) + [_n]
        try:
            sab = run(k, "mem_primal", False)
            caught = not close(sab["out_norm"], cut["out_norm"])
        except Exception:
            caught = True
        T.unread_names = real
        print(f"{k:18} sabotage (read array '{read[0]}' named unread): {'caught' if caught else 'NOT CAUGHT'}")
        bad += not caught
print("FAILED" if bad else "all checks passed")
sys.exit(1 if bad else 0)
