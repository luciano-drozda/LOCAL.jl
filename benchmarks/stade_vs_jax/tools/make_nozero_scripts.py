"""Builds the scripts of the zeroing experiment for every kernel of a result file of the JAX memory runs.
Usage: python3 make_nozero_scripts.py GEN_ALL_DIR OUT_ALL_DIR JAX_RESULT.json [JAX_RESULT.json ...]
For each kernel, the names are the arrays that the JAX function never reads (`unread_names` of the memory runs, the output buffers and the intermediate
arrays of the STADE kernel). The script writes KERNEL_Z.jl (config C without the zeroing of these cotangents) and KERNEL_Y.jl (config A without it)
with tools/patch_nozero.py --partial, and prints one line for each. A kernel without such an array, or without a zeroing of them, gets no script.
The result of a patched script is checked in the job: the gradient of every array that is not named must keep its relative error."""
import json, os, subprocess, sys
here = os.path.dirname(os.path.abspath(__file__))
gen, out = sys.argv[1], sys.argv[2]
names = {}
for p in sys.argv[3:]:
    for r in json.load(open(p))["runs"]:
        x = r.get("result") or {}
        if r["fw"] == "jax" and x.get("unread_names") is not None:
            names[r["kernel"]] = sorted(set(names.get(r["kernel"], [])) | set(x["unread_names"]))
os.makedirs(out, exist_ok=True)
for k in sorted(names):
    if not names[k]:
        print(f"{k:18s} no unread array: no patch"); continue
    for cfg, new in (("C", "Z"), ("A", "Y")):
        r = subprocess.run([sys.executable, os.path.join(here, "patch_nozero.py"), "--partial", f"{gen}/{k}_{cfg}.jl", f"{out}/{k}_{new}.jl", *names[k]],
                           capture_output=True, text=True)
        print(f"{k:18s} {cfg}->{new}  {(r.stdout or r.stderr).strip()[:230]}")
