"""Merges two job results: every run of B replaces the runs of A with the same (framework, kernel, config, phase).
Usage: python3 merge_stade_runs.py A.json B.json OUT.json
Use it when a second job repeats some runs of a first job (STADE12B repeats five kernels of STADE12 after the fix of tools/patch_nozero.py)."""
import json, sys
a, b = (json.load(open(p)) for p in sys.argv[1:3])
key = lambda r: (r["fw"], r["kernel"], r["config"], r["phase"])
drop = {key(r) for r in b["runs"]}
m = dict(a); m["runs"] = [r for r in a["runs"] if key(r) not in drop] + b["runs"]; m["merged_from"] = sys.argv[1:3]
json.dump(m, open(sys.argv[3], "w"))
print(len(a["runs"]), "+", len(b["runs"]), "->", len(m["runs"]), "runs;", len(drop), "keys replaced")
