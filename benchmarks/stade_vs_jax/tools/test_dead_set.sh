#!/usr/bin/env bash
# Local test of _dead_set of gpu/runner_body.jl (the arrays that the generated adjoint launcher never mentions). No GPU, no CUDA.jl.
# Usage: bash test_dead_set.sh GEN_ALL_DIR [CONFIG]      (the all/ folder of gen_stade_scripts.sh; CONFIG default A)
# For each script it builds a small Julia file with the launcher, the initstacks function and _dead_set of the runner, and prints the dead set.
# 1. The sets must equal the set of a second, independent scan in Python (the regular expression of the launcher, a different code).
# 2. Sabotage: a comment in the launcher that names a dead array must remove it from the set. A test that cannot fail is not a test.
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; G="$1"; C="${2:-A}"; W="$(mktemp -d)"; bad=0
python3 - "$G" "$C" "$W" "$HERE" <<'PY'
import glob, json, os, re, sys
G, C, W, HERE = sys.argv[1:5]
rb = open(os.path.join(HERE, "..", "gpu", "runner_body.jl")).read()
ck = re.search(r"^_ckname\(f\).*$", rb, re.M).group(0)
ds = re.search(r"^function _dead_set\(host\).*?^end\n", rb, re.S | re.M).group(0)
out = {}
for f in sorted(glob.glob(f"{G}/*_{C}.jl")):
    name = os.path.basename(f)[: -len(f"_{C}.jl")]
    s = open(f).read()
    launcher = re.search(r"^function %s_b_cuda\(.*?^end\n" % name, s, re.S | re.M).group(0)
    init = re.search(r"^function initstacks_%s_b_cuda\(.*?^end\n" % name, s, re.S | re.M).group(0)
    sig = launcher[launcher.index("(") + 1: launcher.index(")")]
    args = [a.strip() for a in sig.split(",")]
    body = launcher[launcher.index("\n"):]
    py = [a for a in args if not re.search(r"\b%s\b" % re.escape(a), body)]
    # the host dict of the test: every argument is an array except the ones that the primal names as scalars (n, nn ...): a one-letter or size name
    arrs = [a for a in args if not a.startswith("__") and a not in ("n", "nn", "d", "h", "t", "m", "nl", "nodes", "ne")]
    for variant, text in (("plain", launcher), ("sabotage", launcher.replace("\n", "\n    # " + (py[0] if py else "x") + "\n", 1))):
        t = f'macro cuda(a...) nothing end\nconst NAME = "{name}"\nconst SUFFIX = "cuda"\n{ck}\n{init}\n{ds}\n{text}\n' + \
            "host = Dict{Symbol,Any}(" + ", ".join(f":{a} => zeros(2)" for a in arrs) + ")\nprintln(join(sort(string.(_dead_set(host))), \",\"))\n"
        open(f"{W}/{name}.{variant}.jl", "w").write(t)
    out[name] = sorted(a for a in py if a in arrs)
json.dump(out, open(f"{W}/python.json", "w"))
PY
for t in "$W"/*.plain.jl; do
  n=$(basename "$t" .plain.jl)
  got=$(STADE_SKIP_DEAD=1 julia --startup-file=no "$t" 2>&1 | tail -1)
  want=$(python3 -c "import json,sys; print(','.join(json.load(open('$W/python.json'))['$n']))")
  sab=$(STADE_SKIP_DEAD=1 julia --startup-file=no "$W/$n.sabotage.jl" 2>&1 | tail -1)
  if [ "$got" = "$want" ]; then s=ok; else s=DIFF; bad=1; fi
  if [ -n "$want" ] && [ "$sab" = "$got" ]; then s="$s SABOTAGE-NOT-SEEN"; bad=1; fi
  printf '%-18s %-5s dead = {%s}\n' "$n" "$s" "$got"
done
[ $bad = 0 ] && echo "all checks passed" || { echo "SOME CHECKS FAILED"; exit 1; }
