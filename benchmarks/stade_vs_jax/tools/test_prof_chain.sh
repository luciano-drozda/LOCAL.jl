#!/usr/bin/env bash
# Local test of the profile chain on the CPU (phases prof_primal, prof_adjoint, ncu_adjoint). No GPU, no cluster, fake nsys and ncu.
# Usage: STADE_SRC=/path/to/src/STADE.jl bash test_prof_chain.sh WORKDIR [KERNEL]     (default kernel: heat3d_multi)
# It builds a job from a plan file (one STADE config and one JAX case), runs the driver of the payload, and checks the result:
# every run exits 0, the nsys runs give a kernel table and an API table, the ncu run gives a counter table, the program result is inside,
# and the fallback works (a capture range with no kernel makes prof_cmd.sh run again without it).
set -eu
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; PKG="$(cd "$HERE/.." && pwd)"
: "${STADE_SRC:?set STADE_SRC}"
W="$(mkdir -p "$1" && cd "$1" && pwd)"; K="${2:-heat3d_multi}"
mkdir -p "$W/bin" "$W/home"; cp "$HERE/fake_nvidia_smi" "$W/bin/nvidia-smi"; cp "$HERE/fake_prof/nsys" "$HERE/fake_prof/ncu" "$W/bin/"
export PATH="$W/bin:$PATH"
MAX_SIZES=1 bash "$PKG/cluster/gen_stade_scripts.sh" "$W/gen" "$K"
bash "$PKG/cluster/make_roles.sh" "$W/gen" "$K"
mkdir -p "$W/standin/all"
for f in "$W"/gen/all/*.jl; do python3 "$HERE/cpu_standin.py" "$f" "$W/standin/all/$(basename "$f")"; done
[ -x "$W/home/stade_fw_venv/bin/python" ] || python3 -m venv --system-site-packages "$W/home/stade_fw_venv"
SZ=$(python3 -c "import sys; sys.path.insert(0,'$PKG/gpu'); from specs import SZ; print(SZ['$K'][0])")
printf 'stade\tC\t%s\t%s\tprof_primal,prof_adjoint,prof_primal_nr,prof_adjoint_nr,ncu_adjoint,ncu_adjoint@cuda_kernel_@9,ncu_adjoint@cuda_kernel_@10\njax\tJ\t%s\t%s\tprof_primal,prof_adjoint\n' "$K" "$SZ" "$K" "$SZ" > "$W/plan.tsv"
run_job() {   # name, environment assignments...
  local n=$1; shift
  python3 "$PKG/cluster/build_job.py" "$W/$n" --stade-dir "${SD:-$W/standin}" --roles "$W/gen" --plan-file "$W/plan.tsv" > "$W/$n.build.log" 2>&1
  python3 -c "import json,sys; open(sys.argv[2],'w').write(json.load(open(sys.argv[1]))['input']['_script'])" "$W/$n/job.json" "$W/$n/driver.jl"
  (cd /tmp && env WORK="$W/home" GPU_WAIT_S=5 FAKE_USED=0 "$@" julia --startup-file=no "$W/$n/driver.jl" > "$W/$n/result.json" 2> "$W/$n/driver.err")
}
check() {   # name, expected capture of the nsys runs
python3 - "$W/$1/result.json" "$2" <<'PY'
import json, sys
d = json.loads(open(sys.argv[1]).read().strip().splitlines()[-1]); want = sys.argv[2]; bad = 0
for r in d["runs"]:
    x = r["result"] or {}
    prog = x.get("prog") or {}
    ok = r["exit"] == 0 and prog.get("phase") and x.get("kern_csv" if not r["phase"].startswith("ncu_adjoint") else "ncu_csv")
    if not r["phase"].startswith("ncu_adjoint"): ok = ok and x.get("api_csv") and x.get("capture") == want
    calls = [q for q in (prog.get("results") or [prog]) if q.get("prof_calls_s")]
    calls = calls[0]["prof_calls_s"] if calls else []
    ok = ok and len(calls) == 3
    # the resets inside the profiler range: 3 for prof_*, 0 for prof_*_nr (STADE only)
    pr = [q for q in (prog.get("results") or [prog]) if "prof_resets" in q]
    if r["fw"] == "stade" and r["phase"].startswith("prof_"): ok = ok and bool(pr) and pr[0]["prof_resets"] == (0 if r["phase"].endswith("_nr") else 3)
    print(("ok  " if ok else "BAD ") + f"{r['fw']:5s} {r['phase']:13s} exit={r['exit']} mode={x.get('mode')} capture={x.get('capture')} prog.phase={prog.get('phase')} calls={calls}")
    bad += not ok
sys.exit(1 if bad else 0)
PY
}
echo "== main job"; rm -f "$W/ncu_args.txt"; run_job main FAKE_NCU_ARGS="$W/ncu_args.txt"; check main range
# variant 9 must run ncu with application replay and the metric list, and without sections; the plain phase must keep kernel replay
python3 - "$W/ncu_args.txt" <<'PY'
import sys
L = open(sys.argv[1]).read().splitlines()
v9 = [l for l in L if "--replay-mode application" in l]; v1 = [l for l in L if "--replay-mode kernel" in l]
m9 = [l for l in v9 if "--metrics" in l]; s10 = [l for l in v9 if "--section LaunchStats --section Occupancy" in l]
ok = len(L) == 3 and len(v9) == 2 and len(v1) == 1 and len(m9) == 1 and len(s10) == 1 and "--metrics gpu__time_duration.sum,dram__bytes_read.sum" in m9[0] and "launch__grid_size" in m9[0] and "--section" not in m9[0] and "--kernel-name regex:cuda_kernel_ " in m9[0] and "--metrics" not in s10[0]
print(("ok  " if ok else "BAD ") + "ncu variants: %d calls, application %d (metrics %d, sections %d), kernel %d" % (len(L), len(v9), len(m9), len(s10), len(v1)))
sys.exit(0 if ok else 1)
PY
python3 - "$W/main/result.json" "$PKG" <<'PY'
# the parsers of the report: a long kernel name (with commas) must not hide the next row, and the compact ncu table must give the sums
import json, sys
sys.path.insert(0, sys.argv[2] + "/cluster"); import prof_report as P
d = json.loads(open(sys.argv[1]).read().strip().splitlines()[-1]); bad = 0
for r in d["runs"]:
    x = r["result"] or {}
    if r["phase"] == "ncu_adjoint":
        agg, n = P.ncu_summary(x); a = list(agg.values())[0] if agg else None
        ok = a is not None and n == 2 and a["n"] == 2 and abs(P.col(a, "gpu__time_duration") - 4.05e6) < 1 and P.col(a, "smsp__inst_executed_op_global_red") == 1000005 and abs(P.col(a, "dram__bytes_read") - 1.25e7) < 1
        print(("ok  " if ok else "BAD ") + "ncu table", n, None if a is None else a["v"])
    elif x.get("kern_csv"):
        K = P.kern_rows(x["kern_csv"]); ok = len(K) == 3 and K[1]["name"].startswith("long_kernel_name_") and len(K[1]["name"]) <= 160 and K[2]["name"].startswith("gpu_fill")
        print(("ok  " if ok else "BAD ") + f"kernel table {r['fw']} {r['phase']}: {len(K)} rows") if r["fw"] == "stade" and r["phase"] == "prof_primal" else None
    else: ok = True
    bad += not ok
sys.exit(1 if bad else 0)
PY
echo "== fallback job (the capture range gives no kernel)"; run_job fb FAKE_NSYS_NO_RANGE=1; check fb none || true
python3 - "$W/fb/result.json" <<'PY'
import json, sys
d = json.loads(open(sys.argv[1]).read().strip().splitlines()[-1])
n = [r for r in d["runs"] if r["phase"].startswith("prof_") and (r["result"] or {}).get("capture") == "none" and (r["result"] or {}).get("kern_csv")]
print("fallback runs with a kernel table:", len(n)); sys.exit(0 if len(n) == 6 else 1)
PY
echo "== sabotage: the phases *_nr reset the inputs inside the range (the check must FAIL)"
mkdir -p "$W/sabnr/all"
for f in "$W"/standin/all/*.jl; do python3 - "$f" "$W/sabnr/all/$(basename "$f")" <<'PY'
import sys
s = open(sys.argv[1]).read(); a = 'NORESET = endswith(PHASE, "_nr")'
assert s.count(a) == 1; open(sys.argv[2], "w").write(s.replace(a, "NORESET = false"))
PY
done
SD="$W/sabnr" run_job sabnr; if check sabnr range > "$W/sabnr.out" 2>&1; then echo "BAD the sabotage was not caught"; exit 1; else echo "ok  sabotage caught"; fi
