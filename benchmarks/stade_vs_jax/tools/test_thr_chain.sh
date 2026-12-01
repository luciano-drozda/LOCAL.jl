#!/usr/bin/env bash
# Local test of the throughput phases (thr_primal, thr_adjoint) on the CPU. No GPU, no cluster.
# Usage: STADE_SRC=/path/to/src/STADE.jl bash test_thr_chain.sh WORKDIR [KERNEL]     (default kernel: heat3d_multi)
# It builds a job from a plan file (one STADE config and one JAX case), runs the driver of the payload, and checks the result of every run:
# exit code 0, the phase name, 7 repetitions, 30 calls per repetition, a median above 0, and the time of one call equal (factor below 3) to the one of a job with 3 calls per repetition.
# Sabotage 1: the repetition time is not divided by the number of calls. The check must FAIL (the median becomes 30 times larger).
# Sabotage 2: a JAX plan line with a STADE-only size name is not needed; instead the runner is swapped back to the old one (no thr phases): build_job.py must refuse.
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
printf 'stade\tC\t%s\t%s\tthr_primal,thr_adjoint\njax\tJ\t%s\t%s\tthr_primal,thr_adjoint\n' "$K" "$SZ" "$K" "$SZ" > "$W/plan.tsv"
run_job() {   # name, stand-in folder, [calls per repetition]
  local n=$1; local nc=${3:-30}
  python3 "$PKG/cluster/build_job.py" "$W/$n" --stade-dir "$2" --roles "$W/gen" --plan-file "$W/plan.tsv" > "$W/$n.build.log" 2>&1
  python3 -c "import json,sys; open(sys.argv[2],'w').write(json.load(open(sys.argv[1]))['input']['_script'])" "$W/$n/job.json" "$W/$n/driver.jl"
  (cd /tmp && env WORK="$W/home" GPU_WAIT_S=5 FAKE_USED=0 STADE_THR_NCALLS=$nc julia --startup-file=no "$W/$n/driver.jl" > "$W/$n/result.json" 2> "$W/$n/driver.err")
}
check() {   # name [reference result with 3 calls per repetition]
python3 - "$W/$1/result.json" ${2:+"$W/$2/result.json"} <<'PY'
import json, sys
d = json.loads(open(sys.argv[1]).read().strip().splitlines()[-1]); bad = 0; n = 0
for r in d["runs"]:
    x = r["result"] or {}
    q = [t for t in (x.get("results") or [x]) if t.get("throughput")]
    t = q[0] if q else {}
    th = t.get("throughput") or {}
    ok = r["exit"] == 0 and x.get("phase") == r["phase"] and th.get("n") == 7 and t.get("calls_per_repetition") == 30 and (th.get("median") or 0) > 0
    # STADE: the second argument is a reference file made with 3 calls per repetition. The time of one call must be about the same (a factor below 3).
    if r["fw"] == "stade" and ok and len(sys.argv) > 2:
        ref = json.loads(open(sys.argv[2]).read().strip().splitlines()[-1]); rq = [u for u in ref["runs"] if u["fw"] == "stade" and u["phase"] == r["phase"]][0]["result"]
        rt = [v for v in (rq.get("results") or [rq]) if v.get("throughput")][0]
        ok = rt.get("calls_per_repetition") == 3 and 1 / 3 < th["median"] / rt["throughput"]["median"] < 3
    print(("ok  " if ok else "BAD ") + f"{r['fw']:5s} {r['phase']:11s} exit={r['exit']} median={th.get('median')} n={th.get('n')} calls={t.get('calls_per_repetition')}")
    bad += not ok; n += 1
sys.exit(1 if bad or n != 4 else 0)
PY
}
echo "== reference job (3 calls per repetition)"; run_job ref3 "$W/standin" 3
echo "== main job"; run_job main "$W/standin"; check main ref3
echo "== sabotage 1: no division by the number of calls (the check must FAIL)"
mkdir -p "$W/sab1/all"
for f in "$W"/standin/all/*.jl; do python3 - "$f" "$W/sab1/all/$(basename "$f")" <<'PY'
import sys
s = open(sys.argv[1]).read(); a = "(time_ns() - t0) * 1e-9 / THR_NCALLS)"
assert s.count(a) == 1; open(sys.argv[2], "w").write(s.replace(a, "(time_ns() - t0) * 1e-9)"))
PY
done
run_job sab1 "$W/sab1"; if check sab1 ref3 > "$W/sab1.out" 2>&1; then echo "BAD sabotage 1 was not caught"; cat "$W/sab1.out"; exit 1; else echo "ok  sabotage 1 caught"; fi
echo "== sabotage 2: a script with the old runner must be refused by build_job.py"
mkdir -p "$W/sab2/all"
for f in "$W"/standin/all/*.jl; do python3 - "$f" "$W/sab2/all/$(basename "$f")" <<'PY'
import sys
s = open(sys.argv[1]).read(); open(sys.argv[2], "w").write(s.replace("thr_adjoint", "thx_adjoint"))
PY
done
if python3 "$PKG/cluster/build_job.py" "$W/sab2" --stade-dir "$W/sab2" --roles "$W/gen" --plan-file "$W/plan.tsv" > "$W/sab2.log" 2>&1; then echo "BAD sabotage 2 was not refused"; exit 1; else grep -q "throughput phases" "$W/sab2.log" && echo "ok  sabotage 2 refused" || { echo "BAD refused for another reason"; cat "$W/sab2.log"; exit 1; }; fi
