#!/usr/bin/env bash
# Local test (no GPU) of the free tracking of gpu/runner_body.jl (_track_free!, _track_peak) and of tools/patch_trackfree.py.
# Usage: bash test_track_free.sh GEN_ALL_DIR      (the all/ folder of generated scripts, configs A and C, with transformer_block, unet2, heat3d_step)
# 1. The runner logic, with a stand-in for the allocator, is fed the allocation and free events that tools/alloc_scan.py reads from the launcher of
#    transformer_block and unet2 (3 + 4 sizes). Its peak must equal the peak of the scan. The control (STADE_TRACK_FREE=2) must give the cumulative sum.
# 2. The patch tool must work for transformer_block, unet2 and mpnn_gather, and must refuse heat3d_step (no free in its launchers).
set -u
export PATH="/home/claude/julia-1.10.11/bin:$PATH"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; G="$1"; W="$(mktemp -d)"; bad=0
python3 - "$HERE" "$W" <<'PY'
import re, sys
here, w = sys.argv[1:3]
rb = open(here + "/../gpu/runner_body.jl").read()
a = rb.index("_TRK = Dict"); b = rb.index("const TRACK_FREE")
open(w + "/logic.jl", "w").write(rb[a:b])
PY
cat > "$W/head.jl" <<'J'
const ON_DEVICE = true
_sync() = nothing
module CUDA
unsafe_free!(x) = nothing
end
struct FakeArr; n::Int; end
Base.sizeof(a::FakeArr) = a.n
J
for case in "transformer_block tt=512 d=512 nh=8 dff=2048" "transformer_block tt=1024 d=1024 nh=16 dff=4096" "transformer_block tt=1024 d=2048 nh=32 dff=8192" \
            "unet2 q=64 c0=3 c=16 co=3" "unet2 q=32 c0=3 c=32 co=3" "unet2 q=16 c0=3 c=64 co=3" "unet2 q=8 c0=3 c=128 co=3"; do
  python3 "$HERE/alloc_scan.py" "$G/${case%% *}_A.jl" $case --events > "$W/ev.txt"
  for mode in 1 2; do
    python3 - "$W" "$mode" <<'PY'
import sys
w, mode = sys.argv[1:3]
ev = [l.split() for l in open(w + "/ev.txt")]
tot = ev[-1]; ev = ev[:-1]
body = ["_ALLOC = Ref(0)", "_alloc_bytes() = _ALLOC[]", "ENV[\"STADE_TRACK_FREE\"] = \"%s\"" % mode]
j = open(w + "/head.jl").read() + open(w + "/logic.jl").read() + "\n_alloc_bytes() = _ALLOC[]\n_ALLOC = Ref(0)\nENV[\"STADE_TRACK_FREE\"] = \"%s\"\n" % mode
j += "f() = begin\n"
for k, b in ev:
    j += ("  _ALLOC[] += %s\n" % b) if k == "a" else ("  _track_free!(FakeArr(%s))\n" % b)
j += "end\npk, nf = _track_peak(f)\nprintln(Int(round(pk * 1e6)), \" \", nf)\n"
open(w + "/t.jl", "w").write(j)
open(w + "/want.txt", "w").write(tot[3] if mode == "1" else tot[1])
PY
    got=$(julia --startup-file=no "$W/t.jl" 2>&1 | tail -1 | cut -d' ' -f1); want=$(cat "$W/want.txt")
    if [ "$got" = "$want" ]; then echo "ok      mode $mode ${case}  peak=$got"; else echo "FAIL    mode $mode ${case}  got $got want $want"; bad=1; fi
  done
done
for k in transformer_block unet2 mpnn_gather; do python3 "$HERE/patch_trackfree.py" "$G/${k}_A.jl" "$W/$k.jl" > /dev/null 2>&1 && echo "ok      patch $k" || { echo "FAIL    patch $k (must work)"; bad=1; }; done
python3 "$HERE/patch_trackfree.py" "$G/heat3d_step_A.jl" "$W/h.jl" > /dev/null 2>&1 && { echo "FAIL    heat3d_step (must be refused)"; bad=1; } || echo "refused heat3d_step"
[ $bad = 0 ] && echo "all checks passed" || { echo "SOME CHECKS FAILED"; exit 1; }
