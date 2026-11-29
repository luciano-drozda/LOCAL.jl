#!/usr/bin/env bash
# Local test of tools/patch_nozero.py, no GPU. Usage: bash test_patch_nozero.sh GEN_ALL_DIR   (the all/ folder of gen_stade_scripts.sh, configs A and C)
# 1. Six patches must work (euler2d_step and swe2d_step: the zero stores sit in a kernel that also does atomic adds, so the kernel must stay). 2. Three patches must be refused: an array that no kernel zeroes, a set that is smaller than what one kernel zeroes,
#    and a name that is not an output buffer of the script. A guard that never failed is not a guard.
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; G="$1"; W="$(mktemp -d)"; P="$HERE/patch_nozero.py"; bad=0
ok()   { python3 "$P" "$G/$1.jl" "$W/$1.jl" "${@:2}" > /dev/null 2>&1 && echo "ok     $1 $*" || { echo "FAIL   $1 ${*:2} (must work)"; bad=1; }; }
no()   { python3 "$P" "$G/$1.jl" "$W/x.jl" "${@:2}" > /dev/null 2>&1 && { echo "FAIL   $1 ${*:2} (must be refused)"; bad=1; } || echo "refused $1 ${*:2}"; }
ok heat3d_step_A un; ok heat3d_step_C un; ok burgers2d_step_A un vn; ok burgers2d_step_C un vn
ok euler2d_step_A enern mxn myn rhon; ok swe2d_step_A hn hun hvn
# in euler2d_step and swe2d_step config A the zero stores share a kernel with atomic adds to the gradient. The kernel must keep its launch
# (job STADE12: a tool that counted only plain stores removed the launch and the gradient was 0).
for k in euler2d_step swe2d_step; do
  a=$(grep -c '@cuda' "$G/${k}_A.jl"); b=$(grep -c '@cuda' "$W/${k}_A.jl")
  [ "$a" = "$b" ] && echo "launches kept ${k}_A ($a)" || { echo "FAIL   ${k}_A launches $a -> $b"; bad=1; }
done
no heat3d_step_A u; no burgers2d_step_A un; no heat3d_step_A nosuchname
[ $bad = 0 ] && echo "all checks passed" || { echo "SOME CHECKS FAILED"; exit 1; }
