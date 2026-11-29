#!/usr/bin/env bash
# Local test of tools/patch_nozero.py, no GPU. Usage: bash test_patch_nozero.sh GEN_ALL_DIR   (the all/ folder of gen_stade_scripts.sh, configs A and C)
# 1. Four patches must work. 2. Three patches must be refused: an array that no kernel zeroes, a set that is smaller than what one kernel zeroes,
#    and a name that is not an output buffer of the script. A guard that never failed is not a guard.
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; G="$1"; W="$(mktemp -d)"; P="$HERE/patch_nozero.py"; bad=0
ok()   { python3 "$P" "$G/$1.jl" "$W/$1.jl" "${@:2}" > /dev/null 2>&1 && echo "ok     $1 $*" || { echo "FAIL   $1 ${*:2} (must work)"; bad=1; }; }
no()   { python3 "$P" "$G/$1.jl" "$W/x.jl" "${@:2}" > /dev/null 2>&1 && { echo "FAIL   $1 ${*:2} (must be refused)"; bad=1; } || echo "refused $1 ${*:2}"; }
ok heat3d_step_A un; ok heat3d_step_C un; ok burgers2d_step_A un vn; ok burgers2d_step_C un vn
no heat3d_step_A u; no burgers2d_step_A un; no heat3d_step_A nosuchname
[ $bad = 0 ] && echo "all checks passed" || { echo "SOME CHECKS FAILED"; exit 1; }
