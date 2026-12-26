#!/usr/bin/env bash
# Checks C1 to C4 and C9 of PLAN_checkpoint_memory.md on the CPU. It needs Julia and Python with JAX.
# Usage: STADE_SRC=/path/to/src/STADE.jl bash test_checkpoint_gates.sh [WORKDIR]
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
W="${1:-$(mktemp -d)}"; mkdir -p "$W"; export CK_WORK="$W/generated"; mkdir -p "$CK_WORK"
fail=0
julia --startup-file=no "$HERE/test_checkpoint_bits.jl" 2>/dev/null || fail=1
julia --startup-file=no "$HERE/test_checkpoint_split.jl" 2>/dev/null || fail=1
for sz in small gate; do
  julia --startup-file=no "$HERE/dump_case.jl" burgers2d_multi $sz "$W/$sz" > "$W/$sz.log" 2>&1 || { echo "FAIL dump $sz (see $W/$sz.log)"; exit 1; }
  julia --startup-file=no "$HERE/dump_case.jl" burgers2d_multi_inline $sz "$W/inline_$sz" > "$W/inline_$sz.log" 2>&1 || { echo "FAIL dump inline $sz (see $W/inline_$sz.log)"; exit 1; }
done
echo -n "C3 inline form: "; python3 "$HERE/../reference/parity_jax.py" "$W/inline_gate" || fail=1
python3 "$HERE/../reference/parity_ckpt.py" "$W/gate" || fail=1
for mode in none step nested; do
  for sz in small gate; do
    echo -n "C3 $mode: "; JAX_CKPT=$mode JAX_CKPT_K=5 python3 "$HERE/../reference/parity_jax.py" "$W/$sz" || fail=1
  done
done
# C4 (sabotage): one constant of the JAX step changed, so C3 must fail
mkdir -p "$W/sab"; cp "$HERE"/../reference/*.py "$W/sab/"
sed -i 's/+ 0\.05 \* (fw + fe + fs + fn - 4\.0 \* f)/+ 0.051 * (fw + fe + fs + fn - 4.0 * f)/' "$W/sab/jax_ref.py"
if cmp -s "$HERE/../reference/jax_ref.py" "$W/sab/jax_ref.py"; then echo "FAIL C4: the sabotage did not change jax_ref.py"; fail=1
elif python3 "$W/sab/parity_jax.py" "$W/gate" > "$W/sab.log" 2>&1; then echo "FAIL C4: a changed constant is not seen"; fail=1
else grep -q '^FAIL' "$W/sab.log" && echo "PASS C4: a changed constant fails the comparison" || { echo "FAIL C4: the sabotaged run stopped for another reason"; cat "$W/sab.log"; fail=1; }
fi
[ $fail = 0 ] && echo "all checks C1-C4 and C9 passed" || echo "a check FAILED"
exit $fail
