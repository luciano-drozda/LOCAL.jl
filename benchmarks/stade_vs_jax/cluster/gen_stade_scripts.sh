#!/usr/bin/env bash
# Generates the STADE runner scripts: one script for each kernel and each config, in OUTDIR/all/KERNEL_C.jl and KERNEL_A.jl.
# Config C = defaults. Config A = primal_outputs = false and fresh_gradient = true (the best opt-in setting).
# Ablation configs: P = primal_outputs = false alone, G = fresh_gradient = true alone, F = warp_runs = false alone (STADE v0.6.39 and later).
# Tile configs (tile benchmarks): L = STADE_TILE_LAYOUT=0, R = STADE_TILE_PREFETCH=0, H = STADE_TILE_TK=8, D = STADE_TILE_TK=32.
# Batched cuBLAS configs: B = STADE_CUBLAS_BATCHED=1, N = B with keep-forward, Q = config M with STADE_CUBLAS_BATCHED=1.
# Convolution gather configs (STADE v0.6.65): V = config C with STADE_CONV_GATHER=1, W = config A with STADE_CONV_GATHER=1.
# Keep-forward configs: K = STADE_KEEP_FORWARD=1 (the adjoint reuses the forward cuBLAS product), M = config A plus STADE_KEEP_FORWARD=1.
# Float32 configs (unet2 Float32 comparison): S = config C with STADE_PRECISION=Float32, T = config A with STADE_PRECISION=Float32.
# cuBLAS threshold config (Winograd test): U = config C with STADE_PRECISION=Float32 and STADE_CUBLAS=1 (every contraction goes to cuBLAS).
# Route gate configs (plan-contraction-gate.md, STADE v0.9.7): O = config C with STADE_TILE_GATE=1, E = config A with STADE_TILE_GATE=1.
# Private seed rule config (STADE v0.10.5): X = config C with STADE_PRIVATE_STRAIGHT=4 (the rule of v0.10.4: 4 block threads per element for a straight-line bias array; C has 2).
# Private block cap config (STADE v0.10.7): I = config C with STADE_PRIVATE_BLOCKS=0 (no cap: one tile for each block, the launch of v0.10.6; C caps the blocks of a private launch at 2560). J and Z cap them at 5120 and 1280.
# Float32 batched cuBLAS config (STADE v0.8.13 and later): Y = config Q with STADE_PRECISION=Float32 (the Float32 twin of Q).
# VERIFY_SIZES="a b" (environment): extra sizes, after tiny!, that the time phase checks against the CPU (for example check_c16_n32).
# CONFIGS="C A P G" (environment): the configs to generate. The default is "C A".
# Usage: STADE_SRC=/path/to/src/STADE.jl bash gen_stade_scripts.sh OUTDIR [KERNELS]
# The scripts name the sizes: the verify size tiny! and every benchmark size of gpu/specs.py. Julia only, no GPU.
# MAX_SIZES=N (environment): only the first N benchmark sizes of each kernel (a smoke job or a local test).
set -eu
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
: "${STADE_SRC:?set STADE_SRC to the path of src/STADE.jl}"
OUT="$1"; KERNELS="${2:-}"
mkdir -p "$OUT"
SPEC=$(python3 - "$HERE" "$KERNELS" <<'PY'
import sys; sys.path.insert(0, sys.argv[1] + "/../gpu")
from specs import SZ
import os
ks = sys.argv[2].split() or list(SZ)
n = int(os.environ.get("MAX_SIZES", "0")) or None
ex = [x + "!" for x in os.environ.get("VERIFY_SIZES", "").split()]
print(" ".join(f"{k}:cuda:1:" + "+".join(["tiny!"] + ex + [x for x in SZ[k][:n] if x + "!" not in ex]) for k in ks))
PY
)
CONFIGS="${CONFIGS:-C A}"
declare -A CENV=([C]="" [A]="STADE_PO=0 STADE_FRESHKW=1" [P]="STADE_PO=0" [G]="STADE_FRESHKW=1" [F]="STADE_WARPRUNS=0" [L]="STADE_TILE_LAYOUT=0" [R]="STADE_TILE_PREFETCH=0" [H]="STADE_TILE_TK=8" [D]="STADE_TILE_TK=32" [K]="STADE_KEEP_FORWARD=1" [M]="STADE_PO=0 STADE_FRESHKW=1 STADE_KEEP_FORWARD=1" [B]="STADE_CUBLAS_BATCHED=1" [N]="STADE_CUBLAS_BATCHED=1 STADE_KEEP_FORWARD=1" [Q]="STADE_PO=0 STADE_FRESHKW=1 STADE_CUBLAS_BATCHED=1 STADE_KEEP_FORWARD=1" [V]="STADE_CONV_GATHER=1" [W]="STADE_PO=0 STADE_FRESHKW=1 STADE_CONV_GATHER=1" [S]="STADE_PRECISION=Float32" [T]="STADE_PO=0 STADE_FRESHKW=1 STADE_PRECISION=Float32" [U]="STADE_PRECISION=Float32 STADE_CUBLAS=1" [Y]="STADE_PO=0 STADE_FRESHKW=1 STADE_KEEP_FORWARD=1 STADE_CUBLAS_BATCHED=1 STADE_PRECISION=Float32" [O]="STADE_TILE_GATE=1" [X]="STADE_PRIVATE_STRAIGHT=4" [I]="STADE_PRIVATE_BLOCKS=0" [J]="STADE_PRIVATE_BLOCKS=5120" [Z]="STADE_PRIVATE_BLOCKS=1280" [E]="STADE_PO=0 STADE_FRESHKW=1 STADE_TILE_GATE=1")
for v in $CONFIGS; do [ -n "${CENV[$v]+x}" ] || { echo "unknown config $v" >&2; exit 2; }; done
rm -rf "$OUT/all"; for v in A C P G F L R H D K M B N Q V W S T U Y O E X I J Z; do rm -rf "$OUT/$v"; done; mkdir -p "$OUT/all"
# the configs run side by side, the generator is single-threaded
for v in $CONFIGS; do
  (env ${CENV[$v]} julia --startup-file=no "$HERE/../gpu/make_scripts.jl" "$OUT/$v" "$SPEC" > "$OUT/gen$v.log" 2>&1) &
done
wait
for v in $CONFIGS; do
  for f in "$OUT/$v"/*.cuda.f1.jl; do
    k=$(basename "$f" .cuda.f1.jl); cp "$f" "$OUT/all/${k}_$v.jl"
  done
done
ls "$OUT/all" | wc -l | xargs echo "scripts:"
