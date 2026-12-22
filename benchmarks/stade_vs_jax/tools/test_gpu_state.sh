#!/usr/bin/env bash
# test_gpu_state.sh: test of cluster/gpu_state.sh with a fake nvidia-smi (change H7: every GPU of the node is checked).
# Usage: bash tools/test_gpu_state.sh [GPU_STATE_SCRIPT]
# The default script is cluster/gpu_state.sh. The test must FAIL for the script before change H7 (git show of the older version):
#   git show 8bbe27a:benchmarks/stade_vs_jax/cluster/gpu_state.sh > /tmp/old_gpu_state.sh; bash tools/test_gpu_state.sh /tmp/old_gpu_state.sh
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
GS=${1:-$HERE/../cluster/gpu_state.sh}
W=$(mktemp -d); mkdir -p "$W/bin"; cp "$HERE/fake_nvidia_smi" "$W/bin/nvidia-smi"; chmod +x "$W/bin/nvidia-smi"
export PATH="$W/bin:$PATH"
fail=0
ok() { echo "PASS $1"; }
bad() { echo "FAIL $1"; fail=$((fail+1)); }
has() { printf '%s' "$1" | grep -q "$2"; }
unset CUDA_VISIBLE_DEVICES GPU_INDEX

# T1: one GPU, free: busy false (same as before the change)
o=$(FAKE_NGPU=1 bash "$GS" snap); has "$o" '"busy":false' && ok T1 || bad "T1 $o"
# T2: two GPUs, both free: busy false and two entries
o=$(FAKE_NGPU=2 bash "$GS" snap); { has "$o" '"busy":false' && has "$o" '"n_gpus":2'; } && ok T2 || bad "T2 $o"
# T3: GPU 1 uses memory (500 MiB): the node is busy although GPU 0 is free
o=$(FAKE_NGPU=2 FAKE_USED_1=500 bash "$GS" snap); has "$o" '^{[^[]*"busy":true' && ok T3 || bad "T3 $o"
# T4: a compute process on GPU 1 only
o=$(FAKE_NGPU=2 FAKE_APPS_1="123, python, 80" bash "$GS" snap); has "$o" '^{[^[]*"busy":true' && ok T4 || bad "T4 $o"
# T5: CUDA_VISIBLE_DEVICES=0 hides the busy GPU 1
o=$(CUDA_VISIBLE_DEVICES=0 FAKE_NGPU=2 FAKE_USED_1=500 bash "$GS" snap); { has "$o" '"busy":false' && has "$o" '"n_gpus":1'; } && ok T5 || bad "T5 $o"
# T6: GPU_INDEX=1 selects the busy GPU
o=$(GPU_INDEX=1 FAKE_NGPU=2 FAKE_USED_1=500 bash "$GS" snap); has "$o" '"busy":true' && ok T6 || bad "T6 $o"
# T7: start and stop, two GPUs, GPU 1 is power capped (0x4): throttle_bad true at top level
f="$W/mon.csv"; FAKE_NGPU=2 FAKE_THR_1=0x0000000000000004 bash "$GS" start "$f"; sleep 1.5
o=$(FAKE_NGPU=2 bash "$GS" stop "$f"); { has "$o" '^{[^[]*"throttle_bad":true' && has "$o" '"n_gpus":2'; } && ok T7 || bad "T7 $o"
# T8: start and stop, two GPUs, no throttle: throttle_bad false
f="$W/mon2.csv"; FAKE_NGPU=2 bash "$GS" start "$f"; sleep 1.5
o=$(FAKE_NGPU=2 bash "$GS" stop "$f"); has "$o" '^{[^[]*"throttle_bad":false' && ok T8 || bad "T8 $o"
# T9: the maximum memory in use is the maximum over the GPUs
f="$W/mon3.csv"; FAKE_NGPU=2 FAKE_USED_0=300 FAKE_USED_1=900 bash "$GS" start "$f"; sleep 1.5
o=$(FAKE_NGPU=2 bash "$GS" stop "$f"); has "$o" '^{[^[]*"mem_used_max_mib":900' && ok T9 || bad "T9 $o"
# T10: the output is valid JSON
for case_o in "$(FAKE_NGPU=2 bash "$GS" snap)"; do printf '%s' "$case_o" | python3 -c 'import sys,json; json.loads(sys.stdin.read())' 2>/dev/null && ok T10 || bad "T10 $case_o"; done
rm -rf "$W"
echo "failures: $fail"
[ $fail -eq 0 ]
