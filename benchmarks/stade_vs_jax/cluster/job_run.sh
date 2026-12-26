#!/usr/bin/env bash
# Runs the plan of one job on the GPU node. Started by the Julia driver (job_driver.jl) with these variables:
#   BUNDLE         the unpacked bundle (plan.tsv, stade/, tools/, kernels/, reference/, roles/, cluster/)
#   JULIA_BIN, JPROJ   the Julia binary and the project of the driver
#   JOB_BUDGET_S   no new run starts after this many seconds. Later runs get status skipped_budget.
#   STADE_RUN_TMO, JAX_RUN_TMO   time limit of one run, in seconds
#   STADE_COMMIT, KIT_HASH       recorded in the results
# plan.tsv, tab separated: fw config kernel size phases. For STADE the size is "-" (a profile phase gives the size label, for example bench_1e6). phases is a comma list.
# The JAX config J runs in float64. The JAX config J32 runs in float32 (BENCH_DTYPE=float32, x64 off).
# mpnn_gather: config J takes the receiver indices as an input and sets the sorted-indices flag (the default since 2026-12-25). Config Jo is the earlier form
# (neither). Js has the flag only, Jd the input only, Jb both (as J).
# burgers2d_multi: config Jn has no jax.checkpoint, Jp has one on each pair of steps, JkK has two levels with segments of K pairs. BENCH_ADAPT=1 (environment of the job)
# makes the JAX time phase take 1 warm-up and 5 calls when one call takes more than 5 s,
# and the diag phases time 3 calls only (they give the footprint here, not the time).
# A config name that ends in a0 (Ja0, J32a0) runs with XLA_FLAGS=--xla_gpu_autotune_level=0 (no search for the convolution algorithm).
# The STADE config D is a copy of the script of config A, run with STADE_SKIP_DEAD=1: the adjoint memory phase puts an empty array in place of every primal array that the
# generated launcher never mentions, and the time phase (verify size only) compares the gradient with and without them. Config X is D with STADE_DEAD_FORCE=u:
# a used array is forced into the set, so the check must fail. Configs Z and Y are C and A without the zeroing of the cotangent of the unread arrays (tools/patch_nozero.py).
# The STADE configs L and K are the scripts of A and C with `CUDA.unsafe_free!` replaced by `_track_free!` (tools/patch_trackfree.py). With STADE_TRACK_FREE=1 the memory phases
# also record the largest number of bytes that one call holds in temporary arrays at one time (live_peak_*_call_mb). Config W is L with STADE_TRACK_FREE=2: the frees are not
# subtracted, so the result must equal the sum of all allocations of the call (control).
# The phases diag_primal and diag_adjoint read the compiled program of JAX (reference/jax_diag.py).
# The phases thr_primal and thr_adjoint measure the throughput of calls one after the other (no profiler; STADE needs the size in the plan like a profile phase).
# The phases prof_primal and prof_adjoint run under nsys, the phase ncu_adjoint runs the adjoint under ncu (cluster/prof_cmd.sh).
# Each run is one process. Each run writes OUT/NNNN/{info.txt,out.json,err.txt,gpu_before.json,gpu.json}.
set -u
OUT=$BUNDLE/out; mkdir -p "$OUT"
T0=$(date +%s); DEADLINE=$((T0 + ${JOB_BUDGET_S:-6300}))
GS="bash $BUNDLE/cluster/gpu_state.sh"
export STADE_COMMIT KIT_HASH BUNDLE JULIA_BIN
# a job built with --gpu-wait waits longer for a GPU that another process holds
[ -f "$BUNDLE/gpu_wait" ] && GPU_WAIT_S=$(cat "$BUNDLE/gpu_wait")
PROF="bash $BUNDLE/cluster/prof_cmd.sh"

# run_one FW CONFIG KERNEL SIZE PHASE TIMEOUT COMMAND...
run_one() {
  local fw=$1 cfg=$2 k=$3 sz=$4 ph=$5 tmo=$6; shift 6
  local d; d=$OUT/$(printf %04d $(( $(ls "$OUT" | wc -l) + 1 ))); mkdir -p "$d"
  printf 'fw=%s\nconfig=%s\nkernel=%s\nsize=%s\nphase=%s\n' "$fw" "$cfg" "$k" "$sz" "$ph" > "$d/info.txt"
  if [ "$(date +%s)" -ge "$DEADLINE" ]; then echo "status=skipped_budget" >> "$d/info.txt"; return 0; fi
  # the GPU must be free: wait up to GPU_WAIT_S seconds (default 60) for the previous process to release it
  local i
  for i in $(seq 1 $(( ${GPU_WAIT_S:-60} / 5 + 1 ))); do
    $GS snap > "$d/gpu_before.json"; grep -q '"busy":false' "$d/gpu_before.json" && break; sleep 5
  done
  if ! grep -q '"busy":false' "$d/gpu_before.json"; then echo "status=gpu_busy" >> "$d/info.txt"; return 0; fi
  $GS start "$d/mon.csv"
  local t1; t1=$(date +%s)
  timeout -k 30 "$tmo" "$@" > "$d/stdout.txt" 2> "$d/err.txt" < /dev/null
  local ec=$?
  echo "exit=$ec" >> "$d/info.txt"; echo "seconds=$(( $(date +%s) - t1 ))" >> "$d/info.txt"
  $GS stop "$d/mon.csv" > "$d/gpu.json"
  grep '^{' "$d/stdout.txt" | tail -n 1 > "$d/out.json"
  tail -c 1500 "$d/err.txt" > "$d/err_tail.txt"
  rm -f "$d/stdout.txt" "$d/err.txt" "$d/mon.csv"
  return 0
}

# STADE: one Julia process for each kernel, config and phase
while IFS=$'\t' read -r fw cfg k sz phases; do
  [ "$fw" = stade ] || continue
  for ph in ${phases//,/ }; do
    case $ph in
      prof_*) run_one stade "$cfg" "$k" "$sz" "$ph" "${STADE_RUN_TMO:-1800}" $PROF nsys \
                env STADE_PHASE="$ph" STADE_SIZE="$sz" BENCH_CONFIG="$cfg" "$JULIA_BIN" --startup-file=no --project="$JPROJ" "$BUNDLE/stade/${k}_${cfg}.jl";;
      thr_*)  run_one stade "$cfg" "$k" "$sz" "$ph" "${STADE_RUN_TMO:-1800}" \
                env STADE_PHASE="$ph" STADE_SIZE="$sz" BENCH_CONFIG="$cfg" "$JULIA_BIN" --startup-file=no --project="$JPROJ" "$BUNDLE/stade/${k}_${cfg}.jl";;
      ncu_*)  # the phase can carry a kernel-name regex and a variant: ncu_adjoint@REGEX@N (no comma and no space in the regex). Variants (tools of PROF10):
              # 1 kernel replay, one-pass metrics  2 kernel replay, sections  3 as 2 with JULIA_CUDA_MEMORY_POOL=none  4 application replay, sections
              # 5 range replay, sections  6 as 2 with the default cache and clock control of ncu  7 as 2 and stop after the first profiled launch (NCU_LAUNCH_COUNT=1)  9 application replay, short metric list  10 application replay, sections LaunchStats and Occupancy only (registers, shared memory, block limits)
              pb=${ph%%@*}; NE=""; JE=""; rest=${ph#"$pb"}
              if [ -n "$rest" ]; then IFS=@ read -r _ rx vr <<< "$rest"; [ -n "$rx" ] && NE="NCU_KERNEL_REGEX=$rx"; else vr=1; fi
              SEC="SpeedOfLight,MemoryWorkloadAnalysis,Occupancy,WarpStateStats,LaunchStats,ComputeWorkloadAnalysis"
              # variant 9: application replay with a short list of metrics (few passes: variant 4 needed 18 passes, 874 s for one kernel of mlp3)
              M9=gpu__time_duration.sum,dram__bytes_read.sum,dram__bytes_write.sum,dram__throughput.avg.pct_of_peak_sustained_elapsed,sm__throughput.avg.pct_of_peak_sustained_elapsed,sm__warps_active.avg.pct_of_peak_sustained_active,launch__grid_size,launch__block_size,launch__registers_per_thread,launch__waves_per_multiprocessor,smsp__inst_executed.sum,smsp__average_warp_latency_per_inst_issued.ratio,l1tex__t_sector_hit_rate.pct,lts__t_sector_hit_rate.pct
              case ${vr:-1} in
                2) NE="$NE NCU_SECTIONS=$SEC";;
                3) NE="$NE NCU_SECTIONS=$SEC"; JE="JULIA_CUDA_MEMORY_POOL=none";;
                4) NE="$NE NCU_SECTIONS=$SEC NCU_REPLAY=application";;
                5) NE="$NE NCU_SECTIONS=$SEC NCU_REPLAY=range";;
                6) NE="$NE NCU_SECTIONS=$SEC NCU_CC=--cache-control=all";;
                7) NE="$NE NCU_SECTIONS=$SEC NCU_LAUNCH_COUNT=1";;
                9) NE="$NE NCU_REPLAY=application NCU_METRICS=$M9";;
                10) NE="$NE NCU_REPLAY=application NCU_SECTIONS=LaunchStats,Occupancy";;
              esac
              run_one stade "$cfg" "$k" "$sz" "$ph" "${STADE_RUN_TMO:-1800}" env $NE $PROF ncu \
                env STADE_PHASE="prof_${pb#ncu_}" STADE_SIZE="$sz" BENCH_CONFIG="$cfg" $JE "$JULIA_BIN" --startup-file=no --project="$JPROJ" "$BUNDLE/stade/${k}_${cfg}.jl";;
      *)      XE=""; case $cfg in D) XE="STADE_SKIP_DEAD=1";; X) XE="STADE_SKIP_DEAD=1 STADE_DEAD_FORCE=u";; L|K) XE="STADE_TRACK_FREE=1";; W) XE="STADE_TRACK_FREE=2";; esac
              # D and X check the gradient at the verify size only (the time of config A is measured with config A)
              [ "$ph" = time ] && case $cfg in D|X) XE="$XE STADE_ONLY_VERIFY=1";; esac
              run_one stade "$cfg" "$k" "" "$ph" "${STADE_RUN_TMO:-1800}" \
                env STADE_PHASE="$ph" BENCH_CONFIG="$cfg" $XE "$JULIA_BIN" --startup-file=no --project="$JPROJ" "$BUNDLE/stade/${k}_${cfg}.jl";;
    esac
  done
done < "$BUNDLE/plan.tsv"

# JAX: one Python process for each case and phase. The Python module and the virtualenv stay inside this subshell.
if grep -q '^jax' "$BUNDLE/plan.tsv"; then
( for f in /usr/share/Modules/init/bash /etc/profile.d/modules.sh; do [ -f "$f" ] && { source "$f"; break; }; done
  module load python/anaconda3.12.7
  export XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_SKIP_CUDA_CONSTRAINTS_CHECK=1
  source "${WORK:?set WORK}/stade_fw_venv/bin/activate"
  cd "$BUNDLE"
  while IFS=$'\t' read -r fw cfg k sz phases; do
    [ "$fw" = jax ] || continue
    DT=float64; case $cfg in J32*) DT=float32;; esac
    XF=""; case $cfg in *a0) XF="--xla_gpu_autotune_level=0";; esac
    JV="JAX_SORTED=1 JAX_DST_INPUT=1"; case $cfg in Jo*) JV="JAX_SORTED=0 JAX_DST_INPUT=0";; Js*) JV="JAX_SORTED=1 JAX_DST_INPUT=0";; Jd*) JV="JAX_SORTED=0 JAX_DST_INPUT=1";; esac   # mpnn_gather forms
    base=${cfg%M}; [ "$base" = "$cfg" ] || JV="$JV XLA_PYTHON_CLIENT_MEM_FRACTION=0.97"   # a config that ends in M may use 97 % of the device (the default is 75 %)
    case $base in Jn) JV="$JV JAX_CKPT=none BENCH_ADAPT=1";; Jp) JV="$JV JAX_CKPT=step BENCH_ADAPT=1";; Jk*) JV="$JV JAX_CKPT=nested JAX_CKPT_K=${base#Jk} BENCH_ADAPT=1";; esac   # burgers2d_multi checkpoint forms
    D=$BUNDLE/case_${k}_${sz}_${cfg}
    if [ "$(date +%s)" -lt "$DEADLINE" ] && ! "$JULIA_BIN" --startup-file=no tools/dump_inputs.jl "$k" "$sz" "$D" > "$D.dump.log" 2>&1 < /dev/null; then
      for ph in ${phases//,/ }; do
        d=$OUT/$(printf %04d $(( $(ls "$OUT" | wc -l) + 1 ))); mkdir -p "$d"
        printf 'fw=jax\nconfig=%s\nkernel=%s\nsize=%s\nphase=%s\nstatus=dump_failed\n' "$cfg" "$k" "$sz" "$ph" > "$d/info.txt"
      done
      rm -rf "$D"; continue
    fi
    for ph in ${phases//,/ }; do
      case $ph in
        prof_*) run_one jax "$cfg" "$k" "$sz" "$ph" "${JAX_RUN_TMO:-500}" $PROF nsys \
                  env -u LD_LIBRARY_PATH $JV BENCH_DTYPE=$DT XLA_FLAGS="$XF" python reference/time_fw.py --case "$D" --roles "roles/$k.small" --phase "$ph";;
        *)      run_one jax "$cfg" "$k" "$sz" "$ph" "${JAX_RUN_TMO:-500}" \
                  env -u LD_LIBRARY_PATH $JV BENCH_DTYPE=$DT XLA_FLAGS="$XF" python reference/time_fw.py --case "$D" --roles "roles/$k.small" --phase "$ph";;
      esac
    done
    rm -rf "$D"
  done < "$BUNDLE/plan.tsv"
)
fi
echo "# done $(( $(date +%s) - T0 )) s"
