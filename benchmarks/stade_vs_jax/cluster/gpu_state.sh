#!/usr/bin/env bash
# Records the state of the GPUs around one run. Prints one JSON line. It needs bash and nvidia-smi only.
#   gpu_state.sh snap              state now: compute processes, memory in use, clocks, temperature, throttle reasons
#   gpu_state.sh start FILE        sample each GPU once each second into FILE (first GPU) and FILE.gI (GPU I), in the background
#   gpu_state.sh stop FILE         stop the sampling and summarize it
# Which GPUs (change H7): GPU_INDEX (comma list) if set, else the numbers in CUDA_VISIBLE_DEVICES, else every GPU that nvidia-smi lists.
# The top-level fields of the output are those of the first GPU, as before. The array "gpus" has one object for each GPU.
# snap reports busy=true if a compute process is listed or the memory in use is above GPU_IDLE_MIB (default 64) on ANY of the GPUs.
# The summary reports throttle_bad=true if a sample of ANY GPU shows a power cap, a slowdown, a thermal reason or a power brake
# (bits 0x4 0x8 0x20 0x40 0x80). The idle bit (0x1) and the application-clocks bit (0x2) do not count.
set -u
SMI=nvidia-smi
fld_thr() {   # the name of the throttle field depends on the driver
  if $SMI --help-query-gpu 2>/dev/null | grep -q '"clocks_throttle_reasons.active"'; then echo clocks_throttle_reasons.active
  else echo clocks_event_reasons.active; fi
}
num() { case "$1" in ''|*[!0-9.]*) echo null;; *) echo "$1";; esac; }
hexv() { local h="${1:-0x0}"; case "$h" in 0x*|0X*) echo $((h));; *) echo 0;; esac; }
bad_mask=$((0x4 | 0x8 | 0x20 | 0x40 | 0x80))

# the list of GPU indices. An empty entry means: no -i flag (one GPU, the old behaviour).
gpu_indices() {
  local l=""
  if [ -n "${GPU_INDEX:-}" ]; then l="$GPU_INDEX"
  elif [[ "${CUDA_VISIBLE_DEVICES:-}" =~ ^[0-9]+(,[0-9]+)*$ ]]; then l="$CUDA_VISIBLE_DEVICES"
  else l=$($SMI --query-gpu=index --format=csv,noheader,nounits 2>/dev/null | tr -d ' ' | paste -sd, -); fi
  [ -z "$l" ] && { echo ""; return; }
  echo "$l" | tr ',' ' '
}
IDX=($(gpu_indices)); [ ${#IDX[@]} -eq 0 ] && IDX=("")
iflag() { [ -n "$1" ] && echo "-i $1"; }

# snap_one INDEX: sets OBJ (one JSON object for one GPU) and BUSY_ONE. It must not run in a subshell.
snap_one() {
  local i="$1" THR; THR=$(fld_thr)
  local f; f=$(iflag "$i")
  IFS=, read -r drv name used sm mem temp thr <<< "$($SMI $f --query-gpu=driver_version,name,memory.used,clocks.sm,clocks.mem,temperature.gpu,$THR --format=csv,noheader,nounits 2>/dev/null | head -n 1 | sed 's/, */,/g')"
  local apps napps lim busy=false
  apps=$($SMI $f --query-compute-apps=pid,process_name,used_memory --format=csv,noheader,nounits 2>/dev/null | sed '/^$/d')
  napps=$(printf '%s' "$apps" | grep -c . || true)
  lim=${GPU_IDLE_MIB:-64}
  [ "$napps" -gt 0 ] && busy=true
  case "${used:-}" in ''|*[!0-9]*) ;; *) [ "$used" -gt "$lim" ] && busy=true;; esac
  local esc; esc=$(printf '%s' "$apps" | tr '\n"\\' ';  ')
  BUSY_ONE=$busy
  OBJ=$(printf '{"index":"%s","driver":"%s","gpu":"%s","mem_used_mib":%s,"compute_apps":%s,"apps":"%s","busy":%s,"sm_clock":%s,"mem_clock":%s,"temp":%s,"throttle":"%s"}' \
    "$i" "${drv:-}" "${name:-}" "$(num "${used:-}")" "$napps" "$esc" "$busy" "$(num "${sm:-}")" "$(num "${mem:-}")" "$(num "${temp:-}")" "${thr:-}")
}

# summ_one FILE: sets OBJ (the summary object of one sampling file), BAD_ONE and MAXUSED_ONE. It must not run in a subshell.
summ_one() {
  local F="$1" S n
  S=$(sed 's/, */,/g' "$F" 2>/dev/null | grep -E '^[0-9]' || true)
  n=$(printf '%s' "$S" | grep -c . || true)
  BAD_ONE=false; MAXUSED_ONE=null
  if [ "$n" -eq 0 ]; then OBJ='{"samples":0,"throttle_bad":false}'; return; fi
  col() { printf '%s\n' "$S" | cut -d, -f"$1" | grep -E '^[0-9.]+$' | sort -n; }
  med() { col "$1" | awk '{a[NR]=$1} END{if(NR) print a[int((NR+1)/2)]; else print "null"}'; }
  mn() { local v; v=$(col "$1" | head -n 1); echo "${v:-null}"; }
  mx() { local v; v=$(col "$1" | tail -n 1); echo "${v:-null}"; }
  local or=0 h
  for h in $(printf '%s\n' "$S" | cut -d, -f6 | sort -u); do or=$((or | $(hexv "$h"))); done
  [ $((or & bad_mask)) -ne 0 ] && BAD_ONE=true
  MAXUSED_ONE=$(mx 5)
  # the samples with an SM clock above 600 MHz (the device is not idle): their count and their median clock
  local hi; hi=$(col 1 | awk '$1 > 600 {a[++k]=$1} END{if(k) print k, a[int((k+1)/2)]; else print 0, "null"}')
  OBJ=$(printf '{"samples":%s,"sm_clock_busy_samples":%s,"sm_clock_busy_median":%s,"sm_clock_min":%s,"sm_clock_median":%s,"sm_clock_max":%s,"mem_clock_median":%s,"temp_max":%s,"power_max":%s,"mem_used_max_mib":%s,"throttle_or":"0x%x","throttle_bad":%s}' \
    "$n" "${hi% *}" "${hi#* }" "$(mn 1)" "$(med 1)" "$(mx 1)" "$(med 2)" "$(mx 3)" "$(mx 4)" "$(mx 5)" "$or" "$BAD_ONE")
}

# join the first object with extra top-level fields: strip its closing brace and append
case "${1:-snap}" in
  snap)
    objs=(); anybusy=false; first=""
    for i in "${IDX[@]}"; do
      snap_one "$i"; o=$OBJ; b=$BUSY_ONE
      [ "$b" = true ] && anybusy=true
      [ -z "$first" ] && first="$o"
      objs+=("$o")
    done
    list=$(IFS=,; echo "${objs[*]}")
    # top level: the fields of the first GPU, with busy of all GPUs
    top=${first%\}}
    top=$(printf '%s' "$top" | sed 's/"busy":\(true\|false\)/"busy":'"$anybusy"'/')
    printf '%s,"n_gpus":%s,"gpus":[%s]}\n' "$top" "${#IDX[@]}" "$list"
    ;;
  start)
    F="$2"; THR=$(fld_thr); : > "$F.pid"; k=0
    for i in "${IDX[@]}"; do
      out="$F"; [ $k -gt 0 ] && out="$F.g$i"
      $SMI $(iflag "$i") --query-gpu=clocks.sm,clocks.mem,temperature.gpu,power.draw,memory.used,$THR --format=csv,noheader,nounits -lms ${GPU_SAMPLE_MS:-200} > "$out" 2>/dev/null &
      echo $! >> "$F.pid"; k=$((k+1))
    done
    ;;
  stop)
    F="$2"
    if [ -f "$F.pid" ]; then
      for p in $(cat "$F.pid"); do kill "$p" 2>/dev/null; wait "$p" 2>/dev/null; done
      rm -f "$F.pid"
    fi
    objs=(); anybad=false; maxused=null; first=""; k=0
    for i in "${IDX[@]}"; do
      out="$F"; [ $k -gt 0 ] && out="$F.g$i"
      summ_one "$out"; o=$OBJ; b=$BAD_ONE
      [ "$b" = true ] && anybad=true
      case "$MAXUSED_ONE" in null) ;; *) if [ "$maxused" = null ] || awk "BEGIN{exit !($MAXUSED_ONE > $maxused)}"; then maxused=$MAXUSED_ONE; fi;; esac
      [ -z "$first" ] && first="$o"
      objs+=("$(printf '%s' "$o" | sed 's/^{/{"index":"'"$i"'",/')")
      [ $k -gt 0 ] && rm -f "$out"
      k=$((k+1))
    done
    list=$(IFS=,; echo "${objs[*]}")
    top=${first%\}}
    top=$(printf '%s' "$top" | sed 's/"throttle_bad":\(true\|false\)/"throttle_bad":'"$anybad"'/')
    case "$top" in
      *'"mem_used_max_mib"'*) top=$(printf '%s' "$top" | sed 's/"mem_used_max_mib":[^,}]*/"mem_used_max_mib":'"$maxused"'/');;
    esac
    printf '%s,"n_gpus":%s,"gpus":[%s]}\n' "$top" "${#IDX[@]}" "$list"
    ;;
  *) echo "usage: gpu_state.sh snap | start FILE | stop FILE" >&2; exit 2;;
esac
