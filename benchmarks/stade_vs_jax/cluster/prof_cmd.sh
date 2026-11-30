#!/usr/bin/env bash
# Runs one command under nsys or ncu, with the capture range = profiler API (the command calls cuProfilerStart and cuProfilerStop around the
# calls to record). Prints ONE JSON line (see prof_pack.jl). The standard output of the command is kept in the file prog.out.
# Usage: prof_cmd.sh nsys|ncu COMMAND...        Variables: BUNDLE (a folder for the files), JULIA_BIN
# The exit code is the exit code of the profiled command (of the last run, if nsys ran twice).
#   nsys  --cuda-graph-trace=node lists the kernels inside CUDA graphs (XLA runs repeated calls as graphs). The kernel summary (cuda_gpu_kern_sum) and the CUDA API summary (cuda_api_sum) of the recorded calls.
#         If the capture range gives no kernel, the command runs again without a capture range (capture = none in the result).
#   ncu   a counter set for each kernel of the recorded calls whose name matches NCU_KERNEL_REGEX (default cuda_kernel_). NCU_LAUNCH_COUNT, if set, is the largest number of kernels.
#         The details page gives one row per kernel and metric. prof_pack.jl turns it into one line per kernel.
set -u
# nsys and ncu are on the PATH of a login shell (the module of the HPC SDK) and not on the PATH of the job: find them through a login shell.
for tool in nsys ncu; do
  p=$(command -v $tool 2>/dev/null) || p=$(bash -lc "command -v $tool" 2>/dev/null | tail -n 1)
  [ -n "$p" ] && PATH="$(dirname "$p"):$PATH"
done
export PATH
MODE=$1; shift
D=$(mktemp -d "${BUNDLE:?set BUNDLE}/prof_XXXXXX")
M=${NCU_METRICS:-gpu__time_duration.sum,smsp__sass_inst_executed_op_global_atom.sum,smsp__sass_inst_executed_op_global_red.sum,smsp__inst_executed_op_global_red.sum}
CAPTURE=range; PEC=0
case $MODE in
  nsys)
    nsys_run() {
      rm -f "$D"/prof.*
      nsys profile --trace=cuda --cuda-graph-trace=node --sample=none --cpuctxsw=none $1 -o "$D/prof" --force-overwrite true "${@:2}" > "$D/prog.out" 2> "$D/prog.err" < /dev/null
      PEC=$?
      nsys stats --force-export=true --report cuda_gpu_kern_sum --format csv "$D/prof.nsys-rep" > "$D/kern.csv" 2> "$D/stats.err"
      nsys stats --force-export=true --report cuda_gpu_trace --format csv "$D/prof.nsys-rep" > "$D/trace.csv" 2>> "$D/stats.err"
    }
    nsys_run "--capture-range=cudaProfilerApi --capture-range-end=stop" "$@"
    if ! grep -q '^[0-9]' "$D/kern.csv"; then CAPTURE=none; nsys_run "" "$@"; fi
    nsys stats --force-export=true --report cuda_api_sum --format csv "$D/prof.nsys-rep" > "$D/api.csv" 2>> "$D/stats.err"
    ;;
  ncu)
    # only the generated kernels (not the fill kernels of the reset). No --launch-count: it kills the program and loses its result (exit 9).
    LC=(); [ -n "${NCU_LAUNCH_COUNT:-}" ] && LC=(--launch-count "$NCU_LAUNCH_COUNT")
    # With many metrics, kernel replay failed on these kernels (LaunchFailed, exit 9: it saves and restores the device memory of the CUDA.jl pool). Application replay profiled only the first 1 or 2 kernels of the range. The default is now a set of metrics that fits in ONE pass (no replay, no restore) with kernel replay.
    # NCU_SECTIONS (a comma list, for example "SpeedOfLight,Occupancy") replaces the metrics by whole sections. NCU_LAUNCH_SKIP skips that many matching launches.
    # NCU_CC replaces the cache and clock control flags (default: both off).
    NA=(--metrics "$M"); if [ -n "${NCU_SECTIONS:-}" ]; then NA=(); for s in ${NCU_SECTIONS//,/ }; do NA+=(--section "$s"); done; fi
    LS=(); [ -n "${NCU_LAUNCH_SKIP:-}" ] && LS=(--launch-skip "$NCU_LAUNCH_SKIP")
    ncu --target-processes all --profile-from-start off --replay-mode "${NCU_REPLAY:-kernel}" ${NCU_CC---cache-control none --clock-control none} --kernel-name "regex:${NCU_KERNEL_REGEX:-cuda_kernel_}" "${LC[@]}" "${LS[@]}" "${NA[@]}" \
        --csv --page details --print-units base --log-file "$D/ncu.csv" "$@" > "$D/prog.out" 2> "$D/prog.err" < /dev/null
    PEC=$?
    ;;
  *) echo "usage: prof_cmd.sh nsys|ncu COMMAND..." >&2; exit 2;;
esac
"${JULIA_BIN:-julia}" --startup-file=no "$(dirname "${BASH_SOURCE[0]}")/prof_pack.jl" "$MODE" "$D" "$CAPTURE" "$PEC"
rm -rf "$D"
exit "$PEC"
