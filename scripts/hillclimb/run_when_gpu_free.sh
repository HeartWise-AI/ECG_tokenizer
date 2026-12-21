#!/usr/bin/env bash
# Wait until one of the allowed GPUs is free, then run a command on it (CUDA_VISIBLE_DEVICES is set for it).
#
#   run_when_gpu_free.sh "1,2,3" <command> [args...]
#
# A GPU counts as free when its memory in use is below FREE_MIB (default 1500) and its utilisation below
# FREE_UTIL (default 10) on CHECKS consecutive looks (default 3) INTERVAL seconds apart (default 60), so a card
# that is only between two stages of somebody else's job is not taken. GPUs outside the allowed list are never
# used. Prints a line when it starts waiting, when it launches and when the command ends (GPU_JOB_DONE rc=N).
set -u
ALLOWED="$1"; shift
FREE_MIB="${FREE_MIB:-1500}"; FREE_UTIL="${FREE_UTIL:-10}"; CHECKS="${CHECKS:-3}"; INTERVAL="${INTERVAL:-60}"
declare -A streak
echo "[queue] $(TZ=America/Toronto date '+%F %H:%M ET') waiting for a free GPU among: $ALLOWED"
while true; do
  for g in ${ALLOWED//,/ }; do
    line=$(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits -i "$g" 2>/dev/null) || continue
    mem=$(echo "$line" | cut -d, -f1 | tr -d ' '); util=$(echo "$line" | cut -d, -f2 | tr -d ' ')
    if [ "${mem:-99999}" -lt "$FREE_MIB" ] && [ "${util:-100}" -lt "$FREE_UTIL" ]; then
      streak[$g]=$(( ${streak[$g]:-0} + 1 ))
    else
      streak[$g]=0
    fi
    if [ "${streak[$g]}" -ge "$CHECKS" ]; then
      echo "[queue] $(TZ=America/Toronto date '+%F %H:%M ET') GPU $g is free (${mem} MiB, ${util}%): launching: $*"
      CUDA_VISIBLE_DEVICES="$g" "$@"
      rc=$?
      echo "[queue] $(TZ=America/Toronto date '+%F %H:%M ET') GPU_JOB_DONE rc=$rc"
      exit $rc
    fi
  done
  sleep "$INTERVAL"
done
