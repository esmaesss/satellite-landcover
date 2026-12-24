#!/usr/bin/env bash
# Checks the experiment queue every 4 minutes; exits (with a reason) on anything unexpected or when the queue finishes.
cd "$(dirname "$0")/.."
LOG=logs/watchdog.log
prev_wall=$(date +%s); prev_up=$(cut -d. -f1 /proc/uptime); seen_fail=$(grep -c -E "failed attempt|GAVE UP" logs/queue.log); kills=0
while true; do
  sleep 240
  now=$(date +%s); up=$(cut -d. -f1 /proc/uptime)
  gap=$(( (now - prev_wall) - (up - prev_up) )); prev_wall=$now; prev_up=$up
  run=$(pgrep -af "izohips\.(train|evaluate|infer)" | grep -v pgrep | head -1 | grep -o -- "--name [^ ]*\|--run [^ ]*" | head -1)
  h=$(ls -t runs/*/history.csv 2>/dev/null | head -1); age=$(( now - $(stat -c %Y "$h") ))
  last=$(tail -1 "$h" | cut -d, -f1,6 | tr , ' ')
  gpu=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader 2>/dev/null)
  echo "$(date '+%F %T') ok? run=[$run] latest=$h epoch/valMAE=[$last] age=${age}s gpu=$gpu sleepgap=${gap}s" >> $LOG
  if grep -q "queue finished" logs/queue.log; then echo "QUEUE FINISHED"; exit 0; fi
  [ "$gap" -gt 60 ] && echo "  warning: VM paused ~${gap}s" >> $LOG
  if [ "$gap" -gt 600 ]; then echo "SLEEP DETECTED: machine was suspended ~${gap}s"; exit 1; fi
  if ! pgrep -f run_queue_fast.sh >/dev/null; then echo "QUEUE SHELL NOT RUNNING"; exit 1; fi
  nf=$(grep -c -E "failed attempt|GAVE UP" logs/queue.log); [ "$nf" -gt "$seen_fail" ] && echo "  queue reported failure (retrying): $(grep -E 'failed attempt|GAVE UP' logs/queue.log | tail -1)" >> $LOG; seen_fail=$nf
  grep -q "GAVE UP" logs/queue.log && { echo "QUEUE GAVE UP:"; tail -4 logs/queue.log; exit 1; }
  if tail -3 "$h" | grep -qi nan; then echo "NaN in $h"; exit 1; fi
  # hung training (e.g. stale CUDA context): kill it so the queue's retry loop restarts it from last.pt
  if [ -n "$(echo $run | grep name)" ] && [ "$age" -gt 600 ]; then
    kills=$((kills+1)); echo "  STALL ${age}s in [$run] -> killing hung trainer (kill #$kills)" >> $LOG
    pkill -9 -f "izohips.train"; sleep 30
    [ "$kills" -ge 3 ] && { echo "REPEATED STALLS ($kills), needs attention"; exit 1; }
  fi
done
