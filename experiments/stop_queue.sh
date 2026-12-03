#!/usr/bin/env bash
# Stops the lanes started by experiments/run_queue.sh. Restarting resumes them.
cd "$(dirname "$0")/.."
LOG=results/logs
for lane in A B; do
  f="$LOG/lane$lane.pid"
  [ -f "$f" ] || continue
  pid=$(cat "$f")
  if kill -0 "$pid" 2>/dev/null; then
    # collect the lane's process tree first (lane shell -> caffeinate / python),
    # then signal it all at once, so the shell cannot start its next step
    kids=$(pgrep -P "$pid")
    grandkids=$(for k in $kids; do pgrep -P "$k"; done)
    kill -TERM "$pid" $kids $grandkids 2>/dev/null
    echo "lane $lane stopped"
  fi
  rm -f "$f"
done
# anything left over (e.g. a step started by hand)
pkill -TERM -f "experiments/run_queue.sh _run" 2>/dev/null
pkill -TERM -f "run_experiments.py --placement_dirs --resume" 2>/dev/null
pkill -TERM -f "experiments/(ftrw_ablation|detection_delay|ftrw_tuning|homophily).py" 2>/dev/null
exit 0
