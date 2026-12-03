#!/usr/bin/env bash
# Runs the studies and the full benchmark as two lanes in the background.
#
#   experiments/run_queue.sh            start both lanes (logs in results/logs/)
#   experiments/run_queue.sh A          start lane A only (or B)
#   experiments/stop_queue.sh           stop everything
#
# Every step is resumable: studies skip finished runs (JSON-lines stores), the
# benchmark runs with --resume (finished settings are skipped, a half-done setting
# reuses its cached seed selections). So stopping and starting again loses at most
# the algorithm that was running. Settings are locked (.lock) while computed, so the
# two lanes never work on the same one.
#
# Lane A: the four studies, then the long tail of the benchmark from the end.
# Lane B: the benchmark in priority order: highdeg placements first (FB-MCICM first,
#         it had never been run), then the other placements, small networks first.
# caffeinate keeps the Mac from idle-sleeping while a lane runs (closing the lid
# still sleeps it unless on power with an external display).

set -u
cd "$(dirname "$0")/.."
PY=.venv/bin/python
LOG=results/logs
mkdir -p "$LOG"

bench() { "$PY" -u run_experiments.py --placement_dirs --resume "$@"; }
step() { echo "=== $(date '+%Y-%m-%d %H:%M:%S') $*"; }

lane_A() {
  step "FTRW group-rule ablation";  "$PY" -u experiments/ftrw_ablation.py
  step "E11 detection delay";       "$PY" -u experiments/detection_delay.py
  step "FTRW parameter tuning";     "$PY" -u experiments/ftrw_tuning.py
  step "E4 homophily sweep";        "$PY" -u experiments/homophily.py
  step "benchmark tail (from the end)"
  bench --networks CA-AstroPh --models COICM --m_modes split_prop minority majority random
  bench --networks CA-HepTh --models COICM --m_modes split_prop minority majority random
  bench --networks CA-AstroPh --models COICM --m_modes highdeg
  step "lane A finished"
}

lane_B() {
  step "benchmark: highdeg placements"
  bench --networks Facebook --models MCICM --m_modes highdeg
  bench --networks Arenas_email --models COICM MCICM --m_modes highdeg
  bench --networks Facebook CA-GrQc --models COICM --m_modes highdeg
  bench --networks CA-HepTh --models COICM --m_modes highdeg
  bench --networks CA-AstroPh --models COICM --m_modes highdeg
  step "benchmark: other placements"
  bench --networks Arenas_email Facebook --models COICM MCICM --m_modes random majority minority split_prop
  bench --networks CA-GrQc --models COICM --m_modes random majority minority split_prop
  bench --networks CA-HepTh --models COICM --m_modes random majority minority split_prop
  bench --networks CA-AstroPh --models COICM --m_modes random majority minority split_prop
  step "lane B finished"
}

if [ "${1:-}" = "_run" ]; then          # internal: the lane body, run under caffeinate
  "lane_$2"
  exit 0
fi

for lane in ${1:-A B}; do
  if [ -f "$LOG/lane$lane.pid" ] && kill -0 "$(cat "$LOG/lane$lane.pid")" 2>/dev/null; then
    echo "lane $lane is already running (pid $(cat "$LOG/lane$lane.pid"))"
    continue
  fi
  nohup caffeinate -i bash "$0" _run "$lane" >> "$LOG/lane$lane.log" 2>&1 &
  echo $! > "$LOG/lane$lane.pid"
  echo "lane $lane started (pid $!), log: $LOG/lane$lane.log"
done
