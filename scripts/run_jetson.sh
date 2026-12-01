#!/usr/bin/env bash
# The Jetson test: environment clean-up, preflight (packages, GPU, data and model), real-time replays with tegrastats,
# runtime analysis, then a results folder and its zip to send back. Steps: scripts/JETSON_TEST.md.
#   bash scripts/run_jetson.sh                              # flight 0011SET in real time (~10 min)
#   bash scripts/run_jetson.sh <page> [<page> ...]          # other pages instead (e.g. configs/replay_0010SET.yaml)
#   PY=~/venv/bin/python bash scripts/run_jetson.sh         # interpreter (default python3)
#   SMALL=1 bash scripts/run_jetson.sh                      # zip without matches.pkl and frames/ (~15 MB)
#   KEEP_ENV=1 bash scripts/run_jetson.sh                   # keep LD_LIBRARY_PATH / PYTHONPATH as they are
# Run it at the power mode you fly with (the earlier runs used 15 W; `sudo nvpmodel -q` shows it, board.txt records it).
set -uo pipefail
cd "$(dirname "$0")/.."   # TRAIL
PY=${PY:-python3}
# The environment (2026-11-30 run): another venv's torch on LD_LIBRARY_PATH broke this venv's torch 2.8
# ("torch._C has no attribute AcceleratorError"), and ROS's PYTHONPATH puts its own packages first. The venv's torch
# finds its libraries without LD_LIBRARY_PATH, so drop every torch entry there, and clear PYTHONPATH.
if [ "${KEEP_ENV:-0}" != 1 ]; then
  CLEAN=$(printf '%s' "${LD_LIBRARY_PATH:-}" | tr ':' '\n' | grep -v '/torch/lib' | grep -v '^$' | paste -sd: -)
  if [ "${CLEAN}" != "${LD_LIBRARY_PATH:-}" ]; then
    echo "LD_LIBRARY_PATH: dropped torch entries: $(printf '%s' "${LD_LIBRARY_PATH:-}" | tr ':' '\n' | grep '/torch/lib' | paste -sd' ' -)"
  fi
  export LD_LIBRARY_PATH="${CLEAN}"
  [ -n "${PYTHONPATH:-}" ] && echo "PYTHONPATH cleared (was ${PYTHONPATH})"
  unset PYTHONPATH
fi
echo "python: $(command -v "$PY") ($("$PY" -c 'import sys; print(sys.prefix)' 2>/dev/null))"
PAGES=("$@")
[ ${#PAGES[@]} -eq 0 ] && PAGES=("configs/replay_0011SET.yaml")  # the default run: flight 0011SET

"$PY" -m trail preflight || { echo "preflight failed: see above"; exit 1; }
STAMP=$(date +%Y%m%d_%H%M)
RES="results_jetson_$STAMP"   # the results folder (and its zip), in the TRAIL folder
OUTS=()
RC=0
for PAGE in "${PAGES[@]}"; do
  OUT=$("$PY" -m trail.bundle out "$PAGE") || exit 1
  mkdir -p "$OUT"
  { nvpmodel -q 2>&1; echo; cat /etc/nv_tegra_release 2>/dev/null; echo; uname -a; free -m; } > "$OUT/board.txt"
  TS=""
  if command -v tegrastats >/dev/null; then
    tegrastats --interval 500 > "$OUT/tegrastats.log" &
    TS=$!
  fi
  "$PY" -m trail replay -c "$PAGE" 2>&1 | tee "$OUT/log.txt"
  R=${PIPESTATUS[0]}
  [ -n "$TS" ] && kill "$TS"
  [ "$R" -ne 0 ] && RC=$R
  "$PY" -m trail runtime -c "$PAGE" > /dev/null || RC=1   # again, now with the complete tegrastats.log
  OUTS+=("$OUT")
done
echo
"$PY" -m trail.bundle pack "$RES" "${OUTS[@]}" ${SMALL:+--small} || RC=1
echo "summaries: $RES/*/runtime/runtime.md"
exit $RC
