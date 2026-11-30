#!/bin/sh
# Keeps results/RESULTS.txt up to date while scripts/run_all.sh trains:
# re-runs behavior metrics and cross-play whenever another run finishes. Once the
# training queue ends it trains an exploiter against each seed-0 run (both sides)
# and writes the final summary.
# Usage: sh scripts/eval_all.sh
cd "$(dirname "$0")/.." || exit 1
PY=.venv/bin/python
mkdir -p results/logs results/exploit

summarize() {
  {
    echo "Updated $(date)"
    echo "Finished training runs: $(ls results/runs/*/model.pt 2>/dev/null | wc -l | tr -d ' ') of 15"
    ls results/runs/*/model.pt 2>/dev/null | sed 's|results/runs/deductive_||; s|/model.pt||' | tr '\n' ' '
    printf '\n\n== Behavior: one agent in all five seats, %s games per run ==\n' "${GAMES:-1000}"
    $PY -m scripts.behavior --games "${GAMES:-1000}" 
    printf '\n== Cross-play, %s games per cell ==\n' "${XGAMES:-400}"
    $PY -m scripts.crossplay --games "${XGAMES:-400}"
    printf '\n== Exploitability: win rate of a new PPO opponent trained against the frozen run ==\n'
    $PY - <<'PYEOF'
import glob, json
files = sorted(glob.glob("results/exploit/*.json"))
if not files:
    print("not run yet (starts after all training finishes)")
for f in files:
    r = json.load(open(f))
    print(f"{r['target']:>28}  new {r['exploiter_side']:<4} wins {r['exploiter_win']:.3f}  ({r['steps']} decisions)")
PYEOF
  } > results/RESULTS.tmp 2>&1
  mv results/RESULTS.tmp results/RESULTS.txt
  $PY -m scripts.figures > results/logs/figures.log 2>&1
}

last=""
while :; do
  finished=$(grep -c "all jobs finished" results/logs/queue.log 2>/dev/null)
  now=$(ls results/runs/*/model.pt 2>/dev/null | tr '\n' ' ')
  if [ "$now" != "$last" ]; then summarize; last=$now; fi
  [ "${finished:-0}" -gt 0 ] && break
  pgrep -f run_all.sh > /dev/null || break
  sleep 600
done

for run in results/runs/*_s0_*; do
  [ -f "$run/model.pt" ] || continue
  for side in good evil; do
    name=$(basename "$run")_$side
    [ -f "results/exploit/$name.json" ] || echo "$PY -m scripts.exploit --target $run --side $side --steps ${EXPLOIT_STEPS:-5000000} > results/logs/exploit_$name.log 2>&1"
  done
done | xargs -P "${PARALLEL:-5}" -I{} sh -c '{}'
summarize
echo "evaluation finished $(date)" >> results/logs/queue.log
