#!/usr/bin/env bash
set -euo pipefail

MODE="${1:-all}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

run_smoke() {
  echo "=== [1] Bilby end-to-end smoke test ==="
  python -u scripts/pe_worker.py --config configs/day2_run_matrix.json --smoke-test
}

run_pe() {
  echo "=== [2] Executing 11-run Bilby + dynesty sweep (finished runs auto-skip) ==="
  LABELS=$(python -c 'import json; cfg=json.load(open("configs/day2_run_matrix.json")); print("\n".join(r["label"] for r in cfg["runs"]))')
  while IFS= read -r lbl; do
    echo ">>> $lbl"
    python -u scripts/pe_worker.py --config configs/day2_run_matrix.json --label "$lbl"
  done <<< "$LABELS"
}

run_analysis() {
  echo "=== [3] Re-executing Day 3 analysis & figures notebook ==="
  jupyter nbconvert --to notebook --execute --inplace notebooks/03_day3_analysis_and_figures.ipynb
}

case "$MODE" in
  smoke)    run_smoke ;;
  pe)       run_pe ;;
  analysis) run_analysis ;;
  all)      run_smoke; run_pe; run_analysis ;;
  *) echo "Usage: bash scripts/run_all.sh [smoke|pe|analysis|all]"; exit 1 ;;
esac
