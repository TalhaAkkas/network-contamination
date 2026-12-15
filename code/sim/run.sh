#!/usr/bin/env bash
# Regenerates every simulation result of the Network Contamination manuscript (v0.2).
# Usage:  bash run.sh [workers]        (default: all cores but one)
# Needs python3 with numpy. Writes to sim_out/ next to this script's parent folder and prints progress.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT="$HERE/../sim_out"
MODEL="$HERE/../../model"
W="${1:-0}"
if [ "$W" -le 0 ]; then W=$(python3 -c "import os; print(max(1, (os.cpu_count() or 2) - 1))"); fi
mkdir -p "$OUT"
echo "Output folder: $OUT   workers: $W"
python3 -u "$HERE/netcontam.py" --model "$MODEL" --out "$OUT" --workers "$W" baseline
python3 -u "$HERE/netcontam.py" --model "$MODEL" --out "$OUT" --workers "$W" analytic
python3 -u "$HERE/netcontam.py" --model "$MODEL" --out "$OUT" --workers "$W" grid
python3 -u "$HERE/netcontam.py" --model "$MODEL" --out "$OUT" --workers "$W" bandwidth
echo "Done. Results are in $OUT"
