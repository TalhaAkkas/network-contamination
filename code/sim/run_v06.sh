#!/usr/bin/env bash
# Regenerates the results added in manuscript v0.6 (v0.2: run.sh; v0.3: run_v03.sh; v0.4: run_v04.sh).
# Usage: bash run_v06.sh [workers] [output folder] [model folder]
# About 25 minutes on four cores. Set PYTHON to use another interpreter than python3.
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
W="${1:-4}"
OUT="${2:-$PWD/sim_out_v06}"
MODEL="${3:-$HERE/../../model}"
PY="${PYTHON:-python3}"
mkdir -p "$OUT"
P="$PY $HERE/netcontam3.py --model $MODEL --out $OUT --workers $W"
$P ensemble --runs 60
$P bwgraphs --runs 60
$PY "$HERE/checks_v06.py" "$OUT"
$PY "$HERE/gengraph.py" stats --n 200 --model "$MODEL" > "$OUT/generator_stats.txt"
echo "ALL DONE"
