#!/usr/bin/env bash
# Regenerates the results added in manuscript v0.4 (v0.2: run.sh; v0.3: run_v03.sh).
# Usage: bash run_v04.sh [workers] [output folder] [model folder]
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
W="${1:-4}"
OUT="${2:-$PWD/sim_out_v04}"
MODEL="${3:-$HERE/../../model}"
mkdir -p "$OUT"
P="python3 $HERE/netcontam2.py --model $MODEL --out $OUT --workers $W"
$P bandwidth --runs 300                    # as in v0.3 with 300 instead of 60 runs per condition (the first 60 seeds coincide)
$P gridind                                 # the 48 cells of the threshold map, mechanics M0, 300 independent runs each
$P analytic mech bandwidth --n-iso 2000 --n-ser 500 --n-boot 2000
$P analytic sens --n-iso 1000 --n-boot 2000
$P analytic grid --n-iso 1000 --n-boot 2000
python3 "$HERE/checks_v04.py" "$OUT" "$MODEL"
echo "ALL DONE"
