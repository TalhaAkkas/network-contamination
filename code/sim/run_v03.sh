#!/usr/bin/env bash
# Regenerates the simulation results added in manuscript v0.3 (the v0.2 results come from run.sh).
# Usage: bash run_v03.sh [workers] [output folder] [model folder]
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
W="${1:-4}"
OUT="${2:-$PWD/sim_out_v03}"
MODEL="${3:-$HERE/../../model}"
mkdir -p "$OUT"
P="python3 $HERE/netcontam2.py --model $MODEL --out $OUT --workers $W"
$P mech                                   # baseline under four transfer mechanics, 300 runs each
$P bandwidth                              # usable bandwidth x interruption x mechanics, 60 runs of 90 days each
$P sens                                   # sensitivity of three conditions to ten variants, 120 runs each
$P analytic mech bandwidth --n-iso 2000   # threshold quantities
$P analytic sens --n-iso 1000
$P grid                                   # threshold map with source-dependent transfers, 60 runs per cell
$P analytic grid --n-iso 1000
echo "ALL DONE"
