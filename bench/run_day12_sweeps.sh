#!/bin/sh
# Reproduces the IVF-PQ sweeps stored in bench/results/ (ivfpq_<kind>_<N>.json/.csv). Run from the repository root:
#     sh bench/run_day12_sweeps.sh
# Resumable: a sweep whose output .json exists is skipped (delete it to re-run). PY overrides the interpreter.
# Build parameters: nlist (coarse lists) and M (bytes per vector, with 8 bits per code); search parameters: nprobe
# and rerank (number of candidates re-scored with exact distances; 0 = none). One build serves every search setting.
set -e
PY=${PY:-.venv/bin/python}

sweep() {  # kind size repeats "nlist values" "M values" "nprobe values"
  out=bench/results/ivfpq_$1_$2
  if [ -f "$out.json" ]; then echo "skip $out (exists)"; return; fi
  $PY -m bench.run --kind "$1" --sizes "$2" --dim 128 --repeats "$3" --algo ivfpq --nlist $4 --M $5 --nprobe $6 --rerank 0 20 100 --out "$out"
}

for kind in clustered overlapping gaussian; do
  sweep $kind 1000   7 "8 16 32"     "8 16 32" "1 2 4 8 16"
  sweep $kind 10000  7 "32 64 128"   "8 16 32" "1 2 4 8 16 32"
  sweep $kind 100000 5 "256 512"     "16 32"   "1 2 4 8 16 32 64"
done
