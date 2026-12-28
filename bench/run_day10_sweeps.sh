#!/bin/sh
# Reproduces the HNSW sweeps stored in bench/results/ (hnsw_<kind>_<N>.json/.csv). Run from the repository root:
#     sh bench/run_day10_sweeps.sh
# Resumable: a sweep whose output .json exists is skipped (delete it to re-run). PY overrides the interpreter.
# HNSW builds are slow (pure Python, about 2 ms per vector at M=16, ef_construction=100), so the 100,000-vector
# grid is deliberately small; the 1,000 and 10,000 grids cover M x ef_construction fully.
set -e
PY=${PY:-.venv/bin/python}

sweep() {  # kind size repeats "M values" "ef_construction values" "ef_search values"
  out=bench/results/hnsw_$1_$2
  if [ -f "$out.json" ]; then echo "skip $out (exists)"; return; fi
  $PY -m bench.run --kind "$1" --sizes "$2" --dim 128 --repeats "$3" --algo hnsw --M $4 --ef-construction $5 --ef-search $6 --out "$out"
}

for kind in clustered overlapping gaussian; do
  sweep $kind 1000   7 "8 16 32" "50 100 200" "10 20 50 100 200 400"
  sweep $kind 10000  7 "8 16 32" "50 100 200" "10 20 50 100 200 400"
  sweep $kind 100000 5 "16 32"   "100"        "10 20 50 100 200 400"
done
