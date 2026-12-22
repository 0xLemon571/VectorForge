#!/bin/sh
# Reproduces the IVF sweeps stored in bench/results/. Usage: sh bench/run_day3_sweeps.sh
# Run from the repository root. Resumable: a sweep whose output .json already exists is skipped
# (delete the file to re-run it). PY overrides the interpreter.
# Timing passes per measurement: more for small N, where each pass is short and noisier.
set -e
PY=${PY:-.venv/bin/python}

sweep() {  # kind size repeats "nlist values" "nprobe values"
  out=bench/results/ivf_$1_$2
  if [ -f "$out.json" ]; then echo "skip $out (exists)"; return; fi
  $PY -m bench.run --kind "$1" --sizes "$2" --dim 128 --repeats "$3" --algo ivf --nlist $4 --nprobe $5 --out "$out"
}

for kind in clustered overlapping gaussian; do
  sweep $kind 1000   7 "8 16 32 64"          "1 2 4 8 16 32 64"
  sweep $kind 10000  7 "16 32 64 128 256"    "1 2 4 8 16 32 64 128 256"
  sweep $kind 100000 5 "64 128 256 512 1024" "1 2 4 8 16 32 64 128"
done

# Metric comparison (IVF clusters with L2 distance, so dot/cosine behave differently).
# Named metrics_* so that bench.plot (which reads ivf_*.json) does not mix metrics.
for metric in euclidean cosine dot; do
  out=bench/results/metrics_overlapping_10000_$metric
  if [ -f "$out.json" ]; then echo "skip $out (exists)"; continue; fi
  $PY -m bench.run --kind overlapping --sizes 10000 --dim 128 --metric "$metric" --repeats 5 --algo ivf \
      --nlist 64 --nprobe 1 2 4 8 16 --out "$out"
done
