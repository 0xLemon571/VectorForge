# Development

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest                                # all tests
.venv/bin/python -m pytest tests/test_ivf.py -k recall    # one test
.venv/bin/python -m vectorforge --help                    # CLI
.venv/bin/python -m bench.run --help                      # benchmark harness
.venv/bin/python -m bench.plot                            # plots + summary from bench/results
.venv/bin/python -m bench.overhead                        # per-query IVF profile
.venv/bin/python -m bench.list_copy                       # IVF with / without the list-ordered vector copy: memory and latency
.venv/bin/python -m bench.run --algo hnsw --help                  # HNSW sweep options
.venv/bin/python -m bench.plot_ivfpq                        # IVF-PQ plots + summary (sweeps: sh bench/run_day12_sweeps.sh, about 15 min)
.venv/bin/python -m bench.pq_quantizer                     # product quantizer: error, compression, ADC recall and scan time (about 7 min)
.venv/bin/python -m bench.dynamic                          # filtered search, deletion, incremental insert (about 4 min)
.venv/bin/python -m bench.parallel --tag default           # threaded query throughput (about 4 min; add VECLIB_MAXIMUM_THREADS=1 and --tag blas1 for the second run)
.venv/bin/python -m bench.large                            # 1,000,000-vector benchmark: flat, IVF, IVF-PQ (about 3 min, ~1.6 GB RAM)
.venv/bin/python -m bench.compare                          # IVF-Flat / IVF-PQ / HNSW side by side from the stored sweeps (seconds)
sh bench/run_day10_sweeps.sh && .venv/bin/python -m bench.plot_hnsw   # HNSW sweeps (long: the 100k builds take minutes) and plots
.venv/bin/python -m bench.hnsw_baseline                   # HNSW recall vs ef_search and graph reachability (diagnostic)
.venv/bin/python -m bench.optimise --label after          # before/after timings (see --help); --compare prints the table
.venv/bin/python -m app.ingest                            # build the search index into app/data/
.venv/bin/python -m app search "query" --compare           # query it (also: shell, evaluate)
```

Conventions: metrics return distances (smaller = better); indexes return store rows;
new index types need tests against `FlatIndex` as ground truth, a persistence entry, and a line
in the `ALGORITHMS` registry in `bench/evaluate.py` so they can be benchmarked.
Dependencies are pinned in `requirements.txt` (one file; sections for engine, tests, app); add new ones only when necessary.
Debugging ANN quality: compare against `FlatIndex` and compute recall, never eyeball.
