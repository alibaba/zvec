# SQL engine benchmark

Reproducible SQL query execution benchmarks comparing direct `SQLEngine`
execution (`--mode engine`) and the public C++ `Collection` API (`--mode db`)
against the same persisted datasets.

## Build

From the repository root, configure a Release build with benchmarks enabled:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_BENCHMARKS=ON
cmake --build build --config Release --parallel --target sqlengine_bench
```

## Quick start (one-command runner)

Run the fast, deterministic `default` preset in both `engine` and `db` modes
and write JSON + Markdown reports:

```bash
python3 benchmarks/sqlengine/run_benchmarks.py --bin-dir build/bin
```

The runner creates or reuses persisted datasets under `--data-dir`, warms up
each case, measures repeated runs, verifies row-count parity between modes, and
prints the path to the generated `report.md`.

## Workloads & presets

| Suite | Dataset | Workloads | `default` preset | `large` preset |
| :--- | :--- | :--- | :--- | :--- |
| `single` | `single_ipc` (sealed IPC) | Single-segment HNSW/FTS/GroupBy/scalar, hybrid inv+fwd sweeps, BF+`CONTAIN_ANY`/`LIKE`, pure forward `topk=10/256/257` | 1 seg × 20K docs | 1 seg × 1M docs |
| `ranked` | `multi_ranked_ipc` (sealed IPC + ~2% deletes) | Multi-segment HNSW/FTS selectivity sweeps (0%–95%, 3-mode hetero), GroupBy | 8 × 2K (16K docs) | 8 × 10K (80K docs) |
| `scalar` | `multi_scalar_ipc` (sealed IPC) | Multi-segment scalar scans (early-stop, no-match, oldest-hit) and `delete_by_filter` | 8 × 2.5K (20K docs) | 16 × 500K (8M docs) |
| `parquet` | `parquet` (Parquet BufferPool, `mmap=false`) | Forward/inverted/vector scans on Parquet storage | 1 seg × 4K docs | 1 seg × 1M docs |
| `deletion` | `del_0pct/50pct/90pct` (sealed IPC) | `0%`, `50%`, `90%` deleted segments with `LIKE` / `CONTAIN_ANY` | 3 × 10K docs | 3 × 500K docs |

Only datasets required by the selected `--suite` and `--filter` are generated or
opened.

### Selecting suites, cases, and presets

```bash
# List all available cases
python3 benchmarks/sqlengine/run_benchmarks.py --bin-dir build/bin --list

# Run a single suite or glob filter
python3 benchmarks/sqlengine/run_benchmarks.py --bin-dir build/bin \
  --suite parquet --mode both
python3 benchmarks/sqlengine/run_benchmarks.py --bin-dir build/bin \
  --filter "hnsw_inv_*,fts_inv_*" --mode engine

# Run the opt-in large-scale preset (including 8-thread concurrent QPS)
python3 benchmarks/sqlengine/run_benchmarks.py --bin-dir build/bin \
  --preset large --mode db --concurrent-threads 8
```

## Side-by-side A/B comparison across revisions

Build `sqlengine_bench` for both revisions (e.g. `main` and a candidate branch)
and run them back-to-back against the exact same persisted datasets:

```bash
python3 benchmarks/sqlengine/run_benchmarks.py \
  --baseline-bin /path/to/base/sqlengine_bench --baseline-label main \
  --candidate-bin /path/to/cand/sqlengine_bench --candidate-label pr1006 \
  --preset large --mode both --concurrent-threads 8
```

You can also render a side-by-side Markdown report from two existing JSON
reports without re-running binaries:

```bash
python3 benchmarks/sqlengine/run_benchmarks.py \
  --compare /path/to/baseline_db.json /path/to/candidate_db.json \
  --baseline-label main --candidate-label pr1006
```

## Direct binary usage

```bash
build/bin/sqlengine_bench --list
build/bin/sqlengine_bench --mode=engine --preset=default --suite=single
build/bin/sqlengine_bench --mode=db --preset=default --suite=parquet \
  --report=/tmp/parquet_db.json
```
