# Storage-independent vector build optimizations

Measured on 2026-12-01 (Asia/Shanghai). This report covers the standalone PR
against `iaojnh/zvec:main`; it does not reuse BufferPool performance numbers.

## Source revisions

- Baseline: `2b1e274d65303e3c870c8180a557948fa9a51cf3` (main).
- Measured production code: `1c57832af4984fe52949100812a05faca5396dd8`. Later commits add this report only.
- Baseline extension SHA-256: `ebb10e995bec52b6566e62a00071b2c8a683912319ebfe3016f43db01c50b8ff`.
- Candidate extension SHA-256: `2d69f318806b30ef19082df7abcaf52082053d475abf5e6023519058c72e94e9`.

## Retained changes

| Area | Change and constraint |
| --- | --- |
| Flat batch lookup | Inline metadata for up to 128 requests, dynamic fallback for larger batches; retain one owner for repeated segment IDs with a bounded 32-slot cache. Preserve request order and duplicate keys. |
| Flat directory | Shared locks for existing entries and clones; lazy loads and appends use exclusive locks and recheck after releasing the read lock. Payload reads happen outside the directory lock. |
| RaBitQ construction | Reuse search-local keys, candidate IDs, blocks, distances and pointers. Release previous payload owners before the next expansion. Keep main's existing std::vector provider interface. Preserve read/allocation failures through the context error path. |
| Sparse HNSW | Remove duplicate prefetch reads and compatibility copies; reuse the pruning candidate payload while retaining at most two payloads; release them before graph writes. Use RAII for reverse-link locks. |
| Immutable build source | An operation-bound pointer table borrows addresses from the existing StableVectorHolder iterator capability. Only private/sealed immutable FP32 sources qualify. The optional table uses budget admission; unsupported layouts or allocation refusal retain ordinary provider reads. Join build workers before deactivation and release the table/lifetime lease. |
| Iterator errors | Flat iterators expose failed block reads through the existing status() interface, so preparing a stable source cannot treat an I/O error as a normal end. |
| KMeans assignment | Replace the NaN-aware min_element reduction with direct strict minimum updates. Preserve first-center ties, NaNs, signed zeros and infinities; no distance formula or precision change. |
| RaBitQ query | Reuse candidate-ID scratch within a query. No resident-page query capability or page-pinning path is introduced. |

This PR does not change index formats, public index parameters, third-party
code, BufferPool storage implementations, resident-page interfaces, or
BufferPool-only bulk construction. Main already directly borrows mmap records;
the master branch's snapshot-arena changes are not needed for that path. The
master-only compact positional directory is not substituted for main's existing
location table.

## Measurement boundaries

- Apple M3 / macOS arm64, Release/O3, Python 3.10.20, NumPy 2.2.6.
- Every build uses a fresh process and collection, mmap storage, four optimize/query threads, an 8,192 MiB memory limit and insert batches of 512.
- Timed interval: create + public Python insert conversion/native insert + flush + optimize + close. Vector/Doc preparation and correctness checks are excluded.
- Three before/after pairs per case; reverse version order in the second round. No compilation, native tests, profiling or other benchmark workers overlap the formal timings.
- Values below are medians of whole-build elapsed seconds. No OS-cache flush was performed. These results do not establish cold-disk or cross-platform throughput.
- The ordinary HNSW control's small difference is not claimed as a stable gain. Different freshly built ANN graphs can vary because their build seeds and insertion order are not fixed.

## Construction results

| mmap scenario | Before / s | After / s | Time reduction | Faster pairs |
| --- | ---: | ---: | ---: | ---: |
| COHERE 10K x 768 / DiskANN / Cosine | 24.0779 | 7.4706 | 68.97% | 3/3 |
| Clustered 10K x 128 / HNSW-RaBitQ / L2 | 2.1104 | 0.9145 | 56.67% | 3/3 |
| Sparse 10K / HNSW / IP | 5.1036 | 4.7344 | 7.23% | 3/3 |
| Clustered 10K x 128 / HNSW / L2 (control) | 0.7650 | 0.7551 | 1.28% | 2/3 |

## Inputs and defaults

- COHERE: `cohere_train_vector_10k.zvec.vecs`, 10,000 FP32 vectors, 768 dimensions, fixed dense-data offset 4295; file SHA-256 `403c28205f11d47f1a4e11fc4886f52cbe10dc7986cdc5f5ef8cb081e19d544d`. DiskANN max_degree=100, list_size=50, automatic PQ chunks; Cosine.
- Clustered: NumPy default_rng(20261128), 256 standard-normal centers in 128 dimensions, row i uses center i % 256 plus standard-normal FP32 noise times 0.25. HNSW m=50, ef_construction=500; RaBitQ 7 bits, 16 centroids, automatic samples; L2.
- Sparse: 10,000 rows, vocabulary 16384, 32 distinct random indices per row; weights uniform in [0.1, 1), converted to FP32 and L2-normalized; default_rng(20261128). HNSW m=50, ef_construction=500; IP.
- Held-out dense queries: 100 COHERE test queries or clustered queries with seed 20261129. Default top-k=50; defaults otherwise. Ground truth uses original FP32 vectors.

## Raw build trials

Rows preserve trial order, including every measurement; units are seconds.

| Scenario | Before r0, r1, r2 | After r0, r1, r2 |
| --- | --- | --- |
| COHERE 10K x 768 / DiskANN / Cosine | 24.853860, 24.051692, 24.077892 | 7.470591, 7.453264, 7.694012 |
| Clustered 10K x 128 / HNSW-RaBitQ / L2 | 2.110417, 2.036069, 2.195643 | 0.877375, 0.983708, 0.914542 |
| Sparse 10K / HNSW / IP | 5.103604, 5.527896, 5.095444 | 4.856810, 4.734377, 4.670588 |
| Clustered 10K x 128 / HNSW / L2 (control) | 0.764964, 0.754719, 0.811543 | 0.755135, 0.787708, 0.753201 |

## Correctness and native tests

- All clustered/sparse build workers verified document count, index completeness, self-match queries and successful close/reopen.
- Both binaries queried the same persisted before and after DiskANN/RaBitQ graphs. All 400 ordered top-50 result lists matched exactly. This checks query behavior independently of random rebuild differences.
- Recall samples below use one before and one after graph per dense scenario and 100 independent queries, outside timing. They are a sample, not a proof of identical recall across rebuilt graphs.

| Scenario / graph | Recall@10 | Recall@50 |
| --- | ---: | ---: |
| cohere / diskann / before | 100.00% | 100.00% |
| cohere / diskann / after | 100.00% | 100.00% |
| cluster / hnsw_rabitq / before | 94.50% | 99.14% |
| cluster / hnsw_rabitq / after | 95.00% | 99.14% |

| Native target | Passed | Skipped | Failed |
| --- | ---: | ---: | ---: |
| immutable_build_provider_test | 3 | 0 | 0 |
| hnsw_sparse_read_reuse_test | 3 | 0 | 0 |
| turbo_kmeans_test | 19 | 0 | 0 |
| hnsw_turbo_index_test | 169 | 0 | 0 |
| flat_streamer_test | 29 | 1 | 0 |
| hnsw_rabitq_streamer_test | 10 | 0 | 0 |

Total: **233 passed, 1 existing skip, zero failures**. The skip is FlatStreamerTest.TestMaxIndexSize.

The new tests cover batch sizes 0/128/129/300, reordered and duplicate keys,
segment-owner cache collisions, concurrent append/batch reads, stable iterator
addresses, unsupported/non-positional/truncated sources, read errors,
deactivation fallback, sparse payload ownership and release-before-write,
failed neighbor reads, and KMeans NaN/tie behavior. Files pass main's
clang-format 18.1.8 configuration and git diff --check.

## Reproduction

Build both revisions with the same Release configuration and separate Python
packages/extensions. Use the same dataset files, memory/thread settings and
fresh collection paths. At the public Collection API, use this timing sequence:

```python
zvec.init(memory_limit_mb=8192, query_threads=4, optimize_threads=4)
# Prepare the vectors and zvec.Doc instances before starting the timer.
# Use default index parameters with the metric specified in the input table.
start = time.perf_counter()
collection = zvec.create_and_open(
    path=fresh_path, schema=schema,
    option=zvec.CollectionOption(enable_mmap=True),
)
for offset in range(0, len(docs), 512):
    statuses = collection.insert(docs[offset:offset + 512])
    assert all(status.ok() for status in statuses)
collection.flush()
collection.optimize(zvec.OptimizeOption(concurrency=4))
# Check count/completeness and query correctness outside the timed phases.
collection.close()
wall_seconds = time.perf_counter() - start
```

The measurements above sum separate phase timers so the correctness checks
between optimize and close are excluded. Repeat each version three times in
fresh processes, alternating order; take medians. Set OPENBLAS_NUM_THREADS=1 and
VECLIB_MAXIMUM_THREADS=4 for data preparation/ground truth. The repository's
local_builder/recall/bench chain measures core-level tools; its times should not
be compared directly to these Collection-level totals.

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_PYTHON_BINDINGS=ON
cmake --build build --target _zvec flat_streamer_test hnsw_rabitq_streamer_test hnsw_sparse_read_reuse_test immutable_build_provider_test turbo_kmeans_test hnsw_turbo_index_test -j 6
```

Run each native executable from the build directory. The local validation is
macOS arm64 only. Linux/Windows/mobile CI, constrained-memory throughput,
100K+ scale performance and statistically established query speedups are not
claimed by this standalone report.
