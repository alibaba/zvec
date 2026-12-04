# Numeric inverted-index benchmark report

- Run: `zvec-main938-replay.IDKaZD`
- Status: passed
- Started: 2026-12-03T18:59:17.097061+00:00

- Revision: `3a3cd8e5b59475d75277fa3df64b30561068c9d6`

## Environment

| Platform | Target architecture | Compiler | `__cplusplus` | Hardware threads |
| --- | --- | --- | --- | --- |
| macOS | arm64 | Clang 21.0.0 (clang-2100.3.34.2) | 201703 | 11 |

## Comparison with main

Apple Clang 21 Release on macOS ARM64. Main is `d0e3124db`. The PR revision is `7224ee4194c1b1c7f2c7f2cc18a8f2fe3733701e`.

Completed 72 of 72 workloads. For each workload both revisions built fresh indexes from the same 10,000,000-document input. Both indexes passed full DocID verification for every input. Every query received three alternating pairs of 100 ms samples. Queries flagged above 10%, the four endpoint cases, and previously confirmed regressions received six 220 ms pairs. Candidates still above 10% received six 450 ms pairs.

### Query results

| Query path | Comparisons | Median paired latency change | Geometric mean speedup | More than 10% faster | Screened above 10% slower |
| --- | ---: | ---: | ---: | ---: | ---: |
| All queries | 1464 | -16.2% | 2.405× | 755 | 39 |
| All range queries | 1008 | -62.4% | 3.529× | 730 | 18 |
| Prefix add or subtract | 675 | -77.2% | 5.862× | 666 | 7 |
| Direct scan with sparse union | 34 | -28.6% | 1.356× | 25 | 0 |
| Other direct scan | 299 | -0.0% | 1.251× | 39 | 11 |
| Non-range | 456 | -0.6% | 1.030× | 25 | 21 |

### Confirmed query regressions

| Workload | Query | Main (µs) | #938 (µs) | Wall time | Thread CPU | PR plan | Evidence |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| W21 | `is_null` | 43.50 | 47.65 | +15.7% | +9.2% | Non-range | The follow-up on the retained PR index measured +1.3% against the baseline copy path. |
| W25 | `gt_q01` | 16.39 | 60.90 | +243.1% | +250.7% | Prefix subtract | The selected prefix plan adds work. Removing prefix candidates reduced latency by 70.1% on the same index. |
| W25 | `lt_q99` | 20.20 | 73.39 | +253.0% | +266.1% | Prefix add | The selected prefix plan adds work. Removing prefix candidates reduced latency by 75.3% on the same index. |
| W31 | `lt_q99` | 20.24 | 52.35 | +150.9% | +151.0% | Prefix add | The selected prefix plan adds work. Removing prefix candidates reduced latency by 60.4% on the same index. |
| W43 | `lt_q99` | 27.49 | 85.94 | +213.1% | +213.5% | Prefix add | The selected prefix plan adds work. Removing prefix candidates reduced latency by 72.3% on the same index. |
| W57 | `is_null` | 28.16 | 30.91 | +11.4% | +11.4% | Non-range | The follow-up on the retained PR index measured +6.8% against the baseline copy path. |
| W61 | `gt_q01` | 12.93 | 45.52 | +250.9% | +250.7% | Prefix subtract | The selected prefix plan adds work. Removing prefix candidates reduced latency by 73.3% on the same index. |
| W61 | `lt_q99` | 13.12 | 51.81 | +295.9% | +295.6% | Prefix add | The selected prefix plan adds work. Removing prefix candidates reduced latency by 75.7% on the same index. |
| W67 | `gt_q01` | 17.25 | 51.33 | +200.9% | +201.5% | Prefix subtract | The selected prefix plan adds work. Removing prefix candidates reduced latency by 68.6% on the same index. |

Nine queries exceeded 10% during the 450 ms confirmation. Seven were attributed to prefix plan selection. The remaining two `IS NULL` cases received a same-index follow-up.

### Previous regression recheck

All 24 cases above 10% on `3c25250ca` were rerun on `7224ee419`. 17 came in under the threshold on recheck. The 7 that persisted are the prefix-selection cases in the confirmation table. W43 `lt_q99` is the only confirmed query regression from W37 through W54.

### Direct-scan complement cost follow-up

This follow-up compares the working-tree planner fix with `7224ee419` and main on the same sealed PR-built indexes. Each case used eight interleaved 250 ms rounds. Full DocID results matched before timing. The revised estimator applies when a direct scan complements complete range buckets and the range buckets cover the full DocID domain.

| Workload | Query | Main (µs) | Before fix (µs) | After fix (µs) | After vs main |
| --- | --- | ---: | ---: | ---: | ---: |
| W25 | `gt_q01` | 12.52 | 43.43 | 11.63 | -6.1% |
| W25 | `lt_q99` | 12.55 | 49.13 | 11.92 | -5.1% |
| W31 | `lt_q99` | 15.79 | 36.00 | 15.05 | -3.8% |
| W43 | `lt_q99` | 21.99 | 75.64 | 21.09 | -4.0% |
| W61 | `gt_q01` | 12.39 | 43.69 | 11.64 | -5.8% |
| W61 | `lt_q99` | 12.68 | 49.11 | 12.05 | -5.1% |
| W67 | `gt_q01` | 17.29 | 49.56 | 16.65 | -3.9% |

The percentage column uses the median of the paired latency ratios. The seven endpoint cases selected direct scans with complement after the fix.

W12 and W65 kept their `q11` and `q77` plans. In those eight comparisons, the changes against `7224ee419` ranged from -1.0% to +0.4%. The 10-million-record plan comparison covered all 57 candidates that could switch plans under the revised estimate. Only the seven endpoints in the table switched. All 1,008 range plans in the 100,000-record matrix matched the original plans.

### IS NULL follow-up

For W21 and W57, main and #938 stored byte-identical copies of the 1,254,608-byte NULL bitmap. Each binary read the retained PR-built index in eight interleaved rounds with 500 ms per case. The prefix-load control used the same binary with only prefix loading at index open disabled. The bitmap-sharing control used the independent `9fb097245` branch. All four arms returned the same match counts.

| Workload | Baseline copy (µs) | PR with prefix load (µs) | PR with prefix load disabled (µs) | Shared bitmap (µs) | PR vs baseline copy |
| --- | ---: | ---: | ---: | ---: | ---: |
| W21 | 27.979 | 27.918 | 27.762 | 0.154 | +1.3% |
| W57 | 26.881 | 28.784 | 26.927 | 0.150 | +6.8% |

Both follow-up ratios were below 10%. Loading prefixes at open increased the median paired W57 `IS NULL` latency by 6.9% in the single-binary control. W21 was effectively flat at +0.2%. The shared-bitmap figures measure the separate optimization.

### Build costs

| Metric | Median paired change | Main median | #938 median | Workloads above 10% |
| --- | ---: | ---: | ---: | ---: |
| Build time | +1.6% | 11.17 s | 11.47 s | 15 |
| Insert time | -0.2% | 8.57 s | 8.61 s | 5 |
| Seal and optimize | +39.0% | 0.97 s | 1.13 s | 56 |
| Index size | +26.8% | 49.08 MiB | 65.54 MiB | 50 |
| Peak build RSS | +38.6% | 60.13 MiB | 97.38 MiB | 62 |

### W07 seal-time compaction control

The full comparison uses one fresh build per revision and workload. For W07, two additional pairs built the same input with `3c25250ca` and `7224ee419` in alternating order. The two builders differ in the seal-time `TERMS` compaction.

| Pair | Insert off (s) | Insert on (s) | Seal off (s) | Seal on (s) | Total off (s) | Total on (s) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 5.86 | 5.99 | 28.89 | 52.03 | 34.74 | 58.02 |
| 2 | 5.77 | 5.68 | 28.39 | 52.15 | 34.15 | 57.83 |

Both pairs went from 42 `TERMS` SSTs and 9,976,712 merge operands to 3 SSTs and 0 operands. Forced compaction added about 23–24 seconds to seal, while insert timings stayed within 0.14 seconds per pair.

## Prefix correction validation on 2026-12-02

Apple Clang 21 Release on macOS ARM64. Compared main (d0e3124db), the split PR (c3faafd14), and the restored PR (3c25250ca). Three binaries queried the same sealed indexes. Each case used six alternating rounds, with 10 ms warmup and at least 180 ms of measurement per round.

The verifier compared the complete DocID sets for every input across these eight workloads.

| Documents | Workload | Case | Main (µs) | Split PR (µs) | Restored PR (µs) | Restored PR vs main |
| ---: | --- | --- | ---: | ---: | ---: | ---: |
| 10,000,000 | W12 | lt_q11 | 2271.30 | 4550.12 | 1661.58 | -29.0% |
| 10,000,000 | W65 | gt_q11 | 1043.46 | 1820.46 | 331.62 | -67.9% |
| 10,000,000 | W06 | lt_q11 | 2244.80 | 2818.73 | 1657.36 | -27.8% |
| 10,000,000 | W06 | gt_q11 | 3391.18 | 3974.53 | 2714.46 | -18.4% |
| 10,000,000 | W18 | lt_q11 | 2266.11 | 2912.84 | 1798.32 | -23.3% |
| 100,000 | W12 | lt_q11 | 18.33 | 44.30 | 11.36 | -38.2% |
| 100,000 | W36 | lt_q11 | 16.11 | 29.64 | 10.69 | -31.4% |
| 100,000 | W36 | gt_q11 | 26.83 | 34.63 | 20.46 | -21.2% |
| 100,000 | W48 | lt_q11 | 20.22 | 47.98 | 11.11 | -45.3% |
| 100,000 | W72 | lt_q11 | 15.78 | 29.99 | 10.49 | -30.5% |

W12 combines eight bucket subtractions before normalizing the result bitmap. W65 removes five complete buckets and restores the matching boundary postings. The split PR used fourteen complete bucket additions for W65.

## W21 seal-time TERMS compaction validation on 2026-12-02

Apple Clang 21 Release on macOS ARM64. W21 used 10,000,000 int32 documents with `hotspot_moderate` distribution, `0_to_type_max` range, ascending order, and 50% nulls. All three indexes were built from the same input and passed full DocID verification. The on and off indexes were queried with the same `7224ee419` binary.

| Index builder | `TERMS` SSTs | Merge operands in `TERMS` SSTs |
| --- | ---: | ---: |
| main (`d0e3124db`) | 7 | 468,770 |
| Compaction off (`3c25250ca`) | 7 | 468,770 |
| Compaction on (`7224ee419`) | 1 | 0 |

The table reports median wall time over eight interleaved rounds with at least 600 ms per case per round. The last column uses the median of the paired latency ratios.

| Query | Main (µs) | Compaction off (µs) | Compaction on (µs) | On vs off |
| --- | ---: | ---: | ---: | ---: |
| `eq_cold` | 1.55 | 1.52 | 0.69 | -54.1% |
| `gt_q90` | 133.85 | 135.06 | 134.94 | -2.7% |
| `lt_q90` | 233.38 | 149.24 | 142.23 | -1.3% |

The initial 300 ms comparison measured a 10.9% wall-time increase for `gt_q90` with compaction enabled and a 2.1% increase in thread CPU time. The 600 ms recheck measured decreases of 2.7% and 2.1%, respectively. The `q90` slowdown did not recur on this first build.

Two further uncompacted builds reproduced the slowdown, with both `q90` cases taking 3.3–3.6 ms. We copied the second slow index and compacted only `value$TERMS`. The other column families' SSTs matched by file name and SHA-256. The query binary, range plans, and full DocID sets matched between the two indexes. `TERMS` went from 10 SSTs and 1,552,784 merge operands to 1 SST and 0 merge operands.

| Query | Original slow index (µs) | Same index after TERMS compaction (µs) | Speedup |
| --- | ---: | ---: | ---: |
| `eq_cold` | 2.49 | 0.74 | 3.35× |
| `gt_q90` | 2972.26 | 134.80 | 22.05× |
| `lt_q90` | 3134.58 | 153.42 | 20.43× |

The slow-index comparison used six alternating rounds and a 400 ms measurement window. The result isolates the slowdown to the physical `TERMS` layout. Compaction reduced the SST count and materialized merge operands in the same operation.

| Alternating build pair | Seal off (s) | Seal on (s) | Total build off (s) | Total build on (s) |
| --- | ---: | ---: | ---: | ---: |
| 1 | 6.23 | 14.07 | 10.86 | 18.72 |
| 2 | 7.75 | 11.55 | 13.16 | 16.21 |

## Workloads

Query repetitions per workload: 3

| Workload | Data type | Distribution | Documents | Value range | Order | NULL |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | int32 | uniform | 10,000,000 | 0_to_30000 | ascending | 0.00% |
| 2 | int32 | uniform | 10,000,000 | 0_to_30000 | ascending | 10.00% |
| 3 | int32 | uniform | 10,000,000 | 0_to_30000 | ascending | 50.00% |
| 4 | int32 | uniform | 10,000,000 | 0_to_30000 | shuffled | 0.00% |
| 5 | int32 | uniform | 10,000,000 | 0_to_30000 | shuffled | 10.00% |
| 6 | int32 | uniform | 10,000,000 | 0_to_30000 | shuffled | 50.00% |
| 7 | int32 | uniform | 10,000,000 | 0_to_type_max | ascending | 0.00% |
| 8 | int32 | uniform | 10,000,000 | 0_to_type_max | ascending | 10.00% |
| 9 | int32 | uniform | 10,000,000 | 0_to_type_max | ascending | 50.00% |
| 10 | int32 | uniform | 10,000,000 | 0_to_type_max | shuffled | 0.00% |
| 11 | int32 | uniform | 10,000,000 | 0_to_type_max | shuffled | 10.00% |
| 12 | int32 | uniform | 10,000,000 | 0_to_type_max | shuffled | 50.00% |
| 13 | int32 | hotspot_moderate | 10,000,000 | 0_to_30000 | ascending | 0.00% |
| 14 | int32 | hotspot_moderate | 10,000,000 | 0_to_30000 | ascending | 10.00% |
| 15 | int32 | hotspot_moderate | 10,000,000 | 0_to_30000 | ascending | 50.00% |
| 16 | int32 | hotspot_moderate | 10,000,000 | 0_to_30000 | shuffled | 0.00% |
| 17 | int32 | hotspot_moderate | 10,000,000 | 0_to_30000 | shuffled | 10.00% |
| 18 | int32 | hotspot_moderate | 10,000,000 | 0_to_30000 | shuffled | 50.00% |
| 19 | int32 | hotspot_moderate | 10,000,000 | 0_to_type_max | ascending | 0.00% |
| 20 | int32 | hotspot_moderate | 10,000,000 | 0_to_type_max | ascending | 10.00% |
| 21 | int32 | hotspot_moderate | 10,000,000 | 0_to_type_max | ascending | 50.00% |
| 22 | int32 | hotspot_moderate | 10,000,000 | 0_to_type_max | shuffled | 0.00% |
| 23 | int32 | hotspot_moderate | 10,000,000 | 0_to_type_max | shuffled | 10.00% |
| 24 | int32 | hotspot_moderate | 10,000,000 | 0_to_type_max | shuffled | 50.00% |
| 25 | int32 | hotspot_extreme | 10,000,000 | 0_to_30000 | ascending | 0.00% |
| 26 | int32 | hotspot_extreme | 10,000,000 | 0_to_30000 | ascending | 10.00% |
| 27 | int32 | hotspot_extreme | 10,000,000 | 0_to_30000 | ascending | 50.00% |
| 28 | int32 | hotspot_extreme | 10,000,000 | 0_to_30000 | shuffled | 0.00% |
| 29 | int32 | hotspot_extreme | 10,000,000 | 0_to_30000 | shuffled | 10.00% |
| 30 | int32 | hotspot_extreme | 10,000,000 | 0_to_30000 | shuffled | 50.00% |
| 31 | int32 | hotspot_extreme | 10,000,000 | 0_to_type_max | ascending | 0.00% |
| 32 | int32 | hotspot_extreme | 10,000,000 | 0_to_type_max | ascending | 10.00% |
| 33 | int32 | hotspot_extreme | 10,000,000 | 0_to_type_max | ascending | 50.00% |
| 34 | int32 | hotspot_extreme | 10,000,000 | 0_to_type_max | shuffled | 0.00% |
| 35 | int32 | hotspot_extreme | 10,000,000 | 0_to_type_max | shuffled | 10.00% |
| 36 | int32 | hotspot_extreme | 10,000,000 | 0_to_type_max | shuffled | 50.00% |
| 37 | int64 | uniform | 10,000,000 | 0_to_30000 | ascending | 0.00% |
| 38 | int64 | uniform | 10,000,000 | 0_to_30000 | ascending | 10.00% |
| 39 | int64 | uniform | 10,000,000 | 0_to_30000 | ascending | 50.00% |
| 40 | int64 | uniform | 10,000,000 | 0_to_30000 | shuffled | 0.00% |
| 41 | int64 | uniform | 10,000,000 | 0_to_30000 | shuffled | 10.00% |
| 42 | int64 | uniform | 10,000,000 | 0_to_30000 | shuffled | 50.00% |
| 43 | int64 | uniform | 10,000,000 | 0_to_type_max | ascending | 0.00% |
| 44 | int64 | uniform | 10,000,000 | 0_to_type_max | ascending | 10.00% |
| 45 | int64 | uniform | 10,000,000 | 0_to_type_max | ascending | 50.00% |
| 46 | int64 | uniform | 10,000,000 | 0_to_type_max | shuffled | 0.00% |
| 47 | int64 | uniform | 10,000,000 | 0_to_type_max | shuffled | 10.00% |
| 48 | int64 | uniform | 10,000,000 | 0_to_type_max | shuffled | 50.00% |
| 49 | int64 | hotspot_moderate | 10,000,000 | 0_to_30000 | ascending | 0.00% |
| 50 | int64 | hotspot_moderate | 10,000,000 | 0_to_30000 | ascending | 10.00% |
| 51 | int64 | hotspot_moderate | 10,000,000 | 0_to_30000 | ascending | 50.00% |
| 52 | int64 | hotspot_moderate | 10,000,000 | 0_to_30000 | shuffled | 0.00% |
| 53 | int64 | hotspot_moderate | 10,000,000 | 0_to_30000 | shuffled | 10.00% |
| 54 | int64 | hotspot_moderate | 10,000,000 | 0_to_30000 | shuffled | 50.00% |
| 55 | int64 | hotspot_moderate | 10,000,000 | 0_to_type_max | ascending | 0.00% |
| 56 | int64 | hotspot_moderate | 10,000,000 | 0_to_type_max | ascending | 10.00% |
| 57 | int64 | hotspot_moderate | 10,000,000 | 0_to_type_max | ascending | 50.00% |
| 58 | int64 | hotspot_moderate | 10,000,000 | 0_to_type_max | shuffled | 0.00% |
| 59 | int64 | hotspot_moderate | 10,000,000 | 0_to_type_max | shuffled | 10.00% |
| 60 | int64 | hotspot_moderate | 10,000,000 | 0_to_type_max | shuffled | 50.00% |
| 61 | int64 | hotspot_extreme | 10,000,000 | 0_to_30000 | ascending | 0.00% |
| 62 | int64 | hotspot_extreme | 10,000,000 | 0_to_30000 | ascending | 10.00% |
| 63 | int64 | hotspot_extreme | 10,000,000 | 0_to_30000 | ascending | 50.00% |
| 64 | int64 | hotspot_extreme | 10,000,000 | 0_to_30000 | shuffled | 0.00% |
| 65 | int64 | hotspot_extreme | 10,000,000 | 0_to_30000 | shuffled | 10.00% |
| 66 | int64 | hotspot_extreme | 10,000,000 | 0_to_30000 | shuffled | 50.00% |
| 67 | int64 | hotspot_extreme | 10,000,000 | 0_to_type_max | ascending | 0.00% |
| 68 | int64 | hotspot_extreme | 10,000,000 | 0_to_type_max | ascending | 10.00% |
| 69 | int64 | hotspot_extreme | 10,000,000 | 0_to_type_max | ascending | 50.00% |
| 70 | int64 | hotspot_extreme | 10,000,000 | 0_to_type_max | shuffled | 0.00% |
| 71 | int64 | hotspot_extreme | 10,000,000 | 0_to_type_max | shuffled | 10.00% |
| 72 | int64 | hotspot_extreme | 10,000,000 | 0_to_type_max | shuffled | 50.00% |

### Observed dataset statistics

| Workload | NULL documents | Distinct non-NULL values | Min value | Max value | Documents per non-NULL value (min / p50 / p95 / max) |
| --- | --- | --- | --- | --- | --- |
| 1 | 0 | 30,000 | 0 | 29,999 | 264 / 333 / 364 / 417 |
| 2 | 1,000,000 | 30,000 | 0 | 29,999 | 240 / 300 / 329 / 379 |
| 3 | 5,000,000 | 30,000 | 0 | 29,999 | 120 / 166 / 188 / 217 |
| 4 | 0 | 30,000 | 0 | 29,999 | 264 / 333 / 364 / 417 |
| 5 | 1,000,000 | 30,000 | 0 | 29,999 | 240 / 300 / 329 / 379 |
| 6 | 5,000,000 | 30,000 | 0 | 29,999 | 120 / 166 / 188 / 217 |
| 7 | 0 | 9,976,712 | 153 | 2,147,482,812 | 1 / 1 / 1 / 3 |
| 8 | 1,000,000 | 8,981,163 | 224 | 2,147,482,812 | 1 / 1 / 1 / 3 |
| 9 | 5,000,000 | 4,994,152 | 224 | 2,147,482,812 | 1 / 1 / 1 / 3 |
| 10 | 0 | 9,976,712 | 153 | 2,147,482,812 | 1 / 1 / 1 / 3 |
| 11 | 1,000,000 | 8,981,163 | 224 | 2,147,482,812 | 1 / 1 / 1 / 3 |
| 12 | 5,000,000 | 4,994,152 | 224 | 2,147,482,812 | 1 / 1 / 1 / 3 |
| 13 | 0 | 30,000 | 0 | 29,999 | 131 / 187 / 1,665 / 1,808 |
| 14 | 1,000,000 | 30,000 | 0 | 29,999 | 116 / 168 / 1,500 / 1,634 |
| 15 | 5,000,000 | 30,000 | 0 | 29,999 | 57 / 94 / 832 / 930 |
| 16 | 0 | 30,000 | 0 | 29,999 | 131 / 187 / 1,665 / 1,808 |
| 17 | 1,000,000 | 30,000 | 0 | 29,999 | 116 / 168 / 1,500 / 1,634 |
| 18 | 5,000,000 | 30,000 | 0 | 29,999 | 57 / 94 / 832 / 930 |
| 19 | 0 | 4,997,180 | 519 | 2,147,483,054 | 1 / 1 / 1 / 1,808 |
| 20 | 1,000,000 | 4,498,357 | 519 | 2,147,483,054 | 1 / 1 / 1 / 1,634 |
| 21 | 5,000,000 | 2,501,519 | 434 | 2,147,483,052 | 1 / 1 / 1 / 930 |
| 22 | 0 | 4,997,180 | 519 | 2,147,483,054 | 1 / 1 / 1 / 1,808 |
| 23 | 1,000,000 | 4,498,357 | 519 | 2,147,483,054 | 1 / 1 / 1 / 1,634 |
| 24 | 5,000,000 | 2,501,519 | 434 | 2,147,483,052 | 1 / 1 / 1 / 930 |
| 25 | 0 | 30,000 | 0 | 29,999 | 14 / 34 / 44 / 30,457 |
| 26 | 1,000,000 | 30,000 | 0 | 29,999 | 9 / 30 / 40 / 27,406 |
| 27 | 5,000,000 | 30,000 | 0 | 29,999 | 3 / 17 / 24 / 15,275 |
| 28 | 0 | 30,000 | 0 | 29,999 | 14 / 34 / 44 / 30,457 |
| 29 | 1,000,000 | 30,000 | 0 | 29,999 | 9 / 30 / 40 / 27,406 |
| 30 | 5,000,000 | 30,000 | 0 | 29,999 | 3 / 17 / 24 / 15,275 |
| 31 | 0 | 1,000,058 | 1,314 | 2,147,481,018 | 1 / 1 / 1 / 30,457 |
| 32 | 1,000,000 | 900,116 | 1,832 | 2,147,481,162 | 1 / 1 / 1 / 27,406 |
| 33 | 5,000,000 | 500,235 | 9,438 | 2,147,475,136 | 1 / 1 / 1 / 15,275 |
| 34 | 0 | 1,000,058 | 1,314 | 2,147,481,018 | 1 / 1 / 1 / 30,457 |
| 35 | 1,000,000 | 900,116 | 1,832 | 2,147,481,162 | 1 / 1 / 1 / 27,406 |
| 36 | 5,000,000 | 500,235 | 9,438 | 2,147,475,136 | 1 / 1 / 1 / 15,275 |
| 37 | 0 | 30,000 | 0 | 29,999 | 264 / 333 / 364 / 417 |
| 38 | 1,000,000 | 30,000 | 0 | 29,999 | 240 / 300 / 329 / 379 |
| 39 | 5,000,000 | 30,000 | 0 | 29,999 | 120 / 166 / 188 / 217 |
| 40 | 0 | 30,000 | 0 | 29,999 | 264 / 333 / 364 / 417 |
| 41 | 1,000,000 | 30,000 | 0 | 29,999 | 240 / 300 / 329 / 379 |
| 42 | 5,000,000 | 30,000 | 0 | 29,999 | 120 / 166 / 188 / 217 |
| 43 | 0 | 10,000,000 | 361,440,557,135 | 9,223,371,150,062,733,241 | 1 / 1 / 1 / 1 |
| 44 | 1,000,000 | 9,000,000 | 361,440,557,135 | 9,223,371,150,062,733,241 | 1 / 1 / 1 / 1 |
| 45 | 5,000,000 | 5,000,000 | 813,614,121,317 | 9,223,369,887,276,145,159 | 1 / 1 / 1 / 1 |
| 46 | 0 | 10,000,000 | 361,440,557,135 | 9,223,371,150,062,733,241 | 1 / 1 / 1 / 1 |
| 47 | 1,000,000 | 9,000,000 | 361,440,557,135 | 9,223,371,150,062,733,241 | 1 / 1 / 1 / 1 |
| 48 | 5,000,000 | 5,000,000 | 813,614,121,317 | 9,223,369,887,276,145,159 | 1 / 1 / 1 / 1 |
| 49 | 0 | 30,000 | 0 | 29,999 | 131 / 187 / 1,665 / 1,808 |
| 50 | 1,000,000 | 30,000 | 0 | 29,999 | 116 / 168 / 1,500 / 1,634 |
| 51 | 5,000,000 | 30,000 | 0 | 29,999 | 57 / 94 / 832 / 930 |
| 52 | 0 | 30,000 | 0 | 29,999 | 131 / 187 / 1,665 / 1,808 |
| 53 | 1,000,000 | 30,000 | 0 | 29,999 | 116 / 168 / 1,500 / 1,634 |
| 54 | 5,000,000 | 30,000 | 0 | 29,999 | 57 / 94 / 832 / 930 |
| 55 | 0 | 5,003,000 | 361,440,560,135 | 9,223,371,150,062,739,241 | 1 / 1 / 1 / 1,808 |
| 56 | 1,000,000 | 4,503,000 | 361,440,560,135 | 9,223,371,150,062,739,241 | 1 / 1 / 1 / 1,634 |
| 57 | 5,000,000 | 2,503,000 | 7,718,354,480,777 | 9,223,369,887,276,151,159 | 1 / 1 / 1 / 930 |
| 58 | 0 | 5,003,000 | 361,440,560,135 | 9,223,371,150,062,739,241 | 1 / 1 / 1 / 1,808 |
| 59 | 1,000,000 | 4,503,000 | 361,440,560,135 | 9,223,371,150,062,739,241 | 1 / 1 / 1 / 1,634 |
| 60 | 5,000,000 | 2,503,000 | 7,718,354,480,777 | 9,223,369,887,276,151,159 | 1 / 1 / 1 / 930 |
| 61 | 0 | 30,000 | 0 | 29,999 | 14 / 34 / 44 / 30,457 |
| 62 | 1,000,000 | 30,000 | 0 | 29,999 | 9 / 30 / 40 / 27,406 |
| 63 | 5,000,000 | 30,000 | 0 | 29,999 | 3 / 17 / 24 / 15,275 |
| 64 | 0 | 30,000 | 0 | 29,999 | 14 / 34 / 44 / 30,457 |
| 65 | 1,000,000 | 30,000 | 0 | 29,999 | 9 / 30 / 40 / 27,406 |
| 66 | 5,000,000 | 30,000 | 0 | 29,999 | 3 / 17 / 24 / 15,275 |
| 67 | 0 | 1,000,300 | 868,398,645,857 | 9,223,366,931,315,839,758 | 1 / 1 / 1 / 30,457 |
| 68 | 1,000,000 | 900,300 | 1,003,939,225,086 | 9,223,358,153,180,778,701 | 1 / 1 / 1 / 27,406 |
| 69 | 5,000,000 | 500,300 | 8,846,065,407,999 | 9,223,361,364,700,233,604 | 1 / 1 / 1 / 15,275 |
| 70 | 0 | 1,000,300 | 868,398,645,857 | 9,223,366,931,315,839,758 | 1 / 1 / 1 / 30,457 |
| 71 | 1,000,000 | 900,300 | 1,003,939,225,086 | 9,223,358,153,180,778,701 | 1 / 1 / 1 / 27,406 |
| 72 | 5,000,000 | 500,300 | 8,846,065,407,999 | 9,223,361,364,700,233,604 | 1 / 1 / 1 / 15,275 |

## Build

Fresh index builds per workload: 1

| Workload | Insert (s) | Optimize (s) | Total (s) | Index (MiB) | Peak RSS (MiB) | Final RSS (MiB) |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 11.05 | 0.26 | 11.31 | 28.70 | 49.70 | 49.70 |
| 2 | 10.09 | 0.18 | 10.26 | 36.19 | 85.28 | 85.28 |
| 3 | 5.38 | 0.21 | 5.59 | 25.39 | 80.14 | 80.14 |
| 4 | 11.27 | 1.56 | 12.84 | 89.42 | 123.88 | 123.88 |
| 5 | 8.89 | 1.42 | 10.31 | 85.60 | 140.88 | 140.88 |
| 6 | 5.14 | 1.38 | 6.53 | 62.41 | 128.81 | 128.81 |
| 7 | 5.69 | 52.12 | 57.81 | 193.10 | 97.58 | 97.58 |
| 8 | 5.38 | 47.11 | 52.49 | 184.31 | 107.12 | 107.12 |
| 9 | 3.06 | 26.79 | 29.85 | 107.92 | 104.83 | 104.83 |
| 10 | 10.85 | 31.38 | 42.23 | 222.74 | 192.22 | 192.22 |
| 11 | 9.85 | 28.49 | 38.33 | 203.63 | 182.17 | 182.17 |
| 12 | 5.82 | 14.68 | 20.50 | 121.76 | 165.33 | 151.58 |
| 13 | 11.61 | 0.21 | 11.82 | 28.47 | 45.50 | 45.50 |
| 14 | 10.35 | 0.28 | 10.63 | 36.03 | 83.11 | 83.11 |
| 15 | 5.71 | 0.18 | 5.88 | 25.37 | 78.67 | 78.67 |
| 16 | 14.43 | 1.46 | 15.88 | 83.95 | 123.28 | 123.28 |
| 17 | 11.63 | 1.25 | 12.88 | 79.87 | 142.97 | 142.97 |
| 18 | 8.03 | 1.05 | 9.08 | 56.97 | 125.72 | 125.72 |
| 19 | 9.07 | 11.43 | 20.50 | 111.07 | 85.72 | 85.72 |
| 20 | 8.07 | 11.76 | 19.83 | 110.32 | 101.98 | 91.75 |
| 21 | 4.72 | 7.19 | 11.91 | 66.52 | 92.09 | 92.09 |
| 22 | 13.39 | 7.26 | 20.65 | 144.43 | 164.70 | 161.19 |
| 23 | 11.82 | 6.46 | 18.29 | 133.32 | 179.95 | 179.95 |
| 24 | 7.18 | 4.12 | 11.30 | 83.88 | 150.27 | 150.27 |
| 25 | 10.09 | 0.17 | 10.26 | 9.70 | 47.78 | 47.78 |
| 26 | 9.39 | 0.19 | 9.59 | 19.58 | 76.61 | 76.61 |
| 27 | 5.77 | 0.15 | 5.92 | 18.55 | 79.98 | 79.98 |
| 28 | 14.35 | 0.42 | 14.77 | 64.53 | 229.84 | 229.84 |
| 29 | 12.95 | 0.40 | 13.35 | 61.19 | 249.61 | 246.11 |
| 30 | 7.36 | 0.33 | 7.69 | 42.76 | 215.14 | 215.14 |
| 31 | 10.10 | 1.41 | 11.52 | 25.56 | 56.73 | 56.73 |
| 32 | 9.55 | 1.29 | 10.84 | 33.79 | 91.77 | 91.77 |
| 33 | 5.39 | 0.75 | 6.14 | 25.94 | 83.88 | 83.88 |
| 34 | 14.11 | 0.94 | 15.05 | 73.83 | 244.44 | 244.44 |
| 35 | 13.14 | 0.74 | 13.89 | 69.43 | 263.95 | 263.95 |
| 36 | 7.31 | 0.44 | 7.75 | 46.90 | 224.83 | 224.83 |
| 37 | 11.67 | 0.20 | 11.87 | 28.76 | 49.95 | 49.95 |
| 38 | 10.27 | 0.21 | 10.48 | 36.25 | 82.88 | 82.88 |
| 39 | 5.68 | 0.21 | 5.89 | 25.43 | 79.36 | 79.36 |
| 40 | 12.77 | 1.55 | 14.32 | 89.52 | 122.38 | 122.38 |
| 41 | 11.97 | 1.49 | 13.46 | 85.69 | 141.98 | 141.98 |
| 42 | 6.17 | 1.20 | 7.38 | 62.48 | 136.28 | 136.28 |
| 43 | 6.08 | 56.82 | 62.91 | 231.71 | 91.83 | 91.83 |
| 44 | 5.77 | 53.41 | 59.17 | 219.03 | 91.66 | 82.80 |
| 45 | 3.16 | 27.95 | 31.11 | 127.22 | 100.73 | 100.73 |
| 46 | 12.53 | 30.86 | 43.39 | 261.35 | 194.88 | 194.88 |
| 47 | 9.79 | 27.58 | 37.37 | 238.35 | 206.77 | 182.41 |
| 48 | 5.36 | 14.20 | 19.57 | 141.06 | 156.50 | 156.50 |
| 49 | 11.26 | 0.20 | 11.46 | 28.53 | 46.02 | 46.02 |
| 50 | 10.29 | 0.21 | 10.50 | 36.08 | 81.92 | 81.92 |
| 51 | 5.57 | 0.18 | 5.75 | 25.40 | 78.34 | 78.34 |
| 52 | 13.95 | 1.53 | 15.48 | 84.05 | 124.86 | 124.86 |
| 53 | 12.37 | 1.25 | 13.62 | 79.96 | 142.47 | 142.47 |
| 54 | 6.95 | 1.06 | 8.01 | 57.03 | 125.66 | 125.66 |
| 55 | 9.35 | 14.91 | 24.26 | 130.41 | 60.09 | 60.09 |
| 56 | 7.99 | 15.55 | 23.54 | 127.72 | 94.59 | 73.98 |
| 57 | 4.59 | 6.29 | 10.91 | 76.19 | 96.09 | 96.09 |
| 58 | 15.34 | 7.86 | 23.20 | 163.75 | 156.95 | 147.00 |
| 59 | 11.59 | 7.50 | 19.09 | 150.72 | 178.50 | 178.50 |
| 60 | 9.12 | 4.06 | 12.74 | 93.55 | 153.83 | 153.83 |
| 61 | 10.72 | 0.15 | 10.87 | 9.72 | 45.22 | 45.22 |
| 62 | 9.19 | 0.19 | 9.38 | 19.60 | 80.05 | 80.05 |
| 63 | 5.17 | 0.15 | 5.32 | 18.56 | 86.34 | 86.34 |
| 64 | 15.59 | 0.41 | 16.00 | 64.56 | 227.22 | 227.22 |
| 65 | 12.17 | 0.39 | 12.56 | 61.22 | 247.22 | 247.22 |
| 66 | 7.42 | 0.29 | 7.72 | 42.79 | 209.89 | 209.89 |
| 67 | 9.99 | 1.26 | 11.26 | 29.71 | 56.61 | 56.61 |
| 68 | 9.36 | 1.36 | 10.72 | 37.56 | 98.30 | 98.30 |
| 69 | 5.29 | 0.70 | 5.99 | 28.14 | 87.58 | 87.58 |
| 70 | 15.11 | 0.79 | 15.89 | 77.70 | 238.81 | 238.81 |
| 71 | 13.83 | 0.68 | 14.51 | 72.91 | 267.09 | 267.09 |
| 72 | 7.65 | 0.45 | 8.10 | 48.84 | 227.05 | 225.23 |

## Queries

### Workload 1: int32 / uniform

0_to_30000 / ascending / NULL 0.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hit | 0.59 | 340.14 |
| eq_miss | 0.10 | 0.00 |
| ne_hit | 8.64 | 9,999,659.86 |
| lt_q01 | 28.26 | 100,109.00 |
| gt_q01 | 35.70 | 9,899,529.00 |
| lt_q11 | 25.77 | 1,099,891.00 |
| gt_q11 | 34.19 | 8,899,775.00 |
| lt_q33 | 44.50 | 3,300,159.00 |
| gt_q33 | 85.79 | 6,699,531.00 |
| lt_q50 | 21.23 | 4,999,849.00 |
| gt_q50 | 23.86 | 4,999,804.00 |
| lt_q77 | 90.34 | 7,700,066.00 |
| gt_q77 | 95.30 | 2,299,593.00 |
| lt_q90 | 65.61 | 8,999,909.00 |
| gt_q90 | 69.39 | 999,770.00 |
| lt_q99 | 34.97 | 9,900,136.00 |
| gt_q99 | 25.49 | 99,550.00 |
| is_null | 0.06 | 0.00 |
| is_not_null | 7.01 | 10,000,000.00 |

### Workload 2: int32 / uniform

0_to_30000 / ascending / NULL 10.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hit | 0.61 | 303.43 |
| eq_miss | 0.10 | 0.00 |
| ne_hit | 101.90 | 8,999,696.57 |
| lt_q01 | 31.20 | 90,089.00 |
| gt_q01 | 137.76 | 8,909,583.00 |
| lt_q11 | 74.09 | 990,075.00 |
| gt_q11 | 167.38 | 8,009,621.00 |
| lt_q33 | 51.51 | 2,969,935.00 |
| gt_q33 | 155.93 | 6,029,755.00 |
| lt_q50 | 15.89 | 4,500,017.00 |
| gt_q50 | 100.16 | 4,499,672.00 |
| lt_q77 | 100.72 | 6,929,920.00 |
| gt_q77 | 158.87 | 2,069,763.00 |
| lt_q90 | 103.55 | 8,099,897.00 |
| gt_q90 | 109.91 | 899,810.00 |
| lt_q99 | 135.50 | 8,910,074.00 |
| gt_q99 | 29.39 | 89,642.00 |
| is_null | 30.58 | 1,000,000.00 |
| is_not_null | 99.97 | 9,000,000.00 |

### Workload 3: int32 / uniform

0_to_30000 / ascending / NULL 50.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hit | 0.61 | 169.57 |
| eq_miss | 0.11 | 0.00 |
| ne_hit | 103.12 | 4,999,830.43 |
| lt_q01 | 35.56 | 50,098.00 |
| gt_q01 | 132.16 | 4,949,754.00 |
| lt_q11 | 45.08 | 549,925.00 |
| gt_q11 | 134.31 | 4,449,901.00 |
| lt_q33 | 60.09 | 1,650,004.00 |
| gt_q33 | 135.17 | 3,349,819.00 |
| lt_q50 | 62.16 | 2,500,079.00 |
| gt_q50 | 92.19 | 2,499,751.00 |
| lt_q77 | 80.39 | 3,850,016.00 |
| gt_q77 | 160.99 | 1,149,810.00 |
| lt_q90 | 87.82 | 4,500,028.00 |
| gt_q90 | 92.41 | 499,809.00 |
| lt_q99 | 120.32 | 4,950,051.00 |
| gt_q99 | 14.92 | 49,752.00 |
| is_null | 34.87 | 5,000,000.00 |
| is_not_null | 103.26 | 5,000,000.00 |

### Workload 4: int32 / uniform

0_to_30000 / shuffled / NULL 0.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hit | 6.46 | 340.14 |
| eq_miss | 0.11 | 0.00 |
| ne_hit | 47.67 | 9,999,659.86 |
| lt_q01 | 728.40 | 100,109.00 |
| gt_q01 | 804.35 | 9,899,529.00 |
| lt_q11 | 217.03 | 1,099,891.00 |
| gt_q11 | 280.22 | 8,899,775.00 |
| lt_q33 | 413.95 | 3,300,159.00 |
| gt_q33 | 586.07 | 6,699,531.00 |
| lt_q50 | 174.71 | 4,999,849.00 |
| gt_q50 | 199.57 | 4,999,804.00 |
| lt_q77 | 521.04 | 7,700,066.00 |
| gt_q77 | 586.33 | 2,299,593.00 |
| lt_q90 | 462.18 | 8,999,909.00 |
| gt_q90 | 521.64 | 999,770.00 |
| lt_q99 | 807.84 | 9,900,136.00 |
| gt_q99 | 692.63 | 99,550.00 |
| is_null | 0.06 | 0.00 |
| is_not_null | 7.25 | 10,000,000.00 |

### Workload 5: int32 / uniform

0_to_30000 / shuffled / NULL 10.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hit | 6.26 | 303.43 |
| eq_miss | 0.10 | 0.00 |
| ne_hit | 128.88 | 8,999,696.57 |
| lt_q01 | 648.02 | 90,089.00 |
| gt_q01 | 767.40 | 8,909,583.00 |
| lt_q11 | 208.51 | 990,075.00 |
| gt_q11 | 317.74 | 8,009,621.00 |
| lt_q33 | 393.46 | 2,969,935.00 |
| gt_q33 | 577.29 | 6,029,755.00 |
| lt_q50 | 31.94 | 4,500,017.00 |
| gt_q50 | 151.86 | 4,499,672.00 |
| lt_q77 | 448.49 | 6,929,920.00 |
| gt_q77 | 546.53 | 2,069,763.00 |
| lt_q90 | 406.37 | 8,099,897.00 |
| gt_q90 | 514.95 | 899,810.00 |
| lt_q99 | 821.35 | 8,910,074.00 |
| gt_q99 | 572.34 | 89,642.00 |
| is_null | 30.46 | 1,000,000.00 |
| is_not_null | 99.59 | 9,000,000.00 |

### Workload 6: int32 / uniform

0_to_30000 / shuffled / NULL 50.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hit | 4.70 | 169.57 |
| eq_miss | 0.10 | 0.00 |
| ne_hit | 111.14 | 4,999,830.43 |
| lt_q01 | 431.66 | 50,098.00 |
| gt_q01 | 533.09 | 4,949,754.00 |
| lt_q11 | 1,341.83 | 549,925.00 |
| gt_q11 | 2,417.09 | 4,449,901.00 |
| lt_q33 | 372.31 | 1,650,004.00 |
| gt_q33 | 398.00 | 3,349,819.00 |
| lt_q50 | 338.06 | 2,500,079.00 |
| gt_q50 | 173.17 | 2,499,751.00 |
| lt_q77 | 290.05 | 3,850,016.00 |
| gt_q77 | 369.97 | 1,149,810.00 |
| lt_q90 | 268.49 | 4,500,028.00 |
| gt_q90 | 1,887.94 | 499,809.00 |
| lt_q99 | 533.36 | 4,950,051.00 |
| gt_q99 | 351.74 | 49,752.00 |
| is_null | 31.14 | 5,000,000.00 |
| is_not_null | 94.63 | 5,000,000.00 |

### Workload 7: int32 / uniform

0_to_type_max / ascending / NULL 0.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hit | 0.69 | 1.00 |
| eq_miss | 0.11 | 0.00 |
| ne_hit | 8.34 | 9,999,999.00 |
| lt_q01 | 8.28 | 100,000.00 |
| gt_q01 | 16.15 | 9,899,999.00 |
| lt_q11 | 22.35 | 1,100,000.00 |
| gt_q11 | 28.06 | 8,899,999.00 |
| lt_q33 | 616.10 | 3,300,000.00 |
| gt_q33 | 72.35 | 6,699,999.00 |
| lt_q50 | 554.38 | 5,000,000.00 |
| gt_q50 | 10.50 | 4,999,999.00 |
| lt_q77 | 65.61 | 7,700,000.00 |
| gt_q77 | 68.21 | 2,299,999.00 |
| lt_q90 | 65.63 | 9,000,000.00 |
| gt_q90 | 71.21 | 999,999.00 |
| lt_q99 | 22.90 | 9,900,000.00 |
| gt_q99 | 11.29 | 99,999.00 |
| is_null | 0.06 | 0.00 |
| is_not_null | 7.27 | 10,000,000.00 |

### Workload 8: int32 / uniform

0_to_type_max / ascending / NULL 10.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hit | 0.78 | 1.00 |
| eq_miss | 0.11 | 0.00 |
| ne_hit | 106.55 | 8,999,999.00 |
| lt_q01 | 9.97 | 90,000.00 |
| gt_q01 | 114.47 | 8,909,999.00 |
| lt_q11 | 30.36 | 990,000.00 |
| gt_q11 | 169.68 | 8,009,999.00 |
| lt_q33 | 35.07 | 2,970,000.00 |
| gt_q33 | 124.11 | 6,029,999.00 |
| lt_q50 | 16.84 | 4,500,000.00 |
| gt_q50 | 98.77 | 4,499,999.00 |
| lt_q77 | 68.70 | 6,930,000.00 |
| gt_q77 | 126.33 | 2,069,999.00 |
| lt_q90 | 82.37 | 8,100,000.00 |
| gt_q90 | 647.02 | 899,999.00 |
| lt_q99 | 113.65 | 8,910,000.00 |
| gt_q99 | 527.96 | 89,999.00 |
| is_null | 30.28 | 1,000,000.00 |
| is_not_null | 100.89 | 9,000,000.00 |

### Workload 9: int32 / uniform

0_to_type_max / ascending / NULL 50.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hit | 0.74 | 1.00 |
| eq_miss | 0.11 | 0.00 |
| ne_hit | 97.97 | 4,999,999.00 |
| lt_q01 | 10.68 | 50,000.00 |
| gt_q01 | 106.81 | 4,949,999.00 |
| lt_q11 | 24.09 | 550,000.00 |
| gt_q11 | 113.93 | 4,449,999.00 |
| lt_q33 | 34.03 | 1,650,000.00 |
| gt_q33 | 112.86 | 3,349,999.00 |
| lt_q50 | 16.44 | 2,500,000.00 |
| gt_q50 | 88.33 | 2,499,999.00 |
| lt_q77 | 57.81 | 3,850,000.00 |
| gt_q77 | 716.47 | 1,149,999.00 |
| lt_q90 | 66.95 | 4,500,000.00 |
| gt_q90 | 78.09 | 499,999.00 |
| lt_q99 | 105.46 | 4,950,000.00 |
| gt_q99 | 5.46 | 49,999.00 |
| is_null | 30.87 | 5,000,000.00 |
| is_not_null | 93.49 | 5,000,000.00 |

### Workload 10: int32 / uniform

0_to_type_max / shuffled / NULL 0.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hit | 0.78 | 1.00 |
| eq_miss | 0.12 | 0.00 |
| ne_hit | 8.48 | 9,999,999.00 |
| lt_q01 | 727.30 | 100,000.00 |
| gt_q01 | 801.99 | 9,899,999.00 |
| lt_q11 | 222.27 | 1,100,000.00 |
| gt_q11 | 289.19 | 8,899,999.00 |
| lt_q33 | 1,311.10 | 3,300,000.00 |
| gt_q33 | 639.60 | 6,699,999.00 |
| lt_q50 | 957.25 | 5,000,000.00 |
| gt_q50 | 104.42 | 4,999,999.00 |
| lt_q77 | 521.91 | 7,700,000.00 |
| gt_q77 | 590.36 | 2,299,999.00 |
| lt_q90 | 467.80 | 9,000,000.00 |
| gt_q90 | 568.46 | 999,999.00 |
| lt_q99 | 843.90 | 9,900,000.00 |
| gt_q99 | 632.33 | 99,999.00 |
| is_null | 0.07 | 0.00 |
| is_not_null | 7.34 | 10,000,000.00 |

### Workload 11: int32 / uniform

0_to_type_max / shuffled / NULL 10.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hit | 1.00 | 1.00 |
| eq_miss | 0.11 | 0.00 |
| ne_hit | 119.59 | 8,999,999.00 |
| lt_q01 | 636.76 | 90,000.00 |
| gt_q01 | 938.91 | 8,909,999.00 |
| lt_q11 | 218.63 | 990,000.00 |
| gt_q11 | 365.98 | 8,009,999.00 |
| lt_q33 | 350.91 | 2,970,000.00 |
| gt_q33 | 424.56 | 6,029,999.00 |
| lt_q50 | 35.77 | 4,500,000.00 |
| gt_q50 | 140.56 | 4,499,999.00 |
| lt_q77 | 360.83 | 6,930,000.00 |
| gt_q77 | 469.06 | 2,069,999.00 |
| lt_q90 | 428.11 | 8,100,000.00 |
| gt_q90 | 535.99 | 899,999.00 |
| lt_q99 | 801.40 | 8,910,000.00 |
| gt_q99 | 1,457.90 | 89,999.00 |
| is_null | 31.62 | 1,000,000.00 |
| is_not_null | 104.50 | 9,000,000.00 |

### Workload 12: int32 / uniform

0_to_type_max / shuffled / NULL 50.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hit | 0.80 | 1.00 |
| eq_miss | 0.11 | 0.00 |
| ne_hit | 107.76 | 4,999,999.00 |
| lt_q01 | 279.85 | 50,000.00 |
| gt_q01 | 693.95 | 4,949,999.00 |
| lt_q11 | 1,582.02 | 550,000.00 |
| gt_q11 | 2,676.39 | 4,449,999.00 |
| lt_q33 | 189.46 | 1,650,000.00 |
| gt_q33 | 295.44 | 3,349,999.00 |
| lt_q50 | 33.00 | 2,500,000.00 |
| gt_q50 | 129.62 | 2,499,999.00 |
| lt_q77 | 229.72 | 3,850,000.00 |
| gt_q77 | 334.50 | 1,149,999.00 |
| lt_q90 | 259.10 | 4,500,000.00 |
| gt_q90 | 1,993.89 | 499,999.00 |
| lt_q99 | 545.43 | 4,950,000.00 |
| gt_q99 | 248.29 | 49,999.00 |
| is_null | 38.26 | 5,000,000.00 |
| is_not_null | 103.31 | 5,000,000.00 |

### Workload 13: int32 / hotspot_moderate

0_to_30000 / ascending / NULL 0.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hottest | 0.61 | 1,808.00 |
| eq_hot | 0.65 | 1,686.43 |
| eq_cold | 0.60 | 179.00 |
| eq_miss | 0.10 | 0.00 |
| ne_hit | 11.36 | 9,998,313.57 |
| lt_q01 | 25.05 | 99,415.00 |
| gt_q01 | 37.35 | 9,898,914.00 |
| lt_q11 | 46.99 | 1,100,066.00 |
| gt_q11 | 53.00 | 8,899,730.00 |
| lt_q33 | 31.59 | 3,300,304.00 |
| gt_q33 | 96.99 | 6,699,505.00 |
| lt_q50 | 34.86 | 5,000,769.00 |
| gt_q50 | 15.59 | 4,999,053.00 |
| lt_q77 | 100.34 | 7,699,662.00 |
| gt_q77 | 101.06 | 2,298,674.00 |
| lt_q90 | 86.78 | 8,999,885.00 |
| gt_q90 | 88.10 | 998,416.00 |
| lt_q99 | 40.73 | 9,900,081.00 |
| gt_q99 | 31.74 | 99,744.00 |
| is_null | 0.06 | 0.00 |
| is_not_null | 7.08 | 10,000,000.00 |

### Workload 14: int32 / hotspot_moderate

0_to_30000 / ascending / NULL 10.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hottest | 0.79 | 1,634.00 |
| eq_hot | 0.65 | 1,521.43 |
| eq_cold | 0.61 | 159.43 |
| eq_miss | 0.10 | 0.00 |
| ne_hit | 110.96 | 8,998,478.57 |
| lt_q01 | 30.65 | 89,439.00 |
| gt_q01 | 144.15 | 8,909,041.00 |
| lt_q11 | 85.39 | 989,992.00 |
| gt_q11 | 183.67 | 8,009,837.00 |
| lt_q33 | 52.02 | 2,970,055.00 |
| gt_q33 | 177.13 | 6,029,786.00 |
| lt_q50 | 31.79 | 4,500,046.00 |
| gt_q50 | 119.43 | 4,499,765.00 |
| lt_q77 | 90.80 | 6,929,491.00 |
| gt_q77 | 148.82 | 2,068,983.00 |
| lt_q90 | 103.42 | 8,100,081.00 |
| gt_q90 | 109.91 | 899,747.00 |
| lt_q99 | 127.33 | 8,909,988.00 |
| gt_q99 | 40.51 | 89,843.00 |
| is_null | 32.99 | 1,000,000.00 |
| is_not_null | 107.41 | 9,000,000.00 |

### Workload 15: int32 / hotspot_moderate

0_to_30000 / ascending / NULL 50.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hottest | 0.69 | 930.00 |
| eq_hot | 0.71 | 857.57 |
| eq_cold | 0.56 | 88.57 |
| eq_miss | 0.10 | 0.00 |
| ne_hit | 99.06 | 4,999,142.43 |
| lt_q01 | 33.68 | 50,293.00 |
| gt_q01 | 128.62 | 4,949,619.00 |
| lt_q11 | 44.98 | 549,983.00 |
| gt_q11 | 136.34 | 4,449,917.00 |
| lt_q33 | 46.03 | 1,649,989.00 |
| gt_q33 | 147.16 | 3,349,927.00 |
| lt_q50 | 51.91 | 2,499,974.00 |
| gt_q50 | 96.65 | 2,499,942.00 |
| lt_q77 | 77.23 | 3,850,042.00 |
| gt_q77 | 188.75 | 1,149,870.00 |
| lt_q90 | 72.19 | 4,499,937.00 |
| gt_q90 | 76.86 | 499,251.00 |
| lt_q99 | 121.49 | 4,950,051.00 |
| gt_q99 | 15.34 | 49,867.00 |
| is_null | 28.97 | 5,000,000.00 |
| is_not_null | 96.39 | 5,000,000.00 |

### Workload 16: int32 / hotspot_moderate

0_to_30000 / shuffled / NULL 0.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hottest | 8.00 | 1,808.00 |
| eq_hot | 8.32 | 1,686.43 |
| eq_cold | 4.94 | 179.00 |
| eq_miss | 0.11 | 0.00 |
| ne_hit | 50.86 | 9,998,313.57 |
| lt_q01 | 749.06 | 99,415.00 |
| gt_q01 | 840.02 | 9,898,914.00 |
| lt_q11 | 257.75 | 1,100,066.00 |
| gt_q11 | 303.99 | 8,899,730.00 |
| lt_q33 | 352.81 | 3,300,304.00 |
| gt_q33 | 628.08 | 6,699,505.00 |
| lt_q50 | 265.71 | 5,000,769.00 |
| gt_q50 | 111.41 | 4,999,053.00 |
| lt_q77 | 536.78 | 7,699,662.00 |
| gt_q77 | 610.06 | 2,298,674.00 |
| lt_q90 | 475.13 | 8,999,885.00 |
| gt_q90 | 547.31 | 998,416.00 |
| lt_q99 | 830.16 | 9,900,081.00 |
| gt_q99 | 719.17 | 99,744.00 |
| is_null | 0.06 | 0.00 |
| is_not_null | 7.15 | 10,000,000.00 |

### Workload 17: int32 / hotspot_moderate

0_to_30000 / shuffled / NULL 10.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hottest | 8.04 | 1,634.00 |
| eq_hot | 8.35 | 1,521.43 |
| eq_cold | 4.60 | 159.43 |
| eq_miss | 0.12 | 0.00 |
| ne_hit | 130.82 | 8,998,478.57 |
| lt_q01 | 642.43 | 89,439.00 |
| gt_q01 | 813.94 | 8,909,041.00 |
| lt_q11 | 219.22 | 989,992.00 |
| gt_q11 | 328.18 | 8,009,837.00 |
| lt_q33 | 361.11 | 2,970,055.00 |
| gt_q33 | 601.84 | 6,029,786.00 |
| lt_q50 | 82.16 | 4,500,046.00 |
| gt_q50 | 296.19 | 4,499,765.00 |
| lt_q77 | 465.11 | 6,929,491.00 |
| gt_q77 | 568.58 | 2,068,983.00 |
| lt_q90 | 425.03 | 8,100,081.00 |
| gt_q90 | 555.28 | 899,747.00 |
| lt_q99 | 783.31 | 8,909,988.00 |
| gt_q99 | 699.77 | 89,843.00 |
| is_null | 29.45 | 1,000,000.00 |
| is_not_null | 104.67 | 9,000,000.00 |

### Workload 18: int32 / hotspot_moderate

0_to_30000 / shuffled / NULL 50.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hottest | 7.34 | 930.00 |
| eq_hot | 7.43 | 857.57 |
| eq_cold | 3.23 | 88.57 |
| eq_miss | 0.12 | 0.00 |
| ne_hit | 121.52 | 4,999,142.43 |
| lt_q01 | 432.38 | 50,293.00 |
| gt_q01 | 582.33 | 4,949,619.00 |
| lt_q11 | 1,605.88 | 549,983.00 |
| gt_q11 | 2,674.63 | 4,449,917.00 |
| lt_q33 | 272.34 | 1,649,989.00 |
| gt_q33 | 415.77 | 3,349,927.00 |
| lt_q50 | 258.66 | 2,499,974.00 |
| gt_q50 | 184.55 | 2,499,942.00 |
| lt_q77 | 295.67 | 3,850,042.00 |
| gt_q77 | 392.10 | 1,149,870.00 |
| lt_q90 | 265.58 | 4,499,937.00 |
| gt_q90 | 1,914.46 | 499,251.00 |
| lt_q99 | 514.26 | 4,950,051.00 |
| gt_q99 | 402.87 | 49,867.00 |
| is_null | 32.12 | 5,000,000.00 |
| is_not_null | 97.11 | 5,000,000.00 |

### Workload 19: int32 / hotspot_moderate

0_to_type_max / ascending / NULL 0.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hottest | 0.84 | 1,808.00 |
| eq_hot | 0.74 | 1,686.43 |
| eq_cold | 0.64 | 1.00 |
| eq_miss | 0.11 | 0.00 |
| ne_hit | 11.58 | 9,998,313.57 |
| lt_q01 | 150.17 | 100,000.00 |
| gt_q01 | 158.66 | 9,899,999.00 |
| lt_q11 | 99.54 | 1,100,000.00 |
| gt_q11 | 105.15 | 8,899,999.00 |
| lt_q33 | 223.06 | 3,300,000.00 |
| gt_q33 | 83.70 | 6,699,999.00 |
| lt_q50 | 76.32 | 5,000,000.00 |
| gt_q50 | 307.63 | 4,999,999.00 |
| lt_q77 | 179.83 | 7,700,000.00 |
| gt_q77 | 188.06 | 2,299,999.00 |
| lt_q90 | 210.76 | 9,000,475.00 |
| gt_q90 | 216.18 | 999,524.00 |
| lt_q99 | 229.15 | 9,900,000.00 |
| gt_q99 | 215.18 | 99,999.00 |
| is_null | 0.06 | 0.00 |
| is_not_null | 7.23 | 10,000,000.00 |

### Workload 20: int32 / hotspot_moderate

0_to_type_max / ascending / NULL 10.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hottest | 0.95 | 1,634.00 |
| eq_hot | 1.17 | 1,521.43 |
| eq_cold | 1.27 | 1.00 |
| eq_miss | 0.12 | 0.00 |
| ne_hit | 106.81 | 8,998,478.57 |
| lt_q01 | 202.66 | 90,000.00 |
| gt_q01 | 307.58 | 8,909,999.00 |
| lt_q11 | 116.94 | 990,135.00 |
| gt_q11 | 201.41 | 8,009,864.00 |
| lt_q33 | 41.54 | 2,970,049.00 |
| gt_q33 | 123.86 | 6,029,950.00 |
| lt_q50 | 224.61 | 4,500,000.00 |
| gt_q50 | 243.11 | 4,499,999.00 |
| lt_q77 | 329.16 | 6,930,000.00 |
| gt_q77 | 395.88 | 2,069,999.00 |
| lt_q90 | 180.29 | 8,100,000.00 |
| gt_q90 | 197.42 | 899,999.00 |
| lt_q99 | 368.87 | 8,910,000.00 |
| gt_q99 | 276.68 | 89,999.00 |
| is_null | 28.75 | 1,000,000.00 |
| is_not_null | 114.32 | 9,000,000.00 |

### Workload 21: int32 / hotspot_moderate

0_to_type_max / ascending / NULL 50.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hottest | 0.87 | 930.00 |
| eq_hot | 0.73 | 857.57 |
| eq_cold | 0.82 | 1.00 |
| eq_miss | 0.13 | 0.00 |
| ne_hit | 112.47 | 4,999,142.43 |
| lt_q01 | 274.13 | 50,000.00 |
| gt_q01 | 390.14 | 4,949,999.00 |
| lt_q11 | 26.60 | 549,803.00 |
| gt_q11 | 129.05 | 4,449,349.00 |
| lt_q33 | 236.62 | 1,650,398.00 |
| gt_q33 | 161.55 | 3,349,601.00 |
| lt_q50 | 398.70 | 2,500,000.00 |
| gt_q50 | 123.32 | 2,499,999.00 |
| lt_q77 | 439.73 | 3,850,000.00 |
| gt_q77 | 513.12 | 1,149,999.00 |
| lt_q90 | 200.01 | 4,499,807.00 |
| gt_q90 | 142.91 | 499,376.00 |
| lt_q99 | 182.22 | 4,950,000.00 |
| gt_q99 | 69.89 | 49,999.00 |
| is_null | 34.07 | 5,000,000.00 |
| is_not_null | 108.96 | 5,000,000.00 |

### Workload 22: int32 / hotspot_moderate

0_to_type_max / shuffled / NULL 0.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hottest | 8.34 | 1,808.00 |
| eq_hot | 8.56 | 1,686.43 |
| eq_cold | 0.68 | 1.00 |
| eq_miss | 0.11 | 0.00 |
| ne_hit | 51.37 | 9,998,313.57 |
| lt_q01 | 876.13 | 100,000.00 |
| gt_q01 | 933.97 | 9,899,999.00 |
| lt_q11 | 296.86 | 1,100,000.00 |
| gt_q11 | 381.82 | 8,899,999.00 |
| lt_q33 | 711.98 | 3,300,000.00 |
| gt_q33 | 616.73 | 6,699,999.00 |
| lt_q50 | 182.47 | 5,000,000.00 |
| gt_q50 | 557.43 | 4,999,999.00 |
| lt_q77 | 633.30 | 7,700,000.00 |
| gt_q77 | 699.60 | 2,299,999.00 |
| lt_q90 | 659.34 | 9,000,475.00 |
| gt_q90 | 694.50 | 999,524.00 |
| lt_q99 | 1,081.16 | 9,900,000.00 |
| gt_q99 | 993.66 | 99,999.00 |
| is_null | 0.06 | 0.00 |
| is_not_null | 7.03 | 10,000,000.00 |

### Workload 23: int32 / hotspot_moderate

0_to_type_max / shuffled / NULL 10.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hottest | 8.25 | 1,634.00 |
| eq_hot | 8.74 | 1,521.43 |
| eq_cold | 0.75 | 1.00 |
| eq_miss | 0.11 | 0.00 |
| ne_hit | 135.16 | 8,998,478.57 |
| lt_q01 | 917.47 | 90,000.00 |
| gt_q01 | 1,086.53 | 8,909,999.00 |
| lt_q11 | 255.27 | 990,135.00 |
| gt_q11 | 370.68 | 8,009,864.00 |
| lt_q33 | 325.21 | 2,970,049.00 |
| gt_q33 | 425.59 | 6,029,950.00 |
| lt_q50 | 350.69 | 4,500,000.00 |
| gt_q50 | 380.79 | 4,499,999.00 |
| lt_q77 | 743.85 | 6,930,000.00 |
| gt_q77 | 857.80 | 2,069,999.00 |
| lt_q90 | 525.00 | 8,100,000.00 |
| gt_q90 | 676.02 | 899,999.00 |
| lt_q99 | 1,155.91 | 8,910,000.00 |
| gt_q99 | 1,014.17 | 89,999.00 |
| is_null | 30.08 | 1,000,000.00 |
| is_not_null | 104.48 | 9,000,000.00 |

### Workload 24: int32 / hotspot_moderate

0_to_type_max / shuffled / NULL 50.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hottest | 7.54 | 930.00 |
| eq_hot | 7.59 | 857.57 |
| eq_cold | 0.70 | 1.00 |
| eq_miss | 0.11 | 0.00 |
| ne_hit | 131.79 | 4,999,142.43 |
| lt_q01 | 760.96 | 50,000.00 |
| gt_q01 | 877.69 | 4,949,999.00 |
| lt_q11 | 1,535.28 | 549,803.00 |
| gt_q11 | 2,603.66 | 4,449,349.00 |
| lt_q33 | 556.24 | 1,650,398.00 |
| gt_q33 | 408.84 | 3,349,601.00 |
| lt_q50 | 631.85 | 2,500,000.00 |
| gt_q50 | 167.90 | 2,499,999.00 |
| lt_q77 | 623.71 | 3,850,000.00 |
| gt_q77 | 725.85 | 1,149,999.00 |
| lt_q90 | 320.40 | 4,499,807.00 |
| gt_q90 | 1,989.57 | 499,376.00 |
| lt_q99 | 608.25 | 4,950,000.00 |
| gt_q99 | 427.77 | 49,999.00 |
| is_null | 29.39 | 5,000,000.00 |
| is_not_null | 99.71 | 5,000,000.00 |

### Workload 25: int32 / hotspot_extreme

0_to_30000 / ascending / NULL 0.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hottest | 0.98 | 30,457.00 |
| eq_hot | 1.05 | 30,065.14 |
| eq_cold | 0.65 | 37.71 |
| eq_miss | 0.12 | 0.00 |
| ne_hit | 10.13 | 9,969,934.86 |
| lt_q01 | 11.39 | 93,823.00 |
| gt_q01 | 12.00 | 9,876,245.00 |
| lt_q11 | 13.46 | 1,104,892.00 |
| gt_q11 | 21.86 | 8,895,066.00 |
| lt_q33 | 40.31 | 3,300,015.00 |
| gt_q33 | 65.73 | 6,699,941.00 |
| lt_q50 | 3.33 | 5,008,041.00 |
| gt_q50 | 11.17 | 4,991,928.00 |
| lt_q77 | 16.46 | 7,712,946.00 |
| gt_q77 | 23.54 | 2,287,026.00 |
| lt_q90 | 40.71 | 8,991,374.00 |
| gt_q90 | 36.44 | 978,825.00 |
| lt_q99 | 13.89 | 9,901,757.00 |
| gt_q99 | 23.85 | 98,201.00 |
| is_null | 0.08 | 0.00 |
| is_not_null | 7.51 | 10,000,000.00 |

### Workload 26: int32 / hotspot_extreme

0_to_30000 / ascending / NULL 10.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hottest | 0.83 | 27,406.00 |
| eq_hot | 0.93 | 27,084.57 |
| eq_cold | 0.59 | 28.71 |
| eq_miss | 0.12 | 0.00 |
| ne_hit | 105.39 | 8,972,915.43 |
| lt_q01 | 19.13 | 84,304.00 |
| gt_q01 | 114.76 | 8,888,705.00 |
| lt_q11 | 10.17 | 994,720.00 |
| gt_q11 | 107.66 | 8,005,255.00 |
| lt_q33 | 56.21 | 2,969,994.00 |
| gt_q33 | 148.39 | 6,029,977.00 |
| lt_q50 | 14.76 | 4,506,514.00 |
| gt_q50 | 101.07 | 4,493,455.00 |
| lt_q77 | 46.34 | 6,940,840.00 |
| gt_q77 | 112.85 | 2,059,118.00 |
| lt_q90 | 53.04 | 8,091,577.00 |
| gt_q90 | 50.49 | 881,562.00 |
| lt_q99 | 108.74 | 8,911,728.00 |
| gt_q99 | 22.11 | 88,244.00 |
| is_null | 31.12 | 1,000,000.00 |
| is_not_null | 102.33 | 9,000,000.00 |

### Workload 27: int32 / hotspot_extreme

0_to_30000 / ascending / NULL 50.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hottest | 0.98 | 15,275.00 |
| eq_hot | 1.02 | 15,094.71 |
| eq_cold | 0.67 | 17.00 |
| eq_miss | 0.11 | 0.00 |
| ne_hit | 118.88 | 4,984,905.29 |
| lt_q01 | 15.00 | 46,827.00 |
| gt_q01 | 106.45 | 4,938,137.00 |
| lt_q11 | 19.33 | 552,965.00 |
| gt_q11 | 123.69 | 4,447,007.00 |
| lt_q33 | 56.93 | 1,649,997.00 |
| gt_q33 | 128.99 | 3,349,983.00 |
| lt_q50 | 16.13 | 2,503,661.00 |
| gt_q50 | 111.61 | 2,496,321.00 |
| lt_q77 | 56.72 | 3,856,494.00 |
| gt_q77 | 142.98 | 1,143,493.00 |
| lt_q90 | 55.14 | 4,495,298.00 |
| gt_q90 | 65.63 | 489,839.00 |
| lt_q99 | 112.79 | 4,950,962.00 |
| gt_q99 | 26.36 | 49,021.00 |
| is_null | 31.64 | 5,000,000.00 |
| is_not_null | 95.14 | 5,000,000.00 |

### Workload 28: int32 / hotspot_extreme

0_to_30000 / shuffled / NULL 0.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hottest | 9.87 | 30,457.00 |
| eq_hot | 9.38 | 30,065.14 |
| eq_cold | 1.88 | 37.71 |
| eq_miss | 0.12 | 0.00 |
| ne_hit | 73.56 | 9,969,934.86 |
| lt_q01 | 657.82 | 93,823.00 |
| gt_q01 | 730.21 | 9,876,245.00 |
| lt_q11 | 200.89 | 1,104,892.00 |
| gt_q11 | 267.37 | 8,895,066.00 |
| lt_q33 | 397.92 | 3,300,015.00 |
| gt_q33 | 558.39 | 6,699,941.00 |
| lt_q50 | 31.77 | 5,008,041.00 |
| gt_q50 | 125.91 | 4,991,928.00 |
| lt_q77 | 277.62 | 7,712,946.00 |
| gt_q77 | 333.79 | 2,287,026.00 |
| lt_q90 | 418.00 | 8,991,374.00 |
| gt_q90 | 433.46 | 978,825.00 |
| lt_q99 | 491.67 | 9,901,757.00 |
| gt_q99 | 735.47 | 98,201.00 |
| is_null | 0.06 | 0.00 |
| is_not_null | 7.27 | 10,000,000.00 |

### Workload 29: int32 / hotspot_extreme

0_to_30000 / shuffled / NULL 10.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hottest | 8.77 | 27,406.00 |
| eq_hot | 8.79 | 27,084.57 |
| eq_cold | 1.63 | 28.71 |
| eq_miss | 0.11 | 0.00 |
| ne_hit | 150.28 | 8,972,915.43 |
| lt_q01 | 602.58 | 84,304.00 |
| gt_q01 | 728.95 | 8,888,705.00 |
| lt_q11 | 182.90 | 994,720.00 |
| gt_q11 | 304.08 | 8,005,255.00 |
| lt_q33 | 391.45 | 2,969,994.00 |
| gt_q33 | 533.07 | 6,029,977.00 |
| lt_q50 | 32.20 | 4,506,514.00 |
| gt_q50 | 158.29 | 4,493,455.00 |
| lt_q77 | 243.76 | 6,940,840.00 |
| gt_q77 | 360.50 | 2,059,118.00 |
| lt_q90 | 377.06 | 8,091,577.00 |
| gt_q90 | 422.39 | 881,562.00 |
| lt_q99 | 519.28 | 8,911,728.00 |
| gt_q99 | 679.11 | 88,244.00 |
| is_null | 30.39 | 1,000,000.00 |
| is_not_null | 107.24 | 9,000,000.00 |

### Workload 30: int32 / hotspot_extreme

0_to_30000 / shuffled / NULL 50.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hottest | 8.57 | 15,275.00 |
| eq_hot | 8.61 | 15,094.71 |
| eq_cold | 1.24 | 17.00 |
| eq_miss | 0.11 | 0.00 |
| ne_hit | 132.38 | 4,984,905.29 |
| lt_q01 | 348.34 | 46,827.00 |
| gt_q01 | 405.98 | 4,938,137.00 |
| lt_q11 | 1,548.14 | 552,965.00 |
| gt_q11 | 2,579.02 | 4,447,007.00 |
| lt_q33 | 280.62 | 1,649,997.00 |
| gt_q33 | 385.92 | 3,349,983.00 |
| lt_q50 | 32.58 | 2,503,661.00 |
| gt_q50 | 149.97 | 2,496,321.00 |
| lt_q77 | 183.50 | 3,856,494.00 |
| gt_q77 | 281.86 | 1,143,493.00 |
| lt_q90 | 247.95 | 4,495,298.00 |
| gt_q90 | 1,876.53 | 489,839.00 |
| lt_q99 | 295.96 | 4,950,962.00 |
| gt_q99 | 410.18 | 49,021.00 |
| is_null | 31.57 | 5,000,000.00 |
| is_not_null | 99.11 | 5,000,000.00 |

### Workload 31: int32 / hotspot_extreme

0_to_type_max / ascending / NULL 0.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hottest | 1.24 | 30,457.00 |
| eq_hot | 0.99 | 30,065.14 |
| eq_cold | 0.66 | 1.00 |
| eq_miss | 0.11 | 0.00 |
| ne_hit | 9.87 | 9,969,934.86 |
| lt_q01 | 5.47 | 104,987.00 |
| gt_q01 | 12.97 | 9,895,012.00 |
| lt_q11 | 18.93 | 1,113,296.00 |
| gt_q11 | 27.09 | 8,886,703.00 |
| lt_q33 | 267.20 | 3,292,646.00 |
| gt_q33 | 18.07 | 6,677,457.00 |
| lt_q50 | 3.29 | 5,010,733.00 |
| gt_q50 | 9.49 | 4,989,266.00 |
| lt_q77 | 23.05 | 7,702,936.00 |
| gt_q77 | 28.14 | 2,297,063.00 |
| lt_q90 | 23.74 | 9,000,790.00 |
| gt_q90 | 32.82 | 999,209.00 |
| lt_q99 | 15.62 | 9,904,341.00 |
| gt_q99 | 124.37 | 95,658.00 |
| is_null | 0.07 | 0.00 |
| is_not_null | 7.62 | 10,000,000.00 |

### Workload 32: int32 / hotspot_extreme

0_to_type_max / ascending / NULL 10.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hottest | 1.23 | 27,406.00 |
| eq_hot | 1.02 | 27,084.57 |
| eq_cold | 0.69 | 1.00 |
| eq_miss | 0.10 | 0.00 |
| ne_hit | 104.87 | 8,972,915.43 |
| lt_q01 | 5.45 | 94,376.00 |
| gt_q01 | 108.63 | 8,905,623.00 |
| lt_q11 | 16.02 | 1,002,190.00 |
| gt_q11 | 117.54 | 7,997,809.00 |
| lt_q33 | 255.81 | 2,962,986.00 |
| gt_q33 | 114.52 | 6,010,050.00 |
| lt_q50 | 15.43 | 4,509,442.00 |
| gt_q50 | 93.57 | 4,490,557.00 |
| lt_q77 | 53.31 | 6,932,597.00 |
| gt_q77 | 120.34 | 2,067,402.00 |
| lt_q90 | 60.77 | 8,101,084.00 |
| gt_q90 | 135.44 | 898,915.00 |
| lt_q99 | 113.77 | 8,914,053.00 |
| gt_q99 | 108.72 | 85,946.00 |
| is_null | 31.27 | 1,000,000.00 |
| is_not_null | 109.81 | 9,000,000.00 |

### Workload 33: int32 / hotspot_extreme

0_to_type_max / ascending / NULL 50.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hottest | 1.23 | 15,275.00 |
| eq_hot | 1.09 | 15,094.71 |
| eq_cold | 0.62 | 1.00 |
| eq_miss | 0.11 | 0.00 |
| ne_hit | 98.45 | 4,984,905.29 |
| lt_q01 | 8.91 | 52,463.00 |
| gt_q01 | 106.07 | 4,947,536.00 |
| lt_q11 | 15.17 | 542,583.00 |
| gt_q11 | 104.33 | 4,442,452.00 |
| lt_q33 | 152.98 | 1,646,302.00 |
| gt_q33 | 104.21 | 3,338,649.00 |
| lt_q50 | 15.98 | 2,505,536.00 |
| gt_q50 | 84.62 | 2,494,463.00 |
| lt_q77 | 62.97 | 3,852,082.00 |
| gt_q77 | 142.29 | 1,147,917.00 |
| lt_q90 | 59.50 | 4,500,441.00 |
| gt_q90 | 110.81 | 499,558.00 |
| lt_q99 | 109.11 | 4,952,268.00 |
| gt_q99 | 69.65 | 47,731.00 |
| is_null | 29.00 | 5,000,000.00 |
| is_not_null | 94.80 | 5,000,000.00 |

### Workload 34: int32 / hotspot_extreme

0_to_type_max / shuffled / NULL 0.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hottest | 9.11 | 30,457.00 |
| eq_hot | 9.27 | 30,065.14 |
| eq_cold | 0.65 | 1.00 |
| eq_miss | 0.12 | 0.00 |
| ne_hit | 74.14 | 9,969,934.86 |
| lt_q01 | 442.44 | 104,987.00 |
| gt_q01 | 830.99 | 9,895,012.00 |
| lt_q11 | 202.28 | 1,113,296.00 |
| gt_q11 | 266.33 | 8,886,703.00 |
| lt_q33 | 585.83 | 3,292,646.00 |
| gt_q33 | 289.27 | 6,677,457.00 |
| lt_q50 | 31.84 | 5,010,733.00 |
| gt_q50 | 107.02 | 4,989,266.00 |
| lt_q77 | 259.66 | 7,702,936.00 |
| gt_q77 | 324.79 | 2,297,063.00 |
| lt_q90 | 283.86 | 9,000,790.00 |
| gt_q90 | 350.30 | 999,209.00 |
| lt_q99 | 509.68 | 9,904,341.00 |
| gt_q99 | 778.18 | 95,658.00 |
| is_null | 0.06 | 0.00 |
| is_not_null | 7.29 | 10,000,000.00 |

### Workload 35: int32 / hotspot_extreme

0_to_type_max / shuffled / NULL 10.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hottest | 8.91 | 27,406.00 |
| eq_hot | 8.92 | 27,084.57 |
| eq_cold | 0.69 | 1.00 |
| eq_miss | 0.11 | 0.00 |
| ne_hit | 153.74 | 8,972,915.43 |
| lt_q01 | 402.34 | 94,376.00 |
| gt_q01 | 857.82 | 8,905,623.00 |
| lt_q11 | 187.32 | 1,002,190.00 |
| gt_q11 | 303.22 | 7,997,809.00 |
| lt_q33 | 539.18 | 2,962,986.00 |
| gt_q33 | 313.48 | 6,010,050.00 |
| lt_q50 | 32.51 | 4,509,442.00 |
| gt_q50 | 141.38 | 4,490,557.00 |
| lt_q77 | 266.89 | 6,932,597.00 |
| gt_q77 | 347.08 | 2,067,402.00 |
| lt_q90 | 265.21 | 8,101,084.00 |
| gt_q90 | 368.96 | 898,915.00 |
| lt_q99 | 581.74 | 8,914,053.00 |
| gt_q99 | 750.48 | 85,946.00 |
| is_null | 32.42 | 1,000,000.00 |
| is_not_null | 107.22 | 9,000,000.00 |

### Workload 36: int32 / hotspot_extreme

0_to_type_max / shuffled / NULL 50.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hottest | 8.51 | 15,275.00 |
| eq_hot | 8.48 | 15,094.71 |
| eq_cold | 0.68 | 1.00 |
| eq_miss | 0.11 | 0.00 |
| ne_hit | 131.98 | 4,984,905.29 |
| lt_q01 | 158.38 | 52,463.00 |
| gt_q01 | 519.83 | 4,947,536.00 |
| lt_q11 | 1,578.60 | 542,583.00 |
| gt_q11 | 2,672.41 | 4,442,452.00 |
| lt_q33 | 344.23 | 1,646,302.00 |
| gt_q33 | 263.21 | 3,338,649.00 |
| lt_q50 | 32.57 | 2,505,536.00 |
| gt_q50 | 133.94 | 2,494,463.00 |
| lt_q77 | 181.42 | 3,852,082.00 |
| gt_q77 | 277.68 | 1,147,917.00 |
| lt_q90 | 198.52 | 4,500,441.00 |
| gt_q90 | 1,998.56 | 499,558.00 |
| lt_q99 | 317.03 | 4,952,268.00 |
| gt_q99 | 433.58 | 47,731.00 |
| is_null | 33.10 | 5,000,000.00 |
| is_not_null | 102.21 | 5,000,000.00 |

### Workload 37: int64 / uniform

0_to_30000 / ascending / NULL 0.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hit | 0.63 | 340.14 |
| eq_miss | 0.11 | 0.00 |
| ne_hit | 8.82 | 9,999,659.86 |
| lt_q01 | 28.78 | 100,109.00 |
| gt_q01 | 36.42 | 9,899,529.00 |
| lt_q11 | 27.70 | 1,099,891.00 |
| gt_q11 | 34.15 | 8,899,775.00 |
| lt_q33 | 46.73 | 3,300,159.00 |
| gt_q33 | 86.52 | 6,699,531.00 |
| lt_q50 | 21.10 | 4,999,849.00 |
| gt_q50 | 23.80 | 4,999,804.00 |
| lt_q77 | 92.00 | 7,700,066.00 |
| gt_q77 | 96.66 | 2,299,593.00 |
| lt_q90 | 66.44 | 8,999,909.00 |
| gt_q90 | 70.76 | 999,770.00 |
| lt_q99 | 34.77 | 9,900,136.00 |
| gt_q99 | 25.94 | 99,550.00 |
| is_null | 0.06 | 0.00 |
| is_not_null | 7.29 | 10,000,000.00 |

### Workload 38: int64 / uniform

0_to_30000 / ascending / NULL 10.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hit | 0.66 | 303.43 |
| eq_miss | 0.11 | 0.00 |
| ne_hit | 107.63 | 8,999,696.57 |
| lt_q01 | 33.97 | 90,089.00 |
| gt_q01 | 140.22 | 8,909,583.00 |
| lt_q11 | 77.91 | 990,075.00 |
| gt_q11 | 182.39 | 8,009,621.00 |
| lt_q33 | 54.30 | 2,969,935.00 |
| gt_q33 | 167.20 | 6,029,755.00 |
| lt_q50 | 16.59 | 4,500,017.00 |
| gt_q50 | 106.48 | 4,499,672.00 |
| lt_q77 | 109.50 | 6,929,920.00 |
| gt_q77 | 180.98 | 2,069,763.00 |
| lt_q90 | 110.92 | 8,099,897.00 |
| gt_q90 | 115.97 | 899,810.00 |
| lt_q99 | 144.94 | 8,910,074.00 |
| gt_q99 | 32.32 | 89,642.00 |
| is_null | 30.00 | 1,000,000.00 |
| is_not_null | 105.22 | 9,000,000.00 |

### Workload 39: int64 / uniform

0_to_30000 / ascending / NULL 50.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hit | 0.58 | 169.57 |
| eq_miss | 0.11 | 0.00 |
| ne_hit | 98.53 | 4,999,830.43 |
| lt_q01 | 35.35 | 50,098.00 |
| gt_q01 | 134.16 | 4,949,754.00 |
| lt_q11 | 46.89 | 549,925.00 |
| gt_q11 | 137.08 | 4,449,901.00 |
| lt_q33 | 61.34 | 1,650,004.00 |
| gt_q33 | 142.20 | 3,349,819.00 |
| lt_q50 | 64.49 | 2,500,079.00 |
| gt_q50 | 94.62 | 2,499,751.00 |
| lt_q77 | 80.98 | 3,850,016.00 |
| gt_q77 | 166.42 | 1,149,810.00 |
| lt_q90 | 90.60 | 4,500,028.00 |
| gt_q90 | 89.01 | 499,809.00 |
| lt_q99 | 117.81 | 4,950,051.00 |
| gt_q99 | 16.66 | 49,752.00 |
| is_null | 31.90 | 5,000,000.00 |
| is_not_null | 98.81 | 5,000,000.00 |

### Workload 40: int64 / uniform

0_to_30000 / shuffled / NULL 0.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hit | 6.33 | 340.14 |
| eq_miss | 0.11 | 0.00 |
| ne_hit | 48.26 | 9,999,659.86 |
| lt_q01 | 722.00 | 100,109.00 |
| gt_q01 | 855.35 | 9,899,529.00 |
| lt_q11 | 226.21 | 1,099,891.00 |
| gt_q11 | 289.21 | 8,899,775.00 |
| lt_q33 | 422.93 | 3,300,159.00 |
| gt_q33 | 613.22 | 6,699,531.00 |
| lt_q50 | 174.16 | 4,999,849.00 |
| gt_q50 | 193.20 | 4,999,804.00 |
| lt_q77 | 515.76 | 7,700,066.00 |
| gt_q77 | 587.35 | 2,299,593.00 |
| lt_q90 | 456.40 | 8,999,909.00 |
| gt_q90 | 531.50 | 999,770.00 |
| lt_q99 | 854.07 | 9,900,136.00 |
| gt_q99 | 693.83 | 99,550.00 |
| is_null | 0.06 | 0.00 |
| is_not_null | 7.33 | 10,000,000.00 |

### Workload 41: int64 / uniform

0_to_30000 / shuffled / NULL 10.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hit | 6.15 | 303.43 |
| eq_miss | 0.13 | 0.00 |
| ne_hit | 189.64 | 8,999,696.57 |
| lt_q01 | 617.56 | 90,089.00 |
| gt_q01 | 1,308.69 | 8,909,583.00 |
| lt_q11 | 228.73 | 990,075.00 |
| gt_q11 | 465.09 | 8,009,621.00 |
| lt_q33 | 368.14 | 2,969,935.00 |
| gt_q33 | 904.02 | 6,029,755.00 |
| lt_q50 | 31.11 | 4,500,017.00 |
| gt_q50 | 245.76 | 4,499,672.00 |
| lt_q77 | 708.26 | 6,929,920.00 |
| gt_q77 | 668.27 | 2,069,763.00 |
| lt_q90 | 461.63 | 8,099,897.00 |
| gt_q90 | 602.72 | 899,810.00 |
| lt_q99 | 1,188.86 | 8,910,074.00 |
| gt_q99 | 933.22 | 89,642.00 |
| is_null | 35.95 | 1,000,000.00 |
| is_not_null | 138.71 | 9,000,000.00 |

### Workload 42: int64 / uniform

0_to_30000 / shuffled / NULL 50.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hit | 4.70 | 169.57 |
| eq_miss | 0.10 | 0.00 |
| ne_hit | 114.27 | 4,999,830.43 |
| lt_q01 | 442.03 | 50,098.00 |
| gt_q01 | 604.41 | 4,949,754.00 |
| lt_q11 | 1,475.61 | 549,925.00 |
| gt_q11 | 2,510.71 | 4,449,901.00 |
| lt_q33 | 373.94 | 1,650,004.00 |
| gt_q33 | 409.74 | 3,349,819.00 |
| lt_q50 | 341.39 | 2,500,079.00 |
| gt_q50 | 164.56 | 2,499,751.00 |
| lt_q77 | 299.40 | 3,850,016.00 |
| gt_q77 | 395.47 | 1,149,810.00 |
| lt_q90 | 282.35 | 4,500,028.00 |
| gt_q90 | 2,017.93 | 499,809.00 |
| lt_q99 | 536.00 | 4,950,051.00 |
| gt_q99 | 369.07 | 49,752.00 |
| is_null | 31.17 | 5,000,000.00 |
| is_not_null | 98.62 | 5,000,000.00 |

### Workload 43: int64 / uniform

0_to_type_max / ascending / NULL 0.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hit | 0.80 | 1.00 |
| eq_miss | 0.11 | 0.00 |
| ne_hit | 8.76 | 9,999,999.00 |
| lt_q01 | 9.00 | 100,000.00 |
| gt_q01 | 18.09 | 9,899,999.00 |
| lt_q11 | 22.02 | 1,100,000.00 |
| gt_q11 | 31.09 | 8,899,999.00 |
| lt_q33 | 31.93 | 3,300,000.00 |
| gt_q33 | 39.53 | 6,699,999.00 |
| lt_q50 | 3.48 | 5,000,000.00 |
| gt_q50 | 10.45 | 4,999,999.00 |
| lt_q77 | 44.76 | 7,700,000.00 |
| gt_q77 | 57.00 | 2,299,999.00 |
| lt_q90 | 55.72 | 9,000,000.00 |
| gt_q90 | 64.28 | 999,999.00 |
| lt_q99 | 25.44 | 9,900,000.00 |
| gt_q99 | 607.34 | 99,999.00 |
| is_null | 0.08 | 0.00 |
| is_not_null | 7.26 | 10,000,000.00 |

### Workload 44: int64 / uniform

0_to_type_max / ascending / NULL 10.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hit | 0.75 | 1.00 |
| eq_miss | 0.11 | 0.00 |
| ne_hit | 109.51 | 8,999,999.00 |
| lt_q01 | 10.07 | 90,000.00 |
| gt_q01 | 120.36 | 8,909,999.00 |
| lt_q11 | 31.47 | 990,000.00 |
| gt_q11 | 170.57 | 8,009,999.00 |
| lt_q33 | 36.04 | 2,970,000.00 |
| gt_q33 | 131.10 | 6,029,999.00 |
| lt_q50 | 15.63 | 4,500,000.00 |
| gt_q50 | 97.09 | 4,499,999.00 |
| lt_q77 | 69.73 | 6,930,000.00 |
| gt_q77 | 130.16 | 2,069,999.00 |
| lt_q90 | 82.68 | 8,100,000.00 |
| gt_q90 | 693.70 | 899,999.00 |
| lt_q99 | 117.17 | 8,910,000.00 |
| gt_q99 | 556.94 | 89,999.00 |
| is_null | 30.82 | 1,000,000.00 |
| is_not_null | 105.87 | 9,000,000.00 |

### Workload 45: int64 / uniform

0_to_type_max / ascending / NULL 50.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hit | 0.69 | 1.00 |
| eq_miss | 0.11 | 0.00 |
| ne_hit | 97.50 | 4,999,999.00 |
| lt_q01 | 10.25 | 50,000.00 |
| gt_q01 | 108.80 | 4,949,999.00 |
| lt_q11 | 25.33 | 550,000.00 |
| gt_q11 | 116.47 | 4,449,999.00 |
| lt_q33 | 36.15 | 1,650,000.00 |
| gt_q33 | 114.59 | 3,349,999.00 |
| lt_q50 | 15.96 | 2,500,000.00 |
| gt_q50 | 85.97 | 2,499,999.00 |
| lt_q77 | 63.09 | 3,850,000.00 |
| gt_q77 | 743.57 | 1,149,999.00 |
| lt_q90 | 68.13 | 4,500,000.00 |
| gt_q90 | 679.44 | 499,999.00 |
| lt_q99 | 112.08 | 4,950,000.00 |
| gt_q99 | 546.77 | 49,999.00 |
| is_null | 31.58 | 5,000,000.00 |
| is_not_null | 100.15 | 5,000,000.00 |

### Workload 46: int64 / uniform

0_to_type_max / shuffled / NULL 0.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hit | 0.84 | 1.00 |
| eq_miss | 0.11 | 0.00 |
| ne_hit | 8.55 | 9,999,999.00 |
| lt_q01 | 732.23 | 100,000.00 |
| gt_q01 | 801.45 | 9,899,999.00 |
| lt_q11 | 219.77 | 1,100,000.00 |
| gt_q11 | 326.97 | 8,899,999.00 |
| lt_q33 | 367.77 | 3,300,000.00 |
| gt_q33 | 409.01 | 6,699,999.00 |
| lt_q50 | 31.62 | 5,000,000.00 |
| gt_q50 | 118.56 | 4,999,999.00 |
| lt_q77 | 445.85 | 7,700,000.00 |
| gt_q77 | 541.36 | 2,299,999.00 |
| lt_q90 | 565.70 | 9,000,000.00 |
| gt_q90 | 626.88 | 999,999.00 |
| lt_q99 | 865.96 | 9,900,000.00 |
| gt_q99 | 1,660.27 | 99,999.00 |
| is_null | 0.08 | 0.00 |
| is_not_null | 7.20 | 10,000,000.00 |

### Workload 47: int64 / uniform

0_to_type_max / shuffled / NULL 10.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hit | 0.69 | 1.00 |
| eq_miss | 0.11 | 0.00 |
| ne_hit | 105.14 | 8,999,999.00 |
| lt_q01 | 583.25 | 90,000.00 |
| gt_q01 | 833.66 | 8,909,999.00 |
| lt_q11 | 211.74 | 990,000.00 |
| gt_q11 | 312.70 | 8,009,999.00 |
| lt_q33 | 306.25 | 2,970,000.00 |
| gt_q33 | 416.42 | 6,029,999.00 |
| lt_q50 | 31.72 | 4,500,000.00 |
| gt_q50 | 137.62 | 4,499,999.00 |
| lt_q77 | 363.05 | 6,930,000.00 |
| gt_q77 | 463.31 | 2,069,999.00 |
| lt_q90 | 425.60 | 8,100,000.00 |
| gt_q90 | 535.28 | 899,999.00 |
| lt_q99 | 795.43 | 8,910,000.00 |
| gt_q99 | 1,453.76 | 89,999.00 |
| is_null | 29.29 | 1,000,000.00 |
| is_not_null | 104.14 | 9,000,000.00 |

### Workload 48: int64 / uniform

0_to_type_max / shuffled / NULL 50.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hit | 0.68 | 1.00 |
| eq_miss | 0.11 | 0.00 |
| ne_hit | 96.97 | 4,999,999.00 |
| lt_q01 | 214.77 | 50,000.00 |
| gt_q01 | 510.02 | 4,949,999.00 |
| lt_q11 | 1,469.17 | 550,000.00 |
| gt_q11 | 2,724.86 | 4,449,999.00 |
| lt_q33 | 186.41 | 1,650,000.00 |
| gt_q33 | 288.98 | 3,349,999.00 |
| lt_q50 | 31.71 | 2,500,000.00 |
| gt_q50 | 127.42 | 2,499,999.00 |
| lt_q77 | 221.65 | 3,850,000.00 |
| gt_q77 | 320.40 | 1,149,999.00 |
| lt_q90 | 253.89 | 4,500,000.00 |
| gt_q90 | 2,925.50 | 499,999.00 |
| lt_q99 | 369.23 | 4,950,000.00 |
| gt_q99 | 1,252.34 | 49,999.00 |
| is_null | 31.48 | 5,000,000.00 |
| is_not_null | 102.51 | 5,000,000.00 |

### Workload 49: int64 / hotspot_moderate

0_to_30000 / ascending / NULL 0.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hottest | 0.55 | 1,808.00 |
| eq_hot | 0.62 | 1,686.43 |
| eq_cold | 0.57 | 179.00 |
| eq_miss | 0.10 | 0.00 |
| ne_hit | 11.72 | 9,998,313.57 |
| lt_q01 | 25.48 | 99,415.00 |
| gt_q01 | 37.62 | 9,898,914.00 |
| lt_q11 | 47.23 | 1,100,066.00 |
| gt_q11 | 55.17 | 8,899,730.00 |
| lt_q33 | 31.96 | 3,300,304.00 |
| gt_q33 | 99.07 | 6,699,505.00 |
| lt_q50 | 35.19 | 5,000,769.00 |
| gt_q50 | 15.93 | 4,999,053.00 |
| lt_q77 | 98.66 | 7,699,662.00 |
| gt_q77 | 100.64 | 2,298,674.00 |
| lt_q90 | 86.00 | 8,999,885.00 |
| gt_q90 | 87.84 | 998,416.00 |
| lt_q99 | 41.23 | 9,900,081.00 |
| gt_q99 | 33.32 | 99,744.00 |
| is_null | 0.06 | 0.00 |
| is_not_null | 7.24 | 10,000,000.00 |

### Workload 50: int64 / hotspot_moderate

0_to_30000 / ascending / NULL 10.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hottest | 0.76 | 1,634.00 |
| eq_hot | 0.62 | 1,521.43 |
| eq_cold | 0.62 | 159.43 |
| eq_miss | 0.11 | 0.00 |
| ne_hit | 109.39 | 8,998,478.57 |
| lt_q01 | 31.07 | 89,439.00 |
| gt_q01 | 138.92 | 8,909,041.00 |
| lt_q11 | 80.67 | 989,992.00 |
| gt_q11 | 183.06 | 8,009,837.00 |
| lt_q33 | 55.37 | 2,970,055.00 |
| gt_q33 | 184.16 | 6,029,786.00 |
| lt_q50 | 30.69 | 4,500,046.00 |
| gt_q50 | 124.22 | 4,499,765.00 |
| lt_q77 | 97.17 | 6,929,491.00 |
| gt_q77 | 150.77 | 2,068,983.00 |
| lt_q90 | 102.03 | 8,100,081.00 |
| gt_q90 | 112.25 | 899,747.00 |
| lt_q99 | 130.09 | 8,909,988.00 |
| gt_q99 | 40.04 | 89,843.00 |
| is_null | 33.28 | 1,000,000.00 |
| is_not_null | 106.80 | 9,000,000.00 |

### Workload 51: int64 / hotspot_moderate

0_to_30000 / ascending / NULL 50.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hottest | 0.80 | 930.00 |
| eq_hot | 0.76 | 857.57 |
| eq_cold | 0.56 | 88.57 |
| eq_miss | 0.10 | 0.00 |
| ne_hit | 98.06 | 4,999,142.43 |
| lt_q01 | 32.84 | 50,293.00 |
| gt_q01 | 132.53 | 4,949,619.00 |
| lt_q11 | 44.42 | 549,983.00 |
| gt_q11 | 135.73 | 4,449,917.00 |
| lt_q33 | 46.58 | 1,649,989.00 |
| gt_q33 | 149.95 | 3,349,927.00 |
| lt_q50 | 51.81 | 2,499,974.00 |
| gt_q50 | 97.38 | 2,499,942.00 |
| lt_q77 | 78.71 | 3,850,042.00 |
| gt_q77 | 187.43 | 1,149,870.00 |
| lt_q90 | 73.57 | 4,499,937.00 |
| gt_q90 | 79.07 | 499,251.00 |
| lt_q99 | 117.40 | 4,950,051.00 |
| gt_q99 | 15.40 | 49,867.00 |
| is_null | 29.37 | 5,000,000.00 |
| is_not_null | 101.03 | 5,000,000.00 |

### Workload 52: int64 / hotspot_moderate

0_to_30000 / shuffled / NULL 0.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hottest | 8.07 | 1,808.00 |
| eq_hot | 8.18 | 1,686.43 |
| eq_cold | 4.94 | 179.00 |
| eq_miss | 0.11 | 0.00 |
| ne_hit | 51.39 | 9,998,313.57 |
| lt_q01 | 671.19 | 99,415.00 |
| gt_q01 | 809.61 | 9,898,914.00 |
| lt_q11 | 251.50 | 1,100,066.00 |
| gt_q11 | 316.90 | 8,899,730.00 |
| lt_q33 | 357.52 | 3,300,304.00 |
| gt_q33 | 627.14 | 6,699,505.00 |
| lt_q50 | 272.08 | 5,000,769.00 |
| gt_q50 | 118.80 | 4,999,053.00 |
| lt_q77 | 538.36 | 7,699,662.00 |
| gt_q77 | 612.30 | 2,298,674.00 |
| lt_q90 | 474.41 | 8,999,885.00 |
| gt_q90 | 547.10 | 998,416.00 |
| lt_q99 | 893.05 | 9,900,081.00 |
| gt_q99 | 740.05 | 99,744.00 |
| is_null | 0.06 | 0.00 |
| is_not_null | 7.30 | 10,000,000.00 |

### Workload 53: int64 / hotspot_moderate

0_to_30000 / shuffled / NULL 10.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hottest | 8.40 | 1,634.00 |
| eq_hot | 8.36 | 1,521.43 |
| eq_cold | 4.79 | 159.43 |
| eq_miss | 0.12 | 0.00 |
| ne_hit | 131.63 | 8,998,478.57 |
| lt_q01 | 698.73 | 89,439.00 |
| gt_q01 | 859.87 | 8,909,041.00 |
| lt_q11 | 210.67 | 989,992.00 |
| gt_q11 | 327.03 | 8,009,837.00 |
| lt_q33 | 365.10 | 2,970,055.00 |
| gt_q33 | 596.37 | 6,029,786.00 |
| lt_q50 | 86.73 | 4,500,046.00 |
| gt_q50 | 316.66 | 4,499,765.00 |
| lt_q77 | 454.64 | 6,929,491.00 |
| gt_q77 | 564.85 | 2,068,983.00 |
| lt_q90 | 421.29 | 8,100,081.00 |
| gt_q90 | 527.55 | 899,747.00 |
| lt_q99 | 798.34 | 8,909,988.00 |
| gt_q99 | 651.43 | 89,843.00 |
| is_null | 28.50 | 1,000,000.00 |
| is_not_null | 105.59 | 9,000,000.00 |

### Workload 54: int64 / hotspot_moderate

0_to_30000 / shuffled / NULL 50.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hottest | 7.42 | 930.00 |
| eq_hot | 7.54 | 857.57 |
| eq_cold | 3.25 | 88.57 |
| eq_miss | 0.11 | 0.00 |
| ne_hit | 121.37 | 4,999,142.43 |
| lt_q01 | 404.05 | 50,293.00 |
| gt_q01 | 551.50 | 4,949,619.00 |
| lt_q11 | 1,571.28 | 549,983.00 |
| gt_q11 | 2,639.32 | 4,449,917.00 |
| lt_q33 | 271.46 | 1,649,989.00 |
| gt_q33 | 399.89 | 3,349,927.00 |
| lt_q50 | 259.42 | 2,499,974.00 |
| gt_q50 | 176.56 | 2,499,942.00 |
| lt_q77 | 290.45 | 3,850,042.00 |
| gt_q77 | 379.90 | 1,149,870.00 |
| lt_q90 | 258.35 | 4,499,937.00 |
| gt_q90 | 1,887.79 | 499,251.00 |
| lt_q99 | 541.57 | 4,950,051.00 |
| gt_q99 | 372.84 | 49,867.00 |
| is_null | 31.72 | 5,000,000.00 |
| is_not_null | 94.82 | 5,000,000.00 |

### Workload 55: int64 / hotspot_moderate

0_to_type_max / ascending / NULL 0.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hottest | 0.67 | 1,808.00 |
| eq_hot | 0.77 | 1,686.43 |
| eq_cold | 0.68 | 1.00 |
| eq_miss | 0.12 | 0.00 |
| ne_hit | 11.85 | 9,998,313.57 |
| lt_q01 | 109.57 | 100,000.00 |
| gt_q01 | 125.07 | 9,899,999.00 |
| lt_q11 | 52.57 | 1,100,536.00 |
| gt_q11 | 63.19 | 8,899,463.00 |
| lt_q33 | 406.72 | 3,300,064.00 |
| gt_q33 | 221.19 | 6,699,935.00 |
| lt_q50 | 133.21 | 5,000,000.00 |
| gt_q50 | 357.81 | 4,999,999.00 |
| lt_q77 | 303.58 | 7,700,000.00 |
| gt_q77 | 294.36 | 2,299,999.00 |
| lt_q90 | 372.56 | 9,000,000.00 |
| gt_q90 | 380.58 | 999,999.00 |
| lt_q99 | 143.23 | 9,899,771.00 |
| gt_q99 | 121.04 | 98,623.00 |
| is_null | 0.06 | 0.00 |
| is_not_null | 7.30 | 10,000,000.00 |

### Workload 56: int64 / hotspot_moderate

0_to_type_max / ascending / NULL 10.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hottest | 1.02 | 1,634.00 |
| eq_hot | 0.72 | 1,521.43 |
| eq_cold | 0.69 | 1.00 |
| eq_miss | 0.11 | 0.00 |
| ne_hit | 107.19 | 8,998,478.57 |
| lt_q01 | 201.29 | 90,000.00 |
| gt_q01 | 314.03 | 8,909,999.00 |
| lt_q11 | 35.01 | 990,733.00 |
| gt_q11 | 153.28 | 8,009,266.00 |
| lt_q33 | 197.16 | 2,970,403.00 |
| gt_q33 | 408.17 | 6,029,596.00 |
| lt_q50 | 307.91 | 4,500,000.00 |
| gt_q50 | 279.82 | 4,499,999.00 |
| lt_q77 | 152.54 | 6,930,000.00 |
| gt_q77 | 217.91 | 2,069,999.00 |
| lt_q90 | 325.56 | 8,100,000.00 |
| gt_q90 | 324.92 | 899,999.00 |
| lt_q99 | 259.88 | 8,909,652.00 |
| gt_q99 | 143.20 | 88,895.00 |
| is_null | 29.56 | 1,000,000.00 |
| is_not_null | 103.25 | 9,000,000.00 |

### Workload 57: int64 / hotspot_moderate

0_to_type_max / ascending / NULL 50.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hottest | 0.68 | 930.00 |
| eq_hot | 0.66 | 857.57 |
| eq_cold | 0.76 | 1.00 |
| eq_miss | 0.11 | 0.00 |
| ne_hit | 97.92 | 4,999,142.43 |
| lt_q01 | 219.24 | 50,000.00 |
| gt_q01 | 320.11 | 4,949,999.00 |
| lt_q11 | 27.99 | 549,740.00 |
| gt_q11 | 158.49 | 4,449,425.00 |
| lt_q33 | 73.78 | 1,649,873.00 |
| gt_q33 | 377.27 | 3,349,327.00 |
| lt_q50 | 235.85 | 2,500,000.00 |
| gt_q50 | 302.61 | 2,499,999.00 |
| lt_q77 | 153.87 | 3,850,000.00 |
| gt_q77 | 273.76 | 1,149,999.00 |
| lt_q90 | 397.41 | 4,500,000.00 |
| gt_q90 | 413.82 | 499,999.00 |
| lt_q99 | 301.59 | 4,950,000.00 |
| gt_q99 | 196.80 | 49,999.00 |
| is_null | 28.88 | 5,000,000.00 |
| is_not_null | 94.18 | 5,000,000.00 |

### Workload 58: int64 / hotspot_moderate

0_to_type_max / shuffled / NULL 0.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hottest | 8.27 | 1,808.00 |
| eq_hot | 8.43 | 1,686.43 |
| eq_cold | 1.03 | 1.00 |
| eq_miss | 0.11 | 0.00 |
| ne_hit | 51.81 | 9,998,313.57 |
| lt_q01 | 830.72 | 100,000.00 |
| gt_q01 | 947.21 | 9,899,999.00 |
| lt_q11 | 253.18 | 1,100,536.00 |
| gt_q11 | 309.19 | 8,899,463.00 |
| lt_q33 | 859.55 | 3,300,064.00 |
| gt_q33 | 759.27 | 6,699,935.00 |
| lt_q50 | 234.63 | 5,000,000.00 |
| gt_q50 | 553.06 | 4,999,999.00 |
| lt_q77 | 774.30 | 7,700,000.00 |
| gt_q77 | 809.43 | 2,299,999.00 |
| lt_q90 | 801.67 | 9,000,000.00 |
| gt_q90 | 848.56 | 999,999.00 |
| lt_q99 | 975.52 | 9,899,771.00 |
| gt_q99 | 840.20 | 98,623.00 |
| is_null | 0.06 | 0.00 |
| is_not_null | 7.32 | 10,000,000.00 |

### Workload 59: int64 / hotspot_moderate

0_to_type_max / shuffled / NULL 10.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hottest | 8.21 | 1,634.00 |
| eq_hot | 8.34 | 1,521.43 |
| eq_cold | 0.71 | 1.00 |
| eq_miss | 0.12 | 0.00 |
| ne_hit | 128.24 | 8,998,478.57 |
| lt_q01 | 851.55 | 90,000.00 |
| gt_q01 | 1,029.71 | 8,909,999.00 |
| lt_q11 | 205.30 | 990,733.00 |
| gt_q11 | 316.78 | 8,009,266.00 |
| lt_q33 | 533.86 | 2,970,403.00 |
| gt_q33 | 869.51 | 6,029,596.00 |
| lt_q50 | 498.42 | 4,500,000.00 |
| gt_q50 | 440.92 | 4,499,999.00 |
| lt_q77 | 540.57 | 6,930,000.00 |
| gt_q77 | 628.77 | 2,069,999.00 |
| lt_q90 | 661.08 | 8,100,000.00 |
| gt_q90 | 770.74 | 899,999.00 |
| lt_q99 | 1,005.54 | 8,909,652.00 |
| gt_q99 | 769.98 | 88,895.00 |
| is_null | 30.53 | 1,000,000.00 |
| is_not_null | 111.18 | 9,000,000.00 |

### Workload 60: int64 / hotspot_moderate

0_to_type_max / shuffled / NULL 50.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hottest | 7.42 | 930.00 |
| eq_hot | 7.60 | 857.57 |
| eq_cold | 0.70 | 1.00 |
| eq_miss | 0.11 | 0.00 |
| ne_hit | 229.30 | 4,999,142.43 |
| lt_q01 | 1,450.63 | 50,000.00 |
| gt_q01 | 1,677.21 | 4,949,999.00 |
| lt_q11 | 1,963.45 | 549,740.00 |
| gt_q11 | 3,200.16 | 4,449,425.00 |
| lt_q33 | 251.62 | 1,649,873.00 |
| gt_q33 | 1,040.43 | 3,349,327.00 |
| lt_q50 | 584.86 | 2,500,000.00 |
| gt_q50 | 727.31 | 2,499,999.00 |
| lt_q77 | 571.93 | 3,850,000.00 |
| gt_q77 | 934.22 | 1,149,999.00 |
| lt_q90 | 1,266.27 | 4,500,000.00 |
| gt_q90 | 3,797.94 | 499,999.00 |
| lt_q99 | 1,339.54 | 4,950,000.00 |
| gt_q99 | 1,230.86 | 49,999.00 |
| is_null | 31.05 | 5,000,000.00 |
| is_not_null | 149.82 | 5,000,000.00 |

### Workload 61: int64 / hotspot_extreme

0_to_30000 / ascending / NULL 0.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hottest | 0.92 | 30,457.00 |
| eq_hot | 0.97 | 30,065.14 |
| eq_cold | 0.64 | 37.71 |
| eq_miss | 0.11 | 0.00 |
| ne_hit | 9.87 | 9,969,934.86 |
| lt_q01 | 10.54 | 93,823.00 |
| gt_q01 | 12.11 | 9,876,245.00 |
| lt_q11 | 12.91 | 1,104,892.00 |
| gt_q11 | 21.66 | 8,895,066.00 |
| lt_q33 | 40.90 | 3,300,015.00 |
| gt_q33 | 61.43 | 6,699,941.00 |
| lt_q50 | 3.24 | 5,008,041.00 |
| gt_q50 | 12.24 | 4,991,928.00 |
| lt_q77 | 16.12 | 7,712,946.00 |
| gt_q77 | 22.25 | 2,287,026.00 |
| lt_q90 | 40.01 | 8,991,374.00 |
| gt_q90 | 34.22 | 978,825.00 |
| lt_q99 | 13.19 | 9,901,757.00 |
| gt_q99 | 24.19 | 98,201.00 |
| is_null | 0.07 | 0.00 |
| is_not_null | 7.16 | 10,000,000.00 |

### Workload 62: int64 / hotspot_extreme

0_to_30000 / ascending / NULL 10.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hottest | 0.85 | 27,406.00 |
| eq_hot | 1.04 | 27,084.57 |
| eq_cold | 0.60 | 28.71 |
| eq_miss | 0.10 | 0.00 |
| ne_hit | 109.22 | 8,972,915.43 |
| lt_q01 | 18.63 | 84,304.00 |
| gt_q01 | 118.73 | 8,888,705.00 |
| lt_q11 | 10.09 | 994,720.00 |
| gt_q11 | 114.01 | 8,005,255.00 |
| lt_q33 | 56.30 | 2,969,994.00 |
| gt_q33 | 153.70 | 6,029,977.00 |
| lt_q50 | 14.71 | 4,506,514.00 |
| gt_q50 | 103.97 | 4,493,455.00 |
| lt_q77 | 46.54 | 6,940,840.00 |
| gt_q77 | 113.29 | 2,059,118.00 |
| lt_q90 | 54.45 | 8,091,577.00 |
| gt_q90 | 51.50 | 881,562.00 |
| lt_q99 | 112.69 | 8,911,728.00 |
| gt_q99 | 22.07 | 88,244.00 |
| is_null | 31.07 | 1,000,000.00 |
| is_not_null | 102.31 | 9,000,000.00 |

### Workload 63: int64 / hotspot_extreme

0_to_30000 / ascending / NULL 50.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hottest | 0.96 | 15,275.00 |
| eq_hot | 1.08 | 15,094.71 |
| eq_cold | 0.68 | 17.00 |
| eq_miss | 0.11 | 0.00 |
| ne_hit | 105.74 | 4,984,905.29 |
| lt_q01 | 13.32 | 46,827.00 |
| gt_q01 | 120.22 | 4,938,137.00 |
| lt_q11 | 19.34 | 552,965.00 |
| gt_q11 | 118.44 | 4,447,007.00 |
| lt_q33 | 52.65 | 1,649,997.00 |
| gt_q33 | 134.91 | 3,349,983.00 |
| lt_q50 | 15.03 | 2,503,661.00 |
| gt_q50 | 105.16 | 2,496,321.00 |
| lt_q77 | 53.67 | 3,856,494.00 |
| gt_q77 | 147.18 | 1,143,493.00 |
| lt_q90 | 61.71 | 4,495,298.00 |
| gt_q90 | 68.20 | 489,839.00 |
| lt_q99 | 119.06 | 4,950,962.00 |
| gt_q99 | 27.94 | 49,021.00 |
| is_null | 33.14 | 5,000,000.00 |
| is_not_null | 100.85 | 5,000,000.00 |

### Workload 64: int64 / hotspot_extreme

0_to_30000 / shuffled / NULL 0.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hottest | 8.98 | 30,457.00 |
| eq_hot | 9.17 | 30,065.14 |
| eq_cold | 1.83 | 37.71 |
| eq_miss | 0.11 | 0.00 |
| ne_hit | 73.10 | 9,969,934.86 |
| lt_q01 | 609.14 | 93,823.00 |
| gt_q01 | 721.55 | 9,876,245.00 |
| lt_q11 | 195.36 | 1,104,892.00 |
| gt_q11 | 264.54 | 8,895,066.00 |
| lt_q33 | 386.41 | 3,300,015.00 |
| gt_q33 | 531.39 | 6,699,941.00 |
| lt_q50 | 31.79 | 5,008,041.00 |
| gt_q50 | 118.17 | 4,991,928.00 |
| lt_q77 | 260.34 | 7,712,946.00 |
| gt_q77 | 328.58 | 2,287,026.00 |
| lt_q90 | 414.93 | 8,991,374.00 |
| gt_q90 | 403.12 | 978,825.00 |
| lt_q99 | 467.42 | 9,901,757.00 |
| gt_q99 | 725.44 | 98,201.00 |
| is_null | 0.06 | 0.00 |
| is_not_null | 7.29 | 10,000,000.00 |

### Workload 65: int64 / hotspot_extreme

0_to_30000 / shuffled / NULL 10.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hottest | 9.58 | 27,406.00 |
| eq_hot | 9.06 | 27,084.57 |
| eq_cold | 1.69 | 28.71 |
| eq_miss | 0.11 | 0.00 |
| ne_hit | 151.54 | 8,972,915.43 |
| lt_q01 | 579.41 | 84,304.00 |
| gt_q01 | 730.11 | 8,888,705.00 |
| lt_q11 | 185.38 | 994,720.00 |
| gt_q11 | 309.08 | 8,005,255.00 |
| lt_q33 | 410.71 | 2,969,994.00 |
| gt_q33 | 532.18 | 6,029,977.00 |
| lt_q50 | 33.63 | 4,506,514.00 |
| gt_q50 | 164.35 | 4,493,455.00 |
| lt_q77 | 246.20 | 6,940,840.00 |
| gt_q77 | 356.27 | 2,059,118.00 |
| lt_q90 | 376.63 | 8,091,577.00 |
| gt_q90 | 423.06 | 881,562.00 |
| lt_q99 | 515.45 | 8,911,728.00 |
| gt_q99 | 679.23 | 88,244.00 |
| is_null | 28.51 | 1,000,000.00 |
| is_not_null | 102.72 | 9,000,000.00 |

### Workload 66: int64 / hotspot_extreme

0_to_30000 / shuffled / NULL 50.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hottest | 8.39 | 15,275.00 |
| eq_hot | 8.41 | 15,094.71 |
| eq_cold | 1.24 | 17.00 |
| eq_miss | 0.11 | 0.00 |
| ne_hit | 132.18 | 4,984,905.29 |
| lt_q01 | 378.51 | 46,827.00 |
| gt_q01 | 439.16 | 4,938,137.00 |
| lt_q11 | 1,562.62 | 552,965.00 |
| gt_q11 | 2,632.16 | 4,447,007.00 |
| lt_q33 | 273.62 | 1,649,997.00 |
| gt_q33 | 384.05 | 3,349,983.00 |
| lt_q50 | 34.96 | 2,503,661.00 |
| gt_q50 | 150.04 | 2,496,321.00 |
| lt_q77 | 182.26 | 3,856,494.00 |
| gt_q77 | 279.21 | 1,143,493.00 |
| lt_q90 | 253.28 | 4,495,298.00 |
| gt_q90 | 2,037.48 | 489,839.00 |
| lt_q99 | 303.22 | 4,950,962.00 |
| gt_q99 | 406.51 | 49,021.00 |
| is_null | 31.21 | 5,000,000.00 |
| is_not_null | 104.49 | 5,000,000.00 |

### Workload 67: int64 / hotspot_extreme

0_to_type_max / ascending / NULL 0.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hottest | 1.39 | 30,457.00 |
| eq_hot | 1.09 | 30,065.14 |
| eq_cold | 0.68 | 1.00 |
| eq_miss | 0.11 | 0.00 |
| ne_hit | 9.00 | 9,969,934.86 |
| lt_q01 | 101.36 | 97,650.00 |
| gt_q01 | 17.66 | 9,872,418.00 |
| lt_q11 | 21.21 | 1,113,919.00 |
| gt_q11 | 29.62 | 8,886,080.00 |
| lt_q33 | 15.81 | 3,300,000.00 |
| gt_q33 | 289.18 | 6,699,999.00 |
| lt_q50 | 5.35 | 4,988,041.00 |
| gt_q50 | 8.78 | 4,982,000.00 |
| lt_q77 | 314.95 | 7,700,000.00 |
| gt_q77 | 316.73 | 2,299,999.00 |
| lt_q90 | 27.06 | 9,013,077.00 |
| gt_q90 | 33.55 | 986,922.00 |
| lt_q99 | 277.42 | 9,900,000.00 |
| gt_q99 | 269.27 | 99,999.00 |
| is_null | 0.06 | 0.00 |
| is_not_null | 7.12 | 10,000,000.00 |

### Workload 68: int64 / hotspot_extreme

0_to_type_max / ascending / NULL 10.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hottest | 1.07 | 27,406.00 |
| eq_hot | 1.06 | 27,084.57 |
| eq_cold | 0.72 | 1.00 |
| eq_miss | 0.11 | 0.00 |
| ne_hit | 104.86 | 8,972,915.43 |
| lt_q01 | 91.27 | 87,962.00 |
| gt_q01 | 111.72 | 8,885,047.00 |
| lt_q11 | 19.82 | 1,003,186.00 |
| gt_q11 | 125.18 | 7,996,813.00 |
| lt_q33 | 26.71 | 2,970,226.00 |
| gt_q33 | 115.10 | 6,029,773.00 |
| lt_q50 | 18.12 | 4,488,887.00 |
| gt_q50 | 91.90 | 4,484,148.00 |
| lt_q77 | 341.58 | 6,930,000.00 |
| gt_q77 | 387.02 | 2,069,999.00 |
| lt_q90 | 58.79 | 8,111,072.00 |
| gt_q90 | 146.31 | 888,927.00 |
| lt_q99 | 384.47 | 8,910,000.00 |
| gt_q99 | 277.29 | 89,999.00 |
| is_null | 30.00 | 1,000,000.00 |
| is_not_null | 103.67 | 9,000,000.00 |

### Workload 69: int64 / hotspot_extreme

0_to_type_max / ascending / NULL 50.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hottest | 1.15 | 15,275.00 |
| eq_hot | 1.05 | 15,094.71 |
| eq_cold | 0.69 | 1.00 |
| eq_miss | 0.10 | 0.00 |
| ne_hit | 97.93 | 4,984,905.29 |
| lt_q01 | 57.09 | 48,794.00 |
| gt_q01 | 103.98 | 4,936,170.00 |
| lt_q11 | 15.63 | 542,793.00 |
| gt_q11 | 105.22 | 4,442,208.00 |
| lt_q33 | 30.39 | 1,650,618.00 |
| gt_q33 | 109.51 | 3,349,381.00 |
| lt_q50 | 17.92 | 2,494,083.00 |
| gt_q50 | 85.82 | 2,490,804.00 |
| lt_q77 | 319.69 | 3,850,000.00 |
| gt_q77 | 435.77 | 1,149,999.00 |
| lt_q90 | 60.48 | 4,506,372.00 |
| gt_q90 | 131.88 | 493,627.00 |
| lt_q99 | 293.61 | 4,950,000.00 |
| gt_q99 | 198.77 | 49,999.00 |
| is_null | 31.67 | 5,000,000.00 |
| is_not_null | 95.68 | 5,000,000.00 |

### Workload 70: int64 / hotspot_extreme

0_to_type_max / shuffled / NULL 0.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hottest | 9.64 | 30,457.00 |
| eq_hot | 10.20 | 30,065.14 |
| eq_cold | 0.68 | 1.00 |
| eq_miss | 0.11 | 0.00 |
| ne_hit | 74.33 | 9,969,934.86 |
| lt_q01 | 818.98 | 97,650.00 |
| gt_q01 | 702.95 | 9,872,418.00 |
| lt_q11 | 197.97 | 1,113,919.00 |
| gt_q11 | 281.84 | 8,886,080.00 |
| lt_q33 | 266.57 | 3,300,000.00 |
| gt_q33 | 907.38 | 6,699,999.00 |
| lt_q50 | 73.79 | 4,988,041.00 |
| gt_q50 | 102.71 | 4,982,000.00 |
| lt_q77 | 758.42 | 7,700,000.00 |
| gt_q77 | 868.41 | 2,299,999.00 |
| lt_q90 | 345.56 | 9,013,077.00 |
| gt_q90 | 429.53 | 986,922.00 |
| lt_q99 | 1,273.99 | 9,900,000.00 |
| gt_q99 | 1,441.61 | 99,999.00 |
| is_null | 0.06 | 0.00 |
| is_not_null | 7.22 | 10,000,000.00 |

### Workload 71: int64 / hotspot_extreme

0_to_type_max / shuffled / NULL 10.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hottest | 10.11 | 27,406.00 |
| eq_hot | 9.30 | 27,084.57 |
| eq_cold | 0.75 | 1.00 |
| eq_miss | 0.11 | 0.00 |
| ne_hit | 151.21 | 8,972,915.43 |
| lt_q01 | 700.56 | 87,962.00 |
| gt_q01 | 738.81 | 8,885,047.00 |
| lt_q11 | 177.29 | 1,003,186.00 |
| gt_q11 | 297.07 | 7,996,813.00 |
| lt_q33 | 217.54 | 2,970,226.00 |
| gt_q33 | 350.69 | 6,029,773.00 |
| lt_q50 | 75.04 | 4,488,887.00 |
| gt_q50 | 150.85 | 4,484,148.00 |
| lt_q77 | 751.47 | 6,930,000.00 |
| gt_q77 | 839.69 | 2,069,999.00 |
| lt_q90 | 321.84 | 8,111,072.00 |
| gt_q90 | 419.01 | 888,927.00 |
| lt_q99 | 1,231.79 | 8,910,000.00 |
| gt_q99 | 1,051.81 | 89,999.00 |
| is_null | 30.45 | 1,000,000.00 |
| is_not_null | 101.43 | 9,000,000.00 |

### Workload 72: int64 / hotspot_extreme

0_to_type_max / shuffled / NULL 50.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hottest | 8.32 | 15,275.00 |
| eq_hot | 8.46 | 15,094.71 |
| eq_cold | 0.71 | 1.00 |
| eq_miss | 0.11 | 0.00 |
| ne_hit | 133.07 | 4,984,905.29 |
| lt_q01 | 430.28 | 48,794.00 |
| gt_q01 | 485.17 | 4,936,170.00 |
| lt_q11 | 1,621.94 | 542,793.00 |
| gt_q11 | 2,707.17 | 4,442,208.00 |
| lt_q33 | 179.31 | 1,650,618.00 |
| gt_q33 | 271.65 | 3,349,381.00 |
| lt_q50 | 58.31 | 2,494,083.00 |
| gt_q50 | 130.65 | 2,490,804.00 |
| lt_q77 | 549.31 | 3,850,000.00 |
| gt_q77 | 646.75 | 1,149,999.00 |
| lt_q90 | 225.97 | 4,506,372.00 |
| gt_q90 | 1,978.10 | 493,627.00 |
| lt_q99 | 903.55 | 4,950,000.00 |
| gt_q99 | 736.45 | 49,999.00 |
| is_null | 35.85 | 5,000,000.00 |
| is_not_null | 108.71 | 5,000,000.00 |
