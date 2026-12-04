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
| 1 | 11.49 | 0.20 | 11.70 | 28.70 | 116.38 | 113.78 |
| 2 | 10.35 | 0.19 | 10.54 | 36.19 | 87.23 | 87.23 |
| 3 | 5.87 | 0.17 | 6.04 | 25.39 | 92.97 | 92.97 |
| 4 | 11.93 | 1.46 | 13.40 | 89.42 | 139.20 | 139.20 |
| 5 | 11.65 | 1.52 | 13.17 | 85.60 | 143.59 | 143.59 |
| 6 | 7.12 | 1.25 | 8.37 | 62.41 | 144.88 | 141.11 |
| 7 | 5.88 | 54.09 | 59.96 | 193.10 | 144.88 | 129.11 |
| 8 | 5.29 | 49.06 | 54.36 | 184.31 | 144.88 | 111.84 |
| 9 | 3.48 | 27.52 | 31.00 | 107.92 | 112.95 | 112.95 |
| 10 | 11.76 | 30.85 | 42.61 | 222.74 | 202.91 | 202.91 |
| 11 | 11.56 | 22.43 | 33.98 | 203.63 | 213.25 | 196.08 |
| 12 | 5.52 | 13.83 | 19.35 | 121.76 | 213.25 | 191.53 |
| 13 | 11.33 | 0.17 | 11.50 | 28.47 | 67.73 | 67.73 |
| 14 | 10.14 | 0.21 | 10.34 | 36.03 | 94.44 | 94.44 |
| 15 | 5.56 | 0.17 | 5.73 | 25.37 | 98.86 | 98.86 |
| 16 | 13.18 | 1.29 | 14.47 | 83.95 | 138.44 | 138.44 |
| 17 | 11.45 | 1.20 | 12.65 | 79.87 | 145.69 | 145.69 |
| 18 | 6.70 | 1.00 | 7.70 | 56.97 | 145.92 | 138.02 |
| 19 | 8.91 | 9.81 | 18.72 | 111.07 | 145.92 | 127.39 |
| 20 | 8.03 | 11.75 | 19.78 | 110.32 | 145.92 | 136.30 |
| 21 | 4.63 | 7.36 | 11.99 | 66.52 | 97.62 | 86.41 |
| 22 | 12.24 | 8.12 | 20.36 | 144.43 | 173.83 | 173.83 |
| 23 | 10.82 | 7.18 | 18.00 | 133.32 | 191.45 | 191.45 |
| 24 | 6.12 | 5.59 | 11.72 | 83.88 | 191.67 | 170.69 |
| 25 | 10.48 | 0.15 | 10.63 | 9.70 | 57.97 | 57.97 |
| 26 | 9.20 | 0.16 | 9.35 | 19.58 | 191.67 | 162.80 |
| 27 | 5.34 | 0.17 | 5.51 | 18.55 | 191.67 | 163.02 |
| 28 | 13.97 | 0.48 | 14.45 | 64.53 | 263.48 | 263.48 |
| 29 | 12.56 | 0.37 | 12.93 | 61.19 | 291.27 | 291.27 |
| 30 | 7.18 | 0.27 | 7.45 | 42.76 | 291.48 | 277.19 |
| 31 | 10.41 | 1.28 | 11.68 | 25.56 | 70.48 | 70.48 |
| 32 | 8.97 | 0.94 | 9.90 | 33.79 | 291.48 | 242.38 |
| 33 | 5.31 | 0.65 | 5.96 | 25.94 | 291.48 | 242.75 |
| 34 | 13.78 | 0.71 | 14.49 | 73.83 | 291.48 | 263.31 |
| 35 | 12.48 | 0.68 | 13.16 | 69.43 | 291.48 | 275.83 |
| 36 | 7.40 | 0.47 | 7.87 | 46.90 | 291.48 | 259.06 |
| 37 | 11.47 | 0.19 | 11.66 | 28.76 | 291.48 | 127.86 |
| 38 | 10.15 | 0.20 | 10.35 | 36.25 | 291.48 | 153.05 |
| 39 | 5.66 | 0.18 | 5.84 | 25.43 | 291.48 | 154.47 |
| 40 | 11.55 | 1.52 | 13.08 | 89.52 | 291.48 | 159.77 |
| 41 | 10.68 | 1.39 | 12.07 | 85.69 | 291.48 | 171.66 |
| 42 | 6.15 | 1.15 | 7.29 | 62.48 | 291.48 | 146.48 |
| 43 | 5.92 | 53.89 | 59.81 | 231.71 | 116.08 | 116.08 |
| 44 | 5.52 | 48.48 | 54.00 | 219.03 | 291.48 | 132.75 |
| 45 | 3.12 | 27.58 | 30.70 | 127.22 | 291.48 | 116.39 |
| 46 | 10.38 | 30.64 | 41.02 | 261.35 | 291.48 | 203.39 |
| 47 | 9.33 | 26.87 | 36.20 | 238.35 | 291.48 | 205.53 |
| 48 | 5.36 | 13.51 | 18.87 | 141.06 | 291.48 | 178.06 |
| 49 | 11.13 | 0.25 | 11.38 | 28.53 | 291.48 | 140.23 |
| 50 | 10.04 | 0.20 | 10.24 | 36.08 | 291.48 | 156.89 |
| 51 | 5.87 | 0.17 | 6.04 | 25.40 | 291.48 | 133.97 |
| 52 | 12.49 | 1.32 | 13.81 | 84.05 | 291.48 | 150.91 |
| 53 | 11.38 | 1.20 | 12.58 | 79.96 | 291.48 | 159.27 |
| 54 | 6.98 | 1.00 | 7.98 | 57.03 | 291.48 | 142.70 |
| 55 | 8.83 | 13.73 | 22.56 | 130.41 | 291.48 | 137.53 |
| 56 | 7.99 | 10.88 | 18.88 | 127.72 | 291.48 | 152.62 |
| 57 | 5.02 | 5.71 | 10.73 | 76.19 | 92.98 | 92.98 |
| 58 | 11.93 | 8.87 | 20.81 | 163.75 | 291.48 | 178.28 |
| 59 | 12.25 | 6.88 | 19.13 | 150.72 | 291.48 | 178.06 |
| 60 | 6.84 | 3.70 | 10.54 | 93.55 | 291.48 | 155.33 |
| 61 | 10.16 | 0.14 | 10.29 | 9.72 | 116.38 | 105.23 |
| 62 | 9.13 | 0.16 | 9.29 | 19.60 | 291.48 | 147.86 |
| 63 | 5.39 | 0.15 | 5.54 | 18.56 | 291.48 | 149.23 |
| 64 | 13.86 | 0.42 | 14.28 | 64.56 | 291.48 | 251.75 |
| 65 | 12.57 | 0.39 | 12.95 | 61.22 | 291.48 | 273.83 |
| 66 | 7.23 | 0.27 | 7.50 | 42.79 | 291.48 | 262.77 |
| 67 | 9.72 | 1.29 | 11.01 | 29.71 | 116.38 | 105.39 |
| 68 | 8.91 | 1.12 | 10.03 | 37.56 | 291.48 | 237.08 |
| 69 | 5.24 | 0.71 | 5.95 | 28.14 | 291.48 | 234.97 |
| 70 | 14.86 | 0.79 | 15.65 | 77.70 | 329.34 | 329.34 |
| 71 | 12.69 | 0.65 | 13.34 | 72.91 | 346.38 | 346.38 |
| 72 | 7.32 | 0.44 | 7.75 | 48.84 | 346.59 | 330.81 |

## Queries

### Workload 1: int32 / uniform

0_to_30000 / ascending / NULL 0.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hit | 0.59 | 340.14 |
| eq_miss | 0.10 | 0.00 |
| ne_hit | 8.64 | 9,999,659.86 |
| lt_q01 | 30.20 | 100,109.00 |
| gt_q01 | 35.70 | 9,899,529.00 |
| lt_q11 | 25.77 | 1,099,891.00 |
| gt_q11 | 34.19 | 8,899,775.00 |
| lt_q33 | 44.50 | 3,300,159.00 |
| gt_q33 | 85.79 | 6,699,531.00 |
| lt_q50 | 21.23 | 4,999,849.00 |
| gt_q50 | 23.86 | 4,999,804.00 |
| lt_q77 | 90.34 | 7,700,066.00 |
| gt_q77 | 95.30 | 2,299,593.00 |
| lt_q90 | 67.89 | 8,999,909.00 |
| gt_q90 | 69.39 | 999,770.00 |
| lt_q99 | 34.97 | 9,900,136.00 |
| gt_q99 | 25.38 | 99,550.00 |
| is_null | 0.06 | 0.00 |
| is_not_null | 7.01 | 10,000,000.00 |

### Workload 2: int32 / uniform

0_to_30000 / ascending / NULL 10.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hit | 0.61 | 303.43 |
| eq_miss | 0.11 | 0.00 |
| ne_hit | 106.99 | 8,999,696.57 |
| lt_q01 | 33.21 | 90,089.00 |
| gt_q01 | 137.76 | 8,909,583.00 |
| lt_q11 | 75.46 | 990,075.00 |
| gt_q11 | 178.11 | 8,009,621.00 |
| lt_q33 | 52.60 | 2,969,935.00 |
| gt_q33 | 165.55 | 6,029,755.00 |
| lt_q50 | 15.47 | 4,500,017.00 |
| gt_q50 | 104.15 | 4,499,672.00 |
| lt_q77 | 106.60 | 6,929,920.00 |
| gt_q77 | 171.51 | 2,069,763.00 |
| lt_q90 | 110.94 | 8,099,897.00 |
| gt_q90 | 114.46 | 899,810.00 |
| lt_q99 | 140.88 | 8,910,074.00 |
| gt_q99 | 31.31 | 89,642.00 |
| is_null | 29.40 | 1,000,000.00 |
| is_not_null | 102.77 | 9,000,000.00 |

### Workload 3: int32 / uniform

0_to_30000 / ascending / NULL 50.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hit | 0.63 | 169.57 |
| eq_miss | 0.10 | 0.00 |
| ne_hit | 97.76 | 4,999,830.43 |
| lt_q01 | 34.71 | 50,098.00 |
| gt_q01 | 140.23 | 4,949,754.00 |
| lt_q11 | 45.08 | 549,925.00 |
| gt_q11 | 139.64 | 4,449,901.00 |
| lt_q33 | 58.80 | 1,650,004.00 |
| gt_q33 | 135.99 | 3,349,819.00 |
| lt_q50 | 63.14 | 2,500,079.00 |
| gt_q50 | 91.02 | 2,499,751.00 |
| lt_q77 | 84.17 | 3,850,016.00 |
| gt_q77 | 162.59 | 1,149,810.00 |
| lt_q90 | 88.48 | 4,500,028.00 |
| gt_q90 | 89.21 | 499,809.00 |
| lt_q99 | 116.93 | 4,950,051.00 |
| gt_q99 | 15.41 | 49,752.00 |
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
| gt_q33 | 645.79 | 6,699,531.00 |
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
| eq_miss | 0.11 | 0.00 |
| ne_hit | 128.88 | 8,999,696.57 |
| lt_q01 | 648.02 | 90,089.00 |
| gt_q01 | 845.55 | 8,909,583.00 |
| lt_q11 | 223.18 | 990,075.00 |
| gt_q11 | 339.08 | 8,009,621.00 |
| lt_q33 | 393.46 | 2,969,935.00 |
| gt_q33 | 651.99 | 6,029,755.00 |
| lt_q50 | 31.94 | 4,500,017.00 |
| gt_q50 | 163.40 | 4,499,672.00 |
| lt_q77 | 478.76 | 6,929,920.00 |
| gt_q77 | 574.92 | 2,069,763.00 |
| lt_q90 | 430.38 | 8,099,897.00 |
| gt_q90 | 535.94 | 899,810.00 |
| lt_q99 | 821.35 | 8,910,074.00 |
| gt_q99 | 784.69 | 89,642.00 |
| is_null | 31.89 | 1,000,000.00 |
| is_not_null | 105.77 | 9,000,000.00 |

### Workload 6: int32 / uniform

0_to_30000 / shuffled / NULL 50.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hit | 5.06 | 169.57 |
| eq_miss | 0.11 | 0.00 |
| ne_hit | 111.14 | 4,999,830.43 |
| lt_q01 | 431.66 | 50,098.00 |
| gt_q01 | 577.17 | 4,949,754.00 |
| lt_q11 | 1789.66 | 549,925.00 |
| gt_q11 | 2698.15 | 4,449,901.00 |
| lt_q33 | 405.41 | 1,650,004.00 |
| gt_q33 | 444.22 | 3,349,819.00 |
| lt_q50 | 338.06 | 2,500,079.00 |
| gt_q50 | 173.17 | 2,499,751.00 |
| lt_q77 | 290.05 | 3,850,016.00 |
| gt_q77 | 412.21 | 1,149,810.00 |
| lt_q90 | 316.76 | 4,500,028.00 |
| gt_q90 | 2149.15 | 499,809.00 |
| lt_q99 | 632.62 | 4,950,051.00 |
| gt_q99 | 398.95 | 49,752.00 |
| is_null | 32.42 | 5,000,000.00 |
| is_not_null | 104.16 | 5,000,000.00 |

### Workload 7: int32 / uniform

0_to_type_max / ascending / NULL 0.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hit | 0.69 | 1.00 |
| eq_miss | 0.11 | 0.00 |
| ne_hit | 8.34 | 9,999,999.00 |
| lt_q01 | 7.89 | 100,000.00 |
| gt_q01 | 16.15 | 9,899,999.00 |
| lt_q11 | 21.03 | 1,100,000.00 |
| gt_q11 | 27.49 | 8,899,999.00 |
| lt_q33 | 586.06 | 3,300,000.00 |
| gt_q33 | 70.84 | 6,699,999.00 |
| lt_q50 | 555.05 | 5,000,000.00 |
| gt_q50 | 10.50 | 4,999,999.00 |
| lt_q77 | 65.61 | 7,700,000.00 |
| gt_q77 | 70.52 | 2,299,999.00 |
| lt_q90 | 68.21 | 9,000,000.00 |
| gt_q90 | 73.02 | 999,999.00 |
| lt_q99 | 23.51 | 9,900,000.00 |
| gt_q99 | 11.29 | 99,999.00 |
| is_null | 0.06 | 0.00 |
| is_not_null | 7.27 | 10,000,000.00 |

### Workload 8: int32 / uniform

0_to_type_max / ascending / NULL 10.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hit | 0.76 | 1.00 |
| eq_miss | 0.12 | 0.00 |
| ne_hit | 109.48 | 8,999,999.00 |
| lt_q01 | 9.26 | 90,000.00 |
| gt_q01 | 116.83 | 8,909,999.00 |
| lt_q11 | 31.47 | 990,000.00 |
| gt_q11 | 180.14 | 8,009,999.00 |
| lt_q33 | 35.63 | 2,970,000.00 |
| gt_q33 | 127.82 | 6,029,999.00 |
| lt_q50 | 15.84 | 4,500,000.00 |
| gt_q50 | 99.47 | 4,499,999.00 |
| lt_q77 | 72.41 | 6,930,000.00 |
| gt_q77 | 135.94 | 2,069,999.00 |
| lt_q90 | 86.85 | 8,100,000.00 |
| gt_q90 | 710.30 | 899,999.00 |
| lt_q99 | 122.86 | 8,910,000.00 |
| gt_q99 | 559.14 | 89,999.00 |
| is_null | 32.62 | 1,000,000.00 |
| is_not_null | 109.35 | 9,000,000.00 |

### Workload 9: int32 / uniform

0_to_type_max / ascending / NULL 50.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hit | 0.71 | 1.00 |
| eq_miss | 0.12 | 0.00 |
| ne_hit | 99.87 | 4,999,999.00 |
| lt_q01 | 10.11 | 50,000.00 |
| gt_q01 | 109.28 | 4,949,999.00 |
| lt_q11 | 23.73 | 550,000.00 |
| gt_q11 | 123.30 | 4,449,999.00 |
| lt_q33 | 37.11 | 1,650,000.00 |
| gt_q33 | 119.73 | 3,349,999.00 |
| lt_q50 | 16.22 | 2,500,000.00 |
| gt_q50 | 87.22 | 2,499,999.00 |
| lt_q77 | 61.64 | 3,850,000.00 |
| gt_q77 | 754.34 | 1,149,999.00 |
| lt_q90 | 70.90 | 4,500,000.00 |
| gt_q90 | 80.52 | 499,999.00 |
| lt_q99 | 150.03 | 4,950,000.00 |
| gt_q99 | 5.58 | 49,999.00 |
| is_null | 32.89 | 5,000,000.00 |
| is_not_null | 99.31 | 5,000,000.00 |

### Workload 10: int32 / uniform

0_to_type_max / shuffled / NULL 0.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hit | 0.71 | 1.00 |
| eq_miss | 0.11 | 0.00 |
| ne_hit | 8.48 | 9,999,999.00 |
| lt_q01 | 699.12 | 100,000.00 |
| gt_q01 | 864.98 | 9,899,999.00 |
| lt_q11 | 217.69 | 1,100,000.00 |
| gt_q11 | 315.12 | 8,899,999.00 |
| lt_q33 | 1410.94 | 3,300,000.00 |
| gt_q33 | 614.96 | 6,699,999.00 |
| lt_q50 | 931.69 | 5,000,000.00 |
| gt_q50 | 99.31 | 4,999,999.00 |
| lt_q77 | 530.73 | 7,700,000.00 |
| gt_q77 | 591.14 | 2,299,999.00 |
| lt_q90 | 467.14 | 9,000,000.00 |
| gt_q90 | 536.21 | 999,999.00 |
| lt_q99 | 839.50 | 9,900,000.00 |
| gt_q99 | 689.82 | 99,999.00 |
| is_null | 0.07 | 0.00 |
| is_not_null | 7.34 | 10,000,000.00 |

### Workload 11: int32 / uniform

0_to_type_max / shuffled / NULL 10.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hit | 0.69 | 1.00 |
| eq_miss | 0.11 | 0.00 |
| ne_hit | 106.70 | 8,999,999.00 |
| lt_q01 | 581.42 | 90,000.00 |
| gt_q01 | 822.03 | 8,909,999.00 |
| lt_q11 | 204.63 | 990,000.00 |
| gt_q11 | 317.89 | 8,009,999.00 |
| lt_q33 | 310.27 | 2,970,000.00 |
| gt_q33 | 422.87 | 6,029,999.00 |
| lt_q50 | 31.91 | 4,500,000.00 |
| gt_q50 | 137.43 | 4,499,999.00 |
| lt_q77 | 360.83 | 6,930,000.00 |
| gt_q77 | 469.06 | 2,069,999.00 |
| lt_q90 | 428.11 | 8,100,000.00 |
| gt_q90 | 535.99 | 899,999.00 |
| lt_q99 | 884.17 | 8,910,000.00 |
| gt_q99 | 1439.14 | 89,999.00 |
| is_null | 32.62 | 1,000,000.00 |
| is_not_null | 102.40 | 9,000,000.00 |

### Workload 12: int32 / uniform

0_to_type_max / shuffled / NULL 50.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hit | 0.68 | 1.00 |
| eq_miss | 0.11 | 0.00 |
| ne_hit | 101.56 | 4,999,999.00 |
| lt_q01 | 279.85 | 50,000.00 |
| gt_q01 | 693.95 | 4,949,999.00 |
| lt_q11 | 1510.36 | 550,000.00 |
| gt_q11 | 2543.69 | 4,449,999.00 |
| lt_q33 | 187.23 | 1,650,000.00 |
| gt_q33 | 288.64 | 3,349,999.00 |
| lt_q50 | 31.49 | 2,500,000.00 |
| gt_q50 | 125.69 | 2,499,999.00 |
| lt_q77 | 218.37 | 3,850,000.00 |
| gt_q77 | 317.00 | 1,149,999.00 |
| lt_q90 | 250.79 | 4,500,000.00 |
| gt_q90 | 1959.20 | 499,999.00 |
| lt_q99 | 541.40 | 4,950,000.00 |
| gt_q99 | 218.38 | 49,999.00 |
| is_null | 38.26 | 5,000,000.00 |
| is_not_null | 93.38 | 5,000,000.00 |

### Workload 13: int32 / hotspot_moderate

0_to_30000 / ascending / NULL 0.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hottest | 0.53 | 1,808.00 |
| eq_hot | 0.60 | 1,686.43 |
| eq_cold | 0.57 | 179.00 |
| eq_miss | 0.11 | 0.00 |
| ne_hit | 11.36 | 9,998,313.57 |
| lt_q01 | 24.11 | 99,415.00 |
| gt_q01 | 38.03 | 9,898,914.00 |
| lt_q11 | 46.06 | 1,100,066.00 |
| gt_q11 | 53.69 | 8,899,730.00 |
| lt_q33 | 30.91 | 3,300,304.00 |
| gt_q33 | 95.94 | 6,699,505.00 |
| lt_q50 | 34.59 | 5,000,769.00 |
| gt_q50 | 15.59 | 4,999,053.00 |
| lt_q77 | 98.27 | 7,699,662.00 |
| gt_q77 | 104.23 | 2,298,674.00 |
| lt_q90 | 85.78 | 8,999,885.00 |
| gt_q90 | 87.50 | 998,416.00 |
| lt_q99 | 40.73 | 9,900,081.00 |
| gt_q99 | 31.59 | 99,744.00 |
| is_null | 0.06 | 0.00 |
| is_not_null | 7.08 | 10,000,000.00 |

### Workload 14: int32 / hotspot_moderate

0_to_30000 / ascending / NULL 10.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hottest | 0.61 | 1,634.00 |
| eq_hot | 0.60 | 1,521.43 |
| eq_cold | 0.56 | 159.43 |
| eq_miss | 0.10 | 0.00 |
| ne_hit | 107.43 | 8,998,478.57 |
| lt_q01 | 30.72 | 89,439.00 |
| gt_q01 | 149.30 | 8,909,041.00 |
| lt_q11 | 82.96 | 989,992.00 |
| gt_q11 | 185.74 | 8,009,837.00 |
| lt_q33 | 52.53 | 2,970,055.00 |
| gt_q33 | 177.13 | 6,029,786.00 |
| lt_q50 | 32.93 | 4,500,046.00 |
| gt_q50 | 126.87 | 4,499,765.00 |
| lt_q77 | 97.56 | 6,929,491.00 |
| gt_q77 | 148.82 | 2,068,983.00 |
| lt_q90 | 108.88 | 8,100,081.00 |
| gt_q90 | 112.73 | 899,747.00 |
| lt_q99 | 126.11 | 8,909,988.00 |
| gt_q99 | 39.13 | 89,843.00 |
| is_null | 29.77 | 1,000,000.00 |
| is_not_null | 103.25 | 9,000,000.00 |

### Workload 15: int32 / hotspot_moderate

0_to_30000 / ascending / NULL 50.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hottest | 0.56 | 930.00 |
| eq_hot | 0.64 | 857.57 |
| eq_cold | 0.56 | 88.57 |
| eq_miss | 0.11 | 0.00 |
| ne_hit | 98.80 | 4,999,142.43 |
| lt_q01 | 32.64 | 50,293.00 |
| gt_q01 | 129.70 | 4,949,619.00 |
| lt_q11 | 44.09 | 549,983.00 |
| gt_q11 | 135.87 | 4,449,917.00 |
| lt_q33 | 46.03 | 1,649,989.00 |
| gt_q33 | 147.16 | 3,349,927.00 |
| lt_q50 | 51.91 | 2,499,974.00 |
| gt_q50 | 96.65 | 2,499,942.00 |
| lt_q77 | 77.23 | 3,850,042.00 |
| gt_q77 | 188.75 | 1,149,870.00 |
| lt_q90 | 72.19 | 4,499,937.00 |
| gt_q90 | 80.40 | 499,251.00 |
| lt_q99 | 119.94 | 4,950,051.00 |
| gt_q99 | 15.17 | 49,867.00 |
| is_null | 28.98 | 5,000,000.00 |
| is_not_null | 96.83 | 5,000,000.00 |

### Workload 16: int32 / hotspot_moderate

0_to_30000 / shuffled / NULL 0.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hottest | 8.00 | 1,808.00 |
| eq_hot | 8.32 | 1,686.43 |
| eq_cold | 4.94 | 179.00 |
| eq_miss | 0.10 | 0.00 |
| ne_hit | 50.86 | 9,998,313.57 |
| lt_q01 | 740.68 | 99,415.00 |
| gt_q01 | 840.02 | 9,898,914.00 |
| lt_q11 | 246.92 | 1,100,066.00 |
| gt_q11 | 303.99 | 8,899,730.00 |
| lt_q33 | 352.81 | 3,300,304.00 |
| gt_q33 | 618.55 | 6,699,505.00 |
| lt_q50 | 265.71 | 5,000,769.00 |
| gt_q50 | 111.41 | 4,999,053.00 |
| lt_q77 | 528.89 | 7,699,662.00 |
| gt_q77 | 582.21 | 2,298,674.00 |
| lt_q90 | 466.35 | 8,999,885.00 |
| gt_q90 | 571.76 | 998,416.00 |
| lt_q99 | 874.33 | 9,900,081.00 |
| gt_q99 | 773.32 | 99,744.00 |
| is_null | 0.06 | 0.00 |
| is_not_null | 7.15 | 10,000,000.00 |

### Workload 17: int32 / hotspot_moderate

0_to_30000 / shuffled / NULL 10.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hottest | 8.04 | 1,634.00 |
| eq_hot | 8.35 | 1,521.43 |
| eq_cold | 4.60 | 159.43 |
| eq_miss | 0.10 | 0.00 |
| ne_hit | 125.61 | 8,998,478.57 |
| lt_q01 | 624.81 | 89,439.00 |
| gt_q01 | 813.94 | 8,909,041.00 |
| lt_q11 | 209.64 | 989,992.00 |
| gt_q11 | 322.50 | 8,009,837.00 |
| lt_q33 | 361.11 | 2,970,055.00 |
| gt_q33 | 586.40 | 6,029,786.00 |
| lt_q50 | 82.16 | 4,500,046.00 |
| gt_q50 | 296.19 | 4,499,765.00 |
| lt_q77 | 453.10 | 6,929,491.00 |
| gt_q77 | 555.01 | 2,068,983.00 |
| lt_q90 | 416.14 | 8,100,081.00 |
| gt_q90 | 522.72 | 899,747.00 |
| lt_q99 | 768.28 | 8,909,988.00 |
| gt_q99 | 658.83 | 89,843.00 |
| is_null | 31.02 | 1,000,000.00 |
| is_not_null | 100.63 | 9,000,000.00 |

### Workload 18: int32 / hotspot_moderate

0_to_30000 / shuffled / NULL 50.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hottest | 7.34 | 930.00 |
| eq_hot | 7.43 | 857.57 |
| eq_cold | 3.23 | 88.57 |
| eq_miss | 0.10 | 0.00 |
| ne_hit | 116.06 | 4,999,142.43 |
| lt_q01 | 429.03 | 50,293.00 |
| gt_q01 | 566.44 | 4,949,619.00 |
| lt_q11 | 1576.69 | 549,983.00 |
| gt_q11 | 2609.78 | 4,449,917.00 |
| lt_q33 | 272.34 | 1,649,989.00 |
| gt_q33 | 400.48 | 3,349,927.00 |
| lt_q50 | 258.66 | 2,499,974.00 |
| gt_q50 | 176.79 | 2,499,942.00 |
| lt_q77 | 290.18 | 3,850,042.00 |
| gt_q77 | 385.76 | 1,149,870.00 |
| lt_q90 | 260.61 | 4,499,937.00 |
| gt_q90 | 1914.92 | 499,251.00 |
| lt_q99 | 546.43 | 4,950,051.00 |
| gt_q99 | 373.31 | 49,867.00 |
| is_null | 31.36 | 5,000,000.00 |
| is_not_null | 93.91 | 5,000,000.00 |

### Workload 19: int32 / hotspot_moderate

0_to_type_max / ascending / NULL 0.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hottest | 0.64 | 1,808.00 |
| eq_hot | 0.71 | 1,686.43 |
| eq_cold | 0.64 | 1.00 |
| eq_miss | 0.11 | 0.00 |
| ne_hit | 11.58 | 9,998,313.57 |
| lt_q01 | 144.17 | 100,000.00 |
| gt_q01 | 151.85 | 9,899,999.00 |
| lt_q11 | 96.96 | 1,100,000.00 |
| gt_q11 | 103.97 | 8,899,999.00 |
| lt_q33 | 216.99 | 3,300,000.00 |
| gt_q33 | 81.65 | 6,699,999.00 |
| lt_q50 | 74.90 | 5,000,000.00 |
| gt_q50 | 310.58 | 4,999,999.00 |
| lt_q77 | 180.37 | 7,700,000.00 |
| gt_q77 | 183.61 | 2,299,999.00 |
| lt_q90 | 203.87 | 9,000,475.00 |
| gt_q90 | 210.58 | 999,524.00 |
| lt_q99 | 227.35 | 9,900,000.00 |
| gt_q99 | 211.54 | 99,999.00 |
| is_null | 0.06 | 0.00 |
| is_not_null | 7.23 | 10,000,000.00 |

### Workload 20: int32 / hotspot_moderate

0_to_type_max / ascending / NULL 10.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hottest | 0.74 | 1,634.00 |
| eq_hot | 0.70 | 1,521.43 |
| eq_cold | 0.65 | 1.00 |
| eq_miss | 0.11 | 0.00 |
| ne_hit | 104.71 | 8,998,478.57 |
| lt_q01 | 199.35 | 90,000.00 |
| gt_q01 | 301.84 | 8,909,999.00 |
| lt_q11 | 99.24 | 990,135.00 |
| gt_q11 | 197.66 | 8,009,864.00 |
| lt_q33 | 37.28 | 2,970,049.00 |
| gt_q33 | 121.74 | 6,029,950.00 |
| lt_q50 | 195.30 | 4,500,000.00 |
| gt_q50 | 238.42 | 4,499,999.00 |
| lt_q77 | 318.98 | 6,930,000.00 |
| gt_q77 | 385.89 | 2,069,999.00 |
| lt_q90 | 173.88 | 8,100,000.00 |
| gt_q90 | 183.92 | 899,999.00 |
| lt_q99 | 357.04 | 8,910,000.00 |
| gt_q99 | 246.54 | 89,999.00 |
| is_null | 28.40 | 1,000,000.00 |
| is_not_null | 99.49 | 9,000,000.00 |

### Workload 21: int32 / hotspot_moderate

0_to_type_max / ascending / NULL 50.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hottest | 0.74 | 930.00 |
| eq_hot | 0.69 | 857.57 |
| eq_cold | 0.68 | 1.00 |
| eq_miss | 0.11 | 0.00 |
| ne_hit | 101.66 | 4,999,142.43 |
| lt_q01 | 262.33 | 50,000.00 |
| gt_q01 | 365.32 | 4,949,999.00 |
| lt_q11 | 27.16 | 549,803.00 |
| gt_q11 | 116.41 | 4,449,349.00 |
| lt_q33 | 237.35 | 1,650,398.00 |
| gt_q33 | 154.85 | 3,349,601.00 |
| lt_q50 | 412.38 | 2,500,000.00 |
| gt_q50 | 110.00 | 2,499,999.00 |
| lt_q77 | 434.89 | 3,850,000.00 |
| gt_q77 | 486.12 | 1,149,999.00 |
| lt_q90 | 151.54 | 4,499,807.00 |
| gt_q90 | 134.99 | 499,376.00 |
| lt_q99 | 175.08 | 4,950,000.00 |
| gt_q99 | 67.80 | 49,999.00 |
| is_null | 32.72 | 5,000,000.00 |
| is_not_null | 98.24 | 5,000,000.00 |

### Workload 22: int32 / hotspot_moderate

0_to_type_max / shuffled / NULL 0.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hottest | 8.34 | 1,808.00 |
| eq_hot | 8.56 | 1,686.43 |
| eq_cold | 0.64 | 1.00 |
| eq_miss | 0.11 | 0.00 |
| ne_hit | 51.21 | 9,998,313.57 |
| lt_q01 | 839.63 | 100,000.00 |
| gt_q01 | 937.71 | 9,899,999.00 |
| lt_q11 | 290.69 | 1,100,000.00 |
| gt_q11 | 357.63 | 8,899,999.00 |
| lt_q33 | 688.98 | 3,300,000.00 |
| gt_q33 | 604.35 | 6,699,999.00 |
| lt_q50 | 180.51 | 5,000,000.00 |
| gt_q50 | 547.23 | 4,999,999.00 |
| lt_q77 | 614.91 | 7,700,000.00 |
| gt_q77 | 684.65 | 2,299,999.00 |
| lt_q90 | 617.96 | 9,000,475.00 |
| gt_q90 | 678.75 | 999,524.00 |
| lt_q99 | 1076.43 | 9,900,000.00 |
| gt_q99 | 935.11 | 99,999.00 |
| is_null | 0.06 | 0.00 |
| is_not_null | 7.03 | 10,000,000.00 |

### Workload 23: int32 / hotspot_moderate

0_to_type_max / shuffled / NULL 10.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hottest | 8.25 | 1,634.00 |
| eq_hot | 8.74 | 1,521.43 |
| eq_cold | 0.68 | 1.00 |
| eq_miss | 0.11 | 0.00 |
| ne_hit | 128.21 | 8,998,478.57 |
| lt_q01 | 856.15 | 90,000.00 |
| gt_q01 | 1008.43 | 8,909,999.00 |
| lt_q11 | 251.47 | 990,135.00 |
| gt_q11 | 364.92 | 8,009,864.00 |
| lt_q33 | 325.21 | 2,970,049.00 |
| gt_q33 | 419.71 | 6,029,950.00 |
| lt_q50 | 344.59 | 4,500,000.00 |
| gt_q50 | 361.47 | 4,499,999.00 |
| lt_q77 | 730.51 | 6,930,000.00 |
| gt_q77 | 840.74 | 2,069,999.00 |
| lt_q90 | 513.21 | 8,100,000.00 |
| gt_q90 | 624.00 | 899,999.00 |
| lt_q99 | 1155.11 | 8,910,000.00 |
| gt_q99 | 924.39 | 89,999.00 |
| is_null | 30.08 | 1,000,000.00 |
| is_not_null | 102.55 | 9,000,000.00 |

### Workload 24: int32 / hotspot_moderate

0_to_type_max / shuffled / NULL 50.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hottest | 7.54 | 930.00 |
| eq_hot | 7.59 | 857.57 |
| eq_cold | 0.69 | 1.00 |
| eq_miss | 0.11 | 0.00 |
| ne_hit | 119.28 | 4,999,142.43 |
| lt_q01 | 737.39 | 50,000.00 |
| gt_q01 | 878.53 | 4,949,999.00 |
| lt_q11 | 1564.74 | 549,803.00 |
| gt_q11 | 2621.61 | 4,449,349.00 |
| lt_q33 | 556.24 | 1,650,398.00 |
| gt_q33 | 408.84 | 3,349,601.00 |
| lt_q50 | 657.86 | 2,500,000.00 |
| gt_q50 | 161.32 | 2,499,999.00 |
| lt_q77 | 624.85 | 3,850,000.00 |
| gt_q77 | 729.48 | 1,149,999.00 |
| lt_q90 | 319.45 | 4,499,807.00 |
| gt_q90 | 2023.10 | 499,376.00 |
| lt_q99 | 602.72 | 4,950,000.00 |
| gt_q99 | 427.77 | 49,999.00 |
| is_null | 30.18 | 5,000,000.00 |
| is_not_null | 98.17 | 5,000,000.00 |

### Workload 25: int32 / hotspot_extreme

0_to_30000 / ascending / NULL 0.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hottest | 0.89 | 30,457.00 |
| eq_hot | 1.00 | 30,065.14 |
| eq_cold | 0.65 | 37.71 |
| eq_miss | 0.11 | 0.00 |
| ne_hit | 10.49 | 9,969,934.86 |
| lt_q01 | 10.79 | 93,823.00 |
| gt_q01 | 12.64 | 9,876,245.00 |
| lt_q11 | 13.93 | 1,104,892.00 |
| gt_q11 | 27.46 | 8,895,066.00 |
| lt_q33 | 49.29 | 3,300,015.00 |
| gt_q33 | 64.79 | 6,699,941.00 |
| lt_q50 | 3.30 | 5,008,041.00 |
| gt_q50 | 10.91 | 4,991,928.00 |
| lt_q77 | 16.96 | 7,712,946.00 |
| gt_q77 | 23.85 | 2,287,026.00 |
| lt_q90 | 41.48 | 8,991,374.00 |
| gt_q90 | 35.11 | 978,825.00 |
| lt_q99 | 12.56 | 9,901,757.00 |
| gt_q99 | 23.62 | 98,201.00 |
| is_null | 0.07 | 0.00 |
| is_not_null | 7.39 | 10,000,000.00 |

### Workload 26: int32 / hotspot_extreme

0_to_30000 / ascending / NULL 10.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hottest | 0.83 | 27,406.00 |
| eq_hot | 0.93 | 27,084.57 |
| eq_cold | 0.59 | 28.71 |
| eq_miss | 0.10 | 0.00 |
| ne_hit | 106.79 | 8,972,915.43 |
| lt_q01 | 17.56 | 84,304.00 |
| gt_q01 | 115.80 | 8,888,705.00 |
| lt_q11 | 10.17 | 994,720.00 |
| gt_q11 | 107.66 | 8,005,255.00 |
| lt_q33 | 56.21 | 2,969,994.00 |
| gt_q33 | 148.39 | 6,029,977.00 |
| lt_q50 | 14.93 | 4,506,514.00 |
| gt_q50 | 101.07 | 4,493,455.00 |
| lt_q77 | 47.19 | 6,940,840.00 |
| gt_q77 | 109.86 | 2,059,118.00 |
| lt_q90 | 53.04 | 8,091,577.00 |
| gt_q90 | 50.49 | 881,562.00 |
| lt_q99 | 108.74 | 8,911,728.00 |
| gt_q99 | 22.11 | 88,244.00 |
| is_null | 31.12 | 1,000,000.00 |
| is_not_null | 102.89 | 9,000,000.00 |

### Workload 27: int32 / hotspot_extreme

0_to_30000 / ascending / NULL 50.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hottest | 0.88 | 15,275.00 |
| eq_hot | 0.94 | 15,094.71 |
| eq_cold | 0.62 | 17.00 |
| eq_miss | 0.10 | 0.00 |
| ne_hit | 98.91 | 4,984,905.29 |
| lt_q01 | 13.01 | 46,827.00 |
| gt_q01 | 106.11 | 4,938,137.00 |
| lt_q11 | 17.06 | 552,965.00 |
| gt_q11 | 107.54 | 4,447,007.00 |
| lt_q33 | 51.37 | 1,649,997.00 |
| gt_q33 | 129.75 | 3,349,983.00 |
| lt_q50 | 14.94 | 2,503,661.00 |
| gt_q50 | 93.36 | 2,496,321.00 |
| lt_q77 | 47.67 | 3,856,494.00 |
| gt_q77 | 136.62 | 1,143,493.00 |
| lt_q90 | 54.32 | 4,495,298.00 |
| gt_q90 | 64.39 | 489,839.00 |
| lt_q99 | 111.26 | 4,950,962.00 |
| gt_q99 | 26.03 | 49,021.00 |
| is_null | 31.22 | 5,000,000.00 |
| is_not_null | 93.74 | 5,000,000.00 |

### Workload 28: int32 / hotspot_extreme

0_to_30000 / shuffled / NULL 0.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hottest | 9.20 | 30,457.00 |
| eq_hot | 9.32 | 30,065.14 |
| eq_cold | 1.88 | 37.71 |
| eq_miss | 0.13 | 0.00 |
| ne_hit | 76.58 | 9,969,934.86 |
| lt_q01 | 633.80 | 93,823.00 |
| gt_q01 | 691.89 | 9,876,245.00 |
| lt_q11 | 187.68 | 1,104,892.00 |
| gt_q11 | 250.71 | 8,895,066.00 |
| lt_q33 | 387.91 | 3,300,015.00 |
| gt_q33 | 521.90 | 6,699,941.00 |
| lt_q50 | 31.29 | 5,008,041.00 |
| gt_q50 | 111.13 | 4,991,928.00 |
| lt_q77 | 251.13 | 7,712,946.00 |
| gt_q77 | 316.43 | 2,287,026.00 |
| lt_q90 | 397.72 | 8,991,374.00 |
| gt_q90 | 392.94 | 978,825.00 |
| lt_q99 | 485.63 | 9,901,757.00 |
| gt_q99 | 731.69 | 98,201.00 |
| is_null | 0.06 | 0.00 |
| is_not_null | 7.27 | 10,000,000.00 |

### Workload 29: int32 / hotspot_extreme

0_to_30000 / shuffled / NULL 10.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hottest | 8.77 | 27,406.00 |
| eq_hot | 8.79 | 27,084.57 |
| eq_cold | 1.63 | 28.71 |
| eq_miss | 0.10 | 0.00 |
| ne_hit | 145.67 | 8,972,915.43 |
| lt_q01 | 573.15 | 84,304.00 |
| gt_q01 | 693.70 | 8,888,705.00 |
| lt_q11 | 177.91 | 994,720.00 |
| gt_q11 | 290.92 | 8,005,255.00 |
| lt_q33 | 391.45 | 2,969,994.00 |
| gt_q33 | 511.78 | 6,029,977.00 |
| lt_q50 | 31.34 | 4,506,514.00 |
| gt_q50 | 150.19 | 4,493,455.00 |
| lt_q77 | 239.27 | 6,940,840.00 |
| gt_q77 | 344.82 | 2,059,118.00 |
| lt_q90 | 383.05 | 8,091,577.00 |
| gt_q90 | 410.23 | 881,562.00 |
| lt_q99 | 508.56 | 8,911,728.00 |
| gt_q99 | 677.65 | 88,244.00 |
| is_null | 28.27 | 1,000,000.00 |
| is_not_null | 100.32 | 9,000,000.00 |

### Workload 30: int32 / hotspot_extreme

0_to_30000 / shuffled / NULL 50.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hottest | 8.57 | 15,275.00 |
| eq_hot | 8.61 | 15,094.71 |
| eq_cold | 1.24 | 17.00 |
| eq_miss | 0.10 | 0.00 |
| ne_hit | 127.16 | 4,984,905.29 |
| lt_q01 | 348.34 | 46,827.00 |
| gt_q01 | 423.97 | 4,938,137.00 |
| lt_q11 | 1464.93 | 552,965.00 |
| gt_q11 | 2557.93 | 4,447,007.00 |
| lt_q33 | 280.62 | 1,649,997.00 |
| gt_q33 | 375.08 | 3,349,983.00 |
| lt_q50 | 31.42 | 2,503,661.00 |
| gt_q50 | 144.28 | 2,496,321.00 |
| lt_q77 | 183.50 | 3,856,494.00 |
| gt_q77 | 281.86 | 1,143,493.00 |
| lt_q90 | 242.65 | 4,495,298.00 |
| gt_q90 | 1863.63 | 489,839.00 |
| lt_q99 | 290.49 | 4,950,962.00 |
| gt_q99 | 405.79 | 49,021.00 |
| is_null | 31.57 | 5,000,000.00 |
| is_not_null | 93.62 | 5,000,000.00 |

### Workload 31: int32 / hotspot_extreme

0_to_type_max / ascending / NULL 0.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hottest | 1.24 | 30,457.00 |
| eq_hot | 1.42 | 30,065.14 |
| eq_cold | 0.66 | 1.00 |
| eq_miss | 0.11 | 0.00 |
| ne_hit | 9.57 | 9,969,934.86 |
| lt_q01 | 6.26 | 104,987.00 |
| gt_q01 | 12.97 | 9,895,012.00 |
| lt_q11 | 26.22 | 1,113,296.00 |
| gt_q11 | 35.61 | 8,886,703.00 |
| lt_q33 | 267.20 | 3,292,646.00 |
| gt_q33 | 18.07 | 6,677,457.00 |
| lt_q50 | 3.29 | 5,010,733.00 |
| gt_q50 | 12.61 | 4,989,266.00 |
| lt_q77 | 29.07 | 7,702,936.00 |
| gt_q77 | 28.14 | 2,297,063.00 |
| lt_q90 | 23.74 | 9,000,790.00 |
| gt_q90 | 32.82 | 999,209.00 |
| lt_q99 | 23.07 | 9,904,341.00 |
| gt_q99 | 124.37 | 95,658.00 |
| is_null | 0.07 | 0.00 |
| is_not_null | 7.18 | 10,000,000.00 |

### Workload 32: int32 / hotspot_extreme

0_to_type_max / ascending / NULL 10.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hottest | 1.25 | 27,406.00 |
| eq_hot | 1.01 | 27,084.57 |
| eq_cold | 0.70 | 1.00 |
| eq_miss | 0.11 | 0.00 |
| ne_hit | 107.36 | 8,972,915.43 |
| lt_q01 | 4.44 | 94,376.00 |
| gt_q01 | 107.45 | 8,905,623.00 |
| lt_q11 | 15.69 | 1,002,190.00 |
| gt_q11 | 113.49 | 7,997,809.00 |
| lt_q33 | 243.05 | 2,962,986.00 |
| gt_q33 | 110.29 | 6,010,050.00 |
| lt_q50 | 15.08 | 4,509,442.00 |
| gt_q50 | 92.25 | 4,490,557.00 |
| lt_q77 | 53.31 | 6,932,597.00 |
| gt_q77 | 116.51 | 2,067,402.00 |
| lt_q90 | 59.02 | 8,101,084.00 |
| gt_q90 | 129.65 | 898,915.00 |
| lt_q99 | 110.23 | 8,914,053.00 |
| gt_q99 | 112.28 | 85,946.00 |
| is_null | 31.27 | 1,000,000.00 |
| is_not_null | 100.21 | 9,000,000.00 |

### Workload 33: int32 / hotspot_extreme

0_to_type_max / ascending / NULL 50.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hottest | 0.82 | 15,275.00 |
| eq_hot | 1.01 | 15,094.71 |
| eq_cold | 0.62 | 1.00 |
| eq_miss | 0.11 | 0.00 |
| ne_hit | 100.75 | 4,984,905.29 |
| lt_q01 | 7.96 | 52,463.00 |
| gt_q01 | 105.68 | 4,947,536.00 |
| lt_q11 | 13.83 | 542,583.00 |
| gt_q11 | 103.46 | 4,442,452.00 |
| lt_q33 | 150.65 | 1,646,302.00 |
| gt_q33 | 103.45 | 3,338,649.00 |
| lt_q50 | 15.78 | 2,505,536.00 |
| gt_q50 | 85.07 | 2,494,463.00 |
| lt_q77 | 62.63 | 3,852,082.00 |
| gt_q77 | 140.52 | 1,147,917.00 |
| lt_q90 | 58.68 | 4,500,441.00 |
| gt_q90 | 104.66 | 499,558.00 |
| lt_q99 | 107.04 | 4,952,268.00 |
| gt_q99 | 68.04 | 47,731.00 |
| is_null | 28.42 | 5,000,000.00 |
| is_not_null | 93.04 | 5,000,000.00 |

### Workload 34: int32 / hotspot_extreme

0_to_type_max / shuffled / NULL 0.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hottest | 9.11 | 30,457.00 |
| eq_hot | 9.27 | 30,065.14 |
| eq_cold | 0.65 | 1.00 |
| eq_miss | 0.11 | 0.00 |
| ne_hit | 73.21 | 9,969,934.86 |
| lt_q01 | 453.52 | 104,987.00 |
| gt_q01 | 806.27 | 9,895,012.00 |
| lt_q11 | 195.34 | 1,113,296.00 |
| gt_q11 | 255.82 | 8,886,703.00 |
| lt_q33 | 562.01 | 3,292,646.00 |
| gt_q33 | 287.54 | 6,677,457.00 |
| lt_q50 | 31.12 | 5,010,733.00 |
| gt_q50 | 94.37 | 4,989,266.00 |
| lt_q77 | 250.28 | 7,702,936.00 |
| gt_q77 | 314.17 | 2,297,063.00 |
| lt_q90 | 271.53 | 9,000,790.00 |
| gt_q90 | 340.54 | 999,209.00 |
| lt_q99 | 489.93 | 9,904,341.00 |
| gt_q99 | 811.76 | 95,658.00 |
| is_null | 0.06 | 0.00 |
| is_not_null | 7.29 | 10,000,000.00 |

### Workload 35: int32 / hotspot_extreme

0_to_type_max / shuffled / NULL 10.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hottest | 8.91 | 27,406.00 |
| eq_hot | 8.92 | 27,084.57 |
| eq_cold | 0.69 | 1.00 |
| eq_miss | 0.10 | 0.00 |
| ne_hit | 146.62 | 8,972,915.43 |
| lt_q01 | 401.14 | 94,376.00 |
| gt_q01 | 845.49 | 8,905,623.00 |
| lt_q11 | 180.79 | 1,002,190.00 |
| gt_q11 | 298.71 | 7,997,809.00 |
| lt_q33 | 539.18 | 2,962,986.00 |
| gt_q33 | 313.48 | 6,010,050.00 |
| lt_q50 | 31.60 | 4,509,442.00 |
| gt_q50 | 134.70 | 4,490,557.00 |
| lt_q77 | 237.05 | 6,932,597.00 |
| gt_q77 | 347.08 | 2,067,402.00 |
| lt_q90 | 265.21 | 8,101,084.00 |
| gt_q90 | 368.96 | 898,915.00 |
| lt_q99 | 535.04 | 8,914,053.00 |
| gt_q99 | 725.16 | 85,946.00 |
| is_null | 31.86 | 1,000,000.00 |
| is_not_null | 102.53 | 9,000,000.00 |

### Workload 36: int32 / hotspot_extreme

0_to_type_max / shuffled / NULL 50.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hottest | 8.51 | 15,275.00 |
| eq_hot | 8.48 | 15,094.71 |
| eq_cold | 0.66 | 1.00 |
| eq_miss | 0.11 | 0.00 |
| ne_hit | 134.58 | 4,984,905.29 |
| lt_q01 | 158.38 | 52,463.00 |
| gt_q01 | 511.24 | 4,947,536.00 |
| lt_q11 | 1585.21 | 542,583.00 |
| gt_q11 | 2617.45 | 4,442,452.00 |
| lt_q33 | 336.35 | 1,646,302.00 |
| gt_q33 | 259.34 | 3,338,649.00 |
| lt_q50 | 31.74 | 2,505,536.00 |
| gt_q50 | 126.83 | 2,494,463.00 |
| lt_q77 | 181.42 | 3,852,082.00 |
| gt_q77 | 277.68 | 1,147,917.00 |
| lt_q90 | 198.52 | 4,500,441.00 |
| gt_q90 | 2054.52 | 499,558.00 |
| lt_q99 | 330.72 | 4,952,268.00 |
| gt_q99 | 418.71 | 47,731.00 |
| is_null | 33.02 | 5,000,000.00 |
| is_not_null | 99.13 | 5,000,000.00 |

### Workload 37: int64 / uniform

0_to_30000 / ascending / NULL 0.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hit | 0.59 | 340.14 |
| eq_miss | 0.10 | 0.00 |
| ne_hit | 8.82 | 9,999,659.86 |
| lt_q01 | 27.46 | 100,109.00 |
| gt_q01 | 35.65 | 9,899,529.00 |
| lt_q11 | 26.28 | 1,099,891.00 |
| gt_q11 | 34.15 | 8,899,775.00 |
| lt_q33 | 45.14 | 3,300,159.00 |
| gt_q33 | 84.42 | 6,699,531.00 |
| lt_q50 | 21.10 | 4,999,849.00 |
| gt_q50 | 23.80 | 4,999,804.00 |
| lt_q77 | 90.16 | 7,700,066.00 |
| gt_q77 | 95.17 | 2,299,593.00 |
| lt_q90 | 65.35 | 8,999,909.00 |
| gt_q90 | 69.67 | 999,770.00 |
| lt_q99 | 34.77 | 9,900,136.00 |
| gt_q99 | 24.93 | 99,550.00 |
| is_null | 0.06 | 0.00 |
| is_not_null | 7.29 | 10,000,000.00 |

### Workload 38: int64 / uniform

0_to_30000 / ascending / NULL 10.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hit | 0.57 | 303.43 |
| eq_miss | 0.10 | 0.00 |
| ne_hit | 102.47 | 8,999,696.57 |
| lt_q01 | 31.67 | 90,089.00 |
| gt_q01 | 134.60 | 8,909,583.00 |
| lt_q11 | 74.77 | 990,075.00 |
| gt_q11 | 175.82 | 8,009,621.00 |
| lt_q33 | 53.97 | 2,969,935.00 |
| gt_q33 | 165.04 | 6,029,755.00 |
| lt_q50 | 15.54 | 4,500,017.00 |
| gt_q50 | 101.57 | 4,499,672.00 |
| lt_q77 | 103.91 | 6,929,920.00 |
| gt_q77 | 168.59 | 2,069,763.00 |
| lt_q90 | 108.35 | 8,099,897.00 |
| gt_q90 | 113.07 | 899,810.00 |
| lt_q99 | 140.04 | 8,910,074.00 |
| gt_q99 | 30.46 | 89,642.00 |
| is_null | 28.73 | 1,000,000.00 |
| is_not_null | 100.50 | 9,000,000.00 |

### Workload 39: int64 / uniform

0_to_30000 / ascending / NULL 50.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hit | 0.58 | 169.57 |
| eq_miss | 0.10 | 0.00 |
| ne_hit | 95.89 | 4,999,830.43 |
| lt_q01 | 33.56 | 50,098.00 |
| gt_q01 | 128.92 | 4,949,754.00 |
| lt_q11 | 43.60 | 549,925.00 |
| gt_q11 | 134.49 | 4,449,901.00 |
| lt_q33 | 57.81 | 1,650,004.00 |
| gt_q33 | 132.04 | 3,349,819.00 |
| lt_q50 | 62.32 | 2,500,079.00 |
| gt_q50 | 89.49 | 2,499,751.00 |
| lt_q77 | 80.31 | 3,850,016.00 |
| gt_q77 | 158.85 | 1,149,810.00 |
| lt_q90 | 85.95 | 4,500,028.00 |
| gt_q90 | 87.86 | 499,809.00 |
| lt_q99 | 116.21 | 4,950,051.00 |
| gt_q99 | 15.79 | 49,752.00 |
| is_null | 31.13 | 5,000,000.00 |
| is_not_null | 93.58 | 5,000,000.00 |

### Workload 40: int64 / uniform

0_to_30000 / shuffled / NULL 0.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hit | 6.33 | 340.14 |
| eq_miss | 0.10 | 0.00 |
| ne_hit | 45.91 | 9,999,659.86 |
| lt_q01 | 725.76 | 100,109.00 |
| gt_q01 | 818.52 | 9,899,529.00 |
| lt_q11 | 217.00 | 1,099,891.00 |
| gt_q11 | 279.81 | 8,899,775.00 |
| lt_q33 | 422.93 | 3,300,159.00 |
| gt_q33 | 601.50 | 6,699,531.00 |
| lt_q50 | 174.16 | 4,999,849.00 |
| gt_q50 | 193.20 | 4,999,804.00 |
| lt_q77 | 507.25 | 7,700,066.00 |
| gt_q77 | 568.70 | 2,299,593.00 |
| lt_q90 | 446.39 | 8,999,909.00 |
| gt_q90 | 512.40 | 999,770.00 |
| lt_q99 | 821.47 | 9,900,136.00 |
| gt_q99 | 679.18 | 99,550.00 |
| is_null | 0.06 | 0.00 |
| is_not_null | 7.33 | 10,000,000.00 |

### Workload 41: int64 / uniform

0_to_30000 / shuffled / NULL 10.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hit | 6.15 | 303.43 |
| eq_miss | 0.10 | 0.00 |
| ne_hit | 121.94 | 8,999,696.57 |
| lt_q01 | 617.56 | 90,089.00 |
| gt_q01 | 832.62 | 8,909,583.00 |
| lt_q11 | 216.17 | 990,075.00 |
| gt_q11 | 332.09 | 8,009,621.00 |
| lt_q33 | 368.14 | 2,969,935.00 |
| gt_q33 | 620.05 | 6,029,755.00 |
| lt_q50 | 31.11 | 4,500,017.00 |
| gt_q50 | 157.50 | 4,499,672.00 |
| lt_q77 | 466.55 | 6,929,920.00 |
| gt_q77 | 565.26 | 2,069,763.00 |
| lt_q90 | 421.99 | 8,099,897.00 |
| gt_q90 | 530.00 | 899,810.00 |
| lt_q99 | 847.20 | 8,910,074.00 |
| gt_q99 | 650.10 | 89,642.00 |
| is_null | 31.14 | 1,000,000.00 |
| is_not_null | 106.38 | 9,000,000.00 |

### Workload 42: int64 / uniform

0_to_30000 / shuffled / NULL 50.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hit | 4.70 | 169.57 |
| eq_miss | 0.10 | 0.00 |
| ne_hit | 111.13 | 4,999,830.43 |
| lt_q01 | 442.60 | 50,098.00 |
| gt_q01 | 580.20 | 4,949,754.00 |
| lt_q11 | 1429.21 | 549,925.00 |
| gt_q11 | 2465.47 | 4,449,901.00 |
| lt_q33 | 373.94 | 1,650,004.00 |
| gt_q33 | 402.70 | 3,349,819.00 |
| lt_q50 | 341.39 | 2,500,079.00 |
| gt_q50 | 164.56 | 2,499,751.00 |
| lt_q77 | 283.66 | 3,850,016.00 |
| gt_q77 | 383.42 | 1,149,810.00 |
| lt_q90 | 275.99 | 4,500,028.00 |
| gt_q90 | 1981.09 | 499,809.00 |
| lt_q99 | 545.65 | 4,950,051.00 |
| gt_q99 | 370.04 | 49,752.00 |
| is_null | 31.17 | 5,000,000.00 |
| is_not_null | 94.86 | 5,000,000.00 |

### Workload 43: int64 / uniform

0_to_type_max / ascending / NULL 0.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hit | 0.69 | 1.00 |
| eq_miss | 0.11 | 0.00 |
| ne_hit | 8.24 | 9,999,999.00 |
| lt_q01 | 7.29 | 100,000.00 |
| gt_q01 | 15.56 | 9,899,999.00 |
| lt_q11 | 19.93 | 1,100,000.00 |
| gt_q11 | 28.46 | 8,899,999.00 |
| lt_q33 | 29.05 | 3,300,000.00 |
| gt_q33 | 37.87 | 6,699,999.00 |
| lt_q50 | 3.26 | 5,000,000.00 |
| gt_q50 | 9.60 | 4,999,999.00 |
| lt_q77 | 41.56 | 7,700,000.00 |
| gt_q77 | 48.49 | 2,299,999.00 |
| lt_q90 | 48.01 | 9,000,000.00 |
| gt_q90 | 56.14 | 999,999.00 |
| lt_q99 | 21.73 | 9,900,000.00 |
| gt_q99 | 547.53 | 99,999.00 |
| is_null | 0.06 | 0.00 |
| is_not_null | 7.18 | 10,000,000.00 |

### Workload 44: int64 / uniform

0_to_type_max / ascending / NULL 10.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hit | 0.70 | 1.00 |
| eq_miss | 0.11 | 0.00 |
| ne_hit | 102.95 | 8,999,999.00 |
| lt_q01 | 8.98 | 90,000.00 |
| gt_q01 | 111.39 | 8,909,999.00 |
| lt_q11 | 29.02 | 990,000.00 |
| gt_q11 | 162.07 | 8,009,999.00 |
| lt_q33 | 33.76 | 2,970,000.00 |
| gt_q33 | 121.40 | 6,029,999.00 |
| lt_q50 | 15.31 | 4,500,000.00 |
| gt_q50 | 93.65 | 4,499,999.00 |
| lt_q77 | 67.15 | 6,930,000.00 |
| gt_q77 | 129.06 | 2,069,999.00 |
| lt_q90 | 81.15 | 8,100,000.00 |
| gt_q90 | 657.57 | 899,999.00 |
| lt_q99 | 113.70 | 8,910,000.00 |
| gt_q99 | 534.39 | 89,999.00 |
| is_null | 31.35 | 1,000,000.00 |
| is_not_null | 101.00 | 9,000,000.00 |

### Workload 45: int64 / uniform

0_to_type_max / ascending / NULL 50.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hit | 0.69 | 1.00 |
| eq_miss | 0.11 | 0.00 |
| ne_hit | 97.20 | 4,999,999.00 |
| lt_q01 | 9.97 | 50,000.00 |
| gt_q01 | 105.06 | 4,949,999.00 |
| lt_q11 | 23.26 | 550,000.00 |
| gt_q11 | 115.03 | 4,449,999.00 |
| lt_q33 | 34.64 | 1,650,000.00 |
| gt_q33 | 116.29 | 3,349,999.00 |
| lt_q50 | 16.00 | 2,500,000.00 |
| gt_q50 | 85.78 | 2,499,999.00 |
| lt_q77 | 60.95 | 3,850,000.00 |
| gt_q77 | 726.96 | 1,149,999.00 |
| lt_q90 | 67.09 | 4,500,000.00 |
| gt_q90 | 629.42 | 499,999.00 |
| lt_q99 | 107.88 | 4,950,000.00 |
| gt_q99 | 522.27 | 49,999.00 |
| is_null | 31.95 | 5,000,000.00 |
| is_not_null | 96.37 | 5,000,000.00 |

### Workload 46: int64 / uniform

0_to_type_max / shuffled / NULL 0.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hit | 0.76 | 1.00 |
| eq_miss | 0.12 | 0.00 |
| ne_hit | 8.37 | 9,999,999.00 |
| lt_q01 | 673.61 | 100,000.00 |
| gt_q01 | 845.54 | 9,899,999.00 |
| lt_q11 | 210.58 | 1,100,000.00 |
| gt_q11 | 274.93 | 8,899,999.00 |
| lt_q33 | 439.11 | 3,300,000.00 |
| gt_q33 | 411.17 | 6,699,999.00 |
| lt_q50 | 31.57 | 5,000,000.00 |
| gt_q50 | 95.80 | 4,999,999.00 |
| lt_q77 | 399.15 | 7,700,000.00 |
| gt_q77 | 459.45 | 2,299,999.00 |
| lt_q90 | 478.70 | 9,000,000.00 |
| gt_q90 | 548.70 | 999,999.00 |
| lt_q99 | 803.16 | 9,900,000.00 |
| gt_q99 | 1519.46 | 99,999.00 |
| is_null | 0.06 | 0.00 |
| is_not_null | 7.27 | 10,000,000.00 |

### Workload 47: int64 / uniform

0_to_type_max / shuffled / NULL 10.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hit | 0.69 | 1.00 |
| eq_miss | 0.11 | 0.00 |
| ne_hit | 104.38 | 8,999,999.00 |
| lt_q01 | 569.42 | 90,000.00 |
| gt_q01 | 822.86 | 8,909,999.00 |
| lt_q11 | 202.83 | 990,000.00 |
| gt_q11 | 309.00 | 8,009,999.00 |
| lt_q33 | 306.25 | 2,970,000.00 |
| gt_q33 | 416.42 | 6,029,999.00 |
| lt_q50 | 31.72 | 4,500,000.00 |
| gt_q50 | 135.21 | 4,499,999.00 |
| lt_q77 | 363.05 | 6,930,000.00 |
| gt_q77 | 463.31 | 2,069,999.00 |
| lt_q90 | 425.60 | 8,100,000.00 |
| gt_q90 | 535.28 | 899,999.00 |
| lt_q99 | 777.16 | 8,910,000.00 |
| gt_q99 | 1420.52 | 89,999.00 |
| is_null | 28.40 | 1,000,000.00 |
| is_not_null | 100.18 | 9,000,000.00 |

### Workload 48: int64 / uniform

0_to_type_max / shuffled / NULL 50.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hit | 0.68 | 1.00 |
| eq_miss | 0.11 | 0.00 |
| ne_hit | 95.99 | 4,999,999.00 |
| lt_q01 | 219.74 | 50,000.00 |
| gt_q01 | 515.18 | 4,949,999.00 |
| lt_q11 | 1458.11 | 550,000.00 |
| gt_q11 | 2476.22 | 4,449,999.00 |
| lt_q33 | 186.41 | 1,650,000.00 |
| gt_q33 | 288.98 | 3,349,999.00 |
| lt_q50 | 31.41 | 2,500,000.00 |
| gt_q50 | 125.93 | 2,499,999.00 |
| lt_q77 | 221.65 | 3,850,000.00 |
| gt_q77 | 320.40 | 1,149,999.00 |
| lt_q90 | 253.89 | 4,500,000.00 |
| gt_q90 | 2741.33 | 499,999.00 |
| lt_q99 | 374.88 | 4,950,000.00 |
| gt_q99 | 1175.71 | 49,999.00 |
| is_null | 31.02 | 5,000,000.00 |
| is_not_null | 95.25 | 5,000,000.00 |

### Workload 49: int64 / hotspot_moderate

0_to_30000 / ascending / NULL 0.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hottest | 0.55 | 1,808.00 |
| eq_hot | 0.62 | 1,686.43 |
| eq_cold | 0.57 | 179.00 |
| eq_miss | 0.11 | 0.00 |
| ne_hit | 11.72 | 9,998,313.57 |
| lt_q01 | 24.96 | 99,415.00 |
| gt_q01 | 37.62 | 9,898,914.00 |
| lt_q11 | 47.88 | 1,100,066.00 |
| gt_q11 | 56.44 | 8,899,730.00 |
| lt_q33 | 32.12 | 3,300,304.00 |
| gt_q33 | 99.63 | 6,699,505.00 |
| lt_q50 | 35.58 | 5,000,769.00 |
| gt_q50 | 15.93 | 4,999,053.00 |
| lt_q77 | 101.31 | 7,699,662.00 |
| gt_q77 | 100.64 | 2,298,674.00 |
| lt_q90 | 86.00 | 8,999,885.00 |
| gt_q90 | 87.84 | 998,416.00 |
| lt_q99 | 41.23 | 9,900,081.00 |
| gt_q99 | 35.47 | 99,744.00 |
| is_null | 0.06 | 0.00 |
| is_not_null | 7.24 | 10,000,000.00 |

### Workload 50: int64 / hotspot_moderate

0_to_30000 / ascending / NULL 10.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hottest | 0.59 | 1,634.00 |
| eq_hot | 0.62 | 1,521.43 |
| eq_cold | 0.56 | 159.43 |
| eq_miss | 0.10 | 0.00 |
| ne_hit | 104.67 | 8,998,478.57 |
| lt_q01 | 29.80 | 89,439.00 |
| gt_q01 | 135.26 | 8,909,041.00 |
| lt_q11 | 79.28 | 989,992.00 |
| gt_q11 | 177.22 | 8,009,837.00 |
| lt_q33 | 51.32 | 2,970,055.00 |
| gt_q33 | 179.05 | 6,029,786.00 |
| lt_q50 | 31.36 | 4,500,046.00 |
| gt_q50 | 118.59 | 4,499,765.00 |
| lt_q77 | 93.37 | 6,929,491.00 |
| gt_q77 | 164.27 | 2,068,983.00 |
| lt_q90 | 102.03 | 8,100,081.00 |
| gt_q90 | 108.81 | 899,747.00 |
| lt_q99 | 121.63 | 8,909,988.00 |
| gt_q99 | 37.33 | 89,843.00 |
| is_null | 28.78 | 1,000,000.00 |
| is_not_null | 100.73 | 9,000,000.00 |

### Workload 51: int64 / hotspot_moderate

0_to_30000 / ascending / NULL 50.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hottest | 0.55 | 930.00 |
| eq_hot | 0.63 | 857.57 |
| eq_cold | 0.56 | 88.57 |
| eq_miss | 0.10 | 0.00 |
| ne_hit | 97.69 | 4,999,142.43 |
| lt_q01 | 32.73 | 50,293.00 |
| gt_q01 | 127.60 | 4,949,619.00 |
| lt_q11 | 44.16 | 549,983.00 |
| gt_q11 | 135.42 | 4,449,917.00 |
| lt_q33 | 46.52 | 1,649,989.00 |
| gt_q33 | 147.81 | 3,349,927.00 |
| lt_q50 | 51.43 | 2,499,974.00 |
| gt_q50 | 96.63 | 2,499,942.00 |
| lt_q77 | 76.75 | 3,850,042.00 |
| gt_q77 | 186.63 | 1,149,870.00 |
| lt_q90 | 73.48 | 4,499,937.00 |
| gt_q90 | 78.65 | 499,251.00 |
| lt_q99 | 116.43 | 4,950,051.00 |
| gt_q99 | 15.32 | 49,867.00 |
| is_null | 28.82 | 5,000,000.00 |
| is_not_null | 95.10 | 5,000,000.00 |

### Workload 52: int64 / hotspot_moderate

0_to_30000 / shuffled / NULL 0.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hottest | 8.07 | 1,808.00 |
| eq_hot | 8.18 | 1,686.43 |
| eq_cold | 4.94 | 179.00 |
| eq_miss | 0.10 | 0.00 |
| ne_hit | 51.39 | 9,998,313.57 |
| lt_q01 | 671.19 | 99,415.00 |
| gt_q01 | 996.83 | 9,898,914.00 |
| lt_q11 | 239.03 | 1,100,066.00 |
| gt_q11 | 305.20 | 8,899,730.00 |
| lt_q33 | 357.52 | 3,300,304.00 |
| gt_q33 | 592.18 | 6,699,505.00 |
| lt_q50 | 272.08 | 5,000,769.00 |
| gt_q50 | 112.39 | 4,999,053.00 |
| lt_q77 | 508.09 | 7,699,662.00 |
| gt_q77 | 570.26 | 2,298,674.00 |
| lt_q90 | 452.10 | 8,999,885.00 |
| gt_q90 | 514.74 | 998,416.00 |
| lt_q99 | 815.31 | 9,900,081.00 |
| gt_q99 | 675.55 | 99,744.00 |
| is_null | 0.06 | 0.00 |
| is_not_null | 7.30 | 10,000,000.00 |

### Workload 53: int64 / hotspot_moderate

0_to_30000 / shuffled / NULL 10.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hottest | 8.00 | 1,634.00 |
| eq_hot | 8.23 | 1,521.43 |
| eq_cold | 5.13 | 159.43 |
| eq_miss | 0.11 | 0.00 |
| ne_hit | 127.66 | 8,998,478.57 |
| lt_q01 | 607.21 | 89,439.00 |
| gt_q01 | 830.49 | 8,909,041.00 |
| lt_q11 | 210.96 | 989,992.00 |
| gt_q11 | 321.88 | 8,009,837.00 |
| lt_q33 | 363.77 | 2,970,055.00 |
| gt_q33 | 589.88 | 6,029,786.00 |
| lt_q50 | 84.19 | 4,500,046.00 |
| gt_q50 | 298.49 | 4,499,765.00 |
| lt_q77 | 451.20 | 6,929,491.00 |
| gt_q77 | 553.27 | 2,068,983.00 |
| lt_q90 | 418.11 | 8,100,081.00 |
| gt_q90 | 524.90 | 899,747.00 |
| lt_q99 | 766.32 | 8,909,988.00 |
| gt_q99 | 675.78 | 89,843.00 |
| is_null | 31.18 | 1,000,000.00 |
| is_not_null | 100.73 | 9,000,000.00 |

### Workload 54: int64 / hotspot_moderate

0_to_30000 / shuffled / NULL 50.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hottest | 7.42 | 930.00 |
| eq_hot | 7.54 | 857.57 |
| eq_cold | 3.25 | 88.57 |
| eq_miss | 0.10 | 0.00 |
| ne_hit | 116.71 | 4,999,142.43 |
| lt_q01 | 404.05 | 50,293.00 |
| gt_q01 | 551.50 | 4,949,619.00 |
| lt_q11 | 1568.30 | 549,983.00 |
| gt_q11 | 2611.31 | 4,449,917.00 |
| lt_q33 | 271.46 | 1,649,989.00 |
| gt_q33 | 409.39 | 3,349,927.00 |
| lt_q50 | 259.42 | 2,499,974.00 |
| gt_q50 | 176.56 | 2,499,942.00 |
| lt_q77 | 297.03 | 3,850,042.00 |
| gt_q77 | 424.77 | 1,149,870.00 |
| lt_q90 | 298.75 | 4,499,937.00 |
| gt_q90 | 1887.79 | 499,251.00 |
| lt_q99 | 559.05 | 4,950,051.00 |
| gt_q99 | 364.21 | 49,867.00 |
| is_null | 31.59 | 5,000,000.00 |
| is_not_null | 96.43 | 5,000,000.00 |

### Workload 55: int64 / hotspot_moderate

0_to_type_max / ascending / NULL 0.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hottest | 0.67 | 1,808.00 |
| eq_hot | 0.77 | 1,686.43 |
| eq_cold | 0.68 | 1.00 |
| eq_miss | 0.11 | 0.00 |
| ne_hit | 11.85 | 9,998,313.57 |
| lt_q01 | 100.28 | 100,000.00 |
| gt_q01 | 109.03 | 9,899,999.00 |
| lt_q11 | 47.90 | 1,100,536.00 |
| gt_q11 | 55.14 | 8,899,463.00 |
| lt_q33 | 357.16 | 3,300,064.00 |
| gt_q33 | 195.68 | 6,699,935.00 |
| lt_q50 | 123.45 | 5,000,000.00 |
| gt_q50 | 317.33 | 4,999,999.00 |
| lt_q77 | 262.20 | 7,700,000.00 |
| gt_q77 | 269.51 | 2,299,999.00 |
| lt_q90 | 335.95 | 9,000,000.00 |
| gt_q90 | 339.16 | 999,999.00 |
| lt_q99 | 125.93 | 9,899,771.00 |
| gt_q99 | 109.61 | 98,623.00 |
| is_null | 0.06 | 0.00 |
| is_not_null | 7.30 | 10,000,000.00 |

### Workload 56: int64 / hotspot_moderate

0_to_type_max / ascending / NULL 10.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hottest | 0.82 | 1,634.00 |
| eq_hot | 0.72 | 1,521.43 |
| eq_cold | 0.68 | 1.00 |
| eq_miss | 0.11 | 0.00 |
| ne_hit | 106.36 | 8,998,478.57 |
| lt_q01 | 198.23 | 90,000.00 |
| gt_q01 | 304.40 | 8,909,999.00 |
| lt_q11 | 34.48 | 990,733.00 |
| gt_q11 | 149.08 | 8,009,266.00 |
| lt_q33 | 190.84 | 2,970,403.00 |
| gt_q33 | 399.37 | 6,029,596.00 |
| lt_q50 | 305.74 | 4,500,000.00 |
| gt_q50 | 277.04 | 4,499,999.00 |
| lt_q77 | 149.23 | 6,930,000.00 |
| gt_q77 | 214.86 | 2,069,999.00 |
| lt_q90 | 311.19 | 8,100,000.00 |
| gt_q90 | 322.61 | 899,999.00 |
| lt_q99 | 253.82 | 8,909,652.00 |
| gt_q99 | 140.42 | 88,895.00 |
| is_null | 29.57 | 1,000,000.00 |
| is_not_null | 101.88 | 9,000,000.00 |

### Workload 57: int64 / hotspot_moderate

0_to_type_max / ascending / NULL 50.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hottest | 0.67 | 930.00 |
| eq_hot | 0.67 | 857.57 |
| eq_cold | 0.67 | 1.00 |
| eq_miss | 0.11 | 0.00 |
| ne_hit | 98.72 | 4,999,142.43 |
| lt_q01 | 221.75 | 50,000.00 |
| gt_q01 | 330.13 | 4,949,999.00 |
| lt_q11 | 25.75 | 549,740.00 |
| gt_q11 | 158.49 | 4,449,425.00 |
| lt_q33 | 77.16 | 1,649,873.00 |
| gt_q33 | 382.08 | 3,349,327.00 |
| lt_q50 | 235.20 | 2,500,000.00 |
| gt_q50 | 303.97 | 2,499,999.00 |
| lt_q77 | 156.92 | 3,850,000.00 |
| gt_q77 | 282.68 | 1,149,999.00 |
| lt_q90 | 408.46 | 4,500,000.00 |
| gt_q90 | 424.14 | 499,999.00 |
| lt_q99 | 306.10 | 4,950,000.00 |
| gt_q99 | 199.52 | 49,999.00 |
| is_null | 28.91 | 5,000,000.00 |
| is_not_null | 94.51 | 5,000,000.00 |

### Workload 58: int64 / hotspot_moderate

0_to_type_max / shuffled / NULL 0.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hottest | 8.27 | 1,808.00 |
| eq_hot | 8.43 | 1,686.43 |
| eq_cold | 0.65 | 1.00 |
| eq_miss | 0.11 | 0.00 |
| ne_hit | 53.28 | 9,998,313.57 |
| lt_q01 | 816.04 | 100,000.00 |
| gt_q01 | 917.57 | 9,899,999.00 |
| lt_q11 | 246.61 | 1,100,536.00 |
| gt_q11 | 312.21 | 8,899,463.00 |
| lt_q33 | 867.40 | 3,300,064.00 |
| gt_q33 | 746.50 | 6,699,935.00 |
| lt_q50 | 228.36 | 5,000,000.00 |
| gt_q50 | 556.04 | 4,999,999.00 |
| lt_q77 | 733.69 | 7,700,000.00 |
| gt_q77 | 807.58 | 2,299,999.00 |
| lt_q90 | 789.41 | 9,000,000.00 |
| gt_q90 | 846.07 | 999,999.00 |
| lt_q99 | 959.61 | 9,899,771.00 |
| gt_q99 | 814.00 | 98,623.00 |
| is_null | 0.06 | 0.00 |
| is_not_null | 7.32 | 10,000,000.00 |

### Workload 59: int64 / hotspot_moderate

0_to_type_max / shuffled / NULL 10.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hottest | 8.21 | 1,634.00 |
| eq_hot | 8.34 | 1,521.43 |
| eq_cold | 0.71 | 1.00 |
| eq_miss | 0.11 | 0.00 |
| ne_hit | 131.55 | 8,998,478.57 |
| lt_q01 | 881.94 | 90,000.00 |
| gt_q01 | 1056.91 | 8,909,999.00 |
| lt_q11 | 210.75 | 990,733.00 |
| gt_q11 | 330.18 | 8,009,266.00 |
| lt_q33 | 533.86 | 2,970,403.00 |
| gt_q33 | 902.23 | 6,029,596.00 |
| lt_q50 | 514.71 | 4,500,000.00 |
| gt_q50 | 438.64 | 4,499,999.00 |
| lt_q77 | 536.64 | 6,930,000.00 |
| gt_q77 | 650.01 | 2,069,999.00 |
| lt_q90 | 677.85 | 8,100,000.00 |
| gt_q90 | 791.33 | 899,999.00 |
| lt_q99 | 999.49 | 8,909,652.00 |
| gt_q99 | 785.26 | 88,895.00 |
| is_null | 32.19 | 1,000,000.00 |
| is_not_null | 103.21 | 9,000,000.00 |

### Workload 60: int64 / hotspot_moderate

0_to_type_max / shuffled / NULL 50.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hottest | 7.42 | 930.00 |
| eq_hot | 7.60 | 857.57 |
| eq_cold | 0.70 | 1.00 |
| eq_miss | 0.10 | 0.00 |
| ne_hit | 116.34 | 4,999,142.43 |
| lt_q01 | 670.94 | 50,000.00 |
| gt_q01 | 816.81 | 4,949,999.00 |
| lt_q11 | 1503.95 | 549,740.00 |
| gt_q11 | 2675.26 | 4,449,425.00 |
| lt_q33 | 251.62 | 1,649,873.00 |
| gt_q33 | 676.38 | 3,349,327.00 |
| lt_q50 | 394.61 | 2,500,000.00 |
| gt_q50 | 466.92 | 2,499,999.00 |
| lt_q77 | 376.13 | 3,850,000.00 |
| gt_q77 | 467.56 | 1,149,999.00 |
| lt_q90 | 630.92 | 4,500,000.00 |
| gt_q90 | 2429.33 | 499,999.00 |
| lt_q99 | 793.63 | 4,950,000.00 |
| gt_q99 | 612.46 | 49,999.00 |
| is_null | 31.05 | 5,000,000.00 |
| is_not_null | 94.01 | 5,000,000.00 |

### Workload 61: int64 / hotspot_extreme

0_to_30000 / ascending / NULL 0.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hottest | 0.84 | 30,457.00 |
| eq_hot | 0.95 | 30,065.14 |
| eq_cold | 0.59 | 37.71 |
| eq_miss | 0.10 | 0.00 |
| ne_hit | 9.80 | 9,969,934.86 |
| lt_q01 | 10.29 | 93,823.00 |
| gt_q01 | 14.34 | 9,876,245.00 |
| lt_q11 | 12.96 | 1,104,892.00 |
| gt_q11 | 21.50 | 8,895,066.00 |
| lt_q33 | 38.12 | 3,300,015.00 |
| gt_q33 | 61.99 | 6,699,941.00 |
| lt_q50 | 3.17 | 5,008,041.00 |
| gt_q50 | 10.29 | 4,991,928.00 |
| lt_q77 | 15.74 | 7,712,946.00 |
| gt_q77 | 22.26 | 2,287,026.00 |
| lt_q90 | 39.07 | 8,991,374.00 |
| gt_q90 | 33.77 | 978,825.00 |
| lt_q99 | 12.24 | 9,901,757.00 |
| gt_q99 | 22.93 | 98,201.00 |
| is_null | 0.06 | 0.00 |
| is_not_null | 7.11 | 10,000,000.00 |

### Workload 62: int64 / hotspot_extreme

0_to_30000 / ascending / NULL 10.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hottest | 0.85 | 27,406.00 |
| eq_hot | 0.95 | 27,084.57 |
| eq_cold | 0.60 | 28.71 |
| eq_miss | 0.10 | 0.00 |
| ne_hit | 105.42 | 8,972,915.43 |
| lt_q01 | 19.05 | 84,304.00 |
| gt_q01 | 114.72 | 8,888,705.00 |
| lt_q11 | 10.62 | 994,720.00 |
| gt_q11 | 108.81 | 8,005,255.00 |
| lt_q33 | 56.30 | 2,969,994.00 |
| gt_q33 | 149.66 | 6,029,977.00 |
| lt_q50 | 14.73 | 4,506,514.00 |
| gt_q50 | 99.70 | 4,493,455.00 |
| lt_q77 | 46.01 | 6,940,840.00 |
| gt_q77 | 106.72 | 2,059,118.00 |
| lt_q90 | 52.42 | 8,091,577.00 |
| gt_q90 | 49.95 | 881,562.00 |
| lt_q99 | 107.06 | 8,911,728.00 |
| gt_q99 | 21.86 | 88,244.00 |
| is_null | 31.07 | 1,000,000.00 |
| is_not_null | 100.95 | 9,000,000.00 |

### Workload 63: int64 / hotspot_extreme

0_to_30000 / ascending / NULL 50.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hottest | 0.91 | 15,275.00 |
| eq_hot | 0.96 | 15,094.71 |
| eq_cold | 0.63 | 17.00 |
| eq_miss | 0.10 | 0.00 |
| ne_hit | 97.20 | 4,984,905.29 |
| lt_q01 | 12.58 | 46,827.00 |
| gt_q01 | 106.82 | 4,938,137.00 |
| lt_q11 | 16.72 | 552,965.00 |
| gt_q11 | 106.94 | 4,447,007.00 |
| lt_q33 | 52.91 | 1,649,997.00 |
| gt_q33 | 128.19 | 3,349,983.00 |
| lt_q50 | 14.52 | 2,503,661.00 |
| gt_q50 | 94.35 | 2,496,321.00 |
| lt_q77 | 48.59 | 3,856,494.00 |
| gt_q77 | 140.54 | 1,143,493.00 |
| lt_q90 | 54.85 | 4,495,298.00 |
| gt_q90 | 65.63 | 489,839.00 |
| lt_q99 | 111.11 | 4,950,962.00 |
| gt_q99 | 26.30 | 49,021.00 |
| is_null | 32.59 | 5,000,000.00 |
| is_not_null | 94.77 | 5,000,000.00 |

### Workload 64: int64 / hotspot_extreme

0_to_30000 / shuffled / NULL 0.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hottest | 8.98 | 30,457.00 |
| eq_hot | 9.17 | 30,065.14 |
| eq_cold | 1.83 | 37.71 |
| eq_miss | 0.10 | 0.00 |
| ne_hit | 72.81 | 9,969,934.86 |
| lt_q01 | 609.14 | 93,823.00 |
| gt_q01 | 702.97 | 9,876,245.00 |
| lt_q11 | 192.54 | 1,104,892.00 |
| gt_q11 | 253.30 | 8,895,066.00 |
| lt_q33 | 386.41 | 3,300,015.00 |
| gt_q33 | 521.40 | 6,699,941.00 |
| lt_q50 | 31.31 | 5,008,041.00 |
| gt_q50 | 112.08 | 4,991,928.00 |
| lt_q77 | 248.77 | 7,712,946.00 |
| gt_q77 | 317.16 | 2,287,026.00 |
| lt_q90 | 398.68 | 8,991,374.00 |
| gt_q90 | 399.39 | 978,825.00 |
| lt_q99 | 467.42 | 9,901,757.00 |
| gt_q99 | 701.82 | 98,201.00 |
| is_null | 0.06 | 0.00 |
| is_not_null | 7.29 | 10,000,000.00 |

### Workload 65: int64 / hotspot_extreme

0_to_30000 / shuffled / NULL 10.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hottest | 8.79 | 27,406.00 |
| eq_hot | 8.78 | 27,084.57 |
| eq_cold | 1.60 | 28.71 |
| eq_miss | 0.10 | 0.00 |
| ne_hit | 144.64 | 8,972,915.43 |
| lt_q01 | 566.42 | 84,304.00 |
| gt_q01 | 689.63 | 8,888,705.00 |
| lt_q11 | 177.15 | 994,720.00 |
| gt_q11 | 287.36 | 8,005,255.00 |
| lt_q33 | 383.91 | 2,969,994.00 |
| gt_q33 | 515.49 | 6,029,977.00 |
| lt_q50 | 30.96 | 4,506,514.00 |
| gt_q50 | 151.12 | 4,493,455.00 |
| lt_q77 | 235.84 | 6,940,840.00 |
| gt_q77 | 342.58 | 2,059,118.00 |
| lt_q90 | 363.79 | 8,091,577.00 |
| gt_q90 | 403.09 | 881,562.00 |
| lt_q99 | 504.83 | 8,911,728.00 |
| gt_q99 | 684.48 | 88,244.00 |
| is_null | 28.43 | 1,000,000.00 |
| is_not_null | 99.60 | 9,000,000.00 |

### Workload 66: int64 / hotspot_extreme

0_to_30000 / shuffled / NULL 50.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hottest | 8.39 | 15,275.00 |
| eq_hot | 8.41 | 15,094.71 |
| eq_cold | 1.24 | 17.00 |
| eq_miss | 0.10 | 0.00 |
| ne_hit | 126.45 | 4,984,905.29 |
| lt_q01 | 355.76 | 46,827.00 |
| gt_q01 | 403.70 | 4,938,137.00 |
| lt_q11 | 1504.12 | 552,965.00 |
| gt_q11 | 2523.97 | 4,447,007.00 |
| lt_q33 | 273.62 | 1,649,997.00 |
| gt_q33 | 374.26 | 3,349,983.00 |
| lt_q50 | 31.44 | 2,503,661.00 |
| gt_q50 | 143.81 | 2,496,321.00 |
| lt_q77 | 182.26 | 3,856,494.00 |
| gt_q77 | 279.21 | 1,143,493.00 |
| lt_q90 | 246.35 | 4,495,298.00 |
| gt_q90 | 1877.15 | 489,839.00 |
| lt_q99 | 303.22 | 4,950,962.00 |
| gt_q99 | 406.51 | 49,021.00 |
| is_null | 31.21 | 5,000,000.00 |
| is_not_null | 94.01 | 5,000,000.00 |

### Workload 67: int64 / hotspot_extreme

0_to_type_max / ascending / NULL 0.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hottest | 1.27 | 30,457.00 |
| eq_hot | 1.01 | 30,065.14 |
| eq_cold | 0.61 | 1.00 |
| eq_miss | 0.11 | 0.00 |
| ne_hit | 9.00 | 9,969,934.86 |
| lt_q01 | 97.28 | 97,650.00 |
| gt_q01 | 17.64 | 9,872,418.00 |
| lt_q11 | 20.18 | 1,113,919.00 |
| gt_q11 | 28.92 | 8,886,080.00 |
| lt_q33 | 14.72 | 3,300,000.00 |
| gt_q33 | 283.42 | 6,699,999.00 |
| lt_q50 | 5.10 | 4,988,041.00 |
| gt_q50 | 8.78 | 4,982,000.00 |
| lt_q77 | 317.44 | 7,700,000.00 |
| gt_q77 | 327.33 | 2,299,999.00 |
| lt_q90 | 26.87 | 9,013,077.00 |
| gt_q90 | 33.37 | 986,922.00 |
| lt_q99 | 279.34 | 9,900,000.00 |
| gt_q99 | 262.05 | 99,999.00 |
| is_null | 0.06 | 0.00 |
| is_not_null | 7.12 | 10,000,000.00 |

### Workload 68: int64 / hotspot_extreme

0_to_type_max / ascending / NULL 10.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hottest | 1.00 | 27,406.00 |
| eq_hot | 1.05 | 27,084.57 |
| eq_cold | 0.72 | 1.00 |
| eq_miss | 0.11 | 0.00 |
| ne_hit | 102.62 | 8,972,915.43 |
| lt_q01 | 89.83 | 87,962.00 |
| gt_q01 | 110.69 | 8,885,047.00 |
| lt_q11 | 19.32 | 1,003,186.00 |
| gt_q11 | 120.49 | 7,996,813.00 |
| lt_q33 | 25.44 | 2,970,226.00 |
| gt_q33 | 112.62 | 6,029,773.00 |
| lt_q50 | 17.97 | 4,488,887.00 |
| gt_q50 | 90.58 | 4,484,148.00 |
| lt_q77 | 328.30 | 6,930,000.00 |
| gt_q77 | 379.45 | 2,069,999.00 |
| lt_q90 | 59.43 | 8,111,072.00 |
| gt_q90 | 146.11 | 888,927.00 |
| lt_q99 | 383.15 | 8,910,000.00 |
| gt_q99 | 276.63 | 89,999.00 |
| is_null | 33.76 | 1,000,000.00 |
| is_not_null | 110.06 | 9,000,000.00 |

### Workload 69: int64 / hotspot_extreme

0_to_type_max / ascending / NULL 50.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hottest | 1.14 | 15,275.00 |
| eq_hot | 1.04 | 15,094.71 |
| eq_cold | 0.69 | 1.00 |
| eq_miss | 0.10 | 0.00 |
| ne_hit | 96.96 | 4,984,905.29 |
| lt_q01 | 51.83 | 48,794.00 |
| gt_q01 | 100.62 | 4,936,170.00 |
| lt_q11 | 15.25 | 542,793.00 |
| gt_q11 | 102.95 | 4,442,208.00 |
| lt_q33 | 29.15 | 1,650,618.00 |
| gt_q33 | 109.06 | 3,349,381.00 |
| lt_q50 | 17.57 | 2,494,083.00 |
| gt_q50 | 83.53 | 2,490,804.00 |
| lt_q77 | 315.61 | 3,850,000.00 |
| gt_q77 | 412.17 | 1,149,999.00 |
| lt_q90 | 59.29 | 4,506,372.00 |
| gt_q90 | 125.12 | 493,627.00 |
| lt_q99 | 282.47 | 4,950,000.00 |
| gt_q99 | 180.47 | 49,999.00 |
| is_null | 31.29 | 5,000,000.00 |
| is_not_null | 93.63 | 5,000,000.00 |

### Workload 70: int64 / hotspot_extreme

0_to_type_max / shuffled / NULL 0.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hottest | 9.06 | 30,457.00 |
| eq_hot | 9.12 | 30,065.14 |
| eq_cold | 0.62 | 1.00 |
| eq_miss | 0.10 | 0.00 |
| ne_hit | 71.37 | 9,969,934.86 |
| lt_q01 | 777.24 | 97,650.00 |
| gt_q01 | 699.83 | 9,872,418.00 |
| lt_q11 | 184.05 | 1,113,919.00 |
| gt_q11 | 248.32 | 8,886,080.00 |
| lt_q33 | 225.92 | 3,300,000.00 |
| gt_q33 | 796.09 | 6,699,999.00 |
| lt_q50 | 68.83 | 4,988,041.00 |
| gt_q50 | 93.30 | 4,982,000.00 |
| lt_q77 | 733.25 | 7,700,000.00 |
| gt_q77 | 803.23 | 2,299,999.00 |
| lt_q90 | 308.76 | 9,013,077.00 |
| gt_q90 | 376.62 | 986,922.00 |
| lt_q99 | 1158.54 | 9,900,000.00 |
| gt_q99 | 1008.21 | 99,999.00 |
| is_null | 0.06 | 0.00 |
| is_not_null | 7.22 | 10,000,000.00 |

### Workload 71: int64 / hotspot_extreme

0_to_type_max / shuffled / NULL 10.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hottest | 8.98 | 27,406.00 |
| eq_hot | 8.87 | 27,084.57 |
| eq_cold | 0.71 | 1.00 |
| eq_miss | 0.10 | 0.00 |
| ne_hit | 145.91 | 8,972,915.43 |
| lt_q01 | 689.89 | 87,962.00 |
| gt_q01 | 709.28 | 8,885,047.00 |
| lt_q11 | 173.20 | 1,003,186.00 |
| gt_q11 | 284.38 | 7,996,813.00 |
| lt_q33 | 208.33 | 2,970,226.00 |
| gt_q33 | 313.68 | 6,029,773.00 |
| lt_q50 | 66.87 | 4,488,887.00 |
| gt_q50 | 132.28 | 4,484,148.00 |
| lt_q77 | 684.54 | 6,930,000.00 |
| gt_q77 | 795.83 | 2,069,999.00 |
| lt_q90 | 290.20 | 8,111,072.00 |
| gt_q90 | 397.54 | 888,927.00 |
| lt_q99 | 1198.73 | 8,910,000.00 |
| gt_q99 | 962.98 | 89,999.00 |
| is_null | 28.42 | 1,000,000.00 |
| is_not_null | 100.49 | 9,000,000.00 |

### Workload 72: int64 / hotspot_extreme

0_to_type_max / shuffled / NULL 50.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hottest | 8.32 | 15,275.00 |
| eq_hot | 8.46 | 15,094.71 |
| eq_cold | 0.67 | 1.00 |
| eq_miss | 0.10 | 0.00 |
| ne_hit | 126.06 | 4,984,905.29 |
| lt_q01 | 413.23 | 48,794.00 |
| gt_q01 | 430.97 | 4,936,170.00 |
| lt_q11 | 1510.62 | 542,793.00 |
| gt_q11 | 2562.12 | 4,442,208.00 |
| lt_q33 | 165.14 | 1,650,618.00 |
| gt_q33 | 262.88 | 3,349,381.00 |
| lt_q50 | 55.95 | 2,494,083.00 |
| gt_q50 | 126.05 | 2,490,804.00 |
| lt_q77 | 537.86 | 3,850,000.00 |
| gt_q77 | 633.41 | 1,149,999.00 |
| lt_q90 | 223.83 | 4,506,372.00 |
| gt_q90 | 1929.20 | 493,627.00 |
| lt_q99 | 764.09 | 4,950,000.00 |
| gt_q99 | 600.18 | 49,999.00 |
| is_null | 31.23 | 5,000,000.00 |
| is_not_null | 93.50 | 5,000,000.00 |
