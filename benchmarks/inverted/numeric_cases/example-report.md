# Numeric inverted-index benchmark report

- Run: `zvec-pr938-terms-clang21.6v5xk2lj`
- Status: passed
- Started: 2026-12-02T08:57:04.340422+00:00

- Revision: `7224ee4194c1b1c7f2c7f2cc18a8f2fe3733701e`

## Environment

| Platform | Target architecture | Compiler | `__cplusplus` | Hardware threads |
| --- | --- | --- | --- | --- |
| macOS | arm64 | Clang 21.0.0 (clang-2100.3.34.2) | 201703 | 11 |

## Main re-run on 2026-12-04

Re-ran the complete numeric suite on main at `3a3cd8e5b` after #938
merged, using Apple Clang 21 Release on macOS arm64. All 72 workloads used
the same 10,000,000-document inputs as the archived run and passed full
DocID verification for every query input.

### Query latency

The screen compared the median of three 100 ms windows with the archived
timings. Cases more than 10% slower were re-run on the same machine in
alternating 450 ms windows. Cases whose median paired slowdown still
exceeded 10% received six pairs of 900 ms windows.

| Reference | Query cases | Range latency change in the screen (median) | Cases re-run at 450 ms | Cases re-run at 900 ms | Cases more than 10% slower at 900 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Report revision `7224ee419` | 1,464 | +4.3% | 291 | 4 | 4 |
| Pre-merge main `d0e3124db` | 1,464 | -60.5% | 189 | 10 | 9 |

All cases above 10% after the 900 ms re-run were `is_null`. None of the
1,008 range query cases had a confirmed slowdown above 10% against either
reference. The seven endpoint regressions attributed to prefix selection
in the original report stayed below the threshold.

### IS NULL follow-up against the report revision

Each of the four cases above 10% against `7224ee419` was measured in nine
interleaved 1,200 ms rounds. Each round measured the report build on its
index, main with prefixes loaded, and main with prefix metadata absent
from a copy of the same index. Values are median paired wall-time changes
against the report build.

| Workload | 900 ms change | 1,200 ms with prefixes | 1,200 ms with metadata absent | 1,200 ms rounds above 10% with prefixes |
| --- | ---: | ---: | ---: | ---: |
| W30 | +11.0% | +11.49% | +1.27% | 5/9 |
| W60 | +11.5% | +10.44% | +1.17% | 6/9 |
| W62 | +10.2% | +9.45% | -0.07% | 3/9 |
| W66 | +10.9% | +9.96% | +0.70% | 4/9 |

The two main configurations used the same binary and byte-identical SSTs.
Hiding `value$PREFIX$meta` reduced the number of loaded prefixes from 15
to zero. Full DocID verification passed in both configurations.
`search_null()` still copies the NULL bitmap. The measured difference in
this path tracks whether the prefixes were loaded when the index opened.

### Build time

Relative to the archived report, the median per-workload change was
+2.9% for total build time, +6.0% for insertion, and -16.7% for seal and
optimize. Index size had a 0.0% median change. The 21 workloads with a
build phase above the 10% threshold were checked with fresh same-machine
builds, including additional alternating pairs for W09, W18, W20, and W57.
The 13 workloads flagged for total build time were at most 7.8% slower
after rechecking. Every flagged build phase came back within the
slowdown threshold. The current driver reused a process, so its peak
RSS includes allocations from earlier runs.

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
| 1 | 11.01 | 0.29 | 11.30 | 28.70 | 49.58 | 49.58 |
| 2 | 10.16 | 0.60 | 10.77 | 36.19 | 68.39 | 68.39 |
| 3 | 5.65 | 0.24 | 5.89 | 25.40 | 64.36 | 64.36 |
| 4 | 10.06 | 1.36 | 11.42 | 89.42 | 95.92 | 95.92 |
| 5 | 9.96 | 1.27 | 11.23 | 85.60 | 99.58 | 99.58 |
| 6 | 5.70 | 1.22 | 6.92 | 62.41 | 94.92 | 94.92 |
| 7 | 5.62 | 52.28 | 57.91 | 193.10 | 96.94 | 96.94 |
| 8 | 5.46 | 48.93 | 54.39 | 184.32 | 101.53 | 101.53 |
| 9 | 3.15 | 29.55 | 32.70 | 107.92 | 104.28 | 104.28 |
| 10 | 15.71 | 28.69 | 44.40 | 222.75 | 178.73 | 178.73 |
| 11 | 8.77 | 26.96 | 35.72 | 203.64 | 160.58 | 152.59 |
| 12 | 5.13 | 18.05 | 23.18 | 121.77 | 138.55 | 138.55 |
| 13 | 11.27 | 0.57 | 11.84 | 28.47 | 44.67 | 44.67 |
| 14 | 9.77 | 0.29 | 10.05 | 36.03 | 60.34 | 60.34 |
| 15 | 5.37 | 0.24 | 5.61 | 25.37 | 65.94 | 65.94 |
| 16 | 10.32 | 1.24 | 11.56 | 83.96 | 97.69 | 97.69 |
| 17 | 9.49 | 1.13 | 10.62 | 79.88 | 100.72 | 100.72 |
| 18 | 5.46 | 0.88 | 6.35 | 56.97 | 98.70 | 98.70 |
| 19 | 8.41 | 10.87 | 19.28 | 111.07 | 85.86 | 85.86 |
| 20 | 7.83 | 10.59 | 18.42 | 110.32 | 97.94 | 97.94 |
| 21 | 8.47 | 10.39 | 18.86 | 66.52 | 89.94 | 88.73 |
| 22 | 11.43 | 9.38 | 20.80 | 144.44 | 132.08 | 132.08 |
| 23 | 12.07 | 6.13 | 18.20 | 133.32 | 133.94 | 133.94 |
| 24 | 5.76 | 5.44 | 11.20 | 83.88 | 123.41 | 123.41 |
| 25 | 11.24 | 0.28 | 11.52 | 9.70 | 71.77 | 71.77 |
| 26 | 8.58 | 0.28 | 8.86 | 19.58 | 60.56 | 60.56 |
| 27 | 6.07 | 0.23 | 6.30 | 18.55 | 68.16 | 68.16 |
| 28 | 18.45 | 0.90 | 19.35 | 64.53 | 233.33 | 233.33 |
| 29 | 11.67 | 0.45 | 12.12 | 61.20 | 205.53 | 205.53 |
| 30 | 7.04 | 1.00 | 8.04 | 42.76 | 225.11 | 225.11 |
| 31 | 10.95 | 2.01 | 12.96 | 25.56 | 56.66 | 56.66 |
| 32 | 8.46 | 1.13 | 9.59 | 33.79 | 70.81 | 70.81 |
| 33 | 5.00 | 0.79 | 5.79 | 25.94 | 71.03 | 71.03 |
| 34 | 13.19 | 0.89 | 14.08 | 73.84 | 198.08 | 198.08 |
| 35 | 11.70 | 0.68 | 12.39 | 69.43 | 219.08 | 219.08 |
| 36 | 6.76 | 0.57 | 7.32 | 46.91 | 193.05 | 193.05 |
| 37 | 10.58 | 0.28 | 10.86 | 28.76 | 48.39 | 48.39 |
| 38 | 9.66 | 0.26 | 9.93 | 36.25 | 61.48 | 61.48 |
| 39 | 5.25 | 0.23 | 5.48 | 25.43 | 63.78 | 63.78 |
| 40 | 9.58 | 1.30 | 10.87 | 89.52 | 96.55 | 96.55 |
| 41 | 8.70 | 1.26 | 9.97 | 85.70 | 98.50 | 98.50 |
| 42 | 4.95 | 1.02 | 5.97 | 62.48 | 96.45 | 96.45 |
| 43 | 6.39 | 58.55 | 64.94 | 231.71 | 82.14 | 82.14 |
| 44 | 5.05 | 45.58 | 50.64 | 219.03 | 105.05 | 105.05 |
| 45 | 2.90 | 25.42 | 28.32 | 127.23 | 100.66 | 100.66 |
| 46 | 13.85 | 29.79 | 43.65 | 261.35 | 137.78 | 137.78 |
| 47 | 8.31 | 26.93 | 35.25 | 238.35 | 161.06 | 155.80 |
| 48 | 5.17 | 14.00 | 19.17 | 141.07 | 132.69 | 132.67 |
| 49 | 10.51 | 0.25 | 10.76 | 28.53 | 43.98 | 43.98 |
| 50 | 9.45 | 0.28 | 9.74 | 36.08 | 59.11 | 59.11 |
| 51 | 5.32 | 0.25 | 5.57 | 25.40 | 64.88 | 64.88 |
| 52 | 10.37 | 1.17 | 11.54 | 84.06 | 97.30 | 97.30 |
| 53 | 12.83 | 1.44 | 14.27 | 79.97 | 98.81 | 98.81 |
| 54 | 5.37 | 0.86 | 6.23 | 57.04 | 97.47 | 97.47 |
| 55 | 8.61 | 14.17 | 22.79 | 130.41 | 81.69 | 81.69 |
| 56 | 7.83 | 13.69 | 21.52 | 127.72 | 95.27 | 95.27 |
| 57 | 4.41 | 6.80 | 11.21 | 76.19 | 87.27 | 87.27 |
| 58 | 11.34 | 7.45 | 18.80 | 163.76 | 131.83 | 131.83 |
| 59 | 9.37 | 8.12 | 17.49 | 150.73 | 132.67 | 130.75 |
| 60 | 5.33 | 4.03 | 9.36 | 93.55 | 124.77 | 124.77 |
| 61 | 9.79 | 0.43 | 10.22 | 9.72 | 47.47 | 47.47 |
| 62 | 8.61 | 0.25 | 8.86 | 19.60 | 60.62 | 60.62 |
| 63 | 5.60 | 0.21 | 5.81 | 18.57 | 66.20 | 66.20 |
| 64 | 13.04 | 0.46 | 13.50 | 64.56 | 201.16 | 201.16 |
| 65 | 12.35 | 0.50 | 12.85 | 61.23 | 212.55 | 212.55 |
| 66 | 6.74 | 0.35 | 7.09 | 42.79 | 193.30 | 193.30 |
| 67 | 12.64 | 1.81 | 14.45 | 29.71 | 63.55 | 63.55 |
| 68 | 8.50 | 1.35 | 9.85 | 37.56 | 76.94 | 76.94 |
| 69 | 4.92 | 0.68 | 5.60 | 28.14 | 68.34 | 68.34 |
| 70 | 16.74 | 0.96 | 17.71 | 77.70 | 214.62 | 214.62 |
| 71 | 14.42 | 0.80 | 15.22 | 72.92 | 211.45 | 211.45 |
| 72 | 7.35 | 0.57 | 7.92 | 48.84 | 218.02 | 218.02 |

## Queries

### Workload 1: int32 / uniform

0_to_30000 / ascending / NULL 0.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hit | 0.62 | 340.14 |
| eq_miss | 0.11 | 0.00 |
| ne_hit | 7.00 | 9,999,659.86 |
| lt_q01 | 27.69 | 100,109.00 |
| gt_q01 | 33.92 | 9,899,529.00 |
| lt_q11 | 26.59 | 1,099,891.00 |
| gt_q11 | 31.88 | 8,899,775.00 |
| lt_q33 | 43.13 | 3,300,159.00 |
| gt_q33 | 81.62 | 6,699,531.00 |
| lt_q50 | 19.82 | 4,999,849.00 |
| gt_q50 | 21.99 | 4,999,804.00 |
| lt_q77 | 88.03 | 7,700,066.00 |
| gt_q77 | 90.52 | 2,299,593.00 |
| lt_q90 | 62.55 | 8,999,909.00 |
| gt_q90 | 65.43 | 999,770.00 |
| lt_q99 | 32.64 | 9,900,136.00 |
| gt_q99 | 24.70 | 99,550.00 |
| is_null | 0.06 | 0.00 |
| is_not_null | 5.25 | 10,000,000.00 |

### Workload 2: int32 / uniform

0_to_30000 / ascending / NULL 10.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hit | 1.02 | 303.43 |
| eq_miss | 0.10 | 0.00 |
| ne_hit | 100.97 | 8,999,696.57 |
| lt_q01 | 31.49 | 90,089.00 |
| gt_q01 | 129.85 | 8,909,583.00 |
| lt_q11 | 72.35 | 990,075.00 |
| gt_q11 | 193.39 | 8,009,621.00 |
| lt_q33 | 49.12 | 2,969,935.00 |
| gt_q33 | 154.13 | 6,029,755.00 |
| lt_q50 | 15.46 | 4,500,017.00 |
| gt_q50 | 101.04 | 4,499,672.00 |
| lt_q77 | 106.37 | 6,929,920.00 |
| gt_q77 | 155.01 | 2,069,763.00 |
| lt_q90 | 101.50 | 8,099,897.00 |
| gt_q90 | 109.99 | 899,810.00 |
| lt_q99 | 137.01 | 8,910,074.00 |
| gt_q99 | 29.17 | 89,642.00 |
| is_null | 29.06 | 1,000,000.00 |
| is_not_null | 98.44 | 9,000,000.00 |

### Workload 3: int32 / uniform

0_to_30000 / ascending / NULL 50.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hit | 0.66 | 169.57 |
| eq_miss | 0.12 | 0.00 |
| ne_hit | 96.57 | 4,999,830.43 |
| lt_q01 | 34.28 | 50,098.00 |
| gt_q01 | 129.48 | 4,949,754.00 |
| lt_q11 | 43.08 | 549,925.00 |
| gt_q11 | 131.92 | 4,449,901.00 |
| lt_q33 | 57.67 | 1,650,004.00 |
| gt_q33 | 130.56 | 3,349,819.00 |
| lt_q50 | 60.46 | 2,500,079.00 |
| gt_q50 | 86.10 | 2,499,751.00 |
| lt_q77 | 76.98 | 3,850,016.00 |
| gt_q77 | 155.19 | 1,149,810.00 |
| lt_q90 | 82.98 | 4,500,028.00 |
| gt_q90 | 86.58 | 499,809.00 |
| lt_q99 | 113.08 | 4,950,051.00 |
| gt_q99 | 14.90 | 49,752.00 |
| is_null | 29.29 | 5,000,000.00 |
| is_not_null | 96.25 | 5,000,000.00 |

### Workload 4: int32 / uniform

0_to_30000 / shuffled / NULL 0.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hit | 5.61 | 340.14 |
| eq_miss | 0.14 | 0.00 |
| ne_hit | 48.03 | 9,999,659.86 |
| lt_q01 | 785.05 | 100,109.00 |
| gt_q01 | 964.47 | 9,899,529.00 |
| lt_q11 | 231.37 | 1,099,891.00 |
| gt_q11 | 300.35 | 8,899,775.00 |
| lt_q33 | 372.03 | 3,300,159.00 |
| gt_q33 | 617.39 | 6,699,531.00 |
| lt_q50 | 147.82 | 4,999,849.00 |
| gt_q50 | 170.83 | 4,999,804.00 |
| lt_q77 | 521.72 | 7,700,066.00 |
| gt_q77 | 595.36 | 2,299,593.00 |
| lt_q90 | 450.09 | 8,999,909.00 |
| gt_q90 | 513.19 | 999,770.00 |
| lt_q99 | 809.74 | 9,900,136.00 |
| gt_q99 | 716.33 | 99,550.00 |
| is_null | 0.07 | 0.00 |
| is_not_null | 5.29 | 10,000,000.00 |

### Workload 5: int32 / uniform

0_to_30000 / shuffled / NULL 10.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hit | 4.91 | 303.43 |
| eq_miss | 0.11 | 0.00 |
| ne_hit | 123.78 | 8,999,696.57 |
| lt_q01 | 666.62 | 90,089.00 |
| gt_q01 | 828.20 | 8,909,583.00 |
| lt_q11 | 215.60 | 990,075.00 |
| gt_q11 | 387.89 | 8,009,621.00 |
| lt_q33 | 354.42 | 2,969,935.00 |
| gt_q33 | 597.46 | 6,029,755.00 |
| lt_q50 | 31.33 | 4,500,017.00 |
| gt_q50 | 157.80 | 4,499,672.00 |
| lt_q77 | 462.29 | 6,929,920.00 |
| gt_q77 | 561.59 | 2,069,763.00 |
| lt_q90 | 411.25 | 8,099,897.00 |
| gt_q90 | 528.58 | 899,810.00 |
| lt_q99 | 820.38 | 8,910,074.00 |
| gt_q99 | 633.93 | 89,642.00 |
| is_null | 30.02 | 1,000,000.00 |
| is_not_null | 100.13 | 9,000,000.00 |

### Workload 6: int32 / uniform

0_to_30000 / shuffled / NULL 50.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hit | 4.80 | 169.57 |
| eq_miss | 0.11 | 0.00 |
| ne_hit | 113.64 | 4,999,830.43 |
| lt_q01 | 446.14 | 50,098.00 |
| gt_q01 | 669.94 | 4,949,754.00 |
| lt_q11 | 1,470.21 | 549,925.00 |
| gt_q11 | 2,479.03 | 4,449,901.00 |
| lt_q33 | 363.46 | 1,650,004.00 |
| gt_q33 | 395.29 | 3,349,819.00 |
| lt_q50 | 335.32 | 2,500,079.00 |
| gt_q50 | 164.77 | 2,499,751.00 |
| lt_q77 | 282.76 | 3,850,016.00 |
| gt_q77 | 377.64 | 1,149,810.00 |
| lt_q90 | 271.15 | 4,500,028.00 |
| gt_q90 | 1,954.43 | 499,809.00 |
| lt_q99 | 530.00 | 4,950,051.00 |
| gt_q99 | 363.54 | 49,752.00 |
| is_null | 31.48 | 5,000,000.00 |
| is_not_null | 96.60 | 5,000,000.00 |

### Workload 7: int32 / uniform

0_to_type_max / ascending / NULL 0.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hit | 1.35 | 1.00 |
| eq_miss | 0.12 | 0.00 |
| ne_hit | 6.62 | 9,999,999.00 |
| lt_q01 | 8.12 | 100,000.00 |
| gt_q01 | 15.45 | 9,899,999.00 |
| lt_q11 | 24.04 | 1,100,000.00 |
| gt_q11 | 26.26 | 8,899,999.00 |
| lt_q33 | 599.65 | 3,300,000.00 |
| gt_q33 | 67.10 | 6,699,999.00 |
| lt_q50 | 575.72 | 5,000,000.00 |
| gt_q50 | 9.44 | 4,999,999.00 |
| lt_q77 | 61.54 | 7,700,000.00 |
| gt_q77 | 66.13 | 2,299,999.00 |
| lt_q90 | 69.84 | 9,000,000.00 |
| gt_q90 | 69.90 | 999,999.00 |
| lt_q99 | 26.38 | 9,900,000.00 |
| gt_q99 | 11.74 | 99,999.00 |
| is_null | 0.07 | 0.00 |
| is_not_null | 5.31 | 10,000,000.00 |

### Workload 8: int32 / uniform

0_to_type_max / ascending / NULL 10.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hit | 1.24 | 1.00 |
| eq_miss | 0.17 | 0.00 |
| ne_hit | 121.08 | 8,999,999.00 |
| lt_q01 | 13.50 | 90,000.00 |
| gt_q01 | 150.95 | 8,909,999.00 |
| lt_q11 | 35.08 | 990,000.00 |
| gt_q11 | 188.18 | 8,009,999.00 |
| lt_q33 | 41.17 | 2,970,000.00 |
| gt_q33 | 157.13 | 6,029,999.00 |
| lt_q50 | 16.56 | 4,500,000.00 |
| gt_q50 | 126.44 | 4,499,999.00 |
| lt_q77 | 96.05 | 6,930,000.00 |
| gt_q77 | 167.76 | 2,069,999.00 |
| lt_q90 | 147.85 | 8,100,000.00 |
| gt_q90 | 880.95 | 899,999.00 |
| lt_q99 | 161.34 | 8,910,000.00 |
| gt_q99 | 1,004.79 | 89,999.00 |
| is_null | 39.77 | 1,000,000.00 |
| is_not_null | 130.95 | 9,000,000.00 |

### Workload 9: int32 / uniform

0_to_type_max / ascending / NULL 50.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hit | 1.94 | 1.00 |
| eq_miss | 0.12 | 0.00 |
| ne_hit | 131.29 | 4,999,999.00 |
| lt_q01 | 14.49 | 50,000.00 |
| gt_q01 | 156.89 | 4,949,999.00 |
| lt_q11 | 28.80 | 550,000.00 |
| gt_q11 | 144.59 | 4,449,999.00 |
| lt_q33 | 50.91 | 1,650,000.00 |
| gt_q33 | 158.86 | 3,349,999.00 |
| lt_q50 | 21.70 | 2,500,000.00 |
| gt_q50 | 122.14 | 2,499,999.00 |
| lt_q77 | 85.62 | 3,850,000.00 |
| gt_q77 | 910.64 | 1,149,999.00 |
| lt_q90 | 105.59 | 4,500,000.00 |
| gt_q90 | 107.85 | 499,999.00 |
| lt_q99 | 153.26 | 4,950,000.00 |
| gt_q99 | 8.48 | 49,999.00 |
| is_null | 35.57 | 5,000,000.00 |
| is_not_null | 132.75 | 5,000,000.00 |

### Workload 10: int32 / uniform

0_to_type_max / shuffled / NULL 0.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hit | 1.65 | 1.00 |
| eq_miss | 0.13 | 0.00 |
| ne_hit | 7.02 | 9,999,999.00 |
| lt_q01 | 700.06 | 100,000.00 |
| gt_q01 | 816.19 | 9,899,999.00 |
| lt_q11 | 216.89 | 1,100,000.00 |
| gt_q11 | 283.66 | 8,899,999.00 |
| lt_q33 | 1,210.05 | 3,300,000.00 |
| gt_q33 | 607.91 | 6,699,999.00 |
| lt_q50 | 946.55 | 5,000,000.00 |
| gt_q50 | 104.66 | 4,999,999.00 |
| lt_q77 | 523.38 | 7,700,000.00 |
| gt_q77 | 592.67 | 2,299,999.00 |
| lt_q90 | 466.56 | 9,000,000.00 |
| gt_q90 | 537.86 | 999,999.00 |
| lt_q99 | 855.09 | 9,900,000.00 |
| gt_q99 | 671.96 | 99,999.00 |
| is_null | 0.08 | 0.00 |
| is_not_null | 5.62 | 10,000,000.00 |

### Workload 11: int32 / uniform

0_to_type_max / shuffled / NULL 10.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hit | 1.24 | 1.00 |
| eq_miss | 0.11 | 0.00 |
| ne_hit | 110.62 | 8,999,999.00 |
| lt_q01 | 595.37 | 90,000.00 |
| gt_q01 | 800.36 | 8,909,999.00 |
| lt_q11 | 271.95 | 990,000.00 |
| gt_q11 | 310.77 | 8,009,999.00 |
| lt_q33 | 278.35 | 2,970,000.00 |
| gt_q33 | 389.26 | 6,029,999.00 |
| lt_q50 | 30.65 | 4,500,000.00 |
| gt_q50 | 138.73 | 4,499,999.00 |
| lt_q77 | 322.25 | 6,930,000.00 |
| gt_q77 | 431.32 | 2,069,999.00 |
| lt_q90 | 383.85 | 8,100,000.00 |
| gt_q90 | 488.90 | 899,999.00 |
| lt_q99 | 757.93 | 8,910,000.00 |
| gt_q99 | 1,424.92 | 89,999.00 |
| is_null | 29.45 | 1,000,000.00 |
| is_not_null | 103.00 | 9,000,000.00 |

### Workload 12: int32 / uniform

0_to_type_max / shuffled / NULL 50.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hit | 0.92 | 1.00 |
| eq_miss | 0.11 | 0.00 |
| ne_hit | 100.18 | 4,999,999.00 |
| lt_q01 | 214.05 | 50,000.00 |
| gt_q01 | 509.86 | 4,949,999.00 |
| lt_q11 | 1,446.38 | 550,000.00 |
| gt_q11 | 2,508.07 | 4,449,999.00 |
| lt_q33 | 188.10 | 1,650,000.00 |
| gt_q33 | 284.43 | 3,349,999.00 |
| lt_q50 | 31.73 | 2,500,000.00 |
| gt_q50 | 128.70 | 2,499,999.00 |
| lt_q77 | 228.34 | 3,850,000.00 |
| gt_q77 | 325.47 | 1,149,999.00 |
| lt_q90 | 256.55 | 4,500,000.00 |
| gt_q90 | 1,907.08 | 499,999.00 |
| lt_q99 | 498.33 | 4,950,000.00 |
| gt_q99 | 253.65 | 49,999.00 |
| is_null | 31.45 | 5,000,000.00 |
| is_not_null | 97.15 | 5,000,000.00 |

### Workload 13: int32 / hotspot_moderate

0_to_30000 / ascending / NULL 0.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hottest | 0.68 | 1,808.00 |
| eq_hot | 0.63 | 1,686.43 |
| eq_cold | 0.61 | 179.00 |
| eq_miss | 0.11 | 0.00 |
| ne_hit | 9.93 | 9,998,313.57 |
| lt_q01 | 25.25 | 99,415.00 |
| gt_q01 | 34.72 | 9,898,914.00 |
| lt_q11 | 45.47 | 1,100,066.00 |
| gt_q11 | 50.76 | 8,899,730.00 |
| lt_q33 | 30.12 | 3,300,304.00 |
| gt_q33 | 92.13 | 6,699,505.00 |
| lt_q50 | 32.10 | 5,000,769.00 |
| gt_q50 | 13.95 | 4,999,053.00 |
| lt_q77 | 93.64 | 7,699,662.00 |
| gt_q77 | 94.64 | 2,298,674.00 |
| lt_q90 | 81.27 | 8,999,885.00 |
| gt_q90 | 82.71 | 998,416.00 |
| lt_q99 | 39.70 | 9,900,081.00 |
| gt_q99 | 31.43 | 99,744.00 |
| is_null | 0.06 | 0.00 |
| is_not_null | 5.40 | 10,000,000.00 |

### Workload 14: int32 / hotspot_moderate

0_to_30000 / ascending / NULL 10.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hottest | 0.83 | 1,634.00 |
| eq_hot | 1.01 | 1,521.43 |
| eq_cold | 0.97 | 159.43 |
| eq_miss | 0.11 | 0.00 |
| ne_hit | 103.80 | 8,998,478.57 |
| lt_q01 | 30.65 | 89,439.00 |
| gt_q01 | 136.07 | 8,909,041.00 |
| lt_q11 | 81.96 | 989,992.00 |
| gt_q11 | 173.72 | 8,009,837.00 |
| lt_q33 | 50.19 | 2,970,055.00 |
| gt_q33 | 169.63 | 6,029,786.00 |
| lt_q50 | 29.83 | 4,500,046.00 |
| gt_q50 | 114.41 | 4,499,765.00 |
| lt_q77 | 88.72 | 6,929,491.00 |
| gt_q77 | 143.28 | 2,068,983.00 |
| lt_q90 | 98.62 | 8,100,081.00 |
| gt_q90 | 106.49 | 899,747.00 |
| lt_q99 | 120.30 | 8,909,988.00 |
| gt_q99 | 37.04 | 89,843.00 |
| is_null | 30.39 | 1,000,000.00 |
| is_not_null | 99.64 | 9,000,000.00 |

### Workload 15: int32 / hotspot_moderate

0_to_30000 / ascending / NULL 50.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hottest | 3.45 | 930.00 |
| eq_hot | 0.85 | 857.57 |
| eq_cold | 0.91 | 88.57 |
| eq_miss | 0.16 | 0.00 |
| ne_hit | 99.61 | 4,999,142.43 |
| lt_q01 | 33.60 | 50,293.00 |
| gt_q01 | 128.94 | 4,949,619.00 |
| lt_q11 | 47.13 | 549,983.00 |
| gt_q11 | 135.13 | 4,449,917.00 |
| lt_q33 | 45.48 | 1,649,989.00 |
| gt_q33 | 145.48 | 3,349,927.00 |
| lt_q50 | 50.33 | 2,499,974.00 |
| gt_q50 | 93.44 | 2,499,942.00 |
| lt_q77 | 76.03 | 3,850,042.00 |
| gt_q77 | 183.24 | 1,149,870.00 |
| lt_q90 | 73.16 | 4,499,937.00 |
| gt_q90 | 87.02 | 499,251.00 |
| lt_q99 | 115.17 | 4,950,051.00 |
| gt_q99 | 17.64 | 49,867.00 |
| is_null | 28.43 | 5,000,000.00 |
| is_not_null | 94.35 | 5,000,000.00 |

### Workload 16: int32 / hotspot_moderate

0_to_30000 / shuffled / NULL 0.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hottest | 11.49 | 1,808.00 |
| eq_hot | 6.76 | 1,686.43 |
| eq_cold | 5.00 | 179.00 |
| eq_miss | 0.11 | 0.00 |
| ne_hit | 48.12 | 9,998,313.57 |
| lt_q01 | 683.42 | 99,415.00 |
| gt_q01 | 772.44 | 9,898,914.00 |
| lt_q11 | 234.97 | 1,100,066.00 |
| gt_q11 | 297.19 | 8,899,730.00 |
| lt_q33 | 316.30 | 3,300,304.00 |
| gt_q33 | 591.16 | 6,699,505.00 |
| lt_q50 | 211.25 | 5,000,769.00 |
| gt_q50 | 109.03 | 4,999,053.00 |
| lt_q77 | 500.22 | 7,699,662.00 |
| gt_q77 | 557.37 | 2,298,674.00 |
| lt_q90 | 438.13 | 8,999,885.00 |
| gt_q90 | 499.54 | 998,416.00 |
| lt_q99 | 796.20 | 9,900,081.00 |
| gt_q99 | 810.83 | 99,744.00 |
| is_null | 0.07 | 0.00 |
| is_not_null | 5.42 | 10,000,000.00 |

### Workload 17: int32 / hotspot_moderate

0_to_30000 / shuffled / NULL 10.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hottest | 11.13 | 1,634.00 |
| eq_hot | 6.85 | 1,521.43 |
| eq_cold | 3.95 | 159.43 |
| eq_miss | 0.11 | 0.00 |
| ne_hit | 121.76 | 8,998,478.57 |
| lt_q01 | 623.31 | 89,439.00 |
| gt_q01 | 795.08 | 8,909,041.00 |
| lt_q11 | 206.95 | 989,992.00 |
| gt_q11 | 324.71 | 8,009,837.00 |
| lt_q33 | 312.85 | 2,970,055.00 |
| gt_q33 | 572.59 | 6,029,786.00 |
| lt_q50 | 76.07 | 4,500,046.00 |
| gt_q50 | 254.24 | 4,499,765.00 |
| lt_q77 | 441.96 | 6,929,491.00 |
| gt_q77 | 544.74 | 2,068,983.00 |
| lt_q90 | 407.29 | 8,100,081.00 |
| gt_q90 | 510.84 | 899,747.00 |
| lt_q99 | 753.02 | 8,909,988.00 |
| gt_q99 | 645.00 | 89,843.00 |
| is_null | 28.66 | 1,000,000.00 |
| is_not_null | 101.58 | 9,000,000.00 |

### Workload 18: int32 / hotspot_moderate

0_to_30000 / shuffled / NULL 50.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hottest | 9.89 | 930.00 |
| eq_hot | 6.96 | 857.57 |
| eq_cold | 3.78 | 88.57 |
| eq_miss | 0.12 | 0.00 |
| ne_hit | 129.20 | 4,999,142.43 |
| lt_q01 | 436.63 | 50,293.00 |
| gt_q01 | 579.41 | 4,949,619.00 |
| lt_q11 | 1,634.78 | 549,983.00 |
| gt_q11 | 2,800.85 | 4,449,917.00 |
| lt_q33 | 247.42 | 1,649,989.00 |
| gt_q33 | 412.74 | 3,349,927.00 |
| lt_q50 | 220.78 | 2,499,974.00 |
| gt_q50 | 169.61 | 2,499,942.00 |
| lt_q77 | 302.62 | 3,850,042.00 |
| gt_q77 | 393.78 | 1,149,870.00 |
| lt_q90 | 272.68 | 4,499,937.00 |
| gt_q90 | 1,920.01 | 499,251.00 |
| lt_q99 | 544.65 | 4,950,051.00 |
| gt_q99 | 383.88 | 49,867.00 |
| is_null | 32.07 | 5,000,000.00 |
| is_not_null | 99.78 | 5,000,000.00 |

### Workload 19: int32 / hotspot_moderate

0_to_type_max / ascending / NULL 0.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hottest | 3.52 | 1,808.00 |
| eq_hot | 1.55 | 1,686.43 |
| eq_cold | 1.43 | 1.00 |
| eq_miss | 0.11 | 0.00 |
| ne_hit | 9.78 | 9,998,313.57 |
| lt_q01 | 152.51 | 100,000.00 |
| gt_q01 | 156.93 | 9,899,999.00 |
| lt_q11 | 102.07 | 1,100,000.00 |
| gt_q11 | 105.98 | 8,899,999.00 |
| lt_q33 | 224.08 | 3,300,000.00 |
| gt_q33 | 78.20 | 6,699,999.00 |
| lt_q50 | 80.13 | 5,000,000.00 |
| gt_q50 | 311.17 | 4,999,999.00 |
| lt_q77 | 182.75 | 7,700,000.00 |
| gt_q77 | 189.76 | 2,299,999.00 |
| lt_q90 | 207.90 | 9,000,475.00 |
| gt_q90 | 210.05 | 999,524.00 |
| lt_q99 | 230.39 | 9,900,000.00 |
| gt_q99 | 227.25 | 99,999.00 |
| is_null | 0.07 | 0.00 |
| is_not_null | 5.61 | 10,000,000.00 |

### Workload 20: int32 / hotspot_moderate

0_to_type_max / ascending / NULL 10.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hottest | 1.87 | 1,634.00 |
| eq_hot | 1.41 | 1,521.43 |
| eq_cold | 1.18 | 1.00 |
| eq_miss | 0.11 | 0.00 |
| ne_hit | 111.43 | 8,998,478.57 |
| lt_q01 | 211.55 | 90,000.00 |
| gt_q01 | 333.03 | 8,909,999.00 |
| lt_q11 | 108.13 | 990,135.00 |
| gt_q11 | 213.84 | 8,009,864.00 |
| lt_q33 | 39.12 | 2,970,049.00 |
| gt_q33 | 132.49 | 6,029,950.00 |
| lt_q50 | 212.96 | 4,500,000.00 |
| gt_q50 | 254.86 | 4,499,999.00 |
| lt_q77 | 341.98 | 6,930,000.00 |
| gt_q77 | 402.58 | 2,069,999.00 |
| lt_q90 | 189.53 | 8,100,000.00 |
| gt_q90 | 194.95 | 899,999.00 |
| lt_q99 | 391.70 | 8,910,000.00 |
| gt_q99 | 265.46 | 89,999.00 |
| is_null | 31.15 | 1,000,000.00 |
| is_not_null | 106.27 | 9,000,000.00 |

### Workload 21: int32 / hotspot_moderate

0_to_type_max / ascending / NULL 50.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hottest | 16.85 | 930.00 |
| eq_hot | 3.57 | 857.57 |
| eq_cold | 10.17 | 1.00 |
| eq_miss | 0.13 | 0.00 |
| ne_hit | 188.27 | 4,999,142.43 |
| lt_q01 | 399.44 | 50,000.00 |
| gt_q01 | 504.09 | 4,949,999.00 |
| lt_q11 | 56.31 | 549,803.00 |
| gt_q11 | 188.72 | 4,449,349.00 |
| lt_q33 | 386.69 | 1,650,398.00 |
| gt_q33 | 333.07 | 3,349,601.00 |
| lt_q50 | 634.28 | 2,500,000.00 |
| gt_q50 | 192.68 | 2,499,999.00 |
| lt_q77 | 720.89 | 3,850,000.00 |
| gt_q77 | 746.30 | 1,149,999.00 |
| lt_q90 | 263.68 | 4,499,807.00 |
| gt_q90 | 180.36 | 499,376.00 |
| lt_q99 | 241.39 | 4,950,000.00 |
| gt_q99 | 101.79 | 49,999.00 |
| is_null | 50.18 | 5,000,000.00 |
| is_not_null | 135.88 | 5,000,000.00 |

### Workload 22: int32 / hotspot_moderate

0_to_type_max / shuffled / NULL 0.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hottest | 9.14 | 1,808.00 |
| eq_hot | 7.30 | 1,686.43 |
| eq_cold | 1.35 | 1.00 |
| eq_miss | 0.11 | 0.00 |
| ne_hit | 47.13 | 9,998,313.57 |
| lt_q01 | 852.86 | 100,000.00 |
| gt_q01 | 943.36 | 9,899,999.00 |
| lt_q11 | 306.94 | 1,100,000.00 |
| gt_q11 | 359.72 | 8,899,999.00 |
| lt_q33 | 661.20 | 3,300,000.00 |
| gt_q33 | 601.39 | 6,699,999.00 |
| lt_q50 | 179.35 | 5,000,000.00 |
| gt_q50 | 549.98 | 4,999,999.00 |
| lt_q77 | 619.30 | 7,700,000.00 |
| gt_q77 | 688.78 | 2,299,999.00 |
| lt_q90 | 609.03 | 9,000,475.00 |
| gt_q90 | 665.09 | 999,524.00 |
| lt_q99 | 1,077.10 | 9,900,000.00 |
| gt_q99 | 943.57 | 99,999.00 |
| is_null | 0.08 | 0.00 |
| is_not_null | 5.69 | 10,000,000.00 |

### Workload 23: int32 / hotspot_moderate

0_to_type_max / shuffled / NULL 10.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hottest | 8.51 | 1,634.00 |
| eq_hot | 6.93 | 1,521.43 |
| eq_cold | 0.89 | 1.00 |
| eq_miss | 0.12 | 0.00 |
| ne_hit | 129.59 | 8,998,478.57 |
| lt_q01 | 872.25 | 90,000.00 |
| gt_q01 | 1,059.17 | 8,909,999.00 |
| lt_q11 | 256.27 | 990,135.00 |
| gt_q11 | 368.96 | 8,009,864.00 |
| lt_q33 | 294.38 | 2,970,049.00 |
| gt_q33 | 399.06 | 6,029,950.00 |
| lt_q50 | 345.26 | 4,500,000.00 |
| gt_q50 | 370.47 | 4,499,999.00 |
| lt_q77 | 738.16 | 6,930,000.00 |
| gt_q77 | 834.27 | 2,069,999.00 |
| lt_q90 | 515.06 | 8,100,000.00 |
| gt_q90 | 624.43 | 899,999.00 |
| lt_q99 | 1,153.69 | 8,910,000.00 |
| gt_q99 | 965.01 | 89,999.00 |
| is_null | 31.20 | 1,000,000.00 |
| is_not_null | 106.97 | 9,000,000.00 |

### Workload 24: int32 / hotspot_moderate

0_to_type_max / shuffled / NULL 50.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hottest | 9.23 | 930.00 |
| eq_hot | 6.36 | 857.57 |
| eq_cold | 1.09 | 1.00 |
| eq_miss | 0.11 | 0.00 |
| ne_hit | 120.83 | 4,999,142.43 |
| lt_q01 | 751.55 | 50,000.00 |
| gt_q01 | 896.21 | 4,949,999.00 |
| lt_q11 | 1,526.02 | 549,803.00 |
| gt_q11 | 2,569.31 | 4,449,349.00 |
| lt_q33 | 539.97 | 1,650,398.00 |
| gt_q33 | 394.13 | 3,349,601.00 |
| lt_q50 | 611.82 | 2,500,000.00 |
| gt_q50 | 155.95 | 2,499,999.00 |
| lt_q77 | 615.83 | 3,850,000.00 |
| gt_q77 | 710.99 | 1,149,999.00 |
| lt_q90 | 315.65 | 4,499,807.00 |
| gt_q90 | 1,972.93 | 499,376.00 |
| lt_q99 | 582.29 | 4,950,000.00 |
| gt_q99 | 417.00 | 49,999.00 |
| is_null | 29.66 | 5,000,000.00 |
| is_not_null | 97.87 | 5,000,000.00 |

### Workload 25: int32 / hotspot_extreme

0_to_30000 / ascending / NULL 0.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hottest | 3.83 | 30,457.00 |
| eq_hot | 1.51 | 30,065.14 |
| eq_cold | 1.56 | 37.71 |
| eq_miss | 0.16 | 0.00 |
| ne_hit | 12.07 | 9,969,934.86 |
| lt_q01 | 14.31 | 93,823.00 |
| gt_q01 | 51.72 | 9,876,245.00 |
| lt_q11 | 15.55 | 1,104,892.00 |
| gt_q11 | 25.42 | 8,895,066.00 |
| lt_q33 | 43.35 | 3,300,015.00 |
| gt_q33 | 68.35 | 6,699,941.00 |
| lt_q50 | 4.85 | 5,008,041.00 |
| gt_q50 | 15.75 | 4,991,928.00 |
| lt_q77 | 19.55 | 7,712,946.00 |
| gt_q77 | 27.35 | 2,287,026.00 |
| lt_q90 | 49.87 | 8,991,374.00 |
| gt_q90 | 38.64 | 978,825.00 |
| lt_q99 | 62.03 | 9,901,757.00 |
| gt_q99 | 29.51 | 98,201.00 |
| is_null | 0.26 | 0.00 |
| is_not_null | 11.61 | 10,000,000.00 |

### Workload 26: int32 / hotspot_extreme

0_to_30000 / ascending / NULL 10.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hottest | 0.95 | 27,406.00 |
| eq_hot | 0.97 | 27,084.57 |
| eq_cold | 0.63 | 28.71 |
| eq_miss | 0.11 | 0.00 |
| ne_hit | 103.47 | 8,972,915.43 |
| lt_q01 | 17.80 | 84,304.00 |
| gt_q01 | 111.49 | 8,888,705.00 |
| lt_q11 | 10.25 | 994,720.00 |
| gt_q11 | 105.44 | 8,005,255.00 |
| lt_q33 | 53.93 | 2,969,994.00 |
| gt_q33 | 140.14 | 6,029,977.00 |
| lt_q50 | 14.26 | 4,506,514.00 |
| gt_q50 | 97.99 | 4,493,455.00 |
| lt_q77 | 43.76 | 6,940,840.00 |
| gt_q77 | 104.79 | 2,059,118.00 |
| lt_q90 | 50.68 | 8,091,577.00 |
| gt_q90 | 49.36 | 881,562.00 |
| lt_q99 | 106.23 | 8,911,728.00 |
| gt_q99 | 21.90 | 88,244.00 |
| is_null | 29.30 | 1,000,000.00 |
| is_not_null | 99.67 | 9,000,000.00 |

### Workload 27: int32 / hotspot_extreme

0_to_30000 / ascending / NULL 50.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hottest | 1.27 | 15,275.00 |
| eq_hot | 1.11 | 15,094.71 |
| eq_cold | 0.72 | 17.00 |
| eq_miss | 0.13 | 0.00 |
| ne_hit | 112.00 | 4,984,905.29 |
| lt_q01 | 17.17 | 46,827.00 |
| gt_q01 | 116.38 | 4,938,137.00 |
| lt_q11 | 19.01 | 552,965.00 |
| gt_q11 | 121.80 | 4,447,007.00 |
| lt_q33 | 54.87 | 1,649,997.00 |
| gt_q33 | 146.66 | 3,349,983.00 |
| lt_q50 | 15.87 | 2,503,661.00 |
| gt_q50 | 104.45 | 2,496,321.00 |
| lt_q77 | 52.11 | 3,856,494.00 |
| gt_q77 | 157.16 | 1,143,493.00 |
| lt_q90 | 86.67 | 4,495,298.00 |
| gt_q90 | 71.98 | 489,839.00 |
| lt_q99 | 126.38 | 4,950,962.00 |
| gt_q99 | 30.03 | 49,021.00 |
| is_null | 32.82 | 5,000,000.00 |
| is_not_null | 113.90 | 5,000,000.00 |

### Workload 28: int32 / hotspot_extreme

0_to_30000 / shuffled / NULL 0.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hottest | 10.83 | 30,457.00 |
| eq_hot | 11.27 | 30,065.14 |
| eq_cold | 2.22 | 37.71 |
| eq_miss | 0.19 | 0.00 |
| ne_hit | 79.28 | 9,969,934.86 |
| lt_q01 | 719.74 | 93,823.00 |
| gt_q01 | 776.10 | 9,876,245.00 |
| lt_q11 | 204.28 | 1,104,892.00 |
| gt_q11 | 298.41 | 8,895,066.00 |
| lt_q33 | 385.95 | 3,300,015.00 |
| gt_q33 | 576.34 | 6,699,941.00 |
| lt_q50 | 32.09 | 5,008,041.00 |
| gt_q50 | 127.00 | 4,991,928.00 |
| lt_q77 | 277.63 | 7,712,946.00 |
| gt_q77 | 447.10 | 2,287,026.00 |
| lt_q90 | 441.81 | 8,991,374.00 |
| gt_q90 | 432.91 | 978,825.00 |
| lt_q99 | 539.93 | 9,901,757.00 |
| gt_q99 | 781.37 | 98,201.00 |
| is_null | 0.08 | 0.00 |
| is_not_null | 6.02 | 10,000,000.00 |

### Workload 29: int32 / hotspot_extreme

0_to_30000 / shuffled / NULL 10.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hottest | 9.03 | 27,406.00 |
| eq_hot | 7.76 | 27,084.57 |
| eq_cold | 1.49 | 28.71 |
| eq_miss | 0.11 | 0.00 |
| ne_hit | 141.27 | 8,972,915.43 |
| lt_q01 | 550.29 | 84,304.00 |
| gt_q01 | 680.24 | 8,888,705.00 |
| lt_q11 | 172.51 | 994,720.00 |
| gt_q11 | 283.25 | 8,005,255.00 |
| lt_q33 | 330.42 | 2,969,994.00 |
| gt_q33 | 507.29 | 6,029,977.00 |
| lt_q50 | 29.89 | 4,506,514.00 |
| gt_q50 | 149.63 | 4,493,455.00 |
| lt_q77 | 224.94 | 6,940,840.00 |
| gt_q77 | 328.10 | 2,059,118.00 |
| lt_q90 | 356.05 | 8,091,577.00 |
| gt_q90 | 390.67 | 881,562.00 |
| lt_q99 | 489.20 | 8,911,728.00 |
| gt_q99 | 645.75 | 88,244.00 |
| is_null | 29.23 | 1,000,000.00 |
| is_not_null | 99.67 | 9,000,000.00 |

### Workload 30: int32 / hotspot_extreme

0_to_30000 / shuffled / NULL 50.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hottest | 8.13 | 15,275.00 |
| eq_hot | 6.87 | 15,094.71 |
| eq_cold | 1.14 | 17.00 |
| eq_miss | 0.11 | 0.00 |
| ne_hit | 123.54 | 4,984,905.29 |
| lt_q01 | 340.47 | 46,827.00 |
| gt_q01 | 386.27 | 4,938,137.00 |
| lt_q11 | 1,468.88 | 552,965.00 |
| gt_q11 | 2,466.83 | 4,447,007.00 |
| lt_q33 | 235.58 | 1,649,997.00 |
| gt_q33 | 364.32 | 3,349,983.00 |
| lt_q50 | 30.31 | 2,503,661.00 |
| gt_q50 | 141.37 | 2,496,321.00 |
| lt_q77 | 168.51 | 3,856,494.00 |
| gt_q77 | 264.28 | 1,143,493.00 |
| lt_q90 | 234.86 | 4,495,298.00 |
| gt_q90 | 1,775.62 | 489,839.00 |
| lt_q99 | 280.11 | 4,950,962.00 |
| gt_q99 | 371.19 | 49,021.00 |
| is_null | 28.50 | 5,000,000.00 |
| is_not_null | 91.96 | 5,000,000.00 |

### Workload 31: int32 / hotspot_extreme

0_to_type_max / ascending / NULL 0.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hottest | 2.12 | 30,457.00 |
| eq_hot | 1.75 | 30,065.14 |
| eq_cold | 0.99 | 1.00 |
| eq_miss | 0.16 | 0.00 |
| ne_hit | 10.41 | 9,969,934.86 |
| lt_q01 | 6.55 | 104,987.00 |
| gt_q01 | 14.73 | 9,895,012.00 |
| lt_q11 | 20.87 | 1,113,296.00 |
| gt_q11 | 32.59 | 8,886,703.00 |
| lt_q33 | 356.48 | 3,292,646.00 |
| gt_q33 | 30.64 | 6,677,457.00 |
| lt_q50 | 3.78 | 5,010,733.00 |
| gt_q50 | 13.21 | 4,989,266.00 |
| lt_q77 | 24.53 | 7,702,936.00 |
| gt_q77 | 33.18 | 2,297,063.00 |
| lt_q90 | 25.22 | 9,000,790.00 |
| gt_q90 | 36.32 | 999,209.00 |
| lt_q99 | 42.28 | 9,904,341.00 |
| gt_q99 | 137.14 | 95,658.00 |
| is_null | 0.08 | 0.00 |
| is_not_null | 8.52 | 10,000,000.00 |

### Workload 32: int32 / hotspot_extreme

0_to_type_max / ascending / NULL 10.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hottest | 1.34 | 27,406.00 |
| eq_hot | 1.03 | 27,084.57 |
| eq_cold | 0.72 | 1.00 |
| eq_miss | 0.12 | 0.00 |
| ne_hit | 101.52 | 8,972,915.43 |
| lt_q01 | 5.27 | 94,376.00 |
| gt_q01 | 104.67 | 8,905,623.00 |
| lt_q11 | 16.00 | 1,002,190.00 |
| gt_q11 | 112.08 | 7,997,809.00 |
| lt_q33 | 248.04 | 2,962,986.00 |
| gt_q33 | 107.12 | 6,010,050.00 |
| lt_q50 | 14.19 | 4,509,442.00 |
| gt_q50 | 88.40 | 4,490,557.00 |
| lt_q77 | 48.93 | 6,932,597.00 |
| gt_q77 | 115.81 | 2,067,402.00 |
| lt_q90 | 56.24 | 8,101,084.00 |
| gt_q90 | 131.42 | 898,915.00 |
| lt_q99 | 107.42 | 8,914,053.00 |
| gt_q99 | 108.88 | 85,946.00 |
| is_null | 28.91 | 1,000,000.00 |
| is_not_null | 99.86 | 9,000,000.00 |

### Workload 33: int32 / hotspot_extreme

0_to_type_max / ascending / NULL 50.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hottest | 1.47 | 15,275.00 |
| eq_hot | 1.21 | 15,094.71 |
| eq_cold | 0.80 | 1.00 |
| eq_miss | 0.10 | 0.00 |
| ne_hit | 96.86 | 4,984,905.29 |
| lt_q01 | 8.57 | 52,463.00 |
| gt_q01 | 101.91 | 4,947,536.00 |
| lt_q11 | 14.30 | 542,583.00 |
| gt_q11 | 99.50 | 4,442,452.00 |
| lt_q33 | 153.17 | 1,646,302.00 |
| gt_q33 | 97.70 | 3,338,649.00 |
| lt_q50 | 15.16 | 2,505,536.00 |
| gt_q50 | 80.40 | 2,494,463.00 |
| lt_q77 | 59.74 | 3,852,082.00 |
| gt_q77 | 136.91 | 1,147,917.00 |
| lt_q90 | 57.11 | 4,500,441.00 |
| gt_q90 | 106.98 | 499,558.00 |
| lt_q99 | 105.47 | 4,952,268.00 |
| gt_q99 | 69.44 | 47,731.00 |
| is_null | 27.20 | 5,000,000.00 |
| is_not_null | 92.34 | 5,000,000.00 |

### Workload 34: int32 / hotspot_extreme

0_to_type_max / shuffled / NULL 0.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hottest | 9.88 | 30,457.00 |
| eq_hot | 8.81 | 30,065.14 |
| eq_cold | 1.20 | 1.00 |
| eq_miss | 0.11 | 0.00 |
| ne_hit | 68.36 | 9,969,934.86 |
| lt_q01 | 428.54 | 104,987.00 |
| gt_q01 | 771.31 | 9,895,012.00 |
| lt_q11 | 193.30 | 1,113,296.00 |
| gt_q11 | 255.02 | 8,886,703.00 |
| lt_q33 | 559.68 | 3,292,646.00 |
| gt_q33 | 277.15 | 6,677,457.00 |
| lt_q50 | 29.76 | 5,010,733.00 |
| gt_q50 | 97.31 | 4,989,266.00 |
| lt_q77 | 243.28 | 7,702,936.00 |
| gt_q77 | 307.06 | 2,297,063.00 |
| lt_q90 | 267.32 | 9,000,790.00 |
| gt_q90 | 327.32 | 999,209.00 |
| lt_q99 | 502.66 | 9,904,341.00 |
| gt_q99 | 747.84 | 95,658.00 |
| is_null | 0.07 | 0.00 |
| is_not_null | 5.80 | 10,000,000.00 |

### Workload 35: int32 / hotspot_extreme

0_to_type_max / shuffled / NULL 10.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hottest | 9.51 | 27,406.00 |
| eq_hot | 8.11 | 27,084.57 |
| eq_cold | 1.18 | 1.00 |
| eq_miss | 0.11 | 0.00 |
| ne_hit | 146.84 | 8,972,915.43 |
| lt_q01 | 397.78 | 94,376.00 |
| gt_q01 | 789.09 | 8,905,623.00 |
| lt_q11 | 180.05 | 1,002,190.00 |
| gt_q11 | 291.66 | 7,997,809.00 |
| lt_q33 | 517.59 | 2,962,986.00 |
| gt_q33 | 306.78 | 6,010,050.00 |
| lt_q50 | 30.55 | 4,509,442.00 |
| gt_q50 | 136.45 | 4,490,557.00 |
| lt_q77 | 230.61 | 6,932,597.00 |
| gt_q77 | 333.98 | 2,067,402.00 |
| lt_q90 | 253.15 | 8,101,084.00 |
| gt_q90 | 361.13 | 898,915.00 |
| lt_q99 | 536.06 | 8,914,053.00 |
| gt_q99 | 678.75 | 85,946.00 |
| is_null | 30.62 | 1,000,000.00 |
| is_not_null | 104.90 | 9,000,000.00 |

### Workload 36: int32 / hotspot_extreme

0_to_type_max / shuffled / NULL 50.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hottest | 8.18 | 15,275.00 |
| eq_hot | 6.82 | 15,094.71 |
| eq_cold | 1.38 | 1.00 |
| eq_miss | 0.11 | 0.00 |
| ne_hit | 122.34 | 4,984,905.29 |
| lt_q01 | 156.16 | 52,463.00 |
| gt_q01 | 479.71 | 4,947,536.00 |
| lt_q11 | 1,458.60 | 542,583.00 |
| gt_q11 | 2,471.47 | 4,442,452.00 |
| lt_q33 | 320.84 | 1,646,302.00 |
| gt_q33 | 239.21 | 3,338,649.00 |
| lt_q50 | 29.63 | 2,505,536.00 |
| gt_q50 | 123.07 | 2,494,463.00 |
| lt_q77 | 165.96 | 3,852,082.00 |
| gt_q77 | 262.71 | 1,147,917.00 |
| lt_q90 | 180.76 | 4,500,441.00 |
| gt_q90 | 1,894.70 | 499,558.00 |
| lt_q99 | 291.68 | 4,952,268.00 |
| gt_q99 | 405.39 | 47,731.00 |
| is_null | 30.34 | 5,000,000.00 |
| is_not_null | 94.29 | 5,000,000.00 |

### Workload 37: int64 / uniform

0_to_30000 / ascending / NULL 0.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hit | 0.62 | 340.14 |
| eq_miss | 0.11 | 0.00 |
| ne_hit | 7.06 | 9,999,659.86 |
| lt_q01 | 27.70 | 100,109.00 |
| gt_q01 | 33.89 | 9,899,529.00 |
| lt_q11 | 26.26 | 1,099,891.00 |
| gt_q11 | 32.04 | 8,899,775.00 |
| lt_q33 | 43.63 | 3,300,159.00 |
| gt_q33 | 79.29 | 6,699,531.00 |
| lt_q50 | 19.71 | 4,999,849.00 |
| gt_q50 | 21.74 | 4,999,804.00 |
| lt_q77 | 85.20 | 7,700,066.00 |
| gt_q77 | 88.89 | 2,299,593.00 |
| lt_q90 | 60.88 | 8,999,909.00 |
| gt_q90 | 65.34 | 999,770.00 |
| lt_q99 | 32.78 | 9,900,136.00 |
| gt_q99 | 25.08 | 99,550.00 |
| is_null | 0.07 | 0.00 |
| is_not_null | 5.24 | 10,000,000.00 |

### Workload 38: int64 / uniform

0_to_30000 / ascending / NULL 10.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hit | 1.02 | 303.43 |
| eq_miss | 0.11 | 0.00 |
| ne_hit | 101.38 | 8,999,696.57 |
| lt_q01 | 32.26 | 90,089.00 |
| gt_q01 | 131.33 | 8,909,583.00 |
| lt_q11 | 73.59 | 990,075.00 |
| gt_q11 | 166.75 | 8,009,621.00 |
| lt_q33 | 50.68 | 2,969,935.00 |
| gt_q33 | 156.19 | 6,029,755.00 |
| lt_q50 | 15.12 | 4,500,017.00 |
| gt_q50 | 98.44 | 4,499,672.00 |
| lt_q77 | 99.77 | 6,929,920.00 |
| gt_q77 | 157.16 | 2,069,763.00 |
| lt_q90 | 103.06 | 8,099,897.00 |
| gt_q90 | 110.09 | 899,810.00 |
| lt_q99 | 134.98 | 8,910,074.00 |
| gt_q99 | 29.84 | 89,642.00 |
| is_null | 29.30 | 1,000,000.00 |
| is_not_null | 99.62 | 9,000,000.00 |

### Workload 39: int64 / uniform

0_to_30000 / ascending / NULL 50.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hit | 0.89 | 169.57 |
| eq_miss | 0.11 | 0.00 |
| ne_hit | 94.85 | 4,999,830.43 |
| lt_q01 | 33.80 | 50,098.00 |
| gt_q01 | 128.22 | 4,949,754.00 |
| lt_q11 | 43.84 | 549,925.00 |
| gt_q11 | 131.70 | 4,449,901.00 |
| lt_q33 | 56.20 | 1,650,004.00 |
| gt_q33 | 131.42 | 3,349,819.00 |
| lt_q50 | 61.17 | 2,500,079.00 |
| gt_q50 | 86.29 | 2,499,751.00 |
| lt_q77 | 77.27 | 3,850,016.00 |
| gt_q77 | 154.72 | 1,149,810.00 |
| lt_q90 | 83.17 | 4,500,028.00 |
| gt_q90 | 85.85 | 499,809.00 |
| lt_q99 | 113.41 | 4,950,051.00 |
| gt_q99 | 15.73 | 49,752.00 |
| is_null | 29.41 | 5,000,000.00 |
| is_not_null | 93.71 | 5,000,000.00 |

### Workload 40: int64 / uniform

0_to_30000 / shuffled / NULL 0.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hit | 5.65 | 340.14 |
| eq_miss | 0.11 | 0.00 |
| ne_hit | 44.36 | 9,999,659.86 |
| lt_q01 | 709.79 | 100,109.00 |
| gt_q01 | 795.67 | 9,899,529.00 |
| lt_q11 | 219.20 | 1,099,891.00 |
| gt_q11 | 279.98 | 8,899,775.00 |
| lt_q33 | 366.82 | 3,300,159.00 |
| gt_q33 | 596.13 | 6,699,531.00 |
| lt_q50 | 148.35 | 4,999,849.00 |
| gt_q50 | 170.37 | 4,999,804.00 |
| lt_q77 | 512.81 | 7,700,066.00 |
| gt_q77 | 570.44 | 2,299,593.00 |
| lt_q90 | 445.43 | 8,999,909.00 |
| gt_q90 | 534.94 | 999,770.00 |
| lt_q99 | 812.31 | 9,900,136.00 |
| gt_q99 | 661.14 | 99,550.00 |
| is_null | 0.07 | 0.00 |
| is_not_null | 6.07 | 10,000,000.00 |

### Workload 41: int64 / uniform

0_to_30000 / shuffled / NULL 10.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hit | 4.63 | 303.43 |
| eq_miss | 0.11 | 0.00 |
| ne_hit | 118.58 | 8,999,696.57 |
| lt_q01 | 632.06 | 90,089.00 |
| gt_q01 | 788.54 | 8,909,583.00 |
| lt_q11 | 211.17 | 990,075.00 |
| gt_q11 | 315.40 | 8,009,621.00 |
| lt_q33 | 313.50 | 2,969,935.00 |
| gt_q33 | 579.27 | 6,029,755.00 |
| lt_q50 | 29.21 | 4,500,017.00 |
| gt_q50 | 149.64 | 4,499,672.00 |
| lt_q77 | 451.95 | 6,929,920.00 |
| gt_q77 | 551.79 | 2,069,763.00 |
| lt_q90 | 409.24 | 8,099,897.00 |
| gt_q90 | 506.27 | 899,810.00 |
| lt_q99 | 810.36 | 8,910,074.00 |
| gt_q99 | 578.31 | 89,642.00 |
| is_null | 29.80 | 1,000,000.00 |
| is_not_null | 99.37 | 9,000,000.00 |

### Workload 42: int64 / uniform

0_to_30000 / shuffled / NULL 50.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hit | 4.09 | 169.57 |
| eq_miss | 0.11 | 0.00 |
| ne_hit | 108.25 | 4,999,830.43 |
| lt_q01 | 406.57 | 50,098.00 |
| gt_q01 | 550.33 | 4,949,754.00 |
| lt_q11 | 1,392.81 | 549,925.00 |
| gt_q11 | 2,389.67 | 4,449,901.00 |
| lt_q33 | 305.22 | 1,650,004.00 |
| gt_q33 | 382.33 | 3,349,819.00 |
| lt_q50 | 256.16 | 2,500,079.00 |
| gt_q50 | 150.06 | 2,499,751.00 |
| lt_q77 | 278.94 | 3,850,016.00 |
| gt_q77 | 370.01 | 1,149,810.00 |
| lt_q90 | 264.81 | 4,500,028.00 |
| gt_q90 | 1,855.08 | 499,809.00 |
| lt_q99 | 502.19 | 4,950,051.00 |
| gt_q99 | 335.24 | 49,752.00 |
| is_null | 29.33 | 5,000,000.00 |
| is_not_null | 92.37 | 5,000,000.00 |

### Workload 43: int64 / uniform

0_to_type_max / ascending / NULL 0.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hit | 7.32 | 1.00 |
| eq_miss | 0.13 | 0.00 |
| ne_hit | 9.06 | 9,999,999.00 |
| lt_q01 | 27.14 | 100,000.00 |
| gt_q01 | 21.29 | 9,899,999.00 |
| lt_q11 | 25.19 | 1,100,000.00 |
| gt_q11 | 35.64 | 8,899,999.00 |
| lt_q33 | 36.06 | 3,300,000.00 |
| gt_q33 | 44.63 | 6,699,999.00 |
| lt_q50 | 4.06 | 5,000,000.00 |
| gt_q50 | 13.95 | 4,999,999.00 |
| lt_q77 | 49.96 | 7,700,000.00 |
| gt_q77 | 63.07 | 2,299,999.00 |
| lt_q90 | 58.48 | 9,000,000.00 |
| gt_q90 | 66.17 | 999,999.00 |
| lt_q99 | 92.03 | 9,900,000.00 |
| gt_q99 | 608.22 | 99,999.00 |
| is_null | 0.09 | 0.00 |
| is_not_null | 7.74 | 10,000,000.00 |

### Workload 44: int64 / uniform

0_to_type_max / ascending / NULL 10.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hit | 1.78 | 1.00 |
| eq_miss | 0.12 | 0.00 |
| ne_hit | 101.21 | 8,999,999.00 |
| lt_q01 | 9.89 | 90,000.00 |
| gt_q01 | 114.26 | 8,909,999.00 |
| lt_q11 | 29.24 | 990,000.00 |
| gt_q11 | 163.07 | 8,009,999.00 |
| lt_q33 | 33.15 | 2,970,000.00 |
| gt_q33 | 120.54 | 6,029,999.00 |
| lt_q50 | 15.88 | 4,500,000.00 |
| gt_q50 | 93.91 | 4,499,999.00 |
| lt_q77 | 67.72 | 6,930,000.00 |
| gt_q77 | 122.99 | 2,069,999.00 |
| lt_q90 | 78.88 | 8,100,000.00 |
| gt_q90 | 676.02 | 899,999.00 |
| lt_q99 | 111.42 | 8,910,000.00 |
| gt_q99 | 550.09 | 89,999.00 |
| is_null | 29.56 | 1,000,000.00 |
| is_not_null | 100.06 | 9,000,000.00 |

### Workload 45: int64 / uniform

0_to_type_max / ascending / NULL 50.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hit | 0.70 | 1.00 |
| eq_miss | 0.11 | 0.00 |
| ne_hit | 94.15 | 4,999,999.00 |
| lt_q01 | 10.71 | 50,000.00 |
| gt_q01 | 103.65 | 4,949,999.00 |
| lt_q11 | 23.20 | 550,000.00 |
| gt_q11 | 111.30 | 4,449,999.00 |
| lt_q33 | 33.61 | 1,650,000.00 |
| gt_q33 | 111.13 | 3,349,999.00 |
| lt_q50 | 14.87 | 2,500,000.00 |
| gt_q50 | 81.75 | 2,499,999.00 |
| lt_q77 | 57.57 | 3,850,000.00 |
| gt_q77 | 730.72 | 1,149,999.00 |
| lt_q90 | 64.45 | 4,500,000.00 |
| gt_q90 | 639.05 | 499,999.00 |
| lt_q99 | 104.27 | 4,950,000.00 |
| gt_q99 | 539.95 | 49,999.00 |
| is_null | 30.29 | 5,000,000.00 |
| is_not_null | 92.69 | 5,000,000.00 |

### Workload 46: int64 / uniform

0_to_type_max / shuffled / NULL 0.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hit | 1.37 | 1.00 |
| eq_miss | 0.13 | 0.00 |
| ne_hit | 8.79 | 9,999,999.00 |
| lt_q01 | 737.69 | 100,000.00 |
| gt_q01 | 851.73 | 9,899,999.00 |
| lt_q11 | 235.59 | 1,100,000.00 |
| gt_q11 | 310.35 | 8,899,999.00 |
| lt_q33 | 372.70 | 3,300,000.00 |
| gt_q33 | 453.35 | 6,699,999.00 |
| lt_q50 | 36.47 | 5,000,000.00 |
| gt_q50 | 111.14 | 4,999,999.00 |
| lt_q77 | 427.19 | 7,700,000.00 |
| gt_q77 | 515.47 | 2,299,999.00 |
| lt_q90 | 540.91 | 9,000,000.00 |
| gt_q90 | 618.82 | 999,999.00 |
| lt_q99 | 893.05 | 9,900,000.00 |
| gt_q99 | 1,786.43 | 99,999.00 |
| is_null | 0.08 | 0.00 |
| is_not_null | 7.48 | 10,000,000.00 |

### Workload 47: int64 / uniform

0_to_type_max / shuffled / NULL 10.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hit | 1.88 | 1.00 |
| eq_miss | 0.11 | 0.00 |
| ne_hit | 101.97 | 8,999,999.00 |
| lt_q01 | 570.30 | 90,000.00 |
| gt_q01 | 760.68 | 8,909,999.00 |
| lt_q11 | 195.27 | 990,000.00 |
| gt_q11 | 303.48 | 8,009,999.00 |
| lt_q33 | 271.86 | 2,970,000.00 |
| gt_q33 | 370.71 | 6,029,999.00 |
| lt_q50 | 29.62 | 4,500,000.00 |
| gt_q50 | 130.01 | 4,499,999.00 |
| lt_q77 | 308.82 | 6,930,000.00 |
| gt_q77 | 410.27 | 2,069,999.00 |
| lt_q90 | 368.53 | 8,100,000.00 |
| gt_q90 | 469.16 | 899,999.00 |
| lt_q99 | 738.09 | 8,910,000.00 |
| gt_q99 | 1,374.31 | 89,999.00 |
| is_null | 29.44 | 1,000,000.00 |
| is_not_null | 99.39 | 9,000,000.00 |

### Workload 48: int64 / uniform

0_to_type_max / shuffled / NULL 50.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hit | 1.74 | 1.00 |
| eq_miss | 0.11 | 0.00 |
| ne_hit | 109.32 | 4,999,999.00 |
| lt_q01 | 219.44 | 50,000.00 |
| gt_q01 | 504.09 | 4,949,999.00 |
| lt_q11 | 1,397.96 | 550,000.00 |
| gt_q11 | 2,568.11 | 4,449,999.00 |
| lt_q33 | 173.11 | 1,650,000.00 |
| gt_q33 | 265.82 | 3,349,999.00 |
| lt_q50 | 29.55 | 2,500,000.00 |
| gt_q50 | 129.30 | 2,499,999.00 |
| lt_q77 | 195.51 | 3,850,000.00 |
| gt_q77 | 288.97 | 1,149,999.00 |
| lt_q90 | 224.56 | 4,500,000.00 |
| gt_q90 | 2,694.09 | 499,999.00 |
| lt_q99 | 368.13 | 4,950,000.00 |
| gt_q99 | 1,156.92 | 49,999.00 |
| is_null | 29.71 | 5,000,000.00 |
| is_not_null | 93.52 | 5,000,000.00 |

### Workload 49: int64 / hotspot_moderate

0_to_30000 / ascending / NULL 0.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hottest | 0.68 | 1,808.00 |
| eq_hot | 0.64 | 1,686.43 |
| eq_cold | 0.61 | 179.00 |
| eq_miss | 0.11 | 0.00 |
| ne_hit | 9.81 | 9,998,313.57 |
| lt_q01 | 24.30 | 99,415.00 |
| gt_q01 | 34.68 | 9,898,914.00 |
| lt_q11 | 45.44 | 1,100,066.00 |
| gt_q11 | 50.92 | 8,899,730.00 |
| lt_q33 | 30.21 | 3,300,304.00 |
| gt_q33 | 91.03 | 6,699,505.00 |
| lt_q50 | 32.30 | 5,000,769.00 |
| gt_q50 | 13.62 | 4,999,053.00 |
| lt_q77 | 92.46 | 7,699,662.00 |
| gt_q77 | 94.85 | 2,298,674.00 |
| lt_q90 | 80.48 | 8,999,885.00 |
| gt_q90 | 83.35 | 998,416.00 |
| lt_q99 | 38.87 | 9,900,081.00 |
| gt_q99 | 31.24 | 99,744.00 |
| is_null | 0.07 | 0.00 |
| is_not_null | 5.19 | 10,000,000.00 |

### Workload 50: int64 / hotspot_moderate

0_to_30000 / ascending / NULL 10.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hottest | 0.74 | 1,634.00 |
| eq_hot | 0.65 | 1,521.43 |
| eq_cold | 0.62 | 159.43 |
| eq_miss | 0.11 | 0.00 |
| ne_hit | 105.15 | 8,998,478.57 |
| lt_q01 | 30.85 | 89,439.00 |
| gt_q01 | 134.35 | 8,909,041.00 |
| lt_q11 | 78.35 | 989,992.00 |
| gt_q11 | 174.70 | 8,009,837.00 |
| lt_q33 | 50.65 | 2,970,055.00 |
| gt_q33 | 172.50 | 6,029,786.00 |
| lt_q50 | 30.37 | 4,500,046.00 |
| gt_q50 | 116.49 | 4,499,765.00 |
| lt_q77 | 88.66 | 6,929,491.00 |
| gt_q77 | 144.79 | 2,068,983.00 |
| lt_q90 | 100.33 | 8,100,081.00 |
| gt_q90 | 107.61 | 899,747.00 |
| lt_q99 | 120.08 | 8,909,988.00 |
| gt_q99 | 36.87 | 89,843.00 |
| is_null | 30.87 | 1,000,000.00 |
| is_not_null | 103.17 | 9,000,000.00 |

### Workload 51: int64 / hotspot_moderate

0_to_30000 / ascending / NULL 50.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hottest | 3.62 | 930.00 |
| eq_hot | 1.00 | 857.57 |
| eq_cold | 0.75 | 88.57 |
| eq_miss | 0.11 | 0.00 |
| ne_hit | 95.21 | 4,999,142.43 |
| lt_q01 | 32.96 | 50,293.00 |
| gt_q01 | 125.45 | 4,949,619.00 |
| lt_q11 | 43.11 | 549,983.00 |
| gt_q11 | 130.13 | 4,449,917.00 |
| lt_q33 | 45.05 | 1,649,989.00 |
| gt_q33 | 143.09 | 3,349,927.00 |
| lt_q50 | 48.68 | 2,499,974.00 |
| gt_q50 | 91.55 | 2,499,942.00 |
| lt_q77 | 73.61 | 3,850,042.00 |
| gt_q77 | 178.35 | 1,149,870.00 |
| lt_q90 | 68.43 | 4,499,937.00 |
| gt_q90 | 75.26 | 499,251.00 |
| lt_q99 | 112.35 | 4,950,051.00 |
| gt_q99 | 14.68 | 49,867.00 |
| is_null | 27.38 | 5,000,000.00 |
| is_not_null | 92.39 | 5,000,000.00 |

### Workload 52: int64 / hotspot_moderate

0_to_30000 / shuffled / NULL 0.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hottest | 9.09 | 1,808.00 |
| eq_hot | 6.81 | 1,686.43 |
| eq_cold | 4.09 | 179.00 |
| eq_miss | 0.11 | 0.00 |
| ne_hit | 45.96 | 9,998,313.57 |
| lt_q01 | 658.80 | 99,415.00 |
| gt_q01 | 760.65 | 9,898,914.00 |
| lt_q11 | 229.86 | 1,100,066.00 |
| gt_q11 | 293.56 | 8,899,730.00 |
| lt_q33 | 312.06 | 3,300,304.00 |
| gt_q33 | 580.88 | 6,699,505.00 |
| lt_q50 | 208.96 | 5,000,769.00 |
| gt_q50 | 107.54 | 4,999,053.00 |
| lt_q77 | 490.74 | 7,699,662.00 |
| gt_q77 | 557.50 | 2,298,674.00 |
| lt_q90 | 436.92 | 8,999,885.00 |
| gt_q90 | 506.14 | 998,416.00 |
| lt_q99 | 797.28 | 9,900,081.00 |
| gt_q99 | 689.60 | 99,744.00 |
| is_null | 0.07 | 0.00 |
| is_not_null | 6.35 | 10,000,000.00 |

### Workload 53: int64 / hotspot_moderate

0_to_30000 / shuffled / NULL 10.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hottest | 8.50 | 1,634.00 |
| eq_hot | 8.82 | 1,521.43 |
| eq_cold | 5.22 | 159.43 |
| eq_miss | 0.11 | 0.00 |
| ne_hit | 129.00 | 8,998,478.57 |
| lt_q01 | 673.18 | 89,439.00 |
| gt_q01 | 859.36 | 8,909,041.00 |
| lt_q11 | 216.74 | 989,992.00 |
| gt_q11 | 382.34 | 8,009,837.00 |
| lt_q33 | 355.06 | 2,970,055.00 |
| gt_q33 | 579.38 | 6,029,786.00 |
| lt_q50 | 82.51 | 4,500,046.00 |
| gt_q50 | 292.21 | 4,499,765.00 |
| lt_q77 | 440.33 | 6,929,491.00 |
| gt_q77 | 542.02 | 2,068,983.00 |
| lt_q90 | 406.61 | 8,100,081.00 |
| gt_q90 | 523.46 | 899,747.00 |
| lt_q99 | 803.99 | 8,909,988.00 |
| gt_q99 | 637.96 | 89,843.00 |
| is_null | 29.40 | 1,000,000.00 |
| is_not_null | 104.64 | 9,000,000.00 |

### Workload 54: int64 / hotspot_moderate

0_to_30000 / shuffled / NULL 50.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hottest | 9.79 | 930.00 |
| eq_hot | 6.20 | 857.57 |
| eq_cold | 3.17 | 88.57 |
| eq_miss | 0.11 | 0.00 |
| ne_hit | 112.33 | 4,999,142.43 |
| lt_q01 | 424.80 | 50,293.00 |
| gt_q01 | 560.21 | 4,949,619.00 |
| lt_q11 | 1,512.54 | 549,983.00 |
| gt_q11 | 2,519.19 | 4,449,917.00 |
| lt_q33 | 230.63 | 1,649,989.00 |
| gt_q33 | 385.54 | 3,349,927.00 |
| lt_q50 | 204.36 | 2,499,974.00 |
| gt_q50 | 161.02 | 2,499,942.00 |
| lt_q77 | 281.07 | 3,850,042.00 |
| gt_q77 | 380.73 | 1,149,870.00 |
| lt_q90 | 251.59 | 4,499,937.00 |
| gt_q90 | 1,838.72 | 499,251.00 |
| lt_q99 | 522.50 | 4,950,051.00 |
| gt_q99 | 337.51 | 49,867.00 |
| is_null | 29.16 | 5,000,000.00 |
| is_not_null | 91.90 | 5,000,000.00 |

### Workload 55: int64 / hotspot_moderate

0_to_type_max / ascending / NULL 0.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hottest | 0.82 | 1,808.00 |
| eq_hot | 0.78 | 1,686.43 |
| eq_cold | 0.66 | 1.00 |
| eq_miss | 0.12 | 0.00 |
| ne_hit | 9.97 | 9,998,313.57 |
| lt_q01 | 106.03 | 100,000.00 |
| gt_q01 | 112.27 | 9,899,999.00 |
| lt_q11 | 50.44 | 1,100,536.00 |
| gt_q11 | 54.43 | 8,899,463.00 |
| lt_q33 | 375.13 | 3,300,064.00 |
| gt_q33 | 195.73 | 6,699,935.00 |
| lt_q50 | 121.57 | 5,000,000.00 |
| gt_q50 | 304.05 | 4,999,999.00 |
| lt_q77 | 256.86 | 7,700,000.00 |
| gt_q77 | 260.55 | 2,299,999.00 |
| lt_q90 | 328.68 | 9,000,000.00 |
| gt_q90 | 332.18 | 999,999.00 |
| lt_q99 | 127.71 | 9,899,771.00 |
| gt_q99 | 112.90 | 98,623.00 |
| is_null | 0.07 | 0.00 |
| is_not_null | 5.44 | 10,000,000.00 |

### Workload 56: int64 / hotspot_moderate

0_to_type_max / ascending / NULL 10.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hottest | 1.21 | 1,634.00 |
| eq_hot | 1.07 | 1,521.43 |
| eq_cold | 0.95 | 1.00 |
| eq_miss | 0.12 | 0.00 |
| ne_hit | 115.81 | 8,998,478.57 |
| lt_q01 | 213.97 | 90,000.00 |
| gt_q01 | 339.86 | 8,909,999.00 |
| lt_q11 | 37.93 | 990,733.00 |
| gt_q11 | 155.56 | 8,009,266.00 |
| lt_q33 | 200.76 | 2,970,403.00 |
| gt_q33 | 417.33 | 6,029,596.00 |
| lt_q50 | 328.35 | 4,500,000.00 |
| gt_q50 | 294.95 | 4,499,999.00 |
| lt_q77 | 148.21 | 6,930,000.00 |
| gt_q77 | 210.37 | 2,069,999.00 |
| lt_q90 | 308.29 | 8,100,000.00 |
| gt_q90 | 344.90 | 899,999.00 |
| lt_q99 | 270.96 | 8,909,652.00 |
| gt_q99 | 198.21 | 88,895.00 |
| is_null | 32.89 | 1,000,000.00 |
| is_not_null | 116.16 | 9,000,000.00 |

### Workload 57: int64 / hotspot_moderate

0_to_type_max / ascending / NULL 50.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hottest | 0.91 | 930.00 |
| eq_hot | 0.68 | 857.57 |
| eq_cold | 0.70 | 1.00 |
| eq_miss | 0.11 | 0.00 |
| ne_hit | 97.51 | 4,999,142.43 |
| lt_q01 | 222.58 | 50,000.00 |
| gt_q01 | 317.73 | 4,949,999.00 |
| lt_q11 | 25.65 | 549,740.00 |
| gt_q11 | 109.65 | 4,449,425.00 |
| lt_q33 | 73.77 | 1,649,873.00 |
| gt_q33 | 374.22 | 3,349,327.00 |
| lt_q50 | 237.22 | 2,500,000.00 |
| gt_q50 | 300.52 | 2,499,999.00 |
| lt_q77 | 153.51 | 3,850,000.00 |
| gt_q77 | 278.90 | 1,149,999.00 |
| lt_q90 | 399.50 | 4,500,000.00 |
| gt_q90 | 423.93 | 499,999.00 |
| lt_q99 | 307.52 | 4,950,000.00 |
| gt_q99 | 206.07 | 49,999.00 |
| is_null | 29.76 | 5,000,000.00 |
| is_not_null | 95.71 | 5,000,000.00 |

### Workload 58: int64 / hotspot_moderate

0_to_type_max / shuffled / NULL 0.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hottest | 8.96 | 1,808.00 |
| eq_hot | 7.54 | 1,686.43 |
| eq_cold | 1.17 | 1.00 |
| eq_miss | 0.12 | 0.00 |
| ne_hit | 46.64 | 9,998,313.57 |
| lt_q01 | 806.38 | 100,000.00 |
| gt_q01 | 881.12 | 9,899,999.00 |
| lt_q11 | 243.96 | 1,100,536.00 |
| gt_q11 | 306.51 | 8,899,463.00 |
| lt_q33 | 852.07 | 3,300,064.00 |
| gt_q33 | 724.16 | 6,699,935.00 |
| lt_q50 | 221.38 | 5,000,000.00 |
| gt_q50 | 527.08 | 4,999,999.00 |
| lt_q77 | 729.81 | 7,700,000.00 |
| gt_q77 | 781.05 | 2,299,999.00 |
| lt_q90 | 767.58 | 9,000,000.00 |
| gt_q90 | 846.12 | 999,999.00 |
| lt_q99 | 899.56 | 9,899,771.00 |
| gt_q99 | 748.90 | 98,623.00 |
| is_null | 0.07 | 0.00 |
| is_not_null | 5.61 | 10,000,000.00 |

### Workload 59: int64 / hotspot_moderate

0_to_type_max / shuffled / NULL 10.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hottest | 8.57 | 1,634.00 |
| eq_hot | 6.53 | 1,521.43 |
| eq_cold | 0.73 | 1.00 |
| eq_miss | 0.11 | 0.00 |
| ne_hit | 124.90 | 8,998,478.57 |
| lt_q01 | 843.82 | 90,000.00 |
| gt_q01 | 1,017.18 | 8,909,999.00 |
| lt_q11 | 201.63 | 990,733.00 |
| gt_q11 | 315.96 | 8,009,266.00 |
| lt_q33 | 507.50 | 2,970,403.00 |
| gt_q33 | 852.28 | 6,029,596.00 |
| lt_q50 | 492.06 | 4,500,000.00 |
| gt_q50 | 404.95 | 4,499,999.00 |
| lt_q77 | 507.44 | 6,930,000.00 |
| gt_q77 | 607.31 | 2,069,999.00 |
| lt_q90 | 637.44 | 8,100,000.00 |
| gt_q90 | 746.43 | 899,999.00 |
| lt_q99 | 926.90 | 8,909,652.00 |
| gt_q99 | 725.82 | 88,895.00 |
| is_null | 29.14 | 1,000,000.00 |
| is_not_null | 102.79 | 9,000,000.00 |

### Workload 60: int64 / hotspot_moderate

0_to_type_max / shuffled / NULL 50.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hottest | 9.80 | 930.00 |
| eq_hot | 6.68 | 857.57 |
| eq_cold | 1.23 | 1.00 |
| eq_miss | 0.10 | 0.00 |
| ne_hit | 112.63 | 4,999,142.43 |
| lt_q01 | 649.83 | 50,000.00 |
| gt_q01 | 792.84 | 4,949,999.00 |
| lt_q11 | 1,430.84 | 549,740.00 |
| gt_q11 | 2,425.43 | 4,449,425.00 |
| lt_q33 | 223.29 | 1,649,873.00 |
| gt_q33 | 653.09 | 3,349,327.00 |
| lt_q50 | 380.52 | 2,500,000.00 |
| gt_q50 | 444.18 | 2,499,999.00 |
| lt_q77 | 364.21 | 3,850,000.00 |
| gt_q77 | 460.03 | 1,149,999.00 |
| lt_q90 | 618.09 | 4,500,000.00 |
| gt_q90 | 2,338.37 | 499,999.00 |
| lt_q99 | 762.45 | 4,950,000.00 |
| gt_q99 | 605.95 | 49,999.00 |
| is_null | 29.90 | 5,000,000.00 |
| is_not_null | 97.18 | 5,000,000.00 |

### Workload 61: int64 / hotspot_extreme

0_to_30000 / ascending / NULL 0.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hottest | 1.07 | 30,457.00 |
| eq_hot | 1.02 | 30,065.14 |
| eq_cold | 0.68 | 37.71 |
| eq_miss | 0.12 | 0.00 |
| ne_hit | 9.86 | 9,969,934.86 |
| lt_q01 | 11.17 | 93,823.00 |
| gt_q01 | 46.20 | 9,876,245.00 |
| lt_q11 | 13.68 | 1,104,892.00 |
| gt_q11 | 22.49 | 8,895,066.00 |
| lt_q33 | 39.37 | 3,300,015.00 |
| gt_q33 | 62.69 | 6,699,941.00 |
| lt_q50 | 3.53 | 5,008,041.00 |
| gt_q50 | 11.19 | 4,991,928.00 |
| lt_q77 | 16.61 | 7,712,946.00 |
| gt_q77 | 23.59 | 2,287,026.00 |
| lt_q90 | 40.82 | 8,991,374.00 |
| gt_q90 | 35.26 | 978,825.00 |
| lt_q99 | 53.36 | 9,901,757.00 |
| gt_q99 | 23.85 | 98,201.00 |
| is_null | 0.08 | 0.00 |
| is_not_null | 7.11 | 10,000,000.00 |

### Workload 62: int64 / hotspot_extreme

0_to_30000 / ascending / NULL 10.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hottest | 0.89 | 27,406.00 |
| eq_hot | 0.95 | 27,084.57 |
| eq_cold | 0.62 | 28.71 |
| eq_miss | 0.11 | 0.00 |
| ne_hit | 101.86 | 8,972,915.43 |
| lt_q01 | 17.66 | 84,304.00 |
| gt_q01 | 111.73 | 8,888,705.00 |
| lt_q11 | 10.39 | 994,720.00 |
| gt_q11 | 105.51 | 8,005,255.00 |
| lt_q33 | 53.24 | 2,969,994.00 |
| gt_q33 | 140.08 | 6,029,977.00 |
| lt_q50 | 13.99 | 4,506,514.00 |
| gt_q50 | 96.32 | 4,493,455.00 |
| lt_q77 | 44.19 | 6,940,840.00 |
| gt_q77 | 104.57 | 2,059,118.00 |
| lt_q90 | 50.53 | 8,091,577.00 |
| gt_q90 | 49.31 | 881,562.00 |
| lt_q99 | 104.55 | 8,911,728.00 |
| gt_q99 | 21.68 | 88,244.00 |
| is_null | 27.88 | 1,000,000.00 |
| is_not_null | 98.68 | 9,000,000.00 |

### Workload 63: int64 / hotspot_extreme

0_to_30000 / ascending / NULL 50.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hottest | 1.45 | 15,275.00 |
| eq_hot | 7.41 | 15,094.71 |
| eq_cold | 3.52 | 17.00 |
| eq_miss | 0.13 | 0.00 |
| ne_hit | 120.23 | 4,984,905.29 |
| lt_q01 | 20.07 | 46,827.00 |
| gt_q01 | 147.46 | 4,938,137.00 |
| lt_q11 | 22.66 | 552,965.00 |
| gt_q11 | 146.23 | 4,447,007.00 |
| lt_q33 | 67.70 | 1,649,997.00 |
| gt_q33 | 159.23 | 3,349,983.00 |
| lt_q50 | 19.04 | 2,503,661.00 |
| gt_q50 | 143.49 | 2,496,321.00 |
| lt_q77 | 70.19 | 3,856,494.00 |
| gt_q77 | 192.15 | 1,143,493.00 |
| lt_q90 | 70.92 | 4,495,298.00 |
| gt_q90 | 125.99 | 489,839.00 |
| lt_q99 | 142.04 | 4,950,962.00 |
| gt_q99 | 32.63 | 49,021.00 |
| is_null | 70.11 | 5,000,000.00 |
| is_not_null | 122.33 | 5,000,000.00 |

### Workload 64: int64 / hotspot_extreme

0_to_30000 / shuffled / NULL 0.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hottest | 9.57 | 30,457.00 |
| eq_hot | 8.23 | 30,065.14 |
| eq_cold | 2.46 | 37.71 |
| eq_miss | 0.11 | 0.00 |
| ne_hit | 67.22 | 9,969,934.86 |
| lt_q01 | 595.66 | 93,823.00 |
| gt_q01 | 669.09 | 9,876,245.00 |
| lt_q11 | 183.24 | 1,104,892.00 |
| gt_q11 | 248.61 | 8,895,066.00 |
| lt_q33 | 331.84 | 3,300,015.00 |
| gt_q33 | 511.50 | 6,699,941.00 |
| lt_q50 | 29.79 | 5,008,041.00 |
| gt_q50 | 114.18 | 4,991,928.00 |
| lt_q77 | 240.51 | 7,712,946.00 |
| gt_q77 | 311.59 | 2,287,026.00 |
| lt_q90 | 385.17 | 8,991,374.00 |
| gt_q90 | 372.87 | 978,825.00 |
| lt_q99 | 458.02 | 9,901,757.00 |
| gt_q99 | 674.61 | 98,201.00 |
| is_null | 0.07 | 0.00 |
| is_not_null | 6.04 | 10,000,000.00 |

### Workload 65: int64 / hotspot_extreme

0_to_30000 / shuffled / NULL 10.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hottest | 9.04 | 27,406.00 |
| eq_hot | 9.27 | 27,084.57 |
| eq_cold | 2.30 | 28.71 |
| eq_miss | 0.11 | 0.00 |
| ne_hit | 145.08 | 8,972,915.43 |
| lt_q01 | 566.94 | 84,304.00 |
| gt_q01 | 696.68 | 8,888,705.00 |
| lt_q11 | 174.69 | 994,720.00 |
| gt_q11 | 284.30 | 8,005,255.00 |
| lt_q33 | 380.96 | 2,969,994.00 |
| gt_q33 | 514.74 | 6,029,977.00 |
| lt_q50 | 31.90 | 4,506,514.00 |
| gt_q50 | 156.92 | 4,493,455.00 |
| lt_q77 | 232.98 | 6,940,840.00 |
| gt_q77 | 338.96 | 2,059,118.00 |
| lt_q90 | 359.98 | 8,091,577.00 |
| gt_q90 | 399.70 | 881,562.00 |
| lt_q99 | 501.99 | 8,911,728.00 |
| gt_q99 | 673.16 | 88,244.00 |
| is_null | 29.22 | 1,000,000.00 |
| is_not_null | 128.34 | 9,000,000.00 |

### Workload 66: int64 / hotspot_extreme

0_to_30000 / shuffled / NULL 50.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hottest | 7.95 | 15,275.00 |
| eq_hot | 6.88 | 15,094.71 |
| eq_cold | 1.18 | 17.00 |
| eq_miss | 0.10 | 0.00 |
| ne_hit | 124.59 | 4,984,905.29 |
| lt_q01 | 326.95 | 46,827.00 |
| gt_q01 | 385.53 | 4,938,137.00 |
| lt_q11 | 1,428.08 | 552,965.00 |
| gt_q11 | 2,430.51 | 4,447,007.00 |
| lt_q33 | 231.01 | 1,649,997.00 |
| gt_q33 | 360.25 | 3,349,983.00 |
| lt_q50 | 29.50 | 2,503,661.00 |
| gt_q50 | 140.05 | 2,496,321.00 |
| lt_q77 | 164.84 | 3,856,494.00 |
| gt_q77 | 258.13 | 1,143,493.00 |
| lt_q90 | 234.63 | 4,495,298.00 |
| gt_q90 | 1,770.94 | 489,839.00 |
| lt_q99 | 262.76 | 4,950,962.00 |
| gt_q99 | 369.02 | 49,021.00 |
| is_null | 29.19 | 5,000,000.00 |
| is_not_null | 92.93 | 5,000,000.00 |

### Workload 67: int64 / hotspot_extreme

0_to_type_max / ascending / NULL 0.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hottest | 2.95 | 30,457.00 |
| eq_hot | 1.15 | 30,065.14 |
| eq_cold | 1.03 | 1.00 |
| eq_miss | 0.12 | 0.00 |
| ne_hit | 8.33 | 9,969,934.86 |
| lt_q01 | 117.62 | 97,650.00 |
| gt_q01 | 55.88 | 9,872,418.00 |
| lt_q11 | 23.03 | 1,113,919.00 |
| gt_q11 | 30.79 | 8,886,080.00 |
| lt_q33 | 18.42 | 3,300,000.00 |
| gt_q33 | 325.78 | 6,699,999.00 |
| lt_q50 | 4.95 | 4,988,041.00 |
| gt_q50 | 7.78 | 4,982,000.00 |
| lt_q77 | 336.12 | 7,700,000.00 |
| gt_q77 | 350.45 | 2,299,999.00 |
| lt_q90 | 27.76 | 9,013,077.00 |
| gt_q90 | 33.88 | 986,922.00 |
| lt_q99 | 311.56 | 9,900,000.00 |
| gt_q99 | 292.14 | 99,999.00 |
| is_null | 0.07 | 0.00 |
| is_not_null | 6.95 | 10,000,000.00 |

### Workload 68: int64 / hotspot_extreme

0_to_type_max / ascending / NULL 10.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hottest | 1.09 | 27,406.00 |
| eq_hot | 1.09 | 27,084.57 |
| eq_cold | 0.74 | 1.00 |
| eq_miss | 0.11 | 0.00 |
| ne_hit | 101.13 | 8,972,915.43 |
| lt_q01 | 91.86 | 87,962.00 |
| gt_q01 | 108.12 | 8,885,047.00 |
| lt_q11 | 19.21 | 1,003,186.00 |
| gt_q11 | 116.37 | 7,996,813.00 |
| lt_q33 | 24.48 | 2,970,226.00 |
| gt_q33 | 107.03 | 6,029,773.00 |
| lt_q50 | 17.67 | 4,488,887.00 |
| gt_q50 | 87.05 | 4,484,148.00 |
| lt_q77 | 318.35 | 6,930,000.00 |
| gt_q77 | 386.09 | 2,069,999.00 |
| lt_q90 | 56.64 | 8,111,072.00 |
| gt_q90 | 145.93 | 888,927.00 |
| lt_q99 | 384.12 | 8,910,000.00 |
| gt_q99 | 281.02 | 89,999.00 |
| is_null | 28.00 | 1,000,000.00 |
| is_not_null | 100.95 | 9,000,000.00 |

### Workload 69: int64 / hotspot_extreme

0_to_type_max / ascending / NULL 50.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hottest | 1.16 | 15,275.00 |
| eq_hot | 1.03 | 15,094.71 |
| eq_cold | 0.69 | 1.00 |
| eq_miss | 0.11 | 0.00 |
| ne_hit | 94.38 | 4,984,905.29 |
| lt_q01 | 53.04 | 48,794.00 |
| gt_q01 | 99.94 | 4,936,170.00 |
| lt_q11 | 16.10 | 542,793.00 |
| gt_q11 | 101.59 | 4,442,208.00 |
| lt_q33 | 29.11 | 1,650,618.00 |
| gt_q33 | 104.20 | 3,349,381.00 |
| lt_q50 | 16.25 | 2,494,083.00 |
| gt_q50 | 80.57 | 2,490,804.00 |
| lt_q77 | 307.77 | 3,850,000.00 |
| gt_q77 | 409.70 | 1,149,999.00 |
| lt_q90 | 59.70 | 4,506,372.00 |
| gt_q90 | 123.58 | 493,627.00 |
| lt_q99 | 287.60 | 4,950,000.00 |
| gt_q99 | 188.44 | 49,999.00 |
| is_null | 28.58 | 5,000,000.00 |
| is_not_null | 92.24 | 5,000,000.00 |

### Workload 70: int64 / hotspot_extreme

0_to_type_max / shuffled / NULL 0.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hottest | 20.52 | 30,457.00 |
| eq_hot | 9.69 | 30,065.14 |
| eq_cold | 1.64 | 1.00 |
| eq_miss | 0.12 | 0.00 |
| ne_hit | 79.60 | 9,969,934.86 |
| lt_q01 | 1,023.73 | 97,650.00 |
| gt_q01 | 761.43 | 9,872,418.00 |
| lt_q11 | 202.08 | 1,113,919.00 |
| gt_q11 | 277.90 | 8,886,080.00 |
| lt_q33 | 270.96 | 3,300,000.00 |
| gt_q33 | 958.53 | 6,699,999.00 |
| lt_q50 | 80.14 | 4,988,041.00 |
| gt_q50 | 117.11 | 4,982,000.00 |
| lt_q77 | 900.76 | 7,700,000.00 |
| gt_q77 | 945.47 | 2,299,999.00 |
| lt_q90 | 343.43 | 9,013,077.00 |
| gt_q90 | 405.55 | 986,922.00 |
| lt_q99 | 1,333.90 | 9,900,000.00 |
| gt_q99 | 1,501.37 | 99,999.00 |
| is_null | 0.08 | 0.00 |
| is_not_null | 6.37 | 10,000,000.00 |

### Workload 71: int64 / hotspot_extreme

0_to_type_max / shuffled / NULL 10.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hottest | 10.03 | 27,406.00 |
| eq_hot | 8.53 | 27,084.57 |
| eq_cold | 0.82 | 1.00 |
| eq_miss | 0.12 | 0.00 |
| ne_hit | 155.58 | 8,972,915.43 |
| lt_q01 | 723.98 | 87,962.00 |
| gt_q01 | 745.49 | 8,885,047.00 |
| lt_q11 | 193.62 | 1,003,186.00 |
| gt_q11 | 359.54 | 7,996,813.00 |
| lt_q33 | 224.69 | 2,970,226.00 |
| gt_q33 | 335.09 | 6,029,773.00 |
| lt_q50 | 71.01 | 4,488,887.00 |
| gt_q50 | 146.61 | 4,484,148.00 |
| lt_q77 | 729.90 | 6,930,000.00 |
| gt_q77 | 858.81 | 2,069,999.00 |
| lt_q90 | 300.05 | 8,111,072.00 |
| gt_q90 | 425.36 | 888,927.00 |
| lt_q99 | 1,274.67 | 8,910,000.00 |
| gt_q99 | 1,039.26 | 89,999.00 |
| is_null | 30.58 | 1,000,000.00 |
| is_not_null | 110.73 | 9,000,000.00 |

### Workload 72: int64 / hotspot_extreme

0_to_type_max / shuffled / NULL 50.00%

| Case | Mean query time (µs) | Matches per query |
| --- | --- | --- |
| eq_hottest | 9.63 | 15,275.00 |
| eq_hot | 7.92 | 15,094.71 |
| eq_cold | 0.75 | 1.00 |
| eq_miss | 0.13 | 0.00 |
| ne_hit | 144.89 | 4,984,905.29 |
| lt_q01 | 481.70 | 48,794.00 |
| gt_q01 | 461.54 | 4,936,170.00 |
| lt_q11 | 1,668.09 | 542,793.00 |
| gt_q11 | 2,771.05 | 4,442,208.00 |
| lt_q33 | 180.70 | 1,650,618.00 |
| gt_q33 | 300.08 | 3,349,381.00 |
| lt_q50 | 58.78 | 2,494,083.00 |
| gt_q50 | 145.26 | 2,490,804.00 |
| lt_q77 | 789.78 | 3,850,000.00 |
| gt_q77 | 773.55 | 1,149,999.00 |
| lt_q90 | 241.30 | 4,506,372.00 |
| gt_q90 | 2,129.83 | 493,627.00 |
| lt_q99 | 903.47 | 4,950,000.00 |
| gt_q99 | 689.31 | 49,999.00 |
| is_null | 35.41 | 5,000,000.00 |
| is_not_null | 110.23 | 5,000,000.00 |
