# Copyright 2025-present the zvec project
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Markdown report rendering for SQL engine benchmarks."""

from __future__ import annotations

from typing import Any


def _fmt_lat(us: float | None) -> str:
    if us is None:
        return "N/A"
    if us >= 1000.0:
        return f"{us / 1000.0:.2f} ms"
    return f"{us:.1f} us"


def _fmt_qps(qps: float | None) -> str:
    if qps is None:
        return "N/A"
    if qps >= 1000.0:
        return f"{qps:,.0f}"
    return f"{qps:,.1f}"


def _fmt_ratio(numerator: float, denominator: float) -> str:
    if denominator <= 0.0:
        return "N/A"
    return f"{numerator / denominator:.2f}x"


def _table(headers: list[str], rows: list[list[Any]]) -> str:
    lines = []
    for row in (headers, ["---"] * len(headers), *rows):
        cells = [str(cell).replace("|", r"\|").replace("\n", " ") for cell in row]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _render_environment(env: dict[str, Any]) -> list[str]:
    return [
        "## Environment",
        "",
        _table(
            [
                "Platform",
                "Arch",
                "Compiler",
                "HW threads",
                "Query threads",
                "BF ratio",
                "FTS BF ratio",
            ],
            [
                [
                    env.get("platform", "N/A"),
                    env.get("architecture", "N/A"),
                    env.get("compiler", "N/A"),
                    env.get("hardware_threads", "N/A"),
                    env.get("query_thread_count", "N/A"),
                    env.get("bf_ratio", "N/A"),
                    env.get("fts_bf_ratio", "N/A"),
                ]
            ],
        ),
        "",
    ]


def _render_datasets(datasets: dict[str, Any]) -> list[str]:
    if not datasets:
        return []
    rows = []
    for name, info in datasets.items():
        rows.append(
            [
                f"`{name}`",
                info.get("storage", "N/A"),
                info.get("segments", "N/A"),
                f"{info.get('physical_docs', 0):,}",
                f"{info.get('live_docs', 0):,}",
            ]
        )
    return [
        "## Datasets",
        "",
        _table(
            ["Dataset", "Storage", "Segments", "Physical docs", "Live docs"],
            rows,
        ),
        "",
    ]


def render_single_report(
    meta: dict[str, Any], reports_by_mode: dict[str, dict[str, Any]]
) -> str:
    """Render single-revision report (single mode or engine vs db side-by-side)."""
    first = next(iter(reports_by_mode.values()))
    lines = [
        "# SQL engine benchmark report",
        "",
        f"- Run: `{meta.get('run_id', 'N/A')}`",
        f"- Started: {meta.get('started_at', 'N/A')}",
        f"- Revision: `{meta.get('revision', 'unknown')}`",
        f"- Preset: `{first.get('preset', 'default')}`",
        f"- Suite: `{first.get('suite_filter', 'all')}`"
        + (f" (filter: `{first['case_filter']}`)" if first.get("case_filter") else ""),
        f"- Modes: {', '.join(f'`{m}`' for m in reports_by_mode)}",
        "",
    ]
    lines.extend(_render_environment(first.get("environment", {})))
    lines.extend(_render_datasets(first.get("datasets", {})))

    if "engine" in reports_by_mode and "db" in reports_by_mode:
        eng_cases = {c["name"]: c for c in reports_by_mode["engine"]["cases"]}
        db_cases = {c["name"]: c for c in reports_by_mode["db"]["cases"]}
        mismatches = 0
        failures = 0
        rows = []
        for c in reports_by_mode["db"]["cases"]:
            name = c["name"]
            ec = eng_cases.get(name)
            dc = db_cases.get(name)
            ok = bool(ec and dc and ec["ok"] and dc["ok"])
            parity = bool(ok and ec["rows"] == dc["rows"])
            if not ok:
                failures += 1
            if ok and not parity:
                mismatches += 1
            check = (
                "OK"
                if parity
                else ("ERR" if not ok else f"DIFF({ec['rows']}/{dc['rows']})")
            )
            rows.append(
                [
                    f"`{name}`",
                    c["suite"],
                    c["op"],
                    dc["rows"] if dc else "N/A",
                    _fmt_lat(ec["p50_us"]) if ec else "N/A",
                    _fmt_lat(ec["p99_us"]) if ec else "N/A",
                    _fmt_lat(dc["p50_us"]) if dc else "N/A",
                    _fmt_lat(dc["p99_us"]) if dc else "N/A",
                    _fmt_qps(dc["qps"]) if dc else "N/A",
                    _fmt_lat(dc["cpu_us"]) if dc else "N/A",
                    check,
                ]
            )
        lines.extend(
            [
                "## Results (`engine` vs `db`)",
                "",
                f"Cases: {len(rows)}, failures: {failures}, row-count mismatches: {mismatches}",
                "",
                _table(
                    [
                        "Case",
                        "Suite",
                        "Op",
                        "Rows",
                        "Engine P50",
                        "Engine P99",
                        "DB P50",
                        "DB P99",
                        "DB QPS",
                        "DB CPU/op",
                        "Check",
                    ],
                    rows,
                ),
                "",
            ]
        )
    else:
        mode, report = next(iter(reports_by_mode.items()))
        failures = sum(1 for c in report["cases"] if not c["ok"])
        rows = []
        for c in report["cases"]:
            rows.append(
                [
                    f"`{c['name']}`",
                    c["suite"],
                    c["op"],
                    c["rows"],
                    _fmt_lat(c["p50_us"]),
                    _fmt_lat(c["p99_us"]),
                    _fmt_lat(c["mean_us"]),
                    _fmt_lat(c["cpu_us"]),
                    _fmt_qps(c["qps"]),
                    "OK" if c["ok"] else f"ERR: {c.get('error', '')}",
                ]
            )
        lines.extend(
            [
                f"## Results (`{mode}`)",
                "",
                f"Cases: {len(rows)}, failures: {failures}",
                "",
                _table(
                    [
                        "Case",
                        "Suite",
                        "Op",
                        "Rows",
                        "P50",
                        "P99",
                        "Mean",
                        "CPU/op",
                        "QPS",
                        "Check",
                    ],
                    rows,
                ),
                "",
            ]
        )

    # Render concurrent QPS summary if present in any mode.
    conc_rows = []
    for mode, report in reports_by_mode.items():
        for c in report["cases"]:
            if "concurrent" in c:
                cc = c["concurrent"]
                conc_rows.append(
                    [
                        f"`{c['name']}`",
                        f"`{mode}`",
                        cc["threads"],
                        c["rows"],
                        _fmt_qps(cc["qps"]),
                        _fmt_lat(cc["p50_us"]),
                        _fmt_lat(cc["p99_us"]),
                        _fmt_lat(cc["cpu_per_op_us"]),
                        cc["ops"],
                    ]
                )
    if conc_rows:
        lines.extend(
            [
                "## Concurrent throughput",
                "",
                _table(
                    [
                        "Case",
                        "Mode",
                        "Threads",
                        "Rows",
                        "QPS",
                        "P50",
                        "P99",
                        "CPU/op",
                        "Ops",
                    ],
                    conc_rows,
                ),
                "",
            ]
        )
    return "\n".join(lines)


def render_ab_report(
    meta: dict[str, Any],
    baseline_by_mode: dict[str, dict[str, Any]],
    candidate_by_mode: dict[str, dict[str, Any]],
) -> str:
    """Render side-by-side A/B comparison across baseline and candidate runs."""
    base_label = meta.get("baseline_label", "baseline")
    cand_label = meta.get("candidate_label", "candidate")
    first = next(iter(candidate_by_mode.values()))

    lines = [
        "# SQL engine A/B benchmark report",
        "",
        f"- Run: `{meta.get('run_id', 'N/A')}`",
        f"- Started: {meta.get('started_at', 'N/A')}",
        f"- Baseline: `{base_label}`"
        + (
            f" (sha256: `{meta['baseline_sha256'][:12]}`)"
            if meta.get("baseline_sha256")
            else ""
        ),
        f"- Candidate: `{cand_label}`"
        + (
            f" (sha256: `{meta['candidate_sha256'][:12]}`)"
            if meta.get("candidate_sha256")
            else ""
        ),
        f"- Preset: `{first.get('preset', 'default')}`",
        f"- Suite: `{first.get('suite_filter', 'all')}`"
        + (f" (filter: `{first['case_filter']}`)" if first.get("case_filter") else ""),
        "",
    ]
    lines.extend(_render_environment(first.get("environment", {})))
    lines.extend(_render_datasets(first.get("datasets", {})))

    for mode in candidate_by_mode:
        if mode not in baseline_by_mode:
            continue
        base_cases = {c["name"]: c for c in baseline_by_mode[mode]["cases"]}
        cand_cases = candidate_by_mode[mode]["cases"]
        mismatches = 0
        failures = 0
        rows = []
        conc_rows = []
        for cc in cand_cases:
            name = cc["name"]
            bc = base_cases.get(name)
            ok = bool(bc and bc["ok"] and cc["ok"])
            parity = bool(ok and bc["rows"] == cc["rows"])
            if not ok:
                failures += 1
            if ok and not parity:
                mismatches += 1
            check = (
                "OK"
                if parity
                else ("ERR" if not ok else f"DIFF({bc['rows']}/{cc['rows']})")
            )
            rows.append(
                [
                    f"`{name}`",
                    cc["suite"],
                    cc["op"],
                    cc["rows"],
                    _fmt_lat(bc["p50_us"]) if bc else "N/A",
                    _fmt_lat(cc["p50_us"]),
                    _fmt_ratio(bc["p50_us"], cc["p50_us"]) if bc else "N/A",
                    _fmt_lat(bc["p99_us"]) if bc else "N/A",
                    _fmt_lat(cc["p99_us"]),
                    f"{_fmt_qps(bc['qps'])} -> {_fmt_qps(cc['qps'])}" if bc else "N/A",
                    f"{_fmt_lat(bc['cpu_us'])} -> {_fmt_lat(cc['cpu_us'])}"
                    if bc
                    else "N/A",
                    check,
                ]
            )
            if bc and "concurrent" in bc and "concurrent" in cc:
                bq = bc["concurrent"]
                cq = cc["concurrent"]
                conc_rows.append(
                    [
                        f"`{name}`",
                        cq["threads"],
                        cc["rows"],
                        _fmt_qps(bq["qps"]),
                        _fmt_qps(cq["qps"]),
                        _fmt_ratio(cq["qps"], bq["qps"]),
                        f"{_fmt_lat(bq['p50_us'])} -> {_fmt_lat(cq['p50_us'])}",
                        f"{_fmt_lat(bq['cpu_per_op_us'])} -> {_fmt_lat(cq['cpu_per_op_us'])}",
                    ]
                )
        lines.extend(
            [
                f"## Mode `{mode}` ({base_label} vs {cand_label})",
                "",
                f"Cases: {len(rows)}, failures: {failures}, row-count mismatches: {mismatches}",
                "",
                _table(
                    [
                        "Case",
                        "Suite",
                        "Op",
                        "Rows",
                        "Base P50",
                        "Cand P50",
                        "Speedup",
                        "Base P99",
                        "Cand P99",
                        "QPS (Base -> Cand)",
                        "CPU/op (Base -> Cand)",
                        "Check",
                    ],
                    rows,
                ),
                "",
            ]
        )
        if conc_rows:
            lines.extend(
                [
                    f"### Mode `{mode}` concurrent throughput",
                    "",
                    _table(
                        [
                            "Case",
                            "Threads",
                            "Rows",
                            "Base QPS",
                            "Cand QPS",
                            "QPS Ratio",
                            "P50 (Base -> Cand)",
                            "CPU/op (Base -> Cand)",
                        ],
                        conc_rows,
                    ),
                    "",
                ]
            )
    return "\n".join(lines)
