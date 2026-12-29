#!/usr/bin/env python3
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

"""Run SQL engine benchmarks and generate JSON + Markdown reports."""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path

from report import render_ab_report, render_single_report

ROOT = Path(__file__).resolve().parents[2]
BINARY_NAME = "sqlengine_bench" + (".exe" if sys.platform == "win32" else "")


def utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def emit(message: str) -> None:
    sys.stdout.write(message + "\n")
    sys.stdout.flush()


def emit_err(message: str) -> None:
    sys.stderr.write(message + "\n")
    sys.stderr.flush()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_revision(repo: Path) -> str:
    try:
        out = subprocess.check_output(
            ["git", "-C", str(repo), "rev-parse", "--short=9", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        dirty = subprocess.call(
            ["git", "-C", str(repo), "diff", "--quiet"],
            stderr=subprocess.DEVNULL,
        )
        return f"{out}-dirty" if dirty else out
    except Exception:
        return "unknown"


def resolve_binary(explicit: Path | None, bin_dir: Path) -> Path:
    if explicit is not None:
        candidate = explicit.expanduser().resolve()
        if not candidate.is_file():
            raise RuntimeError(f"Benchmark binary not found: {candidate}")
        return candidate
    candidate = bin_dir.expanduser().resolve() / BINARY_NAME
    if not candidate.is_file():
        raise RuntimeError(
            f"Missing benchmark binary: {candidate}. Build with:\n"
            f"  cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_BENCHMARKS=ON\n"
            f"  cmake --build build --parallel --target sqlengine_bench"
        )
    return candidate


def run_bench_once(
    binary: Path,
    mode: str,
    report_path: Path,
    log_path: Path,
    args: argparse.Namespace,
    rebuild: bool,
) -> dict:
    cmd = [
        str(binary),
        f"--mode={mode}",
        f"--preset={args.preset}",
        f"--suite={args.suite}",
        f"--data_dir={args.data_dir}",
        f"--report={report_path}",
        f"--warmup={args.warmup}",
        f"--iterations={args.iterations}",
        f"--concurrent_threads={args.concurrent_threads}",
        f"--concurrent_duration_sec={args.concurrent_duration}",
        f"--query_threads={args.query_threads}",
    ]
    if args.filter:
        cmd.append(f"--filter={args.filter}")
    if rebuild:
        cmd.append("--rebuild=true")

    log_path.parent.mkdir(parents=True, exist_ok=True)
    emit(f"[RUN] {' '.join(cmd)}")
    with log_path.open("w", encoding="utf-8") as log_file:
        proc = subprocess.run(
            cmd, stdout=log_file, stderr=subprocess.STDOUT, check=False
        )
    if proc.returncode != 0:
        tail = log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-20:]
        raise RuntimeError(
            f"Benchmark failed (exit={proc.returncode}); see {log_path}\n"
            + "\n".join(tail)
        )
    if not report_path.is_file():
        raise RuntimeError(f"Benchmark exited 0 but wrote no report: {report_path}")
    return json.loads(report_path.read_text(encoding="utf-8"))


def check_ab_parity(
    baseline_by_mode: dict[str, dict], candidate_by_mode: dict[str, dict]
) -> list[str]:
    problems = []
    for mode, cand_rep in candidate_by_mode.items():
        if mode not in baseline_by_mode:
            continue
        base_map = {c["name"]: c for c in baseline_by_mode[mode]["cases"]}
        for cc in cand_rep["cases"]:
            bc = base_map.get(cc["name"])
            if not bc:
                problems.append(f"[{mode}] missing baseline case: {cc['name']}")
                continue
            if not bc["ok"] or not cc["ok"]:
                problems.append(f"[{mode}] failed case: {cc['name']}")
            elif bc["rows"] != cc["rows"]:
                problems.append(
                    f"[{mode}] row mismatch on {cc['name']}: "
                    f"baseline={bc['rows']} candidate={cc['rows']}"
                )
    return problems


def parse_args() -> argparse.Namespace:
    default_data = Path(tempfile.gettempdir()) / "zvec-sqlengine-bench"
    default_out = Path(tempfile.gettempdir()) / "zvec-sqlengine-bench-reports"
    parser = argparse.ArgumentParser(
        description="Run SQL engine benchmarks and write JSON + Markdown reports."
    )
    parser.add_argument(
        "--bin-dir",
        type=Path,
        default=ROOT / "build" / "bin",
        help="Directory containing sqlengine_bench (default: build/bin)",
    )
    parser.add_argument(
        "--bin",
        type=Path,
        default=None,
        help="Explicit path to sqlengine_bench executable (overrides --bin-dir)",
    )
    parser.add_argument(
        "--baseline-bin",
        type=Path,
        default=None,
        help="Baseline sqlengine_bench executable for side-by-side A/B run",
    )
    parser.add_argument(
        "--candidate-bin",
        type=Path,
        default=None,
        help="Candidate sqlengine_bench executable for side-by-side A/B run",
    )
    parser.add_argument(
        "--baseline-label",
        default="baseline",
        help="Label/revision shown for baseline in A/B report",
    )
    parser.add_argument(
        "--candidate-label",
        default="candidate",
        help="Label/revision shown for candidate in A/B report",
    )
    parser.add_argument(
        "--compare",
        nargs=2,
        type=Path,
        metavar=("BASELINE_JSON", "CANDIDATE_JSON"),
        default=None,
        help="Compare two previously generated JSON reports without running binaries",
    )
    parser.add_argument(
        "--mode",
        choices=("engine", "db", "both"),
        default="both",
        help="Execution mode: engine, db, or both on the same dataset (default: both)",
    )
    parser.add_argument(
        "--preset",
        choices=("default", "large"),
        default="default",
        help="Dataset scale preset (default: default)",
    )
    parser.add_argument(
        "--suite",
        default="all",
        help="Comma-separated suites: all|single|ranked|scalar|parquet|deletion",
    )
    parser.add_argument(
        "--filter",
        default="",
        help="Comma-separated case substring or glob filter (e.g. 'hnsw_inv_*')",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=default_data,
        help=f"Directory to cache persisted datasets (default: {default_data})",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=default_out,
        help=f"Root directory for timestamped run reports (default: {default_out})",
    )
    parser.add_argument("--warmup", type=int, default=2, help="Warm-up iterations")
    parser.add_argument(
        "--iterations",
        type=int,
        default=0,
        help="Measured iterations per case (0 uses preset defaults)",
    )
    parser.add_argument(
        "--concurrent-threads",
        type=int,
        default=0,
        help="Concurrent QPS threads for designated cases (0 disables)",
    )
    parser.add_argument(
        "--concurrent-duration",
        type=float,
        default=2.0,
        help="Concurrent QPS run duration in seconds (default: 2.0)",
    )
    parser.add_argument(
        "--query-threads",
        type=int,
        default=0,
        help="Override zvec query_thread_count (0 uses default)",
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Force rebuilding persisted datasets before running",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List matching benchmark cases and exit",
    )
    return parser.parse_args()


def report_parity_problems(header: str, problems: list[str]) -> int:
    if not problems:
        return 0
    emit_err(header)
    for problem in problems:
        emit_err(f"  - {problem}")
    return 1


def run_compare(args: argparse.Namespace, run_id: str, run_dir: Path) -> int:
    base_json = json.loads(args.compare[0].read_text(encoding="utf-8"))
    cand_json = json.loads(args.compare[1].read_text(encoding="utf-8"))
    base_mode = base_json.get("mode", "db")
    cand_mode = cand_json.get("mode", "db")
    if base_mode != cand_mode:
        raise RuntimeError(
            f"Cannot compare reports with different modes: {base_mode} vs {cand_mode}"
        )
    run_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "run_id": run_id,
        "started_at": utc_now(),
        "baseline_label": args.baseline_label,
        "candidate_label": args.candidate_label,
    }
    md = render_ab_report(meta, {base_mode: base_json}, {cand_mode: cand_json})
    report_md = run_dir / "report.md"
    report_md.write_text(md, encoding="utf-8")
    emit(f"Report written to: {report_md}")
    problems = check_ab_parity({base_mode: base_json}, {cand_mode: cand_json})
    return report_parity_problems("WARNING: parity issues detected:", problems)


def run_ab(
    args: argparse.Namespace,
    modes: tuple[str, ...],
    run_id: str,
    run_dir: Path,
) -> int:
    if args.baseline_bin is None or args.candidate_bin is None:
        raise RuntimeError(
            "Both --baseline-bin and --candidate-bin must be provided for A/B runs"
        )
    base_bin = resolve_binary(args.baseline_bin, args.bin_dir)
    cand_bin = resolve_binary(args.candidate_bin, args.bin_dir)

    meta = {
        "run_id": run_id,
        "started_at": utc_now(),
        "baseline_label": args.baseline_label,
        "candidate_label": args.candidate_label,
        "baseline_sha256": sha256_file(base_bin),
        "candidate_sha256": sha256_file(cand_bin),
    }
    baseline_reports: dict[str, dict] = {}
    candidate_reports: dict[str, dict] = {}
    first_run = True
    for mode in modes:
        baseline_reports[mode] = run_bench_once(
            base_bin,
            mode,
            run_dir / f"baseline_{mode}.json",
            run_dir / f"baseline_{mode}.log",
            args,
            rebuild=(args.rebuild and first_run),
        )
        first_run = False
        candidate_reports[mode] = run_bench_once(
            cand_bin,
            mode,
            run_dir / f"candidate_{mode}.json",
            run_dir / f"candidate_{mode}.log",
            args,
            rebuild=False,
        )

    summary = {
        "meta": meta,
        "baseline": baseline_reports,
        "candidate": candidate_reports,
    }
    (run_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    md = render_ab_report(meta, baseline_reports, candidate_reports)
    report_md = run_dir / "report.md"
    report_md.write_text(md, encoding="utf-8")
    emit(f"\nReport written to: {report_md}")
    problems = check_ab_parity(baseline_reports, candidate_reports)
    return report_parity_problems("ERROR: A/B result verification failed:", problems)


def run_single(
    args: argparse.Namespace,
    modes: tuple[str, ...],
    run_id: str,
    run_dir: Path,
) -> int:
    binary = resolve_binary(args.bin, args.bin_dir)
    meta = {
        "run_id": run_id,
        "started_at": utc_now(),
        "revision": git_revision(ROOT),
        "binary_sha256": sha256_file(binary),
    }
    reports: dict[str, dict] = {}
    first_run = True
    for mode in modes:
        reports[mode] = run_bench_once(
            binary,
            mode,
            run_dir / f"{mode}.json",
            run_dir / f"{mode}.log",
            args,
            rebuild=(args.rebuild and first_run),
        )
        first_run = False

    summary = {"meta": meta, "reports": reports}
    (run_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    md = render_single_report(meta, reports)
    report_md = run_dir / "report.md"
    report_md.write_text(md, encoding="utf-8")
    emit(f"\nReport written to: {report_md}")
    if "engine" in reports and "db" in reports:
        problems = check_ab_parity({"mode": reports["engine"]}, {"mode": reports["db"]})
        return report_parity_problems(
            "ERROR: engine vs db parity check failed:", problems
        )
    return 0


def main() -> int:
    args = parse_args()
    run_id = (
        datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        + "-"
        + uuid.uuid4().hex[:6]
    )
    run_dir = args.output_dir.expanduser().resolve() / run_id

    if args.compare is not None:
        return run_compare(args, run_id, run_dir)

    if args.list:
        binary = resolve_binary(args.bin or args.candidate_bin, args.bin_dir)
        cmd = [str(binary), "--list=true", f"--suite={args.suite}"]
        if args.filter:
            cmd.append(f"--filter={args.filter}")
        return subprocess.call(cmd)

    modes = ("engine", "db") if args.mode == "both" else (args.mode,)
    run_dir.mkdir(parents=True, exist_ok=True)
    if args.baseline_bin is not None or args.candidate_bin is not None:
        return run_ab(args, modes, run_id, run_dir)
    return run_single(args, modes, run_id, run_dir)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except RuntimeError as exc:
        emit_err(f"error: {exc}")
        raise SystemExit(1) from exc
