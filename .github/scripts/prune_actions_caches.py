"""Targeted GitHub Actions cache pruner and wave space planner for ``main``.

Keeps only the newest cache entry per known compiler-cache platform prefix on
``refs/heads/main`` so nightly warmups never accumulate multi-generation
archives or trigger blind LRU eviction of Arrow/pip caches.

After pruning, optionally checks remaining repository cache capacity against
the next warmup wave's worst-case upload budget (compiler cap + Arrow + pip
headroom) so tight-space runs automatically split Wave 1 into per-platform
batches or defer waves/jobs instead of exceeding GitHub's 10 GiB quota.

Only prunes superseded Arrow releases with ``--group all --prune-stale-arrow``.
Never deletes PR caches or ``pip-*`` / ``setup-python-*`` caches.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
from collections import defaultdict
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, NamedTuple

# Full platform-scoped compiler cache prefixes. Order does not matter because
# matching always picks the longest matching prefix.
WAVE1_WINDOWS_2025_PREFIXES: tuple[str, ...] = ("sccache-v1-windows-2025-vs2026-x64-",)
WAVE1_WINDOWS_ARM_PREFIXES: tuple[str, ...] = (
    "sccache-v1-windows-11-vs2026-arm-arm64-",
)
WAVE1_WINDOWS_2022_PREFIXES: tuple[str, ...] = ("sccache-v1-windows-2022-x64-",)

WAVE1_PREFIXES: tuple[str, ...] = (
    WAVE1_WINDOWS_2022_PREFIXES
    + WAVE1_WINDOWS_2025_PREFIXES
    + WAVE1_WINDOWS_ARM_PREFIXES
)

WAVE2_PREFIXES: tuple[str, ...] = (
    "ccache-android-x86_64-",
    "ccache-android-arm64-v8a-",
    "ccache-linux-x64-ubuntu-24.04-gcc-",
    "ccache-linux-arm64-ubuntu-24.04-arm-gcc-",
    "ccache-linux-x64-clang-ubuntu-24.04-clang-",
)

WAVE3_PREFIXES: tuple[str, ...] = (
    "ccache-macos-arm64-macos-15-gcc-",
    "ccache-macos-arm64-macos-26-gcc-",
    "ccache-macos-x64-macos-15-intel-gcc-",
    "ccache-ios-SIMULATORARM64-",
    "musllinux-x64-gcc-",
    "musllinux-arm64-gcc-",
)

SCHEDULED_EXTRA_PREFIXES: tuple[str, ...] = (
    "ccache-wheel-macos-15-intel-",
    "ccache-cmake-subproject-linux-x64-",
    "ccache-linux-riscv64-Linux-gcc-",
)

ALL_COMPILER_PREFIXES: tuple[str, ...] = (
    WAVE1_PREFIXES + WAVE2_PREFIXES + WAVE3_PREFIXES + SCHEDULED_EXTRA_PREFIXES
)

PREFIX_GROUPS: dict[str, tuple[str, ...]] = {
    "wave1": WAVE1_PREFIXES,
    "wave1-windows-2025": WAVE1_WINDOWS_2025_PREFIXES,
    "wave1-windows-arm": WAVE1_WINDOWS_ARM_PREFIXES,
    "wave1-windows-2022": WAVE1_WINDOWS_2022_PREFIXES,
    "wave2": WAVE2_PREFIXES,
    "wave3": WAVE3_PREFIXES,
    "all": ALL_COMPILER_PREFIXES,
}

_API_BASE = "https://api.github.com"
_API_VERSION = "2022-11-28"
_EPOCH_UTC = datetime(1970, 1, 1, tzinfo=timezone.utc)
_HTTP_NOT_FOUND = 404
_MAIN_REF = "refs/heads/main"
_ARROW_PREFIX_RE = re.compile(r"^(arrow-v\d+-.+?-Release-)")
_MIB = 1024 * 1024
_PER_PAGE = 100
REPO_CACHE_QUOTA_BYTES = 10 * 1024 * _MIB  # GitHub Actions 10 GiB repo limit


class JobBudget(NamedTuple):
    """Worst-case upload budget (compiler cap + Arrow + pip headroom) for a job."""

    job_id: str
    budget_mib: int
    prefixes: tuple[str, ...] = ()


class WavePlan(NamedTuple):
    """Space-checked execution plan for the next warmup wave or split batch."""

    target: str
    mode: str
    allowed_jobs: tuple[str, ...]
    deferred_jobs: tuple[str, ...]
    used_bytes: int
    free_bytes: int
    planned_upload_bytes: int
    quota_bytes: int


# Per-job worst-case upload budgets (MiB), including Arrow and pip headroom:
# - Windows (each): 650M sccache + 50M Arrow + 55M pip = 755 MiB (3x = 2,265 MiB)
# - Android (2 ABIs): 550M + 450M ccache + 2x 80M Arrow = 1,160 MiB
# - Linux x64 / arm64 / clang: compiler cap + 15M Arrow + 25-50M pip
# - macOS (each): compiler cap + 15M Arrow + 65M pip
# - iOS: 450M ccache + 25M (device + simulator Arrow)
# - musllinux (2 arches): 2x 300M ccache + 30M Arrow
WAVE1_PARALLEL_JOB = JobBudget("warmup-windows", 2265)
WAVE1_SPLIT_JOBS: tuple[JobBudget, ...] = (
    # Ordered largest legacy archive first so split mode reclaims space fastest.
    JobBudget("warmup-windows-2025", 755),
    JobBudget("warmup-windows-arm", 755),
    JobBudget("warmup-windows-2022", 755),
)
WAVE1_SINGLE_JOB_TARGETS: dict[str, JobBudget] = {
    "wave1-windows-arm": WAVE1_SPLIT_JOBS[1],
    "wave1-windows-2022": WAVE1_SPLIT_JOBS[2],
}
WAVE2_JOBS: tuple[JobBudget, ...] = (
    JobBudget(
        "warmup-android",
        1160,
        ("ccache-android-x86_64-", "ccache-android-arm64-v8a-"),
    ),
    JobBudget("warmup-linux-x64", 490, ("ccache-linux-x64-ubuntu-24.04-gcc-",)),
    JobBudget(
        "warmup-linux-arm64",
        415,
        ("ccache-linux-arm64-ubuntu-24.04-arm-gcc-",),
    ),
    JobBudget(
        "warmup-linux-x64-clang",
        390,
        ("ccache-linux-x64-clang-ubuntu-24.04-clang-",),
    ),
)
WAVE3_JOBS: tuple[JobBudget, ...] = (
    JobBudget("warmup-macos-arm64", 430, ("ccache-macos-arm64-macos-15-gcc-",)),
    JobBudget("warmup-macos-26-arm64", 430, ("ccache-macos-arm64-macos-26-gcc-",)),
    JobBudget("warmup-macos-x64", 330, ("ccache-macos-x64-macos-15-intel-gcc-",)),
    JobBudget("warmup-ios", 475, ("ccache-ios-SIMULATORARM64-",)),
    JobBudget(
        "warmup-musllinux",
        630,
        ("musllinux-x64-gcc-", "musllinux-arm64-gcc-"),
    ),
)
PLAN_TARGETS: tuple[str, ...] = (
    "wave1",
    "wave1-windows-arm",
    "wave1-windows-2022",
    "wave2",
    "wave3",
)


_ISO_TIMESTAMP_RE = re.compile(
    r"^(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2})(?:\.(\d+))?(Z|[+-]\d{2}:\d{2})?$"
)


def _emit(message: str) -> None:
    sys.stdout.write(f"{message}\n")
    sys.stdout.flush()


def _parse_iso_timestamp(value: str) -> datetime:
    match = _ISO_TIMESTAMP_RE.match(value.strip())
    if match:
        base, frac, tz = match.groups()
        frac_norm = f".{frac[:6].ljust(6, '0')}" if frac else ""
        tz_norm = "+00:00" if tz == "Z" else (tz or "")
        parsed = datetime.fromisoformat(f"{base}{frac_norm}{tz_norm}")
    else:
        if value.endswith("Z"):
            value = f"{value[:-1]}+00:00"
        parsed = datetime.fromisoformat(value)
    return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=timezone.utc)


def match_prefix(key: str, prefixes: tuple[str, ...]) -> str | None:
    """Return the longest prefix in ``prefixes`` matching ``key``, or None."""
    matched: str | None = None
    for prefix in prefixes:
        if key.startswith(prefix) and (matched is None or len(prefix) > len(matched)):
            matched = prefix
    return matched


def resolve_dry_run(
    *,
    dry_run: bool,
    current_ref: str,
    target_ref: str = _MAIN_REF,
) -> tuple[bool, str | None]:
    """Enforce dry-run unless both execution and target refs are ``refs/heads/main``."""
    if dry_run:
        return True, None
    if target_ref != _MAIN_REF:
        return True, f"target ref '{target_ref}' is not '{_MAIN_REF}'"
    if current_ref != _MAIN_REF:
        ref_label = current_ref or "<unset>"
        return True, f"current ref '{ref_label}' is not '{_MAIN_REF}'"
    return False, None


def select_caches_to_delete(
    caches: list[dict[str, Any]],
    prefixes: tuple[str, ...],
    *,
    ref: str = _MAIN_REF,
    keep: int = 1,
) -> list[dict[str, Any]]:
    """Select superseded compiler caches to delete on ``ref``.

    Entries not on ``ref`` or not matching any prefix in ``prefixes`` are
    ignored. Duplicate cache IDs (which can appear across paginated API
    responses) are deduplicated before selection so the newest cache is never
    deleted alongside itself. Within each prefix group, the ``keep`` newest
    entries (by ``created_at``, tie-broken by numeric ``id``) are preserved.
    """
    return _select_superseded_caches(
        caches, lambda key: match_prefix(key, prefixes), ref=ref, keep=keep
    )


def select_stale_arrow_caches(
    caches: list[dict[str, Any]],
    *,
    ref: str = _MAIN_REF,
    keep: int = 1,
) -> list[dict[str, Any]]:
    """Keep the most recently used Arrow revisions per release prefix on main.

    A rollback can restore an older revision without changing its creation time.
    """
    if ref != _MAIN_REF:
        return []

    def arrow_prefix(key: str) -> str | None:
        match = _ARROW_PREFIX_RE.match(key)
        return match[1] if match else None

    return _select_superseded_caches(
        caches, arrow_prefix, ref=ref, keep=keep, prefer_last_access=True
    )


def _select_superseded_caches(
    caches: list[dict[str, Any]],
    prefix_for_key: Callable[[str], str | None],
    *,
    ref: str,
    keep: int,
    prefer_last_access: bool = False,
) -> list[dict[str, Any]]:
    if keep < 1:
        msg = f"keep must be >= 1, got {keep}"
        raise ValueError(msg)

    seen_ids: set[int] = set()
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for entry in caches:
        if entry.get("ref") != ref:
            continue
        cache_id = int(entry["id"])
        if cache_id in seen_ids:
            continue
        seen_ids.add(cache_id)
        prefix = prefix_for_key(str(entry.get("key", "")))
        if prefix is not None:
            grouped[prefix].append(entry)

    def recency(entry: dict[str, Any]) -> tuple[datetime, datetime, int]:
        created = _parse_iso_timestamp(str(entry["created_at"]))
        accessed = entry.get("last_accessed_at") if prefer_last_access else None
        primary = _parse_iso_timestamp(str(accessed)) if accessed else created
        return primary, created, int(entry["id"])

    to_delete: list[dict[str, Any]] = []
    for prefix in sorted(grouped):
        entries = sorted(grouped[prefix], key=recency, reverse=True)
        to_delete.extend(entries[keep:])
    return to_delete


def _newest_prefix_timestamps(
    caches: list[dict[str, Any]],
    *,
    ref: str = _MAIN_REF,
) -> dict[str, datetime]:
    newest: dict[str, datetime] = {}
    for entry in caches:
        if entry.get("ref") != ref:
            continue
        prefix = match_prefix(str(entry.get("key", "")), ALL_COMPILER_PREFIXES)
        if prefix is None or not entry.get("created_at"):
            continue
        ts = _parse_iso_timestamp(str(entry["created_at"]))
        prev = newest.get(prefix)
        if prev is None or ts > prev:
            newest[prefix] = ts
    return newest


def _order_jobs_by_staleness(
    jobs: tuple[JobBudget, ...],
    caches: list[dict[str, Any]],
) -> list[JobBudget]:
    """Order jobs with missing or oldest existing ``main`` caches first.

    Prevents fixed-order greedy allocation from repeatedly deferring the same
    tail jobs across retries when free capacity stays in a narrow band.
    """
    newest_by_prefix = _newest_prefix_timestamps(caches)

    def _sort_key(item: tuple[int, JobBudget]) -> tuple[int, datetime, int]:
        idx, job = item
        if not job.prefixes:
            return (1, _EPOCH_UTC, idx)
        timestamps = [newest_by_prefix.get(prefix) for prefix in job.prefixes]
        if any(ts is None for ts in timestamps):
            return (0, _EPOCH_UTC, idx)
        oldest_prefix_ts = min(ts for ts in timestamps if ts is not None)
        return (1, oldest_prefix_ts, idx)

    return [job for _, job in sorted(enumerate(jobs), key=_sort_key)]


def _plan_greedy_wave(
    target: str,
    jobs: tuple[JobBudget, ...],
    *,
    caches: list[dict[str, Any]],
    used_bytes: int,
    free_bytes: int,
    quota_bytes: int,
) -> WavePlan:
    allowed: list[str] = []
    deferred: list[str] = []
    planned = 0
    for job in _order_jobs_by_staleness(jobs, caches):
        job_bytes = job.budget_mib * _MIB
        if planned + job_bytes <= free_bytes:
            allowed.append(job.job_id)
            planned += job_bytes
        else:
            deferred.append(job.job_id)

    if not deferred:
        mode = "parallel"
    elif allowed:
        mode = "partial"
    else:
        mode = "defer"

    return WavePlan(
        target=target,
        mode=mode,
        allowed_jobs=tuple(allowed),
        deferred_jobs=tuple(deferred),
        used_bytes=used_bytes,
        free_bytes=free_bytes,
        planned_upload_bytes=planned,
        quota_bytes=quota_bytes,
    )


def plan_next_wave(
    target: str,
    caches: list[dict[str, Any]],
    *,
    quota_bytes: int = REPO_CACHE_QUOTA_BYTES,
) -> WavePlan:
    """Plan the next warmup wave or split batch against remaining repo capacity."""
    used_bytes = sum(int(entry.get("size_in_bytes", 0)) for entry in caches)
    free_bytes = max(0, quota_bytes - used_bytes)

    if target == "wave1":
        parallel_bytes = WAVE1_PARALLEL_JOB.budget_mib * _MIB
        if free_bytes >= parallel_bytes:
            return WavePlan(
                target=target,
                mode="parallel",
                allowed_jobs=(WAVE1_PARALLEL_JOB.job_id,),
                deferred_jobs=(),
                used_bytes=used_bytes,
                free_bytes=free_bytes,
                planned_upload_bytes=parallel_bytes,
                quota_bytes=quota_bytes,
            )
        first_split = WAVE1_SPLIT_JOBS[0]
        first_bytes = first_split.budget_mib * _MIB
        if free_bytes >= first_bytes:
            return WavePlan(
                target=target,
                mode="split",
                allowed_jobs=(first_split.job_id,),
                deferred_jobs=(),
                used_bytes=used_bytes,
                free_bytes=free_bytes,
                planned_upload_bytes=first_bytes,
                quota_bytes=quota_bytes,
            )
        return WavePlan(
            target=target,
            mode="defer",
            allowed_jobs=(),
            deferred_jobs=tuple(job.job_id for job in WAVE1_SPLIT_JOBS),
            used_bytes=used_bytes,
            free_bytes=free_bytes,
            planned_upload_bytes=0,
            quota_bytes=quota_bytes,
        )

    if target in WAVE1_SINGLE_JOB_TARGETS:
        job = WAVE1_SINGLE_JOB_TARGETS[target]
        job_bytes = job.budget_mib * _MIB
        if free_bytes >= job_bytes:
            return WavePlan(
                target=target,
                mode="allow",
                allowed_jobs=(job.job_id,),
                deferred_jobs=(),
                used_bytes=used_bytes,
                free_bytes=free_bytes,
                planned_upload_bytes=job_bytes,
                quota_bytes=quota_bytes,
            )
        return WavePlan(
            target=target,
            mode="defer",
            allowed_jobs=(),
            deferred_jobs=(job.job_id,),
            used_bytes=used_bytes,
            free_bytes=free_bytes,
            planned_upload_bytes=0,
            quota_bytes=quota_bytes,
        )

    wave_jobs = {"wave2": WAVE2_JOBS, "wave3": WAVE3_JOBS}.get(target)
    if wave_jobs is None:
        msg = f"unsupported plan target: {target}"
        raise ValueError(msg)
    return _plan_greedy_wave(
        target,
        wave_jobs,
        caches=caches,
        used_bytes=used_bytes,
        free_bytes=free_bytes,
        quota_bytes=quota_bytes,
    )


def parse_deferred_jobs(raw: str) -> list[str]:
    """Split, trim, and deduplicate comma-separated deferred job IDs."""
    seen: set[str] = set()
    result: list[str] = []
    for item in raw.split(","):
        name = item.strip()
        if name and name not in seen:
            seen.add(name)
            result.append(name)
    return result


def classify_cache_category(entry: dict[str, Any]) -> str:
    """Classify a cache entry into a summary bucket."""
    ref = str(entry.get("ref", ""))
    key = str(entry.get("key", ""))
    if ref != _MAIN_REF:
        return "pr_or_other_ref"
    if match_prefix(key, ALL_COMPILER_PREFIXES) is not None:
        return "main_compiler"
    if key.startswith("arrow-"):
        return "main_arrow"
    if key.startswith(("pip-", "setup-python-")):
        return "main_pip"
    return "main_other"


def format_mib(num_bytes: int) -> str:
    """Format a byte count in MiB with one decimal place."""
    return f"{num_bytes / _MIB:.1f} MiB"


def format_summary_markdown(
    *,
    group: str,
    dry_run: bool,
    deleted: list[dict[str, Any]],
    remaining: list[dict[str, Any]],
    wave_plan: WavePlan | None = None,
    deferred_jobs: list[str] | None = None,
) -> str:
    """Render a compact Markdown step summary of pruning, budget, and usage."""
    mode = "dry-run" if dry_run else "applied"
    deleted_bytes = sum(int(e.get("size_in_bytes", 0)) for e in deleted)
    total_bytes = sum(int(e.get("size_in_bytes", 0)) for e in remaining)

    buckets: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for entry in remaining:
        cat = classify_cache_category(entry)
        buckets[cat][0] += 1
        buckets[cat][1] += int(entry.get("size_in_bytes", 0))

    lines = [
        f"### Cache Prune Summary (`{group}`, {mode})",
        "",
        f"- Pruned: **{len(deleted)}** entries ({format_mib(deleted_bytes)})",
        (
            f"- Remaining total: **{len(remaining)}** entries, "
            f"**{total_bytes / (1024**3):.2f} GiB** ({format_mib(total_bytes)})"
        ),
    ]
    if wave_plan is not None:
        allowed_str = (
            ", ".join(f"`{j}`" for j in wave_plan.allowed_jobs)
            if wave_plan.allowed_jobs
            else "none"
        )
        lines.append(
            f"- Available space under {wave_plan.quota_bytes / (1024**3):.0f} GiB "
            f"quota: **{format_mib(wave_plan.free_bytes)}** -> next wave "
            f"`{wave_plan.target}` mode **`{wave_plan.mode}`** "
            f"(budget {format_mib(wave_plan.planned_upload_bytes)}; "
            f"allowed: {allowed_str})"
        )
        if wave_plan.deferred_jobs:
            deferred_str = ", ".join(f"`{j}`" for j in wave_plan.deferred_jobs)
            lines.append(f"- Deferred in `{wave_plan.target}`: {deferred_str}")
    if deferred_jobs:
        all_deferred = ", ".join(f"`{j}`" for j in deferred_jobs)
        lines.append(f"- Deferred across run (will retry next run): {all_deferred}")

    lines.extend(
        [
            "",
            "| Category | Entries | Size |",
            "|---|---:|---:|",
        ]
    )
    labels = (
        ("main_compiler", "`main` compiler caches"),
        ("main_arrow", "`main` Arrow caches"),
        ("main_pip", "`main` pip caches"),
        ("main_other", "`main` other caches"),
        ("pr_or_other_ref", "PR / other ref caches"),
    )
    for key, label in labels:
        count, size = buckets.get(key, [0, 0])
        if count > 0 or key in ("main_compiler", "main_arrow", "main_pip"):
            lines.append(f"| {label} | {count} | {format_mib(size)} |")
    return "\n".join(lines) + "\n"


def _github_request(
    method: str,
    url: str,
    token: str,
) -> dict[str, Any] | None:
    req = urllib.request.Request(
        url,
        method=method,
        headers={
            "Accept": "application/vnd.github+json",
            "Authorization": f"Bearer {token}",
            "X-GitHub-Api-Version": _API_VERSION,
        },
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        body = resp.read().decode("utf-8")
        return json.loads(body) if body else None


def list_all_caches(repo: str, token: str) -> list[dict[str, Any]]:
    """List all active GitHub Actions caches for ``repo``, deduplicated by ID."""
    all_caches: list[dict[str, Any]] = []
    seen_ids: set[int] = set()
    page = 1
    while True:
        query = urllib.parse.urlencode(
            {
                "per_page": _PER_PAGE,
                "page": page,
                "sort": "created_at",
                "direction": "desc",
            }
        )
        url = f"{_API_BASE}/repos/{repo}/actions/caches?{query}"
        payload = _github_request("GET", url, token) or {}
        batch = list(payload.get("actions_caches", []))
        for entry in batch:
            cache_id = int(entry["id"])
            if cache_id in seen_ids:
                continue
            seen_ids.add(cache_id)
            all_caches.append(entry)
        if len(batch) < _PER_PAGE:
            break
        page += 1
    return all_caches


def delete_cache_by_id(repo: str, cache_id: int, token: str) -> bool:
    """Delete a cache entry by numeric ID. Returns False if already gone (404)."""
    url = f"{_API_BASE}/repos/{repo}/actions/caches/{cache_id}"
    try:
        _github_request("DELETE", url, token)
    except urllib.error.HTTPError as exc:
        if exc.code == _HTTP_NOT_FOUND:
            return False
        raise
    return True


def _execute_pruning(
    repo: str,
    token: str,
    to_delete: list[dict[str, Any]],
    *,
    dry_run: bool,
) -> tuple[list[dict[str, Any]], set[int]]:
    deleted: list[dict[str, Any]] = []
    removed_ids: set[int] = set()
    for entry in to_delete:
        cache_id = int(entry["id"])
        key = str(entry["key"])
        size_str = format_mib(int(entry.get("size_in_bytes", 0)))
        # Include projected removals so dry-run plans and summaries agree.
        removed_ids.add(cache_id)
        if dry_run:
            _emit(f"  [dry-run] would delete id={cache_id} ({size_str}): {key}")
            deleted.append(entry)
            continue
        removed = delete_cache_by_id(repo, cache_id, token)
        if removed:
            _emit(f"  deleted id={cache_id} ({size_str}): {key}")
            deleted.append(entry)
        else:
            _emit(f"  skipped id={cache_id} (already gone): {key}")
    return deleted, removed_ids


def _write_plan_outputs(plan: WavePlan) -> None:
    output_path = os.environ.get("GITHUB_OUTPUT")
    if not output_path:
        return
    allowed_wrapped = f",{','.join(plan.allowed_jobs)}," if plan.allowed_jobs else ""
    deferred_csv = ",".join(plan.deferred_jobs)
    with Path(output_path).open("a", encoding="utf-8") as fh:
        fh.write(f"wave_mode={plan.mode}\n")
        fh.write(f"allowed_jobs={allowed_wrapped}\n")
        fh.write(f"deferred_jobs={deferred_csv}\n")
        fh.write(f"used_mib={plan.used_bytes / _MIB:.1f}\n")
        fh.write(f"free_mib={plan.free_bytes / _MIB:.1f}\n")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repo",
        default=os.environ.get("GITHUB_REPOSITORY", ""),
        help="GitHub repository in owner/name form",
    )
    parser.add_argument(
        "--group",
        choices=sorted(PREFIX_GROUPS),
        required=True,
        help="Prefix group to prune",
    )
    parser.add_argument(
        "--ref",
        default=_MAIN_REF,
        help=f"Git ref to prune (default: {_MAIN_REF})",
    )
    parser.add_argument(
        "--keep",
        type=int,
        default=1,
        help="Number of entries to keep per platform prefix (default: 1)",
    )
    parser.add_argument(
        "--prune-stale-arrow",
        action="store_true",
        help="Also prune superseded Arrow release caches on main (requires --group all)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Report caches that would be deleted without deleting them",
    )
    parser.add_argument(
        "--plan-next-wave",
        choices=PLAN_TARGETS,
        default=None,
        help="Evaluate remaining quota against the next warmup wave and emit outputs",
    )
    parser.add_argument(
        "--deferred-jobs",
        default="",
        help="Comma-separated job IDs deferred by earlier stages (fail live run to retry)",
    )
    parser.add_argument(
        "--summary",
        action="store_true",
        help="Write cache usage summary to GITHUB_STEP_SUMMARY",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.prune_stale_arrow and args.group != "all":
        _emit("ERROR: --prune-stale-arrow requires --group all")
        return 1

    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN", "")
    if not args.repo or not token:
        _emit("ERROR: --repo (or GITHUB_REPOSITORY) and GITHUB_TOKEN are required")
        return 1

    dry_run, dry_run_reason = resolve_dry_run(
        dry_run=args.dry_run,
        current_ref=os.environ.get("GITHUB_REF", ""),
        target_ref=args.ref,
    )
    if dry_run_reason:
        _emit(f"Forcing --dry-run ({dry_run_reason}).")

    caches = list_all_caches(args.repo, token)
    to_delete = select_caches_to_delete(
        caches,
        PREFIX_GROUPS[args.group],
        ref=args.ref,
        keep=args.keep,
    )
    if args.prune_stale_arrow:
        to_delete.extend(
            select_stale_arrow_caches(caches, ref=args.ref, keep=args.keep)
        )

    _emit(
        f"Scanned {len(caches)} active caches in {args.repo}; "
        f"selected {len(to_delete)} superseded entries for group '{args.group}' "
        f"on {args.ref} (dry_run={dry_run})."
    )

    deleted, removed_ids = _execute_pruning(
        args.repo,
        token,
        to_delete,
        dry_run=dry_run,
    )
    remaining = [c for c in caches if int(c["id"]) not in removed_ids]

    wave_plan: WavePlan | None = None
    if args.plan_next_wave:
        # Feature-branch dry runs preview the same split/defer decisions as main.
        wave_plan = plan_next_wave(args.plan_next_wave, remaining)
        _emit(
            f"Wave plan for '{wave_plan.target}': mode={wave_plan.mode}, "
            f"used={format_mib(wave_plan.used_bytes)}, "
            f"free={format_mib(wave_plan.free_bytes)}, "
            f"budget={format_mib(wave_plan.planned_upload_bytes)}, "
            f"allowed={list(wave_plan.allowed_jobs)}, "
            f"deferred={list(wave_plan.deferred_jobs)}."
        )
        _write_plan_outputs(wave_plan)

    deferred_jobs = parse_deferred_jobs(args.deferred_jobs)
    if args.summary:
        summary_md = format_summary_markdown(
            group=args.group,
            dry_run=dry_run,
            deleted=deleted,
            remaining=remaining,
            wave_plan=wave_plan,
            deferred_jobs=deferred_jobs,
        )
        _emit(summary_md)
        summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
        if summary_path:
            with Path(summary_path).open("a", encoding="utf-8") as fh:
                fh.write(summary_md)

    if deferred_jobs:
        joined = ", ".join(deferred_jobs)
        if dry_run:
            _emit(
                f"NOTE: [dry-run] deferred warmup job(s) would trigger next-run "
                f"retry on main: {joined}"
            )
            return 0
        _emit(
            f"ERROR: deferred warmup job(s) due to tight cache quota; failing run "
            f"so next scheduled warmup retries: {joined}"
        )
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
