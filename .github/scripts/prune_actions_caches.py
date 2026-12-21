"""Targeted GitHub Actions compiler cache pruner for ``refs/heads/main``.

Keeps only the newest cache entry per known compiler-cache platform prefix on
``refs/heads/main`` so nightly warmups never accumulate multi-generation
archives or trigger blind LRU eviction of Arrow/pip caches.

Never touches PR caches, ``arrow-*`` caches, or ``pip-*`` / ``setup-python-*``
caches.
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
from datetime import datetime
from pathlib import Path
from typing import Any

# Full platform-scoped compiler cache prefixes. Order does not matter because
# matching always picks the longest matching prefix.
WAVE1_PREFIXES: tuple[str, ...] = (
    "sccache-v1-windows-2022-x64-",
    "sccache-v1-windows-2025-vs2026-x64-",
    "sccache-v1-windows-11-vs2026-arm-arm64-",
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
    "wave2": WAVE2_PREFIXES,
    "wave3": WAVE3_PREFIXES,
    "all": ALL_COMPILER_PREFIXES,
}

_API_BASE = "https://api.github.com"
_API_VERSION = "2022-11-28"
_HTTP_NOT_FOUND = 404
_MAIN_REF = "refs/heads/main"
_PER_PAGE = 100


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
        return datetime.fromisoformat(f"{base}{frac_norm}{tz_norm}")
    if value.endswith("Z"):
        value = f"{value[:-1]}+00:00"
    return datetime.fromisoformat(value)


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
        key = str(entry.get("key", ""))
        prefix = match_prefix(key, prefixes)
        if prefix is not None:
            grouped[prefix].append(entry)

    to_delete: list[dict[str, Any]] = []
    for prefix in sorted(grouped):
        entries = sorted(
            grouped[prefix],
            key=lambda e: (
                _parse_iso_timestamp(str(e["created_at"])),
                int(e["id"]),
            ),
            reverse=True,
        )
        to_delete.extend(entries[keep:])
    return to_delete


def classify_cache_category(entry: dict[str, Any]) -> str:
    """Classify a cache entry into a summary bucket."""
    ref = str(entry.get("ref", ""))
    key = str(entry.get("key", ""))
    if ref != "refs/heads/main":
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
    return f"{num_bytes / (1024 * 1024):.1f} MiB"


def format_summary_markdown(
    *,
    group: str,
    dry_run: bool,
    deleted: list[dict[str, Any]],
    remaining: list[dict[str, Any]],
) -> str:
    """Render a compact Markdown step summary of pruning and remaining usage."""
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
        "",
        "| Category | Entries | Size |",
        "|---|---:|---:|",
    ]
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


def main(argv: list[str] | None = None) -> int:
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
        "--current-ref",
        default=os.environ.get("GITHUB_REF", ""),
        help="Execution git ref (defaults to GITHUB_REF); non-main forces --dry-run",
    )
    parser.add_argument(
        "--keep",
        type=int,
        default=1,
        help="Number of newest entries to keep per platform prefix (default: 1)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Report caches that would be deleted without deleting them",
    )
    parser.add_argument(
        "--summary",
        action="store_true",
        help="Write cache usage summary to GITHUB_STEP_SUMMARY",
    )
    args = parser.parse_args(argv)

    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN", "")
    if not args.repo or not token:
        _emit("ERROR: --repo (or GITHUB_REPOSITORY) and GITHUB_TOKEN are required")
        return 1

    dry_run, dry_run_reason = resolve_dry_run(
        dry_run=args.dry_run,
        current_ref=args.current_ref,
        target_ref=args.ref,
    )
    if dry_run_reason:
        _emit(f"Forcing --dry-run ({dry_run_reason}).")

    prefixes = PREFIX_GROUPS[args.group]
    caches = list_all_caches(args.repo, token)
    to_delete = select_caches_to_delete(
        caches,
        prefixes,
        ref=args.ref,
        keep=args.keep,
    )

    _emit(
        f"Scanned {len(caches)} active caches in {args.repo}; "
        f"selected {len(to_delete)} superseded entries for group '{args.group}' "
        f"on {args.ref} (dry_run={dry_run})."
    )

    deleted: list[dict[str, Any]] = []
    for entry in to_delete:
        cache_id = int(entry["id"])
        key = str(entry["key"])
        size_str = format_mib(int(entry.get("size_in_bytes", 0)))
        if dry_run:
            _emit(f"  [dry-run] would delete id={cache_id} ({size_str}): {key}")
            deleted.append(entry)
            continue
        removed = delete_cache_by_id(args.repo, cache_id, token)
        if removed:
            _emit(f"  deleted id={cache_id} ({size_str}): {key}")
            deleted.append(entry)
        else:
            _emit(f"  skipped id={cache_id} (already gone): {key}")

    deleted_ids = {int(e["id"]) for e in deleted} if not dry_run else set()
    remaining = [c for c in caches if int(c["id"]) not in deleted_ids]

    if args.summary:
        summary_md = format_summary_markdown(
            group=args.group,
            dry_run=dry_run,
            deleted=deleted,
            remaining=remaining,
        )
        _emit(summary_md)
        summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
        if summary_path:
            with Path(summary_path).open("a", encoding="utf-8") as fh:
                fh.write(summary_md)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
