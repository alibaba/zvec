"""Unit tests for the targeted GitHub Actions cache pruner."""

from __future__ import annotations

import unittest

from prune_actions_caches import (
    ALL_COMPILER_PREFIXES,
    WAVE1_PREFIXES,
    WAVE2_PREFIXES,
    WAVE3_PREFIXES,
    classify_cache_category,
    format_summary_markdown,
    match_prefix,
    select_caches_to_delete,
)


def _entry(
    cache_id: int,
    key: str,
    created_at: str,
    *,
    ref: str = "refs/heads/main",
    size_in_bytes: int = 100 * 1024 * 1024,
) -> dict[str, object]:
    return {
        "id": cache_id,
        "key": key,
        "ref": ref,
        "created_at": created_at,
        "size_in_bytes": size_in_bytes,
    }


class PruneActionsCachesTest(unittest.TestCase):
    def test_keeps_newest_and_prunes_older_per_prefix(self) -> None:
        caches = [
            _entry(1, "sccache-v1-windows-2022-x64-aaa", "2026-12-19T19:30:00Z"),
            _entry(2, "sccache-v1-windows-2022-x64-bbb", "2026-12-20T19:30:00.5Z"),
            _entry(3, "sccache-v1-windows-2022-x64-ccc", "2026-12-20T19:30:00.12345Z"),
            _entry(
                4, "sccache-v1-windows-2022-x64-ddd", "2026-12-20T19:30:00.1234567Z"
            ),
            _entry(
                5,
                "sccache-v1-windows-2025-vs2026-x64-eee",
                "2026-12-20T19:35:00Z",
            ),
        ]
        deleted = select_caches_to_delete(caches, WAVE1_PREFIXES)
        deleted_ids = [int(e["id"]) for e in deleted]
        # 19:30:00.5Z (id=2) is newer than .1234567Z (id=4), .12345Z (id=3),
        # and :00Z (id=1). windows-2025 only has one entry and is preserved.
        assert deleted_ids == [4, 3, 1]

    def test_never_touches_arrow_pip_or_pr_caches(self) -> None:
        caches = [
            _entry(10, "arrow-v2-windows-2022-x64-old", "2026-12-10T00:00:00Z"),
            _entry(11, "arrow-v2-windows-2022-x64-new", "2026-12-20T00:00:00Z"),
            _entry(12, "pip-v1-Linux-X64-py3.10-old", "2026-12-10T00:00:00Z"),
            _entry(13, "pip-v1-Linux-X64-py3.10-new", "2026-12-20T00:00:00Z"),
            _entry(14, "setup-python-Linux-x64-old", "2026-12-10T00:00:00Z"),
            _entry(15, "setup-python-Linux-x64-new", "2026-12-20T00:00:00Z"),
            _entry(
                16,
                "ccache-linux-x64-ubuntu-24.04-gcc-2026-12-19T00:00:00Z",
                "2026-12-19T00:00:00Z",
                ref="refs/pull/1015/merge",
            ),
            _entry(
                17,
                "ccache-linux-x64-ubuntu-24.04-gcc-2026-12-20T00:00:00Z",
                "2026-12-20T00:00:00Z",
                ref="refs/pull/1015/merge",
            ),
        ]
        deleted = select_caches_to_delete(caches, ALL_COMPILER_PREFIXES)
        assert deleted == []

    def test_wave_scoping_ignores_other_wave_prefixes(self) -> None:
        caches = [
            _entry(1, "sccache-v1-windows-2022-x64-a", "2026-12-19T00:00:00Z"),
            _entry(2, "sccache-v1-windows-2022-x64-b", "2026-12-20T00:00:00Z"),
            _entry(3, "ccache-linux-x64-ubuntu-24.04-gcc-a", "2026-12-19T00:00:00Z"),
            _entry(4, "ccache-linux-x64-ubuntu-24.04-gcc-b", "2026-12-20T00:00:00Z"),
            _entry(5, "ccache-ios-SIMULATORARM64-a", "2026-12-19T00:00:00Z"),
            _entry(6, "ccache-ios-SIMULATORARM64-b", "2026-12-20T00:00:00Z"),
        ]
        assert [
            int(e["id"]) for e in select_caches_to_delete(caches, WAVE1_PREFIXES)
        ] == [1]
        assert [
            int(e["id"]) for e in select_caches_to_delete(caches, WAVE2_PREFIXES)
        ] == [3]
        assert [
            int(e["id"]) for e in select_caches_to_delete(caches, WAVE3_PREFIXES)
        ] == [5]

    def test_longest_prefix_match(self) -> None:
        prefixes = ("ccache-wheel-macos-15-", "ccache-wheel-macos-15-intel-")
        assert (
            match_prefix("ccache-wheel-macos-15-intel-2026-12-20T00:00:00Z", prefixes)
            == "ccache-wheel-macos-15-intel-"
        )

    def test_summary_and_classification(self) -> None:
        remaining = [
            _entry(1, "ccache-linux-x64-ubuntu-24.04-gcc-2026", "2026-12-20T00:00:00Z"),
            _entry(2, "arrow-v2-linux-x64-abc", "2026-12-20T00:00:00Z"),
            _entry(3, "pip-v1-Linux-X64-py3.10-abc", "2026-12-20T00:00:00Z"),
            _entry(
                4,
                "arrow-v2-linux-x64-pr",
                "2026-12-20T00:00:00Z",
                ref="refs/pull/42/merge",
            ),
        ]
        assert classify_cache_category(remaining[0]) == "main_compiler"
        assert classify_cache_category(remaining[1]) == "main_arrow"
        assert classify_cache_category(remaining[2]) == "main_pip"
        assert classify_cache_category(remaining[3]) == "pr_or_other_ref"

        summary = format_summary_markdown(
            group="all",
            dry_run=True,
            deleted=[remaining[0]],
            remaining=remaining,
        )
        assert "Cache Prune Summary (`all`, dry-run)" in summary
        assert "`main` compiler caches" in summary
        assert "`main` Arrow caches" in summary


if __name__ == "__main__":
    unittest.main()
