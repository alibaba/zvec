"""Unit tests for the targeted GitHub Actions cache pruner."""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import call, patch

from prune_actions_caches import (
    ALL_COMPILER_PREFIXES,
    REPO_CACHE_QUOTA_BYTES,
    WAVE1_PREFIXES,
    WAVE1_WINDOWS_2022_PREFIXES,
    WAVE1_WINDOWS_2025_PREFIXES,
    WAVE1_WINDOWS_ARM_PREFIXES,
    WAVE2_JOBS,
    WAVE2_PREFIXES,
    WAVE3_JOBS,
    WAVE3_PREFIXES,
    classify_cache_category,
    format_summary_markdown,
    main,
    match_prefix,
    parse_deferred_jobs,
    plan_next_wave,
    resolve_dry_run,
    select_caches_to_delete,
    select_stale_arrow_caches,
)

_MIB = 1024 * 1024
_WORKFLOWS_DIR = Path(__file__).resolve().parent.parent / "workflows"


def _mib(amount: float) -> int:
    return round(amount * _MIB)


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

    def test_stale_arrow_revisions_are_grouped_by_full_release_prefix(self) -> None:
        linux = "arrow-v2-linux-x64-ubuntu-24.04-gcc-13-sdknone-Release-"
        windows = "arrow-v12-windows-2022-x64-vs17.0-msvc14-crt_static-Release-"
        old = "2026-12-18T00:00:00Z"
        new = "2026-12-20T00:00:00Z"
        caches = [
            _entry(1, linux + "patch1-sha1", old),
            _entry(2, linux + "patch1-sha2", new),
            _entry(3, linux + "patch2-sha2", new),
            _entry(4, windows + "patch1-sha1", new),
            _entry(5, windows + "patch1-sha2", old),
            _entry(6, linux.replace("gcc-13", "gcc-14") + "patch1-sha1", old),
            _entry(7, linux.replace("v2", "v3") + "patch1-sha1", old),
        ]
        # Pagination may repeat both retained and superseded entries.
        caches.extend([dict(caches[2]), dict(caches[4])])
        assert select_caches_to_delete(caches, ALL_COMPILER_PREFIXES) == []
        deleted = select_stale_arrow_caches(caches)
        assert sorted(e["id"] for e in deleted) == [1, 2, 5]
        assert select_stale_arrow_caches(caches, keep=2) == [caches[0]]

    def test_arrow_pruning_rejects_zero_keep(self) -> None:
        try:
            select_stale_arrow_caches([], keep=0)
        except ValueError:
            return
        self.fail("Arrow pruning must keep at least one revision")

    def test_rollback_prefers_last_access_only_for_arrow(self) -> None:
        old = "2026-12-18T00:00:00Z"
        new = "2026-12-19T00:00:00Z"
        rollback = "2026-12-20T00:00:00Z"
        arrow = "arrow-v2-linux-x64-Release-"
        compiler = "ccache-linux-x64-ubuntu-24.04-gcc-"
        caches = [
            _entry(1, arrow + "a", old),
            _entry(2, arrow + "b", new),
            _entry(3, compiler + "a", old),
            _entry(4, compiler + "b", new),
        ]
        for entry in caches:
            entry["last_accessed_at"] = rollback if entry["created_at"] == old else new
        assert select_stale_arrow_caches(caches) == [caches[1]]
        assert select_caches_to_delete(caches, ALL_COMPILER_PREFIXES) == [caches[2]]

    def test_arrow_missing_or_empty_access_time_uses_creation_time(self) -> None:
        prefix = "arrow-v2-macos-arm64-Release-"
        old = _entry(1, prefix + "old", "2026-12-18T00:00:00Z")
        old["last_accessed_at"] = "2026-12-19T00:00:00Z"
        new = _entry(2, prefix + "new", "2026-12-20T00:00:00Z")
        assert select_stale_arrow_caches([old, new]) == [old]
        new["last_accessed_at"] = ""
        assert select_stale_arrow_caches([old, new]) == [old]

    def test_arrow_equal_access_times_use_creation_time_then_id(self) -> None:
        prefix = "arrow-v2-linux-arm64-Release-"
        caches = [
            _entry(11, prefix + "a", "2026-12-18T00:00:00Z"),
            _entry(9, prefix + "b", "2026-12-19T00:00:00Z"),
            _entry(10, prefix + "c", "2026-12-19T00:00:00Z"),
        ]
        for entry in caches:
            entry["last_accessed_at"] = "2026-12-20T00:00:00Z"
        assert select_stale_arrow_caches(caches) == [caches[1], caches[0]]

    def test_stale_arrow_preserves_single_revision_other_refs_and_unknown_keys(
        self,
    ) -> None:
        prefix = "arrow-v2-musllinux-arm64-2026.03.01-1-Release-"
        old = "2026-12-18T00:00:00Z"
        new = "2026-12-20T00:00:00Z"
        pr = "refs/pull/42/merge"
        caches = [
            _entry(1, prefix + "main", old),
            _entry(2, prefix + "pr-old", old, ref=pr),
            _entry(3, prefix + "pr-new", new, ref=pr),
            _entry(4, prefix + "feature", new, ref="refs/heads/feature"),
        ]
        for key in (
            "arrow-v2-linux-x64-Debug-",
            "arrow-v2-linux-x64-",
            "arrow-vx-linux-x64-Release-",
            "other-arrow-v2-linux-x64-Release-",
            "pip-v1-linux-x64-Release-",
        ):
            caches.append(_entry(len(caches) + 1, key + "old", old))
            caches.append(_entry(len(caches) + 1, key + "new", new))
        assert select_stale_arrow_caches(caches) == []
        assert select_stale_arrow_caches(caches, ref=pr) == []

    def test_arrow_pruning_requires_group_all_before_listing_caches(self) -> None:
        with (
            patch("prune_actions_caches.list_all_caches") as list_caches,
            patch("prune_actions_caches._emit") as emit,
        ):
            assert main(["--group", "wave1", "--prune-stale-arrow"]) == 1
        list_caches.assert_not_called()
        assert "--prune-stale-arrow requires --group all" in emit.call_args.args[0]

    def test_arrow_pruning_excludes_already_gone_cache_from_remaining(self) -> None:
        compiler = "sccache-v1-windows-2022-x64-"
        arrow = "arrow-v2-windows-2022-x64-Release-"
        old = "2026-12-18T00:00:00Z"
        new = "2026-12-20T00:00:00Z"
        caches = [
            _entry(1, compiler + "old", old),
            _entry(2, compiler + "new", new),
            _entry(3, arrow + "old", old),
            _entry(4, arrow + "new", new),
        ]
        env = {"GITHUB_REF": "refs/heads/main", "GITHUB_TOKEN": "test"}
        with (
            patch.dict(os.environ, env, clear=True),
            patch("prune_actions_caches.list_all_caches", return_value=caches),
            patch("prune_actions_caches.delete_cache_by_id", side_effect=[True, False]),
            patch("prune_actions_caches.format_summary_markdown") as summary,
            patch("prune_actions_caches._emit"),
        ):
            args = ["--repo", "owner/repo", "--group", "all", "--prune-stale-arrow"]
            assert main([*args, "--plan-next-wave", "wave1", "--summary"]) == 0
        result = summary.call_args.kwargs
        assert result["deleted"] == [caches[0]]
        assert result["remaining"] == [caches[1], caches[3]]
        assert result["wave_plan"].used_bytes == _mib(200)

    def test_arrow_pruning_flag_updates_wave_plan_and_summary(self) -> None:
        compiler = "sccache-v1-windows-2022-x64-"
        arrow = "arrow-v2-windows-2022-x64-Release-"
        old = "2026-12-18T00:00:00Z"
        new = "2026-12-20T00:00:00Z"
        caches = [
            _entry(1, compiler + "old", old),
            _entry(2, compiler + "new", new),
            _entry(3, arrow + "old", old, size_in_bytes=_mib(50)),
            _entry(4, arrow + "new", new, size_in_bytes=_mib(50)),
            _entry(5, "other", new, size_in_bytes=_mib(7800)),
        ]
        # Wave 1 needs 2,265 MiB. Only pruning both kinds of cache gets there.
        for flags, expected_ids in (
            ([], [1]),
            (["--prune-stale-arrow"], [1, 3]),
            (["--prune-stale-arrow", "--dry-run"], []),
        ):
            with self.subTest(flags=flags), tempfile.TemporaryDirectory() as tmp:
                output = Path(tmp) / "output"
                summary = Path(tmp) / "summary"
                env = {
                    "GITHUB_REPOSITORY": "owner/repo",
                    "GITHUB_REF": "refs/heads/main",
                    "GITHUB_TOKEN": "test",
                    "GITHUB_OUTPUT": str(output),
                    "GITHUB_STEP_SUMMARY": str(summary),
                }
                with (
                    patch.dict(os.environ, env, clear=True),
                    patch("prune_actions_caches.list_all_caches", return_value=caches),
                    patch("prune_actions_caches.delete_cache_by_id") as delete,
                    patch("prune_actions_caches._emit"),
                ):
                    args = ["--group", "all", "--plan-next-wave", "wave1", "--summary"]
                    assert main([*args, *flags]) == 0
                assert delete.call_args_list == [
                    call("owner/repo", cache_id, "test") for cache_id in expected_ids
                ]
                outputs = output.read_text(encoding="utf-8")
                report = summary.read_text(encoding="utf-8")
                if "--prune-stale-arrow" in flags:
                    assert "wave_mode=parallel" in outputs
                    assert "free_mib=2290.0" in outputs
                    assert "Pruned: **2** entries (150.0 MiB)" in report
                    assert "Remaining total: **3** entries" in report
                    assert "| `main` Arrow caches | 1 | 50.0 MiB |" in report
                    assert "**2290.0 MiB**" in report
                    assert "next wave `wave1` mode **`parallel`**" in report
                else:
                    assert "wave_mode=split" in outputs
                    assert "free_mib=2240.0" in outputs
                    assert "| `main` Arrow caches | 2 | 100.0 MiB |" in report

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

    def test_deduplicates_duplicate_cache_ids_from_pagination(self) -> None:
        newest = _entry(2, "sccache-v1-windows-2022-x64-new", "2026-12-20T19:30:00Z")
        oldest = _entry(1, "sccache-v1-windows-2022-x64-old", "2026-12-19T19:30:00Z")
        solo = _entry(
            9, "sccache-v1-windows-2025-vs2026-x64-solo", "2026-12-20T19:30:00Z"
        )

        deleted = select_caches_to_delete(
            [newest, dict(newest), oldest, solo, dict(solo)],
            WAVE1_PREFIXES,
        )
        assert [int(e["id"]) for e in deleted] == [1]

    def test_resolve_dry_run_restricts_live_deletes_to_main(self) -> None:
        dry_run, reason = resolve_dry_run(
            dry_run=False,
            current_ref="refs/heads/main",
            target_ref="refs/heads/main",
        )
        assert not dry_run
        assert reason is None

        dry_run, reason = resolve_dry_run(
            dry_run=True,
            current_ref="refs/heads/main",
            target_ref="refs/heads/main",
        )
        assert dry_run
        assert reason is None

        for current_ref, target_ref in (
            ("refs/heads/feature", "refs/heads/main"),
            ("refs/pull/1023/merge", "refs/heads/main"),
            ("", "refs/heads/main"),
            ("refs/heads/main", "refs/heads/feature"),
        ):
            dry_run, reason = resolve_dry_run(
                dry_run=False,
                current_ref=current_ref,
                target_ref=target_ref,
            )
            assert dry_run
            assert reason is not None

    def test_legacy_windows_and_pr_caches_split_wave1_with_1824_mib_free(self) -> None:
        # Reproduce the Dec 22 live alibaba/zvec snapshot:
        # - 4 superseded linux-x64 archives (~2,143.9 MiB) pruned by pre-cleanup
        # - 6,389.0 MiB retained main compiler caches (including 3 oversized
        #   legacy Windows sccache archives: 1,167.2 + 1,058.3 + 811.3 MiB)
        # - 709.1 MiB retained main Arrow / pip / other caches
        # - 1,317.9 MiB retained PR caches
        # => 8,415.9 MiB remaining after pre-cleanup (1,824.1 MiB free < 10 GiB).
        caches = [
            _entry(
                1,
                "sccache-v1-windows-2025-vs2026-x64-legacy",
                "2026-12-20T19:30:00Z",
                size_in_bytes=_mib(1167.2),
            ),
            _entry(
                2,
                "sccache-v1-windows-11-vs2026-arm-arm64-legacy",
                "2026-12-20T19:30:00Z",
                size_in_bytes=_mib(1058.3),
            ),
            _entry(
                3,
                "sccache-v1-windows-2022-x64-legacy",
                "2026-12-20T19:30:00Z",
                size_in_bytes=_mib(811.3),
            ),
            _entry(
                4,
                "ccache-linux-x64-ubuntu-24.04-gcc-2026-12-22T03:33:48Z",
                "2026-12-22T03:33:48Z",
                size_in_bytes=_mib(539.1),
            ),
            _entry(
                5,
                "ccache-linux-x64-ubuntu-24.04-gcc-old-1",
                "2026-12-21T18:23:39Z",
                size_in_bytes=_mib(539.0),
            ),
            _entry(
                6,
                "ccache-linux-x64-ubuntu-24.04-gcc-old-2",
                "2026-12-21T15:48:21Z",
                size_in_bytes=_mib(537.9),
            ),
            _entry(
                7,
                "ccache-linux-x64-ubuntu-24.04-gcc-old-3",
                "2026-12-21T15:40:23Z",
                size_in_bytes=_mib(537.2),
            ),
            _entry(
                8,
                "ccache-linux-x64-ubuntu-24.04-gcc-old-4",
                "2026-12-21T09:12:34Z",
                size_in_bytes=_mib(529.8),
            ),
            _entry(
                9,
                "ccache-android-x86_64-2026-12-20T19:36:54Z",
                "2026-12-20T19:36:54Z",
                size_in_bytes=_mib(2813.1),
            ),
            _entry(
                10,
                "arrow-v2-android-x86_64-abc",
                "2026-12-15T00:00:00Z",
                size_in_bytes=_mib(709.1),
            ),
            _entry(
                11,
                "ccache-clang-tidy-pr",
                "2026-12-21T12:00:00Z",
                ref="refs/pull/1010/merge",
                size_in_bytes=_mib(1317.9),
            ),
        ]

        to_delete = select_caches_to_delete(caches, ALL_COMPILER_PREFIXES)
        deleted_ids = {int(e["id"]) for e in to_delete}
        assert deleted_ids == {5, 6, 7, 8}

        remaining = [c for c in caches if int(c["id"]) not in deleted_ids]
        wave1_plan = plan_next_wave("wave1", remaining)
        assert abs(wave1_plan.free_bytes / _MIB - 1824.1) < 0.2
        assert wave1_plan.mode == "split"
        assert wave1_plan.allowed_jobs == ("warmup-windows-2025",)
        assert wave1_plan.deferred_jobs == ()
        assert (
            wave1_plan.used_bytes + wave1_plan.planned_upload_bytes
            <= REPO_CACHE_QUOTA_BYTES
        )

        # Batch 1: windows-2025 uploads 650 MiB + 105 MiB Arrow/pip, then prunes
        # its legacy 1,167.2 MiB archive; peak stays safely under 10 GiB.
        remaining.append(
            _entry(
                101,
                "sccache-v1-windows-2025-vs2026-x64-new",
                "2026-12-22T04:00:00Z",
                size_in_bytes=_mib(650.0),
            )
        )
        remaining.append(
            _entry(
                102,
                "pip-v1-Windows-X64-new",
                "2026-12-22T04:00:00Z",
                size_in_bytes=_mib(105.0),
            )
        )
        assert sum(int(c["size_in_bytes"]) for c in remaining) <= REPO_CACHE_QUOTA_BYTES
        pruned_2025 = select_caches_to_delete(remaining, WAVE1_WINDOWS_2025_PREFIXES)
        assert [int(e["id"]) for e in pruned_2025] == [1]
        remaining = [c for c in remaining if int(c["id"]) != 1]

        arm_plan = plan_next_wave("wave1-windows-arm", remaining)
        assert arm_plan.mode == "allow"
        assert arm_plan.allowed_jobs == ("warmup-windows-arm",)
        assert arm_plan.used_bytes + arm_plan.planned_upload_bytes <= (
            REPO_CACHE_QUOTA_BYTES
        )

        # Batch 2: windows-arm uploads 650 + 105 MiB, then prunes 1,058.3 MiB.
        remaining.append(
            _entry(
                103,
                "sccache-v1-windows-11-vs2026-arm-arm64-new",
                "2026-12-22T04:30:00Z",
                size_in_bytes=_mib(650.0),
            )
        )
        remaining.append(
            _entry(
                104,
                "pip-v1-Windows-ARM64-new",
                "2026-12-22T04:30:00Z",
                size_in_bytes=_mib(105.0),
            )
        )
        assert sum(int(c["size_in_bytes"]) for c in remaining) <= REPO_CACHE_QUOTA_BYTES
        pruned_arm = select_caches_to_delete(remaining, WAVE1_WINDOWS_ARM_PREFIXES)
        assert [int(e["id"]) for e in pruned_arm] == [2]
        remaining = [c for c in remaining if int(c["id"]) != 2]

        win2022_plan = plan_next_wave("wave1-windows-2022", remaining)
        assert win2022_plan.mode == "allow"
        assert win2022_plan.allowed_jobs == ("warmup-windows-2022",)

        # Batch 3: windows-2022 uploads 650 + 50 MiB Arrow, then prunes 811.3 MiB.
        remaining.append(
            _entry(
                105,
                "sccache-v1-windows-2022-x64-new",
                "2026-12-22T05:00:00Z",
                size_in_bytes=_mib(650.0),
            )
        )
        remaining.append(
            _entry(
                106,
                "arrow-v2-windows-2022-x64-new",
                "2026-12-22T05:00:00Z",
                size_in_bytes=_mib(50.0),
            )
        )
        assert sum(int(c["size_in_bytes"]) for c in remaining) <= REPO_CACHE_QUOTA_BYTES
        pruned_2022 = select_caches_to_delete(remaining, WAVE1_WINDOWS_2022_PREFIXES)
        assert [int(e["id"]) for e in pruned_2022] == [3]
        remaining = [c for c in remaining if int(c["id"]) != 3]

        # After Wave 1 shrinks legacy Windows archives, Wave 2 runs in full parallel.
        wave2_plan = plan_next_wave("wave2", remaining)
        assert wave2_plan.mode == "parallel"
        assert len(wave2_plan.allowed_jobs) == 4
        assert wave2_plan.deferred_jobs == ()

    def test_wave_planner_parallel_partial_and_defer_thresholds(self) -> None:
        # Plenty of room (3,000 MiB free) -> all waves run in full parallel.
        steady = [_entry(1, "steady", "2026-12-20T00:00:00Z", size_in_bytes=_mib(7240))]
        w1 = plan_next_wave("wave1", steady)
        assert w1.mode == "parallel"
        assert w1.allowed_jobs == ("warmup-windows",)
        assert plan_next_wave("wave2", steady).mode == "parallel"
        assert plan_next_wave("wave3", steady).mode == "parallel"

        # Very tight (600 MiB free): Wave 1 defers all 3 Windows jobs; Wave 2
        # skips Android (1,160 MiB) and runs only linux-x64 (490 MiB); Wave 3
        # runs only macos-arm64 (430 MiB).
        tight = [_entry(2, "tight", "2026-12-20T00:00:00Z", size_in_bytes=_mib(9640))]
        w1_tight = plan_next_wave("wave1", tight)
        assert w1_tight.mode == "defer"
        assert w1_tight.allowed_jobs == ()
        assert w1_tight.deferred_jobs == (
            "warmup-windows-2025",
            "warmup-windows-arm",
            "warmup-windows-2022",
        )
        assert plan_next_wave("wave1-windows-arm", tight).mode == "defer"
        assert plan_next_wave("wave1-windows-2022", tight).mode == "defer"

        w2_tight = plan_next_wave("wave2", tight)
        assert w2_tight.mode == "partial"
        assert w2_tight.allowed_jobs == ("warmup-linux-x64",)
        assert w2_tight.deferred_jobs == (
            "warmup-android",
            "warmup-linux-arm64",
            "warmup-linux-x64-clang",
        )
        assert w2_tight.used_bytes + w2_tight.planned_upload_bytes <= (
            REPO_CACHE_QUOTA_BYTES
        )

        w3_tight = plan_next_wave("wave3", tight)
        assert w3_tight.mode == "partial"
        assert w3_tight.allowed_jobs == ("warmup-macos-arm64",)
        assert len(w3_tight.deferred_jobs) == 4
        assert w3_tight.used_bytes + w3_tight.planned_upload_bytes <= (
            REPO_CACHE_QUOTA_BYTES
        )

        # Zero free space -> every wave defers completely.
        full = [_entry(3, "full", "2026-12-20T00:00:00Z", size_in_bytes=_mib(10300))]
        assert plan_next_wave("wave1", full).mode == "defer"
        assert plan_next_wave("wave2", full).mode == "defer"
        assert plan_next_wave("wave3", full).mode == "defer"

    def test_parse_deferred_jobs_and_summary_plan_rendering(self) -> None:
        assert parse_deferred_jobs(",warmup-android,,warmup-ios,warmup-android,") == [
            "warmup-android",
            "warmup-ios",
        ]
        assert parse_deferred_jobs(",,,") == []

        remaining = [
            _entry(1, "ccache-linux-x64-ubuntu-24.04-gcc-2026", "2026-12-20T00:00:00Z")
        ]
        plan = plan_next_wave("wave1", remaining)
        summary = format_summary_markdown(
            group="all",
            dry_run=False,
            deleted=[],
            remaining=remaining,
            wave_plan=plan,
            deferred_jobs=["warmup-ios"],
        )
        assert "next wave `wave1` mode **`parallel`**" in summary
        assert "Deferred across run (will retry next run): `warmup-ios`" in summary

    def test_retries_prioritize_oldest_caches_and_do_not_starve_tail_jobs(self) -> None:
        # Reproduce F3: constant 2,129.2 MiB free across consecutive retries
        # (used = 8,110.8 MiB). Fixed-order packing previously deferred
        # warmup-linux-x64-clang and warmup-musllinux on every retry.
        wave2_and_3_prefixes = WAVE2_PREFIXES + WAVE3_PREFIXES
        # Allocate 200 MiB per Wave 2/3 compiler prefix + filler for the rest so
        # total used is exactly 10,240 - 2,129.2 = 8,110.8 MiB.
        per_prefix_mib = 200.0
        filler_mib = (10240.0 - 2129.2) - per_prefix_mib * len(wave2_and_3_prefixes)

        caches: list[dict[str, object]] = [
            _entry(
                1000,
                "sccache-v1-windows-2022-x64-base",
                "2026-12-17T20:00:00Z",
                size_in_bytes=_mib(filler_mib),
            )
        ]
        next_id = 1
        for prefix in wave2_and_3_prefixes:
            caches.append(
                _entry(
                    next_id,
                    f"{prefix}seed",
                    "2026-12-17T20:00:00Z",
                    size_in_bytes=_mib(per_prefix_mib),
                )
            )
            next_id += 1

        job_prefixes = {job.job_id: job.prefixes for job in WAVE2_JOBS + WAVE3_JOBS}
        refreshed_wave2: set[str] = set()
        refreshed_wave3: set[str] = set()

        for day_ts in ("2026-12-21T20:00:00Z", "2026-12-22T20:00:00Z"):
            w2 = plan_next_wave("wave2", caches)
            assert abs(w2.free_bytes / _MIB - 2129.2) < 0.2
            assert w2.used_bytes + w2.planned_upload_bytes <= REPO_CACHE_QUOTA_BYTES
            refreshed_wave2.update(w2.allowed_jobs)

            for job_id in w2.allowed_jobs:
                for prefix in job_prefixes[job_id]:
                    caches = [c for c in caches if not str(c["key"]).startswith(prefix)]
                    caches.append(
                        _entry(
                            next_id,
                            f"{prefix}{day_ts}",
                            day_ts,
                            size_in_bytes=_mib(per_prefix_mib),
                        )
                    )
                    next_id += 1

            w3 = plan_next_wave("wave3", caches)
            assert abs(w3.free_bytes / _MIB - 2129.2) < 0.2
            assert w3.used_bytes + w3.planned_upload_bytes <= REPO_CACHE_QUOTA_BYTES
            refreshed_wave3.update(w3.allowed_jobs)

            for job_id in w3.allowed_jobs:
                for prefix in job_prefixes[job_id]:
                    caches = [c for c in caches if not str(c["key"]).startswith(prefix)]
                    caches.append(
                        _entry(
                            next_id,
                            f"{prefix}{day_ts}",
                            day_ts,
                            size_in_bytes=_mib(per_prefix_mib),
                        )
                    )
                    next_id += 1

        assert refreshed_wave2 == {job.job_id for job in WAVE2_JOBS}
        assert refreshed_wave3 == {job.job_id for job in WAVE3_JOBS}

    def test_ccache_saving_workflows_run_cleanup_before_save(self) -> None:
        # F4 contract check: every workflow that saves a ccache archive must
        # run `ccache --cleanup` before saving / tearing down the container.
        workflow_checks = (
            ("03-macos-linux-build.yml", "Save prebuilt Apache Arrow cache"),
            ("04-android-build.yml", "Save prebuilt Apache Arrow cache"),
            ("06-ios-build.yml", "Save prebuilt Apache Arrow cache (device)"),
            ("07-linux-riscv-build.yml", "Archive entire workspace"),
            ("08-cmake-subproject-integration.yml", "Save pip cache"),
            ("_build_wheel_job.yml", "Save prebuilt Apache Arrow cache (macOS)"),
        )
        for filename, save_marker in workflow_checks:
            text = (_WORKFLOWS_DIR / filename).read_text(encoding="utf-8")
            cleanup_pos = text.find("ccache --cleanup")
            save_pos = text.find(save_marker)
            assert cleanup_pos != -1, f"Missing ccache --cleanup in {filename}"
            assert save_pos != -1, f"Missing marker '{save_marker}' in {filename}"
            assert cleanup_pos < save_pos, (
                f"ccache --cleanup must run before {save_marker} in {filename}"
            )

        musl_text = (_WORKFLOWS_DIR / "09-musllinux-build.yml").read_text(
            encoding="utf-8"
        )
        x64_cleanup = musl_text.find("run: ccache --cleanup")
        x64_save = musl_text.find("name: Save ccache")
        arm_cleanup = musl_text.find('docker exec "$MUSL_CONTAINER" ccache --cleanup')
        arm_teardown = musl_text.find("name: Tear down musllinux container")
        assert 0 < x64_cleanup < x64_save
        assert 0 < arm_cleanup < arm_teardown

    @unittest.skipUnless(
        shutil.which("ccache") and shutil.which("cc"),
        "requires local ccache and C compiler",
    )
    def test_ccache_cleanup_trims_oversized_cache_after_near_all_hit_build(
        self,
    ) -> None:
        # F4 local regression test: populate a ccache larger than a new lower
        # max_size, run a near-all-hit build (1 miss out of 24 units), and
        # verify `ccache --cleanup` trims the cache down to the new limit.
        ccache_bin = shutil.which("ccache")
        cc_bin = shutil.which("cc")
        assert ccache_bin is not None
        assert cc_bin is not None

        def _cached_entry_bytes(root: Path) -> int:
            # Exclude ccache's internal tmp/ directory (e.g. fixed-size mmap
            # inode-cache files that are not subject to max_size eviction).
            return sum(
                p.stat().st_size
                for p in root.rglob("*")
                if p.is_file() and "tmp" not in p.relative_to(root).parts
            )

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cache_dir = tmp_path / "ccache"
            src_dir = tmp_path / "src"
            src_dir.mkdir()
            env = {k: v for k, v in os.environ.items() if not k.startswith("CCACHE_")}
            env.update(
                {
                    "CCACHE_DIR": str(cache_dir),
                    "CCACHE_NOCOMPRESS": "true",
                    "CCACHE_MAXSIZE": "50M",
                }
            )

            sources: list[Path] = []
            for idx in range(24):
                # Deterministic pseudo-random table so each object is ~64 KiB
                # (~1.6 MB total across 24 units).
                vals = ",".join(
                    str(((idx * 131 + i * 73 + 17) * 29) & 0xFF) for i in range(65536)
                )
                src = src_dir / f"unit_{idx}.c"
                src.write_text(
                    f"const unsigned char blob_{idx}[65536] = {{{vals}}};\n"
                    f"int fn_{idx}(void) {{ return blob_{idx}[0]; }}\n",
                    encoding="utf-8",
                )
                sources.append(src)
                subprocess.run(
                    [
                        ccache_bin,
                        cc_bin,
                        "-c",
                        str(src),
                        "-o",
                        str(tmp_path / f"{idx}.o"),
                    ],
                    env=env,
                    check=True,
                )

            initial_size = _cached_entry_bytes(cache_dir)
            target_limit = 1_000_000  # 1M (decimal MB, matching ccache `1M` suffix)
            assert initial_size > target_limit

            # Lower max_size to 1M and run a near-all-hit build (23 hits, 1 miss).
            env_tight = {**env, "CCACHE_MAXSIZE": "1M"}
            sources[0].write_text(
                sources[0].read_text(encoding="utf-8")
                + "int extra(void) { return 1; }\n",
                encoding="utf-8",
            )
            for idx, src in enumerate(sources):
                subprocess.run(
                    [
                        ccache_bin,
                        cc_bin,
                        "-c",
                        str(src),
                        "-o",
                        str(tmp_path / f"r2_{idx}.o"),
                    ],
                    env=env_tight,
                    check=True,
                )

            size_before_cleanup = _cached_entry_bytes(cache_dir)
            assert size_before_cleanup > target_limit
            subprocess.run(
                [ccache_bin, "--cleanup"],
                env=env_tight,
                capture_output=True,
                check=True,
            )
            size_after_cleanup = _cached_entry_bytes(cache_dir)

            assert size_after_cleanup < size_before_cleanup
            assert size_after_cleanup <= target_limit


if __name__ == "__main__":
    unittest.main()
