"""Unit tests for the nightly cache warmup planner."""

from __future__ import annotations

import unittest
from datetime import datetime, timezone

from plan_cache_warmup import (
    WarmupHistory,
    decide_warmup,
    extract_warmup_history,
    forced_run_reason,
    is_build_relevant,
)


class PlanCacheWarmupTest(unittest.TestCase):
    def test_build_relevance_filtering(self) -> None:
        assert not is_build_relevant("README.md")
        assert not is_build_relevant("docs/design/cache.md")
        assert not is_build_relevant(".github/ISSUE_TEMPLATE/bug_report.yml")
        assert not is_build_relevant(".github/workflows/cache-warmup.yml")
        assert not is_build_relevant(".github/workflows/gitleaks.yml")
        assert not is_build_relevant(".github/workflows/nightly-platform-tests.yml")
        assert not is_build_relevant(".github/workflows/nightly_macos_wheel.yml")

        assert is_build_relevant("src/db/collection.cc")
        assert is_build_relevant("CMakeLists.txt")
        assert is_build_relevant("pyproject.toml")
        assert is_build_relevant("thirdparty/arrow/CMakeLists.txt")
        assert is_build_relevant(".github/workflows/03-macos-linux-build.yml")
        assert is_build_relevant(".github/scripts/ios_build_targets.sh")

    def test_push_and_forced_dispatch_always_run(self) -> None:
        tue_utc = datetime(2026, 12, 21, 19, 17, tzinfo=timezone.utc)  # Tue 03:17 CST
        should_run, _ = decide_warmup(
            event_name="push",
            force=False,
            now_utc=tue_utc,
            head_sha="aaa",
            last_success_sha="aaa",
            changed_files=[],
        )
        assert should_run

        should_run, _ = decide_warmup(
            event_name="workflow_dispatch",
            force=True,
            now_utc=tue_utc,
            head_sha="aaa",
            last_success_sha="aaa",
            changed_files=[],
        )
        assert should_run

    def test_mon_and_thu_cst_force_refresh(self) -> None:
        # 2026-12-20 19:17 UTC == 2026-12-21 03:17 CST (Monday)
        mon_cst = datetime(2026, 12, 20, 19, 17, tzinfo=timezone.utc)
        should_run, reason = decide_warmup(
            event_name="schedule",
            force=False,
            now_utc=mon_cst,
            head_sha="same",
            last_success_sha="same",
            changed_files=[],
        )
        assert should_run
        assert "Mon/Thu" in reason

        # 2026-12-23 19:17 UTC == 2026-12-24 03:17 CST (Thursday)
        thu_cst = datetime(2026, 12, 23, 19, 17, tzinfo=timezone.utc)
        should_run, reason = decide_warmup(
            event_name="schedule",
            force=False,
            now_utc=thu_cst,
            head_sha="same",
            last_success_sha="same",
            changed_files=[],
        )
        assert should_run
        assert "Mon/Thu" in reason

    def test_other_days_skip_when_unchanged_or_docs_only(self) -> None:
        # 2026-12-21 19:17 UTC == 2026-12-22 03:17 CST (Tuesday)
        tue_cst = datetime(2026, 12, 21, 19, 17, tzinfo=timezone.utc)

        should_run, _ = decide_warmup(
            event_name="schedule",
            force=False,
            now_utc=tue_cst,
            head_sha="abc123456789",
            last_success_sha="abc123456789",
            changed_files=[],
        )
        assert not should_run

        should_run, _ = decide_warmup(
            event_name="schedule",
            force=False,
            now_utc=tue_cst,
            head_sha="def123456789",
            last_success_sha="abc123456789",
            changed_files=["README.md", "docs/guide.md"],
        )
        assert not should_run

    def test_other_days_run_on_build_changes_or_missing_history(self) -> None:
        tue_cst = datetime(2026, 12, 21, 19, 17, tzinfo=timezone.utc)

        should_run, reason = decide_warmup(
            event_name="schedule",
            force=False,
            now_utc=tue_cst,
            head_sha="def123456789",
            last_success_sha="abc123456789",
            changed_files=["README.md", "src/db/collection.cc"],
        )
        assert should_run
        assert "src/db/collection.cc" in reason

        should_run, _ = decide_warmup(
            event_name="schedule",
            force=False,
            now_utc=tue_cst,
            head_sha="def123456789",
            last_success_sha=None,
            changed_files=None,
        )
        assert should_run

        should_run, _ = decide_warmup(
            event_name="schedule",
            force=False,
            now_utc=tue_cst,
            head_sha="def123456789",
            last_success_sha="abc123456789",
            changed_files=None,
        )
        assert should_run

    def test_forced_run_reason_helper(self) -> None:
        tue_cst = datetime(2026, 12, 21, 19, 17, tzinfo=timezone.utc)
        mon_cst = datetime(2026, 12, 20, 19, 17, tzinfo=timezone.utc)

        assert forced_run_reason(event_name="push", force=False, now_utc=tue_cst)
        assert forced_run_reason(
            event_name="workflow_dispatch", force=True, now_utc=tue_cst
        )
        assert forced_run_reason(event_name="schedule", force=False, now_utc=mon_cst)
        assert (
            forced_run_reason(event_name="schedule", force=False, now_utc=tue_cst)
            is None
        )
        assert (
            forced_run_reason(
                event_name="workflow_dispatch", force=False, now_utc=tue_cst
            )
            is None
        )

    def test_retries_when_latest_completed_run_failed_or_cancelled(self) -> None:
        # 2026-12-24 19:17 UTC == 2026-12-25 03:17 CST (Friday, non-forced day)
        fri_cst = datetime(2026, 12, 24, 19, 17, tzinfo=timezone.utc)

        for conclusion in ("failure", "cancelled", "timed_out"):
            should_run, reason = decide_warmup(
                event_name="schedule",
                force=False,
                now_utc=fri_cst,
                head_sha="same12345678",
                last_success_sha="same12345678",
                changed_files=[],
                latest_completed_conclusion=conclusion,
            )
            assert should_run
            assert conclusion in reason

        should_run, _ = decide_warmup(
            event_name="schedule",
            force=False,
            now_utc=fri_cst,
            head_sha="same12345678",
            last_success_sha="same12345678",
            changed_files=[],
            latest_completed_conclusion="success",
        )
        assert not should_run

    def test_extract_warmup_history_scans_completed_runs(self) -> None:
        runs = [
            {"id": 103, "conclusion": "failure", "head_sha": "sha_cur"},
            {"id": 102, "conclusion": "failure", "head_sha": "sha_thu"},
            {"id": 101, "conclusion": "success", "head_sha": "sha_mon"},
        ]
        assert extract_warmup_history(runs, current_run_id=103) == WarmupHistory(
            latest_completed_conclusion="failure",
            last_success_sha="sha_mon",
        )

        runs_recovered = [
            {"id": 202, "conclusion": "success", "head_sha": "sha_fri"},
            {"id": 201, "conclusion": "failure", "head_sha": "sha_thu"},
        ]
        assert extract_warmup_history(runs_recovered) == WarmupHistory(
            latest_completed_conclusion="success",
            last_success_sha="sha_fri",
        )

        assert extract_warmup_history([]) == WarmupHistory(
            latest_completed_conclusion=None,
            last_success_sha=None,
        )


if __name__ == "__main__":
    unittest.main()
