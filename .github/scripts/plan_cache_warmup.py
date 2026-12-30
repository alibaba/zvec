"""Decide whether the nightly ``main`` cache warmup should run or skip.

Policy:
- ``push`` triggers always run (already path-filtered in ``cache-warmup.yml``).
- ``workflow_dispatch`` with ``force=true`` always runs.
- Scheduled runs on Monday or Thursday (Asia/Shanghai, UTC+8) always run to
  keep all platform caches safely within GitHub's 7-day unused-cache TTL.
- Other scheduled runs execute when the latest completed warmup run on ``main``
  did not succeed (e.g. failed or cancelled), or when build-relevant files have
  changed on ``main`` since the last successful ``cache-warmup.yml`` run.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

if TYPE_CHECKING:
    from collections.abc import Sequence

_CST = timezone(timedelta(hours=8))
_FORCED_WEEKDAYS_CST = frozenset({1, 4})  # Monday, Thursday (ISO weekday)
_API_BASE = "https://api.github.com"
_API_VERSION = "2022-11-28"

# Non-build paths aligned with 01-ci-pipeline.yml's paths-ignore plus docs/.
_IGNORED_EXACT_PATHS: frozenset[str] = frozenset(
    {
        ".github/CODEOWNERS",
        ".github/auto-assign-config.yml",
        ".github/codecov.yml",
        ".github/dependabot.yml",
        ".github/workflows/auto-assign.yml",
        ".github/workflows/community-pr-handler.yml",
        ".github/workflows/issue-auto-assign.yml",
        ".github/workflows/pr-auto-assign.yml",
        ".github/workflows/_build_wheel_job.yml",
        ".github/workflows/build_wheel.yml",
        ".github/workflows/build_test_wheel.yml",
        ".github/workflows/build_wheel_on_windows.yml",
        ".github/workflows/cache-warmup.yml",
        ".github/workflows/continuous_bench.yml",
        ".github/workflows/gitleaks.yml",
        ".github/workflows/nightly-platform-tests.yml",
        ".github/workflows/nightly_coverage.yml",
        ".github/workflows/nightly_macos_wheel.yml",
        ".github/workflows/07-linux-riscv-build.yml",
        ".github/workflows/08-cmake-subproject-integration.yml",
        ".github/workflows/release.yml",
    }
)

_IGNORED_PREFIXES: tuple[str, ...] = (
    "docs/",
    ".github/ISSUE_TEMPLATE/",
    ".github/workflows/docker/",
    ".github/workflows/scripts/",
)


def _emit(message: str) -> None:
    sys.stdout.write(f"{message}\n")
    sys.stdout.flush()


def is_build_relevant(path: str) -> bool:
    """Return True if modifying ``path`` can affect main CI build caches."""
    norm = path.replace("\\", "/")
    while norm.startswith("./"):
        norm = norm[2:]
    norm = norm.lstrip("/")
    if not norm:
        return False
    if norm.lower().endswith(".md"):
        return False
    if norm in _IGNORED_EXACT_PATHS:
        return False
    return not norm.startswith(_IGNORED_PREFIXES)


class WarmupHistory(NamedTuple):
    latest_completed_conclusion: str | None = None
    last_success_sha: str | None = None


def forced_run_reason(
    *,
    event_name: str,
    force: bool,
    now_utc: datetime,
) -> str | None:
    """Return a reason to force a warmup unconditionally, or None."""
    if event_name == "push":
        return "push trigger on watched dependency/workflow paths"

    if event_name == "workflow_dispatch" and force:
        return "manual workflow_dispatch with force=true"

    cst_now = now_utc.astimezone(_CST)
    if event_name == "schedule" and cst_now.isoweekday() in _FORCED_WEEKDAYS_CST:
        day_label = cst_now.strftime("%Y-%m-%d %a")
        return f"scheduled Mon/Thu forced TTL refresh ({day_label} CST)"

    return None


def _decide_from_history(
    *,
    head_sha: str,
    latest_completed_conclusion: str | None,
    last_success_sha: str | None,
    changed_files: Sequence[str] | None,
) -> tuple[bool, str]:
    if latest_completed_conclusion not in (None, "success"):
        return (
            True,
            (
                f"previous completed warmup run concluded "
                f"'{latest_completed_conclusion}'; retrying"
            ),
        )

    if not last_success_sha:
        return True, "no previous successful warmup run found on main"

    if last_success_sha == head_sha:
        return (
            False,
            f"main HEAD ({head_sha[:12]}) unchanged since last successful warmup",
        )

    if changed_files is None:
        return (
            True,
            f"could not diff against previous warmup commit {last_success_sha[:12]}",
        )

    relevant = [p for p in changed_files if is_build_relevant(p)]
    if relevant:
        sample = ", ".join(relevant[:3])
        return (
            True,
            (
                f"{len(relevant)} build-relevant file(s) changed since "
                f"{last_success_sha[:12]} (e.g. {sample})"
            ),
        )

    return (
        False,
        (
            f"only non-build files changed since {last_success_sha[:12]} "
            f"({len(changed_files)} file(s))"
        ),
    )


def decide_warmup(
    *,
    event_name: str,
    force: bool,
    now_utc: datetime,
    head_sha: str,
    last_success_sha: str | None,
    changed_files: Sequence[str] | None,
    latest_completed_conclusion: str | None = None,
) -> tuple[bool, str]:
    """Return ``(should_run, reason)`` for the current cache warmup run."""
    forced = forced_run_reason(
        event_name=event_name,
        force=force,
        now_utc=now_utc,
    )
    if forced is not None:
        return True, forced

    return _decide_from_history(
        head_sha=head_sha,
        latest_completed_conclusion=latest_completed_conclusion,
        last_success_sha=last_success_sha,
        changed_files=changed_files,
    )


def extract_warmup_history(
    runs: Sequence[dict[str, Any]],
    *,
    current_run_id: int | None = None,
) -> WarmupHistory:
    """Extract the latest completed conclusion and latest successful SHA."""
    latest_completed_conclusion: str | None = None
    last_success_sha: str | None = None
    for run in runs:
        if current_run_id is not None and int(run.get("id", -1)) == current_run_id:
            continue
        conclusion = str(run.get("conclusion") or "")
        if latest_completed_conclusion is None:
            latest_completed_conclusion = conclusion or "unknown"
        if conclusion == "success" and last_success_sha is None:
            sha = run.get("head_sha")
            if isinstance(sha, str) and sha:
                last_success_sha = sha
        if latest_completed_conclusion is not None and last_success_sha is not None:
            break
    return WarmupHistory(
        latest_completed_conclusion=latest_completed_conclusion,
        last_success_sha=last_success_sha,
    )


def fetch_recent_warmup_history(
    *,
    repo: str,
    workflow: str,
    branch: str,
    current_run_id: int | None,
    token: str,
) -> WarmupHistory:
    """Fetch recent completed runs of ``workflow`` on ``branch``."""
    query = urllib.parse.urlencode(
        {"branch": branch, "status": "completed", "per_page": 20}
    )
    url = f"{_API_BASE}/repos/{repo}/actions/workflows/{workflow}/runs?{query}"
    req = urllib.request.Request(
        url,
        headers={
            "Accept": "application/vnd.github+json",
            "Authorization": f"Bearer {token}",
            "X-GitHub-Api-Version": _API_VERSION,
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            payload: dict[str, Any] = json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, ValueError) as exc:
        _emit(f"WARNING: failed to query previous warmup runs: {exc}")
        return WarmupHistory()

    return extract_warmup_history(
        payload.get("workflow_runs", []),
        current_run_id=current_run_id,
    )


def git_changed_files(base_sha: str, head_sha: str) -> list[str] | None:
    """Return paths changed between ``base_sha`` and ``head_sha``, or None on error."""
    proc = subprocess.run(
        ["git", "diff", "--name-only", f"{base_sha}..{head_sha}"],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        _emit(f"WARNING: git diff {base_sha}..{head_sha} failed: {proc.stderr.strip()}")
        return None
    return [line.strip() for line in proc.stdout.splitlines() if line.strip()]


def _write_github_output(should_run: bool, reason: str) -> None:
    output_path = os.environ.get("GITHUB_OUTPUT")
    if not output_path:
        return
    clean_reason = reason.replace("\r", " ").replace("\n", " ")
    with Path(output_path).open("a", encoding="utf-8") as fh:
        fh.write(f"should_run={'true' if should_run else 'false'}\n")
        fh.write(f"reason={clean_reason}\n")


def _write_step_summary(
    *,
    should_run: bool,
    reason: str,
    event_name: str,
    head_sha: str,
    latest_completed_conclusion: str | None,
    last_success_sha: str | None,
) -> None:
    summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
    if not summary_path:
        return
    decision = "RUN" if should_run else "SKIP"
    conclusion_label = latest_completed_conclusion or "none"
    prev_label = last_success_sha[:12] if last_success_sha else "none"
    content = (
        f"### Cache Warmup Plan: **{decision}**\n\n"
        f"- Event: `{event_name}`\n"
        f"- Current SHA: `{head_sha[:12]}`\n"
        f"- Latest completed run conclusion: `{conclusion_label}`\n"
        f"- Previous successful run SHA: `{prev_label}`\n"
        f"- Reason: {reason}\n"
    )
    with Path(summary_path).open("a", encoding="utf-8") as fh:
        fh.write(content)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", default=os.environ.get("GITHUB_REPOSITORY", ""))
    parser.add_argument("--workflow", default="cache-warmup.yml")
    parser.add_argument("--branch", default="main")
    parser.add_argument("--event", default=os.environ.get("GITHUB_EVENT_NAME", ""))
    parser.add_argument("--head-sha", default=os.environ.get("GITHUB_SHA", ""))
    parser.add_argument("--force", default="false")
    parser.add_argument(
        "--current-run-id",
        type=int,
        default=int(os.environ["GITHUB_RUN_ID"])
        if os.environ.get("GITHUB_RUN_ID", "").isdigit()
        else None,
    )
    args = parser.parse_args(argv)

    force = str(args.force).lower() == "true"
    now_utc = datetime.now(timezone.utc)
    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN", "")

    # Fast-path decisions that do not need GitHub API or git diff.
    need_history = (
        forced_run_reason(
            event_name=args.event,
            force=force,
            now_utc=now_utc,
        )
        is None
    )

    history = WarmupHistory()
    changed_files: list[str] | None = None
    if need_history and args.repo and token:
        history = fetch_recent_warmup_history(
            repo=args.repo,
            workflow=args.workflow,
            branch=args.branch,
            current_run_id=args.current_run_id,
            token=token,
        )
        if (
            history.latest_completed_conclusion in (None, "success")
            and history.last_success_sha
            and history.last_success_sha != args.head_sha
        ):
            changed_files = git_changed_files(history.last_success_sha, args.head_sha)

    should_run, reason = decide_warmup(
        event_name=args.event,
        force=force,
        now_utc=now_utc,
        head_sha=args.head_sha,
        last_success_sha=history.last_success_sha,
        changed_files=changed_files,
        latest_completed_conclusion=history.latest_completed_conclusion,
    )

    _emit(f"Warmup plan: should_run={should_run} ({reason})")
    _write_github_output(should_run, reason)
    _write_step_summary(
        should_run=should_run,
        reason=reason,
        event_name=args.event,
        head_sha=args.head_sha,
        latest_completed_conclusion=history.latest_completed_conclusion,
        last_success_sha=history.last_success_sha,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
