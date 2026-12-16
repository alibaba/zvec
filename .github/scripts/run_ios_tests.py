"""Parallel iOS Simulator test runner using ``xcrun simctl spawn``.

One representative ``.app`` bundle is still installed and launched via
``xcrun simctl install`` / ``xcrun simctl launch`` to retain CI coverage of
``cmake/iOSBundleInfo.plist.in`` and bundle-ID launching.
"""

from __future__ import annotations

import concurrent.futures
import contextlib
import os
import plistlib
import re
import shutil
import subprocess
import sys
import time
import xml.parsers.expat
from pathlib import Path

from mobile_test_summary import (
    REQUIRED_DISKANN_COUNTS,
    has_complete_summary,
    has_gtest_failures,
    verify_test_summary,
)

# Schedule known slowest tests first to minimize parallel tail latency.
_SLOW_PRIORITY: dict[str, int] = {
    "collection_test": 100,
    "inverted_column_indexer_sequential_numbers_test": 95,
    "segment_test": 90,
    "multi_chunk_cluster_test": 80,
    "hnsw_sparse_streamer_test": 75,
    "readonly_close_test": 70,
    "add_column_batch_boundaries_test": 65,
    "inverted_column_indexer_array_numbers_test": 60,
    "hnsw_turbo_index_test": 55,
    "concurrent_read_test": 50,
    "buffer_storage_write_test": 45,
    "flat_streamer_buffer_time_test": 40,
    "flat_sparse_searcher_test": 35,
    "crc32c_test": 30,
}

# Suites with tight wall-clock deadline assertions run serially after the
# parallel batch so CPU contention never causes spurious failures without
# retrying or masking real test failures.
_SERIAL_ONLY: set[str] = {"vector_page_table_test"}
_GTEST_PASSED_NONZERO_RE = re.compile(
    r"^\[  PASSED  \]\s+[1-9][0-9]* tests?\.", re.MULTILINE
)


def _emit(message: str) -> None:
    sys.stdout.write(f"{message}\n")
    sys.stdout.flush()


def _select_bundle_smoke_app(apps: list[Path]) -> Path:
    """Pick one fast representative app for simctl install/launch coverage."""
    for app_path in apps:
        name = app_path.name.removesuffix(".app")
        if (
            name not in _SLOW_PRIORITY
            and name not in _SERIAL_ONLY
            and name not in REQUIRED_DISKANN_COUNTS
            and name != "c_api_test"
        ):
            return app_path
    return apps[-1]


def _read_bundle_id(app_path: Path) -> tuple[str | None, str]:
    info_plist = app_path / "Info.plist"
    if not info_plist.is_file():
        return (None, f"missing Info.plist in {app_path}")
    try:
        with info_plist.open("rb") as fh:
            plist = plistlib.load(fh)
    except (
        OSError,
        plistlib.InvalidFileException,
        xml.parsers.expat.ExpatError,
        ValueError,
    ) as exc:
        return (None, f"failed to parse {info_plist}: {exc}")
    bundle_id = plist.get("CFBundleIdentifier") if isinstance(plist, dict) else None
    if not isinstance(bundle_id, str) or not bundle_id:
        return (None, f"missing CFBundleIdentifier in {info_plist}")
    return (bundle_id, "")


def _bundle_launch_retry_reason(test_name: str, rc: int, output: str) -> str:
    """Return a retry reason for known transient FrontBoard launch errors."""
    if has_gtest_failures(output):
        return ""
    if "unknown to FrontBoard" in output:
        return f"FrontBoard has not registered {test_name} yet"
    if (
        rc == 3
        and has_complete_summary(test_name, output)
        and "domain=FBSOpenApplicationServiceErrorDomain, code=3" in output
        and "The process did launch, but has since exited or crashed." in output
        and _GTEST_PASSED_NONZERO_RE.search(output) is not None
    ):
        # Short tests can finish before FrontBoard confirms the launch.
        # Retry this case, but still require a clean launch and test result.
        return f"{test_name} finished before FrontBoard confirmed its launch"
    if rc == 0 and not has_complete_summary(test_name, output):
        return f"{test_name} exited without a complete test summary"
    return ""


def _simctl_cleanup_bundle(device_id: str, bundle_id: str) -> None:
    for subcmd in ("terminate", "uninstall"):
        with contextlib.suppress(subprocess.TimeoutExpired):
            subprocess.run(
                ["xcrun", "simctl", subcmd, device_id, bundle_id],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=60,
                check=False,
            )


def _simctl_install_bundle(device_id: str, app_path: Path) -> tuple[bool, str, str]:
    try:
        res = subprocess.run(
            ["xcrun", "simctl", "install", device_id, str(app_path)],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
            timeout=120,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raw = exc.stdout or ""
        out = raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else raw
        return (False, "simctl install timed out after 120 seconds", out)
    if res.returncode != 0:
        return (False, f"simctl install exited {res.returncode}", res.stdout or "")
    return (True, "", res.stdout or "")


def _finalize_test_result(
    test_name: str,
    rc: int,
    output: str,
    elapsed: float,
) -> tuple[str, bool, str, str, float]:
    if rc == 124:
        return (test_name, False, "timed out after 600 seconds", output, elapsed)
    if rc != 0:
        return (test_name, False, f"exited {rc}", output, elapsed)
    ok, reason = verify_test_summary(test_name, output)
    return (test_name, ok, reason, output, elapsed)


def _run_bundle_smoke(
    device_id: str,
    app_path: Path,
) -> tuple[str, bool, str, str, float]:
    """Install and launch one representative app by bundle ID."""
    t0 = time.monotonic()
    test_name = app_path.name.removesuffix(".app")
    bundle_id, err = _read_bundle_id(app_path)
    if bundle_id is None:
        return (test_name, False, err, "", time.monotonic() - t0)

    installed, install_err, install_out = _simctl_install_bundle(device_id, app_path)
    if not installed:
        return (test_name, False, install_err, install_out, time.monotonic() - t0)

    env = os.environ.copy()
    env["SIMCTL_CHILD_GTEST_COLOR"] = "no"
    output = ""
    rc = 0
    try:
        for attempt in range(1, 4):
            try:
                res = subprocess.run(
                    [
                        "xcrun",
                        "simctl",
                        "launch",
                        "--console-pty",
                        device_id,
                        bundle_id,
                    ],
                    env=env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    errors="replace",
                    timeout=600,
                    check=False,
                )
                output = res.stdout or ""
                rc = res.returncode
            except subprocess.TimeoutExpired as exc:
                raw = exc.stdout or ""
                output = (
                    raw.decode("utf-8", errors="replace")
                    if isinstance(raw, bytes)
                    else raw
                )
                output += "\nTest timed out after 600 seconds.\n"
                rc = 124
                break

            retry_reason = _bundle_launch_retry_reason(test_name, rc, output)
            if not retry_reason or attempt >= 3:
                break

            _emit(
                f"::warning::Attempt {attempt}/3: {retry_reason}; "
                "reinstalling and retrying in 3s..."
            )
            if output.strip():
                _emit(f"::group::Attempt {attempt}/3 output for {test_name}")
                _emit(output.rstrip("\n"))
                _emit("::endgroup::")
            _simctl_cleanup_bundle(device_id, bundle_id)
            time.sleep(3)
            installed, install_err, install_out = _simctl_install_bundle(
                device_id, app_path
            )
            if not installed:
                return (
                    test_name,
                    False,
                    install_err,
                    install_out,
                    time.monotonic() - t0,
                )
    finally:
        _simctl_cleanup_bundle(device_id, bundle_id)

    return _finalize_test_result(test_name, rc, output, time.monotonic() - t0)


def _run_one(
    device_id: str,
    work_root: Path,
    app_path: Path,
) -> tuple[str, bool, str, str, float]:
    t0 = time.monotonic()
    test_name = app_path.name.removesuffix(".app")
    binary_path = (app_path / test_name).resolve()
    if not binary_path.is_file():
        return (test_name, False, f"missing binary {binary_path}", "", 0.0)

    # Mirror the original simctl retry rule: retry only when the simulator
    # returns exit 0 with no complete summary and no GTest failure marker
    # (transient spawn output truncation). Never retry assertion failures,
    # crashes, non-zero exits, or timeouts.
    output = ""
    rc = 0
    for attempt in range(1, 4):
        work_dir = work_root / f"{test_name}_attempt_{attempt}"
        shutil.rmtree(work_dir, ignore_errors=True)
        work_dir.mkdir(parents=True, exist_ok=True)

        env = os.environ.copy()
        env["SIMCTL_CHILD_GTEST_COLOR"] = "no"
        env["SIMCTL_CHILD_TMPDIR"] = str(work_dir)
        env["SIMCTL_CHILD_HOME"] = str(work_dir)

        try:
            res = subprocess.run(
                ["xcrun", "simctl", "spawn", device_id, str(binary_path)],
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                errors="replace",
                timeout=600,
                check=False,
            )
            output = res.stdout or ""
            rc = res.returncode
        except subprocess.TimeoutExpired as exc:
            raw = exc.stdout or ""
            output = (
                raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else raw
            )
            output += "\nTest timed out after 600 seconds.\n"
            rc = 124
        finally:
            shutil.rmtree(work_dir, ignore_errors=True)

        if (
            rc == 0
            and not has_complete_summary(test_name, output)
            and not has_gtest_failures(output)
            and attempt < 3
        ):
            _emit(
                f"::warning::Attempt {attempt}/3: {test_name} exited 0 "
                "without a complete test summary; retrying in 3s..."
            )
            if output.strip():
                _emit(f"::group::Attempt {attempt}/3 output for {test_name}")
                _emit(output.rstrip("\n"))
                _emit("::endgroup::")
            time.sleep(3)
            continue
        break

    return _finalize_test_result(test_name, rc, output, time.monotonic() - t0)


def main(argv: list[str]) -> int:
    if len(argv) != 5:
        _emit("Usage: run_ios_tests.py <device_id> <build_dir> <runner_temp> <nproc>")
        return 2

    device_id, build_dir_arg, runner_temp_arg, nproc_arg = argv[1:]
    workers = max(1, int(nproc_arg))
    build_bin_dir = Path(build_dir_arg) / "bin"
    app_paths = sorted(p for p in build_bin_dir.glob("*_test.app") if p.is_dir())
    if not app_paths:
        _emit("::error::No iOS test apps were discovered")
        return 1

    smoke_app = _select_bundle_smoke_app(app_paths)
    parallel_apps: list[Path] = []
    serial_apps: list[Path] = []
    for app_path in app_paths:
        if app_path == smoke_app:
            continue
        if app_path.name.removesuffix(".app") in _SERIAL_ONLY:
            serial_apps.append(app_path)
        else:
            parallel_apps.append(app_path)

    parallel_apps.sort(
        key=lambda p: (
            -_SLOW_PRIORITY.get(p.name.removesuffix(".app"), 0),
            p.name,
        )
    )

    work_root = Path(runner_temp_arg) / "ios_sim_work"
    work_root.mkdir(parents=True, exist_ok=True)

    total = len(app_paths)
    _emit(
        f"Running 1 iOS bundle install/launch smoke test ({smoke_app.name}) "
        f"and {total - 1} tests via simctl spawn "
        f"(parallel={workers}, serial_only={len(serial_apps)})..."
    )
    passed_tests: set[str] = set()
    failed_tests: list[str] = []

    def record_result(result: tuple[str, bool, str, str, float]) -> None:
        test_name, ok, reason, output, elapsed = result
        if ok:
            passed_tests.add(test_name)
        else:
            failed_tests.append(test_name)
        completed = len(passed_tests) + len(failed_tests)
        if ok:
            _emit(f"  [{completed}/{total}] PASS {test_name} ({elapsed:.1f}s)")
        else:
            _emit(
                f"::group::FAIL [{completed}/{total}] {test_name} "
                f"({elapsed:.1f}s): {reason}"
            )
            _emit(output.rstrip("\n"))
            _emit("::endgroup::")

    record_result(_run_bundle_smoke(device_id, smoke_app))

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
        futures = [
            executor.submit(_run_one, device_id, work_root, ap) for ap in parallel_apps
        ]
        for fut in concurrent.futures.as_completed(futures):
            record_result(fut.result())

    for ap in serial_apps:
        record_result(_run_one(device_id, work_root, ap))

    _emit(f"Test summary: {len(passed_tests)}/{total} passed")
    if failed_tests:
        _emit(f"::error::Failed tests: {' '.join(failed_tests)}")
        return 1
    missing_required = [t for t in REQUIRED_DISKANN_COUNTS if t not in passed_tests]
    if missing_required:
        _emit(
            "::error::Required DiskAnn tests did not complete successfully: "
            f"{' '.join(missing_required)}"
        )
        return 1
    if len(passed_tests) != total:
        _emit(
            f"::error::Only {len(passed_tests)}/{total} iOS tests completed successfully"
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
