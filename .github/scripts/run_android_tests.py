"""Parallel Android Emulator test runner using batched ADB commands."""

from __future__ import annotations

import concurrent.futures
import re
import subprocess
import sys
import time
from pathlib import Path

from mobile_test_summary import REQUIRED_DISKANN_COUNTS, verify_test_summary

# Schedule known slowest tests first to minimize parallel tail latency.
_SLOW_PRIORITY: dict[str, int] = {
    "collection_test": 100,
    "segment_test": 95,
    "hnsw_sparse_streamer_test": 90,
    "fts_segment_publication_test": 85,
    "readonly_close_test": 80,
    "write_recovery_test": 75,
    "flat_streamer_buffer_time_test": 70,
    "hnsw_turbo_index_test": 65,
    "concurrent_read_test": 60,
    "optimize_recovery_test": 55,
    "multi_chunk_cluster_test": 50,
    "buffer_storage_write_test": 45,
    "hnsw_streamer_test": 40,
    "flat_sparse_streamer_test": 35,
    "inverted_column_indexer_sequential_numbers_test": 30,
}

_EXIT_CODE_RE = re.compile(r"EXIT_CODE=([0-9]+)")
_DEFAULT_WORKERS = 4


def _emit(message: str) -> None:
    sys.stdout.write(f"{message}\n")
    sys.stdout.flush()


def _run_one(
    device_test_dir: str,
    device_lib_dir: str,
    test_bin: Path,
) -> tuple[str, bool, str, str, float]:
    t0 = time.monotonic()
    test_name = test_bin.name
    device_path = f"{device_test_dir}/{test_name}"
    # Give each test its own working directory to avoid name collisions.
    work_dir = f"{device_test_dir}/workdir_{test_name}"

    push_proc = subprocess.run(
        ["adb", "push", str(test_bin), device_path],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    )
    if push_proc.returncode != 0:
        return (
            test_name,
            False,
            f"adb push failed (exit={push_proc.returncode})",
            push_proc.stdout or "",
            time.monotonic() - t0,
        )

    # Link/copy helper binaries into working directory so crash_recovery tests
    # (which fork+exec data_generator / collection_optimizer) can find them.
    # Use `if` inside the loop so a missing optional helper never makes the
    # loop exit non-zero and skip running the test.
    # GTEST_COLOR=no keeps the required summary machine-readable.
    shell_cmd = (
        f"mkdir -p {work_dir} && "
        f"for h in {device_test_dir}/data_generator {device_test_dir}/collection_optimizer; do "
        f'if [ -f "$h" ]; then ln -sf "$h" {work_dir}/ || cp "$h" {work_dir}/; fi; done && '
        f"chmod 755 {device_path} && "
        f"(cd {work_dir} && GTEST_COLOR=no LD_LIBRARY_PATH={device_lib_dir} {device_path} 2>&1); "
        f"rc=$?; rm -rf {device_path} {work_dir} 2>/dev/null || true; echo EXIT_CODE=$rc"
    )

    timed_out = False
    try:
        proc = subprocess.run(
            ["adb", "shell", shell_cmd],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
            timeout=600,
            check=False,
        )
        output = proc.stdout or ""
        adb_exit = proc.returncode
    except subprocess.TimeoutExpired as exc:
        timed_out = True
        raw = exc.stdout or ""
        output = (
            raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else raw
        )
        adb_exit = 124
        subprocess.run(
            [
                "adb",
                "shell",
                f"pkill -f {device_path}; rm -rf {device_path} {work_dir}",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )

    elapsed = time.monotonic() - t0
    output = output.replace("\r\n", "\n").replace("\r", "")
    matches = _EXIT_CODE_RE.findall(output)
    exit_code = int(matches[-1]) if matches else None
    clean_output = "\n".join(
        line for line in output.splitlines() if "EXIT_CODE=" not in line
    )

    if timed_out or adb_exit in (124, 137):
        passed, reason = False, "timed out after 600 seconds"
    elif adb_exit != 0:
        passed, reason = False, f"adb exit={adb_exit}"
    elif exit_code is None:
        passed, reason = False, "missing device exit code"
    elif exit_code != 0:
        passed, reason = False, f"exit={exit_code}"
    else:
        passed, reason = verify_test_summary(test_name, clean_output)

    return (test_name, passed, reason, clean_output, elapsed)


def main(argv: list[str]) -> int:
    if len(argv) < 4:
        _emit(
            "Usage: run_android_tests.py <device_test_dir> <device_lib_dir> <test_bin>..."
        )
        return 2

    device_test_dir = argv[1]
    device_lib_dir = argv[2]
    test_bins = [Path(arg) for arg in argv[3:]]
    test_bins.sort(key=lambda p: (-_SLOW_PRIORITY.get(p.name, 0), p.name))

    total = len(test_bins)
    workers = _DEFAULT_WORKERS
    _emit(f"Running {total} unit tests on emulator (parallel={workers})...")
    passed_tests: set[str] = set()
    failed_names: list[str] = []

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
        futures = [
            executor.submit(_run_one, device_test_dir, device_lib_dir, tb)
            for tb in test_bins
        ]
        for fut in concurrent.futures.as_completed(futures):
            test_name, ok, reason, out, elapsed = fut.result()
            if ok:
                passed_tests.add(test_name)
            else:
                failed_names.append(test_name)
            completed = len(passed_tests) + len(failed_names)
            if ok:
                _emit(f"  [{completed}/{total}] PASS {test_name} ({elapsed:.1f}s)")
            else:
                _emit(
                    f"::group::FAIL [{completed}/{total}] {test_name} "
                    f"({elapsed:.1f}s): {reason}"
                )
                _emit(out.rstrip("\n"))
                _emit("::endgroup::")

    _emit("")
    _emit("=" * 60)
    _emit(" Test Summary")
    _emit("=" * 60)
    _emit(f"  Total  : {total}")
    _emit(f"  Passed : {len(passed_tests)}")
    _emit(f"  Failed : {len(failed_names)}")
    if failed_names:
        _emit("\n  Failed tests:")
        for name in failed_names:
            _emit(f"    - {name}")
    _emit("=" * 60)

    missing_required = [t for t in REQUIRED_DISKANN_COUNTS if t not in passed_tests]
    if missing_required:
        _emit(
            "Required DiskAnn tests did not complete successfully: "
            f"{' '.join(missing_required)}"
        )
        return 1
    if len(passed_tests) != total or failed_names:
        _emit(f"Only {len(passed_tests)}/{total} Android tests completed successfully")
        return 1
    _emit("All tests passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
