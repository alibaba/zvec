"""Unit tests for the iOS Simulator bundle smoke helper in run_ios_tests.py."""

from __future__ import annotations

import plistlib
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import run_ios_tests

_GTEST_OK = (
    "[==========] 2 tests from 1 test suite ran. (5 ms total)\n[  PASSED  ] 2 tests.\n"
)


class RunIosBundleSmokeTest(unittest.TestCase):
    def test_select_bundle_smoke_app_prefers_fast_gtest(self) -> None:
        apps = [
            Path("c_api_test.app"),
            Path("collection_test.app"),
            Path("diskann_mobile_compat_test.app"),
            Path("vector_page_table_test.app"),
            Path("small_unit_test.app"),
        ]
        assert run_ios_tests._select_bundle_smoke_app(apps) == Path(
            "small_unit_test.app"
        )

    def test_select_bundle_smoke_app_falls_back_when_no_preferred(self) -> None:
        apps = [Path("collection_test.app"), Path("c_api_test.app")]
        assert run_ios_tests._select_bundle_smoke_app(apps) == Path("c_api_test.app")

    def test_read_bundle_id_valid_missing_and_invalid(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            app_dir = Path(tmp) / "sample_test.app"
            app_dir.mkdir()

            bundle_id, err = run_ios_tests._read_bundle_id(app_dir)
            assert bundle_id is None
            assert "missing Info.plist" in err

            plist_path = app_dir / "Info.plist"
            plist_path.write_bytes(b"not-a-plist")
            bundle_id, err = run_ios_tests._read_bundle_id(app_dir)
            assert bundle_id is None
            assert "failed to parse" in err

            plist_path.write_bytes(
                b'<?xml version="1.0" encoding="UTF-8"?>\n<plist><dict><key>broken</plist>'
            )
            bundle_id, err = run_ios_tests._read_bundle_id(app_dir)
            assert bundle_id is None
            assert "failed to parse" in err

            with plist_path.open("wb") as fh:
                plistlib.dump({"CFBundleIdentifier": "com.zvec.sample_test"}, fh)
            bundle_id, err = run_ios_tests._read_bundle_id(app_dir)
            assert bundle_id == "com.zvec.sample_test"
            assert err == ""

    def test_bundle_launch_retry_reason(self) -> None:
        assert run_ios_tests._bundle_launch_retry_reason(
            "sample_test", 1, "Application is unknown to FrontBoard"
        )
        frontboard_race = (
            _GTEST_OK
            + "domain=FBSOpenApplicationServiceErrorDomain, code=3\n"
            + "The process did launch, but has since exited or crashed.\n"
        )
        assert run_ios_tests._bundle_launch_retry_reason(
            "sample_test", 3, frontboard_race
        )
        # FrontBoard error with a `ran.` line but no non-zero `[  PASSED  ]`
        # line must not trigger retry.
        frontboard_missing_passed = (
            "[==========] 2 tests from 1 test suite ran. (5 ms total)\n"
            "domain=FBSOpenApplicationServiceErrorDomain, code=3\n"
            "The process did launch, but has since exited or crashed.\n"
        )
        assert not run_ios_tests._bundle_launch_retry_reason(
            "sample_test", 3, frontboard_missing_passed
        )
        gtest_fail = (
            "[==========] 2 tests from 1 test suite ran. (5 ms total)\n"
            "[  PASSED  ] 1 test.\n"
            "[  FAILED  ] 1 test, listed below:\n"
        )
        assert not run_ios_tests._bundle_launch_retry_reason(
            "sample_test", 1, gtest_fail
        )
        assert not run_ios_tests._bundle_launch_retry_reason(
            "sample_test", 3, gtest_fail
        )
        # Mixed GTest failure + FrontBoard error text must never trigger retry.
        assert not run_ios_tests._bundle_launch_retry_reason(
            "sample_test",
            1,
            gtest_fail + "Application is unknown to FrontBoard\n",
        )
        assert not run_ios_tests._bundle_launch_retry_reason(
            "sample_test",
            3,
            gtest_fail
            + "domain=FBSOpenApplicationServiceErrorDomain, code=3\n"
            + "The process did launch, but has since exited or crashed.\n",
        )

    def test_run_bundle_smoke_retries_frontboard_and_cleans_up(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            app_dir = Path(tmp) / "sample_test.app"
            app_dir.mkdir()
            with (app_dir / "Info.plist").open("wb") as fh:
                plistlib.dump({"CFBundleIdentifier": "com.zvec.sample_test"}, fh)

            calls: list[list[str]] = []
            launch_results = iter(
                [
                    subprocess.CompletedProcess(
                        [], 1, stdout="unknown to FrontBoard\n"
                    ),
                    subprocess.CompletedProcess([], 0, stdout=_GTEST_OK),
                ]
            )

            def fake_run(
                cmd: list[str], **_kwargs: object
            ) -> subprocess.CompletedProcess[str]:
                calls.append(cmd)
                if cmd[:3] == ["xcrun", "simctl", "launch"]:
                    return next(launch_results)
                return subprocess.CompletedProcess(cmd, 0, stdout="")

            with (
                mock.patch.object(
                    run_ios_tests.subprocess, "run", side_effect=fake_run
                ),
                mock.patch.object(run_ios_tests.time, "sleep"),
            ):
                name, ok, reason, _output, _elapsed = run_ios_tests._run_bundle_smoke(
                    "DEVICE-1", app_dir
                )

            assert name == "sample_test"
            assert ok
            assert reason == ""
            install_calls = [
                c for c in calls if c[:3] == ["xcrun", "simctl", "install"]
            ]
            launch_calls = [c for c in calls if c[:3] == ["xcrun", "simctl", "launch"]]
            uninstall_calls = [
                c for c in calls if c[:3] == ["xcrun", "simctl", "uninstall"]
            ]
            assert len(install_calls) == 2
            assert len(launch_calls) == 2
            assert launch_calls[0][-1] == "com.zvec.sample_test"
            assert len(uninstall_calls) == 2

    def test_run_bundle_smoke_fails_on_install_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            app_dir = Path(tmp) / "sample_test.app"
            app_dir.mkdir()
            with (app_dir / "Info.plist").open("wb") as fh:
                plistlib.dump({"CFBundleIdentifier": "com.zvec.sample_test"}, fh)

            with mock.patch.object(
                run_ios_tests.subprocess,
                "run",
                return_value=subprocess.CompletedProcess(
                    [], 2, stdout="Invalid Info.plist\n"
                ),
            ):
                _name, ok, reason, output, _elapsed = run_ios_tests._run_bundle_smoke(
                    "DEVICE-1", app_dir
                )

            assert not ok
            assert "simctl install exited 2" in reason
            assert "Invalid Info.plist" in output


if __name__ == "__main__":
    unittest.main()
