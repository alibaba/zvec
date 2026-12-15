"""Unit tests for the shared Android/iOS test summary validator."""

from __future__ import annotations

import unittest

from mobile_test_summary import (
    has_complete_summary,
    has_gtest_failures,
    verify_test_summary,
)


class MobileTestSummaryTest(unittest.TestCase):
    def test_gtest_pass_with_skips(self) -> None:
        output = (
            "[==========] 5 tests from 2 test suites ran. (12 ms total)\n"
            "[  PASSED  ] 4 tests.\n"
            "[  SKIPPED ] 1 test.\n"
        )
        assert has_complete_summary("sample_test", output)
        assert not has_gtest_failures(output)
        assert verify_test_summary("sample_test", output) == (True, "")

    def test_gtest_failure_marker_rejected(self) -> None:
        output = (
            "[==========] 5 tests from 2 test suites ran. (12 ms total)\n"
            "[  PASSED  ] 4 tests.\n"
            "[  FAILED  ] 1 test, listed below:\n"
        )
        assert has_gtest_failures(output)
        ok, reason = verify_test_summary("sample_test", output)
        assert not ok
        assert "failing" in reason

    def test_gtest_zero_tests_rejected(self) -> None:
        output = (
            "[==========] 0 tests from 0 test suites ran. (0 ms total)\n"
            "[  PASSED  ] 0 tests.\n"
        )
        assert has_complete_summary("sample_test", output)
        ok, _ = verify_test_summary("sample_test", output)
        assert not ok

    def test_truncated_or_empty_output_rejected(self) -> None:
        for output in ("", "Running main() from gtest_main.cc\n", "garbage\n"):
            assert not has_complete_summary("sample_test", output)
            ok, _ = verify_test_summary("sample_test", output)
            assert not ok

    def test_diskann_exact_counts(self) -> None:
        compat_ok = (
            "[==========] 11 tests from 1 test suite ran. (50 ms total)\n"
            "[  PASSED  ] 11 tests.\n"
        )
        assert verify_test_summary("diskann_mobile_compat_test", compat_ok) == (
            True,
            "",
        )

        compat_short = (
            "[==========] 10 tests from 1 test suite ran. (50 ms total)\n"
            "[  PASSED  ] 10 tests.\n"
        )
        ok, reason = verify_test_summary("diskann_mobile_compat_test", compat_short)
        assert not ok
        assert "11/11" in reason

        coll_skipped = (
            "[==========] 5 tests from 1 test suite ran. (50 ms total)\n"
            "[  PASSED  ] 4 tests.\n"
            "[  SKIPPED ] 1 test.\n"
        )
        ok, reason = verify_test_summary("diskann_mobile_collection_test", coll_skipped)
        assert not ok
        assert "4" in reason

    def test_c_api_custom_summary(self) -> None:
        c_ok = "Passed: 42\nFailed: 0\n"
        c_fail = "Passed: 41\nFailed: 1\n"
        c_empty = "Passed: 0\nFailed: 0\n"

        assert has_complete_summary("c_api_test", c_ok)
        assert has_complete_summary("c_api_test", c_fail)
        assert verify_test_summary("c_api_test", c_ok) == (True, "")
        assert not verify_test_summary("c_api_test", c_fail)[0]
        assert not verify_test_summary("c_api_test", c_empty)[0]
        # Non-c_api_test binaries must not accept the custom C API summary format.
        assert not verify_test_summary("other_test", c_ok)[0]


if __name__ == "__main__":
    unittest.main()
