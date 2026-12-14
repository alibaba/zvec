"""Shared test summary verification for Android and iOS CI test runners."""

from __future__ import annotations

import re

REQUIRED_DISKANN_COUNTS: dict[str, int] = {
    "diskann_mobile_compat_test": 10,
    "diskann_mobile_collection_test": 4,
}

_GTEST_FAILED_RE = re.compile(r"^\[  FAILED  \]", re.MULTILINE)
_GTEST_ANY_RAN_RE = re.compile(
    r"^\[==========\]\s+[0-9]+ tests?\s+from\s+[0-9]+ test (suites?|cases?)\s+ran\.",
    re.MULTILINE,
)
_GTEST_NONEMPTY_RAN_RE = re.compile(
    r"^\[==========\]\s+[1-9][0-9]* tests?\s+from\s+[1-9][0-9]* test (suites?|cases?)\s+ran\.",
    re.MULTILINE,
)
_C_API_ANY_FAILED_RE = re.compile(r"^Failed: [0-9]+\s*$", re.MULTILINE)
_C_API_PASSED_RE = re.compile(r"^Passed: [1-9][0-9]*\s*$", re.MULTILINE)
_C_API_ZERO_FAILED_RE = re.compile(r"^Failed: 0\s*$", re.MULTILINE)


def has_gtest_failures(output: str) -> bool:
    """Return True if output contains any GTest [  FAILED  ] marker."""
    return _GTEST_FAILED_RE.search(output) is not None


def has_complete_summary(test_name: str, output: str) -> bool:
    """Return True if output contains a complete GTest or c_api_test summary."""
    if _GTEST_ANY_RAN_RE.search(output):
        return True
    # c_api_test uses a custom test framework (not GTest).
    return test_name == "c_api_test" and _C_API_ANY_FAILED_RE.search(output) is not None


def _verify_exact_gtest_count(expected: int, output: str) -> tuple[bool, str]:
    passed_pat = rf"^\[  PASSED  \]\s+{expected} tests?\.\s*$"
    if not re.search(passed_pat, output, re.MULTILINE):
        return (
            False,
            f"did not report required {expected}/{expected} passing tests",
        )
    ran_pat = (
        rf"^\[==========\]\s+{expected} tests?\s+from\s+"
        r"[1-9][0-9]* test (suites?|cases?)\s+ran\."
    )
    if not re.search(ran_pat, output, re.MULTILINE):
        return False, f"did not run exactly {expected} tests"
    # The required DiskAnn suite ran exactly N/N tests successfully.
    return True, ""


def verify_test_summary(test_name: str, output: str) -> tuple[bool, str]:
    """Validate test stdout/stderr against strict mobile CI pass criteria.

    Returns ``(passed, reason)``. Expects the caller to have already checked
    process timeout and zero exit status.
    """
    if has_gtest_failures(output):
        return False, "has failing tests"

    expected = REQUIRED_DISKANN_COUNTS.get(test_name)
    if expected is not None:
        return _verify_exact_gtest_count(expected, output)

    if _GTEST_NONEMPTY_RAN_RE.search(output):
        # A non-empty GTest suite completed without failures; skips are valid.
        return True, ""

    if (
        test_name == "c_api_test"
        and _C_API_PASSED_RE.search(output)
        and _C_API_ZERO_FAILED_RE.search(output)
    ):
        # c_api_test uses a custom test framework (not GTest).
        return True, ""

    return False, "produced no recognisable non-empty passing test summary"
