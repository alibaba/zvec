"""Check whether the target index has the complete wheel set for this build."""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import subprocess
import sys
from pathlib import Path
from urllib.request import Request, urlopen

from packaging.utils import InvalidWheelFilename, parse_wheel_filename
from packaging.version import Version

logger = logging.getLogger(__name__)


def wheel_builds(filename: str, version: Version) -> set[str]:
    try:
        project, wheel_version, _, tags = parse_wheel_filename(filename)
    except InvalidWheelFilename:
        return set()
    if project != "zvec" or wheel_version != version:
        return set()

    builds = set()
    for tag in tags:
        interpreter = tag.interpreter
        if tag.abi == f"{interpreter}t":
            interpreter = tag.abi
        elif tag.abi not in {interpreter, "abi3"}:
            continue
        platform = re.sub(
            r"^(manylinux|musllinux|macosx)_\d+_\d+_", r"\1_", tag.platform
        )
        platform = re.sub(r"^manylinux(?:1|2010|2014)_", "manylinux_", platform)
        builds.add(f"{interpreter}-{platform}")
    return builds


def registry_builds(index_url: str, version: Version) -> set[str]:
    request = Request(
        f"{index_url.rstrip('/')}/zvec/",
        headers={"Accept": "application/vnd.pypi.simple.v1+json"},
    )
    try:
        with urlopen(request, timeout=15) as response:
            files = json.load(response)["files"]
    except (OSError, ValueError, KeyError) as exc:
        logger.warning("Could not check %s: %s", index_url, exc)
        return set()

    builds = set()
    for file in files:
        if file.get("yanked", False) is False:
            builds.update(wheel_builds(file["filename"], version))
    return builds


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index-url", required=True)
    parser.add_argument("--only", default="")
    args = parser.parse_args()

    scm_version = subprocess.check_output(
        [sys.executable, "-m", "setuptools_scm"], text=True
    ).strip()
    version = Version(scm_version)
    command = [sys.executable, "-m", "cibuildwheel", "--print-build-identifiers"]
    if args.only:
        command.extend(["--only", args.only])
    expected = set(subprocess.check_output(command, text=True).split())
    if not expected:
        sys.exit("cibuildwheel returned no build identifiers")

    missing = expected - registry_builds(args.index_url, version)
    with Path(os.environ["GITHUB_OUTPUT"]).open("a", encoding="utf-8") as output:
        print(f"version={version}", file=output)
        print(f"published={str(not missing).lower()}", file=output)
    if missing:
        logger.info("Missing from %s: %s", args.index_url, ", ".join(sorted(missing)))
    else:
        logger.info("All wheels for zvec==%s are on %s", version, args.index_url)


if __name__ == "__main__":
    main()
