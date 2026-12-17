#!/usr/bin/env python3
"""Header-hygiene guard for the public C++ API under ``src/include/zvec``.

The stable C++ API is ``zvec/db/*.h`` (plus ``zvec/c_api.h`` for C), and it is
the only part of ``src/include`` that installs.  The rest -- ``zvec/core/**``,
``zvec/ailego/**``, ``zvec/turbo/**`` -- is an advanced, unstable surface that
stays in the build tree: public to a source-tree consumer and to nothing else.
This script keeps the stable surface from silently absorbing engine internals,
the way ``ARROW_INSTALL_ALL_HEADERS`` does for Apache Arrow and the explicit
``install(FILES ...)`` whitelist does for LevelDB.

The stable closure is engine-free: the three headers it used to need from
``zvec/core`` and ``zvec/ailego`` now live under ``zvec/detail/``, a neutral
home both the stable API and the engine may include without inverting the layer
order.  Their old paths remain as shims so engine code keeps compiling, but the
shims are not in the closure, so no package installs ``zvec/core/**``,
``zvec/ailego/**`` or ``zvec/turbo/**`` at all.  Rule 6 fails if that regresses.

Checks
------
1. ``zvec/db/*.h`` must not include an internal header (``*_internal.h``) nor
   anything from the engine directories (``zvec/core/**``, ``zvec/ailego/**``,
   ``zvec/turbo/**``).
2. Every non-``zvec/db`` include reached from ``zvec/db/*.h`` must appear in
   ``ALLOWED_STABLE_DEPS``, so new cross-layer dependencies need a reviewed
   allowlist change.
3. Every shipped header must carry the project license -- either the full Apache
   boilerplate or a short ``SPDX-License-Identifier: Apache-2.0`` line -- and an
   include guard (``#pragma once`` or ``#ifndef``).
4. The transitive include budget of the entry headers must stay within
   ``BUDGETS``, turning physical-design regressions into a number in CI.
5. With ``--compile-check``: every ``zvec/db/*.h`` must compile on its own with
   only ``src/include`` on the include path, i.e. it is self-contained and needs
   no internal header directory.  Skipped gracefully when no C++ compiler is
   available.
6. The stable API's transitive include closure must be fully listed in
   ``ALLOWED_STABLE_DEPS`` / ``INDIRECT_STABLE_DEPS``, and must contain no
   engine header.  That closure *is* the minimal installable SDK header set, so
   an unlisted member means a trimmed install would ship headers that do not
   compile.  The measured footprint is reported on every run.
7. ``cmake/zvec_public_headers.cmake`` -- the manifest CMake actually installs --
   must list exactly that closure, so the install rules cannot drift from the
   include graph.

Run from the repository root::

    python3 scripts/check_public_headers.py [--verbose] [--compile-check]

``--write-install-manifest`` rewrites ``cmake/zvec_public_headers.cmake`` from the
computed closure; use it after changing a public header, then review the diff.

Exit status is 0 when every check passes and 1 otherwise.
"""

from __future__ import annotations

import argparse
import os
import posixpath
import re
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Iterable, Sequence
from pathlib import Path

INCLUDE_ROOT = Path("src/include")
STABLE_PREFIX = "zvec/db/"

# What counts as a header.  Keep in sync with ``ENGINE_SUFFIXES`` in
# scripts/generate_export_whitelist.py and the ``FILES_MATCHING`` patterns in
# cmake/bazel.cmake: all three decide "is this file part of the published
# surface".  A narrower set here than there means a ``.hxx`` in the stable
# closure is invisible to rules 1-7 while every install rule still expects it --
# the manifest would omit a header the package needs, and the only symptom would
# be an indirect "installed 97, expected 98" in CI.
HEADER_SUFFIXES = frozenset({".h", ".hpp", ".hxx"})

# Entry points of the published API.  ``zvec/db/**`` is the stable C++ surface;
# ``c_api.h`` is the stable C surface; ``export.h`` carries the visibility macro
# both of them use.
STABLE_ENTRIES: tuple[str, ...] = ("zvec/c_api.h", "zvec/export.h")

# Installed headers that are part of the C API and therefore also have to
# compile in C, not only in C++ (rule 5).
C_API_HEADERS: tuple[str, ...] = ("zvec/c_api.h",)

# CMake install manifest; must equal the stable closure (rule 7).
INSTALL_MANIFEST = Path("cmake/zvec_public_headers.cmake")
MANIFEST_VAR = "ZVEC_STABLE_PUBLIC_HEADERS"

# Non-zvec/db includes the stable API may depend on, with the reason each one is
# currently unavoidable.  Keep this list short.  Every entry is either a
# top-level zvec header or lives under zvec/detail/ -- none of them is an engine
# header, so a default package carries no zvec/core, zvec/ailego or zvec/turbo.
ALLOWED_STABLE_DEPS: dict[str, str] = {
    "zvec/export.h": "ZVEC_API visibility macro",
    "zvec/detail/index_defaults.h": (
        "leaf header (<cstdint> only) providing default index knobs"
    ),
    "zvec/detail/expected.hpp": "backs Result<T> = tl::expected<T, Status>",
    "zvec/detail/float_helper.h": (
        "zvec::ailego::Float16 in Doc::Value; the namespace is part of the ABI, "
        "only the header path moved"
    ),
}

# Headers the allowlisted ones drag in transitively.  Users never include these
# directly, but a trimmed SDK install must still ship them or the stable headers
# stop compiling.  Kept separate so a *direct* db -> engine edge stays reviewable.
#
# Currently empty: every allowlisted header is a leaf.  ailego/internal/platform.h
# and the four ailego string headers used to live here, until the Status message
# formatting, the GlobalConfig singleton and the Float16 storage guard were made
# self-contained and the stable closure moved into zvec/detail/.  Nothing outside
# zvec/db and zvec/detail is reached indirectly any more; an entry reappearing here
# means a new cross-layer edge and needs review.
INDIRECT_STABLE_DEPS: dict[str, str] = {}

# Transitive-include budget for the headers a typical user includes, as
# (max headers, max total lines).  Values leave a little headroom over the
# measured baseline; tighten them after each cleanup.
BUDGETS: dict[str, tuple[int, int]] = {
    "zvec/db/status.h": (4, 3200),
    "zvec/db/index_params.h": (7, 4500),
    "zvec/db/doc.h": (10, 5600),
    "zvec/db/query.h": (13, 6200),
    "zvec/db/collection.h": (17, 6500),
}

# Upper bound for the whole installable stable surface (rule 6).  Measured
# baseline is 18 headers / ~11.1k lines; the headroom absorbs small additions
# and is re-based when an upstream merge legitimately grows the surface, so
# that the ratchet keeps firing on regressions rather than on routine churn.
INSTALL_FOOTPRINT_BUDGET: tuple[int, int] = (19, 11500)

# Vendored third-party headers shipped as-is; they keep their upstream license.
THIRD_PARTY_HEADERS: frozenset[str] = frozenset(
    {
        "zvec/ailego/buffer/concurrentqueue.h",  # moodycamel (BSD-2)
        "zvec/detail/expected.hpp",  # tl::expected (Boost SL 1.0)
    }
)

# Either spelling states the same license.  Most of the tree carries the full
# Apache boilerplate; some engine headers declare it with the short SPDX
# identifier instead.  Accepting both keeps rule 3 about "is this file licensed"
# rather than "is it licensed in the older of two house styles", so an unrelated
# engine header does not have to be rewritten to satisfy a public-API check.
LICENSE_MARKERS = (
    "Licensed under the Apache License, Version 2.0",
    "SPDX-License-Identifier: Apache-2.0",
)
INCLUDE_RE = re.compile(r"""^\s*#\s*include\s*[<"]([^">]+)[">]""", re.MULTILINE)
GUARD_RE = re.compile(r"^\s*#\s*ifndef\s+\S+", re.MULTILINE)
# Everything under these directories is the advanced engine surface.  The stable
# API may not reach any of it, directly or transitively (rules 1 and 6).
FORBIDDEN_PREFIXES: tuple[str, ...] = (
    "zvec/core/",
    "zvec/ailego/",
    "zvec/turbo/",
)


def _out(message: str = "") -> None:
    sys.stdout.write(f"{message}\n")


def _read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def _scan_headers() -> list[str]:
    """Include-root-relative paths of every shipped header, sorted."""
    headers = [
        path.relative_to(INCLUDE_ROOT).as_posix()
        for path in INCLUDE_ROOT.rglob("*")
        if path.suffix in HEADER_SUFFIXES and path.is_file()
    ]
    return sorted(headers)


def _resolve(base: str, include: str, known: frozenset[str]) -> str | None:
    """Map an ``#include`` spelling onto an include-root-relative path.

    Two spellings can carry ".." segments, and both are normalized lexically --
    with posixpath, not os.path, because these are slash-separated
    include-root paths on every host:

    * one relative to the including header, ``"../ailego/utility/
      string_helper.h"``, which resolves against that header's directory;
    * one relative to the include root, ``"<zvec/db/../ailego/utility/
      string_helper.h>"``, which prefixing with the including directory would
      turn into a path that does not exist.

    ``as_posix`` keeps ".." and "." verbatim, so without the normalization
    either spelling silently drops out of the dependency graph: the source tree
    still compiles, because the compiler resolves the path itself, while the
    installed SDK is missing the dependency.  A spelling that escapes the
    include root normalizes to something outside ``known`` and stays unresolved.
    """
    root_relative = posixpath.normpath(include)
    if root_relative in known:
        return root_relative
    from_includer = posixpath.normpath((Path(base).parent / include).as_posix())
    return from_includer if from_includer in known else None


def _direct_includes(rel: str, known: frozenset[str]) -> list[str]:
    text = _read_text(INCLUDE_ROOT / rel)
    return [
        resolved
        for resolved in (_resolve(rel, raw, known) for raw in INCLUDE_RE.findall(text))
        if resolved is not None
    ]


def check_stable_deps(
    headers: Sequence[str], known: frozenset[str], verbose: bool
) -> list[str]:
    """Rule 1 + 2: what the stable API is allowed to pull in."""
    errors: list[str] = []
    for rel in headers:
        if not rel.startswith(STABLE_PREFIX):
            continue
        for dep in _direct_includes(rel, known):
            # The internal-header test comes first on purpose.  A
            # ``zvec/db/xxx_internal.h`` sitting in the public include tree is
            # exactly the mistake this rule exists to catch, and the
            # stable-prefix skip below would wave it through -- into the install
            # closure as well, since rule 6 walks the same graph.  Matching on
            # the stem keeps ``.hpp`` / ``.hxx`` spellings covered.
            if Path(dep).stem.endswith("_internal"):
                errors.append(
                    f"{rel}: stable public header includes internal header {dep}"
                )
                continue
            if dep.startswith(STABLE_PREFIX):
                continue
            if dep.startswith(FORBIDDEN_PREFIXES):
                errors.append(
                    f"{rel}: stable public header includes engine header {dep}; "
                    f"hide it behind an opaque member or an internal header, or "
                    f"move it to zvec/detail/ if the stable API genuinely needs it"
                )
            elif dep not in ALLOWED_STABLE_DEPS:
                errors.append(
                    f"{rel}: unlisted dependency {dep}; add it to "
                    f"ALLOWED_STABLE_DEPS with a justification, or remove it"
                )
            elif verbose:
                _out(f"  allow {rel} -> {dep} ({ALLOWED_STABLE_DEPS[dep]})")
    return errors


def check_boilerplate(headers: Iterable[str]) -> list[str]:
    """Rule 3: license header and include guard on every shipped header."""
    errors: list[str] = []
    for rel in headers:
        if rel in THIRD_PARTY_HEADERS:
            continue
        text = _read_text(INCLUDE_ROOT / rel)
        if not any(marker in text[:2000] for marker in LICENSE_MARKERS):
            errors.append(
                f"{rel}: missing Apache-2.0 license header (full boilerplate "
                f"or SPDX-License-Identifier)"
            )
        if "#pragma once" not in text and GUARD_RE.search(text) is None:
            errors.append(f"{rel}: missing '#pragma once' or an include guard")
    return errors


def _closure(start: str, graph: dict[str, set[str]]) -> set[str]:
    seen: set[str] = set()
    stack = [start]
    while stack:
        current = stack.pop()
        if current in seen:
            continue
        seen.add(current)
        stack.extend(graph[current])
    return seen


def check_budgets(headers: Sequence[str]) -> tuple[list[str], list[str]]:
    """Rule 4: transitive include budget of the documented entry headers."""
    known = frozenset(headers)
    graph = {rel: set(_direct_includes(rel, known)) for rel in headers}

    errors: list[str] = []
    report: list[str] = []
    for rel, (max_headers, max_lines) in sorted(BUDGETS.items()):
        if rel not in known:
            errors.append(f"{rel}: budget entry no longer exists")
            continue
        closure = _closure(rel, graph)
        total_lines = sum(
            _read_text(INCLUDE_ROOT / member).count("\n") + 1 for member in closure
        )
        report.append(
            f"  {rel}: {len(closure)} headers, {total_lines} lines "
            f"(budget {max_headers}/{max_lines})"
        )
        if len(closure) > max_headers or total_lines > max_lines:
            errors.append(
                f"{rel}: transitive include budget exceeded: {len(closure)} "
                f"headers / {total_lines} lines (max {max_headers} / "
                f"{max_lines})"
            )
    return errors, report


def _stable_closure(headers: Sequence[str]) -> set[str]:
    """Every ``src/include`` header the published API transitively needs."""
    known = frozenset(headers)
    graph = {rel: set(_direct_includes(rel, known)) for rel in headers}
    closure: set[str] = set()
    for entry in headers:
        if entry.startswith(STABLE_PREFIX) or entry in STABLE_ENTRIES:
            closure |= _closure(entry, graph)
    return closure


def check_install_closure(
    headers: Sequence[str], verbose: bool
) -> tuple[list[str], list[str]]:
    """Rule 6: the stable API's include closure is the minimal SDK header set.

    The install rule ships exactly this closure -- an explicit manifest loop over
    ``cmake/zvec_public_headers.cmake``, not a directory copy -- so any member
    that is neither under ``zvec/db/`` nor allowlisted would silently disappear
    from the package and break compilation for SDK users.  List it with a reason
    instead.
    """
    closure = _stable_closure(headers)

    listed = set(ALLOWED_STABLE_DEPS) | set(INDIRECT_STABLE_DEPS) | set(STABLE_ENTRIES)
    errors: list[str] = []
    for member in sorted(closure):
        if member.startswith(STABLE_PREFIX) or member in listed:
            continue
        errors.append(
            f"{member}: reached from the stable API but not allowlisted; a "
            f"trimmed SDK install would omit it and break compilation. Add it "
            f"to ALLOWED_STABLE_DEPS or INDIRECT_STABLE_DEPS with a reason, or "
            f"remove the dependency"
        )
    for stale in sorted(listed - closure):
        if stale in headers:
            errors.append(
                f"{stale}: allowlisted but no longer reachable from the stable "
                f"API; drop the stale entry"
            )

    total_lines = sum(
        _read_text(INCLUDE_ROOT / member).count("\n") + 1 for member in closure
    )
    max_headers, max_lines = INSTALL_FOOTPRINT_BUDGET
    non_db = sorted(m for m in closure if not m.startswith(STABLE_PREFIX))
    engine = [m for m in non_db if m.startswith(FORBIDDEN_PREFIXES)]
    if engine:
        errors.append(
            "the stable closure reaches engine headers "
            f"({', '.join(engine)}); a default package must install nothing "
            "under zvec/core, zvec/ailego or zvec/turbo, so move whatever the "
            "stable API needs to zvec/detail/ instead"
        )
    report = [
        f"  installable stable surface: {len(closure)} headers, "
        f"{total_lines} lines (budget {max_headers}/{max_lines})",
        f"  of which outside zvec/db: {len(non_db)} "
        f"(engine headers: {len(engine)}; shipped headers total {len(headers)})",
    ]
    if verbose:
        for member in sorted(closure):
            if not member.startswith(STABLE_PREFIX):
                reason = (
                    ALLOWED_STABLE_DEPS.get(member)
                    or INDIRECT_STABLE_DEPS.get(member)
                    or "stable API entry point"
                )
                report.append(f"    {member}: {reason}")
    if len(closure) > max_headers or total_lines > max_lines:
        errors.append(
            f"installable stable surface exceeded budget: {len(closure)} headers "
            f"/ {total_lines} lines (max {max_headers} / {max_lines})"
        )
    return errors, report


MANIFEST_BLOCK_RE = re.compile(rf"set\(\s*{MANIFEST_VAR}(?P<body>.*?)\)", re.DOTALL)


def _parse_manifest() -> list[str] | None:
    """Headers listed in ``ZVEC_STABLE_PUBLIC_HEADERS``, or None if unreadable."""
    if not INSTALL_MANIFEST.is_file():
        return None
    match = MANIFEST_BLOCK_RE.search(_read_text(INSTALL_MANIFEST))
    if match is None:
        return None
    entries = []
    for raw_line in match.group("body").splitlines():
        entry = raw_line.split("#", 1)[0].strip()
        if entry:
            entries.append(entry)
    return entries


MANIFEST_TEMPLATE = """\
# Stable public API header manifest.  GENERATED -- do not edit by hand.
#
#   python3 scripts/check_public_headers.py --write-install-manifest
#
# This is the *transitive include closure* of the published C++/C API
# (zvec/db/**, zvec/c_api.h, zvec/export.h): the complete set of headers an SDK
# consumer needs to compile against libzvec and libzvec_c_api, and therefore the
# set CMake always installs.  scripts/check_public_headers.py recomputes the
# closure from the sources and fails when this list drifts.
#
# Paths are relative to src/include/.  The closure reaches no engine header
# (rule 6): the three zvec/detail/ entries are the only implementation detail it
# needs, and they deliberately live outside zvec/core, zvec/ailego and
# zvec/turbo.  This list is the complete installed header set: the engine
# directories are build-tree only, and no package carries them.
set(ZVEC_STABLE_PUBLIC_HEADERS
{entries}
)
"""


def _manifest_entries(closure: Iterable[str]) -> str:
    """Group the closure by top-level directory for a readable manifest."""
    order = {"top": 0, "db": 1, "core": 2, "ailego": 3, "turbo": 4}

    def group(header: str) -> str:
        parts = header.split("/")
        return parts[1] if len(parts) > 2 else "top"

    lines: list[str] = []
    previous: str | None = None
    for header in sorted(closure, key=lambda h: (order.get(group(h), 9), h)):
        current = group(header)
        if previous is not None and current != previous:
            lines.append("")
        lines.append(f"    {header}")
        previous = current
    return "\n".join(lines)


def write_install_manifest(headers: Sequence[str]) -> int:
    """Regenerate cmake/zvec_public_headers.cmake from the computed closure."""
    closure = _stable_closure(headers)
    INSTALL_MANIFEST.write_text(
        MANIFEST_TEMPLATE.format(entries=_manifest_entries(closure)),
        encoding="utf-8",
    )
    _out(f"wrote {INSTALL_MANIFEST}: {len(closure)} headers")
    return 0


def check_install_manifest(headers: Sequence[str]) -> tuple[list[str], list[str]]:
    """Rule 7: the CMake install manifest equals the computed closure."""
    listed = _parse_manifest()
    if listed is None:
        return (
            [
                f"{INSTALL_MANIFEST}: missing or has no set({MANIFEST_VAR} ...) "
                f"block; CMake would install an uncontrolled header set"
            ],
            [],
        )

    closure = _stable_closure(headers)
    manifest = set(listed)
    errors: list[str] = []
    for missing in sorted(closure - manifest):
        errors.append(
            f"{INSTALL_MANIFEST}: {missing} is required by the stable API but "
            f"not listed; the installed SDK would not compile"
        )
    for extra in sorted(manifest - closure):
        errors.append(
            f"{INSTALL_MANIFEST}: {extra} is listed but not reachable from the "
            f"stable API; drop it or move it behind an install option"
        )
    if len(listed) != len(manifest):
        errors.append(f"{INSTALL_MANIFEST}: {MANIFEST_VAR} contains duplicates")

    report = [
        f"  install manifest: {len(listed)} headers "
        + (
            f"(DRIFTS from the {len(closure)} header closure)"
            if errors
            else "(matches closure)"
        )
    ]
    return errors, report


def _candidates(*names: str) -> tuple[str, ...]:
    """Compiler search order, MSVC first on Windows.

    The released Windows SDK is an MSVC build, and the runners also carry
    MinGW, so a gcc-style candidate list silently checks the headers with a
    toolchain the package was not built with -- and the two disagree about more
    than spelling: MSVC has no ``__attribute__``, treats ``extern template``
    and dependent name lookup differently, and is stricter about a few things
    ``libstdc++`` lets through.  ``cl`` is on PATH only inside a developer
    environment, which the prebuilt workflow sets up with
    ``ilammy/msvc-dev-cmd``; anywhere else the search falls through to whatever
    is installed.
    """
    return ("cl", *names) if os.name == "nt" else names


def _find_compiler() -> str | None:
    """C++ compiler for the optional self-containment check."""
    override = os.environ.get("CXX")
    if override and shutil.which(override):
        return override
    for candidate in _candidates("c++", "g++", "clang++"):
        found = shutil.which(candidate)
        if found:
            return found
    return None


def _find_c_compiler() -> str | None:
    """C compiler, for checking ``zvec/c_api.h`` in the language it is written in."""
    override = os.environ.get("CC")
    if override and shutil.which(override):
        return override
    for candidate in _candidates("cc", "gcc", "clang"):
        found = shutil.which(candidate)
        if found:
            return found
    return None


def _is_msvc(compiler: str) -> bool:
    """True for ``cl``, whose command line shares no flags with gcc's."""
    return Path(compiler).stem.lower() == "cl"


# cl reports "<file>(<line>): error C2065: ...", gcc and clang report
# "<file>:<line>:<col>: error: ...".
ERROR_LINE_RE = re.compile(r"error:|error C\d+|fatal error", re.IGNORECASE)


def _compile_standalone(
    compiler: str, language: str, standard: str, header: str
) -> str | None:
    """Compile ``#include <header>`` as the only input; return an error or None.

    The language is pinned rather than left to the file extension, so one
    temporary name serves both the C++ and the C pass: ``-x`` on a gcc-style
    command line, ``/Tp`` and ``/Tc`` on MSVC.  ``/Zs`` is MSVC's syntax-only
    mode, the counterpart of ``-fsyntax-only``.
    """
    with tempfile.TemporaryDirectory() as tmp:
        source = Path(tmp) / "header_self_containment.inc"
        source.write_text(f"#include <{header}>\nint main() {{ return 0; }}\n")
        argv = [compiler]
        if _is_msvc(compiler):
            # /utf-8: the headers carry non-ASCII prose, and without it cl
            # assumes the local code page and warns (C4819) on every file.
            argv += [
                "/nologo",
                "/Zs",
                "/utf-8",
                f"/std:{standard}",
                f"/I{INCLUDE_ROOT}",
            ]
            if language == "c++":
                argv.append("/EHsc")
            argv += ["/Tp" if language == "c++" else "/Tc", str(source)]
        else:
            argv += [
                "-x",
                language,
                f"-std={standard}",
                "-fsyntax-only",
                "-I",
                str(INCLUDE_ROOT),
                str(source),
            ]
        # encoding/errors are explicit: text=True alone decodes with the locale
        # codec, which on a Chinese Windows is GBK.  cl echoes the offending
        # source line, our headers are UTF-8, and the resulting
        # UnicodeDecodeError surfaces as stdout=None -- a report that names no
        # error at all.
        result = subprocess.run(
            argv,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
    if result.returncode == 0:
        return None
    # cl writes diagnostics to stdout, gcc and clang to stderr.
    output = f"{result.stderr}{result.stdout}"
    return next(
        (line for line in output.splitlines() if ERROR_LINE_RE.search(line)),
        output.strip()[:400],
    )


def check_self_contained(headers: Sequence[str]) -> list[str]:
    """Rule 5: every *installed* header compiles alone with only src/include.

    The install closure, not just ``zvec/db/**``.  ``zvec/c_api.h``,
    ``zvec/export.h`` and the three ``zvec/detail/`` headers ship too, and a
    header that only compiles because something else was included first is
    exactly what this rule exists to catch -- narrowing it to one directory
    leaves the headers a relocation creates unchecked, which is when they are
    newest and least exercised.

    ``zvec/c_api.h`` is also compiled as C.  That is the language every binding
    includes it in, and it accepts strictly less than C++: a default argument,
    an overload or a ``//``-only construct in a macro would pass the C++ sweep
    and break every C consumer.

    Both passes run through MSVC when it is the compiler in use, so on Windows
    the headers are checked by the toolchain that built the package.
    """
    compiler = _find_compiler()
    if compiler is None:
        _out("  self-containment compile check skipped: no C++ compiler found")
        return []

    errors: list[str] = []
    closure = sorted(_stable_closure(headers))
    for rel in closure:
        error = _compile_standalone(compiler, "c++", "c++17", rel)
        if error:
            errors.append(f"{rel}: not self-contained as C++: {error}")

    checked_as_c = 0
    c_compiler = _find_c_compiler()
    if c_compiler is None:
        _out("  C self-containment check skipped: no C compiler found")
    else:
        for rel in C_API_HEADERS:
            checked_as_c += 1
            error = _compile_standalone(c_compiler, "c", "c11", rel)
            if error:
                errors.append(f"{rel}: not self-contained as C: {error}")

    _out(
        f"  self-containment compile check: {len(closure)} headers as C++ via "
        f"{compiler}, {checked_as_c} as C via {c_compiler or '(none)'}"
    )
    return errors


def self_test() -> int:
    """Regression checks for ``_resolve``, independent of the repository state.

    ``_resolve`` is what turns an ``#include`` spelling into an edge of the
    dependency graph, so a spelling it drops is an edge every rule below
    silently ignores -- the source tree still compiles, while the installed
    closure is missing a header.  These cases pin the relative-include
    handling, including both ".." spellings that used to be dropped: one
    relative to the including header and one relative to the include root.
    """
    known = frozenset(
        {
            "zvec/db/status.h",
            "zvec/ailego/utility/string_helper.h",
            "zvec/detail/expected.hpp",
        }
    )
    cases = [
        # (including header, spelling, expected include-root-relative path)
        ("zvec/db/status.h", "zvec/detail/expected.hpp", "zvec/detail/expected.hpp"),
        (
            "zvec/db/status.h",
            "../ailego/utility/string_helper.h",
            "zvec/ailego/utility/string_helper.h",
        ),
        (
            "zvec/db/config.h",
            "zvec/db/../ailego/utility/string_helper.h",
            "zvec/ailego/utility/string_helper.h",
        ),
        ("zvec/db/status.h", "./status.h", "zvec/db/status.h"),
        ("zvec/detail/expected.hpp", "../db/status.h", "zvec/db/status.h"),
        # Unresolvable spellings must stay out of the graph rather than leak in.
        ("zvec/db/status.h", "missing.h", None),
        ("zvec/db/status.h", "../../../etc/passwd", None),
        ("zvec/db/config.h", "zvec/db/../missing.h", None),
    ]
    failures = 0
    for base, include, expected in cases:
        actual = _resolve(base, include, known)
        if actual != expected:
            _out(
                f'  FAIL {base}: #include "{include}" resolved to {actual!r},'
                f" expected {expected!r}"
            )
            failures += 1
    if failures:
        _out(f"FAILED ({failures} include-resolver case(s))")
        return 1
    _out(f"OK: {len(cases)} include-resolver cases passed")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Check public C++ header hygiene under src/include/zvec."
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="also print allowlisted dependencies and per-header budgets",
    )
    parser.add_argument(
        "--compile-check",
        action="store_true",
        help="also verify each installed header compiles on its own, as C++ and "
        "(for zvec/c_api.h) as C",
    )
    parser.add_argument(
        "--write-install-manifest",
        action="store_true",
        help=f"rewrite {INSTALL_MANIFEST} from the computed closure and exit",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="run the include-resolver regression cases and exit",
    )
    args = parser.parse_args(argv)

    if args.self_test:
        return self_test()

    if not INCLUDE_ROOT.is_dir():
        sys.stderr.write(
            f"error: {INCLUDE_ROOT} not found; run from the repository root\n"
        )
        return 2

    headers = _scan_headers()
    if args.write_install_manifest:
        return write_install_manifest(headers)
    known = frozenset(headers)
    _out(f"public headers scanned: {len(headers)}")

    errors = check_stable_deps(headers, known, args.verbose)
    errors += check_boilerplate(headers)
    budget_errors, budget_report = check_budgets(headers)
    errors += budget_errors
    closure_errors, closure_report = check_install_closure(headers, args.verbose)
    errors += closure_errors
    manifest_errors, manifest_report = check_install_manifest(headers)
    errors += manifest_errors
    if args.compile_check:
        errors += check_self_contained(headers)

    _out("transitive include budget:")
    for line in budget_report:
        _out(line)
    _out("stable API install closure:")
    for line in closure_report:
        _out(line)
    for line in manifest_report:
        _out(line)

    if errors:
        _out(f"\nFAILED ({len(errors)} problem(s)):")
        for error in errors:
            _out(f"  - {error}")
        return 1

    _out("OK: public header hygiene checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
