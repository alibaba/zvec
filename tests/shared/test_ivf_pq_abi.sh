#!/usr/bin/env bash
# Copyright 2025-present the zvec project
# SPDX-License-Identifier: Apache-2.0
#
# Build zvec_shared in both checkouts first. Example from the PR checkout:
# bash tests/shared/test_ivf_pq_abi.sh ../base/src/include ../base/build/lib build/lib
set -euo pipefail
if [[ $# != 3 ]]; then
    echo "usage: $0 OLD_INCLUDE OLD_LIB_DIR NEW_LIB_DIR" >&2
    exit 2
fi

case "$(uname -s)" in
    Darwin) loader=DYLD_LIBRARY_PATH; lib=libzvec.dylib ;;
    Linux) loader=LD_LIBRARY_PATH; lib=libzvec.so ;;
    *) echo "This test requires macOS or Linux" >&2; exit 2 ;;
esac
for dir in "$2" "$3"; do
    [[ -f "$dir/$lib" ]] || { echo "Missing $dir/$lib" >&2; exit 2; }
done

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
# The client binary is identical in all four processes. Only the loaded
# library changes. Do not add the new checkout to the include search path.
"${CXX:-c++}" -std=c++17 -O2 -DZVEC_DB_USE_SHARED -DZVEC_AILEGO_USE_SHARED \
    -I"$1" "$(dirname "$0")/ivf_pq_abi_client.cc" -L"$2" -lzvec -o "$tmp/client"
env "$loader=$2" "$tmp/client" write "$tmp/old"
env "$loader=$3" "$tmp/client" read "$tmp/old"
# Check rollback even if the new library rejects the PQ8 schema.
status=0
env "$loader=$3" "$tmp/client" write "$tmp/new" || status=1
env "$loader=$2" "$tmp/client" read "$tmp/new" || status=1
exit "$status"
