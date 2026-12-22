#!/usr/bin/env bash
# Build and verify the targets shared by the device and simulator CI builds.
set -euo pipefail

sdk=$1
build_dir=$2
sdk_path=$(xcrun --sdk "$sdk" --show-sdk-path)

if [[ "${ARROW_CACHE_HIT:-}" == "true" ]]; then
  arrow_arg="-DZVEC_PREBUILT_ARROW_DIR=$ARROW_CACHE_DIR"
else
  arrow_arg="-DZVEC_EXPORT_ARROW_DIR=$ARROW_CACHE_DIR"
fi

cmake -S . -B "$build_dir" -G Ninja \
  -DCMAKE_SYSTEM_NAME=iOS \
  -DCMAKE_OSX_DEPLOYMENT_TARGET=13.0 \
  -DCMAKE_OSX_ARCHITECTURES=arm64 \
  -DCMAKE_OSX_SYSROOT="$sdk_path" \
  -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_ZVEC_SHARED=OFF \
  -DBUILD_ZVEC_AILEGO_SHARED=OFF \
  -DBUILD_ZVEC_CORE_SHARED=OFF \
  -DBUILD_PYTHON_BINDINGS=OFF \
  -DBUILD_BENCHMARKS=OFF \
  -DBUILD_CPP_EXAMPLES=ON \
  -DENABLE_WERROR=ON \
  "$arrow_arg" \
  -DCMAKE_INSTALL_PREFIX="$PWD/$build_dir/install" \
  -DIOS=ON \
  -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
  -DCMAKE_C_COMPILER_LAUNCHER=ccache \
  -DCMAKE_CXX_COMPILER_LAUNCHER=ccache

cmake --build "$build_dir" --parallel "$NPROC"

if [[ "${BUILD_ONLY:-false}" != "true" ]]; then
  cmake --build "$build_dir" --target zvec_cpp_examples --parallel "$NPROC"
  for example in ailego-example core-example external-vector-example db-example; do
    example_binary="$build_dir/bin/$example.app/$example"
    if [[ ! -f "$example_binary" ]]; then
      echo "::error::Missing iOS example binary: $example_binary"
      exit 1
    fi
  done
fi

index_tests=(
  diskann_mobile_compat_test diskann_mobile_collection_test
  hnsw_rabitq_streamer_test ivf_rabitq_streamer_test
)
cmake --build "$build_dir" --target "${index_tests[@]}" --parallel "$NPROC"
for test_name in "${index_tests[@]}"; do
  test_app="$build_dir/bin/$test_name.app"
  if [[ ! -d "$test_app" ]]; then
    echo "::error::Missing required iOS index test app: $test_app"
    exit 1
  fi
done
