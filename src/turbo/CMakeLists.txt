# Copyright 2026-present the zvec project
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

include(${PROJECT_ROOT_DIR}/cmake/bazel.cmake)
include(${PROJECT_ROOT_DIR}/cmake/option.cmake)
include(CheckCXXSourceCompiles)
include(${PROJECT_ROOT_DIR}/cmake/batch_topk.cmake)
zvec_configure_batch_topk()

# HOST_ARCH is only populated by the shared AUTO_DETECT_ARCH path. Resolve the
# CMake target locally as well so Turbo's ARM dispatch also works for Android
# cross builds and explicitly selected architectures.
set(_TURBO_TARGET_ARCH "${HOST_ARCH}")
if(NOT _TURBO_TARGET_ARCH)
  string(TOLOWER "${CMAKE_SYSTEM_PROCESSOR}" _TURBO_SYSTEM_PROCESSOR)
  if(_TURBO_SYSTEM_PROCESSOR MATCHES "^(x86_64|amd64|x64)$")
    set(_TURBO_TARGET_ARCH x64)
  elseif(_TURBO_SYSTEM_PROCESSOR MATCHES "^(i[3-6]86|x86)$")
    set(_TURBO_TARGET_ARCH x86)
  elseif(_TURBO_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64)$")
    set(_TURBO_TARGET_ARCH arm64)
  elseif(_TURBO_SYSTEM_PROCESSOR MATCHES "^(arm|armv7|armv7-a|armv7l)$")
    set(_TURBO_TARGET_ARCH arm)
  else()
    set(_TURBO_TARGET_ARCH unknown)
  endif()
endif()

if(NOT ANDROID AND AUTO_DETECT_ARCH AND
   _TURBO_TARGET_ARCH MATCHES "^(x86|x64)$")
  setup_compiler_march_for_x86(
    TURBO_MARCH_FLAG_SSE2
    TURBO_MARCH_FLAG_AVX2
    TURBO_MARCH_FLAG_AVX512
    TURBO_MARCH_FLAG_AVX512FP16)
  # Sparse FP32 uses SSE4 instructions, unlike the dense SSE2 kernels.
  set(TURBO_SPARSE_MARCH_FLAG_SSE "${TURBO_MARCH_FLAG_SSE2}")
  # kSSE2 is gated by SSE2 at runtime. Keep these translation units at
  # that exact baseline so auto-vectorized scalar tails cannot acquire
  # instructions from the broader corei7 profile returned above.
  if(MSVC AND _TURBO_TARGET_ARCH STREQUAL "x86")
    set(TURBO_MARCH_FLAG_SSE2 "/arch:SSE2")
  elseif(NOT MSVC)
    if(_TURBO_TARGET_ARCH STREQUAL "x64")
      set(TURBO_MARCH_FLAG_SSE2 "-march=x86-64")
    else()
      set(TURBO_MARCH_FLAG_SSE2 "-march=i686 -msse2")
    endif()
  endif()
endif()

set(ZVEC_TURBO_ARM_FP16_SUPPORTED OFF)
set(TURBO_MARCH_FLAG_NEON_FP16 "")
if(NOT IOS AND NOT MSVC AND (AUTO_DETECT_ARCH OR ANDROID) AND
   _TURBO_TARGET_ARCH MATCHES "^(arm|arm64)$")
  # Keep this probe local to Turbo: only its neon_fp16 distance kernels need
  # FEAT_FP16, while the plain NEON kernels (which widen to FP32) and the
  # sparse kernels keep their own feature gates.
  # Android is kept even though build_android.sh sets AUTO_DETECT_ARCH=OFF:
  # that switch guards the host-oriented march detection, while this probe
  # runs against the actual (cross) target toolchain.
  # No fallback march is injected on probe failure: armv8-a is already the
  # aarch64 default, and forcing it onto 32-bit arm targets would be wrong.
  set(_TURBO_SAVED_CMAKE_REQUIRED_FLAGS "${CMAKE_REQUIRED_FLAGS}")
  set(CMAKE_REQUIRED_FLAGS
    "${_TURBO_SAVED_CMAKE_REQUIRED_FLAGS} -march=armv8.2-a+fp16")
  check_cxx_source_compiles([=[
    #include <arm_neon.h>
    #if !defined(__aarch64__)
    #error "AArch64 target required"
    #endif
    #if !defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    #error "ARM FP16 vector arithmetic macro missing"
    #endif
    int main() {
      float16x8_t value = vdupq_n_f16(1.0f);
      value = vfmaq_f16(value, value, value);
      return vgetq_lane_u16(vreinterpretq_u16_f16(value), 0) == 0;
    }
  ]=] ZVEC_TURBO_COMPILER_SUPPORTS_ARM_FP16)
  set(CMAKE_REQUIRED_FLAGS "${_TURBO_SAVED_CMAKE_REQUIRED_FLAGS}")

  if(ZVEC_TURBO_COMPILER_SUPPORTS_ARM_FP16)
    set(TURBO_MARCH_FLAG_NEON_FP16 "-march=armv8.2-a+fp16")
    set(ZVEC_TURBO_ARM_FP16_SUPPORTED ON)
  endif()

  message(STATUS
    "turbo: NEON FP16 march flag: ${TURBO_MARCH_FLAG_NEON_FP16}, "
    "native kernels: ${ZVEC_TURBO_ARM_FP16_SUPPORTED}")
endif()

file(GLOB_RECURSE ALL_SRCS CONFIGURE_DEPENDS *.cc *.c *.h)

# Preserve the reference scanner's rounding boundaries in the fused scorer.
# These options supplement the per-source SIMD architecture flags below.
if(NOT MSVC)
  set_property(SOURCE
    distance/avx512/quantized_graph/quantized_graph_kernels_avx512.cc
    APPEND PROPERTY COMPILE_OPTIONS -ffp-contract=off)
endif()

# Set per-file compile flags for SIMD sources.
# set_source_files_properties is directory-scoped, so it must be called in the
# same directory that adds the sources to a target (i.e. here, not in a
# subdirectory).
if(NOT ANDROID AND AUTO_DETECT_ARCH AND
   _TURBO_TARGET_ARCH MATCHES "^(x86|x64)$")
    # Compile sparse dispatch at the target baseline. Advertise the kernels
    # separately: compiling dispatch with the strongest ISA can emit illegal
    # instructions before the runtime CPU check on older machines.
    configure_simd_kernel(
        distance/sparse/sparse_inner_product_fp32_sse.cc
        distance/sparse/sparse_inner_product_fp32_dispatch.cc
        "${TURBO_SPARSE_MARCH_FLAG_SSE}" "
        #include <zvec/ailego/internal/platform.h>
        #if !defined(__SSE4_1__)
        #error Kernel ISA unavailable
        #endif
        int main() { return 0; }"
        ZVEC_TURBO_SPARSE_HAVE_SSE4)
    configure_simd_kernel(
        distance/sparse/sparse_inner_product_fp16_avx.cc
        distance/sparse/sparse_inner_product_fp16_dispatch.cc
        "${TURBO_MARCH_FLAG_AVX2}" "
        #include <zvec/ailego/internal/platform.h>
        #if !defined(__AVX__)
        #error Kernel ISA unavailable
        #endif
        int main() { return 0; }"
        ZVEC_TURBO_SPARSE_HAVE_AVX)
    configure_simd_kernel(
        distance/sparse/sparse_inner_product_fp16_avx512fp16.cc
        distance/sparse/sparse_inner_product_fp16_dispatch.cc
        "${TURBO_MARCH_FLAG_AVX512FP16}" "
        #include <zvec/ailego/internal/platform.h>
        #if !defined(__AVX512FP16__)
        #error Kernel ISA unavailable
        #endif
        int main() { return 0; }"
        ZVEC_TURBO_SPARSE_HAVE_AVX512FP16)

    # SSE2
    file(GLOB_RECURSE SSE2_SRCS
        ${CMAKE_CURRENT_SOURCE_DIR}/distance/sse2/*.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/rotate/sse2/*.cc
    )
    set_source_files_properties(
        ${SSE2_SRCS}
        PROPERTIES
        COMPILE_FLAGS "${TURBO_MARCH_FLAG_SSE2}"
    )

    # AVX2
    file(GLOB_RECURSE AVX2_SRCS ${CMAKE_CURRENT_SOURCE_DIR}/distance/avx2/*.cc)
    set_source_files_properties(
        ${AVX2_SRCS}
        PROPERTIES
        COMPILE_FLAGS "${TURBO_MARCH_FLAG_AVX2}"
    )

    # AVX512-FP16
    file(GLOB_RECURSE AVX512FP16_SRCS
        ${CMAKE_CURRENT_SOURCE_DIR}/distance/avx512_fp16/*.cc
    )
    set_source_files_properties(
        ${AVX512FP16_SRCS}
        PROPERTIES
        COMPILE_FLAGS "${TURBO_MARCH_FLAG_AVX512FP16}"
    )

    # AVX512
    file(GLOB_RECURSE AVX512_SRCS
        ${CMAKE_CURRENT_SOURCE_DIR}/conversion/avx512/*.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/distance/avx512_vnni/*.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/distance/avx512/*.cc
    )
    set_source_files_properties(
        ${AVX512_SRCS}
        PROPERTIES
        COMPILE_FLAGS "${TURBO_MARCH_FLAG_AVX512}"
    )

    # These INT8 kernels promise AVX2 or AVX512F+BW, not the full feature set of
    # the CPU model selected above. In particular, icelake-server lets Clang
    # fuse madd+add into VNNI, which older AVX512BW CPUs cannot execute.
    if(NOT MSVC)
      set(_TURBO_X86_BASE "-march=x86-64")
      if(_TURBO_TARGET_ARCH STREQUAL "x86")
        set(_TURBO_X86_BASE "-march=i686")
      endif()
      file(GLOB AVX2_RECORD_INT8_SRCS
          ${CMAKE_CURRENT_SOURCE_DIR}/distance/avx2/record_quantized_int8/*.cc)
      file(GLOB AVX512_RECORD_INT8_SRCS
          ${CMAKE_CURRENT_SOURCE_DIR}/distance/avx512/record_quantized_int8/*.cc)
      set_source_files_properties(distance/avx2/raw_int8/distance.cc
          ${AVX2_RECORD_INT8_SRCS}
          PROPERTIES COMPILE_FLAGS "${_TURBO_X86_BASE} -mavx2")
      set_source_files_properties(distance/avx512/raw_int8/distance.cc
          ${AVX512_RECORD_INT8_SRCS}
          PROPERTIES COMPILE_FLAGS "${_TURBO_X86_BASE} -mavx512f -mavx512bw")
      # Match quantized_graph_avx512_available() even on builds targeting Ice Lake.
      set_source_files_properties(
          distance/avx512/quantized_graph/quantized_graph_kernels_avx512.cc
          PROPERTIES COMPILE_FLAGS "${_TURBO_X86_BASE} -mavx512f -mavx512bw -mavx512dq -mavx512vl -mfma -mf16c")
    endif()
endif()

if(NOT IOS AND NOT MSVC AND (AUTO_DETECT_ARCH OR ANDROID) AND
   _TURBO_TARGET_ARCH MATCHES "^(arm|arm64)$")
    file(GLOB_RECURSE NEON_FP16_SRCS
        ${CMAKE_CURRENT_SOURCE_DIR}/distance/neon_fp16/*.cc)
    set_source_files_properties(
        ${NEON_FP16_SRCS}
        PROPERTIES
        COMPILE_FLAGS "${TURBO_MARCH_FLAG_NEON_FP16}"
    )
endif()

# Use the compiler-target probe, including macOS cross builds. These kernels
# must not inherit extra ISA features from a host CPU model flag.
if(ZVEC_TOPK_TARGET_X86)
    if(MSVC)
        set(_TURBO_INTERLEAVED_AVX2_FLAGS "/arch:AVX2")
    elseif(CMAKE_SIZEOF_VOID_P EQUAL 8)
        set(_TURBO_INTERLEAVED_AVX2_FLAGS "-march=x86-64 -mavx2 -mfma -mf16c")
    else()
        set(_TURBO_INTERLEAVED_AVX2_FLAGS "-march=i686 -mavx2 -mfma -mf16c")
    endif()
    set_source_files_properties(
        distance/avx2/interleaved_many_to_many.cc
        rotate/avx2/fht/fht.cc
        rotate/avx2/opq/opq.cc
        PROPERTIES COMPILE_FLAGS "${_TURBO_INTERLEAVED_AVX2_FLAGS}")
endif()

# Keep the AVX-512 kernels within the ISA promised by their dispatch gates.
if(ZVEC_TOPK_TARGET_X86)
    if(MSVC)
        set(_TURBO_INTERLEAVED_AVX512_FLAGS "/arch:AVX512")
    elseif(CMAKE_SIZEOF_VOID_P EQUAL 8)
        set(_TURBO_INTERLEAVED_AVX512_FLAGS "-march=x86-64 -mavx512f -mf16c")
    else()
        set(_TURBO_INTERLEAVED_AVX512_FLAGS "-march=i686 -mavx512f -mf16c")
    endif()
    set_source_files_properties(
        distance/avx512/interleaved_many_to_many.cc
        rotate/avx512/fht/fht.cc
        rotate/avx512/opq/opq.cc
        PROPERTIES COMPILE_FLAGS "${_TURBO_INTERLEAVED_AVX512_FLAGS}")
    if(NOT MSVC)
        # Match the original FMA contraction on OPQ's scalar tail.
        set_property(SOURCE rotate/avx512/opq/opq.cc
            APPEND PROPERTY COMPILE_OPTIONS -mfma)
    endif()
endif()

# The AVX2 and AVX-512 rotation kernels above use a baseline -march. Preserve
# the scheduling of the probed CPU models without enabling their additional
# instructions.
if(ZVEC_TOPK_TARGET_X86 AND NOT MSVC)
    foreach(_isa AVX2 AVX512)
        if(TURBO_MARCH_FLAG_${_isa} MATCHES "^-march=(.+)$")
            set(_rotate_tune "-mtune=${CMAKE_MATCH_1}")
            string(TOLOWER "${_isa}" _rotate_dir)
            set_property(SOURCE
                rotate/${_rotate_dir}/fht/fht.cc
                rotate/${_rotate_dir}/opq/opq.cc
                APPEND PROPERTY COMPILE_OPTIONS "${_rotate_tune}")
        endif()
    endforeach()
endif()

# The generic matrix kernel is compiled for the project's baseline. Enabling
# a wider ISA in these two files must not silently fuse a multiply and add
# that the baseline rounds separately. With an FMA baseline, inherit its FP
# contraction policy for the equivalent multiply/add expressions.
if(ZVEC_TOPK_TARGET_X86)
    unset(ZVEC_MATRIX_BASELINE_HAS_FMA CACHE)
    check_cxx_source_compiles([=[
        #if !defined(__FMA__) && !(defined(_MSC_VER) && defined(__AVX2__))
        #error Baseline has no FMA
        #endif
        int main() { return 0; }
    ]=] ZVEC_MATRIX_BASELINE_HAS_FMA)
    if(NOT ZVEC_MATRIX_BASELINE_HAS_FMA)
        if(MSVC)
            set(_matrix_contract_flag "/fp:strict")
        else()
            set(_matrix_contract_flag "-ffp-contract=off")
        endif()
        set_property(SOURCE distance/avx2/interleaved_many_to_many.cc
                            distance/avx512/interleaved_many_to_many.cc
                     APPEND PROPERTY COMPILE_OPTIONS ${_matrix_contract_flag})
    endif()
endif()

# The joint interleaved kernel uses baseline AArch64 NEON and FP32 arithmetic,
# including FP16-to-FP32 conversion; it does not require FEAT_FP16 arithmetic.
# Keep this translation unit at the ISA promised by its runtime dispatch gate.
if(NOT MSVC AND _TURBO_TARGET_ARCH STREQUAL "arm64" AND
   (NOT CMAKE_OSX_ARCHITECTURES OR CMAKE_OSX_ARCHITECTURES STREQUAL "arm64"))
    set_source_files_properties(distance/neon/interleaved_many_to_many.cc
        PROPERTIES COMPILE_FLAGS "-march=armv8-a")
endif()

set(_qg_native_source
  "${CMAKE_CURRENT_SOURCE_DIR}/distance/avx512_vnni/quantized_graph/quantized_graph_kernels.cc")
if(ZVEC_QUANTIZED_GRAPH_SUPPORTED)
  set_source_files_properties(${_qg_native_source} PROPERTIES
    COMPILE_FLAGS "-march=x86-64"
    COMPILE_OPTIONS "${ZVEC_QG_SEARCH_FLAGS}")
  set_source_files_properties(quantized_graph/quantized_graph_dispatch.cc
    PROPERTIES COMPILE_FLAGS "-march=x86-64")
else()
  list(REMOVE_ITEM ALL_SRCS ${_qg_native_source})
endif()

# Beams have the same ISA requirements as the BatchTopK kernels.
# Only the kernel sources get ISA flags. SearchHeap also needs to know which
# implementations were built, since it visits their concrete types in callers.
add_library(zvec_beam_config INTERFACE)
# SearchHeap rejects translation units that did not receive these definitions.
target_compile_definitions(zvec_beam_config INTERFACE ZVEC_BEAM_CONFIGURED=1)
get_source_file_property(_beam_baseline topk/batch_topk.cc COMPILE_OPTIONS)
if(_beam_baseline)
  set_source_files_properties(search_pool/beam.cc
    PROPERTIES COMPILE_OPTIONS "${_beam_baseline}")
endif()
# The NEON beams have been measured only on Apple silicon Macs. Other ARM
# targets, and builds without the BatchTopK NEON kernel, keep main's scalar
# pool.
if(CMAKE_SYSTEM_NAME STREQUAL "Darwin" AND ZVEC_TOPK_COMPILE_NEON AND
   ZVEC_BATCH_TOPK_HAVE_NEON)
  get_source_file_property(_flags topk/batch_topk_neon.cc COMPILE_FLAGS)
  if(NOT _flags)
    set(_flags "")
  endif()
  set_source_files_properties(search_pool/beam_neon.cc
    PROPERTIES COMPILE_FLAGS "${_flags}")
  target_compile_definitions(zvec_beam_config INTERFACE ZVEC_BEAM_NEON=1)
endif()
# x86 beams use AVX-512 only. CPUs without it, builds without the BatchTopK
# AVX-512 kernel and universal macOS builds keep main's pools.
if(ZVEC_TOPK_TARGET_X86 AND ZVEC_BATCH_TOPK_HAVE_AVX512)
  get_source_file_property(_flags topk/batch_topk_avx512.cc COMPILE_FLAGS)
  set_source_files_properties(search_pool/beam_avx512.cc
    PROPERTIES COMPILE_FLAGS "${_flags}")
  target_compile_definitions(zvec_beam_config INTERFACE ZVEC_BEAM_AVX512=1)
endif()

set(ZVEC_TURBO_DEFS)
if(ZVEC_ON_MUSL)
  list(APPEND ZVEC_TURBO_DEFS ZVEC_ON_MUSL)
endif()
if(ZVEC_TURBO_ARM_FP16_SUPPORTED)
    list(APPEND ZVEC_TURBO_DEFS ZVEC_HAVE_ARM_FP16_KERNEL=1)
endif()

set(ZVEC_TURBO_LIBRARY_OPTIONS)
if(WIN32 AND (BUILD_ZVEC_CORE_SHARED OR BUILD_ZVEC_SHARED))
  list(APPEND ZVEC_TURBO_LIBRARY_OPTIONS OBJECTS)
  if(BUILD_ZVEC_CORE_SHARED)
    list(APPEND ZVEC_TURBO_LIBRARY_OPTIONS
      EXPORT_DEF ZVEC_TURBO_BUILD_SHARED
    )
  endif()
endif()

set(ZVEC_TURBO_RABITQ_LIBS "")
if(RABITQ_SUPPORTED)
  # Share Eigen's ABI settings with RaBitQ when both are linked into zvec.
  list(APPEND ZVEC_TURBO_RABITQ_LIBS rabitqlib::fastscan)
endif()

cc_library(
    NAME zvec_turbo STATIC STRICT ALWAYS_LINK PACKED
    ${ZVEC_TURBO_LIBRARY_OPTIONS}
    SRCS ${ALL_SRCS}
    DEFS ${ZVEC_TURBO_DEFS}
    LIBS zvec_ailego zvec_beam_config ${ZVEC_TURBO_RABITQ_LIBS}
    INCS ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/distance ${PROJECT_ROOT_DIR}/src/include
)

# Eigen (header-only, shipped inside the RaBitQ third-party tree) backs the OPQ
# rotator only. It must be a SYSTEM include: INCS above maps to a plain
# target_include_directories, and STRICT turns Eigen's own warnings into errors.
set(TURBO_EIGEN_INC
    ${PROJECT_ROOT_DIR}/thirdparty/RaBitQ-Library/RaBitQ-Library-0.10.1/include)
foreach(_turbo_tgt zvec_turbo zvec_turbo_objects zvec_turbo_export_objects)
  if(TARGET ${_turbo_tgt})
    target_include_directories(${_turbo_tgt} SYSTEM PRIVATE ${TURBO_EIGEN_INC})
  endif()
endforeach()
