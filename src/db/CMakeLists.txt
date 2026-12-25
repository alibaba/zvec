# Copyright 2025-present the zvec project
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

cc_directory(common)
cc_directory(index)
cc_directory(sqlengine)

file(GLOB_RECURSE ALL_DB_SRCS CONFIGURE_DEPENDS *.cc *.c *.h)

# Ensure bitpacked_simd_sse41.cc is compiled with SSE4.1 flag and
# bitpacked_simd_avx2.cc with AVX2 flag in the packed zvec target as well
# (they are also compiled separately in zvec_index).
if(NOT ANDROID AND AUTO_DETECT_ARCH)
    if(HOST_ARCH MATCHES "^(x86|x64)$")
        setup_compiler_march_for_x86(_DB_MARCH_SSE _DB_MARCH_AVX2 _DB_MARCH_AVX512 _DB_MARCH_AVX512FP16)
        set_source_files_properties(
            ${CMAKE_CURRENT_SOURCE_DIR}/index/column/fts_column/posting/bitpacked_simd_sse41.cc
            PROPERTIES COMPILE_FLAGS "${_DB_MARCH_SSE}"
        )
        set_source_files_properties(
            ${CMAKE_CURRENT_SOURCE_DIR}/index/column/fts_column/posting/bitpacked_simd_avx2.cc
            PROPERTIES COMPILE_FLAGS "${_DB_MARCH_AVX2}"
        )
    endif()
endif()

set(ZVEC_DB_LIBRARY_OPTIONS)
if(WIN32 AND BUILD_ZVEC_SHARED)
  list(APPEND ZVEC_DB_LIBRARY_OPTIONS
    OBJECTS
    EXPORT_DEF ZVEC_DB_BUILD_SHARED
  )
endif()

cc_library(
  NAME zvec STATIC STRICT SRCS_NO_GLOB PACKED ${ZVEC_DB_LIBRARY_OPTIONS}
  SRCS ${ALL_DB_SRCS}
  INCS . ${CMAKE_CURRENT_BINARY_DIR} ${PROJECT_ROOT_DIR}/src/core
  PUBINCS ${PROJECT_ROOT_DIR}/src/include/
  LIBS
    zvec_ailego
    zvec_core
    glog
    roaring
    rocksdb
    antlr4
    FastPFOR
    cppjieba
    lz4
    snowball
    Arrow::arrow_static
    Arrow::parquet_static
    Arrow::arrow_compute
    Arrow::arrow_acero
    utf8proc
  VERSION "${PROXIMA_ZVEC_VERSION}"
)

# Keep predicate comparisons precise in both the packed and standalone builds.
set_property(SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/sqlengine/row_interpreter/predicate.cc"
  TARGET_DIRECTORY zvec zvec_sqlengine APPEND PROPERTY COMPILE_OPTIONS
  "$<$<CXX_COMPILER_ID:Clang,AppleClang>:-ffp-model=precise>"
)
