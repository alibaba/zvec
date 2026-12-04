include(${PROJECT_ROOT_DIR}/cmake/bazel.cmake)
include(${PROJECT_ROOT_DIR}/cmake/option.cmake)

# core_utility and zvec_core compile these sources separately. Use Turbo's
# baseline for dispatch and its AVX2 options for the existing BlockHeap.
set(_turbo "${PROJECT_ROOT_DIR}/src/turbo")
set(_core_dirs "${CMAKE_CURRENT_SOURCE_DIR}" "${PROJECT_ROOT_DIR}/src/core")
get_directory_property(_baseline DIRECTORY "${_turbo}" DEFINITION TURBO_X86_BASELINE_OPTIONS)
if(_baseline)
  set_source_files_properties("${CMAKE_CURRENT_SOURCE_DIR}/graph_beam_policy.cc"
      DIRECTORY ${_core_dirs} PROPERTIES COMPILE_OPTIONS "${_baseline}")
endif()
if(AUTO_DETECT_ARCH AND NOT ANDROID)
  get_directory_property(_avx2 DIRECTORY "${_turbo}" DEFINITION TURBO_AVX2_OPTIONS)
  if(_avx2)
    set_source_files_properties("${CMAKE_CURRENT_SOURCE_DIR}/block_heap.cc"
        DIRECTORY ${_core_dirs} PROPERTIES COMPILE_OPTIONS "${_avx2}")
  endif()
endif()

if(NOT APPLE)
  set(CORE_UTILITY_LDFLAGS
      "-Wl,--exclude-libs,libparquet.a:libarrow.a:libarrow_bundled_dependencies.a")
endif()

cc_library(
    NAME core_utility 
    STATIC SHARED STRICT ALWAYS_LINK
    SRCS *.cc
    LIBS zvec_ailego core_framework zvec_turbo
    INCS . ${PROJECT_ROOT_DIR}/src/core
    LDFLAGS "${CORE_UTILITY_LDFLAGS}"
    VERSION "${PROXIMA_ZVEC_VERSION}"
  )
