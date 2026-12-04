include(${PROJECT_ROOT_DIR}/cmake/bazel.cmake)
include(${PROJECT_ROOT_DIR}/cmake/option.cmake)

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
