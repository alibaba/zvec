
include(${PROJECT_ROOT_DIR}/cmake/bazel.cmake)
include(${PROJECT_ROOT_DIR}/cmake/option.cmake)

file(GLOB_RECURSE ALL_TEST_SRCS CONFIGURE_DEPENDS *_test.cc)

# Exercise the process-wide cache singleton contract when both a host and a
# component DSO embed zvec_ailego's static archive.  The storage layer relies
# on shared capacity/accounting state across those images.
if(WIN32 AND TARGET zvec_ailego_shared)
  cc_library(
    NAME cross_dso_buffer_pool_probe SHARED EXCLUDE STRICT
    SRCS buffer/cross_dso_buffer_pool_probe.cc
    LIBS zvec_ailego_shared
  )
elseif(NOT WIN32 AND NOT IOS AND NOT ANDROID)
  cc_library(
    NAME cross_dso_buffer_pool_probe SHARED EXCLUDE STRICT
    SRCS buffer/cross_dso_buffer_pool_probe.cc
    LIBS zvec_ailego
  )
endif()

if(TARGET cross_dso_buffer_pool_probe AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
  # Check shared state even when component methods bind to their own image.
  target_link_options(cross_dso_buffer_pool_probe PRIVATE
    "-Wl,-Bsymbolic-functions")
endif()

foreach(CC_SRCS ${ALL_TEST_SRCS})
  get_filename_component(CC_TARGET ${CC_SRCS} NAME_WE)
  # Linux AIO tests require a non-Android Linux host. Do not create empty test
  # binaries on other platforms: mobile CI rejects zero-test suites.
  if((NOT CMAKE_SYSTEM_NAME STREQUAL "Linux" OR ANDROID) AND
     (CC_TARGET STREQUAL "iouring_loader_test" OR
      CC_TARGET STREQUAL "vector_page_table_bypass_aio_test"))
    continue()
  endif()
  set(CC_TEST_LIBS zvec_ailego)
  if(CC_TARGET STREQUAL "cross_dso_buffer_pool_test")
    if(NOT TARGET cross_dso_buffer_pool_probe)
      continue()
    endif()
    if(WIN32)
      set(CC_TEST_LIBS zvec_ailego_shared)
    endif()
    list(APPEND CC_TEST_LIBS cross_dso_buffer_pool_probe)
  endif()
  cc_gtest(
    NAME ${CC_TARGET} STRICT
    LIBS ${CC_TEST_LIBS}
    SRCS ${CC_SRCS}
  )
  if(CC_TARGET STREQUAL "cross_dso_buffer_pool_test" AND
     CMAKE_SYSTEM_NAME STREQUAL "Linux")
    target_link_options(${CC_TARGET} PRIVATE "-Wl,--export-dynamic")
  endif()
  cc_test_suite(zvec_ailego ${CC_TARGET})
endforeach()
