
include(${PROJECT_ROOT_DIR}/cmake/bazel.cmake)
include(${PROJECT_ROOT_DIR}/cmake/option.cmake)

file(GLOB_RECURSE ALL_TEST_SRCS CONFIGURE_DEPENDS *_test.cc)

foreach(CC_SRCS ${ALL_TEST_SRCS})
  get_filename_component(CC_TARGET ${CC_SRCS} NAME_WE)
  set(TEST_LIBS zvec_ailego core_framework core_utility)
  if(CC_TARGET STREQUAL "search_result_test")
    list(APPEND TEST_LIBS zvec_turbo)
  endif()
  cc_gtest(
    NAME ${CC_TARGET} STRICT
    LIBS ${TEST_LIBS}
    SRCS ${CC_SRCS}
    INCS . ${PROJECT_ROOT_DIR}/src/core/
  )
  cc_test_suite(zvec_ailego ${CC_TARGET})
endforeach()
