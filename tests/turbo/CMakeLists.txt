include(${PROJECT_ROOT_DIR}/cmake/bazel.cmake)

file(GLOB_RECURSE ALL_TEST_SRCS CONFIGURE_DEPENDS *_test.cc)

get_target_property(BEAM_DEFINITIONS zvec_beam_config INTERFACE_COMPILE_DEFINITIONS)
if(NOT "ZVEC_BEAM_AVX512=1" IN_LIST BEAM_DEFINITIONS AND
   NOT "ZVEC_BEAM_NEON=1" IN_LIST BEAM_DEFINITIONS)
  list(REMOVE_ITEM ALL_TEST_SRCS "${CMAKE_CURRENT_SOURCE_DIR}/beam_test.cc")
endif()

foreach(CC_SRCS ${ALL_TEST_SRCS})
  get_filename_component(CC_TARGET ${CC_SRCS} NAME_WE)
  cc_gtest(
      NAME ${CC_TARGET}
      STRICT
      LIBS zvec_ailego core_framework core_metric core_quantizer zvec_turbo
      SRCS ${CC_SRCS}
      INCS . ${PROJECT_ROOT_DIR}/src/core/ ${PROJECT_ROOT_DIR}/src/turbo/
    )
endforeach()
