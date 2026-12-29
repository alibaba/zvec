include(${PROJECT_ROOT_DIR}/cmake/bazel.cmake)
include(${PROJECT_ROOT_DIR}/cmake/option.cmake)

cc_library(
    NAME zvec_sqlengine STATIC STRICT EXCLUDE
    SRCS *.cc common/*.cc antlr/gen/*.cc parser/*.cc analyzer/*.cc executor/*.cc planner/*.cc planner/ops/*.cc planner/physical_rules/*.cc row_interpreter/*.cc
    LIBS zvec_index
         zvec_common
         antlr4
         Arrow::arrow_compute
    INCS . ${PROJECT_ROOT_DIR}/src
    VERSION "${PROXIMA_ZVEC_VERSION}"
  )
