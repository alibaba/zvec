include(${PROJECT_ROOT_DIR}/cmake/bazel.cmake)
include(${PROJECT_ROOT_DIR}/cmake/option.cmake)

# TODO(windows): this is for test_util.h, should be removed
include_directories(${PROJECT_ROOT_DIR})

cc_directories(ailego)
cc_directories(db)
cc_directories(core)
cc_directories(turbo)
if(NOT IOS AND NOT ANDROID AND NOT CMAKE_CROSSCOMPILING)
    add_test(NAME turbo_isa_configuration
        COMMAND ${CMAKE_COMMAND}
            "-DTEST_ROOT=${CMAKE_CURRENT_BINARY_DIR}/turbo_isa_configuration"
            "-DTEST_GENERATOR=${CMAKE_GENERATOR}"
            "-DTEST_COMPILER=${CMAKE_CXX_COMPILER}"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/turbo_isa/run.cmake")
endif()
if(BUILD_ZVEC_SHARED AND NOT IOS AND NOT ANDROID)
    cc_directories(shared)
endif()
if(BUILD_C_BINDINGS)
    cc_directories(c)
endif()
