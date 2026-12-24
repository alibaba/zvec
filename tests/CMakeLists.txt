include(${PROJECT_ROOT_DIR}/cmake/bazel.cmake)
include(${PROJECT_ROOT_DIR}/cmake/option.cmake)

# TODO(windows): this is for test_util.h, should be removed
include_directories(${PROJECT_ROOT_DIR})

# Schedule slowest CTest targets first so parallel runs avoid tail stalls.
set(ZVEC_TEST_COST_collection_test 500)
set(ZVEC_TEST_COST_diskann_searcher_test 300)
set(ZVEC_TEST_COST_hnsw_sparse_streamer_test 250)
set(ZVEC_TEST_COST_optimize_recovery_test 200)
set(ZVEC_TEST_COST_segment_test 200)
set(ZVEC_TEST_COST_inverted_column_indexer_sequential_numbers_test 160)
set(ZVEC_TEST_COST_write_recovery_test 160)
set(ZVEC_TEST_COST_hnsw_turbo_index_test 140)
set(ZVEC_TEST_COST_flat_sparse_streamer_test 120)
set(ZVEC_TEST_COST_multi_chunk_cluster_test 120)
set(ZVEC_TEST_COST_readonly_close_test 100)
set(ZVEC_TEST_COST_concurrent_read_test 100)
set(ZVEC_TEST_COST_hnsw_streamer_test 100)
set(ZVEC_TEST_COST_flat_streamer_buffer_time_test 90)
set(ZVEC_TEST_COST_buffer_storage_write_test 90)
set(ZVEC_TEST_COST_forward_filter_collection_test 80)
set(ZVEC_TEST_COST_flat_sparse_searcher_test 80)

if(IOS)
    # Compile once per SDK and link the constructor directly into each test.
    add_library(zvec_ios_test_sandbox OBJECT EXCLUDE_FROM_ALL ios_test_sandbox.cc)
    set_target_properties(zvec_ios_test_sandbox PROPERTIES
        CXX_STANDARD ${CC_CXX_STANDARD}
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
    )
endif()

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
