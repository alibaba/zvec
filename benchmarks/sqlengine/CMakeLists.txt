include(${PROJECT_ROOT_DIR}/cmake/bazel.cmake)
include(${PROJECT_ROOT_DIR}/cmake/option.cmake)

if(APPLE)
  set(SQLENGINE_BENCH_APPLE_LIBS
    -framework CoreFoundation
    -framework CoreGraphics
    -framework CoreData
    -framework CoreText
    -framework Security
    -framework Foundation
    -Wl,-U,_MallocExtension_ReleaseFreeMemory
    -Wl,-U,_ProfilerStart
    -Wl,-U,_ProfilerStop
    -Wl,-U,_RegisterThriftProtocol
  )
endif()

cc_binary(
  NAME sqlengine_bench STRICT PACKED
  SRCS
    bench_common.cc
    workloads.cc
    main.cc
  LIBS
    zvec
    zvec_core
    zvec_ailego
    sparsehash
    gflags
    roaring
    rocksdb
    ${CMAKE_THREAD_LIBS_INIT}
    ${CMAKE_DL_LIBS}
  INCS
    .
    ${PROJECT_ROOT_DIR}/src
    ${PROJECT_ROOT_DIR}/src/db
    ${PROJECT_ROOT_DIR}/src/db/common
  LDFLAGS ${SQLENGINE_BENCH_APPLE_LIBS}
)

# Keep core index/metric registries and RTTI in the benchmark executable.
if(MSVC)
  target_compile_definitions(sqlengine_bench PRIVATE NOMINMAX)
  target_link_options(sqlengine_bench PRIVATE
    "/WHOLEARCHIVE:$<TARGET_FILE:zvec_core>")
elseif(APPLE)
  target_link_options(sqlengine_bench PRIVATE
    "-Wl,-force_load,$<TARGET_FILE:zvec_core>")
else()
  target_link_options(sqlengine_bench PRIVATE
    "-Wl,--whole-archive,$<TARGET_FILE:zvec_core>,--no-whole-archive")
endif()
