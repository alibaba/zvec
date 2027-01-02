# LOCAL WORKAROUND (not part of the sqlite extension): RocksDB 8.1.1 omits <cstdint>;
# GCC >= 13 no longer includes it transitively.
if(NOT MSVC)
    add_compile_options("$<$<COMPILE_LANGUAGE:CXX>:SHELL:-include cstdint>")
endif()

set(ROCKSDB_SRC_DIR ${CMAKE_CURRENT_SOURCE_DIR}/rocksdb-8.1.1)
if (ANDROID)
    set(ROCKSDB_ANDROID_PATCH ${CMAKE_CURRENT_SOURCE_DIR}/rocksdb.android.patch)
    apply_patch_once("rocksdb_android_fix" "${ROCKSDB_SRC_DIR}" "${ROCKSDB_ANDROID_PATCH}")
    apply_patch_once("rocksdb_android_checkpoint" "${ROCKSDB_SRC_DIR}"
                     "${CMAKE_CURRENT_SOURCE_DIR}/rocksdb.android.checkpoint.patch")
elseif(IOS)
    # iOS-specific patch for endianness detection
    set(ROCKSDB_IOS_PATCH ${CMAKE_CURRENT_SOURCE_DIR}/rocksdb.ios.patch)
    apply_patch_once("rocksdb_ios_fix" "${ROCKSDB_SRC_DIR}" "${ROCKSDB_IOS_PATCH}")
    # iOS-specific options
    set(WITH_JNI OFF CACHE BOOL "Disable JNI for iOS" FORCE)
    set(WITH_GFLAGS OFF CACHE BOOL "Disable gflags for iOS" FORCE)
    # Define OS_MACOSX for iOS to disable O_DIRECT and enable Apple-specific code paths
    add_definitions(-DOS_MACOSX)
    # Apple Clang for arm64 always supports CRC32 intrinsics (__ARM_FEATURE_CRC32 is
    # always defined), but may reject the GCC-style -march=armv8-a+crc+crypto flag
    # (especially for the simulator target). Pre-set the cache variable so RocksDB's
    # CHECK_C_COMPILER_FLAG is skipped and crc32c_arm64.cc is included in the build.
    if(CMAKE_OSX_ARCHITECTURES MATCHES "arm64")
        set(HAS_ARMV8_CRC ON CACHE INTERNAL "Force ARM CRC for iOS arm64")
    endif()
endif()
if(MSVC)
    # Adjust MSVC flags for sccache compatibility: /Zi -> /Z7 (embed debug info
    # in .obj, no shared .pdb), drop deprecated /d2Zi+ (default /Zo since VS 2015),
    # and split /Oxt -> /Ox /Ot so sccache does not misclassify them as input files.
    # For existing developer workspaces that already applied the legacy /Zi -> /Z7
    # patch, restore /Zi so apply_patch_once() can upgrade to the expanded patch.
    set(_rocksdb_cmake "${ROCKSDB_SRC_DIR}/CMakeLists.txt")
    if(EXISTS "${_rocksdb_cmake}")
        file(READ "${_rocksdb_cmake}" _rocksdb_cmake_content)
        if(_rocksdb_cmake_content MATCHES "/Z7 /nologo" AND _rocksdb_cmake_content MATCHES "/d2Zi\\+")
            string(REPLACE "/Z7 /nologo" "/Zi /nologo" _rocksdb_cmake_content "${_rocksdb_cmake_content}")
            file(WRITE "${_rocksdb_cmake}" "${_rocksdb_cmake_content}")
        endif()
        unset(_rocksdb_cmake_content)
    endif()
    unset(_rocksdb_cmake)
    set(ROCKSDB_WINDOWS_PATCH ${CMAKE_CURRENT_SOURCE_DIR}/rocksdb.windows.patch)
    apply_patch_once("rocksdb_windows_fix" "${ROCKSDB_SRC_DIR}" "${ROCKSDB_WINDOWS_PATCH}")
endif()

set(ROCKSDB_BUILD_SHARED OFF CACHE BOOL "Disable install in rocksdb" FORCE)

if(MSVC)
    if(ZVEC_USE_STATIC_CRT)
        set(WITH_MD_LIBRARY OFF CACHE BOOL "build rocksdb with MT to match project CRT" FORCE)
    else()
        set(WITH_MD_LIBRARY ON CACHE BOOL "build rocksdb with MD to match project CRT" FORCE)
    endif()
endif()

set(WITH_TESTS OFF CACHE BOOL "Disable testing in rocksdb" FORCE)
set(WITH_ALL_TESTS OFF CACHE BOOL "Build all test, rather than a small subset" FORCE)
set(WITH_BENCHMARK_TOOLS OFF CACHE BOOL "Disable benchmarks in rocksdb" FORCE)
set(WITH_CORE_TOOLS OFF CACHE BOOL "build with ldb and sst_dump" FORCE)
set(WITH_TOOLS OFF CACHE BOOL "build with tools" FORCE)
set(WITH_LZ4 ON CACHE BOOL "build with lz4" FORCE)
set(USE_RTTI ON CACHE BOOL "build with RTTI" FORCE)
set(WITH_TRACE_TOOLS OFF CACHE BOOL "Disable trace tools to reduce binary size" FORCE)
set(WITH_IOSTATS_CONTEXT OFF CACHE BOOL "Disable IO stats context to reduce binary size" FORCE)
set(WITH_PERF_CONTEXT OFF CACHE BOOL "Disable perf context to reduce binary size" FORCE)
set(WITH_WINDOWS_UTF8_FILENAMES ON CACHE BOOL "use UTF8 as characterset for opening files, regardles of the system code page" FORCE)
# TODO(windows): verify
set(ROCKSDB_SKIP_THIRDPARTY ON CACHE BOOL "skip thirdparty.inc" FORCE)
set(FAIL_ON_WARNINGS OFF CACHE BOOL "build with no Werror" FORCE)
set(PORTABLE ON CACHE BOOL "build a portable lib" FORCE)

set(lz4_INCLUDE_DIRS "${lz4_INCLUDE_DIR}" CACHE PATH "lz4 include directory" FORCE)
set(lz4_LIBRARIES "${lz4_LIBRARY}" CACHE FILEPATH "lz4 library" FORCE)
set(lz4_FOUND TRUE CACHE BOOL "lz4 found" FORCE)

# TODO(windows): may remove
if(NOT TARGET lz4::lz4)
    add_library(lz4::lz4 UNKNOWN IMPORTED GLOBAL)
    set_target_properties(lz4::lz4 PROPERTIES
        IMPORTED_LOCATION "${lz4_LIBRARY}"
        IMPORTED_LOCATION_DEBUG "${lz4_LIBRARY}"
        IMPORTED_LOCATION_RELEASE "${lz4_LIBRARY}"
        IMPORTED_LOCATION_MINSIZEREL "${lz4_LIBRARY}"
        IMPORTED_LOCATION_RELWITHDEBINFO "${lz4_LIBRARY}"
        INTERFACE_INCLUDE_DIRECTORIES "${lz4_INCLUDE_DIR}"
        INTERFACE_SYSTEM_INCLUDE_DIRECTORIES "${lz4_INCLUDE_DIR}"
    )
    add_dependencies(lz4::lz4 Lz4.BUILD)
endif()

set(_SAVED_CMAKE_ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_ARCHIVE_OUTPUT_DIRECTORY})
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY ${EXTERNAL_LIB_DIR})
# thirdparty/ builds with -Os for size, but RocksDB sits on hot paths
# (insert id-map, inverted-index scans) where -Os costs up to ~20%.
# Restore the Release defaults for this subtree to match upstream main.
if(MSVC)
    string(REPLACE "/O1" "/O2" CMAKE_C_FLAGS_RELEASE "${CMAKE_C_FLAGS_RELEASE}")
    string(REPLACE "/O1" "/O2" CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE}")
    string(REPLACE "/Ob1" "/Ob2" CMAKE_C_FLAGS_RELEASE "${CMAKE_C_FLAGS_RELEASE}")
    string(REPLACE "/Ob1" "/Ob2" CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE}")
else()
    set(CMAKE_C_FLAGS_RELEASE "-O3 -DNDEBUG")
    set(CMAKE_CXX_FLAGS_RELEASE "-O3 -DNDEBUG")
endif()
add_subdirectory(rocksdb-8.1.1)
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY ${_SAVED_CMAKE_ARCHIVE_OUTPUT_DIRECTORY})

unset(_SAVED_CMAKE_ARCHIVE_OUTPUT_DIRECTORY)

get_target_property(rocksdb_SOURCE_DIR rocksdb SOURCE_DIR)
set(ROCKSDB_INCLUDE_DIR ${rocksdb_SOURCE_DIR}/include)

target_include_directories(rocksdb SYSTEM PUBLIC $<BUILD_INTERFACE:${ROCKSDB_INCLUDE_DIR}>)
target_include_directories(rocksdb SYSTEM PRIVATE ${lz4_INCLUDE_DIR})
mark_target_includes_system(rocksdb)
add_dependencies(rocksdb Lz4.BUILD)
