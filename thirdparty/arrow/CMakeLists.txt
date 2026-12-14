set(ARROW_SRC_DIR ${CMAKE_CURRENT_SOURCE_DIR}/apache-arrow-21.0.0)

set(ZVEC_PREBUILT_ARROW_DIR "" CACHE PATH
    "Optional read-only prefix containing prebuilt Apache Arrow (include/ and lib/) matching this build")
set(ZVEC_EXPORT_ARROW_DIR "" CACHE PATH
    "Optional directory to receive a copy of Arrow's installed include/ and lib/ after building")

if(ZVEC_PREBUILT_ARROW_DIR AND ZVEC_EXPORT_ARROW_DIR)
    message(FATAL_ERROR
        "ZVEC_PREBUILT_ARROW_DIR and ZVEC_EXPORT_ARROW_DIR are mutually exclusive")
endif()

if(MSVC)
    set(_ARROW_LIB_PARQUET_NAME parquet_static.lib)
    set(_ARROW_LIB_ARROW_NAME arrow_static.lib)
    set(_ARROW_LIB_COMPUTE_NAME arrow_compute_static.lib)
    set(_ARROW_LIB_ACERO_NAME arrow_acero_static.lib)
    set(_ARROW_LIB_DEPENDS_NAME arrow_bundled_dependencies.lib)
else()
    set(_ARROW_LIB_PARQUET_NAME libparquet.a)
    set(_ARROW_LIB_ARROW_NAME libarrow.a)
    set(_ARROW_LIB_COMPUTE_NAME libarrow_compute.a)
    set(_ARROW_LIB_ACERO_NAME libarrow_acero.a)
    set(_ARROW_LIB_DEPENDS_NAME libarrow_bundled_dependencies.a)
endif()
set(_ARROW_LIB_NAMES
    "${_ARROW_LIB_PARQUET_NAME}"
    "${_ARROW_LIB_ARROW_NAME}"
    "${_ARROW_LIB_COMPUTE_NAME}"
    "${_ARROW_LIB_ACERO_NAME}"
    "${_ARROW_LIB_DEPENDS_NAME}"
)

if(ZVEC_PREBUILT_ARROW_DIR)
    # Read-only external Arrow prefix (for example, restored from CI cache
    # whose key already captures platform, compiler, SDK, CRT, patches, and
    # Arrow revision). Never mutate or register files here as build byproducts.
    file(TO_CMAKE_PATH "${ZVEC_PREBUILT_ARROW_DIR}" _ARROW_INSTALL_PREFIX)
    set(_ARROW_INC_DIR "${_ARROW_INSTALL_PREFIX}/include")
    set(_ARROW_LIB_DIR "${_ARROW_INSTALL_PREFIX}/lib")

    set(_ARROW_MISSING_FILES "")
    if(NOT EXISTS "${_ARROW_INC_DIR}/arrow/api.h")
        list(APPEND _ARROW_MISSING_FILES "${_ARROW_INC_DIR}/arrow/api.h")
    endif()
    foreach(_arrow_lib_name IN LISTS _ARROW_LIB_NAMES)
        if(NOT EXISTS "${_ARROW_LIB_DIR}/${_arrow_lib_name}")
            list(APPEND _ARROW_MISSING_FILES "${_ARROW_LIB_DIR}/${_arrow_lib_name}")
        endif()
    endforeach()
    unset(_arrow_lib_name)
    if(_ARROW_MISSING_FILES)
        string(JOIN "\n  " _arrow_missing_str ${_ARROW_MISSING_FILES})
        message(FATAL_ERROR
            "ZVEC_PREBUILT_ARROW_DIR (${_ARROW_INSTALL_PREFIX}) is missing required Apache Arrow artifacts:\n  ${_arrow_missing_str}")
    endif()
    unset(_ARROW_MISSING_FILES)

    set(LIB_PARQUET "${_ARROW_LIB_DIR}/${_ARROW_LIB_PARQUET_NAME}")
    set(LIB_ARROW "${_ARROW_LIB_DIR}/${_ARROW_LIB_ARROW_NAME}")
    set(LIB_COMPUTE "${_ARROW_LIB_DIR}/${_ARROW_LIB_COMPUTE_NAME}")
    set(LIB_ACERO "${_ARROW_LIB_DIR}/${_ARROW_LIB_ACERO_NAME}")
    set(LIB_ARROW_DEPENDS "${_ARROW_LIB_DIR}/${_ARROW_LIB_DEPENDS_NAME}")

    message(STATUS "Using prebuilt Apache Arrow from ${_ARROW_INSTALL_PREFIX}")
    add_custom_target(ARROW.BUILD)
else()
    if(ZVEC_EXPORT_ARROW_DIR)
        # Install into an Arrow-only build-local prefix so INSTALL_BYPRODUCTS
        # stay local (preventing `clean` from touching the exported directory)
        # and the exported copy contains only Arrow headers and libraries.
        set(_ARROW_INSTALL_PREFIX "${CMAKE_CURRENT_BINARY_DIR}/arrow/install")
        set(_ARROW_INC_DIR "${_ARROW_INSTALL_PREFIX}/include")
        set(_ARROW_LIB_DIR "${_ARROW_INSTALL_PREFIX}/lib")
    else()
        set(_ARROW_INSTALL_PREFIX "${EXTERNAL_BINARY_DIR}/usr/local")
        set(_ARROW_INC_DIR "${EXTERNAL_INC_DIR}")
        set(_ARROW_LIB_DIR "${EXTERNAL_LIB_DIR}")
    endif()
    file(MAKE_DIRECTORY "${_ARROW_INC_DIR}")
    file(MAKE_DIRECTORY "${_ARROW_LIB_DIR}")

    set(LIB_PARQUET "${_ARROW_LIB_DIR}/${_ARROW_LIB_PARQUET_NAME}")
    set(LIB_ARROW "${_ARROW_LIB_DIR}/${_ARROW_LIB_ARROW_NAME}")
    set(LIB_COMPUTE "${_ARROW_LIB_DIR}/${_ARROW_LIB_COMPUTE_NAME}")
    set(LIB_ACERO "${_ARROW_LIB_DIR}/${_ARROW_LIB_ACERO_NAME}")
    set(LIB_ARROW_DEPENDS "${_ARROW_LIB_DIR}/${_ARROW_LIB_DEPENDS_NAME}")

    if(ANDROID)
            set(ARROW_PATCH ${CMAKE_CURRENT_SOURCE_DIR}/arrow.android.patch)
            apply_patch_once("arrow_android_fix" "${ARROW_SRC_DIR}" "${ARROW_PATCH}")
    elseif(IOS)
            set(ARROW_IOS_PATCH ${CMAKE_CURRENT_SOURCE_DIR}/arrow.ios.patch)
            apply_patch_once("arrow_ios_fix" "${ARROW_SRC_DIR}" "${ARROW_IOS_PATCH}")
    elseif(ZVEC_ON_MUSL)
            set(ARROW_PATCH ${CMAKE_CURRENT_SOURCE_DIR}/arrow.patch)
            apply_patch_once("arrow_fix" "${ARROW_SRC_DIR}" "${ARROW_PATCH}")
            set(ARROW_ALPINE_PATCH ${CMAKE_CURRENT_SOURCE_DIR}/arrow.alpinelinux.patch)
            apply_patch_once("arrow_alpine_fix" "${ARROW_SRC_DIR}" "${ARROW_ALPINE_PATCH}")
    else()
            set(ARROW_PATCH ${CMAKE_CURRENT_SOURCE_DIR}/arrow.patch)
            apply_patch_once("arrow_fix" "${ARROW_SRC_DIR}" "${ARROW_PATCH}")
    endif()
    if(MSVC)
            set(ARROW_WIN_PATCH ${CMAKE_CURRENT_SOURCE_DIR}/arrow.windows.patch)
            apply_patch_once("arrow_windows_crt_fix" "${ARROW_SRC_DIR}" "${ARROW_WIN_PATCH}")
            if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(ARM64|arm64|aarch64)$")
                    set(ARROW_WIN_ARM64_PATCH ${CMAKE_CURRENT_SOURCE_DIR}/arrow.windows-arm64.patch)
                    apply_patch_once("arrow_windows_arm64_fix" "${ARROW_SRC_DIR}" "${ARROW_WIN_ARM64_PATCH}")
            endif()
    endif()
    # Trim unused compute kernels to reduce binary size (~14MB savings)
    set(ARROW_SLIM_COMPUTE_PATCH ${CMAKE_CURRENT_SOURCE_DIR}/arrow.slim_compute.patch)
    apply_patch_once("arrow_slim_compute" "${ARROW_SRC_DIR}" "${ARROW_SLIM_COMPUTE_PATCH}")

    include(ExternalProject)
    include(ProcessorCount)

    ProcessorCount(NPROC)

    set(ARROW_CMAKE_BUILD_TYPE "${CMAKE_BUILD_TYPE}")
    if(NOT ARROW_CMAKE_BUILD_TYPE)
        set(ARROW_CMAKE_BUILD_TYPE Release)
    endif()
    # Keep Arrow on the Release configuration: benchmarks showed that building
    # its compute kernels with -Os slows filter evaluation by ~8-10% while the
    # size saving is kept by the slim compute kernel set and gc-sections.

    # Pass -ffunction-sections -fdata-sections to Arrow so the linker can
    # perform fine-grained dead code elimination on Arrow objects.
    if(NOT MSVC)
        set(_ARROW_SIZE_FLAGS "-DCMAKE_C_FLAGS=-ffunction-sections -fdata-sections" "-DCMAKE_CXX_FLAGS=-ffunction-sections -fdata-sections")
    endif()

    # Inherit the parent CMake generator on fresh builds, but preserve an
    # existing Arrow build directory's cached generator so developers upgrading
    # existing workspaces (e.g., Ninja parent + legacy Unix Makefiles Arrow) do
    # not hit a CMake generator-mismatch error.
    set(_ARROW_EFFECTIVE_GENERATOR "${CMAKE_GENERATOR}")
    get_property(_ARROW_IS_MULTI_CONFIG GLOBAL PROPERTY GENERATOR_IS_MULTI_CONFIG)
    set(_ARROW_EXISTING_CACHE "${CMAKE_CURRENT_BINARY_DIR}/arrow/src/ARROW.BUILD-build/CMakeCache.txt")
    if(EXISTS "${_ARROW_EXISTING_CACHE}")
        file(STRINGS "${_ARROW_EXISTING_CACHE}" _ARROW_CACHED_GEN_LINE
            REGEX "^CMAKE_GENERATOR:INTERNAL=" LIMIT_COUNT 1)
        if(_ARROW_CACHED_GEN_LINE)
            string(REGEX REPLACE "^CMAKE_GENERATOR:INTERNAL=" "" _ARROW_CACHED_GEN "${_ARROW_CACHED_GEN_LINE}")
            if(_ARROW_CACHED_GEN AND NOT _ARROW_CACHED_GEN STREQUAL "${CMAKE_GENERATOR}")
                set(_ARROW_EFFECTIVE_GENERATOR "${_ARROW_CACHED_GEN}")
                if(_ARROW_CACHED_GEN MATCHES "Multi-Config|Visual Studio|Xcode")
                    set(_ARROW_IS_MULTI_CONFIG TRUE)
                else()
                    set(_ARROW_IS_MULTI_CONFIG FALSE)
                endif()
            endif()
            unset(_ARROW_CACHED_GEN)
        endif()
        unset(_ARROW_CACHED_GEN_LINE)
    endif()
    unset(_ARROW_EXISTING_CACHE)

    set(_ARROW_GENERATOR_ARGS "")
    if(_ARROW_EFFECTIVE_GENERATOR)
        set(_ARROW_GENERATOR_ARGS -G "${_ARROW_EFFECTIVE_GENERATOR}")
    endif()
    # Forward CMAKE_MAKE_PROGRAM and prepend its directory to PATH when
    # inheriting a Ninja generator (e.g., IDE builds supplying a private Ninja
    # binary not on PATH) so both Arrow and nested ExternalProjects (xsimd_ep,
    # etc.) can find ninja. Guard on Arrow using the same Ninja generator as the
    # parent so legacy Unix Makefiles build directories keep their own tool.
    set(_ARROW_MAKE_PROGRAM_ARGS "")
    set(_ARROW_NINJA_ENV_ARGS "")
    set(_ARROW_BUILD_ENV_PREFIX "")
    if(_ARROW_EFFECTIVE_GENERATOR STREQUAL "${CMAKE_GENERATOR}"
       AND _ARROW_EFFECTIVE_GENERATOR MATCHES "^Ninja"
       AND CMAKE_MAKE_PROGRAM)
        file(TO_CMAKE_PATH "${CMAKE_MAKE_PROGRAM}" _ARROW_MAKE_PROGRAM_NORM)
        set(_ARROW_MAKE_PROGRAM_ARGS "-DCMAKE_MAKE_PROGRAM=${_ARROW_MAKE_PROGRAM_NORM}")
        get_filename_component(_ARROW_NINJA_DIR "${_ARROW_MAKE_PROGRAM_NORM}" DIRECTORY)
        if(_ARROW_NINJA_DIR)
            set(_ARROW_NINJA_ENV_ARGS --modify "PATH=path_list_prepend:${_ARROW_NINJA_DIR}")
            set(_ARROW_BUILD_ENV_PREFIX "${CMAKE_COMMAND}" -E env ${_ARROW_NINJA_ENV_ARGS} --)
        endif()
        unset(_ARROW_MAKE_PROGRAM_NORM)
        unset(_ARROW_NINJA_DIR)
    endif()
    set(_ARROW_MULTI_CONFIG_CONFIGURE_ARGS "")
    set(_ARROW_CONFIG_ARGS "")
    if(_ARROW_IS_MULTI_CONFIG)
        # Arrow 21 writes arrow_bundled_dependencies.ar to a single path across
        # configurations, causing CMake generation conflicts on Ninja Multi-Config
        # unless configurations are restricted to ARROW_CMAKE_BUILD_TYPE.
        set(_ARROW_MULTI_CONFIG_CONFIGURE_ARGS "-DCMAKE_CONFIGURATION_TYPES=${ARROW_CMAKE_BUILD_TYPE}")
        set(_ARROW_CONFIG_ARGS --config "${ARROW_CMAKE_BUILD_TYPE}")
    endif()

    set(CONFIGURE_ENV_LIST "")
    set(_ARROW_BOOST_OSS_URL "https://zvec-bj.oss-cn-beijing.aliyuncs.com/thirdparty/boost-1.88.0-cmake.tar.gz")
    set(_ARROW_THRIFT_OSS_URL "https://zvec-bj.oss-cn-beijing.aliyuncs.com/thirdparty/thrift-0.22.0.tar.gz")
    if(USE_OSS_MIRROR)
            list(APPEND CONFIGURE_ENV_LIST
                    "ARROW_BOOST_URL=${_ARROW_BOOST_OSS_URL}"
                    "ARROW_RAPIDJSON_URL=https://zvec-bj.oss-cn-beijing.aliyuncs.com/thirdparty/rapidjson-232389d4f1012dddec4ef84861face2d2ba85709.tar.gz"
                    "ARROW_RE2_URL=https://zvec-bj.oss-cn-beijing.aliyuncs.com/thirdparty/re2-2022-06-01.tar.gz"
                    "ARROW_THRIFT_URL=${_ARROW_THRIFT_OSS_URL}"
                    "ARROW_UTF8PROC_URL=https://zvec-bj.oss-cn-beijing.aliyuncs.com/thirdparty/utf8proc-2.10.0.tar.gz"
                    "ARROW_XSIMD_URL=https://zvec-bj.oss-cn-beijing.aliyuncs.com/thirdparty/xsimd-13.0.0.tar.gz"
                    "ARROW_ZLIB_URL=https://zvec-bj.oss-cn-beijing.aliyuncs.com/thirdparty/zlib-1.3.1.tar.gz"
            )
            message(STATUS "Using OSS mirror for third-party downloads")
    elseif(NOT DEFINED ENV{ARROW_THRIFT_URL})
            # Arrow's pinned Thrift release is no longer on Apache's live mirrors.
            # Keep explicit caller URLs and the OSS mirror option unchanged.
            list(APPEND CONFIGURE_ENV_LIST
                    "ARROW_THRIFT_URL=https://archive.apache.org/dist/thrift/0.22.0/thrift-0.22.0.tar.gz\\$<SEMICOLON>${_ARROW_THRIFT_OSS_URL}")
    endif()

    if(NOT USE_OSS_MIRROR AND NOT DEFINED ENV{ARROW_BOOST_URL})
            list(APPEND CONFIGURE_ENV_LIST
                    "ARROW_BOOST_URL=https://github.com/boostorg/boost/releases/download/boost-1.88.0/boost-1.88.0-cmake.tar.gz\\$<SEMICOLON>${_ARROW_BOOST_OSS_URL}")
    endif()

    # Propagate compiler launcher (ccache/sccache) to Arrow's ExternalProject
    set(_ARROW_COMPILER_LAUNCHER_ARGS "")
    if(CMAKE_C_COMPILER_LAUNCHER)
        file(TO_CMAKE_PATH "${CMAKE_C_COMPILER_LAUNCHER}" _ARROW_C_LAUNCHER)
        file(TO_CMAKE_PATH "${CMAKE_CXX_COMPILER_LAUNCHER}" _ARROW_CXX_LAUNCHER)
        set(_ARROW_COMPILER_LAUNCHER_ARGS
            -DCMAKE_C_COMPILER_LAUNCHER=${_ARROW_C_LAUNCHER}
            -DCMAKE_CXX_COMPILER_LAUNCHER=${_ARROW_CXX_LAUNCHER}
        )
        unset(_ARROW_C_LAUNCHER)
        unset(_ARROW_CXX_LAUNCHER)
    endif()

    # Propagate compiler settings to Arrow's ExternalProject to ensure consistent
    # compiler and headers are used throughout the build. This prevents linker
    # errors like "multiple definition of std::placeholders::_1" when the system
    # has multiple GCC versions installed.
    # See: https://github.com/alibaba/zvec/issues/346
    file(TO_CMAKE_PATH "${CMAKE_C_COMPILER}" _ARROW_C_COMPILER)
    file(TO_CMAKE_PATH "${CMAKE_CXX_COMPILER}" _ARROW_CXX_COMPILER)
    set(_ARROW_COMPILER_ARGS
        -DCMAKE_C_COMPILER=${_ARROW_C_COMPILER}
        -DCMAKE_CXX_COMPILER=${_ARROW_CXX_COMPILER}
    )
    unset(_ARROW_C_COMPILER)
    unset(_ARROW_CXX_COMPILER)

    # Parquet only needs Thrift serialization, so disable its unused SSL transports
    # with WITH_OPENSSL=OFF in each Arrow configuration below.
    if(ANDROID)
            ExternalProject_Add(
                    ARROW.BUILD PREFIX arrow
                    SOURCE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/apache-arrow-21.0.0
                    DOWNLOAD_COMMAND ""
                    BUILD_IN_SOURCE false
                    CONFIGURE_COMMAND "${CMAKE_COMMAND}" -E env ${_ARROW_NINJA_ENV_ARGS} ${CONFIGURE_ENV_LIST} -- "${CMAKE_COMMAND}" ${_ARROW_GENERATOR_ARGS} ${_ARROW_MAKE_PROGRAM_ARGS} ${_ARROW_MULTI_CONFIG_CONFIGURE_ARGS} ${CMAKE_CACHE_ARGS} ${_ARROW_COMPILER_LAUNCHER_ARGS} ${_ARROW_COMPILER_ARGS} -DCMAKE_BUILD_TYPE=${ARROW_CMAKE_BUILD_TYPE} -DCMAKE_DEBUG_POSTFIX= -DARROW_BUILD_SHARED=OFF -DARROW_ACERO=ON -DARROW_FILESYSTEM=ON -DARROW_DATASET=OFF -DARROW_PARQUET=ON -DARROW_COMPUTE=ON -DARROW_WITH_ZLIB=OFF -DARROW_DEPENDENCY_SOURCE=BUNDLED -DWITH_OPENSSL=OFF -DARROW_MIMALLOC=OFF -DCMAKE_INSTALL_LIBDIR=lib -DCMAKE_TOOLCHAIN_FILE=${CMAKE_TOOLCHAIN_FILE} -DANDROID_ABI=${ANDROID_ABI} -DANDROID_NATIVE_API_LEVEL=${ANDROID_NATIVE_API_LEVEL} -DARROW_WITH_MUSL=OFF "<SOURCE_DIR>/cpp"
                    BUILD_COMMAND ${_ARROW_BUILD_ENV_PREFIX} "${CMAKE_COMMAND}" --build . --parallel ${NPROC} ${_ARROW_CONFIG_ARGS}
                    INSTALL_COMMAND "${CMAKE_COMMAND}" --install "<BINARY_DIR>" --prefix=${_ARROW_INSTALL_PREFIX} ${_ARROW_CONFIG_ARGS}
                    INSTALL_BYPRODUCTS ${LIB_PARQUET} ${LIB_ARROW} ${LIB_COMPUTE} ${LIB_ACERO} ${LIB_ARROW_DEPENDS}
                    LOG_DOWNLOAD ON
                    LOG_CONFIGURE ON
                    LOG_BUILD ON
                    LOG_INSTALL ON
                    LOG_OUTPUT_ON_FAILURE ON
            )
    elseif(IOS)
            # Determine ARROW_CPU_FLAG based on architecture
            if(CMAKE_OSX_ARCHITECTURES MATCHES "arm64")
                    set(IOS_ARROW_CPU_FLAG "aarch64")
            elseif(CMAKE_OSX_ARCHITECTURES MATCHES "x86_64")
                    set(IOS_ARROW_CPU_FLAG "x86")
            else()
                    set(IOS_ARROW_CPU_FLAG "aarch64")
            endif()
            # Propagate deployment target to Arrow's bundled dependencies via env var.
            # Without this, sub-ExternalProjects (re2, utf8proc, etc.) pick up the SDK
            # version instead of the intended deployment target, causing linker warnings.
            set(_arrow_ios_env ${CONFIGURE_ENV_LIST} "IPHONEOS_DEPLOYMENT_TARGET=${CMAKE_OSX_DEPLOYMENT_TARGET}")
            ExternalProject_Add(
                    ARROW.BUILD PREFIX arrow
                    SOURCE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/apache-arrow-21.0.0
                    DOWNLOAD_COMMAND ""
                    BUILD_IN_SOURCE false
                    CONFIGURE_COMMAND "${CMAKE_COMMAND}" -E env ${_ARROW_NINJA_ENV_ARGS} ${_arrow_ios_env} -- "${CMAKE_COMMAND}" ${_ARROW_GENERATOR_ARGS} ${_ARROW_MAKE_PROGRAM_ARGS} ${_ARROW_MULTI_CONFIG_CONFIGURE_ARGS} ${CMAKE_CACHE_ARGS} ${_ARROW_COMPILER_LAUNCHER_ARGS} ${_ARROW_COMPILER_ARGS} -DCMAKE_BUILD_TYPE=${ARROW_CMAKE_BUILD_TYPE} -DCMAKE_DEBUG_POSTFIX= -DARROW_BUILD_SHARED=OFF -DARROW_ACERO=ON -DARROW_FILESYSTEM=ON -DARROW_DATASET=OFF -DARROW_PARQUET=ON -DARROW_COMPUTE=ON -DARROW_WITH_ZLIB=OFF -DARROW_DEPENDENCY_SOURCE=BUNDLED -DWITH_OPENSSL=OFF -DARROW_MIMALLOC=OFF -DCMAKE_INSTALL_LIBDIR=lib -DCMAKE_SYSTEM_NAME=iOS -DCMAKE_OSX_DEPLOYMENT_TARGET=${CMAKE_OSX_DEPLOYMENT_TARGET} -DCMAKE_OSX_ARCHITECTURES=${CMAKE_OSX_ARCHITECTURES} -DCMAKE_OSX_SYSROOT=${CMAKE_OSX_SYSROOT} -DARROW_CPU_FLAG=${IOS_ARROW_CPU_FLAG} "<SOURCE_DIR>/cpp"
                    BUILD_COMMAND "${CMAKE_COMMAND}" -E env ${_ARROW_NINJA_ENV_ARGS} "IPHONEOS_DEPLOYMENT_TARGET=${CMAKE_OSX_DEPLOYMENT_TARGET}" -- "${CMAKE_COMMAND}" --build . --parallel ${NPROC} ${_ARROW_CONFIG_ARGS}
                    INSTALL_COMMAND "${CMAKE_COMMAND}" --install "<BINARY_DIR>" --prefix=${_ARROW_INSTALL_PREFIX} ${_ARROW_CONFIG_ARGS}
                    INSTALL_BYPRODUCTS ${LIB_PARQUET} ${LIB_ARROW} ${LIB_COMPUTE} ${LIB_ACERO} ${LIB_ARROW_DEPENDS}
                    LOG_DOWNLOAD ON
                    LOG_CONFIGURE ON
                    LOG_BUILD ON
                    LOG_INSTALL ON
                    LOG_OUTPUT_ON_FAILURE ON
            )
    elseif(MSVC)
        list(APPEND CONFIGURE_ENV_LIST "CMAKE_GENERATOR=${_ARROW_EFFECTIVE_GENERATOR}")
        if(ZVEC_USE_STATIC_CRT)
            set(_ARROW_CRT_FLAG "/MT")
            set(_ARROW_MSVC_RUNTIME "MultiThreaded$<$<CONFIG:Debug>:Debug>")
        else()
            set(_ARROW_CRT_FLAG "/MD")
            set(_ARROW_MSVC_RUNTIME "MultiThreadedDLL$<$<CONFIG:Debug>:Debug>")
        endif()
        set(ARROW_EXTRA_CMAKE_ARGS
            "-DCMAKE_C_FLAGS=${_ARROW_CRT_FLAG}"
            "-DCMAKE_CXX_FLAGS=${_ARROW_CRT_FLAG}"
            -DARROW_USE_STATIC_CRT=${ZVEC_USE_STATIC_CRT}
            "-DCMAKE_MSVC_RUNTIME_LIBRARY=${_ARROW_MSVC_RUNTIME}"
        )
        # Arrow 21.0's xsimd-13 does not provide make_sized_batch_t for MSVC ARM64,
        # so disable SIMD on that target. x86/x64 MSVC keeps the default SSE4.2 path.
        if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(ARM64|arm64|aarch64)$")
            list(APPEND ARROW_EXTRA_CMAKE_ARGS
                -DARROW_SIMD_LEVEL=NONE
                -DARROW_RUNTIME_SIMD_LEVEL=NONE
            )
        endif()
            ExternalProject_Add(
                    ARROW.BUILD PREFIX arrow
                    SOURCE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/apache-arrow-21.0.0
                    DOWNLOAD_COMMAND ""
                    BUILD_IN_SOURCE false
                    CONFIGURE_COMMAND "${CMAKE_COMMAND}" -E env ${_ARROW_NINJA_ENV_ARGS} ${CONFIGURE_ENV_LIST} -- "${CMAKE_COMMAND}" ${_ARROW_MAKE_PROGRAM_ARGS} ${CMAKE_CACHE_ARGS} ${ARROW_EXTRA_CMAKE_ARGS} ${_ARROW_COMPILER_LAUNCHER_ARGS} ${_ARROW_COMPILER_ARGS} -DCMAKE_BUILD_TYPE=$<CONFIG> -DCMAKE_DEBUG_POSTFIX= -DARROW_BUILD_SHARED=OFF -DARROW_ACERO=ON -DARROW_FILESYSTEM=ON -DARROW_DATASET=OFF -DARROW_PARQUET=ON -DARROW_COMPUTE=ON -DARROW_WITH_ZLIB=OFF -DARROW_DEPENDENCY_SOURCE=BUNDLED -DWITH_OPENSSL=OFF -DARROW_MIMALLOC=OFF -DCMAKE_INSTALL_LIBDIR=lib "<SOURCE_DIR>/cpp"
                    BUILD_COMMAND ${_ARROW_BUILD_ENV_PREFIX} "${CMAKE_COMMAND}" --build . --parallel ${NPROC} --config $<CONFIG>
                    INSTALL_COMMAND "${CMAKE_COMMAND}" --install "<BINARY_DIR>" --prefix=${_ARROW_INSTALL_PREFIX} --config $<CONFIG>
                    INSTALL_BYPRODUCTS ${LIB_PARQUET} ${LIB_ARROW} ${LIB_COMPUTE} ${LIB_ACERO} ${LIB_ARROW_DEPENDS}
                    LOG_DOWNLOAD ON
                    LOG_CONFIGURE ON
                    LOG_BUILD ON
                    LOG_INSTALL ON
                    LOG_OUTPUT_ON_FAILURE ON
            )
    else()
        ExternalProject_Add(
                ARROW.BUILD PREFIX arrow
                SOURCE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/apache-arrow-21.0.0
                DOWNLOAD_COMMAND ""
                BUILD_IN_SOURCE false
                CONFIGURE_COMMAND "${CMAKE_COMMAND}" -E env ${_ARROW_NINJA_ENV_ARGS} ${CONFIGURE_ENV_LIST} -- "${CMAKE_COMMAND}" ${_ARROW_GENERATOR_ARGS} ${_ARROW_MAKE_PROGRAM_ARGS} ${_ARROW_MULTI_CONFIG_CONFIGURE_ARGS} ${CMAKE_CACHE_ARGS} ${_ARROW_COMPILER_LAUNCHER_ARGS} ${_ARROW_COMPILER_ARGS} ${_ARROW_SIZE_FLAGS} -DCMAKE_BUILD_TYPE=${ARROW_CMAKE_BUILD_TYPE} -DCMAKE_DEBUG_POSTFIX= -DARROW_BUILD_SHARED=OFF -DARROW_ACERO=ON -DARROW_FILESYSTEM=ON -DARROW_DATASET=OFF -DARROW_PARQUET=ON -DARROW_COMPUTE=ON -DARROW_WITH_ZLIB=OFF -DARROW_DEPENDENCY_SOURCE=BUNDLED -DWITH_OPENSSL=OFF -DARROW_MIMALLOC=OFF -DCMAKE_INSTALL_LIBDIR=lib "<SOURCE_DIR>/cpp"
                BUILD_COMMAND ${_ARROW_BUILD_ENV_PREFIX} "${CMAKE_COMMAND}" --build . --parallel ${NPROC} ${_ARROW_CONFIG_ARGS}
                INSTALL_COMMAND "${CMAKE_COMMAND}" --install "<BINARY_DIR>" --prefix=${_ARROW_INSTALL_PREFIX} ${_ARROW_CONFIG_ARGS}
                INSTALL_BYPRODUCTS ${LIB_PARQUET} ${LIB_ARROW} ${LIB_COMPUTE} ${LIB_ACERO} ${LIB_ARROW_DEPENDS}
                LOG_DOWNLOAD ON
                LOG_CONFIGURE ON
                LOG_BUILD ON
                LOG_INSTALL ON
                # Surface nested configure/build errors in CI instead of only
                # pointing to log files on the temporary runner.
                LOG_OUTPUT_ON_FAILURE ON
        )
    endif()

    if(ZVEC_EXPORT_ARROW_DIR)
        # Export in a separate ALWAYS step depending on `install` so changing
        # ZVEC_EXPORT_ARROW_DIR or removing the destination re-exports cleanly
        # without rebuilding Arrow, without declaring exported files as
        # byproducts (preserving them across `clean`), and without deleting
        # unrelated files already present under the destination prefix.
        file(TO_CMAKE_PATH "${ZVEC_EXPORT_ARROW_DIR}" _ARROW_EXPORT_DIR_NORM)
        ExternalProject_Add_Step(
            ARROW.BUILD export_arrow
            COMMAND "${CMAKE_COMMAND}" -E make_directory "${_ARROW_EXPORT_DIR_NORM}/include" "${_ARROW_EXPORT_DIR_NORM}/lib"
            COMMAND "${CMAKE_COMMAND}" -E copy_directory "${_ARROW_INC_DIR}" "${_ARROW_EXPORT_DIR_NORM}/include"
            COMMAND "${CMAKE_COMMAND}" -E copy_directory "${_ARROW_LIB_DIR}" "${_ARROW_EXPORT_DIR_NORM}/lib"
            DEPENDEES install
            ALWAYS TRUE
            COMMENT "Exporting Apache Arrow to ${_ARROW_EXPORT_DIR_NORM}"
        )
        unset(_ARROW_EXPORT_DIR_NORM)
    endif()
endif()

add_library(arrow UNKNOWN IMPORTED GLOBAL)
add_dependencies(arrow ARROW.BUILD)

set(Arrow_FOUND TRUE PARENT_SCOPE)
set(Arrow_INCLUDE_DIR ${_ARROW_INC_DIR} PARENT_SCOPE)
set(Arrow_LIBRARIES ${LIB_ARROW} PARENT_SCOPE)
set(Arrow_DIR ${_ARROW_INSTALL_PREFIX} PARENT_SCOPE)
set(Arrow_LIBRARY_DIR ${_ARROW_LIB_DIR} PARENT_SCOPE)

add_library(Arrow::arrow_depends UNKNOWN IMPORTED GLOBAL)
set_target_properties(
        Arrow::arrow_depends PROPERTIES
        INTERFACE_INCLUDE_DIRECTORIES ${_ARROW_INC_DIR}
        INTERFACE_SYSTEM_INCLUDE_DIRECTORIES ${_ARROW_INC_DIR}
        IMPORTED_LOCATION "${LIB_ARROW_DEPENDS}"
)
add_dependencies(Arrow::arrow_depends ARROW.BUILD)


add_library(Arrow::arrow_static UNKNOWN IMPORTED GLOBAL)
set_target_properties(
        Arrow::arrow_static PROPERTIES
        INTERFACE_INCLUDE_DIRECTORIES ${_ARROW_INC_DIR}
        INTERFACE_SYSTEM_INCLUDE_DIRECTORIES ${_ARROW_INC_DIR}
        IMPORTED_LOCATION "${LIB_ARROW}"
        INTERFACE_LINK_LIBRARIES "Arrow::arrow_depends"
        INTERFACE_COMPILE_DEFINITIONS "ARROW_STATIC" #TODO(windows): see if this can be removed
)
add_dependencies(Arrow::arrow_static ARROW.BUILD)

add_library(Arrow::parquet_static UNKNOWN IMPORTED GLOBAL)
set_target_properties(
        Arrow::parquet_static PROPERTIES
        INTERFACE_INCLUDE_DIRECTORIES ${_ARROW_INC_DIR}
        INTERFACE_SYSTEM_INCLUDE_DIRECTORIES ${_ARROW_INC_DIR}
        IMPORTED_LOCATION "${LIB_PARQUET}"
        INTERFACE_LINK_LIBRARIES "Arrow::arrow_depends;Arrow::arrow_static"
        INTERFACE_COMPILE_DEFINITIONS "PARQUET_STATIC"
)
add_dependencies(Arrow::parquet_static ARROW.BUILD)

add_library(Arrow::arrow_compute UNKNOWN IMPORTED GLOBAL)
set_target_properties(
        Arrow::arrow_compute PROPERTIES
        INTERFACE_INCLUDE_DIRECTORIES ${_ARROW_INC_DIR}
        INTERFACE_SYSTEM_INCLUDE_DIRECTORIES ${_ARROW_INC_DIR}
        IMPORTED_LOCATION "${LIB_COMPUTE}"
        INTERFACE_LINK_LIBRARIES "Arrow::arrow_depends;Arrow::arrow_static"
        INTERFACE_COMPILE_DEFINITIONS "ARROW_COMPUTE_STATIC"
)
add_dependencies(Arrow::arrow_compute ARROW.BUILD)

add_library(Arrow::arrow_acero UNKNOWN IMPORTED GLOBAL)
set_target_properties(
        Arrow::arrow_acero PROPERTIES
        INTERFACE_INCLUDE_DIRECTORIES ${_ARROW_INC_DIR}
        INTERFACE_SYSTEM_INCLUDE_DIRECTORIES ${_ARROW_INC_DIR}
        IMPORTED_LOCATION "${LIB_ACERO}"
        INTERFACE_LINK_LIBRARIES "Arrow::arrow_depends;Arrow::arrow_static;Arrow::arrow_compute"
        INTERFACE_COMPILE_DEFINITIONS "ARROW_ACERO_STATIC"
)
add_dependencies(Arrow::arrow_acero ARROW.BUILD)
