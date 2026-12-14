set(ARROW_SRC_DIR ${CMAKE_CURRENT_SOURCE_DIR}/apache-arrow-21.0.0)

set(ZVEC_PREBUILT_ARROW_DIR "" CACHE PATH
    "Optional cache directory for signature-isolated prebuilt Arrow installations")

set(ARROW_CMAKE_BUILD_TYPE "${CMAKE_BUILD_TYPE}")
if(NOT ARROW_CMAKE_BUILD_TYPE)
    set(ARROW_CMAKE_BUILD_TYPE Release)
endif()

# Inherit the parent CMake generator on fresh builds, but preserve an existing
# Arrow build directory's cached generator so developers upgrading existing
# workspaces (e.g., Ninja parent + legacy Unix Makefiles Arrow) do not hit a
# CMake generator-mismatch error.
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

# Multi-config MSVC builds select the active configuration at build time via
# --config $<CONFIG> (including /MT vs /MTd CRT), so the configuration is not
# fixed at configure time. Disable shared prebuilt reuse in that mode rather
# than risking cross-configuration library contamination.
set(_ARROW_PREBUILT_ENABLED OFF)
if(ZVEC_PREBUILT_ARROW_DIR)
    if(MSVC AND _ARROW_IS_MULTI_CONFIG)
        message(STATUS
            "Ignoring ZVEC_PREBUILT_ARROW_DIR for multi-config MSVC generator "
            "(${_ARROW_EFFECTIVE_GENERATOR}); building Arrow per configuration")
    else()
        set(_ARROW_PREBUILT_ENABLED ON)
    endif()
endif()

# Build a deterministic compatibility signature for prebuilt Arrow reuse so each
# distinct build configuration (e.g., Release vs Debug, /MT vs /MD CRT, or
# different compiler/arch/SDK/musl container) installs into its own isolated
# subdirectory under ZVEC_PREBUILT_ARROW_DIR instead of overwriting or linking
# mismatched static libraries.
set(_ARROW_SIG_LINES
    "v1"
    "system=${CMAKE_SYSTEM_NAME}"
    "processor=${CMAKE_SYSTEM_PROCESSOR}"
    "build_type=${ARROW_CMAKE_BUILD_TYPE}"
    "multi_config=${_ARROW_IS_MULTI_CONFIG}"
    "compiler_id=${CMAKE_CXX_COMPILER_ID}"
    "compiler_version=${CMAKE_CXX_COMPILER_VERSION}"
    "musl=${ZVEC_ON_MUSL}"
)
if(ZVEC_ON_MUSL AND EXISTS "/etc/alpine-release")
    file(READ "/etc/alpine-release" _ARROW_ALPINE_RELEASE)
    string(STRIP "${_ARROW_ALPINE_RELEASE}" _ARROW_ALPINE_RELEASE)
    list(APPEND _ARROW_SIG_LINES "alpine=${_ARROW_ALPINE_RELEASE}")
    unset(_ARROW_ALPINE_RELEASE)
endif()
if(MSVC)
    list(APPEND _ARROW_SIG_LINES "static_crt=${ZVEC_USE_STATIC_CRT}")
endif()
if(ANDROID)
    list(APPEND _ARROW_SIG_LINES
        "android_abi=${ANDROID_ABI}"
        "android_api=${ANDROID_NATIVE_API_LEVEL}"
        "android_stl=${ANDROID_STL}"
    )
elseif(IOS)
    get_filename_component(_ARROW_SYSROOT_NAME "${CMAKE_OSX_SYSROOT}" NAME)
    list(APPEND _ARROW_SIG_LINES
        "osx_arch=${CMAKE_OSX_ARCHITECTURES}"
        "osx_deployment_target=${CMAKE_OSX_DEPLOYMENT_TARGET}"
        "ios_sdk=${_ARROW_SYSROOT_NAME}"
    )
    unset(_ARROW_SYSROOT_NAME)
elseif(APPLE)
    get_filename_component(_ARROW_SYSROOT_NAME "${CMAKE_OSX_SYSROOT}" NAME)
    list(APPEND _ARROW_SIG_LINES
        "osx_arch=${CMAKE_OSX_ARCHITECTURES}"
        "osx_deployment_target=${CMAKE_OSX_DEPLOYMENT_TARGET}"
        "macos_sdk=${_ARROW_SYSROOT_NAME}"
    )
    unset(_ARROW_SYSROOT_NAME)
endif()
string(REPLACE ";" "\n" _ARROW_BUILD_SIGNATURE "${_ARROW_SIG_LINES}")
set(_ARROW_BUILD_SIGNATURE "${_ARROW_BUILD_SIGNATURE}\n")
string(SHA256 _ARROW_SIG_HASH "${_ARROW_BUILD_SIGNATURE}")
string(SUBSTRING "${_ARROW_SIG_HASH}" 0 16 _ARROW_SIG_HASH)
unset(_ARROW_SIG_LINES)

if(_ARROW_PREBUILT_ENABLED)
    set(_ARROW_INSTALL_PREFIX "${ZVEC_PREBUILT_ARROW_DIR}/${_ARROW_SIG_HASH}")
    set(_ARROW_INC_DIR "${_ARROW_INSTALL_PREFIX}/include")
    set(_ARROW_LIB_DIR "${_ARROW_INSTALL_PREFIX}/lib")
else()
    set(_ARROW_INSTALL_PREFIX "${EXTERNAL_BINARY_DIR}/usr/local")
    set(_ARROW_INC_DIR "${EXTERNAL_INC_DIR}")
    set(_ARROW_LIB_DIR "${EXTERNAL_LIB_DIR}")
endif()
unset(_ARROW_SIG_HASH)
file(MAKE_DIRECTORY "${_ARROW_INC_DIR}")
file(MAKE_DIRECTORY "${_ARROW_LIB_DIR}")

if(MSVC)
    set(LIB_PARQUET ${_ARROW_LIB_DIR}/parquet_static.lib)
    set(LIB_ARROW ${_ARROW_LIB_DIR}/arrow_static.lib)
    set(LIB_COMPUTE ${_ARROW_LIB_DIR}/arrow_compute_static.lib)
    set(LIB_ACERO ${_ARROW_LIB_DIR}/arrow_acero_static.lib)
    set(LIB_ARROW_DEPENDS ${_ARROW_LIB_DIR}/arrow_bundled_dependencies.lib)
else()
    set(LIB_PARQUET ${_ARROW_LIB_DIR}/libparquet.a)
    set(LIB_ARROW ${_ARROW_LIB_DIR}/libarrow.a)
    set(LIB_COMPUTE ${_ARROW_LIB_DIR}/libarrow_compute.a)
    set(LIB_ACERO ${_ARROW_LIB_DIR}/libarrow_acero.a)
    set(LIB_ARROW_DEPENDS ${_ARROW_LIB_DIR}/libarrow_bundled_dependencies.a)
endif()

set(_ARROW_SIG_FILE "${_ARROW_INSTALL_PREFIX}/.zvec_arrow_signature")
set(_ZVEC_USE_PREBUILT_ARROW OFF)
if(_ARROW_PREBUILT_ENABLED
   AND EXISTS "${_ARROW_INC_DIR}/arrow/api.h"
   AND EXISTS "${LIB_PARQUET}"
   AND EXISTS "${LIB_ARROW}"
   AND EXISTS "${LIB_COMPUTE}"
   AND EXISTS "${LIB_ACERO}"
   AND EXISTS "${LIB_ARROW_DEPENDS}")
    if(EXISTS "${_ARROW_SIG_FILE}")
        file(READ "${_ARROW_SIG_FILE}" _ARROW_CACHED_SIG)
        if(_ARROW_CACHED_SIG STREQUAL "${_ARROW_BUILD_SIGNATURE}")
            set(_ZVEC_USE_PREBUILT_ARROW ON)
            message(STATUS "Using prebuilt Apache Arrow from ${_ARROW_INSTALL_PREFIX}")
            add_custom_target(ARROW.BUILD)
        else()
            message(STATUS "Prebuilt Apache Arrow in ${_ARROW_INSTALL_PREFIX} does not match current build signature; rebuilding")
            file(REMOVE "${_ARROW_SIG_FILE}")
        endif()
        unset(_ARROW_CACHED_SIG)
    else()
        message(STATUS "Prebuilt Apache Arrow in ${_ARROW_INSTALL_PREFIX} is missing .zvec_arrow_signature; rebuilding")
    endif()
endif()

if(NOT _ZVEC_USE_PREBUILT_ARROW)
set(_ARROW_WRITE_SIG_CMD "")
if(_ARROW_PREBUILT_ENABLED)
    # Clear any prior ExternalProject install stamps (including per-config
    # stamp subdirectories used by multi-config generators) so that if the
    # prebuilt subdirectory was removed or invalidated, the install step is
    # guaranteed to re-run and repopulate it before recording the signature.
    file(GLOB_RECURSE _ARROW_STALE_STAMPS
        "${CMAKE_CURRENT_BINARY_DIR}/arrow/src/ARROW.BUILD-stamp/*-install"
        "${CMAKE_CURRENT_BINARY_DIR}/arrow/src/ARROW.BUILD-stamp/*-done"
        "${CMAKE_CURRENT_BINARY_DIR}/CMakeFiles/*ARROW.BUILD-complete"
    )
    if(_ARROW_STALE_STAMPS)
        file(REMOVE ${_ARROW_STALE_STAMPS})
    endif()
    unset(_ARROW_STALE_STAMPS)

    # Record the signature inside INSTALL_COMMAND immediately after a
    # successful install (never via an ALWAYS step), so an aborted build or
    # skipped install can never stamp mismatched libraries as valid.
    set(_ARROW_SIG_STAGE_FILE "${CMAKE_CURRENT_BINARY_DIR}/.zvec_arrow_signature")
    file(WRITE "${_ARROW_SIG_STAGE_FILE}" "${_ARROW_BUILD_SIGNATURE}")
    set(_ARROW_WRITE_SIG_CMD
        COMMAND "${CMAKE_COMMAND}" -E copy "${_ARROW_SIG_STAGE_FILE}" "${_ARROW_SIG_FILE}"
    )
    unset(_ARROW_SIG_STAGE_FILE)
endif()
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

# Keep Arrow on the Release configuration: benchmarks showed that building
# its compute kernels with -Os slows filter evaluation by ~8-10% while the
# size saving is kept by the slim compute kernel set and gc-sections.

# Pass -ffunction-sections -fdata-sections to Arrow so the linker can
# perform fine-grained dead code elimination on Arrow objects.
if(NOT MSVC)
    set(_ARROW_SIZE_FLAGS "-DCMAKE_C_FLAGS=-ffunction-sections -fdata-sections" "-DCMAKE_CXX_FLAGS=-ffunction-sections -fdata-sections")
endif()

set(_ARROW_GENERATOR_ARGS "")
if(_ARROW_EFFECTIVE_GENERATOR)
    set(_ARROW_GENERATOR_ARGS -G "${_ARROW_EFFECTIVE_GENERATOR}")
endif()
# Forward CMAKE_MAKE_PROGRAM and prepend its directory to PATH when inheriting
# a Ninja generator (e.g., IDE builds supplying a private Ninja binary not on
# PATH) so both Arrow and its nested ExternalProjects (xsimd_ep, etc.) can find
# ninja. Guard on Arrow using the same Ninja generator as the parent so legacy
# Unix Makefiles build directories keep their own make tool.
set(_ARROW_MAKE_PROGRAM_ARGS "")
set(_ARROW_NINJA_ENV_ARGS "")
set(_ARROW_BUILD_ENV_PREFIX "")
if(_ARROW_EFFECTIVE_GENERATOR STREQUAL "${CMAKE_GENERATOR}"
   AND _ARROW_EFFECTIVE_GENERATOR MATCHES "^Ninja"
   AND CMAKE_MAKE_PROGRAM)
    set(_ARROW_MAKE_PROGRAM_ARGS "-DCMAKE_MAKE_PROGRAM=${CMAKE_MAKE_PROGRAM}")
    get_filename_component(_ARROW_NINJA_DIR "${CMAKE_MAKE_PROGRAM}" DIRECTORY)
    if(_ARROW_NINJA_DIR)
        set(_ARROW_NINJA_ENV_ARGS --modify "PATH=path_list_prepend:${_ARROW_NINJA_DIR}")
        set(_ARROW_BUILD_ENV_PREFIX "${CMAKE_COMMAND}" -E env ${_ARROW_NINJA_ENV_ARGS} --)
    endif()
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
    set(_ARROW_COMPILER_LAUNCHER_ARGS
        -DCMAKE_C_COMPILER_LAUNCHER=${CMAKE_C_COMPILER_LAUNCHER}
        -DCMAKE_CXX_COMPILER_LAUNCHER=${CMAKE_CXX_COMPILER_LAUNCHER}
    )
endif()

# Propagate compiler settings to Arrow's ExternalProject to ensure consistent
# compiler and headers are used throughout the build. This prevents linker
# errors like "multiple definition of std::placeholders::_1" when the system
# has multiple GCC versions installed.
# See: https://github.com/alibaba/zvec/issues/346
set(_ARROW_COMPILER_ARGS
    -DCMAKE_C_COMPILER=${CMAKE_C_COMPILER}
    -DCMAKE_CXX_COMPILER=${CMAKE_CXX_COMPILER}
)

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
                INSTALL_COMMAND "${CMAKE_COMMAND}" --install "<BINARY_DIR>" --prefix=${_ARROW_INSTALL_PREFIX} ${_ARROW_CONFIG_ARGS} ${_ARROW_WRITE_SIG_CMD}
                BYPRODUCTS ${LIB_PARQUET} ${LIB_ARROW} ${LIB_COMPUTE} ${LIB_ACERO} ${LIB_ARROW_DEPENDS}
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
                INSTALL_COMMAND "${CMAKE_COMMAND}" --install "<BINARY_DIR>" --prefix=${_ARROW_INSTALL_PREFIX} ${_ARROW_CONFIG_ARGS} ${_ARROW_WRITE_SIG_CMD}
                BYPRODUCTS ${LIB_PARQUET} ${LIB_ARROW} ${LIB_COMPUTE} ${LIB_ACERO} ${LIB_ARROW_DEPENDS}
                LOG_DOWNLOAD ON
                LOG_CONFIGURE ON
                LOG_BUILD ON
                LOG_INSTALL ON
                LOG_OUTPUT_ON_FAILURE ON
        )
elseif (MSVC)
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
                INSTALL_COMMAND "${CMAKE_COMMAND}" --install "<BINARY_DIR>" --prefix=${_ARROW_INSTALL_PREFIX} --config $<CONFIG> ${_ARROW_WRITE_SIG_CMD}
                BYPRODUCTS ${LIB_PARQUET} ${LIB_ARROW} ${LIB_COMPUTE} ${LIB_ACERO} ${LIB_ARROW_DEPENDS}
                LOG_DOWNLOAD ON
                LOG_CONFIGURE ON
                LOG_BUILD ON
                LOG_INSTALL ON
                LOG_OUTPUT_ON_FAILURE ON
        )
else ()
    ExternalProject_Add(
            ARROW.BUILD PREFIX arrow
            SOURCE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/apache-arrow-21.0.0
            DOWNLOAD_COMMAND ""
            BUILD_IN_SOURCE false
            CONFIGURE_COMMAND "${CMAKE_COMMAND}" -E env ${_ARROW_NINJA_ENV_ARGS} ${CONFIGURE_ENV_LIST} -- "${CMAKE_COMMAND}" ${_ARROW_GENERATOR_ARGS} ${_ARROW_MAKE_PROGRAM_ARGS} ${_ARROW_MULTI_CONFIG_CONFIGURE_ARGS} ${CMAKE_CACHE_ARGS} ${_ARROW_COMPILER_LAUNCHER_ARGS} ${_ARROW_COMPILER_ARGS} ${_ARROW_SIZE_FLAGS} -DCMAKE_BUILD_TYPE=${ARROW_CMAKE_BUILD_TYPE} -DCMAKE_DEBUG_POSTFIX= -DARROW_BUILD_SHARED=OFF -DARROW_ACERO=ON -DARROW_FILESYSTEM=ON -DARROW_DATASET=OFF -DARROW_PARQUET=ON -DARROW_COMPUTE=ON -DARROW_WITH_ZLIB=OFF -DARROW_DEPENDENCY_SOURCE=BUNDLED -DWITH_OPENSSL=OFF -DARROW_MIMALLOC=OFF -DCMAKE_INSTALL_LIBDIR=lib "<SOURCE_DIR>/cpp"
            BUILD_COMMAND ${_ARROW_BUILD_ENV_PREFIX} "${CMAKE_COMMAND}" --build . --parallel ${NPROC} ${_ARROW_CONFIG_ARGS}
            INSTALL_COMMAND "${CMAKE_COMMAND}" --install "<BINARY_DIR>" --prefix=${_ARROW_INSTALL_PREFIX} ${_ARROW_CONFIG_ARGS} ${_ARROW_WRITE_SIG_CMD}
            BYPRODUCTS ${LIB_PARQUET} ${LIB_ARROW} ${LIB_COMPUTE} ${LIB_ACERO} ${LIB_ARROW_DEPENDS}
            LOG_DOWNLOAD ON
            LOG_CONFIGURE ON
            LOG_BUILD ON
            LOG_INSTALL ON
            # Surface nested configure/build errors in CI instead of only
            # pointing to log files on the temporary runner.
            LOG_OUTPUT_ON_FAILURE ON
    )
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
