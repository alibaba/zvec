set(ARROW_SRC_DIR ${CMAKE_CURRENT_SOURCE_DIR}/apache-arrow-21.0.0)

set(ZVEC_PREBUILT_ARROW_DIR "" CACHE PATH
    "Optional cache directory for signature-isolated prebuilt Arrow installations")
set(ZVEC_ARROW_SOURCE_REV "" CACHE STRING
    "Optional Arrow source revision override for ZVEC_PREBUILT_ARROW_DIR when building without Git metadata")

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
set(_ARROW_PREBUILT_ROOT "")
if(ZVEC_PREBUILT_ARROW_DIR)
    file(TO_CMAKE_PATH "${ZVEC_PREBUILT_ARROW_DIR}" _ARROW_PREBUILT_ROOT)
    if(MSVC AND _ARROW_IS_MULTI_CONFIG)
        message(STATUS
            "Ignoring ZVEC_PREBUILT_ARROW_DIR for multi-config MSVC generator "
            "(${_ARROW_EFFECTIVE_GENERATOR}); building Arrow per configuration")
    else()
        set(_ARROW_PREBUILT_ENABLED ON)
    endif()
endif()

# Resolve the pinned Arrow source revision without requiring a clean working
# tree (apply_patch_once mutates ARROW_SRC_DIR in place during non-cached builds).
# Prefer Git metadata whenever present so the signature revision and the commit
# exported by `git archive` are always identical; fall back to
# ZVEC_ARROW_SOURCE_REV only for non-Git source trees.
find_package(Git QUIET)
set(_ARROW_GIT_REV "")
set(_ARROW_SRC_REV "")
if(GIT_EXECUTABLE AND EXISTS "${ARROW_SRC_DIR}/.git")
    execute_process(
        COMMAND "${GIT_EXECUTABLE}" -c safe.directory=* -C "${ARROW_SRC_DIR}" rev-parse HEAD
        RESULT_VARIABLE _arrow_git_rc
        OUTPUT_VARIABLE _arrow_git_rev
        OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_QUIET
    )
    if(_arrow_git_rc EQUAL 0 AND _arrow_git_rev)
        set(_ARROW_GIT_REV "${_arrow_git_rev}")
        set(_ARROW_SRC_REV "${_arrow_git_rev}")
        execute_process(
            COMMAND "${GIT_EXECUTABLE}" -c safe.directory=* -C "${ARROW_SRC_DIR}" rev-parse --git-path HEAD
            RESULT_VARIABLE _arrow_head_rc
            OUTPUT_VARIABLE _arrow_head_path
            OUTPUT_STRIP_TRAILING_WHITESPACE
            ERROR_QUIET
        )
        if(_arrow_head_rc EQUAL 0 AND _arrow_head_path)
            get_filename_component(_arrow_head_abs "${_arrow_head_path}" REALPATH BASE_DIR "${ARROW_SRC_DIR}")
            if(EXISTS "${_arrow_head_abs}")
                set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_arrow_head_abs}")
            endif()
            unset(_arrow_head_abs)
        endif()
        execute_process(
            COMMAND "${GIT_EXECUTABLE}" -c safe.directory=* -C "${ARROW_SRC_DIR}" symbolic-ref -q HEAD
            RESULT_VARIABLE _arrow_symref_rc
            OUTPUT_VARIABLE _arrow_symref
            OUTPUT_STRIP_TRAILING_WHITESPACE
            ERROR_QUIET
        )
        if(_arrow_symref_rc EQUAL 0 AND _arrow_symref)
            execute_process(
                COMMAND "${GIT_EXECUTABLE}" -c safe.directory=* -C "${ARROW_SRC_DIR}" rev-parse --git-path "${_arrow_symref}"
                RESULT_VARIABLE _arrow_ref_rc
                OUTPUT_VARIABLE _arrow_ref_path
                OUTPUT_STRIP_TRAILING_WHITESPACE
                ERROR_QUIET
            )
            if(_arrow_ref_rc EQUAL 0 AND _arrow_ref_path)
                get_filename_component(_arrow_ref_abs "${_arrow_ref_path}" REALPATH BASE_DIR "${ARROW_SRC_DIR}")
                if(EXISTS "${_arrow_ref_abs}")
                    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_arrow_ref_abs}")
                endif()
                unset(_arrow_ref_abs)
            endif()
            unset(_arrow_ref_rc)
            unset(_arrow_ref_path)
        endif()
        unset(_arrow_head_rc)
        unset(_arrow_head_path)
        unset(_arrow_symref_rc)
        unset(_arrow_symref)
    endif()
    unset(_arrow_git_rc)
    unset(_arrow_git_rev)
endif()
if(NOT _ARROW_SRC_REV AND ZVEC_ARROW_SOURCE_REV)
    file(GLOB _arrow_inplace_markers "${ARROW_SRC_DIR}/.*_patched")
    if(_arrow_inplace_markers)
        if(_ARROW_PREBUILT_ENABLED)
            message(STATUS
                "Ignoring ZVEC_PREBUILT_ARROW_DIR because non-Git Arrow source "
                "tree ${ARROW_SRC_DIR} already has in-place patch markers")
            set(_ARROW_PREBUILT_ENABLED OFF)
        endif()
    else()
        set(_ARROW_SRC_REV "${ZVEC_ARROW_SOURCE_REV}")
    endif()
    unset(_arrow_inplace_markers)
endif()
if(_ARROW_PREBUILT_ENABLED AND NOT _ARROW_SRC_REV)
    message(STATUS
        "Ignoring ZVEC_PREBUILT_ARROW_DIR because Apache Arrow source revision "
        "could not be determined (set ZVEC_ARROW_SOURCE_REV to override)")
    set(_ARROW_PREBUILT_ENABLED OFF)
endif()

set(_ARROW_MACOS_DEPLOYMENT_TARGET "")
if(APPLE AND NOT IOS)
    set(_ARROW_MACOS_DEPLOYMENT_TARGET "${CMAKE_OSX_DEPLOYMENT_TARGET}")
    if(NOT _ARROW_MACOS_DEPLOYMENT_TARGET AND DEFINED ENV{MACOSX_DEPLOYMENT_TARGET})
        set(_ARROW_MACOS_DEPLOYMENT_TARGET "$ENV{MACOSX_DEPLOYMENT_TARGET}")
    endif()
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

# Build a deterministic compatibility signature for prebuilt Arrow reuse so each
# distinct source/patch revision or build configuration (e.g., Release vs Debug,
# /MT vs /MD CRT, or different compiler/arch/SDK/musl container) installs into
# its own isolated subdirectory under ZVEC_PREBUILT_ARROW_DIR instead of
# overwriting or linking mismatched static libraries.
file(SHA256 "${CMAKE_CURRENT_LIST_FILE}" _ARROW_CMAKE_SHA256)
set(_ARROW_SIG_LINES
    "v2"
    "arrow_rev=${_ARROW_SRC_REV}"
    "arrow_cmake_sha256=${_ARROW_CMAKE_SHA256}"
)
unset(_ARROW_SRC_REV)
unset(_ARROW_CMAKE_SHA256)
file(GLOB _ARROW_PATCH_FILES CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/*.patch")
list(SORT _ARROW_PATCH_FILES)
if(_ARROW_PATCH_FILES)
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${_ARROW_PATCH_FILES})
endif()
foreach(_arrow_patch IN LISTS _ARROW_PATCH_FILES)
    get_filename_component(_arrow_patch_name "${_arrow_patch}" NAME)
    file(SHA256 "${_arrow_patch}" _arrow_patch_sha)
    list(APPEND _ARROW_SIG_LINES "patch:${_arrow_patch_name}=${_arrow_patch_sha}")
endforeach()
unset(_ARROW_PATCH_FILES)
unset(_arrow_patch)
unset(_arrow_patch_name)
unset(_arrow_patch_sha)
list(APPEND _ARROW_SIG_LINES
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
    set(_arrow_sdk_path "${CMAKE_OSX_SYSROOT}")
    if(_arrow_sdk_path AND EXISTS "${_arrow_sdk_path}")
        get_filename_component(_arrow_sdk_path "${_arrow_sdk_path}" REALPATH)
    endif()
    get_filename_component(_ARROW_SYSROOT_NAME "${_arrow_sdk_path}" NAME)
    list(APPEND _ARROW_SIG_LINES
        "osx_arch=${CMAKE_OSX_ARCHITECTURES}"
        "osx_deployment_target=${CMAKE_OSX_DEPLOYMENT_TARGET}"
        "ios_sdk=${_ARROW_SYSROOT_NAME}"
    )
    unset(_arrow_sdk_path)
    unset(_ARROW_SYSROOT_NAME)
elseif(APPLE)
    set(_ARROW_MACOS_EFFECTIVE_SYSROOT "${CMAKE_OSX_SYSROOT}")
    if(NOT _ARROW_MACOS_EFFECTIVE_SYSROOT)
        execute_process(
            COMMAND xcrun --sdk macosx --show-sdk-path
            RESULT_VARIABLE _arrow_sdk_rc
            OUTPUT_VARIABLE _arrow_sdk_out
            OUTPUT_STRIP_TRAILING_WHITESPACE
            ERROR_QUIET
        )
        if(_arrow_sdk_rc EQUAL 0 AND _arrow_sdk_out)
            set(_ARROW_MACOS_EFFECTIVE_SYSROOT "${_arrow_sdk_out}")
        endif()
        unset(_arrow_sdk_rc)
        unset(_arrow_sdk_out)
    endif()
    if(_ARROW_MACOS_EFFECTIVE_SYSROOT AND EXISTS "${_ARROW_MACOS_EFFECTIVE_SYSROOT}")
        get_filename_component(_ARROW_MACOS_EFFECTIVE_SYSROOT "${_ARROW_MACOS_EFFECTIVE_SYSROOT}" REALPATH)
    endif()
    get_filename_component(_ARROW_SYSROOT_NAME "${_ARROW_MACOS_EFFECTIVE_SYSROOT}" NAME)
    list(APPEND _ARROW_SIG_LINES
        "osx_arch=${CMAKE_OSX_ARCHITECTURES}"
        "osx_deployment_target=${_ARROW_MACOS_DEPLOYMENT_TARGET}"
        "macos_sdk=${_ARROW_SYSROOT_NAME}"
    )
    unset(_ARROW_SYSROOT_NAME)
endif()
string(REPLACE ";" "\n" _ARROW_BUILD_SIGNATURE "${_ARROW_SIG_LINES}")
set(_ARROW_BUILD_SIGNATURE "${_ARROW_BUILD_SIGNATURE}\n")
string(SHA256 _ARROW_SIG_HASH "${_ARROW_BUILD_SIGNATURE}")
string(SUBSTRING "${_ARROW_SIG_HASH}" 0 16 _ARROW_SIG_HASH)
unset(_ARROW_SIG_LINES)

set(_ARROW_CACHE_PREFIX "")
set(_ARROW_SIG_FILE "")
set(_ZVEC_USE_PREBUILT_ARROW OFF)
if(_ARROW_PREBUILT_ENABLED)
    set(_ARROW_CACHE_PREFIX "${_ARROW_PREBUILT_ROOT}/${_ARROW_SIG_HASH}")
    set(_ARROW_SIG_FILE "${_ARROW_CACHE_PREFIX}/.zvec_arrow_signature")
    set(_ARROW_CACHE_PRESENT TRUE)
    if(NOT EXISTS "${_ARROW_CACHE_PREFIX}/include/arrow/api.h")
        set(_ARROW_CACHE_PRESENT FALSE)
    endif()
    foreach(_arrow_lib_name IN LISTS _ARROW_LIB_NAMES)
        if(NOT EXISTS "${_ARROW_CACHE_PREFIX}/lib/${_arrow_lib_name}")
            set(_ARROW_CACHE_PRESENT FALSE)
        endif()
    endforeach()
    unset(_arrow_lib_name)

    if(_ARROW_CACHE_PRESENT)
        if(EXISTS "${_ARROW_SIG_FILE}")
            file(READ "${_ARROW_SIG_FILE}" _ARROW_CACHED_SIG)
            if(_ARROW_CACHED_SIG STREQUAL "${_ARROW_BUILD_SIGNATURE}")
                set(_ZVEC_USE_PREBUILT_ARROW ON)
                message(STATUS "Using prebuilt Apache Arrow from ${_ARROW_CACHE_PREFIX}")
                add_custom_target(ARROW.BUILD)
            else()
                message(STATUS "Prebuilt Apache Arrow in ${_ARROW_CACHE_PREFIX} does not match current build signature; rebuilding")
            endif()
            unset(_ARROW_CACHED_SIG)
        else()
            message(STATUS "Prebuilt Apache Arrow in ${_ARROW_CACHE_PREFIX} is missing .zvec_arrow_signature; rebuilding")
        endif()
    endif()
    unset(_ARROW_CACHE_PRESENT)
endif()
unset(_ARROW_SIG_HASH)

if(_ZVEC_USE_PREBUILT_ARROW)
    set(_ARROW_INSTALL_PREFIX "${_ARROW_CACHE_PREFIX}")
    set(_ARROW_INC_DIR "${_ARROW_INSTALL_PREFIX}/include")
    set(_ARROW_LIB_DIR "${_ARROW_INSTALL_PREFIX}/lib")
elseif(_ARROW_PREBUILT_ENABLED)
    # Install into a build-local prefix so ExternalProject INSTALL_BYPRODUCTS
    # stay local to this build tree (preventing `clean` from deleting shared
    # cache archives), then publish a separate copy to _ARROW_CACHE_PREFIX
    # after installation succeeds.
    set(_ARROW_INSTALL_PREFIX "${CMAKE_CURRENT_BINARY_DIR}/arrow/install")
    set(_ARROW_INC_DIR "${_ARROW_INSTALL_PREFIX}/include")
    set(_ARROW_LIB_DIR "${_ARROW_INSTALL_PREFIX}/lib")
else()
    set(_ARROW_INSTALL_PREFIX "${EXTERNAL_BINARY_DIR}/usr/local")
    set(_ARROW_INC_DIR "${EXTERNAL_INC_DIR}")
    set(_ARROW_LIB_DIR "${EXTERNAL_LIB_DIR}")
endif()

set(LIB_PARQUET "${_ARROW_LIB_DIR}/${_ARROW_LIB_PARQUET_NAME}")
set(LIB_ARROW "${_ARROW_LIB_DIR}/${_ARROW_LIB_ARROW_NAME}")
set(LIB_COMPUTE "${_ARROW_LIB_DIR}/${_ARROW_LIB_COMPUTE_NAME}")
set(LIB_ACERO "${_ARROW_LIB_DIR}/${_ARROW_LIB_ACERO_NAME}")
set(LIB_ARROW_DEPENDS "${_ARROW_LIB_DIR}/${_ARROW_LIB_DEPENDS_NAME}")

if(NOT _ZVEC_USE_PREBUILT_ARROW)
set(_ARROW_EFFECTIVE_SRC_DIR "${ARROW_SRC_DIR}")
set(_ARROW_PUBLISH_CACHE_CMD "")
set(_ARROW_CFG_SIG_FILE "${CMAKE_CURRENT_BINARY_DIR}/arrow/.zvec_arrow_configured_signature")
if(_ARROW_PREBUILT_ENABLED)
    # Build and patch Arrow inside an isolated staged copy exported from clean
    # Git HEAD (never mutating ARROW_SRC_DIR and never inheriting stale
    # in-place patches from earlier branches) whenever publishing to a shared
    # cache. Reset staged-src, build, stamp, and local install directories on
    # any signature change so stale objects/patches cannot poison a new entry.
    set(_ARROW_EFFECTIVE_SRC_DIR "${CMAKE_CURRENT_BINARY_DIR}/arrow/staged-src")
    set(_ARROW_LAST_CFG_SIG "")
    if(EXISTS "${_ARROW_CFG_SIG_FILE}")
        file(READ "${_ARROW_CFG_SIG_FILE}" _ARROW_LAST_CFG_SIG)
    endif()
    if(NOT _ARROW_LAST_CFG_SIG STREQUAL "${_ARROW_BUILD_SIGNATURE}"
       OR NOT EXISTS "${_ARROW_EFFECTIVE_SRC_DIR}/cpp/CMakeLists.txt")
        file(REMOVE_RECURSE
            "${_ARROW_EFFECTIVE_SRC_DIR}"
            "${CMAKE_CURRENT_BINARY_DIR}/arrow/src/ARROW.BUILD-build"
            "${CMAKE_CURRENT_BINARY_DIR}/arrow/src/ARROW.BUILD-stamp"
            "${_ARROW_INSTALL_PREFIX}"
        )
        file(GLOB_RECURSE _ARROW_STALE_COMPLETE
            "${CMAKE_CURRENT_BINARY_DIR}/CMakeFiles/*ARROW.BUILD-complete"
        )
        if(_ARROW_STALE_COMPLETE)
            file(REMOVE ${_ARROW_STALE_COMPLETE})
        endif()
        unset(_ARROW_STALE_COMPLETE)

        file(MAKE_DIRECTORY "${_ARROW_EFFECTIVE_SRC_DIR}")
        if(_ARROW_GIT_REV)
            set(_arrow_src_tar "${CMAKE_CURRENT_BINARY_DIR}/arrow/arrow_staged_src.tar")
            # Export the exact commit recorded in the signature and exclude
            # python/ (unused by C++ builds; contains the python/cmake_modules
            # symlink that can fail extraction on Windows without symlink privs).
            execute_process(
                COMMAND "${GIT_EXECUTABLE}" -c safe.directory=* -C "${ARROW_SRC_DIR}"
                        archive --format=tar -o "${_arrow_src_tar}" "${_ARROW_GIT_REV}"
                        -- . ":(exclude)python"
                RESULT_VARIABLE _arrow_archive_rc
                ERROR_VARIABLE _arrow_archive_err
            )
            if(NOT _arrow_archive_rc EQUAL 0)
                file(REMOVE "${_arrow_src_tar}")
                message(FATAL_ERROR "Failed to archive clean Apache Arrow source from ${ARROW_SRC_DIR}:\n${_arrow_archive_err}")
            endif()
            execute_process(
                COMMAND "${CMAKE_COMMAND}" -E tar xf "${_arrow_src_tar}"
                WORKING_DIRECTORY "${_ARROW_EFFECTIVE_SRC_DIR}"
                RESULT_VARIABLE _arrow_untar_rc
                ERROR_VARIABLE _arrow_untar_err
            )
            file(REMOVE "${_arrow_src_tar}")
            if(NOT _arrow_untar_rc EQUAL 0)
                message(FATAL_ERROR "Failed to extract staged Apache Arrow source into ${_ARROW_EFFECTIVE_SRC_DIR}:\n${_arrow_untar_err}")
            endif()
            unset(_arrow_src_tar)
            unset(_arrow_archive_rc)
            unset(_arrow_archive_err)
            unset(_arrow_untar_rc)
            unset(_arrow_untar_err)
        else()
            file(COPY "${ARROW_SRC_DIR}/" DESTINATION "${_ARROW_EFFECTIVE_SRC_DIR}")
        endif()
        # Initialize a local .git boundary in staged-src so `git apply` inside
        # apply_patch_once never walks up into a parent repository when the
        # build directory sits inside the workspace.
        if(GIT_EXECUTABLE)
            execute_process(
                COMMAND "${GIT_EXECUTABLE}" init -q "${_ARROW_EFFECTIVE_SRC_DIR}"
                RESULT_VARIABLE _arrow_init_rc
                ERROR_VARIABLE _arrow_init_err
            )
            if(NOT _arrow_init_rc EQUAL 0)
                message(FATAL_ERROR "Failed to initialize staged Apache Arrow source boundary:\n${_arrow_init_err}")
            endif()
            unset(_arrow_init_rc)
            unset(_arrow_init_err)
        endif()
        file(WRITE "${_ARROW_CFG_SIG_FILE}" "${_ARROW_BUILD_SIGNATURE}")
    else()
        # Same signature, cache entry missing/invalidated: clear install/done
        # stamps (including multi-config stamp subdirs) so INSTALL_COMMAND
        # re-runs and repopulates _ARROW_CACHE_PREFIX.
        file(GLOB_RECURSE _ARROW_STALE_STAMPS
            "${CMAKE_CURRENT_BINARY_DIR}/arrow/src/ARROW.BUILD-stamp/*-install"
            "${CMAKE_CURRENT_BINARY_DIR}/arrow/src/ARROW.BUILD-stamp/*-done"
            "${CMAKE_CURRENT_BINARY_DIR}/CMakeFiles/*ARROW.BUILD-complete"
        )
        if(_ARROW_STALE_STAMPS)
            file(REMOVE ${_ARROW_STALE_STAMPS})
        endif()
        unset(_ARROW_STALE_STAMPS)
    endif()
    unset(_ARROW_LAST_CFG_SIG)

    # Publish a separate copy into _ARROW_CACHE_PREFIX via a locked staging
    # script inside INSTALL_COMMAND (never via an ALWAYS step). The script
    # skips publishing if a valid cache entry for the exact signature already
    # exists, protecting concurrent or pre-configured cache consumers even if
    # this producer runs `clean` and rebuilds without reconfiguring.
    set(_ARROW_SIG_STAGE_FILE "${CMAKE_CURRENT_BINARY_DIR}/.zvec_arrow_signature")
    file(WRITE "${_ARROW_SIG_STAGE_FILE}" "${_ARROW_BUILD_SIGNATURE}")
    file(TO_CMAKE_PATH "${_ARROW_INSTALL_PREFIX}" _arrow_local_prefix_norm)
    file(TO_CMAKE_PATH "${_ARROW_SIG_STAGE_FILE}" _arrow_sig_stage_norm)
    set(_ARROW_PUBLISH_SCRIPT "${CMAKE_CURRENT_BINARY_DIR}/publish_prebuilt_arrow.cmake")
    file(WRITE "${_ARROW_PUBLISH_SCRIPT}"
        "set(CACHE_ROOT \"${_ARROW_PREBUILT_ROOT}\")\n"
        "set(CACHE_PREFIX \"${_ARROW_CACHE_PREFIX}\")\n"
        "set(LOCAL_PREFIX \"${_arrow_local_prefix_norm}\")\n"
        "set(SIG_STAGE_FILE \"${_arrow_sig_stage_norm}\")\n"
        "set(SIG_FILE \"${_ARROW_SIG_FILE}\")\n"
        "set(LIB_NAMES \"${_ARROW_LIB_NAMES}\")\n"
    )
    file(APPEND "${_ARROW_PUBLISH_SCRIPT}" [=[
function(_publish_prebuilt_arrow)
    file(MAKE_DIRECTORY "${CACHE_ROOT}")
    file(LOCK "${CACHE_ROOT}/.zvec_arrow_publish.lock" GUARD FUNCTION TIMEOUT 600)

    set(_already_valid TRUE)
    if(NOT EXISTS "${CACHE_PREFIX}/include/arrow/api.h" OR NOT EXISTS "${SIG_FILE}")
        set(_already_valid FALSE)
    else()
        file(READ "${SIG_FILE}" _existing_sig)
        file(READ "${SIG_STAGE_FILE}" _expected_sig)
        if(NOT _existing_sig STREQUAL "${_expected_sig}")
            set(_already_valid FALSE)
        endif()
    endif()
    if(_already_valid)
        foreach(_lib IN LISTS LIB_NAMES)
            if(NOT EXISTS "${CACHE_PREFIX}/lib/${_lib}")
                set(_already_valid FALSE)
                break()
            endif()
        endforeach()
    endif()
    if(_already_valid)
        return()
    endif()

    string(RANDOM LENGTH 8 _rand)
    set(_stage "${CACHE_PREFIX}.tmp.${_rand}")
    file(REMOVE_RECURSE "${_stage}")
    file(MAKE_DIRECTORY "${_stage}")
    file(COPY "${LOCAL_PREFIX}/include" DESTINATION "${_stage}")
    file(COPY "${LOCAL_PREFIX}/lib" DESTINATION "${_stage}")
    file(COPY_FILE "${SIG_STAGE_FILE}" "${_stage}/.zvec_arrow_signature")
    file(REMOVE_RECURSE "${CACHE_PREFIX}")
    file(RENAME "${_stage}" "${CACHE_PREFIX}")
endfunction()
_publish_prebuilt_arrow()
]=])
    set(_ARROW_PUBLISH_CACHE_CMD
        COMMAND "${CMAKE_COMMAND}" -P "${_ARROW_PUBLISH_SCRIPT}"
    )
    unset(_ARROW_SIG_STAGE_FILE)
    unset(_arrow_local_prefix_norm)
    unset(_arrow_sig_stage_norm)
    unset(_ARROW_PUBLISH_SCRIPT)
else()
    if(EXISTS "${_ARROW_CFG_SIG_FILE}")
        # A prior configure in this build tree used staged-src; clear
        # Arrow-specific build/stamp state (without touching the shared
        # external/usr/local prefix) so switching SOURCE_DIR back to
        # ARROW_SRC_DIR does not hit a CMAKE_HOME_DIRECTORY mismatch, and so
        # re-enabling ZVEC_PREBUILT_ARROW_DIR later rebuilds cleanly.
        file(REMOVE_RECURSE
            "${CMAKE_CURRENT_BINARY_DIR}/arrow/staged-src"
            "${CMAKE_CURRENT_BINARY_DIR}/arrow/src/ARROW.BUILD-build"
            "${CMAKE_CURRENT_BINARY_DIR}/arrow/src/ARROW.BUILD-stamp"
            "${CMAKE_CURRENT_BINARY_DIR}/arrow/install"
        )
        file(GLOB_RECURSE _ARROW_STALE_COMPLETE
            "${CMAKE_CURRENT_BINARY_DIR}/CMakeFiles/*ARROW.BUILD-complete"
        )
        if(_ARROW_STALE_COMPLETE)
            file(REMOVE ${_ARROW_STALE_COMPLETE})
        endif()
        unset(_ARROW_STALE_COMPLETE)
        file(REMOVE "${_ARROW_CFG_SIG_FILE}")
    endif()
endif()
unset(_ARROW_CFG_SIG_FILE)
unset(_ARROW_GIT_REV)
endif()

file(MAKE_DIRECTORY "${_ARROW_INC_DIR}")
file(MAKE_DIRECTORY "${_ARROW_LIB_DIR}")

if(NOT _ZVEC_USE_PREBUILT_ARROW)
if(ANDROID)
        set(ARROW_PATCH ${CMAKE_CURRENT_SOURCE_DIR}/arrow.android.patch)
        apply_patch_once("arrow_android_fix" "${_ARROW_EFFECTIVE_SRC_DIR}" "${ARROW_PATCH}")
elseif(IOS)
        set(ARROW_IOS_PATCH ${CMAKE_CURRENT_SOURCE_DIR}/arrow.ios.patch)
        apply_patch_once("arrow_ios_fix" "${_ARROW_EFFECTIVE_SRC_DIR}" "${ARROW_IOS_PATCH}")
elseif(ZVEC_ON_MUSL)
        set(ARROW_PATCH ${CMAKE_CURRENT_SOURCE_DIR}/arrow.patch)
        apply_patch_once("arrow_fix" "${_ARROW_EFFECTIVE_SRC_DIR}" "${ARROW_PATCH}")
        set(ARROW_ALPINE_PATCH ${CMAKE_CURRENT_SOURCE_DIR}/arrow.alpinelinux.patch)
        apply_patch_once("arrow_alpine_fix" "${_ARROW_EFFECTIVE_SRC_DIR}" "${ARROW_ALPINE_PATCH}")
else()
        set(ARROW_PATCH ${CMAKE_CURRENT_SOURCE_DIR}/arrow.patch)
        apply_patch_once("arrow_fix" "${_ARROW_EFFECTIVE_SRC_DIR}" "${ARROW_PATCH}")
endif()
if(APPLE AND NOT IOS)
        set(ARROW_MACOS_PATCH ${CMAKE_CURRENT_SOURCE_DIR}/arrow.macos.patch)
        apply_patch_once("arrow_macos_ep_fix" "${_ARROW_EFFECTIVE_SRC_DIR}" "${ARROW_MACOS_PATCH}")
endif()
if(MSVC)
        set(ARROW_WIN_PATCH ${CMAKE_CURRENT_SOURCE_DIR}/arrow.windows.patch)
        apply_patch_once("arrow_windows_crt_fix" "${_ARROW_EFFECTIVE_SRC_DIR}" "${ARROW_WIN_PATCH}")
        if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(ARM64|arm64|aarch64)$")
                set(ARROW_WIN_ARM64_PATCH ${CMAKE_CURRENT_SOURCE_DIR}/arrow.windows-arm64.patch)
                apply_patch_once("arrow_windows_arm64_fix" "${_ARROW_EFFECTIVE_SRC_DIR}" "${ARROW_WIN_ARM64_PATCH}")
        endif()
endif()
# Trim unused compute kernels to reduce binary size (~14MB savings)
set(ARROW_SLIM_COMPUTE_PATCH ${CMAKE_CURRENT_SOURCE_DIR}/arrow.slim_compute.patch)
apply_patch_once("arrow_slim_compute" "${_ARROW_EFFECTIVE_SRC_DIR}" "${ARROW_SLIM_COMPUTE_PATCH}")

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
                SOURCE_DIR "${_ARROW_EFFECTIVE_SRC_DIR}"
                DOWNLOAD_COMMAND ""
                BUILD_IN_SOURCE false
                CONFIGURE_COMMAND "${CMAKE_COMMAND}" -E env ${_ARROW_NINJA_ENV_ARGS} ${CONFIGURE_ENV_LIST} -- "${CMAKE_COMMAND}" ${_ARROW_GENERATOR_ARGS} ${_ARROW_MAKE_PROGRAM_ARGS} ${_ARROW_MULTI_CONFIG_CONFIGURE_ARGS} ${CMAKE_CACHE_ARGS} ${_ARROW_COMPILER_LAUNCHER_ARGS} ${_ARROW_COMPILER_ARGS} -DCMAKE_BUILD_TYPE=${ARROW_CMAKE_BUILD_TYPE} -DCMAKE_DEBUG_POSTFIX= -DARROW_BUILD_SHARED=OFF -DARROW_ACERO=ON -DARROW_FILESYSTEM=ON -DARROW_DATASET=OFF -DARROW_PARQUET=ON -DARROW_COMPUTE=ON -DARROW_WITH_ZLIB=OFF -DARROW_DEPENDENCY_SOURCE=BUNDLED -DWITH_OPENSSL=OFF -DARROW_MIMALLOC=OFF -DCMAKE_INSTALL_LIBDIR=lib -DCMAKE_TOOLCHAIN_FILE=${CMAKE_TOOLCHAIN_FILE} -DANDROID_ABI=${ANDROID_ABI} -DANDROID_NATIVE_API_LEVEL=${ANDROID_NATIVE_API_LEVEL} -DARROW_WITH_MUSL=OFF "<SOURCE_DIR>/cpp"
                BUILD_COMMAND ${_ARROW_BUILD_ENV_PREFIX} "${CMAKE_COMMAND}" --build . --parallel ${NPROC} ${_ARROW_CONFIG_ARGS}
                INSTALL_COMMAND "${CMAKE_COMMAND}" --install "<BINARY_DIR>" --prefix=${_ARROW_INSTALL_PREFIX} ${_ARROW_CONFIG_ARGS} ${_ARROW_PUBLISH_CACHE_CMD}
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
                SOURCE_DIR "${_ARROW_EFFECTIVE_SRC_DIR}"
                DOWNLOAD_COMMAND ""
                BUILD_IN_SOURCE false
                CONFIGURE_COMMAND "${CMAKE_COMMAND}" -E env ${_ARROW_NINJA_ENV_ARGS} ${_arrow_ios_env} -- "${CMAKE_COMMAND}" ${_ARROW_GENERATOR_ARGS} ${_ARROW_MAKE_PROGRAM_ARGS} ${_ARROW_MULTI_CONFIG_CONFIGURE_ARGS} ${CMAKE_CACHE_ARGS} ${_ARROW_COMPILER_LAUNCHER_ARGS} ${_ARROW_COMPILER_ARGS} -DCMAKE_BUILD_TYPE=${ARROW_CMAKE_BUILD_TYPE} -DCMAKE_DEBUG_POSTFIX= -DARROW_BUILD_SHARED=OFF -DARROW_ACERO=ON -DARROW_FILESYSTEM=ON -DARROW_DATASET=OFF -DARROW_PARQUET=ON -DARROW_COMPUTE=ON -DARROW_WITH_ZLIB=OFF -DARROW_DEPENDENCY_SOURCE=BUNDLED -DWITH_OPENSSL=OFF -DARROW_MIMALLOC=OFF -DCMAKE_INSTALL_LIBDIR=lib -DCMAKE_SYSTEM_NAME=iOS -DCMAKE_OSX_DEPLOYMENT_TARGET=${CMAKE_OSX_DEPLOYMENT_TARGET} -DCMAKE_OSX_ARCHITECTURES=${CMAKE_OSX_ARCHITECTURES} -DCMAKE_OSX_SYSROOT=${CMAKE_OSX_SYSROOT} -DARROW_CPU_FLAG=${IOS_ARROW_CPU_FLAG} "<SOURCE_DIR>/cpp"
                BUILD_COMMAND "${CMAKE_COMMAND}" -E env ${_ARROW_NINJA_ENV_ARGS} "IPHONEOS_DEPLOYMENT_TARGET=${CMAKE_OSX_DEPLOYMENT_TARGET}" -- "${CMAKE_COMMAND}" --build . --parallel ${NPROC} ${_ARROW_CONFIG_ARGS}
                INSTALL_COMMAND "${CMAKE_COMMAND}" --install "<BINARY_DIR>" --prefix=${_ARROW_INSTALL_PREFIX} ${_ARROW_CONFIG_ARGS} ${_ARROW_PUBLISH_CACHE_CMD}
                INSTALL_BYPRODUCTS ${LIB_PARQUET} ${LIB_ARROW} ${LIB_COMPUTE} ${LIB_ACERO} ${LIB_ARROW_DEPENDS}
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
                SOURCE_DIR "${_ARROW_EFFECTIVE_SRC_DIR}"
                DOWNLOAD_COMMAND ""
                BUILD_IN_SOURCE false
                CONFIGURE_COMMAND "${CMAKE_COMMAND}" -E env ${_ARROW_NINJA_ENV_ARGS} ${CONFIGURE_ENV_LIST} -- "${CMAKE_COMMAND}" ${_ARROW_MAKE_PROGRAM_ARGS} ${CMAKE_CACHE_ARGS} ${ARROW_EXTRA_CMAKE_ARGS} ${_ARROW_COMPILER_LAUNCHER_ARGS} ${_ARROW_COMPILER_ARGS} -DCMAKE_BUILD_TYPE=$<CONFIG> -DCMAKE_DEBUG_POSTFIX= -DARROW_BUILD_SHARED=OFF -DARROW_ACERO=ON -DARROW_FILESYSTEM=ON -DARROW_DATASET=OFF -DARROW_PARQUET=ON -DARROW_COMPUTE=ON -DARROW_WITH_ZLIB=OFF -DARROW_DEPENDENCY_SOURCE=BUNDLED -DWITH_OPENSSL=OFF -DARROW_MIMALLOC=OFF -DCMAKE_INSTALL_LIBDIR=lib "<SOURCE_DIR>/cpp"
                BUILD_COMMAND ${_ARROW_BUILD_ENV_PREFIX} "${CMAKE_COMMAND}" --build . --parallel ${NPROC} --config $<CONFIG>
                INSTALL_COMMAND "${CMAKE_COMMAND}" --install "<BINARY_DIR>" --prefix=${_ARROW_INSTALL_PREFIX} --config $<CONFIG> ${_ARROW_PUBLISH_CACHE_CMD}
                INSTALL_BYPRODUCTS ${LIB_PARQUET} ${LIB_ARROW} ${LIB_COMPUTE} ${LIB_ACERO} ${LIB_ARROW_DEPENDS}
                LOG_DOWNLOAD ON
                LOG_CONFIGURE ON
                LOG_BUILD ON
                LOG_INSTALL ON
                LOG_OUTPUT_ON_FAILURE ON
        )
else ()
    # Forward macOS deployment target, architectures, and SDK to Arrow and its
    # nested ExternalProjects so compiled objects always match the signature.
    set(_ARROW_MACOS_CMAKE_ARGS "")
    set(_ARROW_MACOS_ENV_OPTIONS "")
    set(_ARROW_MACOS_ENV_ARGS "")
    if(APPLE)
        if(_ARROW_MACOS_DEPLOYMENT_TARGET)
            list(APPEND _ARROW_MACOS_CMAKE_ARGS
                "-DCMAKE_OSX_DEPLOYMENT_TARGET=${_ARROW_MACOS_DEPLOYMENT_TARGET}")
            list(APPEND _ARROW_MACOS_ENV_ARGS
                "MACOSX_DEPLOYMENT_TARGET=${_ARROW_MACOS_DEPLOYMENT_TARGET}")
        else()
            list(APPEND _ARROW_MACOS_ENV_OPTIONS "--unset=MACOSX_DEPLOYMENT_TARGET")
        endif()
        if(CMAKE_OSX_ARCHITECTURES)
            string(REPLACE ";" "\\$<SEMICOLON>" _arrow_osx_arch_arg "${CMAKE_OSX_ARCHITECTURES}")
            list(APPEND _ARROW_MACOS_CMAKE_ARGS
                "-DCMAKE_OSX_ARCHITECTURES=${_arrow_osx_arch_arg}")
            unset(_arrow_osx_arch_arg)
            list(LENGTH CMAKE_OSX_ARCHITECTURES _arrow_osx_arch_count)
            if(_arrow_osx_arch_count EQUAL 1)
                if(CMAKE_OSX_ARCHITECTURES MATCHES "^(arm64|aarch64)$")
                    list(APPEND _ARROW_MACOS_CMAKE_ARGS "-DARROW_CPU_FLAG=aarch64")
                elseif(CMAKE_OSX_ARCHITECTURES MATCHES "^(x86_64|amd64)$")
                    list(APPEND _ARROW_MACOS_CMAKE_ARGS "-DARROW_CPU_FLAG=x86")
                endif()
            else()
                # Universal builds combine incompatible ISAs (e.g. arm64;x86_64),
                # so disable architecture-specific Arrow SIMD flags.
                list(APPEND _ARROW_MACOS_CMAKE_ARGS
                    "-DARROW_SIMD_LEVEL=NONE"
                    "-DARROW_RUNTIME_SIMD_LEVEL=NONE")
            endif()
            unset(_arrow_osx_arch_count)
        endif()
        if(_ARROW_MACOS_EFFECTIVE_SYSROOT)
            list(APPEND _ARROW_MACOS_CMAKE_ARGS
                "-DCMAKE_OSX_SYSROOT=${_ARROW_MACOS_EFFECTIVE_SYSROOT}")
        endif()
    endif()
    set(_ARROW_UNIX_BUILD_ENV_PREFIX "")
    if(_ARROW_NINJA_ENV_ARGS OR _ARROW_MACOS_ENV_OPTIONS OR _ARROW_MACOS_ENV_ARGS)
        set(_ARROW_UNIX_BUILD_ENV_PREFIX
            "${CMAKE_COMMAND}" -E env ${_ARROW_NINJA_ENV_ARGS} ${_ARROW_MACOS_ENV_OPTIONS} ${_ARROW_MACOS_ENV_ARGS} --)
    endif()
    ExternalProject_Add(
            ARROW.BUILD PREFIX arrow
            SOURCE_DIR "${_ARROW_EFFECTIVE_SRC_DIR}"
            DOWNLOAD_COMMAND ""
            BUILD_IN_SOURCE false
            CONFIGURE_COMMAND "${CMAKE_COMMAND}" -E env ${_ARROW_NINJA_ENV_ARGS} ${_ARROW_MACOS_ENV_OPTIONS} ${_ARROW_MACOS_ENV_ARGS} ${CONFIGURE_ENV_LIST} -- "${CMAKE_COMMAND}" ${_ARROW_GENERATOR_ARGS} ${_ARROW_MAKE_PROGRAM_ARGS} ${_ARROW_MULTI_CONFIG_CONFIGURE_ARGS} ${CMAKE_CACHE_ARGS} ${_ARROW_COMPILER_LAUNCHER_ARGS} ${_ARROW_COMPILER_ARGS} ${_ARROW_MACOS_CMAKE_ARGS} ${_ARROW_SIZE_FLAGS} -DCMAKE_BUILD_TYPE=${ARROW_CMAKE_BUILD_TYPE} -DCMAKE_DEBUG_POSTFIX= -DARROW_BUILD_SHARED=OFF -DARROW_ACERO=ON -DARROW_FILESYSTEM=ON -DARROW_DATASET=OFF -DARROW_PARQUET=ON -DARROW_COMPUTE=ON -DARROW_WITH_ZLIB=OFF -DARROW_DEPENDENCY_SOURCE=BUNDLED -DWITH_OPENSSL=OFF -DARROW_MIMALLOC=OFF -DCMAKE_INSTALL_LIBDIR=lib "<SOURCE_DIR>/cpp"
            BUILD_COMMAND ${_ARROW_UNIX_BUILD_ENV_PREFIX} "${CMAKE_COMMAND}" --build . --parallel ${NPROC} ${_ARROW_CONFIG_ARGS}
            INSTALL_COMMAND "${CMAKE_COMMAND}" --install "<BINARY_DIR>" --prefix=${_ARROW_INSTALL_PREFIX} ${_ARROW_CONFIG_ARGS} ${_ARROW_PUBLISH_CACHE_CMD}
            INSTALL_BYPRODUCTS ${LIB_PARQUET} ${LIB_ARROW} ${LIB_COMPUTE} ${LIB_ACERO} ${LIB_ARROW_DEPENDS}
            LOG_DOWNLOAD ON
            LOG_CONFIGURE ON
            LOG_BUILD ON
            LOG_INSTALL ON
            # Surface nested configure/build errors in CI instead of only
            # pointing to log files on the temporary runner.
            LOG_OUTPUT_ON_FAILURE ON
    )
    unset(_ARROW_MACOS_CMAKE_ARGS)
    unset(_ARROW_MACOS_ENV_OPTIONS)
    unset(_ARROW_MACOS_ENV_ARGS)
    unset(_ARROW_UNIX_BUILD_ENV_PREFIX)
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
