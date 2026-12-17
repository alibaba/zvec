include(${PROJECT_ROOT_DIR}/cmake/bazel.cmake)
include(${PROJECT_ROOT_DIR}/cmake/option.cmake)

# Add repository
cc_directory(ailego)
cc_directory(turbo)
cc_directory(core)
cc_directory(db)
cc_directory(binding)

# =============================================================================
# Build ALL-IN-ONE C++ Shared Libraries
# =============================================================================
# Merges zvec internal static libraries into shared libraries while preserving
# C++ symbols for direct C++ linking. Windows uses component-owned object
# variants so DLL export definitions never leak into static or plugin targets.

include(GNUInstallDirs)
find_package(Threads REQUIRED)

# =============================================================================
# Public header installation
# =============================================================================
# src/include is a *build* directory, not the published API surface: it also
# holds the engine internals (zvec/core/framework/**, most of zvec/ailego/**).
# Installing it wholesale ships every engine header where the stable API only
# needs 18, inviting users to depend on an unstable surface.  The stable
# closure is therefore installed from an explicit manifest -- the whitelist
# approach LevelDB uses, and the opposite of Arrow's ARROW_INSTALL_ALL_HEADERS
# -- and the engine headers are not installed at all.  They were never a
# published capability, and libzvec exports the engine API regardless, so a
# consumer that wants them builds zvec from source and reads them straight out
# of this directory.
#
# cmake/zvec_public_headers.cmake mirrors the real include graph and is kept
# honest by scripts/check_public_headers.py (rules 6 and 7).
include(${PROJECT_ROOT_DIR}/cmake/zvec_public_headers.cmake)

set(ZVEC_INCLUDE_ROOT ${PROJECT_ROOT_DIR}/src/include)
foreach(ZVEC_PUBLIC_HEADER ${ZVEC_STABLE_PUBLIC_HEADERS})
  if(NOT EXISTS ${ZVEC_INCLUDE_ROOT}/${ZVEC_PUBLIC_HEADER})
    message(FATAL_ERROR
        "ZVEC_STABLE_PUBLIC_HEADERS lists a missing header: ${ZVEC_PUBLIC_HEADER}")
  endif()
  get_filename_component(ZVEC_PUBLIC_HEADER_DIR ${ZVEC_PUBLIC_HEADER} DIRECTORY)
  install(
      FILES ${ZVEC_INCLUDE_ROOT}/${ZVEC_PUBLIC_HEADER}
      DESTINATION "${CMAKE_INSTALL_INCDIR}/${ZVEC_PUBLIC_HEADER_DIR}"
  )
endforeach()

install(
    FILES ${PROJECT_ROOT_DIR}/src/include/zvec/README.md
    DESTINATION "${CMAKE_INSTALL_INCDIR}/zvec"
)

# No engine header directory is installed: not zvec/core, not zvec/ailego, not
# zvec/turbo.  The manifest above is the complete header set, and it reaches no
# engine header -- the three zvec/detail/ headers absorbed what zvec/db/** used
# to need from zvec/core and zvec/ailego.  .github/cmake/sdk-smoke asserts the
# absence of all three directories on every packaged tree, so a future install
# rule that reintroduces one fails CI instead of widening the surface silently.

function(zvec_add_all_in_one_shared TARGET_NAME OUTPUT_NAME)
    cmake_parse_arguments(ZVEC_ALLIN "SKIP_INSTALL" "EXPORT_SYMBOLS"
        "LIBS;EXPORT_COMPONENTS" ${ARGN})
    if(NOT ZVEC_ALLIN_LIBS)
        message(FATAL_ERROR "zvec_add_all_in_one_shared requires LIBS")
    endif()
    # Base path (without .txt / .lds) of the link-time export whitelist.
    if(NOT ZVEC_ALLIN_EXPORT_SYMBOLS)
        set(ZVEC_ALLIN_EXPORT_SYMBOLS
            ${CMAKE_CURRENT_SOURCE_DIR}/exported_symbols_cpp)
    endif()

    foreach(ZVEC_ALLIN_LIB ${ZVEC_ALLIN_LIBS})
        if(NOT TARGET ${ZVEC_ALLIN_LIB})
            message(FATAL_ERROR "Target ${ZVEC_ALLIN_LIB} is required by ${TARGET_NAME}")
        endif()
    endforeach()
    foreach(ZVEC_ALLIN_EXPORT_COMPONENT ${ZVEC_ALLIN_EXPORT_COMPONENTS})
        if(NOT ZVEC_ALLIN_EXPORT_COMPONENT IN_LIST ZVEC_ALLIN_LIBS)
            message(FATAL_ERROR
                "Export component ${ZVEC_ALLIN_EXPORT_COMPONENT} is not part of ${TARGET_NAME}")
        endif()
    endforeach()

    file(WRITE ${CMAKE_CURRENT_BINARY_DIR}/${TARGET_NAME}_stub.cc
        "// Auto-generated stub for ${TARGET_NAME}\n"
    )

    add_library(${TARGET_NAME} SHARED
        ${CMAKE_CURRENT_BINARY_DIR}/${TARGET_NAME}_stub.cc
    )

    set_target_properties(${TARGET_NAME} PROPERTIES
        OUTPUT_NAME "${OUTPUT_NAME}"
        POSITION_INDEPENDENT_CODE ON
    )
    if(WIN32)
        set_target_properties(${TARGET_NAME} PROPERTIES
            WINDOWS_EXPORT_ALL_SYMBOLS OFF
        )
    endif()
    if(WIN32)
        set_target_properties(${TARGET_NAME} PROPERTIES
            ARCHIVE_OUTPUT_NAME "${TARGET_NAME}"
        )
    endif()
    target_compile_features(${TARGET_NAME} PUBLIC cxx_std_17)

    if(WIN32)
        foreach(ZVEC_ALLIN_LIB ${ZVEC_ALLIN_LIBS})
            if(ZVEC_ALLIN_LIB IN_LIST ZVEC_ALLIN_EXPORT_COMPONENTS)
                set(ZVEC_ALLIN_OBJECT_TARGET ${ZVEC_ALLIN_LIB}_export_objects)
            else()
                set(ZVEC_ALLIN_OBJECT_TARGET ${ZVEC_ALLIN_LIB}_objects)
            endif()
            if(NOT TARGET ${ZVEC_ALLIN_OBJECT_TARGET})
                message(FATAL_ERROR
                    "Object target ${ZVEC_ALLIN_OBJECT_TARGET} is required by ${TARGET_NAME}")
            endif()
            target_sources(${TARGET_NAME} PRIVATE
                $<TARGET_OBJECTS:${ZVEC_ALLIN_OBJECT_TARGET}>
            )
        endforeach()

        set(ZVEC_ALLIN_LINK_LIBS)
        foreach(ZVEC_ALLIN_LIB ${ZVEC_ALLIN_LIBS})
            get_target_property(ZVEC_ALLIN_LIB_DEPS ${ZVEC_ALLIN_LIB} LINK_LIBRARIES)
            if(NOT ZVEC_ALLIN_LIB_DEPS)
                continue()
            endif()
            foreach(ZVEC_ALLIN_LIB_DEP ${ZVEC_ALLIN_LIB_DEPS})
                if(NOT ZVEC_ALLIN_LIB_DEP IN_LIST ZVEC_ALLIN_LIBS)
                    list(APPEND ZVEC_ALLIN_LINK_LIBS ${ZVEC_ALLIN_LIB_DEP})
                endif()
            endforeach()
        endforeach()
        list(APPEND ZVEC_ALLIN_LINK_LIBS Threads::Threads)
        list(REMOVE_DUPLICATES ZVEC_ALLIN_LINK_LIBS)
        target_link_libraries(${TARGET_NAME}
            PRIVATE
                ${ZVEC_ALLIN_LINK_LIBS}
        )
    elseif(APPLE)
        foreach(ZVEC_ALLIN_LIB ${ZVEC_ALLIN_LIBS})
            list(APPEND ZVEC_ALLIN_WA_OPTIONS
                -Wl,-force_load,$<TARGET_FILE:${ZVEC_ALLIN_LIB}>
            )
        endforeach()

        target_link_options(${TARGET_NAME} PRIVATE ${ZVEC_ALLIN_WA_OPTIONS})
        target_link_libraries(${TARGET_NAME}
            PRIVATE
                ${ZVEC_ALLIN_LIBS}
                Threads::Threads
                ${CMAKE_DL_LIBS}
        )
    else()
        target_link_libraries(${TARGET_NAME}
            PRIVATE
                -Wl,--whole-archive
                    ${ZVEC_ALLIN_LIBS}
                -Wl,--no-whole-archive
                Threads::Threads
                ${CMAKE_DL_LIBS}
        )

        # Try static linking of libstdc++ and libgcc for better portability.
        set(ALLIN_STATIC_LIBS_FOUND FALSE)
        execute_process(
            COMMAND ${CMAKE_CXX_COMPILER} -print-file-name=libstdc++.a
            OUTPUT_VARIABLE ALLIN_LIBSTDCPP_PATH
            OUTPUT_STRIP_TRAILING_WHITESPACE
        )
        execute_process(
            COMMAND ${CMAKE_CXX_COMPILER} -print-file-name=libgcc.a
            OUTPUT_VARIABLE ALLIN_LIBGCC_PATH
            OUTPUT_STRIP_TRAILING_WHITESPACE
        )
        if(EXISTS "${ALLIN_LIBSTDCPP_PATH}" AND EXISTS "${ALLIN_LIBGCC_PATH}")
            if(IS_ABSOLUTE "${ALLIN_LIBSTDCPP_PATH}" AND IS_ABSOLUTE "${ALLIN_LIBGCC_PATH}")
                set(ALLIN_STATIC_LIBS_FOUND TRUE)
            endif()
        endif()
        if(ALLIN_STATIC_LIBS_FOUND)
            target_link_options(${TARGET_NAME} PRIVATE -static-libstdc++ -static-libgcc)
            message(STATUS "${TARGET_NAME}: Using static libstdc++ and libgcc")
        else()
            message(STATUS "${TARGET_NAME}: Using dynamic linking for libstdc++ and libgcc")
        endif()
    endif()

    # Restrict the exported symbols to zvec's own public C++ API.  All
    # third-party symbols (arrow, rocksdb, parquet, antlr4) are hidden, and
    # unreferenced code is dead-stripped to reduce the shared library size.
    # The public C++ headers never expose third-party types, so hiding them is
    # safe for external C++ consumers.
    #
    # Two granularities, selected per target through EXPORT_SYMBOLS:
    #   exported_symbols_cpp.*  namespace-wide ("__ZN4zvec*").  Used by the
    #                           standalone engine libraries, whose whole
    #                           zvec::core / zvec::ailego / zvec::turbo surface
    #                           is their API.
    #   exported_symbols_zvec.* generated from the published headers, so libzvec
    #                           exports exactly what a consumer can name --
    #                           under a third of what the namespace-wide list
    #                           would export.  Regenerate with
    #                           scripts/generate_export_whitelist.py --write.
    #
    # Note the lists are only applied to non-Debug builds: Debug keeps the full
    # symbol table so that in-tree debugging and crash symbolication are not
    # affected.  A consequence is that Debug exports a superset of Release.
    #
    # The Debug test is a per-configuration generator expression rather than
    # if(CMAKE_BUILD_TYPE ...): a multi-config generator (Xcode, Visual Studio,
    # Ninja Multi-Config) leaves CMAKE_BUILD_TYPE empty at configure time, so a
    # plain if() sees "not Debug" and applies the whitelist to every
    # configuration -- silently retracting the promise above for exactly the
    # developers it was written for.  $<CONFIG:Debug> is evaluated per
    # configuration instead, and is equally correct for single-config generators.
    if(APPLE)
        set(_ZVEC_ALLIN_EXPORTS ${ZVEC_ALLIN_EXPORT_SYMBOLS}.txt)
        target_link_options(${TARGET_NAME} PRIVATE
            "$<$<NOT:$<CONFIG:Debug>>:-Wl,-exported_symbols_list,${_ZVEC_ALLIN_EXPORTS}>"
            "$<$<NOT:$<CONFIG:Debug>>:-Wl,-dead_strip>")
        set_property(TARGET ${TARGET_NAME} APPEND PROPERTY
            LINK_DEPENDS ${_ZVEC_ALLIN_EXPORTS})
    elseif(UNIX)
        set(_ZVEC_ALLIN_EXPORTS ${ZVEC_ALLIN_EXPORT_SYMBOLS}.lds)
        target_link_options(${TARGET_NAME} PRIVATE
            "$<$<NOT:$<CONFIG:Debug>>:-Wl,--version-script,${_ZVEC_ALLIN_EXPORTS}>"
            "$<$<NOT:$<CONFIG:Debug>>:-Wl,--gc-sections>")
        set_property(TARGET ${TARGET_NAME} APPEND PROPERTY
            LINK_DEPENDS ${_ZVEC_ALLIN_EXPORTS})
    endif()

    target_include_directories(${TARGET_NAME}
        PUBLIC
            $<BUILD_INTERFACE:${PROJECT_BINARY_DIR}/src/generated>
            $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/src/include>
            $<INSTALL_INTERFACE:include>
        PRIVATE
            ${PROJECT_SOURCE_DIR}/src
    )

    set(ZVEC_ALLIN_USE_DEFS)
    foreach(ZVEC_ALLIN_LIB ${ZVEC_ALLIN_EXPORT_COMPONENTS})
        if(ZVEC_ALLIN_LIB STREQUAL zvec)
            list(APPEND ZVEC_ALLIN_USE_DEFS ZVEC_DB_USE_SHARED)
        elseif(ZVEC_ALLIN_LIB STREQUAL zvec_core)
            list(APPEND ZVEC_ALLIN_USE_DEFS ZVEC_CORE_USE_SHARED)
        elseif(ZVEC_ALLIN_LIB STREQUAL zvec_ailego)
            list(APPEND ZVEC_ALLIN_USE_DEFS ZVEC_AILEGO_USE_SHARED)
        elseif(ZVEC_ALLIN_LIB STREQUAL zvec_turbo)
            list(APPEND ZVEC_ALLIN_USE_DEFS ZVEC_TURBO_USE_SHARED)
        endif()
    endforeach()
    if(ZVEC_ALLIN_USE_DEFS)
        list(REMOVE_DUPLICATES ZVEC_ALLIN_USE_DEFS)
        target_compile_definitions(${TARGET_NAME} INTERFACE ${ZVEC_ALLIN_USE_DEFS})
    endif()

    # Strip symbols in release builds to reduce library size.  Same
    # per-configuration reasoning as the whitelist above: if(CMAKE_BUILD_TYPE)
    # cannot see the configuration of a multi-config generator, and stripping a
    # Debug library defeats the point of building one.  The Debug branch runs
    # "cmake -E true" so the POST_BUILD step stays a single command that is a
    # no-op exactly when it should be; empty generator expressions drop out of
    # the argument list.
    if(UNIX AND NOT APPLE)
        # add_custom_command(TARGET ${TARGET_NAME} POST_BUILD
        #     COMMAND ${CMAKE_STRIP} $<TARGET_FILE:${TARGET_NAME}>
        #     COMMENT "Stripping symbols from $<TARGET_FILE_NAME:${TARGET_NAME}>"
        # )
    elseif(APPLE)
        add_custom_command(TARGET ${TARGET_NAME} POST_BUILD
            COMMAND $<IF:$<CONFIG:Debug>,${CMAKE_COMMAND},/usr/bin/strip>
                    $<$<CONFIG:Debug>:-E>
                    $<$<CONFIG:Debug>:true>
                    $<$<NOT:$<CONFIG:Debug>>:-x>
                    $<$<NOT:$<CONFIG:Debug>>:$<TARGET_FILE:${TARGET_NAME}>>
            COMMENT "Stripping symbols from $<TARGET_FILE_NAME:${TARGET_NAME}> (skipped in Debug)"
        )
    endif()

    if(NOT ZVEC_ALLIN_SKIP_INSTALL)
        install(TARGETS ${TARGET_NAME}
            LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
            ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
            RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
        )
    endif()
endfunction()

# Mobile public C++ API.  These build-tree targets keep the application and
# zvec in one C++ runtime when the NDK/iOS toolchain uses a static libc++.
# Whole-archive is required because module registration is performed by static
# initializers that otherwise have no referenced symbol at link time.
function(zvec_add_mobile_static_sdk TARGET_NAME)
    cmake_parse_arguments(ZVEC_STATIC_SDK "" "" "LIBS" ${ARGN})
    if(NOT ZVEC_STATIC_SDK_LIBS)
        message(FATAL_ERROR "zvec_add_mobile_static_sdk requires LIBS")
    endif()

    foreach(ZVEC_STATIC_SDK_LIB ${ZVEC_STATIC_SDK_LIBS})
        if(NOT TARGET ${ZVEC_STATIC_SDK_LIB})
            message(FATAL_ERROR
                "Target ${ZVEC_STATIC_SDK_LIB} is required by ${TARGET_NAME}")
        endif()
    endforeach()

    add_library(${TARGET_NAME} INTERFACE)
    target_compile_features(${TARGET_NAME} INTERFACE cxx_std_17)
    target_include_directories(${TARGET_NAME}
        INTERFACE
            $<BUILD_INTERFACE:${PROJECT_BINARY_DIR}/src/generated>
            $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/src/include>
    )

    if(IOS)
        set(ZVEC_STATIC_SDK_LINK_OPTIONS)
        foreach(ZVEC_STATIC_SDK_LIB ${ZVEC_STATIC_SDK_LIBS})
            list(APPEND ZVEC_STATIC_SDK_LINK_OPTIONS
                -Wl,-force_load,$<TARGET_FILE:${ZVEC_STATIC_SDK_LIB}>
            )
        endforeach()
        target_link_options(${TARGET_NAME}
            INTERFACE ${ZVEC_STATIC_SDK_LINK_OPTIONS}
        )
        target_link_libraries(${TARGET_NAME}
            INTERFACE
                ${ZVEC_STATIC_SDK_LIBS}
                Threads::Threads
                ${CMAKE_DL_LIBS}
                # Arrow's iOS timezone implementation uses CoreFoundation.
                "-framework CoreFoundation"
        )
    else()
        # Keep whole-archive scoped to the SDK archives themselves.  Putting
        # these flags in target_link_libraries() also encloses transitive
        # dependencies inserted by CMake, which forces both Arrow's bundled
        # utf8proc and zvec's standalone utf8proc into the executable.
        set(ZVEC_STATIC_SDK_LINK_OPTIONS)
        foreach(ZVEC_STATIC_SDK_LIB ${ZVEC_STATIC_SDK_LIBS})
            list(APPEND ZVEC_STATIC_SDK_LINK_OPTIONS
                -Wl,--whole-archive,$<TARGET_FILE:${ZVEC_STATIC_SDK_LIB}>,--no-whole-archive
            )
        endforeach()
        target_link_options(${TARGET_NAME}
            INTERFACE ${ZVEC_STATIC_SDK_LINK_OPTIONS}
        )
        target_link_libraries(${TARGET_NAME}
            INTERFACE
                ${ZVEC_STATIC_SDK_LIBS}
                Threads::Threads
                ${CMAKE_DL_LIBS}
        )
        if(ANDROID)
            target_link_libraries(${TARGET_NAME} INTERFACE log)
        endif()
    endif()
endfunction()

if(ANDROID OR IOS)
    zvec_add_mobile_static_sdk(zvec_static_sdk
        LIBS zvec zvec_core zvec_ailego zvec_turbo
    )
    zvec_add_mobile_static_sdk(zvec_core_static_sdk
        LIBS zvec_core zvec_ailego zvec_turbo
    )
    zvec_add_mobile_static_sdk(zvec_ailego_static_sdk
        LIBS zvec_ailego
    )

    add_library(zvec::static ALIAS zvec_static_sdk)
    add_library(zvec::core_static ALIAS zvec_core_static_sdk)
    add_library(zvec::ailego_static ALIAS zvec_ailego_static_sdk)
endif()

# The standalone engine libraries are built but never installed.  libzvec
# whole-archives both and, with the generated export whitelist, exports every
# symbol the engine headers declare, so a consumer links -lzvec and gets the same
# API: packaging libzvec_core and libzvec_ailego as well would ship two ways to
# call one implementation and twice the ABI to keep compatible.  That is what
# keeps the released package two shared libraries wide instead of four.
#
# They are still *built*, since libzvec and libzvec_c_api whole-archive them and
# in-tree tests, examples and subproject-integration link the targets directly.
# The static archives are not installed either -- see src/core, src/ailego and
# src/turbo -- because an archive whose declaring headers are not installed is a
# library that cannot be called.  Their objects still reach the installed
# libzvec.a: zvec_add_merged_static_archive below merges all four components
# into it, so a static consumer can resolve the engine references the db layer
# makes.

if(BUILD_ZVEC_AILEGO_SHARED)
    zvec_add_all_in_one_shared(zvec_ailego_shared zvec_ailego
        LIBS
            zvec_ailego
        EXPORT_COMPONENTS
            zvec_ailego
        SKIP_INSTALL
    )
endif()

if(BUILD_ZVEC_CORE_SHARED)
    zvec_add_all_in_one_shared(zvec_core_shared zvec_core
        LIBS
            zvec_core
            zvec_ailego
            zvec_turbo
        EXPORT_COMPONENTS
            zvec_core
            zvec_ailego
            zvec_turbo
        SKIP_INSTALL
    )
endif()

if(BUILD_ZVEC_SHARED)
    zvec_add_all_in_one_shared(zvec_shared zvec
        LIBS
            zvec
            zvec_core
            zvec_ailego
            zvec_turbo
        EXPORT_COMPONENTS
            zvec
            zvec_core
            zvec_ailego
            zvec_turbo
        EXPORT_SYMBOLS
            ${CMAKE_CURRENT_SOURCE_DIR}/exported_symbols_zvec
    )
endif()

# The installed static archive has to stand on its own as far as zvec's own
# objects go.  libzvec.a used to carry the db layer alone while the engine
# archives it calls into -- zvec_core, zvec_ailego, zvec_turbo -- were built but
# not installed, so a static consumer could not resolve those internal
# references at all: supplying the third-party libraries (rocksdb, arrow,
# protobuf, ...) defines none of zvec's own engine symbols.  Merge the same four
# components libzvec whole-archives into the single archive that ships, and stop
# installing the db-layer archive on its own (SKIP_ARCHIVE_INSTALL in
# src/db/CMakeLists.txt).  Third-party archives are still not bundled -- see
# src/include/zvec/README.md.
function(zvec_add_merged_static_archive TARGET_NAME)
    cmake_parse_arguments(ARG "" "OUTPUT_NAME" "LIBS" ${ARGN})
    if(NOT ARG_OUTPUT_NAME OR NOT ARG_LIBS)
        message(FATAL_ERROR
            "zvec_add_merged_static_archive requires OUTPUT_NAME and LIBS")
    endif()
    foreach(ARG_LIB ${ARG_LIBS})
        if(NOT TARGET ${ARG_LIB})
            message(FATAL_ERROR "Target ${ARG_LIB} is required by ${TARGET_NAME}")
        endif()
    endforeach()

    set(ARCHIVE_NAME
        "${CMAKE_STATIC_LIBRARY_PREFIX}${ARG_OUTPUT_NAME}${CMAKE_STATIC_LIBRARY_SUFFIX}")
    # A multi-config generator (Ninja Multi-Config, Xcode, Visual Studio)
    # evaluates file(GENERATE) once per configuration, and this list names
    # $<TARGET_FILE:...> paths that differ between them, so Debug and Release
    # would both write the same zvec.FILELIST with different content -- which
    # CMake rejects outright ("Evaluation file to be written multiple times
    # with different content").  Split the directory per configuration there;
    # single-config generators keep the path they have always used, and
    # install(FILES) resolves $<CONFIG> per configuration either way.
    if(GENERATOR_IS_MULTI_CONFIG)
        set(ARCHIVE_DIR "${CMAKE_CURRENT_BINARY_DIR}/merged/$<CONFIG>")
    else()
        set(ARCHIVE_DIR "${CMAKE_CURRENT_BINARY_DIR}/merged")
    endif()
    set(ARCHIVE_PATH "${ARCHIVE_DIR}/${ARCHIVE_NAME}")

    if(MSVC)
        # lib.exe merges the archives named on its command line, and four of
        # them stay far below any command-length limit, so no response file.
        set(ARCHIVE_COMMAND "${CMAKE_AR}" /NOLOGO "/OUT:${ARCHIVE_PATH}")
        foreach(ARG_LIB ${ARG_LIBS})
            list(APPEND ARCHIVE_COMMAND "$<TARGET_FILE:${ARG_LIB}>")
        endforeach()
        set(ARCHIVE_EXTRA_DEPENDS)
    else()
        # Both other tools read their input list from a file, which has to be
        # generated because the archive paths are generator expressions.
        if(APPLE)
            # FILELIST: Apple libtool.  cctools ar has no MRI mode, and libtool
            # is the only Apple tool that keeps members whose basenames collide
            # -- cosine.cc.o, pq_distance.cc.o and friends exist in more than
            # one component, and extracting into one directory would silently
            # drop all but the last of each name.
            set(ARCHIVE_MODE FILELIST)
            # Prefer Apple's own libtool: a GNU libtool earlier in PATH (R ships
            # one) does not understand -static -filelist.
            find_program(ZVEC_LIBTOOL NAMES libtool PATHS /usr/bin NO_DEFAULT_PATH)
            if(NOT ZVEC_LIBTOOL)
                find_program(ZVEC_LIBTOOL NAMES libtool REQUIRED)
            endif()
            set(ARCHIVE_TOOL "${ZVEC_LIBTOOL}")
            set(ARCHIVE_INPUTS_CONTENT "")
            foreach(ARG_LIB ${ARG_LIBS})
                string(APPEND ARCHIVE_INPUTS_CONTENT "$<TARGET_FILE:${ARG_LIB}>\n")
            endforeach()
        else()
            # MRI: GNU ar and llvm-ar, the Android NDK and musl included.
            set(ARCHIVE_MODE MRI)
            set(ARCHIVE_TOOL "${CMAKE_AR}")
            set(ARCHIVE_INPUTS_CONTENT "create ${ARCHIVE_PATH}\n")
            foreach(ARG_LIB ${ARG_LIBS})
                string(APPEND ARCHIVE_INPUTS_CONTENT "addlib $<TARGET_FILE:${ARG_LIB}>\n")
            endforeach()
            string(APPEND ARCHIVE_INPUTS_CONTENT "save\nend\n")
        endif()

        set(ARCHIVE_INPUTS_FILE "${ARCHIVE_DIR}/${ARG_OUTPUT_NAME}.${ARCHIVE_MODE}")
        file(GENERATE OUTPUT "${ARCHIVE_INPUTS_FILE}"
            CONTENT "${ARCHIVE_INPUTS_CONTENT}")
        # cmake/merge_static_archive.cmake feeds the file to the tool and, on
        # Apple, collapses libtool's duplicate-member-name warnings; it also
        # fails loudly if the tool reports success without producing an
        # archive, which add_custom_command cannot see for itself.
        set(ARCHIVE_COMMAND ${CMAKE_COMMAND}
            "-DZVEC_MODE=${ARCHIVE_MODE}"
            "-DZVEC_TOOL=${ARCHIVE_TOOL}"
            "-DZVEC_INPUTS=${ARCHIVE_INPUTS_FILE}"
            "-DZVEC_OUT=${ARCHIVE_PATH}"
            -P "${PROJECT_ROOT_DIR}/cmake/merge_static_archive.cmake")
        set(ARCHIVE_EXTRA_DEPENDS "${ARCHIVE_INPUTS_FILE}"
            "${PROJECT_ROOT_DIR}/cmake/merge_static_archive.cmake")
    endif()

    add_custom_command(OUTPUT "${ARCHIVE_PATH}"
        COMMAND ${CMAKE_COMMAND} -E make_directory "${ARCHIVE_DIR}"
        COMMAND ${ARCHIVE_COMMAND}
        DEPENDS ${ARG_LIBS} ${ARCHIVE_EXTRA_DEPENDS}
        COMMENT "Merging ${ARG_LIBS} into ${ARCHIVE_NAME}"
        VERBATIM)

    add_custom_target(${TARGET_NAME} ALL DEPENDS "${ARCHIVE_PATH}")
    set(${TARGET_NAME}_ARCHIVE "${ARCHIVE_PATH}" PARENT_SCOPE)
endfunction()

zvec_add_merged_static_archive(zvec_merged_archive
    OUTPUT_NAME zvec
    LIBS zvec zvec_core zvec_ailego zvec_turbo
)

install(
    FILES "${zvec_merged_archive_ARCHIVE}"
    DESTINATION "${CMAKE_INSTALL_LIBDIR}"
)

# ---------------------------------------------------------------------------
# Static-link check: consume the merged archive the way an installer would
# ---------------------------------------------------------------------------
# The prebuilt checks ask the merged libzvec.a whether every engine symbol it
# references is one it defines.  That is a symbol audit, not a link: it cannot
# see a member ordering the linker rejects, a duplicate the archiver kept, or a
# factory whose registration object never made it in.  This target closes that
# gap by actually linking and running a consumer against the archive *file*, so
# the components are not on the link line and cannot quietly supply an object
# the merge dropped.  Opt-in and desktop-only: mobile already links
# zvec::static, and the archives are not part of the released package.
option(ZVEC_STATIC_LINK_CHECK
    "Link and run a consumer against the merged libzvec.a (CI only)" OFF)

if(ZVEC_STATIC_LINK_CHECK AND NOT (ANDROID OR IOS))
    set(ZVEC_STATIC_CHECK_COMPONENTS zvec zvec_core zvec_ailego zvec_turbo)

    # zvec does not install its third-party dependencies, so a static consumer
    # still has to bring them.  Derive them from the components' own link lists
    # -- the same way zvec_add_all_in_one_shared does for MSVC -- and drop the
    # components themselves, which is what keeps this check honest.
    set(ZVEC_STATIC_CHECK_DEPS)
    foreach(ZVEC_STATIC_CHECK_COMPONENT ${ZVEC_STATIC_CHECK_COMPONENTS})
        get_target_property(ZVEC_STATIC_CHECK_COMPONENT_DEPS
            ${ZVEC_STATIC_CHECK_COMPONENT} LINK_LIBRARIES)
        if(NOT ZVEC_STATIC_CHECK_COMPONENT_DEPS)
            continue()
        endif()
        foreach(ZVEC_STATIC_CHECK_DEP ${ZVEC_STATIC_CHECK_COMPONENT_DEPS})
            if(NOT ZVEC_STATIC_CHECK_DEP IN_LIST ZVEC_STATIC_CHECK_COMPONENTS)
                list(APPEND ZVEC_STATIC_CHECK_DEPS ${ZVEC_STATIC_CHECK_DEP})
            endif()
        endforeach()
    endforeach()
    list(APPEND ZVEC_STATIC_CHECK_DEPS Threads::Threads ${CMAKE_DL_LIBS})
    list(REMOVE_DUPLICATES ZVEC_STATIC_CHECK_DEPS)

    # The SDK smoke program: published headers only, and it exercises Chinese
    # FTS, so a lost self-registration fails at runtime rather than passing.
    add_executable(zvec_static_link_check
        "${PROJECT_ROOT_DIR}/.github/cmake/sdk-smoke/smoke.cc")
    target_compile_features(zvec_static_link_check PRIVATE cxx_std_17)
    target_include_directories(zvec_static_link_check PRIVATE
        "${PROJECT_BINARY_DIR}/src/generated"
        "${PROJECT_SOURCE_DIR}/src/include")

    # Force-load the merged archive, per platform, exactly as
    # db_test_force_load_core() in tests/db/CMakeLists.txt force-loads
    # zvec_core: as a *link option* naming the file, not as an entry in
    # target_link_libraries(), which would let CMake emit a second transitive
    # occurrence of the same archive.  Without force-loading, the linker drops
    # every member nothing references -- which is each factory that registers
    # itself from a static initializer -- and the consumer would fail at
    # runtime instead of at link time.
    if(MSVC)
        target_link_options(zvec_static_link_check PRIVATE
            "/WHOLEARCHIVE:${zvec_merged_archive_ARCHIVE}")
    elseif(APPLE)
        target_link_options(zvec_static_link_check PRIVATE
            "-Wl,-force_load,${zvec_merged_archive_ARCHIVE}")
    else()
        target_link_options(zvec_static_link_check PRIVATE
            "-Wl,--whole-archive,${zvec_merged_archive_ARCHIVE},--no-whole-archive")
    endif()
    target_link_libraries(zvec_static_link_check PRIVATE
        ${ZVEC_STATIC_CHECK_DEPS})
    add_dependencies(zvec_static_link_check zvec_merged_archive)
endif()
