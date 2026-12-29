set(RABITQ_SOURCE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/RaBitQ-Library-0.10.1)

add_library(rabitqlib INTERFACE)
target_include_directories(rabitqlib SYSTEM INTERFACE "${RABITQ_SOURCE_DIR}/include")

if(RABITQ_SUPPORTED)
  set(RABITQ_BUILD_INDEX OFF)
  set(RABITQ_BUILD_FASTSCAN ON)
  set(RABITQ_BUILD_SAMPLES OFF)
  set(RABITQ_BUILD_TESTS OFF)
  set(RABITQ_BUILD_PYTHON_BINDINGS OFF)
  set(RABITQ_USE_OPENMP OFF)
  set(RABITQ_ENABLE_NATIVE_OPTIMIZATION OFF)
  add_subdirectory("${RABITQ_SOURCE_DIR}" rabitq SYSTEM)
  target_link_libraries(rabitqlib INTERFACE rabitqlib::fastscan)

  # Share Turbo's optimized rotation while retaining RaBitQ's runtime dispatch,
  # fallback and source-specific ISA flags. Patch only the build-tree copy of
  # the source. Its header is copied as is, which also replaces the copy that an
  # earlier version left in an existing build tree.
  set(rotator_source src/simd/rotator_avx512.cpp)
  set(rotator_kernels src/simd/rotator_kernels.hpp)
  get_target_property(core_sources rabitq_core SOURCES)
  if(rotator_source IN_LIST core_sources)
    set(patch_path "${CMAKE_CURRENT_SOURCE_DIR}/fht_rotate_512.patch")
    set(patch_dir "${CMAKE_CURRENT_BINARY_DIR}/fht-patch")
    set(patched_rotator "${CMAKE_CURRENT_BINARY_DIR}/rotator_avx512.cpp")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${patch_path}")
    configure_file("${RABITQ_SOURCE_DIR}/${rotator_source}"
                   "${patch_dir}/${rotator_source}" COPYONLY)
    configure_file("${RABITQ_SOURCE_DIR}/${rotator_kernels}"
                   "${patch_dir}/${rotator_kernels}" COPYONLY)
    execute_process(
        COMMAND "${CMAKE_COMMAND}" -E env
                "GIT_CEILING_DIRECTORIES=${CMAKE_CURRENT_BINARY_DIR}" git apply
                --ignore-space-change --ignore-whitespace "${patch_path}"
        WORKING_DIRECTORY "${patch_dir}"
        COMMAND_ERROR_IS_FATAL ANY)
    file(COPY_FILE "${patch_dir}/${rotator_source}" "${patched_rotator}" ONLY_IF_DIFFERENT)
    file(COPY_FILE "${patch_dir}/${rotator_kernels}"
         "${CMAKE_CURRENT_BINARY_DIR}/rotator_kernels.hpp" ONLY_IF_DIFFERENT)

    get_source_file_property(rotator_flags "${RABITQ_SOURCE_DIR}/${rotator_source}"
        TARGET_DIRECTORY rabitq_core COMPILE_OPTIONS)
    list(REMOVE_ITEM core_sources "${rotator_source}")
    set_property(TARGET rabitq_core PROPERTY SOURCES "${core_sources}" "${patched_rotator}")
    # The build-tree copy needs Turbo's rotation headers and RaBitQ's private
    # SIMD headers, which the original source found next to itself.
    set_source_files_properties("${patched_rotator}" TARGET_DIRECTORY rabitq_core PROPERTIES
        COMPILE_OPTIONS "${rotator_flags}"
        INCLUDE_DIRECTORIES "${PROJECT_ROOT_DIR}/src;${RABITQ_SOURCE_DIR}/src/simd")
  endif()
endif()
