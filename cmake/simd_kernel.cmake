include_guard(GLOBAL)
include(CheckCXXCompilerFlag)
include(CheckCXXSourceCompiles)

# Check both compiler flags and the kernel's feature guard. Multiple kernels
# can share the result without depending on each other's source properties.
function(check_simd_kernel _flags probe definition)
  list(APPEND CMAKE_REQUIRED_INCLUDES "${PROJECT_ROOT_DIR}/src/include")
  set(_configuration_flags "")
  foreach(_config IN LISTS CMAKE_CONFIGURATION_TYPES CMAKE_BUILD_TYPE)
    string(TOUPPER "${_config}" _config)
    string(APPEND _configuration_flags "|${_config}=${CMAKE_CXX_FLAGS_${_config}}")
  endforeach()
  string(SHA256 _signature
    "${CMAKE_CXX_COMPILER}|${CMAKE_CXX_COMPILER_VERSION}|${CMAKE_CXX_COMPILER_ID}|${CMAKE_CXX_COMPILER_TARGET}|${CMAKE_CXX_COMPILER_EXTERNAL_TOOLCHAIN}|${CMAKE_CXX_COMPILER_ARG1}|${CMAKE_SYSTEM_NAME}|${CMAKE_SYSTEM_PROCESSOR}|${CMAKE_OSX_ARCHITECTURES}|${CMAKE_SYSROOT}|${CMAKE_OSX_SYSROOT}|${CMAKE_CXX_STANDARD}|${CMAKE_CXX_EXTENSIONS}|${CMAKE_BUILD_TYPE}|${CMAKE_CONFIGURATION_TYPES}|${_configuration_flags}|${CMAKE_CXX_FLAGS}|${CMAKE_CXX_FLAGS_DEBUG}|${CMAKE_CXX_FLAGS_RELEASE}|${CMAKE_CXX_FLAGS_RELWITHDEBINFO}|${CMAKE_CXX_FLAGS_MINSIZEREL}|${CMAKE_TRY_COMPILE_CONFIGURATION}|${CMAKE_TRY_COMPILE_TARGET_TYPE}|${CMAKE_REQUIRED_FLAGS}|${CMAKE_REQUIRED_DEFINITIONS}|${CMAKE_REQUIRED_INCLUDES}|${CMAKE_REQUIRED_LIBRARIES}|${CMAKE_REQUIRED_LINK_OPTIONS}|${_flags}|${probe}")
  if(NOT "${${definition}_SIGNATURE}" STREQUAL "${_signature}")
    unset(${definition} CACHE)
    unset(${definition}_FLAGS CACHE)
    set(${definition}_SIGNATURE "${_signature}" CACHE INTERNAL
      "SIMD kernel compiler probe inputs" FORCE)
  endif()
  check_cxx_compiler_flag("${_flags}" ${definition}_FLAGS)
  if(${definition}_FLAGS)
    set(CMAKE_REQUIRED_FLAGS "${CMAKE_REQUIRED_FLAGS} ${_flags}")
    check_cxx_source_compiles("${probe}" ${definition})
  else()
    set(${definition} FALSE CACHE INTERNAL "SIMD kernel unavailable" FORCE)
  endif()
endfunction()

# Configure one runtime-dispatched kernel in the target's source directory.
function(configure_simd_kernel source dispatcher flags probe definition)
  string(REPLACE ";" " " _flags "${flags}")
  check_simd_kernel("${_flags}" "${probe}" "${definition}")

  # Repeated calls must neither duplicate HAVE macros nor retain a failed one.
  get_source_file_property(_definitions "${dispatcher}" COMPILE_DEFINITIONS)
  if(NOT _definitions)
    set(_definitions)
  endif()
  list(FILTER _definitions EXCLUDE REGEX "^${definition}(=|$)")
  if(${definition})
    set_source_files_properties("${source}" PROPERTIES COMPILE_FLAGS "${_flags}")
    list(APPEND _definitions "${definition}=1")
  else()
    set_source_files_properties("${source}" PROPERTIES COMPILE_FLAGS "")
  endif()
  set_source_files_properties("${dispatcher}"
    PROPERTIES COMPILE_DEFINITIONS "${_definitions}")
endfunction()
