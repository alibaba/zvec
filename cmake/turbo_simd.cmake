# Probe the target toolchain even when automatic host architecture tuning is off.
function(zvec_configure_turbo_kernels baseline_sources avx2_sources avx512_sources)
  set(_dir "${PROJECT_ROOT_DIR}/src/turbo/topk")
  set(CMAKE_TRY_COMPILE_TARGET_TYPE STATIC_LIBRARY)
  set(_enabled scalar)
  # CMake caches probes by variable name. Recheck when an existing build tree
  # changes target/SDK/flags, rather than retaining another target's kernels.
  string(SHA256 _signature
    "${CMAKE_CXX_COMPILER}|${CMAKE_CXX_COMPILER_VERSION}|${CMAKE_CXX_COMPILER_TARGET}|${CMAKE_SYSTEM_NAME}|${CMAKE_SYSTEM_PROCESSOR}|${CMAKE_OSX_ARCHITECTURES}|${CMAKE_SYSROOT}|${CMAKE_OSX_SYSROOT}|${CMAKE_CXX_FLAGS}|${CMAKE_TRY_COMPILE_TARGET_TYPE}")
  if(NOT "${ZVEC_TOPK_PROBE_SIGNATURE}" STREQUAL "${_signature}")
    foreach(_probe TARGET_X86 COMPILE_NEON COMPILE_ARMV8)
      unset(ZVEC_TOPK_${_probe} CACHE)
    endforeach()
    set(ZVEC_TOPK_PROBE_SIGNATURE "${_signature}" CACHE INTERNAL
      "BatchTopK compiler probe target" FORCE)
  endif()
  set(_x86_guard "defined(__x86_64__) || defined(__i386__) || defined(_M_X64) || defined(_M_IX86)")
  check_cxx_source_compiles("
    #if !(${_x86_guard})
    #error Not an x86 target
    #endif
    int main() { return 0; }" ZVEC_TOPK_TARGET_X86)
  if(APPLE AND "x86_64" IN_LIST CMAKE_OSX_ARCHITECTURES AND
     NOT CMAKE_OSX_ARCHITECTURES STREQUAL "x86_64")
    set(_fat_x86 TRUE)
    set(_x86_guard "defined(__x86_64__)")
  endif()

  # The source glob includes all kernels. Compile each x86 group only after
  # its probe passes, even if global flags already define the ISA macro.
  set(sse2_sources "${_dir}/batch_topk_sse2.cc")
  set_source_files_properties(${sse2_sources} ${avx2_sources} ${avx512_sources}
    PROPERTIES HEADER_FILE_ONLY TRUE)
  if(ZVEC_TOPK_TARGET_X86 OR _fat_x86)
    x86_kernel_compile_options(_baseline _sse2 _avx2 _avx512)
    if(_fat_x86)
      foreach(_variant baseline sse2 avx2 avx512)
        list(TRANSFORM _${_variant} PREPEND "-Xarch_x86_64;")
      endforeach()
    endif()
    set_source_files_properties(${baseline_sources}
      PROPERTIES COMPILE_OPTIONS "${_baseline}")

    set(_sse2_feature __SSE2__)
    set(_avx2_feature __AVX2__)
    set(_avx512_feature __AVX512F__)
    set(_sse2_probe "__m128i probe(__m128i v) { return _mm_add_epi32(v, v); }")
    set(_avx2_probe "__m256i probe(__m256i v) { return _mm256_permutevar8x32_epi32(v, v); }")
    set(_avx512_probe "__m512i probe(__m512i v) { return _mm512_mask_expand_epi32(v, 7, v); }")
    foreach(_isa SSE2 AVX2 AVX512)
      string(TOLOWER "${_isa}" _lower)
      check_simd_kernel("${_${_lower}}" "
        #if ${_x86_guard}
        #include <zvec/ailego/internal/platform.h>
        #include <immintrin.h>
        #ifndef ${_${_lower}_feature}
        #error Kernel ISA unavailable
        #endif
        ${_${_lower}_probe}
        #endif
        int main() { return 0; }" ZVEC_TURBO_HAVE_${_isa})
      if(ZVEC_TURBO_HAVE_${_isa})
        set_source_files_properties(${${_lower}_sources}
          PROPERTIES HEADER_FILE_ONLY FALSE COMPILE_OPTIONS "${_${_lower}}")
        list(APPEND _enabled "${_lower}")
      endif()
    endforeach()
  else()
    foreach(_isa SSE2 AVX2 AVX512)
      unset(ZVEC_TURBO_HAVE_${_isa} CACHE)
    endforeach()
  endif()

  # Kernel implementations use the compiler's ISA macros. Dispatchers and
  # SearchHeap's variant need the kernels linked into their architecture slice.
  file(CONFIGURE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/generated/turbo_simd_config.h"
    CONTENT [=[#pragma once
#if @_x86_guard@
#cmakedefine ZVEC_TURBO_HAVE_SSE2 1
#cmakedefine ZVEC_TURBO_HAVE_AVX2 1
#cmakedefine ZVEC_TURBO_HAVE_AVX512 1
#endif
]=])

  check_cxx_source_compiles("
    #if !defined(__aarch64__) && !defined(_M_ARM64)
    #error Not an ARM64 target
    #endif
    #include <arm_neon.h>
    int main() { return vaddvq_u32(vdupq_n_u32(0)); }"
    ZVEC_TOPK_COMPILE_NEON)
  if(ZVEC_TOPK_COMPILE_NEON)
    set(_neon_flags "")
    if(NOT MSVC)
      check_cxx_compiler_flag("-march=armv8-a" ZVEC_TOPK_COMPILE_ARMV8)
      if(ZVEC_TOPK_COMPILE_ARMV8)
        set(_neon_flags "-march=armv8-a")
        set_source_files_properties("${_dir}/batch_topk.cc"
          PROPERTIES COMPILE_OPTIONS "-march=armv8-a")
      endif()
    endif()
    configure_simd_kernel("${_dir}/batch_topk_neon.cc"
      "${_dir}/batch_topk.cc" "${_neon_flags}" "
      #include <zvec/ailego/internal/platform.h>
      #if !defined(AILEGO_ARM64_NEON)
      #error Kernel ISA unavailable
      #endif
      int main() { return vaddvq_u32(vdupq_n_u32(0)); }"
      ZVEC_BATCH_TOPK_HAVE_NEON)
    if(ZVEC_BATCH_TOPK_HAVE_NEON)
      list(APPEND _enabled neon)
    endif()
  endif()
  list(JOIN _enabled ", " _enabled)
  message(STATUS "Turbo SIMD kernels: ${_enabled} (runtime dispatch)")
endfunction()
