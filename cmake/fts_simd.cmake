# Keep ISA flags local to FTS BitPacked SIMD kernels. The dispatcher selects
# only kernels both compiled for the target toolchain and supported by the CPU.
# AUTO_DETECT_ARCH controls global architecture defaults; probe these kernels
# regardless so explicit architecture options (e.g., ENABLE_NEHALEM) never
# leave x86 SIMD kernels uncompiled.

function(zvec_configure_fts_simd)
  set(_dir "${PROJECT_ROOT_DIR}/src/db/index/column/fts_column/posting")
  set(_dispatcher "${_dir}/bitpacked_simd_dispatch.cc")

  string(SHA256 _signature
    "${CMAKE_CXX_COMPILER}|${CMAKE_CXX_COMPILER_VERSION}|${CMAKE_CXX_COMPILER_TARGET}|${CMAKE_SYSTEM_NAME}|${CMAKE_SYSTEM_PROCESSOR}|${CMAKE_OSX_ARCHITECTURES}|${CMAKE_SYSROOT}|${CMAKE_OSX_SYSROOT}|${CMAKE_CXX_FLAGS}")
  if(NOT "${ZVEC_FTS_SIMD_PROBE_SIGNATURE}" STREQUAL "${_signature}")
    unset(ZVEC_FTS_SIMD_TARGET_X86 CACHE)
    set(ZVEC_FTS_SIMD_PROBE_SIGNATURE "${_signature}" CACHE INTERNAL
      "FTS SIMD compiler probe target" FORCE)
  endif()

  check_cxx_source_compiles("
    #if !defined(__x86_64__) && !defined(__i386__) && !defined(_M_X64) && !defined(_M_IX86)
    #error Not an x86 target
    #endif
    int main() { return 0; }" ZVEC_FTS_SIMD_TARGET_X86)

  if(ZVEC_FTS_SIMD_TARGET_X86)
    if(MSVC)
      if(CMAKE_SIZEOF_VOID_P EQUAL 8)
        set(_sse41_flags /arch:SSE2)
      else()
        set(_sse41_flags /arch:IA32)
      endif()
      set(_avx2_flags /arch:AVX2)
    else()
      set(_sse41_flags -msse4.1)
      set(_avx2_flags -mavx2)
    endif()

    configure_simd_kernel("${_dir}/bitpacked_simd_sse41.cc"
      "${_dispatcher}" "${_sse41_flags}" "
      #if !defined(__SSE4_1__) && !(defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86)))
      #error SSE4.1 unavailable
      #endif
      #include <smmintrin.h>
      int main() { return _mm_extract_epi32(_mm_setzero_si128(), 0); }"
      ZVEC_FTS_HAVE_SSE41)

    configure_simd_kernel("${_dir}/bitpacked_simd_avx2.cc"
      "${_dispatcher}" "${_avx2_flags}" "
      #if !defined(__AVX2__)
      #error AVX2 unavailable
      #endif
      #include <immintrin.h>
      int main() { return _mm256_movemask_epi8(_mm256_setzero_si256()); }"
      ZVEC_FTS_HAVE_AVX2)
  endif()
endfunction()
