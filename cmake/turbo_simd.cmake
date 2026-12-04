# Add each specialized source to the lowest target it needs below. A new
# target also needs its CPU/OS check in turbo/simd.h. Dispatchers stay baseline.
function(zvec_turbo_profile isa slice flags probe)
  set(_have "ZVEC_TURBO_HAVE_${isa}")
  if(_build_${slice})
    if(_universal)
      set(CMAKE_OSX_ARCHITECTURES "${slice}")
    endif()
    check_simd_kernel("${flags}" "#include <${_header_${slice}}>
      ${probe}" ${_have})
  else()
    unset(${_have} CACHE)
  endif()

  if(${_have})
    if(_universal)
      list(TRANSFORM flags PREPEND "-Xarch_${slice};")
    endif()
    set(_options_${isa} "${flags}" PARENT_SCOPE)
    list(APPEND _defines_${slice} "#define ${_have} 1")
    set(_defines_${slice} "${_defines_${slice}}" PARENT_SCOPE)
  endif()
endfunction()

function(zvec_turbo_sources isa)
  set(_sources)
  foreach(_source IN LISTS ARGN)
    cmake_path(ABSOLUTE_PATH _source BASE_DIRECTORY "${PROJECT_ROOT_DIR}/src/turbo" NORMALIZE)
    list(APPEND _sources "${_source}")
  endforeach()
  set_property(DIRECTORY APPEND PROPERTY ZVEC_SIMD_MANAGED_SOURCES ${_sources})
  if(isa STREQUAL "BASELINE" OR ZVEC_TURBO_HAVE_${isa})
    set_source_files_properties(${_sources} PROPERTIES COMPILE_OPTIONS "${_options_${isa}}")
  else()
    # The recursive source glob includes all variants, even on other targets.
    set_source_files_properties(${_sources} PROPERTIES HEADER_FILE_ONLY TRUE)
  endif()
endfunction()

function(zvec_configure_turbo_kernels)
  set(CMAKE_TRY_COMPILE_TARGET_TYPE STATIC_LIBRARY)
  set(_x86 "defined(__x86_64__) || defined(__i386__) || defined(_M_X64) || defined(_M_IX86)")
  set(_arm64 "defined(__aarch64__) || defined(_M_ARM64)")
  check_simd_kernel("" "#if !(${_x86})
    #error Not an x86 target
    #endif
    int probe() { return 0; }" ZVEC_TURBO_TARGET_X86)
  check_simd_kernel("" "#if !(${_arm64})
    #error Not an AArch64 target
    #endif
    int probe() { return 0; }" ZVEC_TURBO_TARGET_ARM64)
  set(_build_x86_64 ${ZVEC_TURBO_TARGET_X86})
  set(_build_arm64 ${ZVEC_TURBO_TARGET_ARM64})
  list(LENGTH CMAKE_OSX_ARCHITECTURES _arch_count)
  if(APPLE AND _arch_count GREATER 1)
    set(_universal TRUE)
    set(_x86 "defined(__x86_64__)")
    foreach(_slice x86_64 arm64)
      if(_slice IN_LIST CMAKE_OSX_ARCHITECTURES)
        set(_build_${_slice} TRUE)
      endif()
    endforeach()
  endif()

  set(_header_x86_64 immintrin.h)
  set(_header_arm64 arm_neon.h)
  x86_kernel_compile_options(_baseline _sse2 _avx2 _avx512)
  set(_avx2_fma ${_avx2})
  if(NOT MSVC)
    list(APPEND _avx2_fma -mfma)
    list(APPEND _avx512 -mfma)
    if(_build_arm64)
      set(_architectures "${CMAKE_OSX_ARCHITECTURES}")
      if(_universal)
        set(CMAKE_OSX_ARCHITECTURES arm64)
      endif()
      check_simd_kernel("-march=armv8-a" "int probe() { return 0; }"
        ZVEC_TURBO_ARMV8_BASELINE)
      set(CMAKE_OSX_ARCHITECTURES "${_architectures}")
      if(ZVEC_TURBO_ARMV8_BASELINE)
        set(_neon -march=armv8-a)
      endif()
    endif()
  endif()

  set(_options_BASELINE)
  if(_build_x86_64)
    if(_universal)
      list(TRANSFORM _baseline PREPEND "-Xarch_x86_64;")
    endif()
    list(APPEND _options_BASELINE ${_baseline})
  endif()
  if(_build_arm64 AND _neon)
    set(_arm_baseline ${_neon})
    if(_universal)
      list(TRANSFORM _arm_baseline PREPEND "-Xarch_arm64;")
    endif()
    list(APPEND _options_BASELINE ${_arm_baseline})
  endif()
  zvec_turbo_profile(SSE2 x86_64 "${_sse2}"
    "__m128i probe(__m128i v) { return _mm_add_epi32(v, v); }")
  zvec_turbo_profile(AVX2 x86_64 "${_avx2}"
    "__m256i probe(__m256i v) { return _mm256_permutevar8x32_epi32(v, v); }")
  zvec_turbo_profile(AVX2_FMA x86_64 "${_avx2_fma}"
    "__m256 probe(__m256 v, __m256i i) {
       return _mm256_fmadd_ps(_mm256_permutevar8x32_ps(v, i), v, v);
     }")
  zvec_turbo_profile(AVX512 x86_64 "${_avx512}"
    "__m512i probe(__m512i v) { return _mm512_mask_expand_epi32(v, 7, v); }")
  zvec_turbo_profile(NEON arm64 "${_neon}"
    "unsigned probe(uint16x8_t v) {
       const uint8x8_t bytes = vmovn_u16(vuzp1q_u16(v, v));
       return vaddv_u8(vcnt_u8(bytes)) + vminvq_u32(vreinterpretq_u32_u16(v));
     }")

  zvec_turbo_sources(BASELINE turbo.cc search_pool/beam.cc search_pool/search_pool_policy.cc
    topk/batch_topk.cc rotate/scalar/fht/fht.cc rotate/scalar/opq/opq.cc
    distance/scalar/fp32/inner_product.cc distance/scalar/fp32/squared_euclidean.cc
    distance/scalar/fp32/cosine.cc)

  zvec_turbo_sources(AVX2 search_pool/beam_avx2.cc search_pool/block_heap_avx2.cc)
  zvec_turbo_sources(AVX512 search_pool/beam_avx512.cc)
  zvec_turbo_sources(NEON search_pool/beam_neon.cc)

  zvec_turbo_sources(SSE2 rotate/sse2/fht/fht.cc)
  zvec_turbo_sources(AVX2 rotate/avx2/fht/fht.cc)
  zvec_turbo_sources(AVX2_FMA rotate/avx2/opq/opq.cc)
  zvec_turbo_sources(AVX512 rotate/avx512/fht/fht.cc rotate/avx512/opq/opq.cc)
  zvec_turbo_sources(NEON rotate/neon/fht/fht.cc)

  zvec_turbo_sources(SSE2 topk/batch_topk_sse2.cc)
  zvec_turbo_sources(AVX2 topk/batch_topk_avx2.cc)
  zvec_turbo_sources(AVX512 topk/batch_topk_avx512.cc)
  zvec_turbo_sources(NEON topk/batch_topk_neon.cc)

  zvec_turbo_sources(SSE2 distance/sse2/fp32/distance.cc)
  zvec_turbo_sources(AVX2_FMA distance/avx2/fp32/inner_product.cc
    distance/avx2/fp32/squared_euclidean.cc distance/avx2/fp32/cosine.cc)
  zvec_turbo_sources(AVX512 distance/avx512/fp32/inner_product.cc
    distance/avx512/fp32/squared_euclidean.cc distance/avx512/fp32/cosine.cc)
  zvec_turbo_sources(NEON distance/neon/fp32/inner_product.cc
    distance/neon/fp32/squared_euclidean.cc distance/neon/fp32/cosine.cc)

  # Every translation unit in an architecture slice sees the same set of
  # linked implementations, including callers compiled at the baseline.
  list(JOIN _defines_x86_64 "\n" _x86_defines)
  list(JOIN _defines_arm64 "\n" _arm_defines)
  file(CONFIGURE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/generated/turbo_simd_config.h"
    CONTENT [=[#pragma once
#if @_x86@
@_x86_defines@
#endif
#if @_arm64@
@_arm_defines@
#endif
]=])
endfunction()
