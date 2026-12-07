# Probe the compiler target independently of AUTO_DETECT_ARCH, which controls
# global architecture defaults. Export only the ISAs enabled for this target
# so a cached probe from a different architecture cannot select a kernel.
function(zvec_probe_turbo_isa)
  set(_enabled)
  set(_baseline "")
  # CMake caches probes by variable name. Recheck when an existing build tree
  # changes target/SDK/flags, rather than retaining another target's kernels.
  string(SHA256 _signature
    "${CMAKE_CXX_COMPILER}|${CMAKE_CXX_COMPILER_VERSION}|${CMAKE_CXX_COMPILER_TARGET}|${CMAKE_SYSTEM_NAME}|${CMAKE_SYSTEM_PROCESSOR}|${CMAKE_OSX_ARCHITECTURES}|${CMAKE_SYSROOT}|${CMAKE_OSX_SYSROOT}|${CMAKE_CXX_FLAGS}")
  if(NOT "${ZVEC_TURBO_PROBE_SIGNATURE}" STREQUAL "${_signature}")
    foreach(_probe TARGET_X86 TARGET_NEON COMPILE_ARMV8)
      unset(ZVEC_TURBO_${_probe} CACHE)
    endforeach()
    set(ZVEC_TURBO_PROBE_SIGNATURE "${_signature}" CACHE INTERNAL
      "Turbo compiler probe target" FORCE)
  endif()
  check_cxx_source_compiles("
    #if !defined(__x86_64__) && !defined(__i386__) && !defined(_M_X64) && !defined(_M_IX86)
    #error Not an x86 target
    #endif
    int main() { return 0; }" ZVEC_TURBO_TARGET_X86)
  if(ZVEC_TURBO_TARGET_X86)
    if(MSVC)
      if(CMAKE_SIZEOF_VOID_P EQUAL 8)
        set(_baseline /arch:SSE2)
      else()
        set(_baseline /arch:IA32)
      endif()
      set(_flags_SSE2 /arch:SSE2)
      set(_flags_AVX2 /arch:AVX2)
      set(_flags_AVX512 /arch:AVX512)
    else()
      if(CMAKE_SIZEOF_VOID_P EQUAL 8)
        set(_baseline -march=x86-64)
      else()
        set(_baseline -march=i686)
      endif()
      set(_flags_SSE2 "${_baseline} -msse2")
      set(_flags_AVX2 "${_baseline} -mavx2")
      set(_flags_AVX512 "${_baseline} -mavx512f")
    endif()
    set(_feature_SSE2 __SSE2__)
    set(_feature_AVX2 __AVX2__)
    set(_feature_AVX512 __AVX512F__)
    foreach(_isa SSE2 AVX2 AVX512)
      check_simd_kernel("${_flags_${_isa}}" "
        #include <zvec/ailego/internal/platform.h>
        #if !defined(${_feature_${_isa}})
        #error Kernel ISA unavailable
        #endif
        int main() { return 0; }" ZVEC_TURBO_COMPILE_${_isa})
      if(ZVEC_TURBO_COMPILE_${_isa})
        list(APPEND _enabled ${_isa})
      endif()
    endforeach()
  endif()

  check_cxx_source_compiles("
    #if !defined(__aarch64__) && !defined(_M_ARM64)
    #error Not an ARM64 target
    #endif
    #include <arm_neon.h>
    int main() { return vaddvq_u32(vdupq_n_u32(0)); }"
    ZVEC_TURBO_TARGET_NEON)
  if(ZVEC_TURBO_TARGET_NEON)
    if(NOT MSVC)
      check_cxx_compiler_flag("-march=armv8-a" ZVEC_TURBO_COMPILE_ARMV8)
      if(ZVEC_TURBO_COMPILE_ARMV8)
        set(_baseline "-march=armv8-a")
      endif()
    endif()
    set(_flags_NEON "${_baseline}")
    check_simd_kernel("${_flags_NEON}" "
      #include <zvec/ailego/internal/platform.h>
      #if !defined(AILEGO_ARM64_NEON)
      #error Kernel ISA unavailable
      #endif
      int main() { return vaddvq_u32(vdupq_n_u32(0)); }"
      ZVEC_TURBO_COMPILE_NEON)
    if(ZVEC_TURBO_COMPILE_NEON)
      list(APPEND _enabled NEON)
    endif()
  endif()

  set(ZVEC_TURBO_BASELINE_FLAGS "${_baseline}" PARENT_SCOPE)
  set(ZVEC_TURBO_ISAS "${_enabled}" PARENT_SCOPE)
  foreach(_isa IN LISTS _enabled)
    set(ZVEC_TURBO_${_isa}_FLAGS "${_flags_${_isa}}" PARENT_SCOPE)
  endforeach()
endfunction()
