// Runtime CPU feature checks for optional code paths. The build is AVX2/FMA (src/cpu_check.h); AVX-512 kernels are
// compiled in and called only when the CPU and OS support them (XCR0's opmask / ZMM state).
// ARC_AVX512=0 turns the AVX-512 requantization path off (A/B tests and machines where it is unwanted).
#pragma once
#include <cstdlib>

#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
#include <intrin.h>
#elif (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__i386__))
#include <immintrin.h>
#endif

namespace inferzero_cpu {
inline bool has_avx512_requant() {
#if (defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))) || \
    ((defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__i386__)))
  static const bool ok = [] {
    const char* e = std::getenv("ARC_AVX512");
    if (e && std::atoi(e) == 0) return false;
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    int r[4] = {};
    __cpuid(r, 0);
    if (r[0] < 7) return false;
    __cpuid(r, 1);
    const bool f16c = (r[2] >> 29) & 1, osxsave = (r[2] >> 27) & 1, avx = (r[2] >> 28) & 1;
    if (!f16c || !osxsave || !avx) return false;
    if ((_xgetbv(0) & 0xE6u) != 0xE6u) return false;  // (XMM, YMM, opmask, ZMM_Hi256, Hi16_ZMM)
    __cpuidex(r, 7, 0);
    const unsigned b = (unsigned)r[1];
    return (b & (1u << 16)) && (b & (1u << 17)) && (b & (1u << 30)) && (b & (1u << 31));  // F, DQ, BW, VL
#else
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512dq") &&
           __builtin_cpu_supports("avx512bw") && __builtin_cpu_supports("avx512vl") && __builtin_cpu_supports("f16c");
#endif
  }();
  return ok;
#else
  return false;
#endif
}
}  // namespace inferzero_cpu
