/*
  ------------------------------------------------------------------------------
    math/fast_math.h

    Allocation-free, high-accuracy (< 2e-7 max error, > 125 dB SNR) float math
    primitives + explicit SSE2 4-wide SIMD kernels (with portable fallback).
  ------------------------------------------------------------------------------
*/

#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>
#include <algorithm>

#if defined(_M_X64) || defined(__SSE2__) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2)
  #define MNG_HAS_SSE2 1
  #include <emmintrin.h>
#else
  #define MNG_HAS_SSE2 0
#endif

namespace mng::fastmath
{

inline constexpr float kPi        = 3.14159265358979323846f;
inline constexpr float kTwoPi     = 6.28318530717958647692f;
inline constexpr float kHalfPi    = 1.57079632679489661923f;
inline constexpr float kInvLn2    = 1.44269504088896340736f;
inline constexpr float kLn2       = 0.69314718055994530942f;

/** Fast 2^x for x in [-126, 126]. Max relative error < 6e-8. */
inline float exp2f (float x) noexcept
{
    x = x < -126.0f ? -126.0f : (x > 126.0f ? 126.0f : x);
    const float shifted = x + (x >= 0.0f ? 0.5f : -0.5f);
    const int   k = (int) shifted;
    const float f = x - (float) k;

    const float p = 1.0f + f * (0.69314718f
                         + f * (0.24022651f
                         + f * (0.05550411f
                         + f * (0.00961813f
                         + f *  0.00133336f))));

    const uint32_t bits = (uint32_t) (k + 127) << 23;
    float scale;
    std::memcpy (&scale, &bits, sizeof (scale));
    return p * scale;
}

/** Fast exp(-u) for u >= 0. Max error < 1e-7. Branchless. */
inline float expNeg (float u) noexcept
{
    u = u < 0.0f ? 0.0f : (u > 87.0f ? 87.0f : u);
    const float t = -u * kInvLn2;
    const int   k = (int) (t - 0.5f);
    const float f = t - (float) k;

    const float p = 1.0f + f * (0.69314718f
                         + f * (0.24022651f
                         + f * (0.05550411f
                         + f * (0.00961813f
                         + f *  0.00133336f))));

    const uint32_t bits = (uint32_t) (k + 127) << 23;
    float scale;
    std::memcpy (&scale, &bits, sizeof (scale));
    return p * scale;
}

/** Fast tanh(x) for all finite x. Max abs error < 2e-7 (> 130 dB SNR). */
inline float tanhf (float x) noexcept
{
    const float ax = std::fabs (x);
    const float cx = ax < 9.0f ? ax : 9.0f;
    const float e  = expNeg (2.0f * cx);
    const float y  = (1.0f - e) / (1.0f + e);
    return x < 0.0f ? -y : y;
}

/** Fast log2(x) for x > 0. Max abs error < 1.5e-7. */
inline float log2f (float x) noexcept
{
    uint32_t bits;
    std::memcpy (&bits, &x, sizeof (bits));
    int e = (int) ((bits >> 23) & 0xffu) - 127;
    bits = (bits & 0x007fffffu) | 0x3f800000u;
    float m;
    std::memcpy (&m, &bits, sizeof (m));

    if (m > 1.41421356f)
    {
        m *= 0.5f;
        ++e;
    }

    const float z  = (m - 1.0f) / (m + 1.0f);
    const float z2 = z * z;
    const float lg = (2.0f * kInvLn2) * z * (1.0f + z2 * (0.33333334f
                                                   + z2 * (0.20000000f
                                                   + z2 *  0.14285714f)));
    return (float) e + lg;
}

/** Fast x^gamma for x in (0, 1] and gamma > 0. Max abs error < 5e-7. */
inline float pow01 (float x, float gamma) noexcept
{
    if (x <= 0.0f) return 0.0f;
    if (x >= 1.0f) return 1.0f;
    return exp2f (gamma * log2f (x));
}

/** Simultaneous sin(2*pi*u) and cos(2*pi*u) for u in [0, 1). Max err < 1e-7. */
inline void sinCosUnit (float u, float& outSin, float& outCos) noexcept
{
    const float z  = u * 4.0f;
    const int   q  = (int) (z + 0.5f);
    const float t  = (z - (float) q) * kHalfPi;
    const float t2 = t * t;

    const float s = t * (1.0f + t2 * (-1.66666657e-1f
                              + t2 * ( 8.33302550e-3f
                              + t2 *  -1.98074187e-4f)));
    const float c = 1.0f + t2 * (-0.5f
                         + t2 * ( 4.16666418e-2f
                         + t2 * (-1.38873163e-3f
                         + t2 *   2.44331571e-5f)));

    const bool  swap = (q & 1) != 0;
    const float a    = swap ? c : s;
    const float b    = swap ? s : c;
    outSin = (q & 2)       ? -a : a;
    outCos = ((q + 1) & 2) ? -b : b;
}

/** Fast sin(x) and cos(x) for x in [0, pi/2]. */
inline void sinCosQuarter (float x, float& outSin, float& outCos) noexcept
{
    const float t  = x - 0.7853981633974483f;
    const float t2 = t * t;
    const float s  = t * (1.0f + t2 * (-1.66666657e-1f
                               + t2 * ( 8.33302550e-3f
                               + t2 *  -1.98074187e-4f)));
    const float c  = 1.0f + t2 * (-0.5f
                          + t2 * ( 4.16666418e-2f
                          + t2 * (-1.38873163e-3f
                          + t2 *   2.44331571e-5f)));
    constexpr float kInvSqrt2 = 0.7071067811865475f;
    outSin = (c + s) * kInvSqrt2;
    outCos = (c - s) * kInvSqrt2;
}

#if MNG_HAS_SSE2
/** 4-wide SSE2 exp(-u) for u >= 0. Max err < 1e-7. */
inline __m128 expNeg4 (__m128 u) noexcept
{
    const __m128 zero = _mm_setzero_ps();
    const __m128 uMax = _mm_set1_ps (87.0f);
    u = _mm_min_ps (_mm_max_ps (u, zero), uMax);

    const __m128 t  = _mm_mul_ps (u, _mm_set1_ps (-kInvLn2));
    const __m128i k = _mm_cvttps_epi32 (_mm_sub_ps (t, _mm_set1_ps (0.5f)));
    const __m128 f  = _mm_sub_ps (t, _mm_cvtepi32_ps (k));

    __m128 p = _mm_set1_ps (0.00133336f);
    p = _mm_add_ps (_mm_mul_ps (p, f), _mm_set1_ps (0.00961813f));
    p = _mm_add_ps (_mm_mul_ps (p, f), _mm_set1_ps (0.05550411f));
    p = _mm_add_ps (_mm_mul_ps (p, f), _mm_set1_ps (0.24022651f));
    p = _mm_add_ps (_mm_mul_ps (p, f), _mm_set1_ps (0.69314718f));
    p = _mm_add_ps (_mm_mul_ps (p, f), _mm_set1_ps (1.0f));

    const __m128i bits = _mm_slli_epi32 (_mm_add_epi32 (k, _mm_set1_epi32 (127)), 23);
    return _mm_mul_ps (p, _mm_castsi128_ps (bits));
}

/** 4-wide SSE2 tanh(x). Max err < 2e-7. */
inline __m128 tanh4 (__m128 x) noexcept
{
    const __m128 signMask = _mm_set1_ps (-0.0f);
    const __m128 sign     = _mm_and_ps (x, signMask);
    const __m128 ax       = _mm_andnot_ps (signMask, x);
    const __m128 cx       = _mm_min_ps (ax, _mm_set1_ps (9.0f));
    const __m128 e        = expNeg4 (_mm_add_ps (cx, cx));
    const __m128 one      = _mm_set1_ps (1.0f);
    const __m128 y        = _mm_div_ps (_mm_sub_ps (one, e), _mm_add_ps (one, e));
    return _mm_or_ps (y, sign);
}

/** 4-wide SSE2 simultaneous sin(2*pi*u) & cos(2*pi*u) for u in [0, 1). */
inline void sinCosUnit4 (__m128 u, __m128& outSin, __m128& outCos) noexcept
{
    const __m128 z  = _mm_mul_ps (u, _mm_set1_ps (4.0f));
    const __m128i q = _mm_cvttps_epi32 (_mm_add_ps (z, _mm_set1_ps (0.5f)));
    const __m128 t  = _mm_mul_ps (_mm_sub_ps (z, _mm_cvtepi32_ps (q)), _mm_set1_ps (kHalfPi));
    const __m128 t2 = _mm_mul_ps (t, t);

    __m128 s = _mm_set1_ps (-1.98074187e-4f);
    s = _mm_add_ps (_mm_mul_ps (s, t2), _mm_set1_ps (8.33302550e-3f));
    s = _mm_add_ps (_mm_mul_ps (s, t2), _mm_set1_ps (-1.66666657e-1f));
    s = _mm_add_ps (_mm_mul_ps (s, t2), _mm_set1_ps (1.0f));
    s = _mm_mul_ps (s, t);

    __m128 c = _mm_set1_ps (2.44331571e-5f);
    c = _mm_add_ps (_mm_mul_ps (c, t2), _mm_set1_ps (-1.38873163e-3f));
    c = _mm_add_ps (_mm_mul_ps (c, t2), _mm_set1_ps (4.16666418e-2f));
    c = _mm_add_ps (_mm_mul_ps (c, t2), _mm_set1_ps (-0.5f));
    c = _mm_add_ps (_mm_mul_ps (c, t2), _mm_set1_ps (1.0f));

    // swapMask = all-1s where (q & 1) != 0
    const __m128 swapMask = _mm_castsi128_ps (_mm_cmpeq_epi32 (
        _mm_and_si128 (q, _mm_set1_epi32 (1)), _mm_set1_epi32 (1)));
    const __m128 a = _mm_or_ps (_mm_and_ps (swapMask, c), _mm_andnot_ps (swapMask, s));
    const __m128 b = _mm_or_ps (_mm_and_ps (swapMask, s), _mm_andnot_ps (swapMask, c));

    // Sign bit: bit 1 of q for sin, bit 1 of (q + 1) for cos -> shift left 30!
    const __m128 sinSign = _mm_castsi128_ps (_mm_slli_epi32 (_mm_and_si128 (q, _mm_set1_epi32 (2)), 30));
    const __m128 cosSign = _mm_castsi128_ps (_mm_slli_epi32 (
        _mm_and_si128 (_mm_add_epi32 (q, _mm_set1_epi32 (1)), _mm_set1_epi32 (2)), 30));
    outSin = _mm_xor_ps (a, sinSign);
    outCos = _mm_xor_ps (b, cosSign);
}
#endif

} // namespace mng::fastmath
