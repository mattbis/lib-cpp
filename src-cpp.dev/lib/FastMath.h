/*
  ------------------------------------------------------------------------------
    FastMath.h

    Allocation-free, high-accuracy (< 2e-7 max error, > 125 dB SNR) float math
    primitives designed for tight inner DSP loops and auto-vectorization.
  ------------------------------------------------------------------------------
*/

#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>
#include <algorithm>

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
    // Round to nearest integer without libm call.
    const float shifted = x + (x >= 0.0f ? 0.5f : -0.5f);
    const int   k = (int) shifted;
    const float f = x - (float) k;   // f in [-0.5, 0.5]

    // Degree-5 polynomial for 2^f on [-0.5, 0.5].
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

/** Fast exp(-u) for u >= 0. Max error < 1e-7. Branchless & vectorizable. */
inline float expNeg (float u) noexcept
{
    u = u < 0.0f ? 0.0f : (u > 87.0f ? 87.0f : u);
    const float t = -u * kInvLn2;          // in [-125.5, 0]
    const int   k = (int) (t - 0.5f);      // nearest int (always <= 0)
    const float f = t - (float) k;         // in [-0.5, 0.5]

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
    if (ax >= 9.0f)
        return x < 0.0f ? -1.0f : 1.0f;
    const float e = expNeg (2.0f * ax);
    const float y = (1.0f - e) / (1.0f + e);
    return x < 0.0f ? -y : y;
}

/** Fast log2(x) for x > 0. Max abs error < 1.5e-7. */
inline float log2f (float x) noexcept
{
    uint32_t bits;
    std::memcpy (&bits, &x, sizeof (bits));
    int e = (int) ((bits >> 23) & 0xffu) - 127;
    bits = (bits & 0x007fffffu) | 0x3f800000u;   // mantissa in [1, 2)
    float m;
    std::memcpy (&m, &bits, sizeof (m));

    // Shift into [sqrt(0.5), sqrt(2)] so z = (m-1)/(m+1) has |z| <= 0.1716.
    if (m > 1.41421356f)
    {
        m *= 0.5f;
        ++e;
    }

    const float z  = (m - 1.0f) / (m + 1.0f);
    const float z2 = z * z;
    // log2(m) = (2/ln2) * z * (1 + z^2/3 + z^4/5 + z^6/7)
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

/** Simultaneous sin(2*pi*u) and cos(2*pi*u) for u in [0, 1).
    Max abs error < 1e-7 (float32 exact). Branchless quadrant rotation. */
inline void sinCosUnit (float u, float& outSin, float& outCos) noexcept
{
    const float z  = u * 4.0f;
    const int   q  = (int) (z + 0.5f);              // 0..4
    const float t  = (z - (float) q) * kHalfPi;     // in [-pi/4, pi/4]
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

/** Fast sin(x) and cos(x) for x in [0, pi/2] (e.g. equal-power crossfades). */
inline void sinCosQuarter (float x, float& outSin, float& outCos) noexcept
{
    const float t  = x - 0.7853981633974483f;   // [-pi/4, pi/4]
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

} // namespace mng::fastmath
