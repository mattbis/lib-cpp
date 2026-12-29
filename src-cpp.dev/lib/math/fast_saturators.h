/*
  ------------------------------------------------------------------------------
    math/fast_saturators.h

    Zero-transcendental tanh approximations, soft clippers, op-amp drive,
    and West-Coast wavefolders.
    Ported from lib-cmajor (src-cmajor.library/math/fast_saturators.cmajor).
  ------------------------------------------------------------------------------
*/

#pragma once

#include <algorithm>
#include <cmath>

namespace mng::math::sat
{

/** Rational soft-clipper x / (1 + |x|). C^1 smooth, f'(0)=1, strictly (-1, 1). */
inline float softClip (float x) noexcept
{
    return x / (1.0f + std::fabs (x));
}

inline void softClipStereo (float& l, float& r) noexcept
{
    l = softClip (l);
    r = softClip (r);
}

/** Fast Pade [3/2] tanh approximation (exact +-1 at |x| >= 3). Max err ~0.024. */
inline float fastTanh (float x) noexcept
{
    const float xc = std::clamp (x, -3.0f, 3.0f);
    const float x2 = xc * xc;
    return xc * (27.0f + x2) / (27.0f + 9.0f * x2);
}

inline void fastTanhStereo (float& l, float& r) noexcept
{
    l = fastTanh (l);
    r = fastTanh (r);
}

/** High-accuracy Pade [7/6] tanh approximation (Lambert CF).
    Max abs error < 9.6e-5, monotonic [-1, 1], zero overshoot. */
inline float fastTanhAccurate (float x) noexcept
{
    const float xc  = std::clamp (x, -4.97f, 4.97f);
    const float x2  = xc * xc;
    const float num = xc * (135135.0f + x2 * (17325.0f + x2 * (378.0f + x2)));
    const float den = 135135.0f + x2 * (62370.0f + x2 * (3150.0f + 28.0f * x2));
    return std::clamp (num / den, -1.0f, 1.0f);
}

/** Division-free C^1 cubic soft clipper (reaches +-1 at |x| = 1.5). */
inline float cubicSoftClip (float x) noexcept
{
    const float xc = std::clamp (x, -1.5f, 1.5f);
    return xc - 0.14814815f * xc * xc * xc;
}

/** Asymmetric NJM4558-style op-amp warmth (drive in [0, 1]). */
inline float opAmpDrive (float x, float drive) noexcept
{
    if (drive <= 0.001f) return x;
    const float g    = 1.0f + drive * 3.5f;
    const float s    = x * g;
    const float asym = s + 0.06f * drive * s * s;
    const float y    = asym / (1.0f + 0.55f * std::fabs (asym));
    return y / (1.0f + drive * 1.45f);
}

/** Branchless West-Coast triangle wavefolder (maps real x into [-1, 1]). */
inline float wavefoldTriangle (float x) noexcept
{
    const float q = 0.25f * x + 0.25f;
    return 4.0f * std::fabs (q - std::floor (q + 0.5f)) - 1.0f;
}

/** Hard clipper to [-1, 1]. */
inline float hardClip (float x) noexcept
{
    return std::clamp (x, -1.0f, 1.0f);
}

} // namespace mng::math::sat
