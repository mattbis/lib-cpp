/*
  ------------------------------------------------------------------------------
    math/fast_interp.h

    Linear, smoothstep/smootherstep, remap, expLerp, equal-power pan/crossfade,
    bilinear, 4-point Cubic Hermite / Lagrange / Optimal (Niemitalo),
    power-of-2 ring-buffer taps, and normalized wavetable LUT readers.
    Ported & extended from lib-cmajor (src-cmajor.library/math/fast_interp.cmajor).
  ------------------------------------------------------------------------------
*/

#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>

namespace mng::math::interp
{

inline float lerp (float a, float b, float t) noexcept
{
    return a + (b - a) * t;
}

inline void lerpStereo (float al, float ar, float bl, float br, float t,
                        float& outL, float& outR) noexcept
{
    outL = al + (bl - al) * t;
    outR = ar + (br - ar) * t;
}

/** Inverse linear interpolation: returns t such that lerp(a, b, t) == x. */
inline float invLerp (float a, float b, float x) noexcept
{
    const float denom = b - a;
    if (std::fabs (denom) < 1.0e-12f)
        return 0.0f;
    return (x - a) / denom;
}

/** Linearly remap x from [inMin, inMax] to [outMin, outMax] (unclamped). */
inline float remap (float x, float inMin, float inMax, float outMin, float outMax) noexcept
{
    return lerp (outMin, outMax, invLerp (inMin, inMax, x));
}

/** Linearly remap x from [inMin, inMax] to [outMin, outMax], clamped to output range. */
inline float remapClamped (float x, float inMin, float inMax, float outMin, float outMax) noexcept
{
    const float t = std::clamp (invLerp (inMin, inMax, x), 0.0f, 1.0f);
    return lerp (outMin, outMax, t);
}

/** Exponential / log-space interpolation for positive values (e.g. Hz, gain). */
inline float expLerp (float a, float b, float t) noexcept
{
    const float sa = std::max (1.0e-7f, a);
    const float sb = std::max (1.0e-7f, b);
    return sa * std::pow (sb / sa, t);
}

/** 2D bilinear interpolation (tx in [0, 1] along x, ty in [0, 1] along y). */
inline float bilerp (float v00, float v10, float v01, float v11, float tx, float ty) noexcept
{
    const float a = v00 + (v10 - v00) * tx;
    const float b = v01 + (v11 - v01) * tx;
    return a + (b - a) * ty;
}

inline float smoothstep (float edge0, float edge1, float x) noexcept
{
    const float denom = std::max (1.0e-6f, edge1 - edge0);
    const float t     = std::clamp ((x - edge0) / denom, 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

/** C^2-continuous quintic smoothstep (6t^5 - 15t^4 + 10t^3). */
inline float smootherstep (float edge0, float edge1, float x) noexcept
{
    const float denom = std::max (1.0e-6f, edge1 - edge0);
    const float t     = std::clamp ((x - edge0) / denom, 0.0f, 1.0f);
    return t * t * t * (t * (t * 6.0f - 15.0f) + 10.0f);
}

/** Equal-power pan gains for pan in [-1, +1] (center = -3 dB each, ~0.7071). */
inline void equalPowerPan (float pan, float& gainL, float& gainR) noexcept
{
    const float p     = std::clamp (pan, -1.0f, 1.0f);
    const float theta = (p + 1.0f) * 0.7853981633974483f; // (p + 1) * pi / 4
    gainL = std::cos (theta);
    gainR = std::sin (theta);
}

/** Equal-power crossfade between a and b for mix in [0, 1]. */
inline float equalPowerCrossfade (float a, float b, float mix) noexcept
{
    const float m     = std::clamp (mix, 0.0f, 1.0f);
    const float theta = m * 1.5707963267948966f; // mix * pi / 2
    return a * std::cos (theta) + b * std::sin (theta);
}

/** 4-point Catmull-Rom / Cubic Hermite interpolator (t in [0, 1] between y0 & y1). */
inline float cubicHermite (float ym1, float y0, float y1, float y2, float t) noexcept
{
    const float c0 = y0;
    const float c1 = 0.5f * (y1 - ym1);
    const float c2 = ym1 - 2.5f * y0 + 2.0f * y1 - 0.5f * y2;
    const float c3 = 0.5f * (y2 - ym1) + 1.5f * (y0 - y1);
    return ((c3 * t + c2) * t + c1) * t + c0;
}

/** 4-point Lagrange interpolator (t in [0, 1] between y0 & y1). Exact at integer points. */
inline float cubicLagrange (float ym1, float y0, float y1, float y2, float t) noexcept
{
    const float d0 = t + 1.0f;
    const float d1 = t;
    const float d2 = t - 1.0f;
    const float d3 = t - 2.0f;
    return (-d1 * d2 * d3 * (1.0f / 6.0f)) * ym1
         + ( d0 * d2 * d3 * 0.5f)          * y0
         + (-d0 * d1 * d3 * 0.5f)          * y1
         + ( d0 * d1 * d2 * (1.0f / 6.0f)) * y2;
}

/** 4-point 3rd-order Optimal interpolator (Olli Niemitalo, 2x oversampled).
    Lower stopband aliasing than Catmull-Rom for wavetables & pitch shifting. */
inline float cubicOptimal4 (float ym1, float y0, float y1, float y2, float t) noexcept
{
    const float z     = t - 0.5f;
    const float even1 = y1 + y0;
    const float odd1  = y1 - y0;
    const float even2 = y2 + ym1;
    const float odd2  = y2 - ym1;
    const float c0    = even1 * 0.45645918406487612f + even2 * 0.04354173901996461f;
    const float c1    = odd1  * 0.47236675362442071f + odd2  * 0.17686613581136501f;
    const float c2    = even1 * -0.253674794204558521f + even2 * 0.25371918651882464f;
    const float c3    = odd1  * -0.37917091811631082f + odd2  * 0.12629031521985212f;
    return ((c3 * z + c2) * z + c1) * z + c0;
}

/** Power-of-2 ring buffer linear tap (mask = size - 1, no modulo division). */
template <typename Buffer>
inline float readPow2Linear (const Buffer& buf, int writePos, int mask, float delaySamples) noexcept
{
    const float d  = std::max (0.0f, delaySamples);
    const int   di = static_cast<int> (std::floor (d));
    const float f  = d - static_cast<float> (di);
    const int   i0 = (writePos - di) & mask;
    const int   i1 = (i0 - 1) & mask;
    const float y0 = buf[static_cast<std::size_t> (i0)];
    const float y1 = buf[static_cast<std::size_t> (i1)];
    return y0 + (y1 - y0) * f;
}

/** Power-of-2 ring buffer 4-point Cubic Hermite tap (mask = size - 1). */
template <typename Buffer>
inline float readPow2Hermite (const Buffer& buf, int writePos, int mask, float delaySamples) noexcept
{
    const float d   = std::max (1.0f, delaySamples);
    const int   di  = static_cast<int> (std::floor (d));
    const float f   = d - static_cast<float> (di);
    const int   im1 = (writePos - di + 1) & mask;
    const int   i0  = (writePos - di) & mask;
    const int   i1  = (writePos - di - 1) & mask;
    const int   i2  = (writePos - di - 2) & mask;
    return cubicHermite (buf[static_cast<std::size_t> (im1)],
                         buf[static_cast<std::size_t> (i0)],
                         buf[static_cast<std::size_t> (i1)],
                         buf[static_cast<std::size_t> (i2)], f);
}

/** Power-of-2 ring buffer 4-point Optimal (Niemitalo) tap (mask = size - 1). */
template <typename Buffer>
inline float readPow2Optimal4 (const Buffer& buf, int writePos, int mask, float delaySamples) noexcept
{
    const float d   = std::max (1.0f, delaySamples);
    const int   di  = static_cast<int> (std::floor (d));
    const float f   = d - static_cast<float> (di);
    const int   im1 = (writePos - di + 1) & mask;
    const int   i0  = (writePos - di) & mask;
    const int   i1  = (writePos - di - 1) & mask;
    const int   i2  = (writePos - di - 2) & mask;
    return cubicOptimal4 (buf[static_cast<std::size_t> (im1)],
                          buf[static_cast<std::size_t> (i0)],
                          buf[static_cast<std::size_t> (i1)],
                          buf[static_cast<std::size_t> (i2)], f);
}

/** Power-of-2 wavetable linear lookup for normalized phase in [0, 1). */
template <typename Buffer>
inline float readTablePow2Linear (const Buffer& table, int size, float phase01) noexcept
{
    const int   mask = size - 1;
    const float p    = (phase01 - std::floor (phase01)) * static_cast<float> (size);
    const int   i0   = static_cast<int> (p) & mask;
    const int   i1   = (i0 + 1) & mask;
    const float f    = p - std::floor (p);
    return lerp (table[static_cast<std::size_t> (i0)],
                 table[static_cast<std::size_t> (i1)], f);
}

/** Power-of-2 wavetable 4-point Hermite lookup for normalized phase in [0, 1). */
template <typename Buffer>
inline float readTablePow2Hermite (const Buffer& table, int size, float phase01) noexcept
{
    const int   mask = size - 1;
    const float p    = (phase01 - std::floor (phase01)) * static_cast<float> (size);
    const int   i0   = static_cast<int> (p) & mask;
    const int   im1  = (i0 - 1) & mask;
    const int   i1   = (i0 + 1) & mask;
    const int   i2   = (i0 + 2) & mask;
    const float f    = p - std::floor (p);
    return cubicHermite (table[static_cast<std::size_t> (im1)],
                         table[static_cast<std::size_t> (i0)],
                         table[static_cast<std::size_t> (i1)],
                         table[static_cast<std::size_t> (i2)], f);
}

} // namespace mng::math::interp
