/*
  ------------------------------------------------------------------------------
    math/fast_interp.h

    Linear, smoothstep, 4-point Cubic Hermite & power-of-2 ring-buffer taps.
    Ported from lib-cmajor (src-cmajor.library/math/fast_interp.cmajor).
  ------------------------------------------------------------------------------
*/

#pragma once

#include <algorithm>
#include <cmath>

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

inline float smoothstep (float edge0, float edge1, float x) noexcept
{
    const float denom = std::max (1.0e-6f, edge1 - edge0);
    const float t     = std::clamp ((x - edge0) / denom, 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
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

/** Power-of-2 ring buffer linear tap (mask = size - 1, no modulo division). */
template <typename Buffer>
inline float readPow2Linear (const Buffer& buf, int writePos, int mask, float delaySamples) noexcept
{
    const float d  = std::max (0.0f, delaySamples);
    const int   di = static_cast<int> (std::floor (d));
    const float f  = d - static_cast<float> (di);
    const int   i0 = (writePos - di) & mask;
    const int   i1 = (i0 - 1) & mask;
    const float y0 = buf[static_cast<size_t> (i0)];
    const float y1 = buf[static_cast<size_t> (i1)];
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
    return cubicHermite (buf[static_cast<size_t> (im1)],
                         buf[static_cast<size_t> (i0)],
                         buf[static_cast<size_t> (i1)],
                         buf[static_cast<size_t> (i2)], f);
}

} // namespace mng::math::interp
