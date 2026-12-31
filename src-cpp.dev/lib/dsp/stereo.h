/*
  ------------------------------------------------------------------------------
    dsp/stereo.h

    Mid-Side encode/decode, stereo width, balance/pan, and mono sum utilities.
  ------------------------------------------------------------------------------
*/

#pragma once

#include <algorithm>
#include <cmath>

namespace mng::dsp::stereo
{

inline constexpr float kInvSqrt2 = 0.70710678118654752440f;

/** Power-preserving Mid-Side encode: mid = (L + R) * 0.7071, side = (L - R) * 0.7071. */
inline void encodeMidSide (float l, float r, float& mid, float& side) noexcept
{
    mid  = (l + r) * kInvSqrt2;
    side = (l - r) * kInvSqrt2;
}

/** Power-preserving Mid-Side decode. */
inline void decodeMidSide (float mid, float side, float& l, float& r) noexcept
{
    l = (mid + side) * kInvSqrt2;
    r = (mid - side) * kInvSqrt2;
}

/** Adjust stereo width: 0 = mono, 1 = unity, > 1 = widened. */
inline void applyWidth (float& l, float& r, float width) noexcept
{
    const float w    = std::max (0.0f, width);
    const float mid  = 0.5f * (l + r);
    const float side = 0.5f * (l - r) * w;
    l = mid + side;
    r = mid - side;
}

/** Equal-power stereo balance for bal in [-1, +1]. */
inline void applyBalance (float& l, float& r, float bal) noexcept
{
    const float b     = std::clamp (bal, -1.0f, 1.0f);
    const float theta = (b + 1.0f) * 0.7853981633974483f;
    l *= std::cos (theta) * 1.4142135623730951f;
    r *= std::sin (theta) * 1.4142135623730951f;
}

/** Stereo-to-mono sum (-6 dB). */
inline float sumToMono (float l, float r) noexcept
{
    return 0.5f * (l + r);
}

} // namespace mng::dsp::stereo
