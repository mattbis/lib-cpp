/*
  ------------------------------------------------------------------------------
    math/fast_exp_log.h

    Zero-transcendental 2^x, e^x, dB-to-gain, MIDI-to-Hz, and one-pole alphas.
    Ported from lib-cmajor (src-cmajor.library/math/fast_exp_log.cmajor).
  ------------------------------------------------------------------------------
*/

#pragma once

#include <algorithm>
#include <array>
#include <cmath>

namespace mng::math::exp
{

inline constexpr std::array<float, 25> kPow2IntF = {
    0.000244140625f, 0.00048828125f, 0.0009765625f, 0.001953125f,
    0.00390625f,     0.0078125f,     0.015625f,     0.03125f,
    0.0625f,         0.125f,         0.25f,         0.5f,
    1.0f,
    2.0f,            4.0f,           8.0f,          16.0f,
    32.0f,           64.0f,          128.0f,        256.0f,
    512.0f,          1024.0f,        2048.0f,       4096.0f
};

inline constexpr std::array<double, 25> kPow2IntD = {
    0.000244140625, 0.00048828125, 0.0009765625, 0.001953125,
    0.00390625,     0.0078125,     0.015625,     0.03125,
    0.0625,         0.125,         0.25,         0.5,
    1.0,
    2.0,            4.0,           8.0,          16.0,
    32.0,           64.0,          128.0,        256.0,
    512.0,          1024.0,        2048.0,       4096.0
};

/** Fast 2^x on [-12.0, +12.0] octaves. Max rel error < 1.4e-4 (< 0.25 cents). */
inline float fastExp2 (float x) noexcept
{
    const float xc = std::clamp (x, -12.0f, 11.9999f);
    const float fi = std::floor (xc);
    const int   xi = std::clamp (static_cast<int> (fi) + 12, 0, 24);
    const float xf = xc - fi;
    const float p  = 1.0f + xf * (0.69314718f + xf * (0.24022651f + xf * (0.05550411f + xf * 0.01112220f)));
    return kPow2IntF[static_cast<size_t> (xi)] * p;
}

/** Fast e^x for x in [-8.3, +8.3]. */
inline float fastExp (float x) noexcept
{
    return fastExp2 (x * 1.4426950408889634f);
}

/** Fast e^(-x) for x >= 0 (clamped at 8.3). */
inline float fastExpNeg (float x) noexcept
{
    if (x <= 0.0f) return 1.0f;
    if (x >= 8.3f) return 0.0f;
    return fastExp2 (-x * 1.4426950408889634f);
}

/** Fast dB to linear gain (returns 0.0f below -100 dB). Error < 0.002 dB. */
inline float dBToGainFast (float db) noexcept
{
    if (db <= -100.0f) return 0.0f;
    return fastExp2 (db * 0.16609640474436812f);
}

/** Fast fractional MIDI note to Hz (A4 = 69 -> 440 Hz). Error < 0.25 cents. */
inline float midiToFreqFast (float midiNote) noexcept
{
    return 440.0f * fastExp2 ((midiNote - 69.0f) * 0.08333333333333333f);
}

/** Audio-rate one-pole coefficient alpha = 1 - exp(-2*pi*hz/fs). */
inline float onePoleAlphaFast (float hz, float invSampleRate) noexcept
{
    const float w = std::clamp (6.283185307f * hz * invSampleRate, 0.0f, 8.0f);
    return 1.0f - fastExpNeg (w);
}

/** Ultra-cheap bilinear one-pole coefficient (1 division, 0 exp). */
inline float onePoleAlphaBilinear (float hz, float invSampleRate) noexcept
{
    const float w = std::max (0.0f, 6.283185307f * hz * invSampleRate);
    return w / (1.0f + w);
}

/** High-precision double 2^x LUT (256 fractional steps across 24 octaves).
    Max relative error < 2e-6 (< 0.003 cents). */
struct Pow2Lut64
{
    std::array<double, 257> frac{};

    void prepare() noexcept
    {
        for (int i = 0; i <= 256; ++i)
            frac[static_cast<size_t> (i)] = std::pow (2.0, static_cast<double> (i) / 256.0);
    }

    double pow2 (double x) const noexcept
    {
        const double xc  = std::clamp (x, -12.0, 11.999999);
        const double fi  = std::floor (xc);
        const int    ii  = std::clamp (static_cast<int> (fi) + 12, 0, 24);
        const double fr  = (xc - fi) * 256.0;
        const int    idx = std::clamp (static_cast<int> (fr), 0, 255);
        const double t   = fr - static_cast<double> (idx);
        const double a   = frac[static_cast<size_t> (idx)];
        const double b   = frac[static_cast<size_t> (idx + 1)];
        return kPow2IntD[static_cast<size_t> (ii)] * (a + t * (b - a));
    }
};

} // namespace mng::math::exp
