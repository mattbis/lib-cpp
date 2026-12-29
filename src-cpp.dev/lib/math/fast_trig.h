/*
  ------------------------------------------------------------------------------
    math/fast_trig.h

    Zero-transcendental audio-rate trig & quadrature oscillators.
    Ported from lib-cmajor (src-cmajor.library/math/fast_trig.cmajor).
  ------------------------------------------------------------------------------
*/

#pragma once

#include <algorithm>
#include <array>
#include <cmath>

namespace mng::math::trig
{

inline constexpr float  kPiF    = 3.14159265358979323846f;
inline constexpr float  kTwoPiF = 6.28318530717958647692f;
inline constexpr double kPiD    = 3.14159265358979323846;
inline constexpr double kTwoPiD = 6.28318530717958647692;

/** Parabolic fast sin(2*pi*ph01) on normalized phase [0, 1) -> [-1, 1].
    ~5 FMAs, 0 LUT. Max abs error ~1.09e-3 (-59 dB THD). Ideal for LFOs. */
inline float fastSin01 (float ph01) noexcept
{
    const float x = (ph01 - std::floor (ph01)) * 2.0f - 1.0f;
    const float y = -4.0f * x * (1.0f - std::fabs (x));
    return y * (0.225f * std::fabs (y) + 0.775f);
}

/** Parabolic fast cos(2*pi*ph01) on normalized phase [0, 1) -> [-1, 1]. */
inline float fastCos01 (float ph01) noexcept
{
    return fastSin01 (ph01 + 0.25f);
}

/** Audio-grade 9th-order minimax cos(2*pi*cycles). Max abs error < 1.5e-6. */
inline float cycleCos (double cycles) noexcept
{
    const double wrapped = cycles - std::floor (cycles);
    const float  x  = static_cast<float> (std::fabs (wrapped - 0.5) - 0.25) * kTwoPiF;
    const float  x2 = x * x;
    return x * (1.0f + x2 * (-0.16666657f + x2 * (0.00833296f + x2 * (-0.00019807f + x2 * 0.00000260f))));
}

/** Audio-grade 9th-order minimax sin(2*pi*cycles). Max abs error < 1.5e-6. */
inline float cycleSin (double cycles) noexcept
{
    return cycleCos (cycles - 0.25);
}

/** Fast Pade [5/4] tan(rad) for rad in [0, 1.38] (fc <= 0.44 * fs).
    Relative error < 0.002% across [0, 1.35] rad. Ideal for modulated TPT SVFs. */
inline float fastTanHalf (float rad) noexcept
{
    const float x  = std::clamp (rad, 0.0f, 1.38f);
    const float x2 = x * x;
    const float x4 = x2 * x2;
    return x * (945.0f - 105.0f * x2 + x4) / (945.0f - 420.0f * x2 + 15.0f * x4);
}

/** 256-point precomputed sine lookup table with linear interpolation.
    Max abs error ~7.5e-5 (-82 dB). */
struct SinLut256
{
    std::array<float, 256> table{};

    void prepare() noexcept
    {
        for (int i = 0; i < 256; ++i)
            table[static_cast<size_t> (i)] = static_cast<float> (std::sin (kTwoPiD * static_cast<double> (i) / 256.0));
    }

    float sample (float ph01) const noexcept
    {
        const float p  = (ph01 - std::floor (ph01)) * 256.0f;
        const int   i0 = static_cast<int> (std::floor (p));
        const float f  = p - static_cast<float> (i0);
        const float a  = table[static_cast<size_t> (i0 & 255)];
        const float b  = table[static_cast<size_t> ((i0 + 1) & 255)];
        return a + (b - a) * f;
    }

    float sampleCos (float ph01) const noexcept
    {
        return sample (ph01 + 0.25f);
    }
};

/** 256-point precomputed tangent LUT for TPT filter cutoff sweeps. */
struct TanLut256
{
    std::array<float, 256> table{};
    float maxHz    = 20000.0f;
    float invMaxHz = 255.0f / 20000.0f;

    void prepare (double sampleRate, float maxCutoffHz) noexcept
    {
        const float fsSafe  = static_cast<float> (std::max (1000.0, sampleRate));
        const float nyqSafe = fsSafe * 0.44f;
        maxHz    = std::min (std::max (maxCutoffHz, 20.0f), nyqSafe);
        invMaxHz = 255.0f / maxHz;
        for (int i = 0; i < 256; ++i)
        {
            const double hz = std::max (1.0, static_cast<double> (i) * (static_cast<double> (maxHz) / 255.0));
            table[static_cast<size_t> (i)] = static_cast<float> (std::tan (kPiD * hz / std::max (1000.0, sampleRate)));
        }
    }

    float lookup (float hz) const noexcept
    {
        const float pos = std::clamp (hz, 0.0f, maxHz) * invMaxHz;
        const int   i0  = std::clamp (static_cast<int> (std::floor (pos)), 0, 254);
        const float f   = pos - static_cast<float> (i0);
        const float a   = table[static_cast<size_t> (i0)];
        const float b   = table[static_cast<size_t> (i0 + 1)];
        return a + (b - a) * f;
    }
};

/** Quadrature complex-phasor oscillator (simultaneous cos + sin, 4 muls + 2 adds/sample). */
struct QuadratureOsc
{
    double x           = 1.0;
    double y           = 0.0;
    double rotC        = 1.0;
    double rotS        = 0.0;
    int    renormCount = 0;

    void reset() noexcept
    {
        x = 1.0;
        y = 0.0;
        renormCount = 0;
    }

    void setFrequency (double hz, double sampleRate) noexcept
    {
        const double w = kTwoPiD * std::clamp (hz / std::max (1000.0, sampleRate), 0.0, 0.49);
        rotC = std::cos (w);
        rotS = std::sin (w);
    }

    void tick (float& outCos, float& outSin) noexcept
    {
        const double nx = x * rotC - y * rotS;
        const double ny = x * rotS + y * rotC;
        x = nx;
        y = ny;

        if (++renormCount >= 64)
        {
            renormCount = 0;
            const double r2   = x * x + y * y;
            const double corr = 1.5 - 0.5 * r2;
            x *= corr;
            y *= corr;
        }

        outCos = static_cast<float> (x);
        outSin = static_cast<float> (y);
    }
};

} // namespace mng::math::trig
