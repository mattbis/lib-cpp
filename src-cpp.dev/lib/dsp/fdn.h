/*
  ------------------------------------------------------------------------------
    dsp/fdn.h

    Orthonormal Householder reflection (O(N)), Walsh-Hadamard 4x4 / 8x8
    butterflies, and a zero-allocation N-channel Householder Feedback Delay
    Network (FDN) reverb tank.
  ------------------------------------------------------------------------------
*/

#pragma once

#include "delay.h"
#include <algorithm>
#include <array>
#include <cstddef>

namespace mng::dsp::fdn
{

/** Orthonormal N-channel Householder reflection: y_i = x_i - (2/N) * sum(x).
    Energy-preserving (||y||_2 == ||x||_2) for any N >= 2. */
template <std::size_t N>
inline void householderMix (std::array<float, N>& v) noexcept
{
    static_assert (N >= 2, "Householder mix requires N >= 2");
    constexpr float kScale = 2.0f / static_cast<float> (N);

    float sum = 0.0f;
    for (std::size_t i = 0; i < N; ++i)
        sum += v[i];

    const float offset = sum * kScale;
    for (std::size_t i = 0; i < N; ++i)
        v[i] -= offset;
}

/** Orthonormal 4x4 Walsh-Hadamard butterfly (exact 0.5x scaling). */
inline void hadamard4 (std::array<float, 4>& v) noexcept
{
    const float a0 = v[0] + v[1];
    const float a1 = v[0] - v[1];
    const float a2 = v[2] + v[3];
    const float a3 = v[2] - v[3];

    v[0] = (a0 + a2) * 0.5f;
    v[1] = (a1 + a3) * 0.5f;
    v[2] = (a0 - a2) * 0.5f;
    v[3] = (a1 - a3) * 0.5f;
}

/** Orthonormal 8x8 Walsh-Hadamard butterfly (1/sqrt(8) scaling). */
inline void hadamard8 (std::array<float, 8>& v) noexcept
{
    constexpr float kInvSqrt8 = 0.35355339059327376220f;

    for (std::size_t i = 0; i < 8; i += 2)
    {
        const float x = v[i];
        const float y = v[i + 1];
        v[i]     = x + y;
        v[i + 1] = x - y;
    }
    for (std::size_t i = 0; i < 8; i += 4)
    {
        for (std::size_t j = 0; j < 2; ++j)
        {
            const float x = v[i + j];
            const float y = v[i + j + 2];
            v[i + j]     = x + y;
            v[i + j + 2] = x - y;
        }
    }
    for (std::size_t j = 0; j < 4; ++j)
    {
        const float x = v[j];
        const float y = v[j + 4];
        v[j]     = (x + y) * kInvSqrt8;
        v[j + 4] = (x - y) * kInvSqrt8;
    }
}

/** Allocation-free N-channel Householder FDN reverb tank with per-line damping. */
template <std::size_t N, std::size_t CapacityPow2>
struct HouseholderFdn
{
    static_assert (N >= 2, "HouseholderFdn requires N >= 2");

    std::array<mng::dsp::delay::DelayLine<CapacityPow2>, N> lines{};
    std::array<int, N>   delaySamples{};
    std::array<float, N> dampState{};
    float feedback = 0.75f;
    float damp     = 0.25f;

    HouseholderFdn() noexcept
    {
        // Default mutually coprime-ish lengths scaled across lines.
        for (std::size_t i = 0; i < N; ++i)
            delaySamples[i] = std::clamp (static_cast<int> (251 + i * 197),
                                          1, mng::dsp::delay::DelayLine<CapacityPow2>::kMask);
    }

    void reset() noexcept
    {
        for (auto& line : lines)
            line.reset();
        dampState.fill (0.0f);
    }

    void setDelayLengths (const std::array<int, N>& samples) noexcept
    {
        for (std::size_t i = 0; i < N; ++i)
            delaySamples[i] = std::clamp (samples[i],
                                          1, mng::dsp::delay::DelayLine<CapacityPow2>::kMask);
    }

    void setParams (float fb, float damping) noexcept
    {
        feedback = std::clamp (fb, -0.995f, 0.995f);
        damp     = std::clamp (damping, 0.0f, 0.99f);
    }

    /** Process mono input, returning mono wet sum. */
    float processMono (float input) noexcept
    {
        std::array<float, N> taps{};
        float wet = 0.0f;

        for (std::size_t i = 0; i < N; ++i)
        {
            const float raw = lines[i].readInteger (delaySamples[i]);
            dampState[i] = raw * (1.0f - damp) + dampState[i] * damp;
            taps[i]      = dampState[i];
            wet         += raw;
        }

        householderMix (taps);

        const float inScaled = input / static_cast<float> (N);
        for (std::size_t i = 0; i < N; ++i)
            lines[i].write (inScaled + taps[i] * feedback);

        return wet / static_cast<float> (N);
    }

    /** Process stereo input into decorrelated stereo wet outputs. */
    void processStereo (float inL, float inR, float& outL, float& outR) noexcept
    {
        std::array<float, N> taps{};
        float sumL = 0.0f;
        float sumR = 0.0f;

        for (std::size_t i = 0; i < N; ++i)
        {
            const float raw = lines[i].readInteger (delaySamples[i]);
            dampState[i] = raw * (1.0f - damp) + dampState[i] * damp;
            taps[i]      = dampState[i];

            const float sign = (i & 1u) ? -1.0f : 1.0f;
            if ((i & 1u) == 0u)
                sumL += raw;
            else
                sumR += raw * sign;
        }

        householderMix (taps);

        const float norm = 1.0f / static_cast<float> (N);
        for (std::size_t i = 0; i < N; ++i)
        {
            const float inj = ((i & 1u) == 0u) ? inL : inR;
            lines[i].write (inj * norm + taps[i] * feedback);
        }

        const float outNorm = 2.0f * norm;
        outL = sumL * outNorm;
        outR = sumR * outNorm;
    }
};

} // namespace mng::dsp::fdn
