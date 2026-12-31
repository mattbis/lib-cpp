/*
  ------------------------------------------------------------------------------
    dsp/delay.h

    Allocation-free power-of-2 delay lines (mono & stereo), Schroeder allpass,
    and damped feedback comb filters for chorus, flanger, and reverb.
  ------------------------------------------------------------------------------
*/

#pragma once

#include "../math/fast_interp.h"
#include <algorithm>
#include <array>
#include <cstddef>

namespace mng::dsp::delay
{

/** Fixed-capacity power-of-2 mono ring-buffer delay line (zero heap allocation). */
template <std::size_t CapacityPow2>
struct DelayLine
{
    static_assert ((CapacityPow2 >= 4) && ((CapacityPow2 & (CapacityPow2 - 1)) == 0),
                   "CapacityPow2 must be a power of 2 >= 4");

    static constexpr int kMask = static_cast<int> (CapacityPow2 - 1);

    std::array<float, CapacityPow2> buffer{};
    int writePos = 0;

    void reset() noexcept
    {
        buffer.fill (0.0f);
        writePos = 0;
    }

    void write (float sample) noexcept
    {
        writePos = (writePos + 1) & kMask;
        buffer[static_cast<std::size_t> (writePos)] = sample;
    }

    float readInteger (int delaySamples) const noexcept
    {
        const int d   = std::clamp (delaySamples, 0, kMask);
        const int idx = (writePos - d) & kMask;
        return buffer[static_cast<std::size_t> (idx)];
    }

    float readLinear (float delaySamples) const noexcept
    {
        const float d = std::clamp (delaySamples, 0.0f, static_cast<float> (kMask - 1));
        return mng::math::interp::readPow2Linear (buffer, writePos, kMask, d);
    }

    float readHermite (float delaySamples) const noexcept
    {
        const float d = std::clamp (delaySamples, 1.0f, static_cast<float> (kMask - 2));
        return mng::math::interp::readPow2Hermite (buffer, writePos, kMask, d);
    }

    float readOptimal4 (float delaySamples) const noexcept
    {
        const float d = std::clamp (delaySamples, 1.0f, static_cast<float> (kMask - 2));
        return mng::math::interp::readPow2Optimal4 (buffer, writePos, kMask, d);
    }
};

/** Fixed-capacity power-of-2 stereo ring-buffer delay line. */
template <std::size_t CapacityPow2>
struct DelayLineStereo
{
    DelayLine<CapacityPow2> left;
    DelayLine<CapacityPow2> right;

    void reset() noexcept
    {
        left.reset();
        right.reset();
    }

    void write (float l, float r) noexcept
    {
        left.write (l);
        right.write (r);
    }

    void readLinear (float delayL, float delayR, float& outL, float& outR) const noexcept
    {
        outL = left.readLinear (delayL);
        outR = right.readLinear (delayR);
    }

    void readHermite (float delayL, float delayR, float& outL, float& outR) const noexcept
    {
        outL = left.readHermite (delayL);
        outR = right.readHermite (delayR);
    }
};

/** Schroeder allpass diffuser with integer delay (for reverb / phaser networks). */
template <std::size_t CapacityPow2>
struct AllpassDiffuser
{
    DelayLine<CapacityPow2> delay;
    int   delaySamples = 1;
    float feedback     = 0.5f;

    void reset() noexcept { delay.reset(); }

    void setParams (int samples, float g) noexcept
    {
        delaySamples = std::clamp (samples, 1, DelayLine<CapacityPow2>::kMask);
        feedback     = std::clamp (g, -0.99f, 0.99f);
    }

    float process (float x) noexcept
    {
        const float bufOut = delay.readInteger (delaySamples);
        const float v      = x + bufOut * feedback;
        delay.write (v);
        return bufOut - v * feedback;
    }
};

/** Damped feedback comb filter (Freeverb-style 1-pole LP in feedback path). */
template <std::size_t CapacityPow2>
struct DampedComb
{
    DelayLine<CapacityPow2> delay;
    int   delaySamples = 1;
    float feedback     = 0.7f;
    float damp         = 0.2f;
    float filterState  = 0.0f;

    void reset() noexcept
    {
        delay.reset();
        filterState = 0.0f;
    }

    void setParams (int samples, float fb, float damping) noexcept
    {
        delaySamples = std::clamp (samples, 1, DelayLine<CapacityPow2>::kMask);
        feedback     = std::clamp (fb, -0.995f, 0.995f);
        damp         = std::clamp (damping, 0.0f, 0.99f);
    }

    float process (float x) noexcept
    {
        const float out = delay.readInteger (delaySamples);
        filterState = out * (1.0f - damp) + filterState * damp;
        delay.write (x + filterState * feedback);
        return out;
    }
};

} // namespace mng::dsp::delay
