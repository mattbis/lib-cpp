/*
  ------------------------------------------------------------------------------
    dsp/noise_prng.h

    Zero-division deterministic hash, LCG, Xorshift32, & Paul Kellet pink noise.
    Ported from lib-cmajor (src-cmajor.library/dsp/noise_prng.cmajor).
  ------------------------------------------------------------------------------
*/

#pragma once

#include <cstdint>

namespace mng::dsp::noise
{

/** Stateless deterministic hash -> [0.0, 1.0]. */
inline float hash01 (int32_t a, int32_t b) noexcept
{
    uint32_t x = static_cast<uint32_t> (a + 1) * 747796405u
               + static_cast<uint32_t> (b + 1) * 1597334677u;
    x ^= x >> 16;
    x *= 1103515245u;
    x ^= x >> 13;
    x *= 1664525u;
    x ^= x >> 16;
    return static_cast<float> (x & 0x7fffffffu) * (1.0f / 2147483647.0f);
}

/** Fast 32-bit LCG PRNG (Numerical Recipes constants). */
struct LcgRng
{
    uint32_t state = 0x13579bdfu;

    void seed (uint32_t s) noexcept { state = (s == 0u) ? 0x13579bdfu : s; }

    /** Uniform float in [-1.0, +1.0]. */
    float nextBipolar() noexcept
    {
        state = state * 1664525u + 1013904223u;
        return static_cast<float> ((state >> 16) & 0x7FFFu) * (1.0f / 16383.5f) - 1.0f;
    }

    /** Uniform float in [0.0, 1.0]. */
    float next01() noexcept
    {
        state = state * 1664525u + 1013904223u;
        return static_cast<float> ((state >> 16) & 0x7FFFu) * (1.0f / 32767.0f);
    }
};

/** Xorshift32 PRNG (zero multiplications). */
struct Xorshift32
{
    uint32_t state = 0x2468ace1u;

    void seed (uint32_t s) noexcept { state = (s == 0u) ? 0x2468ace1u : s; }

    uint32_t nextU32() noexcept
    {
        uint32_t x = state;
        if (x == 0u) x = 0x2468ace1u;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        state = x;
        return x;
    }

    /** Uniform float in [-1.0, +1.0]. */
    float nextBipolar() noexcept
    {
        const uint32_t v = nextU32();
        return static_cast<float> ((v >> 8) & 0xFFFFFFu) * (1.0f / 8388607.5f) - 1.0f;
    }
};

/** Paul Kellet economy 3-stage pink noise filter (-3 dB/oct, +-0.5 dB). */
struct PinkNoiseFilter
{
    float b0 = 0.0f;
    float b1 = 0.0f;
    float b2 = 0.0f;

    void reset() noexcept { b0 = b1 = b2 = 0.0f; }

    float tick (float white) noexcept
    {
        b0 = 0.99765f * b0 + white * 0.0990460f;
        b1 = 0.96300f * b1 + white * 0.2965164f;
        b2 = 0.57000f * b2 + white * 1.0526913f;
        return (b0 + b1 + b2 + white * 0.1848f) * 0.22f;
    }
};

} // namespace mng::dsp::noise
