/*
  ------------------------------------------------------------------------------
    dsp/oscillators.h

    Anti-aliased PolyBLEP oscillators, damped complex-phasor modal resonators,
    and double-precision phase accumulators.
    Ported from lib-cmajor (src-cmajor.library/dsp/oscillators.cmajor).
  ------------------------------------------------------------------------------
*/

#pragma once

#include <algorithm>
#include <cmath>

namespace mng::dsp::osc
{

/** 2-sample PolyBLEP residual (t in [0, 1), dt = freq / sampleRate). */
inline float polyBlep (float t, float dt) noexcept
{
    if (t < dt)
    {
        const float x = t / dt;
        return x + x - x * x - 1.0f;
    }
    if (t > 1.0f - dt)
    {
        const float x = (t - 1.0f) / dt;
        return x * x + x + x + 1.0f;
    }
    return 0.0f;
}

inline double polyBlep64 (double t, double dt) noexcept
{
    if (t < dt)
    {
        const double x = t / dt;
        return x + x - x * x - 1.0;
    }
    if (t > 1.0 - dt)
    {
        const double x = (t - 1.0) / dt;
        return x * x + x + x + 1.0;
    }
    return 0.0;
}

/** Band-limited sawtooth in [-1, 1]. */
inline float polyBlepSaw (float ph, float dt) noexcept
{
    return (2.0f * ph - 1.0f) - polyBlep (ph, dt);
}

/** Band-limited variable pulse wave in [-1, 1], pw in [0.05, 0.95]. */
inline float polyBlepPulse (float ph, float dt, float pw) noexcept
{
    const float raw = (ph < pw) ? 1.0f : -1.0f;
    float p2 = ph - pw;
    if (p2 < 0.0f) p2 += 1.0f;
    return raw + polyBlep (ph, dt) - polyBlep (p2, dt);
}

/** Damped complex-phasor modal resonator (exact exponential decay, 4 muls + 2 adds/sample). */
struct ModalResonator
{
    double x         = 0.0;
    double y         = 0.0;
    double rotationX = 1.0;
    double rotationY = 0.0;
    float  radiation = 1.0f;

    void reset() noexcept
    {
        x = 0.0;
        y = 0.0;
    }

    void tune (double hz, double decaySeconds, double samplePeriod) noexcept
    {
        const double cycles = hz * samplePeriod;
        const double angle  = 6.283185307179586 * cycles;
        const double radius = std::exp (-samplePeriod / std::max (0.0005, decaySeconds));
        rotationX = radius * std::cos (angle);
        rotationY = radius * std::sin (angle);
        radiation = static_cast<float> (std::clamp ((0.48 - cycles) / 0.06, 0.0, 1.0));
    }

    void excite (double impulse) noexcept
    {
        x += impulse;
    }

    float tick() noexcept
    {
        const double nx = x * rotationX - y * rotationY;
        const double ny = x * rotationY + y * rotationX;
        x = nx;
        y = ny;
        return static_cast<float> (ny) * radiation;
    }

    bool isActive (double threshold = 1.0e-7) const noexcept
    {
        return (x * x + y * y) > (threshold * threshold);
    }
};

/** Double-precision phase accumulator (prevents float32 pitch drift). */
struct PhaseAccum64
{
    double phase = 0.0;

    void reset (double startPhase = 0.0) noexcept { phase = startPhase; }

    double step (double increment) noexcept
    {
        const double cur = phase;
        phase += increment;
        if (phase >= 1.0) phase -= std::floor (phase);
        return cur;
    }
};

} // namespace mng::dsp::osc
