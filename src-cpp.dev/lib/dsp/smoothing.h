/*
  ------------------------------------------------------------------------------
    dsp/smoothing.h

    Sample-rate independent exponential smoothers & asymmetric slew limiters.
    Ported from lib-cmajor (src-cmajor.library/dsp/smoothing.cmajor).
  ------------------------------------------------------------------------------
*/

#pragma once

#include <algorithm>
#include <cmath>

namespace mng::dsp::smooth
{

/** Compute exact one-pole coefficient at control-rate. */
inline float calcAlpha (double timeSeconds, double sampleRate) noexcept
{
    const double fs = std::max (1000.0, sampleRate);
    const double t  = std::max (0.0001, timeSeconds);
    return static_cast<float> (std::clamp (1.0 - std::exp (-1.0 / (t * fs)), 0.00001, 1.0));
}

struct ExpSmoother
{
    float current = 0.0f;
    float target  = 0.0f;
    float alpha   = 1.0f;

    void prepare (double timeSeconds, double sampleRate, float initialValue = 0.0f) noexcept
    {
        alpha   = calcAlpha (timeSeconds, sampleRate);
        current = initialValue;
        target  = initialValue;
    }

    void setTarget (float v) noexcept { target = v; }

    void snap (float v) noexcept
    {
        current = v;
        target  = v;
    }

    float tick() noexcept
    {
        current += (target - current) * alpha;
        return current;
    }
};

struct ExpSmootherStereo
{
    float currentL = 0.0f, currentR = 0.0f;
    float targetL  = 0.0f, targetR  = 0.0f;
    float alpha    = 1.0f;

    void prepare (double timeSeconds, double sampleRate,
                  float initialL = 0.0f, float initialR = 0.0f) noexcept
    {
        alpha    = calcAlpha (timeSeconds, sampleRate);
        currentL = initialL;
        currentR = initialR;
        targetL  = initialL;
        targetR  = initialR;
    }

    void setTarget (float l, float r) noexcept
    {
        targetL = l;
        targetR = r;
    }

    void snap (float l, float r) noexcept
    {
        currentL = targetL = l;
        currentR = targetR = r;
    }

    void tick (float& outL, float& outR) noexcept
    {
        currentL += (targetL - currentL) * alpha;
        currentR += (targetR - currentR) * alpha;
        outL = currentL;
        outR = currentR;
    }
};

/** Asymmetric attack / release envelope follower (zero transcendentals in tick). */
struct SlewLimiter
{
    float state        = 0.0f;
    float attackAlpha  = 1.0f;
    float releaseAlpha = 1.0f;

    void prepare (double attackSec, double releaseSec, double sampleRate) noexcept
    {
        state        = 0.0f;
        attackAlpha  = calcAlpha (attackSec, sampleRate);
        releaseAlpha = calcAlpha (releaseSec, sampleRate);
    }

    void reset (float v = 0.0f) noexcept { state = v; }

    float tick (float x) noexcept
    {
        const float a = (x > state) ? attackAlpha : releaseAlpha;
        state += (x - state) * a;
        return state;
    }
};

} // namespace mng::dsp::smooth
