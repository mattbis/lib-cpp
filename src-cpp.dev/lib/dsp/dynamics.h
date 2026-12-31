/*
  ------------------------------------------------------------------------------
    dsp/dynamics.h

    Peak & RMS envelope followers, soft-knee dB gain computer, and mono/stereo
    feed-forward compressor primitives.
  ------------------------------------------------------------------------------
*/

#pragma once

#include <algorithm>
#include <cmath>

namespace mng::dsp::dynamics
{

inline float linToDb (float lin) noexcept
{
    return 20.0f * std::log10 (std::max (1.0e-7f, lin));
}

inline float dbToLin (float db) noexcept
{
    return std::pow (10.0f, db * 0.05f);
}

/** Asymmetric peak envelope follower (branchless coefficients, zero transcendentals in tick). */
struct PeakFollower
{
    float env          = 0.0f;
    float attackCoeff  = 0.0f;
    float releaseCoeff = 0.0f;

    void prepare (double attackSec, double releaseSec, double sampleRate) noexcept
    {
        const double fs = std::max (1000.0, sampleRate);
        attackCoeff  = static_cast<float> (std::exp (-1.0 / (std::max (0.0001, attackSec) * fs)));
        releaseCoeff = static_cast<float> (std::exp (-1.0 / (std::max (0.0001, releaseSec) * fs)));
        env = 0.0f;
    }

    void reset() noexcept { env = 0.0f; }

    float tick (float x) noexcept
    {
        const float ax = std::fabs (x);
        const float c  = (ax > env) ? attackCoeff : releaseCoeff;
        env = ax + (env - ax) * c;
        return env;
    }
};

/** 1-pole exponential RMS detector (returns linear RMS). */
struct RmsFollower
{
    float meanSq = 0.0f;
    float alpha  = 0.01f;

    void prepare (double windowSec, double sampleRate) noexcept
    {
        const double fs = std::max (1000.0, sampleRate);
        const double t  = std::max (0.0005, windowSec);
        alpha  = static_cast<float> (std::clamp (1.0 - std::exp (-1.0 / (t * fs)), 0.00001, 1.0));
        meanSq = 0.0f;
    }

    void reset() noexcept { meanSq = 0.0f; }

    float tick (float x) noexcept
    {
        meanSq += (x * x - meanSq) * alpha;
        return std::sqrt (std::max (0.0f, meanSq));
    }
};

/** Soft-knee downward compressor gain computer (returns gain reduction in dB <= 0). */
inline float computeGainReductionDb (float inputDb, float thresholdDb,
                                     float ratio, float kneeDb = 0.0f) noexcept
{
    const float r     = std::max (1.0f, ratio);
    const float slope = 1.0f - 1.0f / r;
    const float over  = inputDb - thresholdDb;

    if (kneeDb <= 1.0e-4f)
        return (over > 0.0f) ? (-over * slope) : 0.0f;

    const float halfKnee = 0.5f * kneeDb;
    if (over <= -halfKnee)
        return 0.0f;
    if (over >= halfKnee)
        return -over * slope;

    const float x = over + halfKnee;
    return -slope * (x * x) / (2.0f * kneeDb);
}

/** Stereo-linked feed-forward compressor with soft knee & makeup gain. */
struct CompressorStereo
{
    PeakFollower detector;
    float thresholdDb = -18.0f;
    float ratio       = 4.0f;
    float kneeDb      = 3.0f;
    float makeupLin   = 1.0f;
    float lastGrDb    = 0.0f;

    void prepare (double sampleRate, double attackSec = 0.005, double releaseSec = 0.120) noexcept
    {
        detector.prepare (attackSec, releaseSec, sampleRate);
        lastGrDb = 0.0f;
    }

    void reset() noexcept
    {
        detector.reset();
        lastGrDb = 0.0f;
    }

    void setParams (float threshDb, float compRatio, float kneeWidthDb,
                    float makeupDb = 0.0f) noexcept
    {
        thresholdDb = threshDb;
        ratio       = std::max (1.0f, compRatio);
        kneeDb      = std::max (0.0f, kneeWidthDb);
        makeupLin   = dbToLin (makeupDb);
    }

    void process (float& l, float& r) noexcept
    {
        const float peak   = std::max (std::fabs (l), std::fabs (r));
        const float envLin = detector.tick (peak);
        const float envDb  = linToDb (envLin);
        const float grDb   = computeGainReductionDb (envDb, thresholdDb, ratio, kneeDb);
        lastGrDb           = grDb;
        const float gain   = dbToLin (grDb) * makeupLin;
        l *= gain;
        r *= gain;
    }
};

} // namespace mng::dsp::dynamics
