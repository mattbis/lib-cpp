/*
  ------------------------------------------------------------------------------
    dsp/filters_svf.h

    Zero-transcendental audio-rate Cytomic TPT SVF (mono & stereo),
    DC blocker, 1-pole LP/HP, and 1st-order Thiran fractional allpass.
    Ported from lib-cmajor (src-cmajor.library/dsp/filters_svf.cmajor).
  ------------------------------------------------------------------------------
*/

#pragma once

#include <algorithm>
#include <cmath>

namespace mng::dsp::filters
{

/** Local Pade [5/4] tan(x) for standalone self-containment (error < 0.002% up to 0.43*fs). */
inline float svfFastTan (float rad) noexcept
{
    const float x  = std::clamp (rad, 0.0f, 1.38f);
    const float x2 = x * x;
    const float x4 = x2 * x2;
    return x * (945.0f - 105.0f * x2 + x4) / (945.0f - 420.0f * x2 + 15.0f * x4);
}

struct SvfCoeffs
{
    float g  = 0.0f;
    float k  = 1.0f;
    float a1 = 0.0f;
    float a2 = 0.0f;
    float a3 = 0.0f;
};

/** Audio-rate safe Cytomic TPT SVF coefficients (zero tan() calls). */
inline SvfCoeffs calcSvfFast (float cutoffHz, float q, float invSampleRate) noexcept
{
    const float g  = svfFastTan (3.14159265f * std::clamp (cutoffHz * invSampleRate, 0.0001f, 0.43f));
    const float k  = 1.0f / std::max (0.5f, q);
    const float a1 = 1.0f / (1.0f + g * (g + k));
    const float a2 = g * a1;
    const float a3 = g * a2;
    return { g, k, a1, a2, a3 };
}

/** Control-rate exact Cytomic TPT SVF coefficients. */
inline SvfCoeffs calcSvfExact (double cutoffHz, double q, double sampleRate) noexcept
{
    const double fs = std::max (1000.0, sampleRate);
    const float  g  = static_cast<float> (std::tan (3.1415926535897932 * std::clamp (cutoffHz / fs, 0.0001, 0.45)));
    const float  k  = static_cast<float> (1.0 / std::max (0.5, q));
    const float  a1 = 1.0f / (1.0f + g * (g + k));
    const float  a2 = g * a1;
    const float  a3 = g * a2;
    return { g, k, a1, a2, a3 };
}

struct SvfMono
{
    float ic1eq = 0.0f;
    float ic2eq = 0.0f;

    void reset() noexcept
    {
        ic1eq = 0.0f;
        ic2eq = 0.0f;
    }

    float tickLP (float x, const SvfCoeffs& c) noexcept
    {
        const float v3 = x - ic2eq;
        const float v1 = c.a1 * ic1eq + c.a2 * v3;
        const float v2 = ic2eq + c.a2 * ic1eq + c.a3 * v3;
        ic1eq = 2.0f * v1 - ic1eq;
        ic2eq = 2.0f * v2 - ic2eq;
        return v2;
    }

    float tickBP (float x, const SvfCoeffs& c) noexcept
    {
        const float v3 = x - ic2eq;
        const float v1 = c.a1 * ic1eq + c.a2 * v3;
        const float v2 = ic2eq + c.a2 * ic1eq + c.a3 * v3;
        ic1eq = 2.0f * v1 - ic1eq;
        ic2eq = 2.0f * v2 - ic2eq;
        return v1;
    }

    float tickHP (float x, const SvfCoeffs& c) noexcept
    {
        const float v3 = x - ic2eq;
        const float v1 = c.a1 * ic1eq + c.a2 * v3;
        const float v2 = ic2eq + c.a2 * ic1eq + c.a3 * v3;
        ic1eq = 2.0f * v1 - ic1eq;
        ic2eq = 2.0f * v2 - ic2eq;
        return x - c.k * v1 - v2;
    }

    float tickNotch (float x, const SvfCoeffs& c) noexcept
    {
        const float v3 = x - ic2eq;
        const float v1 = c.a1 * ic1eq + c.a2 * v3;
        const float v2 = ic2eq + c.a2 * ic1eq + c.a3 * v3;
        ic1eq = 2.0f * v1 - ic1eq;
        ic2eq = 2.0f * v2 - ic2eq;
        return x - c.k * v1;
    }
};

struct SvfStereo
{
    SvfMono left;
    SvfMono right;

    void reset() noexcept
    {
        left.reset();
        right.reset();
    }

    void tickLP (float& l, float& r, const SvfCoeffs& c) noexcept
    {
        l = left.tickLP (l, c);
        r = right.tickLP (r, c);
    }

    void tickBP (float& l, float& r, const SvfCoeffs& c) noexcept
    {
        l = left.tickBP (l, c);
        r = right.tickBP (r, c);
    }

    void tickHP (float& l, float& r, const SvfCoeffs& c) noexcept
    {
        l = left.tickHP (l, c);
        r = right.tickHP (r, c);
    }

    void tickNotch (float& l, float& r, const SvfCoeffs& c) noexcept
    {
        l = left.tickNotch (l, c);
        r = right.tickNotch (r, c);
    }
};

/** 15 Hz AC-coupling DC blocker (double state prevents limit-cycle noise). */
struct DcBlockerMono
{
    double x1 = 0.0;
    double y1 = 0.0;
    double r  = 0.998;

    void prepare (double sampleRate, double cutoffHz = 15.0) noexcept
    {
        r  = std::clamp (1.0 - (6.283185307179586 * cutoffHz / std::max (1000.0, sampleRate)), 0.9, 0.9999);
        x1 = 0.0;
        y1 = 0.0;
    }

    void reset() noexcept
    {
        x1 = 0.0;
        y1 = 0.0;
    }

    float tick (float xIn) noexcept
    {
        const double x = static_cast<double> (xIn);
        const double y = x - x1 + r * y1;
        x1 = x;
        y1 = y;
        return static_cast<float> (y);
    }
};

struct DcBlockerStereo
{
    double x1L = 0.0, y1L = 0.0;
    double x1R = 0.0, y1R = 0.0;
    double r = 0.998;

    void prepare (double sampleRate, double cutoffHz = 15.0) noexcept
    {
        r = std::clamp (1.0 - (6.283185307179586 * cutoffHz / std::max (1000.0, sampleRate)), 0.9, 0.9999);
        reset();
    }

    void reset() noexcept
    {
        x1L = y1L = 0.0;
        x1R = y1R = 0.0;
    }

    void tick (float& l, float& rIn) noexcept
    {
        const double xl = static_cast<double> (l);
        const double yl = xl - x1L + r * y1L;
        x1L = xl;
        y1L = yl;
        l = static_cast<float> (yl);

        const double xr = static_cast<double> (rIn);
        const double yr = xr - x1R + r * y1R;
        x1R = xr;
        y1R = yr;
        rIn = static_cast<float> (yr);
    }
};

/** First-order Thiran allpass fractional delay (flat magnitude response). */
struct ThiranAllpass1
{
    double x1 = 0.0;
    double y1 = 0.0;
    double a  = 0.0;

    void reset() noexcept
    {
        x1 = 0.0;
        y1 = 0.0;
        a  = 0.0;
    }

    void setFraction (double fracDelay) noexcept
    {
        const double f = std::clamp (fracDelay, 0.05, 1.5);
        a = (1.0 - f) / (1.0 + f);
    }

    double tick (double x) noexcept
    {
        const double y = a * x + x1 - a * y1;
        x1 = x;
        y1 = y;
        return y;
    }
};

/** Simple one-pole lowpass / highpass filter. */
struct OnePoleMono
{
    float z     = 0.0f;
    float alpha = 1.0f;

    void reset (float v = 0.0f) noexcept { z = v; }

    void setCutoff (double hz, double sampleRate) noexcept
    {
        const double fs = std::max (1000.0, sampleRate);
        alpha = static_cast<float> (std::clamp (1.0 - std::exp (-6.283185307179586 * hz / fs), 0.0, 1.0));
    }

    float tickLP (float x) noexcept
    {
        z += (x - z) * alpha;
        return z;
    }

    float tickHP (float x) noexcept
    {
        z += (x - z) * alpha;
        return x - z;
    }
};

} // namespace mng::dsp::filters
