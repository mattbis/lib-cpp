/*
  ------------------------------------------------------------------------------
    dsp/dither.h

    Floating-point audio dithering and noise shaping (float / double).
    Includes RPDF, TPDF, High-Pass TPDF, and approximate Gaussian PDFs, plus
    1st/2nd-order and F-weighted (3rd/5th-order) error-feedback noise shaping.

    Allocation-free, zero-division per-sample tick, suitable for real-time
    audio threads (C++17).
  ------------------------------------------------------------------------------
*/

#pragma once

#include "noise_prng.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace mng::dsp::dither
{

/** Dither probability density function (in LSB units). */
enum class DitherPdf : uint8_t
{
    None,     ///< No dither (pure nearest-integer rounding)
    Rpdf,     ///< Rectangular PDF: uniform in [-0.5, +0.5] LSB
    Tpdf,     ///< Triangular PDF: sum of two uniforms in [-1.0, +1.0] LSB
    HpTpdf,   ///< High-pass TPDF: u[n] - u[n-1] in [-1.0, +1.0] LSB (+6 dB/oct)
    Gaussian  ///< Approximate Gaussian (4-uniform Irwin-Hall, sigma = 0.5 LSB)
};

/** Quantization error-feedback noise shaping filter. */
enum class NoiseShaping : uint8_t
{
    None,        ///< Flat quantization noise (no error feedback)
    FirstOrder,  ///< H(z) = 1 - z^-1
    SecondOrder, ///< H(z) = (1 - z^-1)^2
    FWeighted3,  ///< 3rd-order Lipshitz-Vanderkooy F-weighted (44.1/48 kHz)
    FWeighted5   ///< 5th-order Wannamaker F-weighted (44.1/48 kHz)
};

/**
  Single-channel floating-point dither and noise-shaping processor.
  Supports both `float` (32-bit) and `double` (64-bit) audio paths.
*/
template <typename Float = float>
struct Dither
{
    static_assert (std::is_floating_point_v<Float>,
                   "Dither<Float> requires a floating-point type");

    noise::Xorshift32 rng {};
    DitherPdf    pdf         = DitherPdf::Tpdf;
    NoiseShaping shaping     = NoiseShaping::None;
    int          bitDepth    = 16;
    Float        scale       = Float (32768);
    Float        invScale    = Float (1) / Float (32768);
    Float        minQuant    = Float (-32768);
    Float        maxQuant    = Float (32767);
    bool         clampOutput = true;

    Float prevU = Float (0);
    std::array<Float, 5> err {};
    std::size_t errIdx = 0;

    Dither() noexcept { setBitDepth (16); }

    explicit Dither (int bits,
                     DitherPdf ditherPdf      = DitherPdf::Tpdf,
                     NoiseShaping noiseShape  = NoiseShaping::None,
                     uint32_t initialSeed     = 0x2468ace1u) noexcept
        : pdf (ditherPdf), shaping (noiseShape)
    {
        rng.seed (initialSeed);
        setBitDepth (bits);
    }

    /** Seed the internal PRNG (use distinct seeds for stereo/multi-channel). */
    void seed (uint32_t s) noexcept { rng.seed (s); }

    /** Reset filter and high-pass dither state without changing config or seed. */
    void reset() noexcept
    {
        prevU = Float (0);
        err.fill (Float (0));
        errIdx = 0;
    }

    /** Configure quantization for a target PCM bit depth in [1, 32].
        Scales [-1.0, +1.0] to [-2^(B-1), 2^(B-1) - 1] with 2's-complement clamp. */
    void setBitDepth (int bits) noexcept
    {
        bitDepth    = std::clamp (bits, 1, 32);
        scale       = std::ldexp (Float (1), bitDepth - 1);
        invScale    = Float (1) / scale;
        minQuant    = -scale;
        maxQuant    = scale - Float (1);
        clampOutput = true;
    }

    /** Configure quantization for an arbitrary positive LSB step size (no clamping). */
    void setStep (Float lsbStep) noexcept
    {
        const Float safeStep = (lsbStep > Float (0)) ? lsbStep : Float (1);
        invScale    = safeStep;
        scale       = Float (1) / safeStep;
        clampOutput = false;
    }

    void setPdf (DitherPdf newPdf) noexcept { pdf = newPdf; }
    void setShaping (NoiseShaping newShaping) noexcept { shaping = newShaping; }

    /** Generate one uniform sample in [-0.5, +0.5]. */
    Float nextUniformHalf() noexcept
    {
        const int32_t signedVal = static_cast<int32_t> (rng.nextU32());
        constexpr Float kInv2Pow32 = Float (1) / Float (4294967296.0);
        return static_cast<Float> (signedVal) * kInv2Pow32;
    }

    /** Generate one dither noise sample in LSB units according to the active PDF. */
    Float nextNoiseLsb() noexcept
    {
        switch (pdf)
        {
            case DitherPdf::None:
                return Float (0);

            case DitherPdf::Rpdf:
                return nextUniformHalf();

            case DitherPdf::Tpdf:
                return nextUniformHalf() + nextUniformHalf();

            case DitherPdf::HpTpdf:
            {
                const Float u = nextUniformHalf();
                const Float d = u - prevU;
                prevU = u;
                return d;
            }

            case DitherPdf::Gaussian:
            {
                // Sum of 4 uniforms in [-0.5, +0.5] has variance 4 * (1/12) = 1/3.
                // Scaling by sqrt(3)/2 yields sigma = 0.5 LSB.
                constexpr Float kGain = Float (0.86602540378443864676);
                const Float sum = nextUniformHalf() + nextUniformHalf()
                                + nextUniformHalf() + nextUniformHalf();
                return sum * kGain;
            }
        }
        return Float (0);
    }

    /** Process one sample: apply noise shaping, add dither, quantize, and rescale. */
    Float tick (Float input) noexcept
    {
        const Float s = input * scale;
        const Float fb = computeFeedback();
        const Float v = s - fb;
        const Float d = nextNoiseLsb();
        const Float qRaw = std::nearbyint (v + d);
        const Float e = qRaw - (v + d);

        pushError (e);

        const Float qOut = clampOutput ? std::clamp (qRaw, minQuant, maxQuant) : qRaw;
        return qOut * invScale;
    }

    /** Add sub-LSB floating-point dither without quantization (e.g. anti-denormal). */
    Float tickSubLsb (Float input, Float amplitude) noexcept
    {
        return input + nextNoiseLsb() * amplitude;
    }

    /** Process a buffer in-place. */
    void process (Float* buffer, std::size_t numSamples) noexcept
    {
        for (std::size_t i = 0; i < numSamples; ++i)
            buffer[i] = tick (buffer[i]);
    }

    /** Process from input buffer to output buffer. */
    void process (const Float* input, Float* output, std::size_t numSamples) noexcept
    {
        for (std::size_t i = 0; i < numSamples; ++i)
            output[i] = tick (input[i]);
    }

private:
    Float tap (std::size_t delay) const noexcept
    {
        // errIdx points to the most recently written error (delay == 0 -> e[n-1])
        const std::size_t idx = (errIdx + 5 - (delay % 5)) % 5;
        return err[idx];
    }

    void pushError (Float e) noexcept
    {
        errIdx = (errIdx + 1) % 5;
        err[errIdx] = e;
    }

    Float computeFeedback() const noexcept
    {
        switch (shaping)
        {
            case NoiseShaping::None:
                return Float (0);

            case NoiseShaping::FirstOrder:
                return tap (0);

            case NoiseShaping::SecondOrder:
                return Float (2) * tap (0) - tap (1);

            case NoiseShaping::FWeighted3:
                return Float (1.623) * tap (0)
                     - Float (0.982) * tap (1)
                     + Float (0.109) * tap (2);

            case NoiseShaping::FWeighted5:
                return Float (2.033)  * tap (0)
                     - Float (2.165)  * tap (1)
                     + Float (1.959)  * tap (2)
                     - Float (1.590)  * tap (3)
                     + Float (0.6149) * tap (4);
        }
        return Float (0);
    }
};

/**
  Stereo floating-point dither processor with decorrelated L/R PRNG seeds.
*/
template <typename Float = float>
struct StereoDither
{
    Dither<Float> left;
    Dither<Float> right;

    StereoDither() noexcept
    {
        left.seed (0x2468ace1u);
        right.seed (0x9e3779b9u);
    }

    explicit StereoDither (int bits,
                           DitherPdf ditherPdf     = DitherPdf::Tpdf,
                           NoiseShaping noiseShape = NoiseShaping::None,
                           uint32_t leftSeed       = 0x2468ace1u,
                           uint32_t rightSeed      = 0x9e3779b9u) noexcept
        : left (bits, ditherPdf, noiseShape, leftSeed),
          right (bits, ditherPdf, noiseShape, rightSeed)
    {}

    void seed (uint32_t leftSeed, uint32_t rightSeed) noexcept
    {
        left.seed (leftSeed);
        right.seed (rightSeed);
    }

    void reset() noexcept
    {
        left.reset();
        right.reset();
    }

    void setBitDepth (int bits) noexcept
    {
        left.setBitDepth (bits);
        right.setBitDepth (bits);
    }

    void setStep (Float lsbStep) noexcept
    {
        left.setStep (lsbStep);
        right.setStep (lsbStep);
    }

    void setPdf (DitherPdf newPdf) noexcept
    {
        left.setPdf (newPdf);
        right.setPdf (newPdf);
    }

    void setShaping (NoiseShaping newShaping) noexcept
    {
        left.setShaping (newShaping);
        right.setShaping (newShaping);
    }

    void tick (Float& l, Float& r) noexcept
    {
        l = left.tick (l);
        r = right.tick (r);
    }

    void process (Float* leftBuf, Float* rightBuf, std::size_t numSamples) noexcept
    {
        left.process (leftBuf, numSamples);
        right.process (rightBuf, numSamples);
    }

    void process (const Float* inL, const Float* inR,
                  Float* outL, Float* outR,
                  std::size_t numSamples) noexcept
    {
        left.process (inL, outL, numSamples);
        right.process (inR, outR, numSamples);
    }
};

} // namespace mng::dsp::dither
