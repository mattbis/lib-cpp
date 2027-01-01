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
#include <cstring>
#include <type_traits>

namespace mng::dsp::dither
{

/** Dither probability density function (in LSB units). */
enum class DitherPdf : uint8_t
{
    None,       ///< No dither (pure nearest-integer rounding)
    Rpdf,       ///< Rectangular PDF: uniform in [-0.5, +0.5] LSB
    Tpdf,       ///< Triangular PDF: sum of two uniforms in [-1.0, +1.0] LSB
    HpTpdf,     ///< High-pass TPDF: u[n] - u[n-1] in [-1.0, +1.0] LSB (+6 dB/oct)
    Gaussian,   ///< Approximate Gaussian (4-uniform Irwin-Hall, sigma = 0.5 LSB)
    Hp2Tpdf,    ///< 2nd-order high-pass dither: 0.5*(u[n] - 2u[n-1] + u[n-2]) (+12 dB/oct)
    Pink,       ///< 1/f Pink noise dither (-3 dB/oct, warm analog character)
    GoldenWeyl, ///< Quasi-random R2 Weyl sequence (golden + plastic constants, TPDF)
    Velvet,     ///< Sparse velvet-noise impulses (+/-1.0 LSB at ~15% density)
    Chaotic,    ///< Logistic-map chaotic dither (arcsine PDF, edge-biased texture)
    Lfsr15      ///< Vintage 15-bit Galois LFSR hardware-style dither
};

/** Quantization error-feedback noise shaping filter. */
enum class NoiseShaping : uint8_t
{
    None,        ///< Flat quantization noise (no error feedback)
    FirstOrder,  ///< H(z) = 1 - z^-1 (+6 dB/oct high-pass)
    SecondOrder, ///< H(z) = (1 - z^-1)^2 (+12 dB/oct high-pass)
    FWeighted3,  ///< 3rd-order Lipshitz-Vanderkooy F-weighted (44.1/48 kHz)
    FWeighted5,  ///< 5th-order Wannamaker F-weighted (44.1/48 kHz)
    SubNyquist,  ///< H(z) = 1 + z^-1 (dark low-pass shaping, pushes noise to DC)
    FsOver4Notch ///< H(z) = 1 + z^-2 (notches quantization noise at Fs/4)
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

    Float prevU  = Float (0);
    Float prevU2 = Float (0);
    noise::PinkNoiseFilter pinkFilter {};
    double   weylA         = 0.3141592653589793;
    double   weylB         = 0.2718281828459045;
    double   logisticState = 0.3719283719283719;
    uint16_t lfsrState     = 0x5A3Cu;

    std::array<Float, 5> err {};
    std::size_t errIdx = 0;

    Dither() noexcept { setBitDepth (16); }

    explicit Dither (int bits,
                     DitherPdf ditherPdf      = DitherPdf::Tpdf,
                     NoiseShaping noiseShape  = NoiseShaping::None,
                     uint32_t initialSeed     = 0x2468ace1u) noexcept
        : pdf (ditherPdf), shaping (noiseShape)
    {
        seed (initialSeed);
        setBitDepth (bits);
    }

    /** Seed the internal PRNG and exotic generators (use distinct seeds for stereo). */
    void seed (uint32_t s) noexcept
    {
        rng.seed (s);
        const uint32_t nz = (s == 0u) ? 0x2468ace1u : s;
        weylA         = static_cast<double> (nz & 0xFFFFu) / 65536.0;
        weylB         = static_cast<double> ((nz >> 16) & 0xFFFFu) / 65536.0;
        // Map seed into (0.05, 0.95) avoiding fixed points 0.25, 0.5, 0.75
        logisticState = 0.05 + 0.90 * (static_cast<double> (nz % 997u) / 997.0);
        if (std::abs (logisticState - 0.5) < 0.01 || std::abs (logisticState - 0.25) < 0.01 || std::abs (logisticState - 0.75) < 0.01)
            logisticState = 0.3719283719283719;
        lfsrState     = static_cast<uint16_t> ((nz & 0x7FFEu) | 1u);
    }

    /** Reset filter and high-pass dither state without changing config or seed. */
    void reset() noexcept
    {
        prevU  = Float (0);
        prevU2 = Float (0);
        pinkFilter.reset();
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

            case DitherPdf::Hp2Tpdf:
            {
                const Float u = nextUniformHalf();
                const Float d = Float (0.5) * (u - Float (2) * prevU + prevU2);
                prevU2 = prevU;
                prevU  = u;
                return d;
            }

            case DitherPdf::Pink:
            {
                const float white = static_cast<float> (nextUniformHalf()) * 2.0f;
                return static_cast<Float> (pinkFilter.tick (white));
            }

            case DitherPdf::GoldenWeyl:
            {
                // R2 low-discrepancy sequence: golden ratio + plastic constant
                constexpr double kPhi1 = 0.6180339887498949;
                constexpr double kPhi2 = 0.7548776662466927;
                weylA += kPhi1;
                if (weylA >= 1.0) weylA -= 1.0;
                weylB += kPhi2;
                if (weylB >= 1.0) weylB -= 1.0;
                return static_cast<Float> ((weylA - 0.5) + (weylB - 0.5));
            }

            case DitherPdf::Velvet:
            {
                // Sparse +/-1.0 LSB impulses at ~15% density
                const uint32_t r = rng.nextU32();
                if ((r & 0xFFu) < 38u)
                    return (r & 0x100u) ? Float (1) : Float (-1);
                return Float (0);
            }

            case DitherPdf::Chaotic:
            {
                // Logistic map x_{n+1} = 4 * x_n * (1 - x_n) -> arcsine PDF in [-0.5, +0.5]
                logisticState = 4.0 * logisticState * (1.0 - logisticState);
                return static_cast<Float> (logisticState - 0.5);
            }

            case DitherPdf::Lfsr15:
            {
                // 15-bit Galois LFSR (x^15 + x^14 + 1)
                const uint16_t lsb = lfsrState & 1u;
                lfsrState >>= 1;
                if (lsb) lfsrState ^= 0x6000u;
                const int32_t centered = static_cast<int32_t> (lfsrState) - 16384;
                return static_cast<Float> (centered) * (Float (1) / Float (32768));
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

            case NoiseShaping::SubNyquist:
                return -tap (0);

            case NoiseShaping::FsOver4Notch:
                return -tap (1);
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

// =============================================================================
// Fast IEEE-754 Floating-Point Mantissa Dithers (no frexp / pow)
// =============================================================================

namespace detail
{

inline double uniformHalfDouble (noise::Xorshift32& rng) noexcept
{
    const int32_t s = static_cast<int32_t> (rng.nextU32());
    return static_cast<double> (s) * (1.0 / 4294967296.0);
}

/** Fast 1-ULP of IEEE-754 float (2^-23 * 2^exp) for a double input,
    computed via bit manipulation with zero frexp()/pow() calls. */
inline double float32Ulp (double x) noexcept
{
    uint64_t bits = 0;
    std::memcpy (&bits, &x, sizeof (bits));
    const uint64_t expBits = bits & 0x7FF0000000000000ULL;

    if (expBits == 0x7FF0000000000000ULL)
        return 0.0; // Inf or NaN

    // Normal float32 range starts at unbiased exp -126 (biased 1023 - 126 = 897)
    constexpr uint64_t kMinNormalFloat32Exp = 897ULL << 52;
    if (expBits < kMinNormalFloat32Exp)
        return 1.401298464324817e-45; // FLT_TRUE_MIN (2^-149)

    const uint64_t ulpBits = expBits - (23ULL << 52);
    double ulp = 0.0;
    std::memcpy (&ulp, &ulpBits, sizeof (ulp));
    return ulp;
}

/** Fast 1-ULP of IEEE-754 double (2^-52 * 2^exp),
    computed via bit manipulation with zero frexp()/pow() calls. */
inline double float64Ulp (double x) noexcept
{
    uint64_t bits = 0;
    std::memcpy (&bits, &x, sizeof (bits));
    const uint64_t expBits = bits & 0x7FF0000000000000ULL;

    if (expBits == 0x7FF0000000000000ULL)
        return 0.0; // Inf or NaN

    constexpr uint64_t kMinExpForShift = 53ULL << 52;
    if (expBits < kMinExpForShift)
        return 4.9406564584124654e-324; // DBL_TRUE_MIN (2^-1074)

    const uint64_t ulpBits = expBits - (52ULL << 52);
    double ulp = 0.0;
    std::memcpy (&ulp, &ulpBits, sizeof (ulp));
    return ulp;
}

} // namespace detail

/** Replace near-zero / denormal values with tiny positive PRNG noise (Airwindows-style). */
inline double antiDenormal (double x, noise::Xorshift32& rng) noexcept
{
    if (std::abs (x) < 1.18e-23)
        return static_cast<double> (rng.nextU32()) * 1.18e-17 * (1.0 / 4294967296.0);
    return x;
}

inline float antiDenormal (float x, noise::Xorshift32& rng) noexcept
{
    if (std::abs (x) < 1.18e-23f)
        return static_cast<float> (rng.nextU32()) * 1.18e-17f * (1.0f / 4294967296.0f);
    return x;
}

/** Dither a 64-bit double down to 32-bit IEEE-754 float at the 24-bit mantissa LSB.
    Uses exponent bit-extraction (no frexpf/pow). */
inline float ditherToFloat32Rpdf (double x, noise::Xorshift32& rng) noexcept
{
    const double ulp = detail::float32Ulp (x);
    return static_cast<float> (x + ulp * detail::uniformHalfDouble (rng));
}

inline float ditherToFloat32Tpdf (double x, noise::Xorshift32& rng) noexcept
{
    const double ulp = detail::float32Ulp (x);
    const double n   = detail::uniformHalfDouble (rng) + detail::uniformHalfDouble (rng);
    return static_cast<float> (x + ulp * n);
}

/** Dither a 64-bit double at its 53-bit mantissa LSB.
    Uses exponent bit-extraction (no frexp/pow). */
inline double ditherFloat64Rpdf (double x, noise::Xorshift32& rng) noexcept
{
    const double ulp = detail::float64Ulp (x);
    return x + ulp * detail::uniformHalfDouble (rng);
}

inline double ditherFloat64Tpdf (double x, noise::Xorshift32& rng) noexcept
{
    const double ulp = detail::float64Ulp (x);
    const double n   = detail::uniformHalfDouble (rng) + detail::uniformHalfDouble (rng);
    return x + ulp * n;
}

/** Stereo IEEE-754 floating-point mantissa dither (32-bit or 64-bit output). */
struct StereoFloatDither
{
    noise::Xorshift32 rngL {};
    noise::Xorshift32 rngR {};
    bool useTpdf = false;

    explicit StereoFloatDither (bool tpdf      = false,
                                uint32_t seedL = 0x2468ace1u,
                                uint32_t seedR = 0x9e3779b9u) noexcept
        : useTpdf (tpdf)
    {
        rngL.seed (seedL);
        rngR.seed (seedR);
    }

    void seed (uint32_t seedL, uint32_t seedR) noexcept
    {
        rngL.seed (seedL);
        rngR.seed (seedR);
    }

    void tickToFloat32 (double inL, double inR, float& outL, float& outR) noexcept
    {
        if (useTpdf)
        {
            outL = ditherToFloat32Tpdf (inL, rngL);
            outR = ditherToFloat32Tpdf (inR, rngR);
        }
        else
        {
            outL = ditherToFloat32Rpdf (inL, rngL);
            outR = ditherToFloat32Rpdf (inR, rngR);
        }
    }

    void tickFloat64 (double& l, double& r) noexcept
    {
        if (useTpdf)
        {
            l = ditherFloat64Tpdf (l, rngL);
            r = ditherFloat64Tpdf (r, rngR);
        }
        else
        {
            l = ditherFloat64Rpdf (l, rngL);
            r = ditherFloat64Rpdf (r, rngR);
        }
    }
};

} // namespace mng::dsp::dither
