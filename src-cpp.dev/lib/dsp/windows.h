/*
  ------------------------------------------------------------------------------
    dsp/windows.h

    Spectral analysis / STFT window functions (Hann, Hamming, Blackman,
    Blackman-Harris 4-term) and buffer application helpers.
  ------------------------------------------------------------------------------
*/

#pragma once

#include <cstddef>
#include <cmath>

namespace mng::dsp::windows
{

inline constexpr double kTwoPi = 6.28318530717958647692;

/** Symmetric or periodic Hann window at index i of N. */
inline float hann (std::size_t i, std::size_t n, bool periodic = true) noexcept
{
    const double denom = static_cast<double> (periodic ? n : (n > 1 ? n - 1 : 1));
    return static_cast<float> (0.5 * (1.0 - std::cos (kTwoPi * static_cast<double> (i) / denom)));
}

/** Hamming window at index i of N. */
inline float hamming (std::size_t i, std::size_t n, bool periodic = true) noexcept
{
    const double denom = static_cast<double> (periodic ? n : (n > 1 ? n - 1 : 1));
    return static_cast<float> (0.54 - 0.46 * std::cos (kTwoPi * static_cast<double> (i) / denom));
}

/** 3-term Blackman window at index i of N. */
inline float blackman (std::size_t i, std::size_t n, bool periodic = true) noexcept
{
    const double denom = static_cast<double> (periodic ? n : (n > 1 ? n - 1 : 1));
    const double p     = kTwoPi * static_cast<double> (i) / denom;
    return static_cast<float> (0.42 - 0.5 * std::cos (p) + 0.08 * std::cos (2.0 * p));
}

/** 4-term Blackman-Harris window (~ -92 dB sidelobe) at index i of N. */
inline float blackmanHarris (std::size_t i, std::size_t n, bool periodic = true) noexcept
{
    const double denom = static_cast<double> (periodic ? n : (n > 1 ? n - 1 : 1));
    const double p     = kTwoPi * static_cast<double> (i) / denom;
    return static_cast<float> (0.35875
                             - 0.48829 * std::cos (p)
                             + 0.14128 * std::cos (2.0 * p)
                             - 0.01168 * std::cos (3.0 * p));
}

template <typename Buffer, typename WindowFn>
inline void fillWindow (Buffer& dst, std::size_t n, WindowFn&& fn, bool periodic = true) noexcept
{
    for (std::size_t i = 0; i < n; ++i)
        dst[i] = fn (i, n, periodic);
}

template <typename SignalBuffer, typename WindowBuffer>
inline void applyWindow (SignalBuffer& sig, const WindowBuffer& win, std::size_t n) noexcept
{
    for (std::size_t i = 0; i < n; ++i)
        sig[i] *= win[i];
}

} // namespace mng::dsp::windows
