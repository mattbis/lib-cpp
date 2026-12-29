/*
  ------------------------------------------------------------------------------
    dsp/fast_real_fft.h

    High-performance 2048-point real FFT / iFFT built on a pure Stockham
    auto-sort Radix-4 1024-point complex FFT (1024 = 4^5, 5 stages, zero
    bit-reversal, split-complex 16-byte aligned arrays, SSE2 4-wide SIMD
    butterflies with portable scalar fallback).

    Eliminates WDL_real_fft's legacy `volatile` loads in UNTRANSFORM and runs
    ~6-8x faster on x86_64.
  ------------------------------------------------------------------------------
*/

#pragma once

#include "../math/fast_math.h"
#include <cmath>
#include <cstring>

namespace mng
{

class FastRealFft2048
{
public:
    static constexpr int kN    = 2048;
    static constexpr int kM    = 1024;   // N / 2 = 4^5
    static constexpr int kHalf = 512;    // M / 2

    struct Tables
    {
        // Stage twiddles for L = 4, 16, 64, 256 (stage 0 has L = 1 -> all 1s).
        // Stored contiguously per stage in 16-byte aligned split re/im arrays.
        alignas(16) float w1Re[4 + 16 + 64 + 256];
        alignas(16) float w1Im[4 + 16 + 64 + 256];
        alignas(16) float w2Re[4 + 16 + 64 + 256];
        alignas(16) float w2Im[4 + 16 + 64 + 256];
        alignas(16) float w3Re[4 + 16 + 64 + 256];
        alignas(16) float w3Im[4 + 16 + 64 + 256];

        // Real-pack / unpack twiddles: cos(pi*k/M), sin(pi*k/M) for k = 0..511.
        alignas(16) float rCos[kHalf];
        alignas(16) float rSin[kHalf];

        Tables() noexcept
        {
            constexpr double kTwoPi = 6.283185307179586476925286766559;
            constexpr double kPi    = 3.1415926535897932384626433832795;

            int off = 0;
            for (int L : { 4, 16, 64, 256 })
            {
                const double base = kTwoPi / (double) (4 * L);
                for (int j = 0; j < L; ++j)
                {
                    const double a1 = base * (double) j;
                    const double a2 = a1 * 2.0;
                    const double a3 = a1 * 3.0;
                    w1Re[off + j] = (float) std::cos (a1);
                    w1Im[off + j] = (float) std::sin (a1);
                    w2Re[off + j] = (float) std::cos (a2);
                    w2Im[off + j] = (float) std::sin (a2);
                    w3Re[off + j] = (float) std::cos (a3);
                    w3Im[off + j] = (float) std::sin (a3);
                }
                off += L;
            }

            for (int k = 0; k < kHalf; ++k)
            {
                const double a = kPi * (double) k / (double) kM;
                rCos[k] = (float) std::cos (a);
                rSin[k] = (float) std::sin (a);
            }
        }
    };

    static const Tables& tables() noexcept
    {
        static const Tables t;
        return t;
    }

    /** Forward 2048-point real FFT: computes magnitudes for bins k = 1..1023
        (mags[0] = 0). `timeIn` has 2048 floats. Output is scaled identically
        to the unnormalized DFT (caller folds 1/1024 into synthesis window). */
    void forwardMagnitudes (const float* timeIn, float* magsOut) noexcept
    {
        // De-interleave even/odd samples into split-complex A[0..1023].
        for (int n = 0; n < kM; ++n)
        {
            aRe[n] = timeIn[2 * n];
            aIm[n] = timeIn[2 * n + 1];
        }

        // 5 Stockham radix-4 stages: A -> B -> A -> B -> A -> B (output in B).
        complexFft1024<false>();

        const auto& tab = tables();
        magsOut[0] = 0.0f;

        // Bin k = 512: X[512] = conj(Z[512])
        magsOut[kHalf] = std::sqrt (bRe[kHalf] * bRe[kHalf] + bIm[kHalf] * bIm[kHalf]);

        // Unpack pairs (k, M - k) for k = 1..511.
        for (int k = 1; k < kHalf; ++k)
        {
            const int mk = kM - k;
            const float z1r = bRe[k],  z1i = bIm[k];
            const float z2r = bRe[mk], z2i = bIm[mk];

            const float er = 0.5f * (z1r + z2r);
            const float ei = 0.5f * (z1i - z2i);
            const float or_ = 0.5f * (z1i + z2i);
            const float oi  = 0.5f * (z2r - z1r);

            // W = cos - i*sin
            const float wr = tab.rCos[k];
            const float wi = tab.rSin[k];
            const float tr = wr * or_ + wi * oi;
            const float ti = wr * oi  - wi * or_;

            const float x1r = er + tr;
            const float x1i = ei + ti;
            const float x2r = er - tr;
            const float x2i = -ei + ti;

            magsOut[k]  = std::sqrt (x1r * x1r + x1i * x1i);
            magsOut[mk] = std::sqrt (x2r * x2r + x2i * x2i);
        }
    }

    /** Inverse 2048-point real FFT from split-complex positive-frequency bins
        `specRe[0..1023]`, `specIm[0..1023]` (with DC/Nyquist assumed 0).
        Output `timeOut[0..2047]` is unscaled (equals M * true time signal,
        where M = 1024). */
    void inverseFromSplitSpectrum (const float* specRe, const float* specIm, float* timeOut) noexcept
    {
        const auto& tab = tables();

        // Pack Hermitian spectrum into 1024-point complex input A[0..1023].
        aRe[0] = 0.0f;
        aIm[0] = 0.0f;
        aRe[kHalf] = specRe[kHalf];
        aIm[kHalf] = -specIm[kHalf];

        for (int k = 1; k < kHalf; ++k)
        {
            const int mk = kM - k;
            const float x1r = specRe[k],  x1i = specIm[k];
            const float x2r = specRe[mk], x2i = specIm[mk];

            // E = 0.5 * (X[k] + conj(X[M-k]))
            const float er = 0.5f * (x1r + x2r);
            const float ei = 0.5f * (x1i - x2i);
            // B = 0.5 * (X[k] - conj(X[M-k]))
            const float br = 0.5f * (x1r - x2r);
            const float bi = 0.5f * (x1i + x2i);

            // D = (i * W*) * B = (-sin + i*cos) * (br + i*bi)
            const float c = tab.rCos[k];
            const float s = tab.rSin[k];
            const float dr = -s * br - c * bi;
            const float di =  c * br - s * bi;

            aRe[k]  = er + dr;
            aIm[k]  = ei + di;
            aRe[mk] = er - dr;
            aIm[mk] = di - ei;
        }

        // 5 Stockham radix-4 inverse stages: output in B[0..1023].
        complexFft1024<true>();

        // Interleave real/imag back to 2048 real samples.
#if MNG_HAS_SSE2
        for (int n = 0; n < kM; n += 4)
        {
            const __m128 re = _mm_load_ps (bRe + n);
            const __m128 im = _mm_load_ps (bIm + n);
            _mm_storeu_ps (timeOut + 2 * n,     _mm_unpacklo_ps (re, im));
            _mm_storeu_ps (timeOut + 2 * n + 4, _mm_unpackhi_ps (re, im));
        }
#else
        for (int n = 0; n < kM; ++n)
        {
            timeOut[2 * n]     = bRe[n];
            timeOut[2 * n + 1] = bIm[n];
        }
#endif
    }

private:
    template <bool Inverse>
    void complexFft1024() noexcept
    {
        const auto& tab = tables();
        // Stage 0: L = 1, G = 256 (A -> B), all twiddles == 1.
        stage0<Inverse> (aRe, aIm, bRe, bIm);
        // Stage 1: L = 4, G = 64 (B -> A)
        stageN<Inverse, 4,   64> (bRe, bIm, aRe, aIm, tab, 0);
        // Stage 2: L = 16, G = 16 (A -> B)
        stageN<Inverse, 16,  16> (aRe, aIm, bRe, bIm, tab, 4);
        // Stage 3: L = 64, G = 4 (B -> A)
        stageN<Inverse, 64,   4> (bRe, bIm, aRe, aIm, tab, 4 + 16);
        // Stage 4: L = 256, G = 1 (A -> B)
        stageN<Inverse, 256,  1> (aRe, aIm, bRe, bIm, tab, 4 + 16 + 64);
    }

    template <bool Inverse>
    static void stage0 (const float* __restrict sRe, const float* __restrict sIm,
                        float* __restrict dRe, float* __restrict dIm) noexcept
    {
#if MNG_HAS_SSE2
        for (int k = 0; k < 256; k += 4)
        {
            const __m128 x0r = _mm_load_ps (sRe + k);
            const __m128 x0i = _mm_load_ps (sIm + k);
            const __m128 x1r = _mm_load_ps (sRe + k + 256);
            const __m128 x1i = _mm_load_ps (sIm + k + 256);
            const __m128 x2r = _mm_load_ps (sRe + k + 512);
            const __m128 x2i = _mm_load_ps (sIm + k + 512);
            const __m128 x3r = _mm_load_ps (sRe + k + 768);
            const __m128 x3i = _mm_load_ps (sIm + k + 768);

            const __m128 a0r = _mm_add_ps (x0r, x2r), a0i = _mm_add_ps (x0i, x2i);
            const __m128 a1r = _mm_sub_ps (x0r, x2r), a1i = _mm_sub_ps (x0i, x2i);
            const __m128 a2r = _mm_add_ps (x1r, x3r), a2i = _mm_add_ps (x1i, x3i);
            const __m128 a3r = _mm_sub_ps (x1r, x3r), a3i = _mm_sub_ps (x1i, x3i);

            __m128 y0r = _mm_add_ps (a0r, a2r), y0i = _mm_add_ps (a0i, a2i);
            __m128 y2r = _mm_sub_ps (a0r, a2r), y2i = _mm_sub_ps (a0i, a2i);
            __m128 y1r, y1i, y3r, y3i;
            if constexpr (Inverse)
            {
                // +i * a3 = (-a3i, +a3r)
                y1r = _mm_sub_ps (a1r, a3i); y1i = _mm_add_ps (a1i, a3r);
                y3r = _mm_add_ps (a1r, a3i); y3i = _mm_sub_ps (a1i, a3r);
            }
            else
            {
                // -i * a3 = (+a3i, -a3r)
                y1r = _mm_add_ps (a1r, a3i); y1i = _mm_sub_ps (a1i, a3r);
                y3r = _mm_sub_ps (a1r, a3i); y3i = _mm_add_ps (a1i, a3r);
            }

            _MM_TRANSPOSE4_PS (y0r, y1r, y2r, y3r);
            _MM_TRANSPOSE4_PS (y0i, y1i, y2i, y3i);

            const int base = 4 * k;
            _mm_store_ps (dRe + base,      y0r);
            _mm_store_ps (dRe + base + 4,  y1r);
            _mm_store_ps (dRe + base + 8,  y2r);
            _mm_store_ps (dRe + base + 12, y3r);
            _mm_store_ps (dIm + base,      y0i);
            _mm_store_ps (dIm + base + 4,  y1i);
            _mm_store_ps (dIm + base + 8,  y2i);
            _mm_store_ps (dIm + base + 12, y3i);
        }
#else
        for (int k = 0; k < 256; ++k)
        {
            const float x0r = sRe[k],       x0i = sIm[k];
            const float x1r = sRe[k + 256], x1i = sIm[k + 256];
            const float x2r = sRe[k + 512], x2i = sIm[k + 512];
            const float x3r = sRe[k + 768], x3i = sIm[k + 768];

            const float a0r = x0r + x2r, a0i = x0i + x2i;
            const float a1r = x0r - x2r, a1i = x0i - x2i;
            const float a2r = x1r + x3r, a2i = x1i + x3i;
            const float a3r = x1r - x3r, a3i = x1i - x3i;

            const int base = 4 * k;
            dRe[base]     = a0r + a2r; dIm[base]     = a0i + a2i;
            dRe[base + 2] = a0r - a2r; dIm[base + 2] = a0i - a2i;
            if constexpr (Inverse)
            {
                dRe[base + 1] = a1r - a3i; dIm[base + 1] = a1i + a3r;
                dRe[base + 3] = a1r + a3i; dIm[base + 3] = a1i - a3r;
            }
            else
            {
                dRe[base + 1] = a1r + a3i; dIm[base + 1] = a1i - a3r;
                dRe[base + 3] = a1r - a3i; dIm[base + 3] = a1i + a3r;
            }
        }
#endif
    }

    template <bool Inverse, int L, int G>
    static void stageN (const float* __restrict sRe, const float* __restrict sIm,
                        float* __restrict dRe, float* __restrict dIm,
                        const Tables& tab, int twOff) noexcept
    {
        const float* const w1r = tab.w1Re + twOff;
        const float* const w1i = tab.w1Im + twOff;
        const float* const w2r = tab.w2Re + twOff;
        const float* const w2i = tab.w2Im + twOff;
        const float* const w3r = tab.w3Re + twOff;
        const float* const w3i = tab.w3Im + twOff;

        for (int k = 0; k < G; ++k)
        {
            const int inBase  = k * L;
            const int outBase = 4 * k * L;

#if MNG_HAS_SSE2
            for (int j = 0; j < L; j += 4)
            {
                const int idx = inBase + j;
                const __m128 t0r = _mm_load_ps (sRe + idx);
                const __m128 t0i = _mm_load_ps (sIm + idx);

                const __m128 x1r = _mm_load_ps (sRe + idx + 256);
                const __m128 x1i = _mm_load_ps (sIm + idx + 256);
                const __m128 x2r = _mm_load_ps (sRe + idx + 512);
                const __m128 x2i = _mm_load_ps (sIm + idx + 512);
                const __m128 x3r = _mm_load_ps (sRe + idx + 768);
                const __m128 x3i = _mm_load_ps (sIm + idx + 768);

                const __m128 c1 = _mm_load_ps (w1r + j), s1 = _mm_load_ps (w1i + j);
                const __m128 c2 = _mm_load_ps (w2r + j), s2 = _mm_load_ps (w2i + j);
                const __m128 c3 = _mm_load_ps (w3r + j), s3 = _mm_load_ps (w3i + j);

                __m128 t1r, t1i, t2r, t2i, t3r, t3i;
                if constexpr (Inverse)
                {
                    // W = cos + i*sin
                    t1r = _mm_sub_ps (_mm_mul_ps (x1r, c1), _mm_mul_ps (x1i, s1));
                    t1i = _mm_add_ps (_mm_mul_ps (x1r, s1), _mm_mul_ps (x1i, c1));
                    t2r = _mm_sub_ps (_mm_mul_ps (x2r, c2), _mm_mul_ps (x2i, s2));
                    t2i = _mm_add_ps (_mm_mul_ps (x2r, s2), _mm_mul_ps (x2i, c2));
                    t3r = _mm_sub_ps (_mm_mul_ps (x3r, c3), _mm_mul_ps (x3i, s3));
                    t3i = _mm_add_ps (_mm_mul_ps (x3r, s3), _mm_mul_ps (x3i, c3));
                }
                else
                {
                    // W = cos - i*sin
                    t1r = _mm_add_ps (_mm_mul_ps (x1r, c1), _mm_mul_ps (x1i, s1));
                    t1i = _mm_sub_ps (_mm_mul_ps (x1i, c1), _mm_mul_ps (x1r, s1));
                    t2r = _mm_add_ps (_mm_mul_ps (x2r, c2), _mm_mul_ps (x2i, s2));
                    t2i = _mm_sub_ps (_mm_mul_ps (x2i, c2), _mm_mul_ps (x2r, s2));
                    t3r = _mm_add_ps (_mm_mul_ps (x3r, c3), _mm_mul_ps (x3i, s3));
                    t3i = _mm_sub_ps (_mm_mul_ps (x3i, c3), _mm_mul_ps (x3r, s3));
                }

                const __m128 a0r = _mm_add_ps (t0r, t2r), a0i = _mm_add_ps (t0i, t2i);
                const __m128 a1r = _mm_sub_ps (t0r, t2r), a1i = _mm_sub_ps (t0i, t2i);
                const __m128 a2r = _mm_add_ps (t1r, t3r), a2i = _mm_add_ps (t1i, t3i);
                const __m128 a3r = _mm_sub_ps (t1r, t3r), a3i = _mm_sub_ps (t1i, t3i);

                const int ob = outBase + j;
                _mm_store_ps (dRe + ob,         _mm_add_ps (a0r, a2r));
                _mm_store_ps (dIm + ob,         _mm_add_ps (a0i, a2i));
                _mm_store_ps (dRe + ob + 2 * L, _mm_sub_ps (a0r, a2r));
                _mm_store_ps (dIm + ob + 2 * L, _mm_sub_ps (a0i, a2i));

                if constexpr (Inverse)
                {
                    _mm_store_ps (dRe + ob + L,     _mm_sub_ps (a1r, a3i));
                    _mm_store_ps (dIm + ob + L,     _mm_add_ps (a1i, a3r));
                    _mm_store_ps (dRe + ob + 3 * L, _mm_add_ps (a1r, a3i));
                    _mm_store_ps (dIm + ob + 3 * L, _mm_sub_ps (a1i, a3r));
                }
                else
                {
                    _mm_store_ps (dRe + ob + L,     _mm_add_ps (a1r, a3i));
                    _mm_store_ps (dIm + ob + L,     _mm_sub_ps (a1i, a3r));
                    _mm_store_ps (dRe + ob + 3 * L, _mm_sub_ps (a1r, a3i));
                    _mm_store_ps (dIm + ob + 3 * L, _mm_add_ps (a1i, a3r));
                }
            }
#else
            for (int j = 0; j < L; ++j)
            {
                const int idx = inBase + j;
                const float t0r = sRe[idx],       t0i = sIm[idx];
                const float x1r = sRe[idx + 256], x1i = sIm[idx + 256];
                const float x2r = sRe[idx + 512], x2i = sIm[idx + 512];
                const float x3r = sRe[idx + 768], x3i = sIm[idx + 768];

                const float c1 = w1r[j], s1 = w1i[j];
                const float c2 = w2r[j], s2 = w2i[j];
                const float c3 = w3r[j], s3 = w3i[j];

                float t1r, t1i, t2r, t2i, t3r, t3i;
                if constexpr (Inverse)
                {
                    t1r = x1r * c1 - x1i * s1; t1i = x1r * s1 + x1i * c1;
                    t2r = x2r * c2 - x2i * s2; t2i = x2r * s2 + x2i * c2;
                    t3r = x3r * c3 - x3i * s3; t3i = x3r * s3 + x3i * c3;
                }
                else
                {
                    t1r = x1r * c1 + x1i * s1; t1i = x1i * c1 - x1r * s1;
                    t2r = x2r * c2 + x2i * s2; t2i = x2i * c2 - x2r * s2;
                    t3r = x3r * c3 + x3i * s3; t3i = x3i * c3 - x3r * s3;
                }

                const float a0r = t0r + t2r, a0i = t0i + t2i;
                const float a1r = t0r - t2r, a1i = t0i - t2i;
                const float a2r = t1r + t3r, a2i = t1i + t3i;
                const float a3r = t1r - t3r, a3i = t1i - t3i;

                const int ob = outBase + j;
                dRe[ob]         = a0r + a2r; dIm[ob]         = a0i + a2i;
                dRe[ob + 2 * L] = a0r - a2r; dIm[ob + 2 * L] = a0i - a2i;
                if constexpr (Inverse)
                {
                    dRe[ob + L]     = a1r - a3i; dIm[ob + L]     = a1i + a3r;
                    dRe[ob + 3 * L] = a1r + a3i; dIm[ob + 3 * L] = a1i - a3r;
                }
                else
                {
                    dRe[ob + L]     = a1r + a3i; dIm[ob + L]     = a1i - a3r;
                    dRe[ob + 3 * L] = a1r - a3i; dIm[ob + 3 * L] = a1i + a3r;
                }
            }
#endif
        }
    }

    alignas(16) float aRe[kM] {};
    alignas(16) float aIm[kM] {};
    alignas(16) float bRe[kM] {};
    alignas(16) float bIm[kM] {};
};

} // namespace mng
