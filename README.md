# lib-cpp

Header-only **C++17** audio DSP, fast math, and MIDI utility library (`mng::` namespace) designed for real-time audio plugins (such as `libre-clap.template`).

## Requirements & Design Constraints

- **C++17 (`cxx_std_17`)**: All headers target C++17 and avoid C++20-only standard library features (`<span>`, `<numbers>`, concepts).
- **Header-only & allocation-free**: Zero heap allocations in audio-rate paths; all per-sample processing methods are `noexcept` and suitable for real-time audio threads.
- **Power-of-2 sizing**: Ring buffers, delay lines, and wavetable LUT helpers (`DelayLine<CapacityPow2>`, `readPow2*`, `readTablePow2*`) require power-of-2 sizes so wrapping uses bitmasks (`size - 1`) instead of integer division.
- **SIMD with scalar fallback**: `math/fast_math.h` and `dsp/fast_real_fft.h` automatically enable SSE2 4-wide paths when `MNG_HAS_SSE2` is active (x86_64 or SSE2 enabled) and fall back to portable scalar code otherwise.
- **Audio-rate approximations**: `dsp/` and `math/` headers favor zero-transcendental approximations (Padé, minimax polynomials, RC-curved coefficients) in per-sample ticks; check header docstrings for exact error/SNR bounds and valid input ranges.

## Integration (CMake)

```cmake
add_subdirectory(path/to/lib-cpp)
target_link_libraries(${PROJECT_NAME} PRIVATE mng::lib-cpp)
```

Or add `src-cpp.dev/lib` directly to your compiler include paths (`-std=c++17`).

## Modules (`src-cpp.dev/lib/`)

### `dsp/`
- [`dsp/delay.h`](src-cpp.dev/lib/dsp/delay.h) — Power-of-2 mono/stereo delay lines, Schroeder allpass diffuser, damped feedback comb.
- [`dsp/dither.h`](src-cpp.dev/lib/dsp/dither.h) — Floating-point (`float`/`double`) dithering (RPDF, TPDF, HP/HP2-TPDF, Gaussian, Pink, GoldenWeyl, Velvet, Chaotic, LFSR-15), error-feedback noise shaping (1st/2nd-order, F-weighted 3rd/5th, SubNyquist, Fs/4-notch), and fast bit-extracted IEEE-754 mantissa dithers.
- [`dsp/dynamics.h`](src-cpp.dev/lib/dsp/dynamics.h) — Peak & RMS followers, soft-knee dB gain computer, stereo-linked compressor.
- [`dsp/envelopes.h`](src-cpp.dev/lib/dsp/envelopes.h) — RC-curved ADSR envelope generator with legato support.
- [`dsp/fast_real_fft.h`](src-cpp.dev/lib/dsp/fast_real_fft.h) — 2048-point real FFT/iFFT (Stockham Radix-4, SSE2 + scalar fallback).
- [`dsp/fdn.h`](src-cpp.dev/lib/dsp/fdn.h) — Orthonormal Householder mix ($O(N)$), 4×4/8×8 Hadamard butterflies, and `HouseholderFdn` reverb tank.
- [`dsp/filters_svf.h`](src-cpp.dev/lib/dsp/filters_svf.h) — Cytomic TPT SVF (mono/stereo), DC blocker, 1-pole LP/HP, 1st-order Thiran allpass.
- [`dsp/noise_prng.h`](src-cpp.dev/lib/dsp/noise_prng.h) — Deterministic hash, LCG, Xorshift32, Paul Kellet pink noise.
- [`dsp/oscillators.h`](src-cpp.dev/lib/dsp/oscillators.h) — PolyBLEP oscillators, damped complex-phasor modal resonators, 64-bit phase accumulators.
- [`dsp/smoothing.h`](src-cpp.dev/lib/dsp/smoothing.h) — Sample-rate independent exponential smoothers & asymmetric slew limiters.
- [`dsp/stereo.h`](src-cpp.dev/lib/dsp/stereo.h) — Power-preserving Mid-Side encode/decode, stereo width, equal-power balance, mono sum.
- [`dsp/windows.h`](src-cpp.dev/lib/dsp/windows.h) — Hann, Hamming, Blackman, and 4-term Blackman-Harris window functions.

### `math/`
- [`math/fast_exp_log.h`](src-cpp.dev/lib/math/fast_exp_log.h) — Fast `2^x`, `e^x`, dB-to-gain, MIDI-to-Hz, and one-pole alphas.
- [`math/fast_interp.h`](src-cpp.dev/lib/math/fast_interp.h) — Linear, `invLerp`/`remap`, `expLerp`, `bilerp`, `smoothstep`/`smootherstep`, equal-power pan/crossfade, 4-point Hermite/Lagrange/Optimal4, power-of-2 ring-buffer & LUT readers.
- [`math/fast_math.h`](src-cpp.dev/lib/math/fast_math.h) — High-accuracy scalar & SSE2 4-wide math kernels.
- [`math/fast_saturators.h`](src-cpp.dev/lib/math/fast_saturators.h) — Soft clippers, Padé `tanh`, op-amp drive, wavefolders.
- [`math/fast_trig.h`](src-cpp.dev/lib/math/fast_trig.h) — Zero-transcendental trig & quadrature oscillators.

### `midi/`
- [`midi/voice_utils.h`](src-cpp.dev/lib/midi/voice_utils.h) — Monophonic legato held-note stack with channel isolation, CC64 sustain, and velocity curve.
