/*
  ------------------------------------------------------------------------------
    dsp/envelopes.h

    Audio-rate ADSR envelope generator with exponential/RC-curved segments,
    zero-transcendental per-sample tick, and legato retrigger support.
  ------------------------------------------------------------------------------
*/

#pragma once

#include <algorithm>
#include <cmath>

namespace mng::dsp::env
{

/** RC-curved ADSR envelope generator (analog-style exponential approach). */
struct AdsrEnvelope
{
    enum class Stage
    {
        Idle = 0,
        Attack,
        Decay,
        Sustain,
        Release
    };

    Stage  stage         = Stage::Idle;
    float  value         = 0.0f;
    double sampleRate    = 48000.0;

    float  attackSec     = 0.005f;
    float  decaySec      = 0.150f;
    float  sustainLevel  = 0.700f;
    float  releaseSec    = 0.200f;

    float  attackCoeff   = 0.0f;
    float  attackBase    = 0.0f;
    float  decayCoeff    = 0.0f;
    float  decayBase     = 0.0f;
    float  releaseCoeff  = 0.0f;
    float  releaseBase   = 0.0f;

    // Overshoot targets give snappy analog-style RC curves that reach 1.0 / 0.0 in finite time.
    static constexpr float kAttackTargetRatio  = 0.3f;
    static constexpr float kDecayTargetRatio   = 0.0001f;

    void prepare (double fs) noexcept
    {
        sampleRate = std::max (1000.0, fs);
        updateCoeffs();
    }

    void reset() noexcept
    {
        stage = Stage::Idle;
        value = 0.0f;
    }

    void setParameters (float attackSeconds, float decaySeconds,
                        float sustain, float releaseSeconds) noexcept
    {
        attackSec    = std::max (0.0001f, attackSeconds);
        decaySec     = std::max (0.0001f, decaySeconds);
        sustainLevel = std::clamp (sustain, 0.0f, 1.0f);
        releaseSec   = std::max (0.0001f, releaseSeconds);
        updateCoeffs();
    }

    void noteOn (bool legato = false) noexcept
    {
        if (!legato || stage == Stage::Idle)
            stage = Stage::Attack;
        else if (stage == Stage::Release)
            stage = Stage::Attack;
    }

    void noteOff() noexcept
    {
        if (stage != Stage::Idle)
            stage = Stage::Release;
    }

    bool isActive() const noexcept { return stage != Stage::Idle; }

    float tick() noexcept
    {
        switch (stage)
        {
            case Stage::Idle:
                return 0.0f;

            case Stage::Attack:
                value = attackBase + value * attackCoeff;
                if (value >= 1.0f)
                {
                    value = 1.0f;
                    stage = Stage::Decay;
                }
                return value;

            case Stage::Decay:
                value = decayBase + value * decayCoeff;
                if (value <= sustainLevel + 1.0e-5f)
                {
                    value = sustainLevel;
                    stage = Stage::Sustain;
                }
                return value;

            case Stage::Sustain:
                value = sustainLevel;
                return value;

            case Stage::Release:
                value = releaseBase + value * releaseCoeff;
                if (value <= 1.0e-5f)
                {
                    value = 0.0f;
                    stage = Stage::Idle;
                }
                return value;
        }
        return 0.0f;
    }

private:
    static float calcRateCoeff (float seconds, float targetRatio, double fs) noexcept
    {
        const double samples = std::max (1.0, static_cast<double> (seconds) * fs);
        return static_cast<float> (std::exp (-std::log ((1.0 + targetRatio) / targetRatio) / samples));
    }

    void updateCoeffs() noexcept
    {
        attackCoeff  = calcRateCoeff (attackSec, kAttackTargetRatio, sampleRate);
        attackBase   = (1.0f + kAttackTargetRatio) * (1.0f - attackCoeff);

        decayCoeff   = calcRateCoeff (decaySec, kDecayTargetRatio, sampleRate);
        decayBase    = (sustainLevel - kDecayTargetRatio) * (1.0f - decayCoeff);

        releaseCoeff = calcRateCoeff (releaseSec, kDecayTargetRatio, sampleRate);
        releaseBase  = -kDecayTargetRatio * (1.0f - releaseCoeff);
    }
};

} // namespace mng::dsp::env
