/*
  ------------------------------------------------------------------------------
    midi/voice_utils.h

    Compact O(activeNotes) monophonic legato stack with channel isolation,
    same-key press counting, last-note priority, CC64 sustain, & velocity curve.
    Ported from lib-cmajor (src-cmajor.library/midi/voice_utils.cmajor).
  ------------------------------------------------------------------------------
*/

#pragma once

#include <algorithm>
#include <array>

namespace mng::midi
{

struct HeldNote
{
    int   channel   = 0;
    int   pitch     = 60;
    float velocity  = 0.0f;
    int   presses   = 0;
    bool  sustained = false;
};

/** Compact O(activeNotes) monophonic legato stack (up to 64 simultaneous keys). */
struct MonoHeldStack
{
    std::array<HeldNote, 64> notes{};
    int                      count = 0;
    std::array<bool, 16>     sustainDown{};

    void reset() noexcept
    {
        count = 0;
        sustainDown.fill (false);
    }

    bool isEmpty() const noexcept { return count == 0; }

    HeldNote top() const noexcept
    {
        if (count <= 0) return {};
        return notes[static_cast<size_t> (count - 1)];
    }

    void noteOn (int channel, int pitch, float velocity) noexcept
    {
        const int ch = std::clamp (channel, 0, 15);
        for (int i = 0; i < count; ++i)
        {
            if (notes[static_cast<size_t> (i)].channel == ch
                && notes[static_cast<size_t> (i)].pitch == pitch)
            {
                const HeldNote existing = notes[static_cast<size_t> (i)];
                for (int j = i; j < count - 1; ++j)
                    notes[static_cast<size_t> (j)] = notes[static_cast<size_t> (j + 1)];
                notes[static_cast<size_t> (count - 1)] = { ch, pitch, velocity, existing.presses + 1, false };
                return;
            }
        }
        if (count >= 64)
        {
            for (int j = 0; j < 63; ++j)
                notes[static_cast<size_t> (j)] = notes[static_cast<size_t> (j + 1)];
            count = 63;
        }
        notes[static_cast<size_t> (count)] = { ch, pitch, velocity, 1, false };
        ++count;
    }

    void noteOff (int channel, int pitch) noexcept
    {
        const int ch = std::clamp (channel, 0, 15);
        for (int i = 0; i < count; ++i)
        {
            auto& n = notes[static_cast<size_t> (i)];
            if (n.channel == ch && n.pitch == pitch)
            {
                if (n.presses > 1)
                {
                    --n.presses;
                    return;
                }
                if (sustainDown[static_cast<size_t> (ch)])
                {
                    n.presses   = 0;
                    n.sustained = true;
                    return;
                }
                for (int j = i; j < count - 1; ++j)
                    notes[static_cast<size_t> (j)] = notes[static_cast<size_t> (j + 1)];
                --count;
                return;
            }
        }
    }

    void setSustain (int channel, bool down) noexcept
    {
        const int ch = std::clamp (channel, 0, 15);
        sustainDown[static_cast<size_t> (ch)] = down;
        if (!down)
        {
            int w = 0;
            for (int i = 0; i < count; ++i)
            {
                const auto& n = notes[static_cast<size_t> (i)];
                if (n.channel == ch && n.sustained && n.presses <= 0)
                    continue;
                notes[static_cast<size_t> (w++)] = n;
            }
            count = w;
        }
    }

    void releaseChannel (int channel) noexcept
    {
        const int ch = std::clamp (channel, 0, 15);
        sustainDown[static_cast<size_t> (ch)] = false;
        int w = 0;
        for (int i = 0; i < count; ++i)
        {
            if (notes[static_cast<size_t> (i)].channel != ch)
                notes[static_cast<size_t> (w++)] = notes[static_cast<size_t> (i)];
        }
        count = w;
    }
};

/** Branchless velocity curve shaping without pow().
    curve in [-1.0 (soft/log) .. 0.0 (linear) .. +1.0 (hard/exp)]. */
inline float velocityCurve (float vel01, float curve) noexcept
{
    const float v = std::clamp (vel01, 0.0f, 1.0f);
    const float c = std::clamp (curve, -1.0f, 1.0f);
    if (c >= 0.0f)
        return v * (1.0f - c) + (v * v) * c;
    const float inv = 1.0f - v;
    return v * (1.0f + c) + (1.0f - inv * inv) * (-c);
}

} // namespace mng::midi
