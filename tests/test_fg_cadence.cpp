#include "reflex2/fg_cadence.h"
#include "reflex2/math.h"

#include <cmath>
#include <cstdio>

using namespace reflex2;

namespace
{

CameraConstants makeCam(uint32_t frameId, float yawDeg)
{
    CameraConstants cam {};
    cam.valid = true;
    cam.frameId = frameId;
    cam.pos = { yawDeg, 0.0f, 0.0f };
    math::rotateCameraBasis({ 1.0f, 0.0f, 0.0f }, { 0.0f, 1.0f, 0.0f }, { 0.0f, 0.0f, 1.0f }, math::degToRad(yawDeg),
                            0.0f, cam.right, cam.up, cam.fwd);
    cam.worldToView = math::buildWorldToView(cam.pos, cam.right, cam.up, cam.fwd);
    return cam;
}

bool test1xCadence()
{
    FgCadenceTracker tracker;
    uint64_t ts = 10000;
    for (uint32_t f = 1; f <= 6; ++f)
    {
        const FgPresentPhase p = tracker.observePresent(f, ts);
        ts += 16000;
        if (p.multiplier != 1 || p.isGenerated || std::fabs(p.phaseT - 1.0f) > 1e-4f)
        {
            std::fprintf(stderr, "1x cadence mismatch at frame %u\n", f);
            return false;
        }
    }
    return true;
}

bool test2xCadence()
{
    FgCadenceTracker tracker;
    uint64_t ts = 10000;
    // Two warmup cycles of 2 presents per camera frame to confirm 2x.
    for (uint32_t f = 1; f <= 3; ++f)
    {
        tracker.observePresent(f, ts);
        ts += 8000;
        tracker.observePresent(f, ts);
        ts += 8000;
    }

    const FgPresentPhase p0 = tracker.observePresent(4, ts);
    ts += 8000;
    const FgPresentPhase p1 = tracker.observePresent(4, ts);

    if (p0.multiplier != 2 || p0.subIndex != 0 || !p0.isGenerated || std::fabs(p0.phaseT - 0.5f) > 1e-4f)
    {
        std::fprintf(stderr, "2x generated phase mismatch: mult=%u sub=%u gen=%d t=%.2f\n", p0.multiplier, p0.subIndex,
                     p0.isGenerated ? 1 : 0, p0.phaseT);
        return false;
    }
    if (p1.multiplier != 2 || p1.subIndex != 1 || p1.isGenerated || std::fabs(p1.phaseT - 1.0f) > 1e-4f)
    {
        std::fprintf(stderr, "2x real phase mismatch: mult=%u sub=%u gen=%d t=%.2f\n", p1.multiplier, p1.subIndex,
                     p1.isGenerated ? 1 : 0, p1.phaseT);
        return false;
    }
    return true;
}

bool test4xCadence()
{
    FgCadenceTracker tracker;
    uint64_t ts = 10000;
    // Burst 4x presents: subframes arrive ~200us apart, followed by the rest of the 16ms frame.
    for (uint32_t f = 1; f <= 3; ++f)
    {
        for (int k = 0; k < 4; ++k)
        {
            tracker.observePresent(f, ts);
            ts += (k < 3) ? 200 : 15400;
        }
    }

    const float expectedT[4] = { 0.25f, 0.50f, 0.75f, 1.00f };
    uint64_t prevEarlierUs = UINT64_MAX;
    for (uint32_t k = 0; k < 4; ++k)
    {
        const FgPresentPhase p = tracker.observePresent(4, ts);
        ts += (k < 3) ? 200 : 15400;
        const bool wantGen = (k < 3);
        if (p.multiplier != 4 || p.subIndex != k || p.isGenerated != wantGen ||
            std::fabs(p.phaseT - expectedT[k]) > 1e-4f)
        {
            std::fprintf(stderr, "4x phase[%u] mismatch: mult=%u sub=%u gen=%d t=%.2f\n", k, p.multiplier, p.subIndex,
                         p.isGenerated ? 1 : 0, p.phaseT);
            return false;
        }
        if (wantGen && (p.targetEarlierUs == 0 || p.targetEarlierUs >= prevEarlierUs))
        {
            std::fprintf(stderr, "4x burst targetEarlierUs[%u] did not decrease monotonically: %llu (prev %llu)\n", k,
                         static_cast<unsigned long long>(p.targetEarlierUs),
                         static_cast<unsigned long long>(prevEarlierUs));
            return false;
        }
        if (!wantGen && p.targetEarlierUs != 0)
        {
            std::fprintf(stderr, "4x real frame targetEarlierUs should be 0, got %llu\n",
                         static_cast<unsigned long long>(p.targetEarlierUs));
            return false;
        }
        prevEarlierUs = p.targetEarlierUs;
    }

    // One full extra 4x cycle should mark cadence steady, then a dropped frame (3 presents) resets isSteady.
    for (uint32_t k = 0; k < 4; ++k)
    {
        const FgPresentPhase p = tracker.observePresent(5, ts);
        ts += (k < 3) ? 200 : 15400;
        if (!p.isSteady)
        {
            std::fprintf(stderr, "4x cadence should be steady at frame 5 subframe %u\n", k);
            return false;
        }
    }
    for (uint32_t k = 0; k < 3; ++k)
    {
        tracker.observePresent(6, ts);
        ts += 4000;
    }
    const FgPresentPhase afterDrop = tracker.observePresent(7, ts);
    if (afterDrop.isSteady)
    {
        std::fprintf(stderr, "isSteady should reset to false after a dropped FG cycle\n");
        return false;
    }
    return true;
}

bool testBurstVsPacedTargetEarlierUs()
{
    // Burst 2x (subframes 200us apart within 16ms base frame) -> targetEarlierUs ≈ 7.8ms.
    FgCadenceTracker burst;
    uint64_t ts = 10000;
    for (uint32_t f = 1; f <= 12; ++f)
    {
        burst.observePresent(f, ts);
        ts += 200;
        burst.observePresent(f, ts);
        ts += 15800;
    }
    const FgPresentPhase burstGen = burst.observePresent(13, ts);
    if (burstGen.targetEarlierUs < 7000 || burstGen.targetEarlierUs > 8600)
    {
        std::fprintf(stderr, "2x burst targetEarlierUs out of expected range: %llu\n",
                     static_cast<unsigned long long>(burstGen.targetEarlierUs));
        return false;
    }

    // Paced 2x (evenly spaced 8ms apart within 16ms base frame) -> targetEarlierUs converges to ~0.
    FgCadenceTracker paced2x;
    ts = 10000;
    for (uint32_t f = 1; f <= 12; ++f)
    {
        paced2x.observePresent(f, ts);
        ts += 8000;
        paced2x.observePresent(f, ts);
        ts += 8000;
    }
    const FgPresentPhase paced2xGen = paced2x.observePresent(13, ts);
    if (paced2xGen.targetEarlierUs > 500)
    {
        std::fprintf(stderr, "2x paced targetEarlierUs should converge near 0, got %llu\n",
                     static_cast<unsigned long long>(paced2xGen.targetEarlierUs));
        return false;
    }

    // Paced 4x (evenly spaced 4ms apart within 16ms base frame) -> targetEarlierUs converges to ~0.
    FgCadenceTracker paced4x;
    ts = 10000;
    for (uint32_t f = 1; f <= 16; ++f)
    {
        for (int k = 0; k < 4; ++k)
        {
            paced4x.observePresent(f, ts);
            ts += 4000;
        }
    }
    const FgPresentPhase paced4xGen = paced4x.observePresent(17, ts);
    if (paced4xGen.targetEarlierUs > 500)
    {
        std::fprintf(stderr, "4x paced targetEarlierUs should converge near 0, got %llu\n",
                     static_cast<unsigned long long>(paced4xGen.targetEarlierUs));
        return false;
    }
    return true;
}

bool testDynamicFgOverflow()
{
    // Burst 5x cadence: a 6th present should trigger overflow=true and isSteady=false.
    FgCadenceTracker tracker;
    uint64_t ts = 10000;
    for (uint32_t f = 1; f <= 4; ++f)
    {
        for (int k = 0; k < 5; ++k)
        {
            tracker.observePresent(f, ts);
            ts += (k < 4) ? 200 : 19200;
        }
    }

    for (int k = 0; k < 5; ++k)
    {
        const FgPresentPhase p = tracker.observePresent(5, ts);
        ts += (k < 4) ? 200 : 200;
        if (p.overflow)
        {
            std::fprintf(stderr, "unexpected overflow at burst subframe %d\n", k);
            return false;
        }
    }
    const FgPresentPhase extra = tracker.observePresent(5, ts);
    if (!extra.overflow || extra.isSteady)
    {
        std::fprintf(stderr, "expected overflow=true and isSteady=false on 6th burst present (ov=%d st=%d)\n",
                     extra.overflow ? 1 : 0, extra.isSteady ? 1 : 0);
        return false;
    }
    return true;
}

bool testSpacedMarkerJitter5x()
{
    FgCadenceTracker tracker;
    uint64_t ts = 10000;
    // Confirm paced 5x cadence (5ms subframes, 25ms base frame) over 5 frames.
    for (uint32_t f = 1; f <= 5; ++f)
    {
        for (int k = 0; k < 5; ++k)
        {
            tracker.observePresent(f, ts);
            ts += 5000;
        }
    }

    // Early marker (4, 6): frame 6 gets 4 presents, then marker jumps to 7 on frame 6's real picture.
    for (int k = 0; k < 4; ++k)
    {
        const FgPresentPhase p = tracker.observePresent(6, ts);
        ts += 5000;
        if (p.overflow || p.frameOffset != 0 || p.subIndex != static_cast<uint32_t>(k) || !p.isGenerated)
        {
            std::fprintf(stderr, "early-jitter setup mismatch at k=%d: ov=%d off=%d sub=%u gen=%d\n", k,
                         p.overflow ? 1 : 0, p.frameOffset, p.subIndex, p.isGenerated ? 1 : 0);
            return false;
        }
    }
    // 5th physical present arrives tagged with frame 7 -> must map to frame 6's real picture (frameOffset = -1).
    const FgPresentPhase earlyReal = tracker.observePresent(7, ts);
    ts += 5000;
    if (earlyReal.overflow || earlyReal.frameOffset != -1 || earlyReal.isGenerated || earlyReal.subIndex != 4)
    {
        std::fprintf(stderr, "early-jitter real mismatch: ov=%d off=%d sub=%u gen=%d\n", earlyReal.overflow ? 1 : 0,
                     earlyReal.frameOffset, earlyReal.subIndex, earlyReal.isGenerated ? 1 : 0);
        return false;
    }
    for (int k = 0; k < 5; ++k)
    {
        const FgPresentPhase p = tracker.observePresent(7, ts);
        ts += 5000;
        const bool wantGen = (k < 4);
        if (p.overflow || p.frameOffset != 0 || p.subIndex != static_cast<uint32_t>(k) || p.isGenerated != wantGen)
        {
            std::fprintf(stderr, "early-jitter follow-up mismatch at k=%d: ov=%d off=%d sub=%u gen=%d\n", k,
                         p.overflow ? 1 : 0, p.frameOffset, p.subIndex, p.isGenerated ? 1 : 0);
            return false;
        }
    }

    // Late marker (6, 4): frame 8 runs 6 presents; the 6th must map to frame 9's gen0 (frameOffset = +1).
    for (int k = 0; k < 5; ++k)
    {
        const FgPresentPhase p = tracker.observePresent(8, ts);
        ts += 5000;
        if (p.overflow || p.frameOffset != 0 || p.subIndex != static_cast<uint32_t>(k))
        {
            std::fprintf(stderr, "late-jitter setup mismatch at k=%d: ov=%d off=%d sub=%u\n", k, p.overflow ? 1 : 0,
                         p.frameOffset, p.subIndex);
            return false;
        }
    }
    const FgPresentPhase lateGen0 = tracker.observePresent(8, ts);
    ts += 5000;
    if (lateGen0.overflow || lateGen0.frameOffset != 1 || !lateGen0.isGenerated || lateGen0.subIndex != 0)
    {
        std::fprintf(stderr, "late-jitter 6th present mismatch: ov=%d off=%d sub=%u gen=%d\n",
                     lateGen0.overflow ? 1 : 0, lateGen0.frameOffset, lateGen0.subIndex, lateGen0.isGenerated ? 1 : 0);
        return false;
    }
    for (int k = 1; k < 5; ++k)
    {
        const FgPresentPhase p = tracker.observePresent(9, ts);
        ts += 5000;
        const bool wantGen = (k < 4);
        if (p.overflow || p.frameOffset != 0 || p.subIndex != static_cast<uint32_t>(k) || p.isGenerated != wantGen)
        {
            std::fprintf(stderr, "late-jitter follow-up mismatch at k=%d: ov=%d off=%d sub=%u gen=%d\n", k,
                         p.overflow ? 1 : 0, p.frameOffset, p.subIndex, p.isGenerated ? 1 : 0);
            return false;
        }
    }
    return true;
}

bool testSingleStallDoesNotDrop2x()
{
    FgCadenceTracker tracker;
    uint64_t ts = 10000;
    // Establish steady paced 2x cadence.
    for (uint32_t f = 1; f <= 6; ++f)
    {
        tracker.observePresent(f, ts, FgTimingMode::Auto, false);
        ts += 8000;
        tracker.observePresent(f, ts, FgTimingMode::Auto, false);
        ts += 8000;
    }

    // Two stalled single-present frames must NOT drop confirmed 2x lock.
    tracker.observePresent(7, ts, FgTimingMode::Auto, false);
    ts += 35000;
    const FgPresentPhase after1 = tracker.observePresent(8, ts, FgTimingMode::Auto, false);
    ts += 16000;
    const FgPresentPhase after2 = tracker.observePresent(9, ts, FgTimingMode::Auto, false);
    ts += 16000;
    if (after1.multiplier != 2 || after2.multiplier != 2)
    {
        std::fprintf(stderr, "single/double stall falsely dropped 2x lock: m1=%u m2=%u\n", after1.multiplier,
                     after2.multiplier);
        return false;
    }

    // A 3rd consecutive 1x frame with hostFgActive=false drops cleanly back to 1x.
    const FgPresentPhase after3 = tracker.observePresent(10, ts, FgTimingMode::Auto, false);
    if (after3.multiplier != 1)
    {
        std::fprintf(stderr, "expected drop to 1x after 3 consecutive 1x frames, got %u\n", after3.multiplier);
        return false;
    }

    // With hostFgActive=true, 3 consecutive 1x frames must still hold 2x (threshold is 6).
    FgCadenceTracker held;
    ts = 10000;
    for (uint32_t f = 1; f <= 6; ++f)
    {
        held.observePresent(f, ts, FgTimingMode::Auto, true);
        ts += 8000;
        held.observePresent(f, ts, FgTimingMode::Auto, true);
        ts += 8000;
    }
    for (uint32_t f = 7; f <= 10; ++f)
    {
        const FgPresentPhase p = held.observePresent(f, ts, FgTimingMode::Auto, true);
        ts += 30000;
        if (p.multiplier != 2)
        {
            std::fprintf(stderr, "hostFgActive=true dropped 2x early at frame %u (m=%u)\n", f, p.multiplier);
            return false;
        }
    }
    return true;
}

bool testFgTimingModes()
{
    // Paced 2x with FgTimingMode::Original should keep non-zero targetEarlierUs on generated frame.
    FgCadenceTracker pacedOrig;
    uint64_t ts = 10000;
    for (uint32_t f = 1; f <= 10; ++f)
    {
        pacedOrig.observePresent(f, ts, FgTimingMode::Original, true);
        ts += 8000;
        pacedOrig.observePresent(f, ts, FgTimingMode::Original, true);
        ts += 8000;
    }
    const FgPresentPhase origGen = pacedOrig.observePresent(11, ts, FgTimingMode::Original, true);
    if (!origGen.isGenerated || origGen.targetEarlierUs < 7000)
    {
        std::fprintf(stderr, "Original mode should keep full idealSpanUs on generated frame, got %llu\n",
                     static_cast<unsigned long long>(origGen.targetEarlierUs));
        return false;
    }

    // Burst 2x with FgTimingMode::Spaced should report targetEarlierUs == 0.
    FgCadenceTracker burstSpaced;
    ts = 10000;
    for (uint32_t f = 1; f <= 10; ++f)
    {
        burstSpaced.observePresent(f, ts, FgTimingMode::Spaced, true);
        ts += 200;
        burstSpaced.observePresent(f, ts, FgTimingMode::Spaced, true);
        ts += 15800;
    }
    const FgPresentPhase spacedGen = burstSpaced.observePresent(11, ts, FgTimingMode::Spaced, true);
    if (!spacedGen.isGenerated || spacedGen.targetEarlierUs != 0)
    {
        std::fprintf(stderr, "Spaced mode should set targetEarlierUs=0, got %llu\n",
                     static_cast<unsigned long long>(spacedGen.targetEarlierUs));
        return false;
    }
    return true;
}

bool testInterpolateCamera()
{
    const CameraConstants a = makeCam(1, 0.0f);
    const CameraConstants b = makeCam(2, 10.0f);
    const CameraConstants mid = interpolateCamera(a, b, 0.5f);

    const float midYawDeg = math::radToDeg(std::atan2(mid.fwd.x, mid.fwd.z));
    if (std::fabs(midYawDeg - 5.0f) > 0.05f)
    {
        std::fprintf(stderr, "interpolated yaw mismatch: got %.3f expected 5.000\n", midYawDeg);
        return false;
    }
    if (std::fabs(math::vec3Dot(mid.fwd, mid.right)) > 1e-4f || std::fabs(math::vec3Dot(mid.fwd, mid.up)) > 1e-4f ||
        std::fabs(math::vec3Dot(mid.right, mid.up)) > 1e-4f)
    {
        std::fprintf(stderr, "interpolated basis is not orthogonal\n");
        return false;
    }
    return true;
}

bool testInterpolateCameraOutOfOrderTimestamps()
{
    CameraConstants a = makeCam(1, 0.0f);
    CameraConstants b = makeCam(2, 10.0f);
    a.timestampUs = 20000;
    b.timestampUs = 10000;
    const CameraConstants mid = interpolateCamera(a, b, 0.5f);
    if (mid.timestampUs != 15000)
    {
        std::fprintf(stderr, "out-of-order interpolateCamera timestamp mismatch: got %llu expected 15000\n",
                     static_cast<unsigned long long>(mid.timestampUs));
        return false;
    }
    return true;
}

bool testHighFpsSubDtFloor()
{
    // 400 FPS base (2500 us/frame) at 6x MFG -> subDt ~416 us (below old 1000 us floor).
    FgCadenceTracker tracker;
    uint64_t ts = 10000;
    constexpr uint64_t kSubDtUs = 417;
    // Run enough frames for the baseFrameUs_ EMA (seeded at 16667 us) to converge to 2500 us.
    for (uint32_t f = 1; f <= 20; ++f)
    {
        for (int k = 0; k < 6; ++k)
        {
            tracker.observePresent(f, ts, FgTimingMode::Auto, true);
            ts += kSubDtUs;
        }
    }

    // Early marker jump on 6th present of frame 21 must stay locked via continuousValid_ (frameOffset == -1).
    for (int k = 0; k < 5; ++k)
    {
        const FgPresentPhase p = tracker.observePresent(21, ts, FgTimingMode::Auto, true);
        ts += kSubDtUs;
        if (p.overflow || p.frameOffset != 0)
        {
            std::fprintf(stderr, "high-FPS 6x setup mismatch at k=%d: ov=%d off=%d\n", k, p.overflow ? 1 : 0,
                         p.frameOffset);
            return false;
        }
    }
    const FgPresentPhase earlyReal = tracker.observePresent(22, ts, FgTimingMode::Auto, true);
    if (earlyReal.overflow || earlyReal.frameOffset != -1 || earlyReal.isGenerated || earlyReal.subIndex != 5)
    {
        std::fprintf(stderr, "high-FPS 6x spaced lock lost: ov=%d off=%d sub=%u gen=%d\n", earlyReal.overflow ? 1 : 0,
                     earlyReal.frameOffset, earlyReal.subIndex, earlyReal.isGenerated ? 1 : 0);
        return false;
    }
    return true;
}

bool testFractionalCadence35Fps120Hz()
{
    // 1. 35 base FPS @ 120Hz cap -> alternating 3, 4, 3, 4 presents/frame at constant 8.333ms spacing.
    {
        FgCadenceTracker tracker;
        uint64_t ts = 10000;
        constexpr uint64_t kSubDtUs = 8333;
        uint32_t overflowsAfterWarmup = 0;
        uint64_t maxEarlierAfterWarmup = 0;
        bool sawSteady = false;

        for (uint32_t f = 1; f <= 12; ++f)
        {
            const uint32_t count = (f % 2 == 1) ? 3u : 4u;
            float prevPhase = 0.0f;
            for (uint32_t k = 0; k < count; ++k)
            {
                const FgPresentPhase p = tracker.observePresent(f, ts, FgTimingMode::Auto, true);
                ts += kSubDtUs;
                if (f >= 4)
                {
                    if (p.multiplier != 4u)
                    {
                        std::fprintf(stderr, "fractional 3,4 stuck at mult=%u on frame %u\n", p.multiplier, f);
                        return false;
                    }
                    if (p.overflow)
                        ++overflowsAfterWarmup;
                    if (p.phaseT <= prevPhase - 1e-4f || p.phaseT <= 0.0f || p.phaseT > 1.0f)
                    {
                        std::fprintf(stderr, "fractional 3,4 non-monotonic phaseT=%.3f (prev=%.3f) at f=%u k=%u\n",
                                     p.phaseT, prevPhase, f, k);
                        return false;
                    }
                    if (p.isSteady)
                        sawSteady = true;
                    if (p.targetEarlierUs > maxEarlierAfterWarmup)
                        maxEarlierAfterWarmup = p.targetEarlierUs;
                }
                prevPhase = p.phaseT;
            }
        }
        if (overflowsAfterWarmup != 0 || !sawSteady || !tracker.isFractionalCadence() ||
            std::fabs(tracker.effectiveMultiplier() - 3.5f) > 0.25f || maxEarlierAfterWarmup > 2500ull)
        {
            std::fprintf(stderr, "fractional 3,4 cadence failed: ov=%u steady=%d frac=%d eff=%.2f maxEarlier=%llu\n",
                         overflowsAfterWarmup, sawSteady ? 1 : 0, tracker.isFractionalCadence() ? 1 : 0,
                         tracker.effectiveMultiplier(), static_cast<unsigned long long>(maxEarlierAfterWarmup));
            return false;
        }
    }

    // 2. 48 base FPS @ 120Hz cap -> alternating 2, 3, 2, 3 presents/frame, then settles to fixed 3x.
    {
        FgCadenceTracker tracker;
        uint64_t ts = 10000;
        constexpr uint64_t kSubDtUs = 8333;
        for (uint32_t f = 1; f <= 8; ++f)
        {
            const uint32_t count = (f % 2 == 1) ? 2u : 3u;
            for (uint32_t k = 0; k < count; ++k)
            {
                const FgPresentPhase p = tracker.observePresent(f, ts, FgTimingMode::Auto, true);
                ts += kSubDtUs;
                if (f >= 4 && (p.overflow || p.multiplier != 3u))
                {
                    std::fprintf(stderr, "fractional 2,3 failed at f=%u k=%u: mult=%u ov=%d\n", f, k, p.multiplier,
                                 p.overflow ? 1 : 0);
                    return false;
                }
            }
        }
        if (!tracker.isFractionalCadence())
        {
            std::fprintf(stderr, "expected fractionalMode=true during 2,3 alternation\n");
            return false;
        }
        // Settle to fixed 3x for 5 frames -> should exit fractional mode cleanly.
        for (uint32_t f = 9; f <= 13; ++f)
        {
            for (uint32_t k = 0; k < 3u; ++k)
            {
                tracker.observePresent(f, ts, FgTimingMode::Auto, true);
                ts += kSubDtUs;
            }
        }
        if (tracker.isFractionalCadence() || tracker.confirmedMultiplier() != 3u)
        {
            std::fprintf(stderr, "expected clean exit from fractional mode to fixed 3x (frac=%d mult=%u)\n",
                         tracker.isFractionalCadence() ? 1 : 0, tracker.confirmedMultiplier());
            return false;
        }
    }
    return true;
}

bool testDynamicMultiplierStepChangeNoSpanSpike()
{
    // 1. Startup at 30 base FPS @ 4x Spaced in Auto mode: must NOT spike targetEarlierUs by 18-25ms on lock.
    {
        FgCadenceTracker tracker;
        uint64_t ts = 10000;
        constexpr uint64_t kSubDtUs = 8333;
        for (uint32_t f = 1; f <= 6; ++f)
        {
            for (uint32_t k = 0; k < 4u; ++k)
            {
                const FgPresentPhase p = tracker.observePresent(f, ts, FgTimingMode::Auto, true);
                ts += kSubDtUs;
                if (p.multiplier >= 2u && p.targetEarlierUs > 1500ull)
                {
                    std::fprintf(stderr, "startup 30@4x Auto spiked targetEarlierUs=%llu at f=%u k=%u\n",
                                 static_cast<unsigned long long>(p.targetEarlierUs), f, k);
                    return false;
                }
            }
        }
        if (tracker.confirmedMultiplier() != 4u)
        {
            std::fprintf(stderr, "startup 30@4x failed to lock 4x (mult=%u)\n", tracker.confirmedMultiplier());
            return false;
        }
    }

    // 2. Step change 40 base @ 3x -> 30 base @ 4x -> 40 base @ 3x at fixed 120Hz (dt = 8333us).
    {
        FgCadenceTracker tracker;
        uint64_t ts = 10000;
        constexpr uint64_t kSubDtUs = 8333;

        // Warm up steady 40@3x.
        for (uint32_t f = 1; f <= 8; ++f)
        {
            for (uint32_t k = 0; k < 3u; ++k)
            {
                tracker.observePresent(f, ts, FgTimingMode::Auto, true);
                ts += kSubDtUs;
            }
        }
        if (tracker.confirmedMultiplier() != 3u)
        {
            std::fprintf(stderr, "step change warmup failed to lock 3x\n");
            return false;
        }

        // Switch to 30@4x for 6 frames: must lock 4x by frame 11 (2 frames after transition) with 0 overflows & no
        // spike.
        uint32_t upOverflows = 0;
        for (uint32_t f = 9; f <= 14; ++f)
        {
            for (uint32_t k = 0; k < 4u; ++k)
            {
                const FgPresentPhase p = tracker.observePresent(f, ts, FgTimingMode::Auto, true);
                ts += kSubDtUs;
                if (p.overflow)
                    ++upOverflows;
                if (p.targetEarlierUs > 1500ull)
                {
                    std::fprintf(stderr, "3x->4x switch spiked targetEarlierUs=%llu at f=%u k=%u\n",
                                 static_cast<unsigned long long>(p.targetEarlierUs), f, k);
                    return false;
                }
                if (f >= 11 && (p.multiplier != 4u || p.frameOffset != 0 || p.subIndex != k))
                {
                    std::fprintf(stderr, "3x->4x switch did not converge cleanly by f=%u k=%u (m=%u off=%d sub=%u)\n",
                                 f, k, p.multiplier, p.frameOffset, p.subIndex);
                    return false;
                }
            }
        }
        if (upOverflows != 0u)
        {
            std::fprintf(stderr, "3x->4x switch suffered %u overflow skips\n", upOverflows);
            return false;
        }

        // Switch back 30@4x -> 40@3x for 6 frames: must lock 3x by frame 17 with no targetEarlierUs spike.
        for (uint32_t f = 15; f <= 20; ++f)
        {
            for (uint32_t k = 0; k < 3u; ++k)
            {
                const FgPresentPhase p = tracker.observePresent(f, ts, FgTimingMode::Auto, true);
                ts += kSubDtUs;
                if (p.targetEarlierUs > 1500ull)
                {
                    std::fprintf(stderr, "4x->3x switch spiked targetEarlierUs=%llu at f=%u k=%u\n",
                                 static_cast<unsigned long long>(p.targetEarlierUs), f, k);
                    return false;
                }
                if (f >= 17 && (p.multiplier != 3u || p.frameOffset != 0 || p.subIndex != k))
                {
                    std::fprintf(stderr, "4x->3x switch did not converge cleanly by f=%u k=%u (m=%u off=%d sub=%u)\n",
                                 f, k, p.multiplier, p.frameOffset, p.subIndex);
                    return false;
                }
            }
        }
    }
    return true;
}

bool testSmoothFgWarpGateRampCapAndAge()
{
    // 1. Anchor age smoothstep curve checks (85..135 ms fade band).
    if (std::fabs(computeFgAnchorAgeScale(50.0f) - 1.0f) > 1e-5f ||
        std::fabs(computeFgAnchorAgeScale(85.0f) - 1.0f) > 1e-5f ||
        std::fabs(computeFgAnchorAgeScale(110.0f) - 0.5f) > 1e-3f ||
        std::fabs(computeFgAnchorAgeScale(135.0f) - 0.0f) > 1e-5f ||
        std::fabs(computeFgAnchorAgeScale(160.0f) - 0.0f) > 1e-5f)
    {
        std::fprintf(stderr, "computeFgAnchorAgeScale curve mismatch\n");
        return false;
    }

    // 2. Smooth trust ramp in/out over ~5 base frames (20 presents @ 4x FG) instead of hard 0<->1 switch.
    FgWarpGateSmoother gate;
    FgWarpGateInput in {};
    in.fgActive = true;
    in.autoSensitivity = true;
    in.liveMouse = true;
    in.fgMultiplier = 4u;
    in.maxAngleDeg = 2.5f;
    in.requestedAngleDeg = 1.0f;
    in.anchorAgeMs = 30.0f;

    // Starts untrusted -> warpScale == 0, CalibratingSensitivity.
    in.yawTrusted = false;
    in.pitchTrusted = false;
    const FgWarpGateResult initRes = gate.evaluate(in);
    if (initRes.warpScale != 0.0f || !initRes.shouldSkip ||
        initRes.pauseReason != WarpPauseReason::CalibratingSensitivity)
    {
        std::fprintf(stderr, "smooth gate initial untrusted state mismatch\n");
        return false;
    }

    // Both axes become trusted -> ramps smoothly over 20 presents (5 base frames @ 4x).
    in.yawTrusted = true;
    in.pitchTrusted = true;
    float prevScale = 0.0f;
    for (int i = 1; i <= 20; ++i)
    {
        const FgWarpGateResult r = gate.evaluate(in);
        if (r.warpScale <= prevScale || r.shouldSkip)
        {
            std::fprintf(stderr, "smooth gate ramp-up failed at step %d: scale=%.4f prev=%.4f\n", i, r.warpScale,
                         prevScale);
            return false;
        }
        if (i == 1 && r.warpScale > 0.25f)
        {
            std::fprintf(stderr, "smooth gate snapped up too abruptly on step 1: %.4f\n", r.warpScale);
            return false;
        }
        prevScale = r.warpScale;
    }
    if (std::fabs(prevScale - 1.0f) > 1e-4f)
    {
        std::fprintf(stderr, "smooth gate did not reach 1.0 after 5 base frames: got %.4f\n", prevScale);
        return false;
    }

    // Brief 2-base-frame (8-present) trust dip must smoothly dip without snapping to 0, then recover to 1.0.
    in.yawTrusted = false;
    float dippedScale = 1.0f;
    for (int i = 0; i < 8; ++i)
    {
        const FgWarpGateResult r = gate.evaluate(in);
        if (r.warpScale >= dippedScale || r.warpScale <= 0.1f)
        {
            std::fprintf(stderr, "smooth gate transient dip snapped or failed: i=%d scale=%.4f\n", i, r.warpScale);
            return false;
        }
        dippedScale = r.warpScale;
    }
    in.yawTrusted = true;
    for (int i = 0; i < 12; ++i)
        gate.evaluate(in);
    if (std::fabs(gate.currentScale() - 1.0f) > 1e-4f)
    {
        std::fprintf(stderr, "smooth gate failed to recover to 1.0 after transient dip: %.4f\n", gate.currentScale());
        return false;
    }

    // 3. Sustained near-cap and above-cap turns must keep capScale == 1.0 and never disable Latewarp;
    //    cap saturation is handled monotonically by CameraTracker::softCapAngleDeg.
    for (float reqDeg : { 2.4f, 2.6f, 5.0f, 0.85f, 2.5f })
    {
        in.requestedAngleDeg = reqDeg;
        for (int i = 0; i < 20; ++i)
        {
            const FgWarpGateResult r = gate.evaluate(in);
            if (std::fabs(r.capScale - 1.0f) > 1e-4f || std::fabs(r.warpScale - 1.0f) > 1e-4f || r.shouldSkip)
            {
                std::fprintf(stderr, "near-cap turn dropped warp gate (req=%.2f cap=%.4f scale=%.4f skip=%d)\n", reqDeg,
                             r.capScale, r.warpScale, r.shouldSkip ? 1 : 0);
                return false;
            }
        }
    }

    // 4a. Normal 30 FPS 4x FG sawtooth anchor age (53 -> 62 -> 72 -> 82 ms, mean ~67 ms):
    //     EMA-smoothed age stays well below 85 ms, so ageScale and warpScale remain rock-steady at 1.0.
    const float normal30Fps4xAges[4] = { 53.0f, 62.0f, 72.0f, 82.0f };
    for (int cycle = 0; cycle < 8; ++cycle)
    {
        for (int k = 0; k < 4; ++k)
        {
            in.anchorAgeMs = normal30Fps4xAges[k];
            const FgWarpGateResult r = gate.evaluate(in);
            if (std::fabs(r.ageScale - 1.0f) > 1e-5f || std::fabs(r.warpScale - 1.0f) > 1e-5f || r.shouldSkip)
            {
                std::fprintf(stderr,
                             "30 FPS 4x FG normal sawtooth dipped ageScale (cycle=%d k=%d age=%.4f warp=%.4f)\n", cycle,
                             k, r.ageScale, r.warpScale);
                return false;
            }
        }
    }

    // 4b. Stalled 30 FPS 4x FG sawtooth anchor age (135 -> 155 -> 175 -> 195 ms, mean 165 ms inside 4x's [125, 195] ms
    //     fade band): EMA + symmetric ramp smoothly damps ageScale without sudden downward snaps or 30 Hz spiking.
    const float stalledSawAges[4] = { 135.0f, 155.0f, 175.0f, 195.0f };
    const float maxAllowedStep = (1.0f / (FgWarpGateSmoother::kRampBaseFrames * 4.0f)) + 1e-4f;
    float prevAgeScale = 1.0f;
    float minSteadyAgeScale = 1.0f;
    float maxSteadyAgeScale = 0.0f;
    for (int cycle = 0; cycle < 20; ++cycle)
    {
        for (int k = 0; k < 4; ++k)
        {
            in.anchorAgeMs = stalledSawAges[k];
            const FgWarpGateResult r = gate.evaluate(in);
            const float stepDelta = std::fabs(r.ageScale - prevAgeScale);
            if (stepDelta > maxAllowedStep)
            {
                std::fprintf(stderr, "stalled 4x FG ageScale snapped by %.4f > rampStep %.4f (cycle=%d k=%d)\n",
                             stepDelta, maxAllowedStep, cycle, k);
                return false;
            }
            if (cycle == 0 && k == 3 && r.ageScale < 0.70f)
            {
                std::fprintf(stderr, "stalled 4x FG ageScale snapped downward too abruptly on first cycle: %.4f\n",
                             r.ageScale);
                return false;
            }
            if (cycle >= 14)
            {
                minSteadyAgeScale = std::min(minSteadyAgeScale, r.ageScale);
                maxSteadyAgeScale = std::max(maxSteadyAgeScale, r.ageScale);
            }
            prevAgeScale = r.ageScale;
        }
    }
    if (maxSteadyAgeScale > 0.55f || minSteadyAgeScale < 0.15f || (maxSteadyAgeScale - minSteadyAgeScale) > 0.12f)
    {
        std::fprintf(stderr, "stalled 4x FG ageScale steady damping/ripple failed: min=%.4f max=%.4f\n",
                     minSteadyAgeScale, maxSteadyAgeScale);
        return false;
    }

    // 5. Missing live mouse still hard-blocks with NoLiveMouse.
    in.liveMouse = false;
    const FgWarpGateResult noMouse = gate.evaluate(in);
    if (!noMouse.shouldSkip || noMouse.warpScale != 0.0f || noMouse.pauseReason != WarpPauseReason::NoLiveMouse)
    {
        std::fprintf(stderr, "smooth gate did not hard-block NoLiveMouse\n");
        return false;
    }
    return true;
}

bool testInterpolateCameraRightHanded()
{
    CameraConstants a = makeCam(1, 0.0f);
    CameraConstants b = makeCam(2, 10.0f);
    a.viewToClip.m[11] = -1.0f;
    b.viewToClip.m[11] = -1.0f;
    const CameraConstants mid = interpolateCamera(a, b, 0.5f);
    // RH WorldToView puts -fwd in column 2 (m[2], m[6], m[10]).
    if (std::fabs(mid.worldToView.m[2] - (-mid.fwd.x)) > 1e-4f ||
        std::fabs(mid.worldToView.m[6] - (-mid.fwd.y)) > 1e-4f ||
        std::fabs(mid.worldToView.m[10] - (-mid.fwd.z)) > 1e-4f)
    {
        std::fprintf(stderr, "interpolateCamera did not build RH WorldToView for RH viewToClip\n");
        return false;
    }
    return true;
}

bool testSpacedCadenceHysteresisAndFrameSkipResilience()
{
    // 1. Single skipped camera frameId (frameAdvance == 2) at a clean cycle boundary in steady 4x Spaced
    //    must preserve continuousValid_ lock without dropping steady state or causing phase jumps.
    {
        FgCadenceTracker tracker;
        uint64_t ts = 10000;
        constexpr uint64_t kSubDtUs = 5000;
        for (uint32_t f = 1; f <= 6; ++f)
        {
            for (int k = 0; k < 4; ++k)
            {
                tracker.observePresent(f, ts, FgTimingMode::Auto, true);
                ts += kSubDtUs;
            }
        }
        // Skip frameId 7 and jump directly from 6 -> 8 at the exact 4x cycle boundary.
        for (int k = 0; k < 4; ++k)
        {
            const FgPresentPhase p = tracker.observePresent(8, ts, FgTimingMode::Auto, true);
            ts += kSubDtUs;
            const bool wantGen = (k < 3);
            if (p.overflow || !p.isSteady || p.frameOffset != 0 || p.subIndex != static_cast<uint32_t>(k) ||
                p.isGenerated != wantGen)
            {
                std::fprintf(stderr, "frameAdvance==2 broke spaced 4x lock at k=%d: ov=%d st=%d off=%d sub=%u gen=%d\n",
                             k, p.overflow ? 1 : 0, p.isSteady ? 1 : 0, p.frameOffset, p.subIndex,
                             p.isGenerated ? 1 : 0);
                return false;
            }
        }
        // Immediately follow with an early marker jump (frame 9 -> frame 10 after 3 subframes) to prove
        // continuousValid_ is STILL active after the frameAdvance==2 jump!
        for (int k = 0; k < 3; ++k)
        {
            tracker.observePresent(9, ts, FgTimingMode::Auto, true);
            ts += kSubDtUs;
        }
        const FgPresentPhase earlyReal = tracker.observePresent(10, ts, FgTimingMode::Auto, true);
        if (earlyReal.overflow || earlyReal.frameOffset != -1 || earlyReal.isGenerated || earlyReal.subIndex != 3)
        {
            std::fprintf(stderr, "continuousValid_ was lost after frameAdvance==2: ov=%d off=%d sub=%u gen=%d\n",
                         earlyReal.overflow ? 1 : 0, earlyReal.frameOffset, earlyReal.subIndex,
                         earlyReal.isGenerated ? 1 : 0);
            return false;
        }
    }

    // 2. Hysteresis around 50% (enter >= 55%, exit < 45%): once locked in paced 2x (span ~100% of idealSpan),
    //    briefly dipping cycleSpanUs to ~48% of idealSpan (e.g. 3.8ms span on 16ms base -> 47.5% of 8ms ideal)
    //    must keep spacedCadence_ active without oscillating off.
    {
        FgCadenceTracker tracker;
        uint64_t ts = 10000;
        for (uint32_t f = 1; f <= 8; ++f)
        {
            tracker.observePresent(f, ts, FgTimingMode::Auto, true);
            ts += 8000;
            tracker.observePresent(f, ts, FgTimingMode::Auto, true);
            ts += 8000;
        }
        // Feed 6 cycles with 3840us / 12160us split (48% of 8000us idealSpan) — inside [45%, 55%] band.
        for (uint32_t f = 9; f <= 14; ++f)
        {
            const FgPresentPhase p0 = tracker.observePresent(f, ts, FgTimingMode::Auto, true);
            ts += 3840;
            const FgPresentPhase p1 = tracker.observePresent(f, ts, FgTimingMode::Auto, true);
            ts += 12160;
            if (p0.overflow || p1.overflow || p0.multiplier != 2u || p1.multiplier != 2u)
            {
                std::fprintf(stderr, "hysteresis band cycle %u broke 2x lock\n", f);
                return false;
            }
        }
    }
    return true;
}

} // namespace

bool testHostFgWarmupSuppressesOverflow()
{
    FgCadenceTracker tracker;
    uint64_t ts = 10000;
    // Steady 1x first.
    for (uint32_t f = 1; f <= 3; ++f)
    {
        tracker.observePresent(f, ts, FgTimingMode::Auto, false);
        ts += 16667;
    }

    // Enable host FG 4x: first two 4-present cycles confirm 4x; none of cycleCount 2..4 should flag overflow.
    for (uint32_t f = 4; f <= 5; ++f)
    {
        for (int k = 0; k < 4; ++k)
        {
            const FgPresentPhase p = tracker.observePresent(f, ts, FgTimingMode::Auto, true);
            ts += (k == 0) ? 20000 : ((k == 1) ? 2100 : 2000);
            if (p.overflow)
            {
                std::fprintf(stderr, "unexpected warmup overflow at frame %u sub %d (mult=%u)\n", f, k, p.multiplier);
                return false;
            }
            if (f == 4 && k > 0 && p.isSteady)
            {
                std::fprintf(stderr, "warmup subframe %d must not claim steady 1x\n", k);
                return false;
            }
        }
    }

    // Once locked to 4x (this test uses spaced XeFG-like timestamps 20/2.1/2ms over ~26ms),
    // a single late-marker 5th present maps cleanly to next cycle (frameOffset=+1, subIndex=0, overflow=false),
    // and a 6th present on the same camera frame MUST report overflow=true.
    for (int k = 0; k < 4; ++k)
    {
        const FgPresentPhase p = tracker.observePresent(6, ts, FgTimingMode::Auto, true);
        ts += 2000;
        if (p.overflow)
        {
            std::fprintf(stderr, "unexpected overflow at confirmed 4x subframe %d\n", k);
            return false;
        }
    }
    const FgPresentPhase fifth = tracker.observePresent(6, ts, FgTimingMode::Auto, true);
    if (fifth.overflow || fifth.frameOffset != 1 || fifth.subIndex != 0u || !fifth.isGenerated)
    {
        std::fprintf(
            stderr, "expected spaced 4x 5th present to map to next cycle (ov=%d off=%d sub=%u gen=%d mult=%u)\n",
            fifth.overflow ? 1 : 0, fifth.frameOffset, fifth.subIndex, fifth.isGenerated ? 1 : 0, fifth.multiplier);
        return false;
    }
    ts += 2000;
    const FgPresentPhase extra = tracker.observePresent(6, ts, FgTimingMode::Auto, true);
    if (!extra.overflow || extra.isSteady)
    {
        std::fprintf(stderr, "expected real overflow at confirmed 4x 6th present (ov=%d steady=%d mult=%u)\n",
                     extra.overflow ? 1 : 0, extra.isSteady ? 1 : 0, extra.multiplier);
        return false;
    }

    // Even during warm-up (confirmedMult_ == 1), exceeding kMaxMultiplier (7th present) still flags overflow.
    FgCadenceTracker runaway;
    uint64_t rts = 10000;
    for (uint32_t k = 0; k < FgCadenceTracker::kMaxMultiplier; ++k)
    {
        const FgPresentPhase p = runaway.observePresent(1, rts, FgTimingMode::Auto, true);
        rts += 1000;
        if (p.overflow)
        {
            std::fprintf(stderr, "unexpected runaway overflow at k=%u\n", k);
            return false;
        }
    }
    const FgPresentPhase overMax = runaway.observePresent(1, rts, FgTimingMode::Auto, true);
    if (!overMax.overflow || overMax.isSteady)
    {
        std::fprintf(stderr, "expected overflow above kMaxMultiplier during warmup\n");
        return false;
    }
    return true;
}

bool testSpaced4xJitterAndLateMarkerOverflow()
{
    // 1. Spaced 4x with present jitter across [0.45x .. 1.75x] * subDt stays continuous with zero overflow skips.
    FgCadenceTracker tracker;
    uint64_t ts = 10000;
    const uint64_t subDt = 8333; // ~30 real FPS @ 4x = ~120 output FPS
    for (uint32_t f = 1; f <= 4; ++f)
    {
        for (int k = 0; k < 4; ++k)
        {
            const FgPresentPhase p = tracker.observePresent(f, ts, FgTimingMode::Auto, true);
            ts += subDt;
            if (p.overflow)
            {
                std::fprintf(stderr, "unexpected overflow during 4x warmup f=%u k=%d\n", f, k);
                return false;
            }
        }
    }

    const uint64_t jitterDts[] = { 3750, 14580, 6200, 8800, 3900, 14000, 7500, 8000 };
    for (uint32_t i = 0; i < 8u; ++i)
    {
        const uint32_t fid = 5u + (i / 4u);
        const FgPresentPhase p = tracker.observePresent(fid, ts, FgTimingMode::Auto, true);
        ts += jitterDts[i];
        if (p.overflow || !p.isSteady || p.multiplier != 4u)
        {
            std::fprintf(stderr, "4x jitter broke continuous lock at i=%u (ov=%d steady=%d mult=%u)\n", i,
                         p.overflow ? 1 : 0, p.isSteady ? 1 : 0, p.multiplier);
            return false;
        }
    }

    // 2. Non-continuous spaced 4x: a single late-marker 5th present maps to frameOffset=+1, subIndex=0, overflow=false;
    //    a 6th present on the same frame still flags overflow=true.
    FgCadenceTracker lateTracker;
    uint64_t lts = 10000;
    for (uint32_t f = 1; f <= 4; ++f)
    {
        for (int k = 0; k < 4; ++k)
        {
            lateTracker.observePresent(f, lts, FgTimingMode::Spaced, true);
            lts += subDt;
        }
    }
    // Break continuousValid_ via a huge dt spike on subframe 0 of frame 5.
    lateTracker.observePresent(5, lts + 20000, FgTimingMode::Spaced, true);
    lts += 20000;
    for (int k = 1; k < 4; ++k)
    {
        lts += subDt;
        const FgPresentPhase p = lateTracker.observePresent(5, lts, FgTimingMode::Spaced, true);
        if (p.overflow)
        {
            std::fprintf(stderr, "unexpected overflow at non-continuous spaced 4x k=%d\n", k);
            return false;
        }
    }
    lts += subDt;
    const FgPresentPhase fifth = lateTracker.observePresent(5, lts, FgTimingMode::Spaced, true);
    if (fifth.overflow || !fifth.isSteady || fifth.frameOffset != 1 || fifth.subIndex != 0u || !fifth.isGenerated ||
        std::fabs(fifth.phaseT - 0.25f) > 1e-5f)
    {
        std::fprintf(stderr,
                     "non-continuous spaced 4x 5th present mismatch (ov=%d steady=%d off=%d sub=%u gen=%d t=%.3f)\n",
                     fifth.overflow ? 1 : 0, fifth.isSteady ? 1 : 0, fifth.frameOffset, fifth.subIndex,
                     fifth.isGenerated ? 1 : 0, fifth.phaseT);
        return false;
    }
    lts += subDt;
    const FgPresentPhase sixth = lateTracker.observePresent(5, lts, FgTimingMode::Spaced, true);
    if (!sixth.overflow || sixth.isSteady)
    {
        std::fprintf(stderr, "expected overflow on spaced 4x 6th present (ov=%d steady=%d)\n", sixth.overflow ? 1 : 0,
                     sixth.isSteady ? 1 : 0);
        return false;
    }

    // 3. Scaled anchor-age fade curves for 2x / 4x / 6x.
    if (std::fabs(computeFgAnchorAgeScale(85.0f, 2u) - 1.0f) > 1e-5f ||
        std::fabs(computeFgAnchorAgeScale(135.0f, 2u) - 0.0f) > 1e-5f || computeFgAnchorAgeScale(128.0f, 4u) <= 0.95f ||
        std::fabs(computeFgAnchorAgeScale(195.0f, 4u) - 0.0f) > 1e-5f ||
        std::fabs(computeFgAnchorAgeScale(165.0f, 6u) - 1.0f) > 1e-5f ||
        std::fabs(computeFgAnchorAgeScale(255.0f, 6u) - 0.0f) > 1e-5f)
    {
        std::fprintf(stderr, "scaled computeFgAnchorAgeScale curve mismatch\n");
        return false;
    }
    return true;
}

int main()
{
    if (!test1xCadence())
        return 1;
    if (!test2xCadence())
        return 1;
    if (!test4xCadence())
        return 1;
    if (!testBurstVsPacedTargetEarlierUs())
        return 1;
    if (!testDynamicFgOverflow())
        return 1;
    if (!testHostFgWarmupSuppressesOverflow())
        return 1;
    if (!testSpaced4xJitterAndLateMarkerOverflow())
        return 1;
    if (!testSpacedMarkerJitter5x())
        return 1;
    if (!testSingleStallDoesNotDrop2x())
        return 1;
    if (!testFgTimingModes())
        return 1;
    if (!testInterpolateCamera())
        return 1;
    if (!testInterpolateCameraOutOfOrderTimestamps())
        return 1;
    if (!testHighFpsSubDtFloor())
        return 1;
    if (!testFractionalCadence35Fps120Hz())
        return 1;
    if (!testDynamicMultiplierStepChangeNoSpanSpike())
        return 1;
    if (!testSmoothFgWarpGateRampCapAndAge())
        return 1;
    if (!testInterpolateCameraRightHanded())
        return 1;
    if (!testSpacedCadenceHysteresisAndFrameSkipResilience())
        return 1;
    std::printf("test_fg_cadence: all tests passed\n");
    return 0;
}
