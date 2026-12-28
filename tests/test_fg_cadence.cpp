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

} // namespace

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
    std::printf("test_fg_cadence: all tests passed\n");
    return 0;
}
