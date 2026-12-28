#include "reflex2/camera_tracker.h"
#include "reflex2/math.h"

#include <cmath>
#include <cstdio>
#include <limits>

using namespace reflex2;

namespace
{

CameraConstants makeCam(uint32_t frameId, float yawDeg, float pitchDeg)
{
    CameraConstants cam {};
    cam.valid = true;
    cam.frameId = frameId;
    cam.fovYRad = math::degToRad(75.0f);
    cam.pos = { 1.0f, 2.0f, 3.0f };
    Vec3 r {}, u {}, f {};
    math::rotateCameraBasis({ 1.0f, 0.0f, 0.0f }, { 0.0f, 1.0f, 0.0f }, { 0.0f, 0.0f, 1.0f }, math::degToRad(yawDeg),
                            math::degToRad(pitchDeg), r, u, f);
    cam.right = r;
    cam.up = u;
    cam.fwd = f;
    cam.worldToView = math::buildWorldToView(cam.pos, r, u, f);
    return cam;
}

bool testRingLookupAndFallback()
{
    CameraTracker tracker;
    for (uint32_t f = 100; f < 140; ++f)
        tracker.recordCamera(makeCam(f, static_cast<float>(f), 0.0f));

    CameraConstants found {};
    bool exact = false;
    if (!tracker.findCamera(135, found, &exact) || found.frameId != 135 || !exact)
    {
        std::fprintf(stderr, "failed exact frameId lookup\n");
        return false;
    }

    // Frame 100 was evicted (ring size 32): should fall back to latest (139) with exact=false.
    if (!tracker.findCamera(100, found, &exact) || found.frameId != 139 || exact)
    {
        std::fprintf(stderr, "failed fallback to latest camera (got %u, exact=%d)\n", found.frameId, exact ? 1 : 0);
        return false;
    }

    // Exact pair lookup must return (N-1, N) even when N+1 and N+2 are already queued.
    CameraConstants prev {};
    CameraConstants cur {};
    if (!tracker.findCameraPair(137, prev, cur) || prev.frameId != 136 || cur.frameId != 137)
    {
        std::fprintf(stderr, "findCameraPair(137) failed: got (%u, %u) expected (136, 137)\n", prev.frameId,
                     cur.frameId);
        return false;
    }

    // Missing N-1 (frame 107 is evicted, 108 is oldest present) must fail cleanly.
    if (tracker.findCameraPair(108, prev, cur))
    {
        std::fprintf(stderr, "findCameraPair(108) should fail when frame 107 is evicted\n");
        return false;
    }
    return true;
}

bool testSimulationStartAndMouseWindowClamp()
{
    CameraTracker tracker;
    tracker.recordSimulationStart(42, 100000, 10, -4, true, 77);
    tracker.recordSimulationStart(43, 116667, 15, -2, true, 81);

    uint64_t simTs = 0;
    int64_t mx = 0;
    int64_t my = 0;
    bool hasMouse = false;
    uint64_t mouseSeq = 0;
    if (!tracker.findSimulationStart(42, simTs, &mx, &my, &hasMouse, &mouseSeq) || simTs != 100000 || mx != 10 ||
        my != -4 || !hasMouse || mouseSeq != 77)
    {
        std::fprintf(stderr, "failed simulation start lookup for frame 42\n");
        return false;
    }
    if (tracker.findSimulationStart(999, simTs))
    {
        std::fprintf(stderr, "unexpected simulation start match for unknown frame\n");
        return false;
    }

    // 80ms gap clamped to 25ms window.
    if (CameraTracker::clampMouseWindowStartUs(100000, 180000, 25.0f) != 155000)
    {
        std::fprintf(stderr, "mouse window clamp failed on stale frame timestamp\n");
        return false;
    }
    // 10ms gap preserved within 25ms window.
    if (CameraTracker::clampMouseWindowStartUs(170000, 180000, 25.0f) != 170000)
    {
        std::fprintf(stderr, "mouse window clamp altered in-range timestamp\n");
        return false;
    }
    // Frame timestamp ahead of targetEndUs clamps cleanly to targetEndUs.
    if (CameraTracker::clampMouseWindowStartUs(200000, 180000, 25.0f) != 180000)
    {
        std::fprintf(stderr, "mouse window clamp failed when start > end\n");
        return false;
    }
    return true;
}

bool testMedianTrustCalibrationAndAnchor()
{
    CameraTracker tracker;
    WarpConfig cfg {};
    cfg.autoSensitivity = true;
    cfg.latencyReduction = 1.0f;

    CameraConstants base = makeCam(1, 0.0f, 0.0f);
    CameraConstants target {};
    float yawOut = 0.0f;
    float pitchOut = 0.0f;
    WarpPauseReason pause = WarpPauseReason::None;

    // Untrusted calibration MUST produce 0 deg warp when autoSensitivity=true.
    if (!tracker.computeTargetCamera(base, 50, -30, cfg, target, yawOut, pitchOut, pause) ||
        std::fabs(yawOut) > 1e-4f || std::fabs(pitchOut) > 1e-4f || tracker.isYawTrusted() || tracker.isPitchTrusted())
    {
        std::fprintf(stderr, "expected untrusted calibration to emit 0 deg warp, got (%.3f, %.3f)\n", yawOut, pitchOut);
        return false;
    }

    constexpr float kTrueSens = 0.12f; // deg per count
    float yaw = 0.0f;
    float pitch = 0.0f;
    uint32_t frame = 1;
    CameraConstants prev = makeCam(frame++, yaw, pitch);

    for (int i = 0; i < 10; ++i)
    {
        const int32_t dx = 25;
        yaw += static_cast<float>(dx) * kTrueSens;
        CameraConstants cur = makeCam(frame++, yaw, pitch);
        tracker.updateCalibration(prev, cur, dx, 0);
        prev = cur;
    }

    for (int i = 0; i < 10; ++i)
    {
        const int32_t dy = -20; // negative mouse dy moves camera pitch up (not inverted)
        pitch += static_cast<float>(-dy) * kTrueSens;
        CameraConstants cur = makeCam(frame++, yaw, pitch);
        tracker.updateCalibration(prev, cur, 0, dy);
        prev = cur;
    }

    if (!tracker.isYawTrusted() || !tracker.isPitchTrusted())
    {
        std::fprintf(stderr, "expected both axes to become trusted after 10 consistent samples\n");
        return false;
    }

    const float measYaw = tracker.measuredYawDegPerCount();
    const float measPitch = tracker.measuredPitchDegPerCount();
    if (std::fabs(measYaw - kTrueSens) > kTrueSens * 0.05f)
    {
        std::fprintf(stderr, "yaw sensitivity calibration out of range: got %.5f expected %.5f\n", measYaw, kTrueSens);
        return false;
    }
    if (std::fabs(measPitch - kTrueSens) > kTrueSens * 0.05f || tracker.detectedInvertY())
    {
        std::fprintf(stderr, "pitch sensitivity calibration failed: got %.5f invert=%d\n", measPitch,
                     tracker.detectedInvertY() ? 1 : 0);
        return false;
    }

    // Anchor test: anchorCam at yaw=0, interpolated renderedFrom at yaw=2, mouse turned +50 counts (6 deg from anchor).
    // Full target is 6 deg -> relative to renderedFrom (2 deg) is +4 deg at latencyReduction=1.0, +2 deg at 0.5, 0 at
    // 0.
    const CameraConstants anchor = makeCam(100, 0.0f, 0.0f);
    const CameraConstants mid = makeCam(100, 2.0f, 0.0f);

    cfg.latencyReduction = 0.0f;
    if (!tracker.computeTargetCameraFromAnchor(mid, anchor, 50, 0, cfg, target, yawOut, pitchOut, pause) ||
        std::fabs(yawOut) > 1e-3f)
    {
        std::fprintf(stderr, "anchor warp lr=0.0 failed: got %.3f expected 0.0\n", yawOut);
        return false;
    }

    cfg.latencyReduction = 0.5f;
    if (!tracker.computeTargetCameraFromAnchor(mid, anchor, 50, 0, cfg, target, yawOut, pitchOut, pause) ||
        std::fabs(yawOut - 2.0f) > 0.15f)
    {
        std::fprintf(stderr, "anchor warp lr=0.5 failed: got %.3f expected ~2.0\n", yawOut);
        return false;
    }

    cfg.latencyReduction = 1.0f;
    if (!tracker.computeTargetCameraFromAnchor(mid, anchor, 50, 0, cfg, target, yawOut, pitchOut, pause) ||
        std::fabs(yawOut - 4.0f) > 0.2f)
    {
        std::fprintf(stderr, "anchor warp lr=1.0 failed: got %.3f expected ~4.0\n", yawOut);
        return false;
    }

    // Sudden cutscene turn without mouse input should drop trust.
    for (int i = 0; i < 4; ++i)
    {
        const CameraConstants c0 = makeCam(200 + i * 2, 0.0f, 0.0f);
        const CameraConstants c1 = makeCam(201 + i * 2, 5.0f, 0.0f);
        tracker.updateCalibration(c0, c1, 0, 0);
    }
    if (tracker.isYawTrusted())
    {
        std::fprintf(stderr, "expected yaw trust to drop after uncommanded camera turns\n");
        return false;
    }
    return true;
}

bool testPauseGatingAndAngleClamp()
{
    CameraTracker tracker;
    CameraConstants stillCam = makeCam(10, 0.0f, 0.0f);
    tracker.recordCamera(stillCam);

    // Mouse keeps moving while camera remains still (menu/map open).
    for (int i = 0; i < 4; ++i)
        tracker.updateCalibration(stillCam, stillCam, 40, 0);

    if (!tracker.isPausedDueToStillCamera())
    {
        std::fprintf(stderr, "expected pause gate to trigger when camera is still during mouse motion\n");
        return false;
    }

    WarpConfig cfg {};
    CameraConstants target {};
    float yawOut = 0.0f;
    float pitchOut = 0.0f;
    WarpPauseReason pause = WarpPauseReason::None;
    if (tracker.computeTargetCamera(stillCam, 50, 0, cfg, target, yawOut, pitchOut, pause) ||
        pause != WarpPauseReason::CameraStillDuringMouse)
    {
        std::fprintf(stderr, "computeTargetCamera should pause with CameraStillDuringMouse\n");
        return false;
    }

    // Camera starts turning again -> clears pause.
    CameraConstants turnedCam = makeCam(11, 2.4f, 0.0f);
    tracker.updateCalibration(stillCam, turnedCam, 20, 0);
    if (tracker.isPausedDueToStillCamera())
    {
        std::fprintf(stderr, "pause gate should clear once camera matches mouse motion\n");
        return false;
    }

    // Huge mouse spike should be clamped to maxAngleDeg (10 deg).
    cfg.autoSensitivity = false;
    cfg.sensitivityYawDegPerCount = 0.5f;
    cfg.maxAngleDeg = 10.0f;
    if (!tracker.computeTargetCamera(turnedCam, 100, 0, cfg, target, yawOut, pitchOut, pause) ||
        pause != WarpPauseReason::None)
    {
        std::fprintf(stderr, "computeTargetCamera unexpectedly failed\n");
        return false;
    }
    if (std::fabs(yawOut - 10.0f) > 1e-3f)
    {
        std::fprintf(stderr, "maxAngleDeg clamp failed: got %.3f expected 10.0\n", yawOut);
        return false;
    }
    return true;
}

bool testDuplicateSimulationStartIgnored()
{
    CameraTracker tracker;
    tracker.recordSimulationStart(77, 100000, 10, -5, true, 1);
    tracker.recordSimulationStart(77, 105000, 42, -19, true, 9);

    uint64_t ts = 0;
    int64_t mx = 0;
    int64_t my = 0;
    uint64_t seq = 0;
    bool hasMouse = false;
    if (!tracker.findSimulationStart(77, ts, &mx, &my, &hasMouse, &seq))
    {
        std::fprintf(stderr, "duplicate marker test: expected simulation start entry for frame 77\n");
        return false;
    }
    if (ts != 100000 || mx != 10 || my != -5 || !hasMouse || seq != 1)
    {
        std::fprintf(stderr,
                     "duplicate marker test: expected first sample (100000, 10, -5, seq=1), got (%llu, %lld, %lld, "
                     "seq=%llu)\n",
                     static_cast<unsigned long long>(ts), static_cast<long long>(mx), static_cast<long long>(my),
                     static_cast<unsigned long long>(seq));
        return false;
    }
    return true;
}

bool testEasedThirdPersonCalibrationAndPitchedYaw()
{
    constexpr float kTrueSens = 0.08f;
    CameraTracker tracker;
    float yaw = 0.0f;
    uint32_t frameId = 1;
    CameraConstants prev = makeCam(frameId++, yaw, -35.0f);
    // Feed eased 3rd-person horizontal turns while pitched -35 deg down.
    for (int i = 0; i < 16; ++i)
    {
        const int32_t dx = 25;
        const float ease = (i % 3 == 0) ? 0.85f : ((i % 3 == 1) ? 1.0f : 1.15f);
        yaw += static_cast<float>(dx) * kTrueSens * ease;
        CameraConstants cur = makeCam(frameId++, yaw, -35.0f);
        tracker.updateCalibration(prev, cur, dx, 0);
        prev = cur;
    }
    if (!tracker.isYawTrusted() || std::fabs(tracker.measuredYawDegPerCount() - kTrueSens) > kTrueSens * 0.15f)
    {
        std::fprintf(stderr, "eased pitched yaw calibration failed: trusted=%d meas=%.5f expected=%.5f\n",
                     tracker.isYawTrusted() ? 1 : 0, tracker.measuredYawDegPerCount(), kTrueSens);
        return false;
    }

    // Oscillate pitch with mild easing so both axes lock.
    for (int i = 0; i < 16; ++i)
    {
        const int32_t dy = (i % 2 == 0) ? -20 : 20;
        const float ease = (i % 3 == 0) ? 0.88f : 1.0f;
        const float pitch = -35.0f + ((i % 2 == 0) ? (20.0f * kTrueSens * ease) : 0.0f);
        CameraConstants cur = makeCam(frameId++, yaw, pitch);
        tracker.updateCalibration(prev, cur, 0, dy);
        prev = cur;
    }
    if (!tracker.isPitchTrusted())
    {
        std::fprintf(stderr, "eased pitch calibration failed: pitchTrusted=0\n");
        return false;
    }
    return true;
}

bool testGeneratedFrameCalibrationGuard()
{
    constexpr float kSens = 0.05f;
    CameraTracker tracker;
    WarpConfig cfg {};
    cfg.autoSensitivity = true;
    cfg.latencyReduction = 1.0f;

    const CameraConstants sourceCam = makeCam(10, 0.0f, 0.0f);
    const CameraConstants anchorCam = makeCam(11, 2.0f, 0.0f);
    CameraConstants target {};
    float yawDeg = 0.0f;
    float pitchDeg = 0.0f;
    WarpPauseReason pause = WarpPauseReason::None;

    if (tracker.computeTargetCameraFromAnchor(sourceCam, anchorCam, 10, 0, cfg, target, yawDeg, pitchDeg, pause) ||
        pause != WarpPauseReason::CalibratingSensitivity)
    {
        std::fprintf(stderr, "Expected CalibratingSensitivity with both axes untrusted (pause=%d)\n",
                     static_cast<int>(pause));
        return false;
    }

    float yaw = 0.0f;
    uint32_t frameId = 20;
    CameraConstants prev = makeCam(frameId++, yaw, 0.0f);
    for (int i = 0; i < 12; ++i)
    {
        const int32_t dx = 20;
        yaw += static_cast<float>(dx) * kSens;
        CameraConstants cur = makeCam(frameId++, yaw, 0.0f);
        tracker.updateCalibration(prev, cur, dx, 0);
        prev = cur;
    }
    if (!tracker.isYawTrusted() || tracker.isPitchTrusted())
    {
        std::fprintf(stderr, "Expected yaw trusted and pitch untrusted\n");
        return false;
    }
    if (tracker.computeTargetCameraFromAnchor(sourceCam, anchorCam, 10, 0, cfg, target, yawDeg, pitchDeg, pause) ||
        pause != WarpPauseReason::CalibratingSensitivity)
    {
        std::fprintf(stderr, "Expected CalibratingSensitivity with pitch untrusted (pause=%d)\n",
                     static_cast<int>(pause));
        return false;
    }

    if (!tracker.computeTargetCameraFromAnchor(anchorCam, anchorCam, 10, 0, cfg, target, yawDeg, pitchDeg, pause) ||
        pause != WarpPauseReason::None)
    {
        std::fprintf(stderr, "Expected base frame allowed when yaw trusted\n");
        return false;
    }

    float pitch = 0.0f;
    prev = makeCam(frameId++, yaw, pitch);
    for (int i = 0; i < 12; ++i)
    {
        const int32_t dy = -20;
        pitch += static_cast<float>(-dy) * kSens;
        CameraConstants cur = makeCam(frameId++, yaw, pitch);
        tracker.updateCalibration(prev, cur, 0, dy);
        prev = cur;
    }
    if (!tracker.isPitchTrusted())
    {
        std::fprintf(stderr, "Expected pitch trusted\n");
        return false;
    }
    if (!tracker.computeTargetCameraFromAnchor(sourceCam, anchorCam, 10, 0, cfg, target, yawDeg, pitchDeg, pause) ||
        pause != WarpPauseReason::None)
    {
        std::fprintf(stderr, "Expected generated frame allowed once both axes trusted\n");
        return false;
    }
    return true;
}

bool testFgGateFreshnessAndSkipBuckets()
{
    if (evaluateFgWarpGate(false, true, false, false, false) != WarpPauseReason::None ||
        evaluateFgWarpGate(true, true, true, true, false) != WarpPauseReason::NoLiveMouse ||
        evaluateFgWarpGate(true, true, true, false, true) != WarpPauseReason::CalibratingSensitivity ||
        evaluateFgWarpGate(true, true, false, true, true) != WarpPauseReason::CalibratingSensitivity ||
        evaluateFgWarpGate(true, false, false, false, true) != WarpPauseReason::None ||
        evaluateFgWarpGate(true, true, true, true, true) != WarpPauseReason::None)
    {
        std::fprintf(stderr, "evaluateFgWarpGate truth table failed\n");
        return false;
    }

    if (isTimestampFreshUs(false, 1000000ull, 1000000ull) || !isTimestampFreshUs(true, 1000000ull, 1500000ull) ||
        isTimestampFreshUs(true, 1000000ull, 1500001ull) || isTimestampFreshUs(true, 2000000ull, 1000000ull))
    {
        std::fprintf(stderr, "isTimestampFreshUs failed\n");
        return false;
    }

    WarpStatus st {};
    recordWarpSkip(st, WarpPauseReason::Disabled, WarpSkipBucket::Disabled);
    recordWarpSkip(st, WarpPauseReason::NoPresentMarkers, WarpSkipBucket::NoMarker);
    recordWarpSkip(st, WarpPauseReason::NoDepthBuffer, WarpSkipBucket::NoDepth);
    recordWarpSkip(st, WarpPauseReason::CalibratingSensitivity, WarpSkipBucket::Calibrating);
    recordWarpSkip(st, WarpPauseReason::NoLiveMouse, WarpSkipBucket::NoLiveMouse);
    recordWarpSkip(st, WarpPauseReason::CameraStillDuringMouse, WarpSkipBucket::Still);
    recordWarpSkip(st, WarpPauseReason::NoCameraConstants, WarpSkipBucket::Overflow);
    recordWarpSkip(st, WarpPauseReason::NoCameraConstants, WarpSkipBucket::Camera);
    recordWarpSkip(st, WarpPauseReason::None, WarpSkipBucket::Fence);
    recordWarpSkip(st, WarpPauseReason::InvalidMatrix, WarpSkipBucket::Other);

    if (st.skippedFrames != 10ull || totalBucketedSkips(st) != st.skippedFrames)
    {
        std::fprintf(stderr, "skip bucket invariant failed: skipped=%llu sum=%llu\n",
                     static_cast<unsigned long long>(st.skippedFrames),
                     static_cast<unsigned long long>(totalBucketedSkips(st)));
        return false;
    }
    return true;
}

bool testEasedThirdPersonStartStopReversal()
{
    CameraTracker tracker;
    constexpr float kSens = 0.12f;
    float desiredYaw = 0.0f;
    float desiredPitch = 0.0f;
    float camYaw = 0.0f;
    float camPitch = 0.0f;
    uint32_t frameId = 1;
    CameraConstants prev = makeCam(frameId++, camYaw, camPitch);

    const auto step = [&](int32_t dx, int32_t dy)
    {
        desiredYaw += static_cast<float>(dx) * kSens;
        desiredPitch += static_cast<float>(-dy) * kSens;
        camYaw += 0.55f * (desiredYaw - camYaw);
        camPitch += 0.55f * (desiredPitch - camPitch);
        CameraConstants cur = makeCam(frameId++, camYaw, camPitch);
        tracker.updateCalibration(prev, cur, dx, dy);
        prev = cur;
    };

    // Warm up / calibrate both axes with steady diagonal turns.
    for (int i = 0; i < 20; ++i)
        step(25, -20);

    if (!tracker.isYawTrusted() || !tracker.isPitchTrusted())
    {
        std::fprintf(stderr, "eased 3rd-person test: expected both axes locked after warmup (yaw=%d pitch=%d)\n",
                     tracker.isYawTrusted() ? 1 : 0, tracker.isPitchTrusted() ? 1 : 0);
        return false;
    }

    // Exercise ease-in starts, fast sweeps, sudden stops (3 frames coast-down), and rapid reversals.
    int drops = 0;
    const auto check = [&]()
    {
        if (!tracker.isYawTrusted() || !tracker.isPitchTrusted())
            ++drops;
    };

    for (int cycle = 0; cycle < 4; ++cycle)
    {
        for (int i = 0; i < 5; ++i)
        {
            step(30, -15);
            check();
        }
        for (int i = 0; i < 3; ++i)
        {
            step(0, 0);
            check();
        }
        for (int i = 0; i < 5; ++i)
        {
            step(-35, 18);
            check();
        }
        for (int i = 0; i < 3; ++i)
        {
            step(0, 0);
            check();
        }
    }

    if (drops != 0)
    {
        std::fprintf(stderr, "eased 3rd-person test: expected 0 trust drops across start/stop/reversal, got %d\n",
                     drops);
        return false;
    }

    // Genuine uncommanded cutscene (+5 deg/frame with 0 mouse input for 6 frames) must still drop trust.
    for (int i = 0; i < 6; ++i)
    {
        camYaw += 5.0f;
        CameraConstants cur = makeCam(frameId++, camYaw, camPitch);
        tracker.updateCalibration(prev, cur, 0, 0);
        prev = cur;
    }
    if (tracker.isYawTrusted())
    {
        std::fprintf(stderr, "eased 3rd-person test: expected uncommanded cutscene turn to drop yaw trust\n");
        return false;
    }
    return true;
}

bool testMismatchResetsEasingResidual()
{
    CameraTracker tracker;
    constexpr float kSens = 0.12f;
    float yaw = 0.0f;
    uint32_t frame = 1;
    CameraConstants prev = makeCam(frame++, yaw, 0.0f);

    // Calibrate and push yaw trust well above kTrustOn (trust -> 8 after 14 steady samples).
    for (int i = 0; i < 14; ++i)
    {
        yaw += 25.0f * kSens;
        CameraConstants cur = makeCam(frame++, yaw, 0.0f);
        tracker.updateCalibration(prev, cur, 25, 0);
        prev = cur;
    }
    if (!tracker.isYawTrusted())
    {
        std::fprintf(stderr, "mismatch residual test: expected yaw trusted after warmup\n");
        return false;
    }

    // Build positive lag residual (+2.0 deg): told=3.0 deg, observed=+1.0 deg (trust -> 7).
    yaw += 1.0f;
    CameraConstants lagged = makeCam(frame++, yaw, 0.0f);
    tracker.updateCalibration(prev, lagged, 25, 0);
    prev = lagged;

    // Wrong-sign mismatch cuts trust by kTrustCut (7 -> 4, still trusted) and must reset residual to 0.
    yaw -= 3.0f;
    CameraConstants mismatch = makeCam(frame++, yaw, 0.0f);
    tracker.updateCalibration(prev, mismatch, 25, 0);
    prev = mismatch;
    if (!tracker.isYawTrusted())
    {
        std::fprintf(stderr, "mismatch residual test: expected yaw still trusted after single kTrustCut (7 -> 4)\n");
        return false;
    }

    // Uncommanded +3.0 deg turn must NOT be absorbed by stale easing residual (trust -> 1, untrusted).
    yaw += 3.0f;
    CameraConstants coast = makeCam(frame++, yaw, 0.0f);
    tracker.updateCalibration(prev, coast, 0, 0);
    if (tracker.isYawTrusted())
    {
        std::fprintf(stderr, "mismatch residual test: uncommanded coast survived after wrong-sign mismatch\n");
        return false;
    }
    return true;
}

bool testStretchResetOnUncommandedTurnAndTrustCut()
{
    // 1. Uncommanded counts==0 turn during active stretch must reset stretch rather than poison sensitivity.
    {
        CameraTracker tracker;
        uint32_t frame = 1;
        float yaw = 0.0f;
        CameraConstants prev = makeCam(frame++, yaw, 0.0f);

        for (int cycle = 0; cycle < 6; ++cycle)
        {
            for (int i = 0; i < 3; ++i)
            {
                yaw += 0.1f;
                CameraConstants cur = makeCam(frame++, yaw, 0.0f);
                tracker.updateCalibration(prev, cur, 5, 0);
                prev = cur;
            }
            yaw += 12.0f;
            CameraConstants snap = makeCam(frame++, yaw, 0.0f);
            tracker.updateCalibration(prev, snap, 0, 0);
            prev = snap;
            for (int i = 0; i < 3; ++i)
            {
                yaw += 0.1f;
                CameraConstants cur = makeCam(frame++, yaw, 0.0f);
                tracker.updateCalibration(prev, cur, 5, 0);
                prev = cur;
            }
        }
        if (tracker.measuredYawDegPerCount() > 0.05f || tracker.isYawTrusted())
        {
            std::fprintf(stderr, "stretch uncommanded turn test: poisoned sensitivity=%.5f trusted=%d\n",
                         tracker.measuredYawDegPerCount(), tracker.isYawTrusted() ? 1 : 0);
            return false;
        }
    }

    // 2. Wrong-sign mismatch (trustCut) during active stretch must reset stretch and not poison window.
    {
        CameraTracker tracker;
        uint32_t frame = 1;
        float yaw = 0.0f;
        CameraConstants prev = makeCam(frame++, yaw, 0.0f);

        for (int i = 0; i < 6; ++i)
        {
            yaw += 3.0f;
            CameraConstants cur = makeCam(frame++, yaw, 0.0f);
            tracker.updateCalibration(prev, cur, 25, 0);
            prev = cur;
        }
        if (std::fabs(tracker.measuredYawDegPerCount() - 0.12f) > 0.005f)
        {
            std::fprintf(stderr, "stretch trustCut test: warmup failed (got %.5f)\n", tracker.measuredYawDegPerCount());
            return false;
        }

        for (int cycle = 0; cycle < 9; ++cycle)
        {
            for (int i = 0; i < 3; ++i)
            {
                yaw += 0.6f;
                CameraConstants cur = makeCam(frame++, yaw, 0.0f);
                tracker.updateCalibration(prev, cur, 5, 0);
                prev = cur;
            }
            yaw -= 5.0f;
            CameraConstants bad = makeCam(frame++, yaw, 0.0f);
            tracker.updateCalibration(prev, bad, 5, 0);
            prev = bad;
            for (int i = 0; i < 2; ++i)
            {
                yaw += 0.6f;
                CameraConstants cur = makeCam(frame++, yaw, 0.0f);
                tracker.updateCalibration(prev, cur, 5, 0);
                prev = cur;
            }
        }
        if (std::fabs(tracker.measuredYawDegPerCount() - 0.12f) > 0.01f)
        {
            std::fprintf(stderr, "stretch trustCut test: sensitivity poisoned to %.5f (expected ~0.12)\n",
                         tracker.measuredYawDegPerCount());
            return false;
        }
    }
    return true;
}

bool testCoastOvershootAndPoleClampResidual()
{
    // 1. Coast overshoot must clamp easingResidualDeg to 0 instead of flipping sign.
    {
        CameraTracker tracker;
        uint32_t frame = 1;
        float yaw = 0.0f;
        CameraConstants prev = makeCam(frame++, yaw, 0.0f);

        for (int i = 0; i < 10; ++i)
        {
            yaw += 3.0f;
            CameraConstants cur = makeCam(frame++, yaw, 0.0f);
            tracker.updateCalibration(prev, cur, 25, 0);
            prev = cur;
        }
        for (int i = 0; i < 2; ++i)
        {
            yaw += 1.0f;
            CameraConstants cur = makeCam(frame++, yaw, 0.0f);
            tracker.updateCalibration(prev, cur, 25, 0);
            prev = cur;
        }
        if (!tracker.isYawTrusted())
        {
            std::fprintf(stderr, "coast overshoot test: expected yaw trusted before coast\n");
            return false;
        }
        yaw += 5.5f;
        CameraConstants coast = makeCam(frame++, yaw, 0.0f);
        tracker.updateCalibration(prev, coast, 0, 0);
        prev = coast;
        yaw -= 2.0f;
        CameraConstants opposite = makeCam(frame++, yaw, 0.0f);
        tracker.updateCalibration(prev, opposite, 0, 0);
        if (tracker.isYawTrusted())
        {
            std::fprintf(stderr, "coast overshoot test: opposite snap absorbed by flipped residual\n");
            return false;
        }
    }

    // 2. Pole-clamped stalled pitch axis (angleDeg ~ 0) must not wind up easingResidualDeg to +-12 deg.
    {
        CameraTracker tracker;
        uint32_t frame = 1;
        float yaw = 0.0f;
        float pitch = -40.0f;
        CameraConstants prev = makeCam(frame++, yaw, pitch);

        for (int i = 0; i < 10; ++i)
        {
            pitch += 2.4f;
            CameraConstants cur = makeCam(frame++, yaw, pitch);
            tracker.updateCalibration(prev, cur, 0, -20);
            prev = cur;
        }
        if (!tracker.isPitchTrusted())
        {
            std::fprintf(stderr, "pole clamp test: expected pitch trusted after warmup\n");
            return false;
        }
        for (int i = 0; i < 60; ++i)
        {
            yaw += 3.0f;
            CameraConstants cur = makeCam(frame++, yaw, pitch);
            tracker.updateCalibration(prev, cur, 25, -2);
            prev = cur;
        }
        if (!tracker.isPitchTrusted())
        {
            std::fprintf(stderr, "pole clamp test: expected pitch still trusted at clamp\n");
            return false;
        }
        pitch += 15.0f;
        CameraConstants snap = makeCam(frame++, yaw, pitch);
        tracker.updateCalibration(prev, snap, 0, 0);
        prev = snap;
        for (int i = 0; i < 3; ++i)
        {
            pitch += 1.0f;
            CameraConstants cur = makeCam(frame++, yaw, pitch);
            tracker.updateCalibration(prev, cur, 0, 0);
            prev = cur;
        }
        if (tracker.isPitchTrusted())
        {
            std::fprintf(stderr, "pole clamp test: +15 deg snap was absorbed by wound-up residual\n");
            return false;
        }
    }
    return true;
}

bool testNanCameraVectorsIgnoredInCalibration()
{
    const float nan = std::numeric_limits<float>::quiet_NaN();
    CameraTracker tracker;
    uint32_t frame = 1;
    float yaw = 0.0f;
    CameraConstants prev = makeCam(frame++, yaw, 0.0f);

    // Build an active stretch, inject NaN in fwd and in right/up, then finish calibrating.
    for (int i = 0; i < 3; ++i)
    {
        yaw += 0.6f;
        CameraConstants cur = makeCam(frame++, yaw, 0.0f);
        tracker.updateCalibration(prev, cur, 5, 0);
        prev = cur;
    }

    CameraConstants nanFwd = prev;
    nanFwd.frameId = frame++;
    nanFwd.fwd = { nan, nan, nan };
    tracker.updateCalibration(prev, nanFwd, 5, 0);

    CameraConstants nanBasis = prev;
    nanBasis.frameId = frame++;
    nanBasis.right = { nan, nan, nan };
    nanBasis.up = { nan, nan, nan };
    tracker.updateCalibration(prev, nanBasis, 5, 0);

    for (int i = 0; i < 6 * 6; ++i)
    {
        yaw += 0.6f;
        CameraConstants cur = makeCam(frame++, yaw, 0.0f);
        tracker.updateCalibration(prev, cur, 5, 0);
        prev = cur;
    }

    if (!std::isfinite(tracker.measuredYawDegPerCount()) || std::fabs(tracker.measuredYawDegPerCount() - 0.12f) > 0.01f)
    {
        std::fprintf(stderr, "NaN calibration test failed: measuredYaw=%.5f\n", tracker.measuredYawDegPerCount());
        return false;
    }
    return true;
}

} // namespace

int main()
{
    if (!testRingLookupAndFallback())
        return 1;
    if (!testSimulationStartAndMouseWindowClamp())
        return 1;
    if (!testMedianTrustCalibrationAndAnchor())
        return 1;
    if (!testPauseGatingAndAngleClamp())
        return 1;
    if (!testDuplicateSimulationStartIgnored())
        return 1;
    if (!testEasedThirdPersonCalibrationAndPitchedYaw())
        return 1;
    if (!testGeneratedFrameCalibrationGuard())
        return 1;
    if (!testFgGateFreshnessAndSkipBuckets())
        return 1;
    if (!testEasedThirdPersonStartStopReversal())
        return 1;
    if (!testMismatchResetsEasingResidual())
        return 1;
    if (!testStretchResetOnUncommandedTurnAndTrustCut())
        return 1;
    if (!testCoastOvershootAndPoleClampResidual())
        return 1;
    if (!testNanCameraVectorsIgnoredInCalibration())
        return 1;
    std::printf("test_camera_tracker: all tests passed\n");
    return 0;
}
