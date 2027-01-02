#include "reflex2/camera_tracker.h"
#include "reflex2/engine_policy.h"
#include "reflex2/math.h"

#include <atomic>
#include <cmath>
#include <cstdio>
#include <limits>
#include <thread>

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

bool testHighFpsAndArrivedMenuPause()
{
    CameraConstants stillCam = makeCam(20, 0.0f, 0.0f);
    CameraConstants turnedCam = makeCam(21, 2.0f, 0.0f);

    // 1. High-FPS slow cursor motion: 6 counts/frame * 3 frames = 18 accumulated -> pauses.
    {
        CameraTracker tracker;
        tracker.updateCalibration(stillCam, stillCam, 6, 0);
        tracker.updateCalibration(stillCam, stillCam, 6, 0);
        if (tracker.isPausedDueToStillCamera())
        {
            std::fprintf(stderr, "high-FPS menu pause should not trigger before 3 frames\n");
            return false;
        }
        tracker.updateCalibration(stillCam, stillCam, 6, 0);
        if (!tracker.isPausedDueToStillCamera())
        {
            std::fprintf(stderr, "high-FPS menu pause should trigger after 3 frames with 18 accumulated counts\n");
            return false;
        }
    }

    // 2. Unconsumed arrived-only motion (game stopped consuming WM_INPUT in menu).
    {
        CameraTracker tracker;
        for (int i = 0; i < 3; ++i)
            tracker.updateCalibration(stillCam, stillCam, 0, 0, 8, 0);
        if (!tracker.isPausedDueToStillCamera())
        {
            std::fprintf(stderr, "arrived-only menu pause should trigger when game stops consuming mouse\n");
            return false;
        }
    }

    // 3. 1-2 frames of fast motion followed by camera turn should not false-trigger pause.
    {
        CameraTracker tracker;
        tracker.updateCalibration(stillCam, stillCam, 30, 0);
        tracker.updateCalibration(stillCam, stillCam, 30, 0);
        if (tracker.isPausedDueToStillCamera())
        {
            std::fprintf(stderr, "fast 2-frame burst before camera turn must not false-trigger pause\n");
            return false;
        }
        tracker.updateCalibration(stillCam, turnedCam, 20, 0);
        tracker.updateCalibration(turnedCam, turnedCam, 30, 0);
        if (tracker.isPausedDueToStillCamera())
        {
            std::fprintf(stderr, "streak should have reset on camera turn\n");
            return false;
        }
    }

    return true;
}

bool testAngleCalibrationPath()
{
    CameraTracker tracker;
    constexpr float kTrueSens = 0.11f;
    for (int i = 0; i < 10; ++i)
        tracker.updateCalibrationFromAngles(25.0f * kTrueSens, -20.0f * (-kTrueSens), 25, -20);
    if (!tracker.isYawTrusted() || !tracker.isPitchTrusted())
    {
        std::fprintf(stderr, "angle calibration should trust both axes\n");
        return false;
    }
    if (std::fabs(tracker.signedYawDegPerCount() - kTrueSens) > 0.01f ||
        std::fabs(tracker.signedPitchDegPerCount() - (-kTrueSens)) > 0.01f)
    {
        std::fprintf(stderr, "angle calibration signed sens mismatch: %.4f, %.4f\n", tracker.signedYawDegPerCount(),
                     tracker.signedPitchDegPerCount());
        return false;
    }
    for (int i = 0; i < 3; ++i)
        tracker.updateCalibrationFromAngles(0.0f, 0.0f, 0, 0, 10, 0);
    if (!tracker.isPausedDueToStillCamera())
    {
        std::fprintf(stderr, "angle calibration should trip still-camera menu pause\n");
        return false;
    }
    return true;
}

bool testEasedCameraToleranceAndSmoothFade()
{
    CameraTracker tracker;
    WarpConfig cfg {};
    cfg.autoSensitivity = true;
    cfg.latencyReduction = 1.0f;
    constexpr float kBaseSens = 0.12f;

    // 1. Calibrate and lock yaw axis (trust climbs above kTrustOn).
    float yaw = 0.0f;
    uint32_t frame = 1;
    CameraConstants prev = makeCam(frame++, yaw, 0.0f);
    for (int i = 0; i < 12; ++i)
    {
        const int32_t dx = 25;
        yaw += static_cast<float>(dx) * kBaseSens;
        CameraConstants cur = makeCam(frame++, yaw, 0.0f);
        tracker.updateCalibration(prev, cur, dx, 0);
        prev = cur;
    }
    if (!tracker.isYawTrusted())
    {
        std::fprintf(stderr, "eased camera test: expected yaw to lock after 12 samples\n");
        return false;
    }

    // 2. Eased +/-30% same-sign frames must keep locked axis trusted without snapping off.
    for (int i = 0; i < 10; ++i)
    {
        const int32_t dx = 25;
        const float factor = (i % 2 == 0) ? 0.70f : 1.30f;
        yaw += static_cast<float>(dx) * kBaseSens * factor;
        CameraConstants cur = makeCam(frame++, yaw, 0.0f);
        tracker.updateCalibration(prev, cur, dx, 0);
        prev = cur;
    }
    if (!tracker.isYawTrusted())
    {
        std::fprintf(stderr, "eased camera test: expected +/-30%% eased same-sign turns to keep yaw trusted\n");
        return false;
    }

    // 3. Partial trust fade: drop trust partially with opposite-sign shock frames so 0 < trust < kTrustOn
    //    and verify warp scales smoothly between 0 and full magnitude rather than snapping to 0.
    // First confirm at least one uncommanded turn drops trust cleanly below max, then probe until partial.
    bool sawPartialFade = false;
    CameraConstants target {};
    float yawOut = 0.0f;
    float pitchOut = 0.0f;
    WarpPauseReason pause = WarpPauseReason::None;
    for (int i = 0; i < 6; ++i)
    {
        const CameraConstants c0 = makeCam(frame++, 0.0f, 0.0f);
        const CameraConstants c1 = makeCam(frame++, 5.0f, 0.0f);
        tracker.updateCalibration(c0, c1, 0, 0);
        if (!tracker.isYawTrusted())
        {
            if (tracker.computeTargetCamera(c0, 20, 0, cfg, target, yawOut, pitchOut, pause))
            {
                const float fullYaw = 20.0f * tracker.measuredYawDegPerCount();
                if (yawOut > 1e-4f && yawOut < fullYaw - 1e-4f)
                    sawPartialFade = true;
            }
        }
    }
    if (tracker.isYawTrusted())
    {
        std::fprintf(stderr, "eased camera test: expected uncommanded cutscene turns to drop trust\n");
        return false;
    }
    // Now test fresh partial-trust fade explicitly: trust reaches 1..2 on a fresh opposite-sign cut from kTrustOn.
    if (!sawPartialFade)
    {
        CameraTracker fadeTracker;
        for (int i = 0; i < 10; ++i)
            fadeTracker.updateCalibrationFromAngles(25.0f * kBaseSens, 0.0f, 25, 0);
        // Trust after 6th sample (known=true): 0, 7th: 1, 8th: 2, 9th: 3 (kTrustOn), 10th: 4.
        // One opposite-sign cut of 3 leaves trust=1 (partial fade).
        fadeTracker.updateCalibrationFromAngles(-4.0f, 0.0f, 25, 0);
        CameraConstants c = makeCam(500, 0.0f, 0.0f);
        fadeTracker.computeTargetCamera(c, 20, 0, cfg, target, yawOut, pitchOut, pause);
        const float fullYaw = 20.0f * fadeTracker.measuredYawDegPerCount();
        if (fadeTracker.isYawTrusted() || yawOut <= 1e-4f || yawOut >= fullYaw - 1e-4f)
        {
            std::fprintf(stderr,
                         "eased camera test: expected partial trust fade between 0 and %.4f, got %.4f (trusted=%d)\n",
                         fullYaw, yawOut, fadeTracker.isYawTrusted() ? 1 : 0);
            return false;
        }
    }
    // Ensure repeated opposite-sign frames drop trust all the way to 0 (0 deg warp).
    for (int i = 0; i < 6; ++i)
        tracker.updateCalibrationFromAngles(-5.0f, 0.0f, 25, 0);
    if (!tracker.computeTargetCamera(makeCam(600, 0.0f, 0.0f), 20, 0, cfg, target, yawOut, pitchOut, pause) ||
        std::fabs(yawOut) > 1e-4f)
    {
        std::fprintf(stderr, "eased camera test: expected zero warp after trust drops to 0, got %.4f\n", yawOut);
        return false;
    }
    return true;
}

bool testOrbitPivotAndFovScaling()
{
    CameraTracker tracker;
    constexpr float kTruePivot = 3.6f;
    CameraConstants prev {};
    for (int i = 0; i < 12; ++i)
    {
        const float yawDeg = static_cast<float>(i) * 3.0f;
        CameraConstants c = makeCam(static_cast<uint32_t>(100 + i), yawDeg, 0.0f);
        // Camera orbits at radius kTruePivot around origin.
        c.pos = { -c.fwd.x * kTruePivot, -c.fwd.y * kTruePivot, -c.fwd.z * kTruePivot };
        if (i > 0)
            tracker.updateCalibration(prev, c, 25, 0);
        prev = c;
    }
    if (tracker.pivotSampleCount() < 5 || std::fabs(tracker.estimatedPivotDistance() - kTruePivot) > 0.2f)
    {
        std::fprintf(stderr, "orbit pivot test failed: samples=%u dist=%.3f expected %.3f\n",
                     tracker.pivotSampleCount(), tracker.estimatedPivotDistance(), kTruePivot);
        return false;
    }

    // FOV-scaled max angle: narrow ~45 deg hFOV halves 10 deg cap to ~5 deg.
    WarpConfig cfg {};
    cfg.maxAngleDeg = 10.0f;
    cfg.fovScaledMaxAngle = true;
    CameraConstants narrow = makeCam(200, 0.0f, 0.0f);
    narrow.viewToClip.m[0] = 1.0f / std::tan(math::degToRad(22.5f)); // 45 deg hFOV
    const float narrowCap = CameraTracker::effectiveMaxAngleDeg(narrow, cfg, 1.0f);
    if (std::fabs(narrowCap - 5.0f) > 0.1f)
    {
        std::fprintf(stderr, "FOV-scaled max angle failed: got %.3f expected 5.0\n", narrowCap);
        return false;
    }
    // Reversal scale reduces cap further.
    const float revCap = CameraTracker::effectiveMaxAngleDeg(narrow, cfg, 0.5f);
    if (std::fabs(revCap - 2.5f) > 0.1f)
    {
        std::fprintf(stderr, "reversal-scaled max angle failed: got %.3f expected 2.5\n", revCap);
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

bool testPitchedYawCalibrationAndAnchor()
{
    constexpr float kTrueSens = 0.12f; // deg per count

    // 1. Calibrate yaw sensitivity while pitched +60 deg up in Y-up LH.
    CameraTracker yTracker;
    float yaw = 0.0f;
    uint32_t frame = 1;
    CameraConstants prev = makeCam(frame++, yaw, 60.0f);
    for (int i = 0; i < 10; ++i)
    {
        const int32_t dx = 25;
        yaw += static_cast<float>(dx) * kTrueSens;
        CameraConstants cur = makeCam(frame++, yaw, 60.0f);
        yTracker.updateCalibration(prev, cur, dx, 0);
        prev = cur;
    }
    if (!yTracker.isYawTrusted() || std::fabs(yTracker.measuredYawDegPerCount() - kTrueSens) > kTrueSens * 0.02f)
    {
        std::fprintf(stderr, "Y-up +60 deg yaw calibration failed: trusted=%d meas=%.5f expected=%.5f\n",
                     yTracker.isYawTrusted() ? 1 : 0, yTracker.measuredYawDegPerCount(), kTrueSens);
        return false;
    }

    // 2. Anchor warp at +60 deg pitch: calibrate pitch as well (generated frames require both axes trusted),
    //    then verify anchor yaw 0, renderedFrom yaw 2, mouse +50 counts -> 6 deg target.
    prev = makeCam(frame++, yaw, 60.0f);
    for (int i = 0; i < 10; ++i)
    {
        // Oscillate pitch around 60 deg so all samples stay well away from the zenith clamp.
        const int32_t stepDy = (i % 2 == 0) ? -20 : 20;
        const float stepPitch = 60.0f + ((i % 2 == 0) ? (20.0f * kTrueSens) : 0.0f);
        CameraConstants cur = makeCam(frame++, yaw, stepPitch);
        yTracker.updateCalibration(prev, cur, 0, stepDy);
        prev = cur;
    }
    if (!yTracker.isPitchTrusted())
    {
        std::fprintf(stderr, "Y-up +60 deg pitch calibration failed: trusted=%d\n", yTracker.isPitchTrusted() ? 1 : 0);
        return false;
    }
    WarpConfig cfg {};
    cfg.autoSensitivity = true;
    cfg.latencyReduction = 1.0f;
    const CameraConstants anchor = makeCam(100, 0.0f, 60.0f);
    const CameraConstants mid = makeCam(100, 2.0f, 60.0f);
    const CameraConstants expectedFull = makeCam(100, 6.0f, 60.0f);
    CameraConstants target {};
    float yawOut = 0.0f;
    float pitchOut = 0.0f;
    WarpPauseReason pause = WarpPauseReason::None;
    if (!yTracker.computeTargetCameraFromAnchor(mid, anchor, 50, 0, cfg, target, yawOut, pitchOut, pause) ||
        std::fabs(yawOut - 4.0f) > 0.2f ||
        math::vec3Dot(math::vec3Normalize(target.fwd), math::vec3Normalize(expectedFull.fwd)) < 0.9999f)
    {
        std::fprintf(stderr, "Y-up +60 deg anchor warp failed: yawOut=%.4f pitchOut=%.4f dot=%.6f\n", yawOut, pitchOut,
                     math::vec3Dot(math::vec3Normalize(target.fwd), math::vec3Normalize(expectedFull.fwd)));
        return false;
    }

    // 3. Calibrate yaw sensitivity while pitched +60 deg up in Z-up RH (Cyberpunk-style).
    CameraTracker zTracker;
    auto makeZCam = [](uint32_t id, float yawDeg, float pitchDeg)
    {
        CameraConstants c {};
        c.valid = true;
        c.frameId = id;
        c.fovYRad = math::degToRad(75.0f);
        math::rotateCameraBasis({ 0.0f, -1.0f, 0.0f }, { 0.0f, 0.0f, 1.0f }, { 1.0f, 0.0f, 0.0f },
                                math::degToRad(yawDeg), math::degToRad(pitchDeg), c.right, c.up, c.fwd);
        c.worldToView = math::buildWorldToView(c.pos, c.right, c.up, c.fwd);
        return c;
    };
    float zYaw = 0.0f;
    uint32_t zFrame = 1;
    CameraConstants zPrev = makeZCam(zFrame++, zYaw, 60.0f);
    for (int i = 0; i < 10; ++i)
    {
        const int32_t dx = 25;
        zYaw += static_cast<float>(dx) * kTrueSens;
        CameraConstants zCur = makeZCam(zFrame++, zYaw, 60.0f);
        zTracker.updateCalibration(zPrev, zCur, dx, 0);
        zPrev = zCur;
    }
    if (!zTracker.isYawTrusted() || std::fabs(zTracker.measuredYawDegPerCount() - kTrueSens) > kTrueSens * 0.02f)
    {
        std::fprintf(stderr, "Z-up +60 deg yaw calibration failed: trusted=%d meas=%.5f expected=%.5f\n",
                     zTracker.isYawTrusted() ? 1 : 0, zTracker.measuredYawDegPerCount(), kTrueSens);
        return false;
    }

    // 4. Learned Y-up worldUpHint (after multi-frame non-steep confirmation) preserves accurate yaw
    //    calibration when later pitched -60 deg down.
    CameraTracker hintTracker;
    hintTracker.recordCamera(makeCam(1, 0.0f, 0.0f));
    hintTracker.recordCamera(makeCam(2, 0.0f, 0.0f));
    hintTracker.recordCamera(makeCam(3, 0.0f, 0.0f));
    float dYaw = 0.0f;
    uint32_t dFrame = 4;
    CameraConstants dPrev = makeCam(dFrame++, dYaw, -60.0f);
    for (int i = 0; i < 10; ++i)
    {
        const int32_t dx = 25;
        dYaw += static_cast<float>(dx) * kTrueSens;
        CameraConstants dCur = makeCam(dFrame++, dYaw, -60.0f);
        hintTracker.updateCalibration(dPrev, dCur, dx, 0);
        dPrev = dCur;
    }
    if (!hintTracker.isYawTrusted() || std::fabs(hintTracker.measuredYawDegPerCount() - kTrueSens) > kTrueSens * 0.02f)
    {
        std::fprintf(stderr, "Y-up -60 deg hinted yaw calibration failed: trusted=%d meas=%.5f expected=%.5f\n",
                     hintTracker.isYawTrusted() ? 1 : 0, hintTracker.measuredYawDegPerCount(), kTrueSens);
        return false;
    }
    return true;
}

bool testUniversalMenuPauseRecovery()
{
    CameraTracker tracker;
    WarpConfig cfg;
    cfg.autoSensitivity = true;
    cfg.skipWhenCameraStill = true;

    const CameraConstants cam = makeCam(1, 0.0f, 0.0f);
    for (int i = 0; i < 6; ++i)
        tracker.updateCalibrationFromAngles(0.0f, 0.0f, 15, 0, 15, 0, 16000);

    CameraConstants target {};
    float yawDeg = 0.0f;
    float pitchDeg = 0.0f;
    WarpPauseReason pause = WarpPauseReason::None;
    if (tracker.computeTargetCameraFromAnchor(cam, cam, 15, 0, cfg, target, yawDeg, pitchDeg, pause) ||
        pause != WarpPauseReason::CameraStillDuringMouse)
    {
        std::fprintf(stderr, "Expected CameraStillDuringMouse pause after still MV-probe samples (pause=%d)\n",
                     static_cast<int>(pause));
        return false;
    }

    // Subsequent MV probe reporting real camera motion must immediately clear the pause state.
    tracker.updateCalibrationFromAngles(1.5f, 0.0f, 15, 0, 15, 0, 16000);
    if (!tracker.computeTargetCameraFromAnchor(cam, cam, 15, 0, cfg, target, yawDeg, pitchDeg, pause) ||
        pause != WarpPauseReason::None)
    {
        std::fprintf(stderr, "Expected CameraStillDuringMouse to clear after moving MV-probe sample (pause=%d)\n",
                     static_cast<int>(pause));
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

    // Neither axis trusted -> generated frame must be rejected with CalibratingSensitivity.
    if (tracker.computeTargetCameraFromAnchor(sourceCam, anchorCam, 10, 0, cfg, target, yawDeg, pitchDeg, pause) ||
        pause != WarpPauseReason::CalibratingSensitivity)
    {
        std::fprintf(stderr, "Expected CalibratingSensitivity with both axes untrusted (pause=%d)\n",
                     static_cast<int>(pause));
        return false;
    }

    // Calibrate only yaw (horizontal panning like TLOU2) -> pitch still untrusted, generated frame must remain blocked.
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
        std::fprintf(stderr, "Expected yaw trusted and pitch untrusted (yaw=%d pitch=%d)\n",
                     tracker.isYawTrusted() ? 1 : 0, tracker.isPitchTrusted() ? 1 : 0);
        return false;
    }
    if (tracker.computeTargetCameraFromAnchor(sourceCam, anchorCam, 10, 0, cfg, target, yawDeg, pitchDeg, pause) ||
        pause != WarpPauseReason::CalibratingSensitivity)
    {
        std::fprintf(stderr, "Expected CalibratingSensitivity with pitch still untrusted (pause=%d)\n",
                     static_cast<int>(pause));
        return false;
    }

    // Base frame (source == anchor) is still allowed at CameraTracker level when not FG-gated.
    if (!tracker.computeTargetCameraFromAnchor(anchorCam, anchorCam, 10, 0, cfg, target, yawDeg, pitchDeg, pause) ||
        pause != WarpPauseReason::None)
    {
        std::fprintf(stderr, "Expected base frame allowed when yaw trusted (pause=%d)\n", static_cast<int>(pause));
        return false;
    }

    // Manual sensitivity bypasses calibration guard on generated frames.
    WarpConfig manualCfg = cfg;
    manualCfg.autoSensitivity = false;
    if (!tracker.computeTargetCameraFromAnchor(sourceCam, anchorCam, 10, 0, manualCfg, target, yawDeg, pitchDeg,
                                               pause) ||
        pause != WarpPauseReason::None)
    {
        std::fprintf(stderr, "Expected generated frame allowed with autoSensitivity=false (pause=%d)\n",
                     static_cast<int>(pause));
        return false;
    }

    // Now calibrate pitch -> both axes trusted, generated frame must be allowed.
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
    if (!tracker.isYawTrusted() || !tracker.isPitchTrusted())
    {
        std::fprintf(stderr, "Expected both axes trusted (yaw=%d pitch=%d)\n", tracker.isYawTrusted() ? 1 : 0,
                     tracker.isPitchTrusted() ? 1 : 0);
        return false;
    }
    if (!tracker.computeTargetCameraFromAnchor(sourceCam, anchorCam, 10, 0, cfg, target, yawDeg, pitchDeg, pause) ||
        pause != WarpPauseReason::None)
    {
        std::fprintf(stderr, "Expected generated frame allowed once both axes trusted (pause=%d)\n",
                     static_cast<int>(pause));
        return false;
    }
    return true;
}

bool testFgGateFreshnessAutoAndSkipBuckets()
{
    // All-or-nothing FG gate
    if (evaluateFgWarpGate(false, true, false, false, false) != WarpPauseReason::None)
    {
        std::fprintf(stderr, "Non-FG should not be blocked by FG gate\n");
        return false;
    }
    if (evaluateFgWarpGate(true, true, true, true, false) != WarpPauseReason::NoLiveMouse)
    {
        std::fprintf(stderr, "FG without live mouse must return NoLiveMouse\n");
        return false;
    }
    if (evaluateFgWarpGate(true, true, true, false, true) != WarpPauseReason::CalibratingSensitivity ||
        evaluateFgWarpGate(true, true, false, true, true) != WarpPauseReason::CalibratingSensitivity)
    {
        std::fprintf(stderr, "FG with autoSensitivity and untrusted axis must return CalibratingSensitivity\n");
        return false;
    }
    if (evaluateFgWarpGate(true, false, false, false, true) != WarpPauseReason::None ||
        evaluateFgWarpGate(true, true, true, true, true) != WarpPauseReason::None)
    {
        std::fprintf(stderr, "FG gate should allow when calibrated or manual sensitivity with live mouse\n");
        return false;
    }

    // Time-based freshness window (500 ms default)
    if (isTimestampFreshUs(false, 1000000ull, 1000000ull))
    {
        std::fprintf(stderr, "Unseen timestamp must not be fresh\n");
        return false;
    }
    if (!isTimestampFreshUs(true, 1000000ull, 1500000ull))
    {
        std::fprintf(stderr, "Exact boundary 500ms timestamp should be fresh\n");
        return false;
    }
    if (isTimestampFreshUs(true, 1000000ull, 1500001ull))
    {
        std::fprintf(stderr, "500ms+1us timestamp must be expired\n");
        return false;
    }
    if (isTimestampFreshUs(true, 2000000ull, 1000000ull))
    {
        std::fprintf(stderr, "Future timestamp must not be fresh\n");
        return false;
    }

    // Auto camera source selection
    if (!shouldPreferStreamlineAuto(true, true, true, true) || shouldPreferStreamlineAuto(true, false, true, true) ||
        shouldPreferStreamlineAuto(true, true, false, true) || shouldPreferStreamlineAuto(false, true, true, true) ||
        !shouldPreferStreamlineAuto(true, false, false, false))
    {
        std::fprintf(stderr, "shouldPreferStreamlineAuto truth table mismatch\n");
        return false;
    }

    // Skip bucket accounting invariant
    WarpStatus st {};
    recordWarpSkip(st, WarpPauseReason::Disabled, WarpSkipBucket::Disabled);
    recordWarpSkip(st, WarpPauseReason::NoPresentMarkers, WarpSkipBucket::NoMarker);
    recordWarpSkip(st, WarpPauseReason::NoDepthBuffer, WarpSkipBucket::NoDepth);
    recordWarpSkip(st, WarpPauseReason::CalibratingSensitivity, WarpSkipBucket::Calibrating);
    recordWarpSkip(st, WarpPauseReason::NoLiveMouse, WarpSkipBucket::NoLiveMouse);
    recordWarpSkip(st, WarpPauseReason::CameraStillDuringMouse, WarpSkipBucket::Still);
    recordWarpSkip(st, WarpPauseReason::CursorVisible, WarpSkipBucket::Cursor);
    recordWarpSkip(st, WarpPauseReason::NoCameraConstants, WarpSkipBucket::Overflow);
    recordWarpSkip(st, WarpPauseReason::NoCameraConstants, WarpSkipBucket::Camera);
    recordWarpSkip(st, WarpPauseReason::None, WarpSkipBucket::Fence);
    recordWarpSkip(st, WarpPauseReason::InvalidMatrix, WarpSkipBucket::Other);

    if (st.skippedFrames != 11ull || totalBucketedSkips(st) != st.skippedFrames || st.cursorSkips != 1ull ||
        st.stillSkips != 1ull)
    {
        std::fprintf(stderr, "Skip bucket invariant failed: skipped=%llu sum=%llu cursor=%llu still=%llu\n",
                     static_cast<unsigned long long>(st.skippedFrames),
                     static_cast<unsigned long long>(totalBucketedSkips(st)),
                     static_cast<unsigned long long>(st.cursorSkips), static_cast<unsigned long long>(st.stillSkips));
        return false;
    }
    if (std::string(warpPauseReasonName(WarpPauseReason::NoPresentMarkers)) != "NoPresentMarkers" ||
        std::string(warpPauseReasonName(WarpPauseReason::NoDepthBuffer)) != "NoDepthBuffer" ||
        std::string(warpPauseReasonName(WarpPauseReason::CalibratingSensitivity)) != "CalibratingSensitivity" ||
        std::string(warpPauseReasonName(WarpPauseReason::NoLiveMouse)) != "NoLiveMouse" ||
        std::string(warpPauseReasonName(WarpPauseReason::CursorVisible)) != "CursorVisible")
    {
        std::fprintf(stderr, "warpPauseReasonName returned unexpected name\n");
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

    const auto step = [&](int32_t dx, int32_t dy)
    {
        desiredYaw += static_cast<float>(dx) * kSens;
        desiredPitch += static_cast<float>(-dy) * kSens;
        const float nextYaw = camYaw + 0.55f * (desiredYaw - camYaw);
        const float nextPitch = camPitch + 0.55f * (desiredPitch - camPitch);
        tracker.updateCalibrationFromAngles(nextYaw - camYaw, nextPitch - camPitch, dx, dy, dx, dy, 16667ull);
        camYaw = nextYaw;
        camPitch = nextPitch;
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
        tracker.updateCalibrationFromAngles(5.0f, 0.0f, 0, 0, 0, 0, 16667ull);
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

        // 6 frames lock known=true (trust=0), 4 more push trust to 4.
        for (int i = 0; i < 10; ++i)
        {
            yaw += 3.0f;
            CameraConstants cur = makeCam(frame++, yaw, 0.0f);
            tracker.updateCalibration(prev, cur, 25, 0);
            prev = cur;
        }
        // Build +4.0 deg lag residual while keeping trust at kTrustOn (3).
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
        // Coast overshoots +4.0 residual by +1.5 (still <= 4.0*1.35+0.35 = 5.75).
        yaw += 5.5f;
        CameraConstants coast = makeCam(frame++, yaw, 0.0f);
        tracker.updateCalibration(prev, coast, 0, 0);
        prev = coast;
        // Opposite-direction snap (-2.0 deg) must NOT be absorbed by a flipped negative residual.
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
        // Yaw moves normally (bypassing still guard) while pitch stays clamped with small mouse deltas.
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
        // One +15 deg snap (would pass 12*1.35+0.35 = 16.55 if wound up) + three +1.0 deg turns
        // must drop trust from kTrustMax (12) -> 9 -> 6 -> 3 -> 0.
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

bool testPivotRejectsStrafeAndResetsOnStationaryTurn()
{
    // 1. Small lateral strafing (orthogonal to dF, formerly absorbed by +0.01f slack) must not lock pivot.
    {
        CameraTracker tracker;
        float yaw = 0.0f;
        CameraConstants prev = makeCam(1, yaw, 0.0f);
        prev.pos = { 0.0f, 0.0f, 0.0f };
        for (int i = 1; i <= 12; ++i)
        {
            yaw += 3.0f;
            CameraConstants cur = makeCam(static_cast<uint32_t>(i + 1), yaw, 0.0f);
            // Move strictly forward/back (nearly orthogonal to dF for small yaw turns) with small magnitude.
            cur.pos = { 0.0f, 0.0f, 0.05f * static_cast<float>(i) };
            tracker.updateCalibration(prev, cur, 25, 0);
            prev = cur;
        }
        if (tracker.pivotSampleCount() != 0 || tracker.estimatedPivotDistance() != 0.0f)
        {
            std::fprintf(stderr, "pivot strafe test failed: samples=%u dist=%.3f expected 0\n",
                         tracker.pivotSampleCount(), tracker.estimatedPivotDistance());
            return false;
        }
    }

    // 2. Wildly inconsistent orbit radii must fail IQR check and publish 0.0f.
    {
        CameraTracker tracker;
        CameraConstants prev {};
        for (int i = 0; i < 10; ++i)
        {
            const float radius = (i % 2 == 0) ? 1.5f : 6.0f;
            CameraConstants c = makeCam(static_cast<uint32_t>(10 + i), static_cast<float>(i) * 3.0f, 0.0f);
            c.pos = { -c.fwd.x * radius, -c.fwd.y * radius, -c.fwd.z * radius };
            if (i > 0)
            {
                CameraConstants p = makeCam(static_cast<uint32_t>(9 + i), static_cast<float>(i - 1) * 3.0f, 0.0f);
                p.pos = { -p.fwd.x * radius, -p.fwd.y * radius, -p.fwd.z * radius };
                tracker.updateCalibration(p, c, 25, 0);
            }
            prev = c;
        }
        (void) prev;
        if (tracker.estimatedPivotDistance() != 0.0f)
        {
            std::fprintf(stderr, "pivot IQR test failed: expected 0 for inconsistent radii, got %.3f\n",
                         tracker.estimatedPivotDistance());
            return false;
        }
    }

    // 3. Valid orbit lock must reset after sustained pure rotation (dP2 < 1e-6f).
    {
        CameraTracker tracker;
        constexpr float kTruePivot = 3.6f;
        CameraConstants prev {};
        uint32_t frame = 100;
        for (int i = 0; i < 10; ++i)
        {
            CameraConstants c = makeCam(frame++, static_cast<float>(i) * 3.0f, 0.0f);
            c.pos = { -c.fwd.x * kTruePivot, -c.fwd.y * kTruePivot, -c.fwd.z * kTruePivot };
            if (i > 0)
                tracker.updateCalibration(prev, c, 25, 0);
            prev = c;
        }
        if (tracker.estimatedPivotDistance() <= 0.0f)
        {
            std::fprintf(stderr, "pivot stationary reset test: warmup failed to lock\n");
            return false;
        }

        const Vec3 fixedPos = prev.pos;
        for (int i = 0; i < 6; ++i)
        {
            CameraConstants c = makeCam(frame++, 30.0f + static_cast<float>(i + 1) * 3.0f, 0.0f);
            c.pos = fixedPos;
            tracker.updateCalibration(prev, c, 25, 0);
            prev = c;
        }
        if (tracker.pivotSampleCount() != 0 || tracker.estimatedPivotDistance() != 0.0f)
        {
            std::fprintf(stderr, "pivot stationary reset test failed: samples=%u dist=%.3f expected 0\n",
                         tracker.pivotSampleCount(), tracker.estimatedPivotDistance());
            return false;
        }
    }
    return true;
}

bool testWorldUpMultiFrameConfirmation()
{
    constexpr float kTrueSens = 0.12f;

    // 1. Steep Y-up -60 deg oscillating near yaw=0 (where |r.z| < 0.15 so a single frame is ambiguous)
    //    without prior confirmation must keep local-frame fallback (~0.06 deg/count), NOT misclassify
    //    as Z-up (which would collapse yaw deltas to ~0 deg).
    {
        CameraTracker tracker;
        uint32_t frame = 1;
        CameraConstants prev = makeCam(frame++, 0.0f, -60.0f);
        for (int i = 0; i < 10; ++i)
        {
            const int32_t dx = (i % 2 == 0) ? 25 : -25;
            const float nextYaw = (i % 2 == 0) ? (25.0f * kTrueSens) : 0.0f;
            CameraConstants cur = makeCam(frame++, nextYaw, -60.0f);
            tracker.updateCalibration(prev, cur, dx, 0);
            prev = cur;
        }
        const float expectedLocal = kTrueSens * 0.5f; // cos(-60 deg)
        if (std::fabs(tracker.measuredYawDegPerCount() - expectedLocal) > 0.01f)
        {
            std::fprintf(stderr, "steep Y-up -60 deg without hint did not stay local-frame: got %.5f expected ~%.5f\n",
                         tracker.measuredYawDegPerCount(), expectedLocal);
            return false;
        }
    }

    // 2. Single level Y-up frame is not enough to confirm worldUpHint_.
    {
        CameraTracker tracker;
        tracker.recordCamera(makeCam(1, 0.0f, 0.0f));
        uint32_t frame = 2;
        CameraConstants prev = makeCam(frame++, 0.0f, -60.0f);
        for (int i = 0; i < 10; ++i)
        {
            const int32_t dx = (i % 2 == 0) ? 25 : -25;
            const float nextYaw = (i % 2 == 0) ? (25.0f * kTrueSens) : 0.0f;
            CameraConstants cur = makeCam(frame++, nextYaw, -60.0f);
            tracker.updateCalibration(prev, cur, dx, 0);
            prev = cur;
        }
        const float expectedLocal = kTrueSens * 0.5f;
        if (std::fabs(tracker.measuredYawDegPerCount() - expectedLocal) > 0.01f)
        {
            std::fprintf(stderr, "single level frame falsely locked worldUpHint: got %.5f expected ~%.5f\n",
                         tracker.measuredYawDegPerCount(), expectedLocal);
            return false;
        }
    }

    // 3. One steep -70 deg Y-up spawn frame followed by 4 level Y-up frames must confirm Y-up majority vote.
    {
        CameraTracker tracker;
        tracker.recordCamera(makeCam(1, 0.0f, -70.0f));
        for (uint32_t f = 2; f <= 5; ++f)
            tracker.recordCamera(makeCam(f, 0.0f, 0.0f));

        uint32_t frame = 6;
        CameraConstants prev = makeCam(frame++, 0.0f, -60.0f);
        for (int i = 0; i < 10; ++i)
        {
            const int32_t dx = (i % 2 == 0) ? 25 : -25;
            const float nextYaw = (i % 2 == 0) ? (25.0f * kTrueSens) : 0.0f;
            CameraConstants cur = makeCam(frame++, nextYaw, -60.0f);
            tracker.updateCalibration(prev, cur, dx, 0);
            prev = cur;
        }
        if (!tracker.isYawTrusted() || std::fabs(tracker.measuredYawDegPerCount() - kTrueSens) > 0.005f)
        {
            std::fprintf(stderr, "majority-vote Y-up recovery failed: trusted=%d meas=%.5f expected %.5f\n",
                         tracker.isYawTrusted() ? 1 : 0, tracker.measuredYawDegPerCount(), kTrueSens);
            return false;
        }
    }

    // 4. Symmetric Z-up confirmation: 3 level Z-up frames confirm Z-up for -60 deg pitch facing +Y.
    {
        auto makeZCam = [](uint32_t id, float yawDeg, float pitchDeg)
        {
            CameraConstants c {};
            c.valid = true;
            c.frameId = id;
            c.fovYRad = math::degToRad(75.0f);
            math::rotateCameraBasis({ 1.0f, 0.0f, 0.0f }, { 0.0f, 0.0f, 1.0f }, { 0.0f, 1.0f, 0.0f },
                                    math::degToRad(yawDeg), math::degToRad(pitchDeg), c.right, c.up, c.fwd);
            c.worldToView = math::buildWorldToView(c.pos, c.right, c.up, c.fwd);
            return c;
        };

        CameraTracker tracker;
        tracker.recordCamera(makeZCam(1, 0.0f, 0.0f));
        tracker.recordCamera(makeZCam(2, 0.0f, 0.0f));
        tracker.recordCamera(makeZCam(3, 0.0f, 0.0f));
        uint32_t frame = 4;
        CameraConstants prev = makeZCam(frame++, 0.0f, -60.0f);
        for (int i = 0; i < 10; ++i)
        {
            const int32_t dx = (i % 2 == 0) ? 25 : -25;
            const float nextYaw = (i % 2 == 0) ? (25.0f * kTrueSens) : 0.0f;
            CameraConstants cur = makeZCam(frame++, nextYaw, -60.0f);
            tracker.updateCalibration(prev, cur, dx, 0);
            prev = cur;
        }
        if (!tracker.isYawTrusted() || std::fabs(tracker.measuredYawDegPerCount() - kTrueSens) > 0.005f)
        {
            std::fprintf(stderr, "confirmed Z-up -60 deg calibration failed: trusted=%d meas=%.5f expected %.5f\n",
                         tracker.isYawTrusted() ? 1 : 0, tracker.measuredYawDegPerCount(), kTrueSens);
            return false;
        }
    }
    return true;
}

bool testJitteredPoleClampDecaysResidual()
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
        std::fprintf(stderr, "jittered pole clamp test: expected pitch trusted after warmup\n");
        return false;
    }

    // Mouse pushes dy=-20 (told = +2.4 deg, threshold = max(0.05, 0.1 * 2.4) = 0.24 deg) while
    // pitch jitters by +/-0.15 deg (above legacy 0.05 deg cutoff, below proportional decay cutoff).
    for (int i = 0; i < 60; ++i)
    {
        yaw += 3.0f;
        pitch += (i % 2 == 0) ? 0.15f : -0.15f;
        CameraConstants cur = makeCam(frame++, yaw, pitch);
        tracker.updateCalibration(prev, cur, 25, -20);
        prev = cur;
    }

    // Uncommanded +10 deg snap + three +1 deg turns must drop trust (residual decayed toward 0).
    pitch += 10.0f;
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
        std::fprintf(stderr, "jittered pole clamp test: +10 deg snap was absorbed by wound-up residual\n");
        return false;
    }
    return true;
}

bool testFovBucketSwitchRetentionAndLru()
{
    auto makeFovCam = [](uint32_t frameId, float fovDeg, float yawDeg, float pitchDeg)
    {
        CameraConstants c = makeCam(frameId, yawDeg, pitchDeg);
        c.fovYRad = math::degToRad(fovDeg);
        return c;
    };

    const auto calibrateBucket = [&](CameraTracker& tracker, uint32_t& frameId, float fovDeg, float sens)
    {
        float yaw = 0.0f;
        float pitch = 0.0f;
        CameraConstants prev = makeFovCam(frameId++, fovDeg, yaw, pitch);
        for (int i = 0; i < 10; ++i)
        {
            const int32_t dx = 25;
            yaw += static_cast<float>(dx) * sens;
            CameraConstants cur = makeFovCam(frameId++, fovDeg, yaw, pitch);
            tracker.updateCalibration(prev, cur, dx, 0);
            prev = cur;
        }
        for (int i = 0; i < 10; ++i)
        {
            const int32_t dy = -20;
            pitch += static_cast<float>(-dy) * sens;
            CameraConstants cur = makeFovCam(frameId++, fovDeg, yaw, pitch);
            tracker.updateCalibration(prev, cur, 0, dy);
            prev = cur;
        }
    };

    CameraTracker tracker;
    WarpConfig cfg {};
    cfg.autoSensitivity = true;
    cfg.latencyReduction = 1.0f;
    cfg.maxAngleDeg = 45.0f;
    uint32_t frame = 1;

    // 1. Calibrate hip-fire (75 deg vFOV, 0.12 deg/count).
    calibrateBucket(tracker, frame, 75.0f, 0.12f);
    if (!tracker.isYawTrusted() || !tracker.isPitchTrusted() ||
        std::fabs(tracker.measuredYawDegPerCount() - 0.12f) > 0.005f || tracker.cachedFovBucketCount() != 1u)
    {
        std::fprintf(stderr, "FOV bucket test: hip-fire calibration failed (count=%zu yaw=%.4f)\n",
                     tracker.cachedFovBucketCount(), tracker.measuredYawDegPerCount());
        return false;
    }

    // 2. Transient ADS zoom frames (75 -> 60 -> 45) must not allocate buckets and must use smooth
    //    tan(fov/2)-scaled fallback (neither raw hip-fire sens nor a hard 0-warp blackout).
    tracker.updateCalibration(makeFovCam(frame, 75.0f, 0.0f, 0.0f), makeFovCam(frame + 1, 60.0f, 0.0f, 0.0f), 20, 0);
    frame += 2;
    tracker.updateCalibration(makeFovCam(frame, 60.0f, 0.0f, 0.0f), makeFovCam(frame + 1, 45.0f, 0.0f, 0.0f), 20, 0);
    frame += 2;
    if (tracker.cachedFovBucketCount() != 1u || !tracker.isYawTrusted())
    {
        std::fprintf(stderr, "FOV bucket test: zoom transition disturbed hip-fire bucket (count=%zu trusted=%d)\n",
                     tracker.cachedFovBucketCount(), tracker.isYawTrusted() ? 1 : 0);
        return false;
    }
    CameraConstants target {};
    float yawOut = 0.0f;
    float pitchOut = 0.0f;
    WarpPauseReason pause = WarpPauseReason::None;
    const float expectedScaledAdsYaw =
        20.0f * 0.12f * (std::tan(math::degToRad(45.0f) * 0.5f) / std::tan(math::degToRad(75.0f) * 0.5f));
    if (!tracker.computeTargetCamera(makeFovCam(frame++, 45.0f, 0.0f, 0.0f), 20, 0, cfg, target, yawOut, pitchOut,
                                     pause) ||
        std::fabs(yawOut - expectedScaledAdsYaw) > 0.1f)
    {
        std::fprintf(stderr, "FOV bucket test: unseen ADS FOV fallback mismatch (yawOut=%.4f expected ~%.4f)\n", yawOut,
                     expectedScaledAdsYaw);
        return false;
    }

    // 3. Settle and calibrate ADS (45 deg vFOV, 0.06 deg/count).
    calibrateBucket(tracker, frame, 45.0f, 0.06f);
    if (tracker.cachedFovBucketCount() != 2u || !tracker.isYawTrusted() || !tracker.isPitchTrusted() ||
        std::fabs(tracker.measuredYawDegPerCount() - 0.06f) > 0.005f)
    {
        std::fprintf(stderr, "FOV bucket test: ADS calibration failed (count=%zu yaw=%.4f)\n",
                     tracker.cachedFovBucketCount(), tracker.measuredYawDegPerCount());
        return false;
    }

    // 4. Uncommanded cutscene turn in ADS drops ADS trust only — hip-fire stays trusted!
    for (int i = 0; i < 6; ++i)
        tracker.updateCalibration(makeFovCam(frame, 45.0f, 0.0f, 0.0f), makeFovCam(frame + 1, 45.0f, 5.0f, 0.0f), 0, 0),
            frame += 2;
    if (tracker.isYawTrusted())
    {
        std::fprintf(stderr, "FOV bucket test: expected ADS trust to drop on uncommanded turns\n");
        return false;
    }
    // Single settled hip-fire frame switches active bucket back with full retained trust & sensitivity.
    tracker.updateCalibration(makeFovCam(frame, 75.0f, 0.0f, 0.0f), makeFovCam(frame + 1, 75.0f, 2.4f, 0.0f), 20, 0);
    frame += 2;
    if (!tracker.isYawTrusted() || !tracker.isPitchTrusted() ||
        std::fabs(tracker.measuredYawDegPerCount() - 0.12f) > 0.005f)
    {
        std::fprintf(stderr, "FOV bucket test: hip-fire round-trip lost trust (yaw=%d pitch=%d sens=%.4f)\n",
                     tracker.isYawTrusted() ? 1 : 0, tracker.isPitchTrusted() ? 1 : 0,
                     tracker.measuredYawDegPerCount());
        return false;
    }

    // 5. Re-calibrate ADS (45 deg), then add 60 deg & 30 deg -> 4 buckets all retained.
    //    Touch 75 deg so 45 deg is LRU, then add 20 deg -> evicts 45 deg while capping count at 4.
    calibrateBucket(tracker, frame, 45.0f, 0.06f);
    calibrateBucket(tracker, frame, 60.0f, 0.09f);
    calibrateBucket(tracker, frame, 30.0f, 0.04f);
    if (tracker.cachedFovBucketCount() != 4u)
    {
        std::fprintf(stderr, "FOV bucket test: expected 4 cached buckets, got %zu\n", tracker.cachedFovBucketCount());
        return false;
    }
    // Active is 30 deg; check computeTargetCamera resolves 75 deg bucket directly without switching active bucket.
    if (!tracker.computeTargetCamera(makeFovCam(frame++, 75.0f, 0.0f, 0.0f), 20, 0, cfg, target, yawOut, pitchOut,
                                     pause) ||
        std::fabs(yawOut - 2.4f) > 0.15f)
    {
        std::fprintf(stderr, "FOV bucket test: computeTargetCamera picked wrong bucket for 75 deg (yawOut=%.4f)\n",
                     yawOut);
        return false;
    }
    // Refresh 75 deg as MRU via updateCalibration so 45 deg is LRU.
    tracker.updateCalibration(makeFovCam(frame, 75.0f, 0.0f, 0.0f), makeFovCam(frame + 1, 75.0f, 2.4f, 0.0f), 20, 0);
    frame += 2;
    calibrateBucket(tracker, frame, 20.0f, 0.025f);
    if (tracker.cachedFovBucketCount() != 4u)
    {
        std::fprintf(stderr, "FOV bucket test: bucket count exceeded cap of 4 (%zu)\n", tracker.cachedFovBucketCount());
        return false;
    }
    // 45 deg was evicted (LRU) -> gracefully falls back to nearest trusted bucket scaled by tan(fov/2) (~1.2-1.3 deg).
    if (!tracker.computeTargetCamera(makeFovCam(frame++, 45.0f, 0.0f, 0.0f), 20, 0, cfg, target, yawOut, pitchOut,
                                     pause) ||
        yawOut < 0.8f || yawOut > 1.7f)
    {
        std::fprintf(stderr, "FOV bucket test: expected evicted 45 deg bucket smooth fallback ~1.25 deg, got %.4f\n",
                     yawOut);
        return false;
    }
    // 75, 60, 30, 20 deg remain trusted.
    tracker.updateCalibration(makeFovCam(frame, 60.0f, 0.0f, 0.0f), makeFovCam(frame + 1, 60.0f, 1.8f, 0.0f), 20, 0);
    frame += 2;
    if (!tracker.isYawTrusted() || std::fabs(tracker.measuredYawDegPerCount() - 0.09f) > 0.005f)
    {
        std::fprintf(stderr, "FOV bucket test: 60 deg bucket was unexpectedly evicted (trusted=%d sens=%.4f)\n",
                     tracker.isYawTrusted() ? 1 : 0, tracker.measuredYawDegPerCount());
        return false;
    }
    return true;
}

bool testOffAxisPivotRecoveryAndFallback()
{
    auto makeOrbitCam = [](uint32_t frameId, float yawDeg, float pitchDeg, float dist, float lat)
    {
        CameraConstants c = makeCam(frameId, yawDeg, pitchDeg);
        // Pivot at world origin: pos = -dist * fwd - lat * right.
        c.pos = { -c.fwd.x * dist - c.right.x * lat, -c.fwd.y * dist - c.right.y * lat,
                  -c.fwd.z * dist - c.right.z * lat };
        return c;
    };

    // 1. Positive over-the-shoulder offset (D=2.8, S=+0.65).
    {
        CameraTracker tracker;
        CameraConstants prev {};
        for (int i = 0; i < 12; ++i)
        {
            CameraConstants cur =
                makeOrbitCam(static_cast<uint32_t>(10 + i), static_cast<float>(i) * 3.0f, 0.0f, 2.8f, 0.65f);
            if (i > 0)
                tracker.updateCalibration(prev, cur, 25, 0);
            prev = cur;
        }
        if (std::fabs(tracker.estimatedPivotDistance() - 2.8f) > 0.1f ||
            std::fabs(tracker.estimatedPivotLateralOffset() - 0.65f) > 0.1f)
        {
            std::fprintf(stderr, "off-axis pivot (+S) failed: D=%.3f S=%.3f expected (2.8, 0.65)\n",
                         tracker.estimatedPivotDistance(), tracker.estimatedPivotLateralOffset());
            return false;
        }

        // Pure rotation reset must clear BOTH D and S.
        const Vec3 fixedPos = prev.pos;
        for (int i = 0; i < 6; ++i)
        {
            CameraConstants cur =
                makeCam(static_cast<uint32_t>(30 + i), 36.0f + static_cast<float>(i + 1) * 3.0f, 0.0f);
            cur.pos = fixedPos;
            tracker.updateCalibration(prev, cur, 25, 0);
            prev = cur;
        }
        if (tracker.estimatedPivotDistance() != 0.0f || tracker.estimatedPivotLateralOffset() != 0.0f)
        {
            std::fprintf(stderr, "off-axis pivot reset failed: D=%.3f S=%.3f expected (0, 0)\n",
                         tracker.estimatedPivotDistance(), tracker.estimatedPivotLateralOffset());
            return false;
        }
    }

    // 2. Negative over-the-shoulder offset (D=3.2, S=-0.55).
    {
        CameraTracker tracker;
        CameraConstants prev {};
        for (int i = 0; i < 12; ++i)
        {
            CameraConstants cur =
                makeOrbitCam(static_cast<uint32_t>(50 + i), static_cast<float>(i) * 3.0f, 0.0f, 3.2f, -0.55f);
            if (i > 0)
                tracker.updateCalibration(prev, cur, 25, 0);
            prev = cur;
        }
        if (std::fabs(tracker.estimatedPivotDistance() - 3.2f) > 0.1f ||
            std::fabs(tracker.estimatedPivotLateralOffset() - (-0.55f)) > 0.1f)
        {
            std::fprintf(stderr, "off-axis pivot (-S) failed: D=%.3f S=%.3f expected (3.2, -0.55)\n",
                         tracker.estimatedPivotDistance(), tracker.estimatedPivotLateralOffset());
            return false;
        }
    }

    // 3. Pure pitch orbit (dR == 0): ill-conditioned lateral term falls back cleanly to D-only.
    {
        CameraTracker tracker;
        CameraConstants prev {};
        for (int i = 0; i < 12; ++i)
        {
            CameraConstants cur =
                makeOrbitCam(static_cast<uint32_t>(80 + i), 0.0f, -15.0f + static_cast<float>(i) * 2.5f, 3.0f, 0.65f);
            if (i > 0)
                tracker.updateCalibration(prev, cur, 0, -20);
            prev = cur;
        }
        if (std::fabs(tracker.estimatedPivotDistance() - 3.0f) > 0.15f || tracker.estimatedPivotLateralOffset() != 0.0f)
        {
            std::fprintf(stderr, "pure-pitch D-only fallback failed: D=%.3f S=%.3f expected (3.0, 0.0)\n",
                         tracker.estimatedPivotDistance(), tracker.estimatedPivotLateralOffset());
            return false;
        }
    }

    // 4. Small turn (0.4 deg < 0.5 deg): uses D-only fallback and keeps S=0.0f.
    {
        CameraTracker tracker;
        CameraConstants prev {};
        for (int i = 0; i < 12; ++i)
        {
            CameraConstants cur =
                makeOrbitCam(static_cast<uint32_t>(110 + i), static_cast<float>(i) * 0.4f, 0.0f, 3.5f, 0.0f);
            if (i > 0)
                tracker.updateCalibration(prev, cur, 10, 0);
            prev = cur;
        }
        if (std::fabs(tracker.estimatedPivotDistance() - 3.5f) > 0.2f || tracker.estimatedPivotLateralOffset() != 0.0f)
        {
            std::fprintf(stderr, "small-turn D-only fallback failed: D=%.3f S=%.3f expected (3.5, 0.0)\n",
                         tracker.estimatedPivotDistance(), tracker.estimatedPivotLateralOffset());
            return false;
        }
    }

    // 5. Wildly inconsistent lateral offsets with consistent D fail lateral IQR (publish S=0.0f).
    {
        CameraTracker tracker;
        for (int i = 0; i < 10; ++i)
        {
            const float lat = (i % 2 == 0) ? 0.8f : -0.8f;
            const float yaw0 = static_cast<float>(i) * 3.0f;
            const float yaw1 = yaw0 + 3.0f;
            tracker.updateCalibration(makeOrbitCam(static_cast<uint32_t>(140 + i * 2), yaw0, 0.0f, 3.0f, lat),
                                      makeOrbitCam(static_cast<uint32_t>(141 + i * 2), yaw1, 0.0f, 3.0f, lat), 25, 0);
        }
        if (tracker.estimatedPivotLateralOffset() != 0.0f)
        {
            std::fprintf(stderr, "inconsistent lateral offset IQR check failed: got S=%.3f expected 0.0\n",
                         tracker.estimatedPivotLateralOffset());
            return false;
        }
    }

    // 6. FP walk with excessive implied lateral ratio (|S| > 0.75 * D) must be rejected cleanly.
    {
        CameraTracker tracker;
        CameraConstants prev = makeCam(200, 0.0f, 0.0f);
        prev.pos = { 0.0f, 0.0f, 0.0f };
        for (int i = 1; i <= 10; ++i)
        {
            CameraConstants cur = makeCam(static_cast<uint32_t>(200 + i), static_cast<float>(i) * 3.0f, 0.0f);
            // Move forward 0.10 m/frame while turning: implies huge S (~1.9 m) relative to D.
            cur.pos = { 0.0f, 0.0f, 0.10f * static_cast<float>(i) };
            tracker.updateCalibration(prev, cur, 25, 0);
            prev = cur;
        }
        if (tracker.pivotSampleCount() != 0 || tracker.estimatedPivotDistance() != 0.0f ||
            tracker.estimatedPivotLateralOffset() != 0.0f)
        {
            std::fprintf(stderr, "FP off-axis rejection failed: samples=%u D=%.3f S=%.3f expected (0, 0, 0)\n",
                         tracker.pivotSampleCount(), tracker.estimatedPivotDistance(),
                         tracker.estimatedPivotLateralOffset());
            return false;
        }
    }
    return true;
}

bool testPivotConsecutiveStationaryAndDynamicBoom()
{
    auto makeOrbitCam = [](uint32_t frameId, float yawDeg, float pitchDeg, float dist, float lat)
    {
        CameraConstants c = makeCam(frameId, yawDeg, pitchDeg);
        c.pos = { -c.fwd.x * dist - c.right.x * lat, -c.fwd.y * dist - c.right.y * lat,
                  -c.fwd.z * dist - c.right.z * lat };
        return c;
    };

    // 1. Non-consecutive stationary turns interspersed with rejected translating turns must not wipe pivot.
    {
        CameraTracker tracker;
        constexpr float kTruePivot = 3.6f;
        CameraConstants prev {};
        uint32_t frame = 10;
        for (int i = 0; i < 10; ++i)
        {
            CameraConstants cur = makeOrbitCam(frame++, static_cast<float>(i) * 3.0f, 0.0f, kTruePivot, 0.0f);
            if (i > 0)
                tracker.updateCalibration(prev, cur, 25, 0);
            prev = cur;
        }
        if (std::fabs(tracker.estimatedPivotDistance() - kTruePivot) > 0.15f)
        {
            std::fprintf(stderr, "pivot consecutive test: warmup failed (dist=%.3f)\n",
                         tracker.estimatedPivotDistance());
            return false;
        }

        // 3 stationary-turn frames (dP2 == 0).
        const Vec3 fixedPos = prev.pos;
        float yaw = 30.0f;
        for (int i = 0; i < 3; ++i)
        {
            yaw += 3.0f;
            CameraConstants cur = makeCam(frame++, yaw, 0.0f);
            cur.pos = fixedPos;
            tracker.updateCalibration(prev, cur, 25, 0);
            prev = cur;
        }
        // 2 translating/walking turns rejected by residual (dP2 > 1e-6f) -> resets consecutive counter.
        for (int i = 0; i < 2; ++i)
        {
            yaw += 3.0f;
            CameraConstants cur = makeCam(frame++, yaw, 0.0f);
            cur.pos = { fixedPos.x, fixedPos.y, fixedPos.z + 0.12f * static_cast<float>(i + 1) };
            tracker.updateCalibration(prev, cur, 25, 0);
            prev = cur;
        }
        // 3 more stationary-turn frames (dP2 == 0) -> still below 5 consecutive.
        const Vec3 postWalkPos = prev.pos;
        for (int i = 0; i < 3; ++i)
        {
            yaw += 3.0f;
            CameraConstants cur = makeCam(frame++, yaw, 0.0f);
            cur.pos = postWalkPos;
            tracker.updateCalibration(prev, cur, 25, 0);
            prev = cur;
        }
        if (std::fabs(tracker.estimatedPivotDistance() - kTruePivot) > 0.2f)
        {
            std::fprintf(stderr, "pivot consecutive test: non-consecutive stationary frames wiped pivot (dist=%.3f)\n",
                         tracker.estimatedPivotDistance());
            return false;
        }

        // 5 consecutive stationary-turn frames must reset pivot cleanly.
        for (int i = 0; i < 5; ++i)
        {
            yaw += 3.0f;
            CameraConstants cur = makeCam(frame++, yaw, 0.0f);
            cur.pos = postWalkPos;
            tracker.updateCalibration(prev, cur, 25, 0);
            prev = cur;
        }
        if (tracker.pivotSampleCount() != 0 || tracker.estimatedPivotDistance() != 0.0f)
        {
            std::fprintf(stderr,
                         "pivot consecutive test: 5 consecutive stationary frames failed to reset (n=%u d=%.3f)\n",
                         tracker.pivotSampleCount(), tracker.estimatedPivotDistance());
            return false;
        }
    }

    // 2. Dynamic boom transition & shoulder swap: (D=5.5, S=+0.6) -> (D=3.8, S=-0.55).
    {
        CameraTracker tracker;
        uint32_t frame = 100;
        float yaw = 0.0f;
        CameraConstants prev = makeOrbitCam(frame++, yaw, 0.0f, 5.5f, 0.6f);
        for (int i = 0; i < 12; ++i)
        {
            yaw += 3.0f;
            CameraConstants cur = makeOrbitCam(frame++, yaw, 0.0f, 5.5f, 0.6f);
            tracker.updateCalibration(prev, cur, 25, 0);
            prev = cur;
        }
        if (std::fabs(tracker.estimatedPivotDistance() - 5.5f) > 0.15f ||
            std::fabs(tracker.estimatedPivotLateralOffset() - 0.6f) > 0.15f)
        {
            std::fprintf(stderr, "dynamic boom test: initial lock failed (D=%.3f S=%.3f)\n",
                         tracker.estimatedPivotDistance(), tracker.estimatedPivotLateralOffset());
            return false;
        }

        // Feed 6 new pairs at (D=3.8, S=-0.55); once 5 new frames arrive, pivot must stay non-zero and snap.
        for (int i = 0; i < 6; ++i)
        {
            const float y0 = yaw;
            const float y1 = yaw + 3.0f;
            yaw = y1;
            const uint32_t f0 = frame++;
            const uint32_t f1 = frame++;
            tracker.updateCalibration(makeOrbitCam(f0, y0, 0.0f, 3.8f, -0.55f),
                                      makeOrbitCam(f1, y1, 0.0f, 3.8f, -0.55f), 25, 0);
            if (i >= 4 && tracker.estimatedPivotDistance() <= 0.0f)
            {
                std::fprintf(stderr, "dynamic boom test: pivot dropped to 0 at new sample %d\n", i + 1);
                return false;
            }
        }
        if (std::fabs(tracker.estimatedPivotDistance() - 3.8f) > 0.2f ||
            std::fabs(tracker.estimatedPivotLateralOffset() - (-0.55f)) > 0.15f)
        {
            std::fprintf(stderr, "dynamic boom test: did not converge (D=%.3f S=%.3f expected 3.8, -0.55)\n",
                         tracker.estimatedPivotDistance(), tracker.estimatedPivotLateralOffset());
            return false;
        }
    }

    return true;
}

bool testRetainLastGoodSensAcrossTransientDip()
{
    CameraTracker tracker;
    WarpConfig cfg {};
    cfg.autoSensitivity = true;
    cfg.latencyReduction = 1.0f;
    constexpr float kSens = 0.12f;

    // Calibrate both axes right to trust == kTrustOn (3): 6 samples -> known, +3 samples -> trust 3.
    for (int i = 0; i < 9; ++i)
        tracker.updateCalibrationFromAngles(25.0f * kSens, -20.0f * (-kSens), 25, -20);
    if (!tracker.isYawTrusted() || !tracker.isPitchTrusted())
    {
        std::fprintf(stderr, "retain-sens test: warmup failed\n");
        return false;
    }

    // Mild same-sign eased outliers (1.6x) decay yaw trust 3 -> 2 -> 1 -> 0 without contradicting sign/range.
    // Warp output must remain non-zero and monotonically non-increasing across 3 -> 2 -> 1 -> 0 (no upward jump at 0).
    const CameraConstants probeCam = makeCam(49, 0.0f, 0.0f);
    CameraConstants target {};
    float yawOut = 0.0f;
    float pitchOut = 0.0f;
    WarpPauseReason pause = WarpPauseReason::None;
    tracker.computeTargetCamera(probeCam, 25, 0, cfg, target, yawOut, pitchOut, pause);
    float prevYawOut = yawOut;

    for (int step = 0; step < 3; ++step)
    {
        tracker.updateCalibrationFromAngles(25.0f * kSens * 1.6f, -20.0f * (-kSens), 25, -20);
        if (tracker.isYawTrusted() || !tracker.hasUsableYawCalibration())
        {
            std::fprintf(stderr, "retain-sens test: step %d expected dip with usable retained calib (t=%d u=%d)\n",
                         step, tracker.isYawTrusted() ? 1 : 0, tracker.hasUsableYawCalibration() ? 1 : 0);
            return false;
        }
        if (!tracker.computeTargetCamera(probeCam, 25, 0, cfg, target, yawOut, pitchOut, pause) || yawOut <= 0.5f ||
            yawOut > prevYawOut + 1e-4f)
        {
            std::fprintf(stderr, "retain-sens test: non-monotonic warp at step %d: yaw=%.4f prev=%.4f\n", step, yawOut,
                         prevYawOut);
            return false;
        }
        prevYawOut = yawOut;
    }

    // Generated/anchor warp must retain last good sensitivity smoothly instead of hard-failing with Calibrating.
    const CameraConstants sourceCam = makeCam(50, 0.0f, 0.0f);
    const CameraConstants anchorCam = makeCam(51, 2.0f, 0.0f);
    if (!tracker.computeTargetCameraFromAnchor(sourceCam, anchorCam, 25, 0, cfg, target, yawOut, pitchOut, pause) ||
        pause != WarpPauseReason::None || yawOut <= 0.5f)
    {
        std::fprintf(stderr, "retain-sens test: transient trust dip snapped anchor warp off (pause=%d yaw=%.3f)\n",
                     static_cast<int>(pause), yawOut);
        return false;
    }

    // Real opposite-sign contradiction MUST clear retained usability and block generated frames.
    tracker.updateCalibrationFromAngles(-4.0f, 0.0f, 25, 0);
    if (tracker.hasUsableYawCalibration() ||
        tracker.computeTargetCameraFromAnchor(sourceCam, anchorCam, 25, 0, cfg, target, yawOut, pitchOut, pause) ||
        pause != WarpPauseReason::CalibratingSensitivity)
    {
        std::fprintf(stderr, "retain-sens test: opposite-sign contradiction did not block anchor warp (pause=%d)\n",
                     static_cast<int>(pause));
        return false;
    }
    return true;
}

bool testHighDpiAndAdsNoFalseStillPause()
{
    // 1. 1600 DPI / 30cm/360 deg (0.01905 deg/ct) hipfire smooth tracking at 2 cts/frame (0.0381 deg < 0.04 deg).
    {
        CameraTracker tracker;
        constexpr float kSens1600 = 0.01905f;
        for (int i = 0; i < 12; ++i)
            tracker.updateCalibrationFromAngles(40.0f * kSens1600, -40.0f * (-kSens1600), 40, -40);
        if (!tracker.isYawTrusted())
        {
            std::fprintf(stderr, "1600 DPI still-pause test: warmup failed\n");
            return false;
        }
        for (int i = 0; i < 30; ++i)
            tracker.updateCalibrationFromAngles(2.0f * kSens1600, 0.0f, 2, 0, 2, 0, 8333ull);
        if (tracker.isPausedDueToStillCamera())
        {
            std::fprintf(stderr, "1600 DPI 2 cts/frame hipfire falsely triggered CameraStillDuringMouse\n");
            return false;
        }

        // Genuine menu (0 deg camera motion with 20 cts/frame cursor movement) must still pause in 3 frames.
        for (int i = 0; i < 3; ++i)
            tracker.updateCalibrationFromAngles(0.0f, 0.0f, 20, 0, 20, 0, 8333ull);
        if (!tracker.isPausedDueToStillCamera())
        {
            std::fprintf(stderr, "1600 DPI menu failed to trigger CameraStillDuringMouse\n");
            return false;
        }

        // Resuming smooth 2 cts/frame tracking must clear the pause without requiring a >=0.05 deg flick.
        tracker.updateCalibrationFromAngles(2.0f * kSens1600, 0.0f, 2, 0, 2, 0, 8333ull);
        if (tracker.isPausedDueToStillCamera())
        {
            std::fprintf(stderr, "1600 DPI smooth tracking failed to clear menu pause\n");
            return false;
        }
    }

    // 2. 4x ADS scope (0.00476 deg/ct) smooth tracking at 6 cts/frame (0.0286 deg < 0.04 deg).
    {
        CameraTracker tracker;
        constexpr float kSensAds4x = 0.00476f;
        for (int i = 0; i < 12; ++i)
            tracker.updateCalibrationFromAngles(60.0f * kSensAds4x, -60.0f * (-kSensAds4x), 60, -60);
        if (!tracker.isYawTrusted())
        {
            std::fprintf(stderr, "4x ADS still-pause test: warmup failed\n");
            return false;
        }
        for (int i = 0; i < 30; ++i)
            tracker.updateCalibrationFromAngles(6.0f * kSensAds4x, 0.0f, 6, 0, 6, 0, 8333ull);
        if (tracker.isPausedDueToStillCamera())
        {
            std::fprintf(stderr, "4x ADS 6 cts/frame tracking falsely triggered CameraStillDuringMouse\n");
            return false;
        }
    }

    // 3. Uncalibrated newly-settled 4x ADS bucket after calibrated 75 deg hipfire must not false-pause at 6 cts/frame.
    {
        CameraTracker tracker;
        constexpr float kSensHip = 0.01905f;
        constexpr float kSensAds4x = 0.00476f;
        auto makeFovCam = [](uint32_t id, float fovDeg, float yawDeg)
        {
            CameraConstants c = makeCam(id, yawDeg, 0.0f);
            c.fovYRad = math::degToRad(fovDeg);
            return c;
        };
        uint32_t f = 1;
        float yaw = 0.0f;
        CameraConstants prev = makeFovCam(f++, 75.0f, yaw);
        for (int i = 0; i < 12; ++i)
        {
            yaw += 40.0f * kSensHip;
            CameraConstants cur = makeFovCam(f++, 75.0f, yaw);
            tracker.updateCalibration(prev, cur, 40, 0, 40, 0);
            prev = cur;
        }
        // Enter 18.75 deg 4x ADS and immediately track at 6 cts/frame.
        prev = makeFovCam(f++, 18.75f, yaw);
        for (int i = 0; i < 10; ++i)
        {
            yaw += 6.0f * kSensAds4x;
            CameraConstants cur = makeFovCam(f++, 18.75f, yaw);
            tracker.updateCalibration(prev, cur, 6, 0, 6, 0);
            prev = cur;
        }
        if (tracker.isPausedDueToStillCamera())
        {
            std::fprintf(stderr, "uncalibrated new 4x ADS bucket falsely paused at 6 cts/frame\n");
            return false;
        }
    }
    return true;
}

bool testSensitivityDropNoResidualTrustLockAndNoTrustCutPollute()
{
    // 1. 4x sensitivity drop (0.08 -> 0.02 deg/ct, e.g. DPI 800 -> 3200 or slow turret).
    {
        CameraTracker tracker;
        // Warm up to max trust (12/12) at 0.08 deg/ct.
        for (int i = 0; i < 20; ++i)
            tracker.updateCalibrationFromAngles(30.0f * 0.08f, 0.0f, 30, 0);
        if (!tracker.isYawTrusted() || std::fabs(tracker.measuredYawDegPerCount() - 0.08f) > 0.003f)
        {
            std::fprintf(stderr, "4x sens drop test: warmup failed\n");
            return false;
        }

        // Switch immediately to 0.02 deg/ct: trust MUST drop below kTrustOn within 6 frames (never lock 12/12 at 0.08),
        // and sensitivity must converge cleanly to ~0.02 by frame 15.
        bool droppedTrust = false;
        for (int i = 1; i <= 15; ++i)
        {
            tracker.updateCalibrationFromAngles(30.0f * 0.02f, 0.0f, 30, 0);
            if (i <= 7 && !tracker.isYawTrusted())
                droppedTrust = true;
            if (i == 8 && tracker.isYawTrusted() && tracker.measuredYawDegPerCount() > 0.04f)
            {
                std::fprintf(stderr, "4x sens drop test: trust remained locked with stale sens %.4f at frame 8\n",
                             tracker.measuredYawDegPerCount());
                return false;
            }
        }
        if (!droppedTrust || std::fabs(tracker.measuredYawDegPerCount() - 0.02f) > 0.004f)
        {
            std::fprintf(stderr, "4x sens drop test failed: dropped=%d finalSens=%.5f expected ~0.02\n",
                         droppedTrust ? 1 : 0, tracker.measuredYawDegPerCount());
            return false;
        }
    }

    // 2. 10x sensitivity drop (0.10 -> 0.01 deg/ct).
    {
        CameraTracker tracker;
        for (int i = 0; i < 20; ++i)
            tracker.updateCalibrationFromAngles(30.0f * 0.10f, 0.0f, 30, 0);
        bool dropped = false;
        for (int i = 1; i <= 15; ++i)
        {
            tracker.updateCalibrationFromAngles(30.0f * 0.01f, 0.0f, 30, 0);
            if (i <= 7 && !tracker.isYawTrusted())
                dropped = true;
        }
        if (!dropped || std::fabs(tracker.measuredYawDegPerCount() - 0.01f) > 0.003f)
        {
            std::fprintf(stderr, "10x sens drop test failed: dropped=%d finalSens=%.5f\n", dropped ? 1 : 0,
                         tracker.measuredYawDegPerCount());
            return false;
        }
    }

    // 3. Isolated trustCut frames (wrong-sign outliers with absCounts >= 6) must NOT pollute calibration window
    //    (whereas sustained >=3 opposite-sign frames are a legitimate Invert-Y toggle tested separately).
    {
        CameraTracker tracker;
        for (int i = 0; i < 8; ++i)
            tracker.updateCalibrationFromAngles(25.0f * 0.08f, 0.0f, 25, 0);
        // Inject 2 isolated opposite-sign outliers: trustCut fires on both, neither may enter axis.window.
        for (int i = 0; i < 2; ++i)
            tracker.updateCalibrationFromAngles(-25.0f * 0.25f, 0.0f, 25, 0);
        // Normal frames should immediately match unpolluted 0.08 window, not drift toward -0.25.
        for (int i = 0; i < 4; ++i)
            tracker.updateCalibrationFromAngles(25.0f * 0.08f, 0.0f, 25, 0);
        if (!tracker.isYawTrusted() || std::fabs(tracker.signedYawDegPerCount() - 0.08f) > 0.005f)
        {
            std::fprintf(stderr, "trustCut polluted calibration window: trusted=%d sens=%.5f\n",
                         tracker.isYawTrusted() ? 1 : 0, tracker.signedYawDegPerCount());
            return false;
        }
    }
    return true;
}

bool testSteepPitchWorldUpHardeningAndFastRecovery()
{
    constexpr float kTrueSens = 0.12f;

    // 1. Starting a Y-up game at -70 deg pitch facing +Z for 20 frames must NOT lock Z-up.
    {
        CameraTracker tracker;
        for (uint32_t f = 1; f <= 20; ++f)
            tracker.recordCamera(makeCam(f, 0.0f, -70.0f));

        // Return to -5 deg pitch facing +Z: +15 deg yaw warp must NOT introduce barrel roll (r.y == 0).
        WarpConfig cfg {};
        cfg.autoSensitivity = false;
        cfg.sensitivityYawDegPerCount = 0.15f;
        cfg.maxAngleDeg = 45.0f;
        CameraConstants levelCam = makeCam(21, 0.0f, -5.0f);
        tracker.recordCamera(levelCam);
        CameraConstants target {};
        float yawOut = 0.0f;
        float pitchOut = 0.0f;
        WarpPauseReason pause = WarpPauseReason::None;
        if (!tracker.computeTargetCamera(levelCam, 100, 0, cfg, target, yawOut, pitchOut, pause) ||
            std::fabs(target.right.y) > 1e-3f)
        {
            std::fprintf(stderr, "-70 deg spawn locked wrong worldUpHint (target.right.y=%.5f)\n", target.right.y);
            return false;
        }
    }

    // 2. Extreme -85 deg facing +Z for 100 frames (caps votes at kMaxWorldUpVotes=16) must recover
    //    within <= 12 level frames at -5 deg pitch facing +Z.
    {
        CameraTracker tracker;
        uint32_t f = 1;
        for (int i = 0; i < 100; ++i)
            tracker.recordCamera(makeCam(f++, 0.0f, -85.0f));

        for (int i = 0; i < 12; ++i)
            tracker.recordCamera(makeCam(f++, 0.0f, -5.0f));

        // Now calibrate yaw at -60 deg pitch: if worldUpHint_ recovered to Y-up, measured sens == 0.12 (not local
        // 0.06).
        CameraConstants prev = makeCam(f++, 0.0f, -60.0f);
        for (int i = 0; i < 10; ++i)
        {
            const int32_t dx = (i % 2 == 0) ? 25 : -25;
            const float nextYaw = (i % 2 == 0) ? (25.0f * kTrueSens) : 0.0f;
            CameraConstants cur = makeCam(f++, nextYaw, -60.0f);
            tracker.updateCalibration(prev, cur, dx, 0);
            prev = cur;
        }
        if (!tracker.isYawTrusted() || std::fabs(tracker.measuredYawDegPerCount() - kTrueSens) > 0.006f)
        {
            std::fprintf(stderr, "steep -85 deg recovery failed after 12 level frames: trusted=%d sens=%.5f\n",
                         tracker.isYawTrusted() ? 1 : 0, tracker.measuredYawDegPerCount());
            return false;
        }
    }
    return true;
}

bool testSmoothAdsFovFallbackAndDynamicDrift()
{
    auto makeFovCam = [](uint32_t id, float fovDeg, float yawDeg, float pitchDeg)
    {
        CameraConstants c = makeCam(id, yawDeg, pitchDeg);
        c.fovYRad = math::degToRad(fovDeg);
        return c;
    };

    CameraTracker tracker;
    WarpConfig cfg {};
    cfg.autoSensitivity = true;
    cfg.latencyReduction = 1.0f;
    cfg.maxAngleDeg = 45.0f;
    uint32_t f = 1;
    float yaw = 0.0f;
    float pitch = 0.0f;

    // Calibrate hip-fire 75 deg on both axes at 0.12 deg/ct.
    CameraConstants prev = makeFovCam(f++, 75.0f, yaw, pitch);
    for (int i = 0; i < 12; ++i)
    {
        yaw += 25.0f * 0.12f;
        CameraConstants cur = makeFovCam(f++, 75.0f, yaw, pitch);
        tracker.updateCalibration(prev, cur, 25, 0);
        prev = cur;
    }
    for (int i = 0; i < 12; ++i)
    {
        pitch += 20.0f * 0.12f;
        CameraConstants cur = makeFovCam(f++, 75.0f, yaw, pitch);
        tracker.updateCalibration(prev, cur, 0, -20);
        prev = cur;
    }

    // 1. Smooth ADS zoom 75 -> 60 -> 50 -> 40 -> 30: every intermediate FOV produces scaled warp (0 blackouts!)
    //    in both computeTargetCamera and computeTargetCameraFromAnchor.
    for (float adsFov : { 60.0f, 50.0f, 40.0f, 30.0f })
    {
        const CameraConstants src = makeFovCam(f, adsFov, 0.0f, 0.0f);
        const CameraConstants anc = makeFovCam(f + 1, adsFov, 1.0f, 0.0f);
        f += 2;
        CameraConstants target {};
        float yawOut = 0.0f;
        float pitchOut = 0.0f;
        WarpPauseReason pause = WarpPauseReason::None;
        const float expectedSens =
            0.12f * (std::tan(math::degToRad(adsFov) * 0.5f) / std::tan(math::degToRad(75.0f) * 0.5f));
        if (!tracker.computeTargetCamera(src, 20, 0, cfg, target, yawOut, pitchOut, pause) ||
            std::fabs(yawOut - 20.0f * expectedSens) > 0.1f)
        {
            std::fprintf(stderr, "smooth ADS fallback failed at %.1f deg: got %.4f expected %.4f\n", adsFov, yawOut,
                         20.0f * expectedSens);
            return false;
        }
        if (!tracker.computeTargetCameraFromAnchor(src, anc, 20, 0, cfg, target, yawOut, pitchOut, pause) ||
            pause != WarpPauseReason::None)
        {
            std::fprintf(stderr, "smooth ADS anchor warp blacked out at %.1f deg (pause=%d)\n", adsFov,
                         static_cast<int>(pause));
            return false;
        }
        if (!tracker.isYawTrustedForFov(math::degToRad(adsFov)) ||
            std::fabs(tracker.signedYawDegPerCountForFov(math::degToRad(adsFov)) - expectedSens) > 0.005f)
        {
            std::fprintf(stderr, "FOV-aware getters mismatch at %.1f deg\n", adsFov);
            return false;
        }
    }

    // 2. Slow dynamic FOV drift (75 -> 85 deg at +0.04 deg/frame over 250 frames) must NOT allocate
    //    empty buckets or evict the calibrated 75 deg hip-fire bucket.
    float driftFov = 75.0f;
    prev = makeFovCam(f++, driftFov, yaw, pitch);
    for (int i = 0; i < 250; ++i)
    {
        driftFov += 0.04f;
        yaw += 10.0f * 0.12f;
        CameraConstants cur = makeFovCam(f++, driftFov, yaw, pitch);
        tracker.updateCalibration(prev, cur, 10, 0);
        prev = cur;
    }
    if (tracker.cachedFovBucketCount() != 1u || !tracker.isYawTrustedForFov(math::degToRad(75.0f)) ||
        std::fabs(tracker.signedYawDegPerCountForFov(math::degToRad(75.0f)) - 0.12f) > 0.005f)
    {
        std::fprintf(stderr, "dynamic FOV drift disturbed hip-fire bucket: count=%zu trusted=%d sens=%.5f\n",
                     tracker.cachedFovBucketCount(), tracker.isYawTrustedForFov(math::degToRad(75.0f)) ? 1 : 0,
                     tracker.signedYawDegPerCountForFov(math::degToRad(75.0f)));
        return false;
    }
    return true;
}

bool testComputeTargetCameraRightHanded()
{
    CameraTracker tracker;
    WarpConfig cfg {};
    cfg.autoSensitivity = false;
    cfg.sensitivityYawDegPerCount = 0.1f;
    cfg.maxAngleDeg = 45.0f;

    CameraConstants rendered = makeCam(1, 0.0f, 0.0f);
    rendered.viewToClip.m[11] = -1.0f;
    rendered.worldToView = math::buildWorldToView(rendered.pos, rendered.right, rendered.up, rendered.fwd, true);

    CameraConstants target {};
    float yawOut = 0.0f;
    float pitchOut = 0.0f;
    WarpPauseReason pause = WarpPauseReason::None;
    if (!tracker.computeTargetCamera(rendered, 50, 0, cfg, target, yawOut, pitchOut, pause))
    {
        std::fprintf(stderr, "computeTargetCamera RH failed\n");
        return false;
    }
    if (std::fabs(target.worldToView.m[2] - (-target.fwd.x)) > 1e-4f ||
        std::fabs(target.worldToView.m[6] - (-target.fwd.y)) > 1e-4f ||
        std::fabs(target.worldToView.m[10] - (-target.fwd.z)) > 1e-4f)
    {
        std::fprintf(stderr, "computeTargetCamera did not emit RH WorldToView for RH viewToClip\n");
        return false;
    }
    return true;
}

bool testSoftCapMonotonicityAndPivotSpikeRejection()
{
    // 1. softCapAngleDeg is exact 1:1 up to 0.70 * maxAngle, strictly monotonic above knee, and bounded by maxAngle.
    constexpr float kMaxDeg = 2.5f;
    if (std::fabs(CameraTracker::softCapAngleDeg(1.5f, kMaxDeg) - 1.5f) > 1e-6f ||
        std::fabs(CameraTracker::softCapAngleDeg(-1.75f, kMaxDeg) - (-1.75f)) > 1e-6f ||
        CameraTracker::softCapAngleDeg(0.0f, kMaxDeg) != 0.0f)
    {
        std::fprintf(stderr, "softCapAngleDeg linear region mismatch\n");
        return false;
    }

    float prevOut = 0.0f;
    for (int i = 1; i <= 100; ++i)
    {
        const float deg = static_cast<float>(i) * 0.1f;
        const float out = CameraTracker::softCapAngleDeg(deg, kMaxDeg);
        if (out < prevOut - 1e-6f || out > kMaxDeg + 1e-6f)
        {
            std::fprintf(stderr, "softCapAngleDeg monotonicity/bound failed at %.2f: out=%.5f prev=%.5f\n", deg, out,
                         prevOut);
            return false;
        }
        prevOut = out;
    }
    if (prevOut < kMaxDeg - 1e-3f)
    {
        std::fprintf(stderr, "softCapAngleDeg failed to approach maxAngle at 10 deg: got %.5f\n", prevOut);
        return false;
    }

    // 2. computeTargetCameraFromAnchor output magnitude is strictly non-decreasing through the FG cap knee.
    CameraTracker tracker;
    WarpConfig cfg {};
    cfg.autoSensitivity = false;
    cfg.sensitivityYawDegPerCount = 0.10f;
    cfg.maxAngleDeg = 2.5f;
    cfg.fovScaledMaxAngle = false;
    const CameraConstants anc = makeCam(1, 0.0f, 0.0f);
    const CameraConstants mid = makeCam(1, 0.5f, 0.0f);
    float prevYaw = -1.0f;
    for (int dx = 5; dx <= 80; dx += 5)
    {
        CameraConstants target {};
        float yawOut = 0.0f;
        float pitchOut = 0.0f;
        WarpPauseReason pause = WarpPauseReason::None;
        if (!tracker.computeTargetCameraFromAnchor(mid, anc, dx, 0, cfg, target, yawOut, pitchOut, pause) ||
            yawOut < prevYaw - 1e-5f || yawOut > cfg.maxAngleDeg + 1e-5f)
        {
            std::fprintf(stderr, "anchor soft-cap monotonicity failed at dx=%d: yaw=%.4f prev=%.4f\n", dx, yawOut,
                         prevYaw);
            return false;
        }
        prevYaw = yawOut;
    }

    // 3. Walking+turning boom spikes (> 6.5m, e.g. 9-12m in TLOU2) are rejected and cannot poison an existing lock.
    auto makeOrbitCam = [](uint32_t frameId, float yawDeg, float dist, float lat)
    {
        CameraConstants c = makeCam(frameId, yawDeg, 0.0f);
        c.pos = { -c.fwd.x * dist - c.right.x * lat, -c.fwd.y * dist - c.right.y * lat,
                  -c.fwd.z * dist - c.right.z * lat };
        return c;
    };
    CameraTracker pivotTracker;
    uint32_t f = 10;
    float yaw = 0.0f;
    CameraConstants prev = makeOrbitCam(f++, yaw, 2.4f, 0.45f);
    for (int i = 0; i < 12; ++i)
    {
        yaw += 3.0f;
        CameraConstants cur = makeOrbitCam(f++, yaw, 2.4f, 0.45f);
        pivotTracker.updateCalibration(prev, cur, 25, 0);
        prev = cur;
    }
    if (std::fabs(pivotTracker.estimatedPivotDistance() - 2.4f) > 0.15f)
    {
        std::fprintf(stderr, "pivot spike test: warmup failed (D=%.3f)\n", pivotTracker.estimatedPivotDistance());
        return false;
    }
    // Feed 10 bogus 10.5m orbit pairs (would previously pass <= 15m and wipe the window via recentTight).
    for (int i = 0; i < 10; ++i)
    {
        const float y0 = yaw;
        const float y1 = yaw + 3.0f;
        yaw = y1;
        pivotTracker.updateCalibration(makeOrbitCam(f, y0, 10.5f, 0.3f), makeOrbitCam(f + 1, y1, 10.5f, 0.3f), 25, 0);
        f += 2;
    }
    if (std::fabs(pivotTracker.estimatedPivotDistance() - 2.4f) > 0.15f)
    {
        std::fprintf(stderr, "pivot spike test: 10.5m spike poisoned pivot (D=%.3f expected ~2.4)\n",
                     pivotTracker.estimatedPivotDistance());
        return false;
    }
    return true;
}

bool testSimulationEndRingAndDuplicates()
{
    CameraTracker tracker;
    // Before any SimulationEnd marker is recorded, default phase is SimStart (unlocked).
    if (tracker.detectedInputAnchorPhase() != InputAnchorPhase::SimStart || tracker.isInputAnchorPhaseLocked())
    {
        std::fprintf(stderr, "initial inputAnchorPhase should be unlocked SimStart\n");
        return false;
    }

    // Zero timestamp is ignored and does not mark SimEnd observed.
    tracker.recordSimulationEnd(10, 0, 5, 5, true, 1, 5, 5);
    uint64_t ts = 0;
    if (tracker.findSimulationEnd(10, ts) || tracker.detectedInputAnchorPhase() != InputAnchorPhase::SimStart)
    {
        std::fprintf(stderr, "zero-timestamp recordSimulationEnd should be ignored\n");
        return false;
    }

    // Record valid SimulationEnd: unlocked phase stays SimStart until correlation locks onto SimEnd.
    tracker.recordSimulationEnd(42, 200000, 120, -35, true, 88, 300, 90);
    // Duplicate frameId must NOT overwrite first capture.
    tracker.recordSimulationEnd(42, 205000, 999, 999, true, 99, 999, 999);
    tracker.recordSimulationEnd(43, 216667, 130, -30, true, 92, 310, 95);

    if (tracker.detectedInputAnchorPhase() != InputAnchorPhase::SimStart || tracker.isInputAnchorPhaseLocked())
    {
        std::fprintf(stderr, "unlocked phase should stay SimStart until correlation locks\n");
        return false;
    }

    int64_t mx = 0;
    int64_t my = 0;
    bool hasMouse = false;
    uint64_t seq = 0;
    uint64_t trvX = 0;
    uint64_t trvY = 0;
    if (!tracker.findSimulationEnd(42, ts, &mx, &my, &hasMouse, &seq, &trvX, &trvY) || ts != 200000 || mx != 120 ||
        my != -35 || !hasMouse || seq != 88 || trvX != 300 || trvY != 90)
    {
        std::fprintf(stderr, "findSimulationEnd(42) mismatch or duplicate overwrite occurred\n");
        return false;
    }
    if (tracker.findSimulationEnd(999, ts))
    {
        std::fprintf(stderr, "findSimulationEnd(999) unexpectedly succeeded\n");
        return false;
    }

    // reset() clears simEnd ring and returns phase to unlocked SimStart.
    tracker.reset();
    if (tracker.findSimulationEnd(42, ts) || tracker.detectedInputAnchorPhase() != InputAnchorPhase::SimStart ||
        tracker.isInputAnchorPhaseLocked())
    {
        std::fprintf(stderr, "reset() did not clear SimulationEnd state\n");
        return false;
    }
    return true;
}

bool testInputPhaseDetectorPatternsAndHysteresis()
{
    constexpr float kSens = 0.08f;

    // 1. Pattern A: game polls input between SimStart and SimEnd (start/stop & micro-moves).
    //    Includes stop frames where dCam == 0, dEnd == 0, while dStart != 0 (zero-lag discrimination).
    {
        CameraTracker tracker;
        const int32_t preStart[] = { 0, 2, 0, 0, 3, 0, 0, 1, 0, 0, 2, 0, 0, 3, 0, 0 };
        const int32_t midSim[] = { 6, 0, -5, 0, 7, 0, -6, 0, 5, 0, -4, 0, 6, 0, -5, 0 };
        int32_t prevStart = 0;
        int32_t prevMid = 0;
        for (size_t i = 0; i < 16; ++i)
        {
            // Mouse delta consumed by frame i is preStart[i] + midSim[i] == dEnd.
            // Delta between SimStart(i-1) and SimStart(i) is prevMid + preStart[i] == dStart.
            const int32_t dEnd = preStart[i] + midSim[i];
            const int32_t dStart = prevMid + preStart[i];
            const int32_t dPrev = prevStart;
            const float yawDeg = static_cast<float>(dEnd) * kSens;
            tracker.observeInputPhaseSample(yawDeg, 0.0f, dStart, 0, true, dEnd, 0, true, dPrev, 0, i >= 1);
            prevStart = dStart;
            prevMid = midSim[i];
        }

        float cStart = 0.0f;
        float cEnd = 0.0f;
        float cPrev = 0.0f;
        tracker.inputPhaseCorrelations(cStart, cEnd, cPrev);
        if (!tracker.isInputAnchorPhaseLocked() || tracker.detectedInputAnchorPhase() != InputAnchorPhase::SimEnd ||
            cEnd < 0.98f || cStart > 0.70f)
        {
            std::fprintf(stderr, "Pattern A (SimEnd) failed: locked=%d phase=%d corr=(%.3f, %.3f, %.3f)\n",
                         tracker.isInputAnchorPhaseLocked() ? 1 : 0,
                         static_cast<int>(tracker.detectedInputAnchorPhase()), cStart, cEnd, cPrev);
            return false;
        }
    }

    // 1b. Pure start/stop micro-taps: verify denominator sum(dM^2) penalizes non-zero wrong candidate on still frames.
    {
        CameraTracker tracker;
        for (int i = 0; i < 10; ++i)
        {
            // Start frame: camera moves +0.4 deg, dEnd = +5, dStart = 0, dPrev = 0
            tracker.observeInputPhaseSample(0.4f, 0.0f, 0, 0, true, 5, 0, true, 0, 0, true);
            // Stop frame: camera still (0.0 deg), dEnd = 0, dStart = +5, dPrev = 0
            tracker.observeInputPhaseSample(0.0f, 0.0f, 5, 0, true, 0, 0, true, 0, 0, true);
        }
        float cStart = 0.0f;
        float cEnd = 0.0f;
        float cPrev = 0.0f;
        tracker.inputPhaseCorrelations(cStart, cEnd, cPrev);
        if (!tracker.isInputAnchorPhaseLocked() || tracker.detectedInputAnchorPhase() != InputAnchorPhase::SimEnd ||
            cEnd < 0.99f || cStart > 0.05f)
        {
            std::fprintf(stderr, "Start/stop discrimination failed: locked=%d phase=%d corr=(%.3f, %.3f, %.3f)\n",
                         tracker.isInputAnchorPhaseLocked() ? 1 : 0,
                         static_cast<int>(tracker.detectedInputAnchorPhase()), cStart, cEnd, cPrev);
            return false;
        }
    }

    // 2. Pattern B: game polls before SimStart so SimEnd == SimStart on every frame.
    //    No crash, unlocked default stays SimStart (which equals SimEnd), and correlations tie near 1.0.
    {
        CameraTracker tracker;
        const int32_t seq[] = { 10, 0, -8, 12, 0, -6, 9, 0, -10, 8, 0, -7, 11, 0 };
        int32_t prev = 0;
        for (size_t i = 0; i < 14; ++i)
        {
            const int32_t d = seq[i];
            const float yawDeg = static_cast<float>(d) * kSens;
            tracker.observeInputPhaseSample(yawDeg, 0.0f, d, 0, true, d, 0, true, prev, 0, i >= 1);
            prev = d;
        }
        float cStart = 0.0f;
        float cEnd = 0.0f;
        float cPrev = 0.0f;
        tracker.inputPhaseCorrelations(cStart, cEnd, cPrev);
        if (tracker.isInputAnchorPhaseLocked() || tracker.detectedInputAnchorPhase() != InputAnchorPhase::SimStart ||
            std::fabs(cStart - cEnd) > 1e-4f || cEnd < 0.98f)
        {
            std::fprintf(stderr, "Pattern B (SimEnd==SimStart) failed: locked=%d phase=%d corr=(%.3f, %.3f, %.3f)\n",
                         tracker.isInputAnchorPhaseLocked() ? 1 : 0,
                         static_cast<int>(tracker.detectedInputAnchorPhase()), cStart, cEnd, cPrev);
            return false;
        }
    }

    // 3. Pattern C: 1-frame buffered engine where camera matches SimStart (while SimEnd has next-frame input).
    {
        CameraTracker tracker;
        const int32_t preStart[] = { 4, 0, -5, 2, 0, 6, -4, 0, 5, -3, 0, 4, -6, 0 };
        const int32_t midSim[] = { 8, -7, 0, 9, -6, 0, 7, -8, 0, 6, -5, 0, 8, -4 };
        int32_t prevStart = 0;
        int32_t prevMid = 0;
        for (size_t i = 0; i < 14; ++i)
        {
            const int32_t dStart = prevMid + preStart[i];
            const int32_t dEnd = preStart[i] + midSim[i];
            const int32_t dPrev = prevStart;
            const float yawDeg = static_cast<float>(dStart) * kSens;
            tracker.observeInputPhaseSample(yawDeg, 0.0f, dStart, 0, true, dEnd, 0, true, dPrev, 0, i >= 1);
            prevStart = dStart;
            prevMid = midSim[i];
        }
        float cStart = 0.0f;
        float cEnd = 0.0f;
        float cPrev = 0.0f;
        tracker.inputPhaseCorrelations(cStart, cEnd, cPrev);
        if (!tracker.isInputAnchorPhaseLocked() || tracker.detectedInputAnchorPhase() != InputAnchorPhase::SimStart ||
            cStart < 0.98f || cEnd > 0.75f)
        {
            std::fprintf(stderr, "Pattern C (SimStart) failed: locked=%d phase=%d corr=(%.3f, %.3f, %.3f)\n",
                         tracker.isInputAnchorPhaseLocked() ? 1 : 0,
                         static_cast<int>(tracker.detectedInputAnchorPhase()), cStart, cEnd, cPrev);
            return false;
        }
    }

    // 4. 2-frame buffered engine: PrevSimStart wins.
    {
        CameraTracker tracker;
        const int32_t startSeq[] = { 12, 0, -10, 8, 0, 14, -9, 0, 11, -12, 0, 9, -8, 0, 10, -7 };
        const int32_t endSeq[] = { 6, 6, -5, -5, 4, 10, -4, -5, 6, -7, 0, 5, -4, -4, 5, -2 };
        int32_t prevStart = 0;
        for (size_t i = 0; i < 16; ++i)
        {
            const int32_t dStart = startSeq[i];
            const int32_t dEnd = endSeq[i];
            const int32_t dPrev = prevStart;
            const float yawDeg = static_cast<float>(dPrev) * kSens;
            tracker.observeInputPhaseSample(yawDeg, 0.0f, dStart, 0, true, dEnd, 0, true, dPrev, 0, i >= 1);
            prevStart = dStart;
        }
        float cStart = 0.0f;
        float cEnd = 0.0f;
        float cPrev = 0.0f;
        tracker.inputPhaseCorrelations(cStart, cEnd, cPrev);
        if (!tracker.isInputAnchorPhaseLocked() ||
            tracker.detectedInputAnchorPhase() != InputAnchorPhase::PrevSimStart || cPrev < 0.98f || cStart > 0.65f)
        {
            std::fprintf(stderr, "PrevSimStart test failed: locked=%d phase=%d corr=(%.3f, %.3f, %.3f)\n",
                         tracker.isInputAnchorPhaseLocked() ? 1 : 0,
                         static_cast<int>(tracker.detectedInputAnchorPhase()), cStart, cEnd, cPrev);
            return false;
        }
    }

    // 5. Inverted and non-inverted pitch Y: scale-invariant & sign-invariant per axis.
    for (float pitchSign : { -1.0f, +1.0f })
    {
        CameraTracker tracker;
        const int32_t endY[] = { 8, 0, -9, 0, 7, 0, -6, 0, 10, 0, -8, 0 };
        const int32_t startY[] = { 0, 8, 0, -9, 0, 7, 0, -6, 0, 10, 0, -8 };
        for (size_t i = 0; i < 12; ++i)
        {
            const float pitchDeg = pitchSign * static_cast<float>(endY[i]) * kSens;
            tracker.observeInputPhaseSample(0.0f, pitchDeg, 0, startY[i], true, 0, endY[i], true, 0, 0, false);
        }
        float cStart = 0.0f;
        float cEnd = 0.0f;
        float cPrev = 0.0f;
        tracker.inputPhaseCorrelations(cStart, cEnd, cPrev);
        if (!tracker.isInputAnchorPhaseLocked() || tracker.detectedInputAnchorPhase() != InputAnchorPhase::SimEnd ||
            cEnd < 0.98f || cStart > 0.15f)
        {
            std::fprintf(stderr, "Pitch sign %.0f test failed: locked=%d phase=%d corr=(%.3f, %.3f, %.3f)\n", pitchSign,
                         tracker.isInputAnchorPhaseLocked() ? 1 : 0,
                         static_cast<int>(tracker.detectedInputAnchorPhase()), cStart, cEnd, cPrev);
            return false;
        }
    }

    // 6. Hysteresis against isolated noise after lock, followed by clean switch on sustained phase change.
    {
        CameraTracker tracker;
        // Lock cleanly to SimEnd with 12 differentiating frames.
        for (int i = 0; i < 6; ++i)
        {
            tracker.observeInputPhaseSample(0.8f, 0.0f, 0, 0, true, 10, 0, true, 0, 0, true);
            tracker.observeInputPhaseSample(0.0f, 0.0f, 10, 0, true, 0, 0, true, 0, 0, true);
        }
        if (!tracker.isInputAnchorPhaseLocked() || tracker.detectedInputAnchorPhase() != InputAnchorPhase::SimEnd)
        {
            std::fprintf(stderr, "hysteresis setup failed to lock SimEnd\n");
            return false;
        }

        // Inject 6 isolated noisy frames favoring SimStart: must NOT thrash away from SimEnd.
        for (int i = 0; i < 3; ++i)
        {
            tracker.observeInputPhaseSample(0.8f, 0.0f, 10, 0, true, 0, 0, true, 0, 0, true);
            tracker.observeInputPhaseSample(0.0f, 0.0f, 0, 0, true, 10, 0, true, 0, 0, true);
        }
        if (tracker.detectedInputAnchorPhase() != InputAnchorPhase::SimEnd)
        {
            std::fprintf(stderr, "isolated noise caused premature phase switch\n");
            return false;
        }

        // Sustained phase change (>= 40 frames of SimStart matching): must switch cleanly to SimStart.
        for (int i = 0; i < 20; ++i)
        {
            tracker.observeInputPhaseSample(0.8f, 0.0f, 10, 0, true, 0, 0, true, 0, 0, true);
            tracker.observeInputPhaseSample(0.0f, 0.0f, 0, 0, true, 10, 0, true, 0, 0, true);
        }
        if (tracker.detectedInputAnchorPhase() != InputAnchorPhase::SimStart)
        {
            std::fprintf(stderr, "sustained phase change failed to switch to SimStart\n");
            return false;
        }
    }

    // 7. extractCameraDeltaDeg rejects FOV zoom transitions & >100 ms hitches, and extracts accurate angles.
    {
        CameraTracker tracker;
        CameraConstants c0 = makeCam(1, 0.0f, 0.0f);
        c0.timestampUs = 100000;
        CameraConstants c1 = makeCam(2, 3.0f, -1.5f);
        c1.timestampUs = 116000;
        float yawDeg = 0.0f;
        float pitchDeg = 0.0f;
        if (!tracker.extractCameraDeltaDeg(c0, c1, yawDeg, pitchDeg) || std::fabs(yawDeg - 3.0f) > 0.05f ||
            std::fabs(pitchDeg - (-1.5f)) > 0.05f)
        {
            std::fprintf(stderr, "extractCameraDeltaDeg normal turn mismatch: yaw=%.3f pitch=%.3f\n", yawDeg, pitchDeg);
            return false;
        }

        CameraConstants cZoom = c1;
        cZoom.fovYRad = math::degToRad(50.0f);
        if (tracker.extractCameraDeltaDeg(c0, cZoom, yawDeg, pitchDeg))
        {
            std::fprintf(stderr, "extractCameraDeltaDeg should reject FOV zoom transitions\n");
            return false;
        }

        CameraConstants cHitch = c1;
        cHitch.timestampUs = 250000;
        if (tracker.extractCameraDeltaDeg(c0, cHitch, yawDeg, pitchDeg))
        {
            std::fprintf(stderr, "extractCameraDeltaDeg should reject >100 ms hitches\n");
            return false;
        }
    }
    return true;
}

bool testAnchorPreservesSmallSourceDiff()
{
    CameraTracker tracker;
    WarpConfig cfg {};
    cfg.autoSensitivity = false;
    cfg.sensitivityYawDegPerCount = 0.05f;
    cfg.sensitivityPitchDegPerCount = 0.05f;
    cfg.latencyReduction = 1.0f;
    cfg.maxAngleDeg = 20.0f;
    cfg.fovScaledMaxAngle = false;

    const CameraConstants anchor = makeCam(100, 0.0f, 0.0f);
    CameraConstants target {};
    float yawOut = 0.0f;
    float pitchOut = 0.0f;
    WarpPauseReason pause = WarpPauseReason::None;

    // R1: Interpolated FG renderedFrom differing by 0.05, 0.10, and 0.20 deg all have dot > 0.99999f,
    // yet MUST preserve sDiff (-deltaDeg) instead of taking the same-basis fast path.
    for (float deltaDeg : { 0.05f, 0.10f, 0.20f })
    {
        const CameraConstants renderedFrom = makeCam(100, deltaDeg, 0.0f);
        const float dotFwd = math::vec3Dot(math::vec3Normalize(renderedFrom.fwd), math::vec3Normalize(anchor.fwd));
        const float dotRight =
            math::vec3Dot(math::vec3Normalize(renderedFrom.right), math::vec3Normalize(anchor.right));
        if (dotFwd <= 0.99999f || dotRight <= 0.99999f)
        {
            std::fprintf(stderr, "R1 test setup expected dot > 0.99999 at %.2f deg (fwd=%.7f right=%.7f)\n", deltaDeg,
                         dotFwd, dotRight);
            return false;
        }
        if (!tracker.computeTargetCameraFromAnchor(renderedFrom, anchor, 0, 0, cfg, target, yawOut, pitchOut, pause) ||
            pause != WarpPauseReason::None || std::fabs(yawOut - (-deltaDeg)) > 1e-3f)
        {
            std::fprintf(stderr, "R1 sDiff dropped at %.2f deg: yawOut=%.5f expected=%.5f pause=%d\n", deltaDeg, yawOut,
                         -deltaDeg, static_cast<int>(pause));
            return false;
        }
    }

    // Identical renderedFrom == anchorCam still follows the fast path cleanly.
    CameraConstants fastTarget {};
    float fastYaw = 0.0f;
    float fastPitch = 0.0f;
    WarpPauseReason fastPause = WarpPauseReason::None;
    if (!tracker.computeTargetCameraFromAnchor(anchor, anchor, 20, 0, cfg, target, yawOut, pitchOut, pause) ||
        !tracker.computeTargetCamera(anchor, 20, 0, cfg, fastTarget, fastYaw, fastPitch, fastPause) ||
        std::fabs(yawOut - fastYaw) > 1e-5f || std::fabs(yawOut - 1.0f) > 1e-4f)
    {
        std::fprintf(stderr, "R1 same-basis fast path mismatch: anchorYaw=%.5f directYaw=%.5f\n", yawOut, fastYaw);
        return false;
    }
    return true;
}

bool testSoftCapPerAxisDecouplingAndNarrowFovCap()
{
    // 1. R3: narrow TLOU2 FOV (73 deg hFOV, 1.274 rad vFOV) under FG avoids double-scaling via
    // buildEffectiveWarpConfig.
    CameraConstants narrowCam = math::buildViewSpaceCamera(1u, 1.274f, 1.0f, 0.1f, 1000.0f, true);
    narrowCam.viewToClip.m[0] = 1.0f / std::tan(math::degToRad(73.0f) * 0.5f);
    narrowCam.viewToClip.m[5] = 1.0f / std::tan(1.274f * 0.5f);
    const float expectedEdgeCap =
        (std::min) (math::edgeBudgetAngleDeg(1.0f / std::fabs(narrowCam.viewToClip.m[0]), 0.06f),
                    math::edgeBudgetAngleDeg(1.0f / std::fabs(narrowCam.viewToClip.m[5]), 0.06f));

    WarpConfig baseCfg {};
    baseCfg.maxAngleDeg = 20.0f;
    baseCfg.fovScaledMaxAngle = true;
    const WarpConfig effCfg = buildEffectiveWarpConfig(baseCfg, narrowCam, true, 1.0f);
    if (effCfg.fovScaledMaxAngle ||
        std::fabs(CameraTracker::effectiveMaxAngleDeg(narrowCam, effCfg, 1.0f) - expectedEdgeCap) > 1e-4f)
    {
        std::fprintf(stderr, "R3 narrow FOV double-scaling check failed: eff=%.4f expected=%.4f fovScaled=%d\n",
                     CameraTracker::effectiveMaxAngleDeg(narrowCam, effCfg, 1.0f), expectedEdgeCap,
                     effCfg.fovScaledMaxAngle ? 1 : 0);
        return false;
    }

    // 2. R3: Per-axis softCap decoupling matching Cyberpunk pIdx 8019-8022:
    //    fixed yaw -1.17 deg (< 0.70 * 2.954 deg) with growing pitch (-3.2 -> -5.1 deg)
    //    must keep outYawDeg == -1.17 deg with zero pull-back in both computeTargetCamera and
    //    computeTargetCameraFromAnchor.
    CameraTracker tracker;
    WarpConfig capCfg {};
    capCfg.autoSensitivity = false;
    capCfg.sensitivityYawDegPerCount = 0.01f;
    capCfg.sensitivityPitchDegPerCount = 0.01f;
    capCfg.invertY = false;
    capCfg.latencyReduction = 1.0f;
    capCfg.maxAngleDeg = 2.954f;
    capCfg.fovScaledMaxAngle = false;

    const CameraConstants anchor = makeCam(10, 0.0f, 0.0f);
    const CameraConstants renderedFrom = makeCam(10, 0.20f, 0.0f);
    CameraConstants target {};
    float yawOut = 0.0f;
    float pitchOut = 0.0f;
    WarpPauseReason pause = WarpPauseReason::None;

    const int32_t pitchCounts[] = { 320, 420, 490, 510 }; // -3.20, -4.20, -4.90, -5.10 deg
    float prevPitchOut = 0.0f;
    for (int32_t dy : pitchCounts)
    {
        if (!tracker.computeTargetCamera(anchor, -117, dy, capCfg, target, yawOut, pitchOut, pause) ||
            std::fabs(yawOut - (-1.17f)) > 1e-4f || pitchOut > prevPitchOut + 1e-5f ||
            pitchOut < -capCfg.maxAngleDeg - 1e-5f)
        {
            std::fprintf(stderr, "R3 direct per-axis softCap coupling at dy=%d: yaw=%.4f pitch=%.4f\n", dy, yawOut,
                         pitchOut);
            return false;
        }

        // Anchor target yaw = -0.97 deg relative to anchor(0) -> -1.17 deg relative to renderedFrom(+0.20 deg).
        float ancYawOut = 0.0f;
        float ancPitchOut = 0.0f;
        if (!tracker.computeTargetCameraFromAnchor(renderedFrom, anchor, -97, dy, capCfg, target, ancYawOut,
                                                   ancPitchOut, pause) ||
            std::fabs(ancYawOut - (-1.17f)) > 1e-3f || ancPitchOut > prevPitchOut + 1e-4f ||
            ancPitchOut < -capCfg.maxAngleDeg - 1e-5f)
        {
            std::fprintf(stderr, "R3 anchor per-axis softCap coupling at dy=%d: yaw=%.4f pitch=%.4f\n", dy, ancYawOut,
                         ancPitchOut);
            return false;
        }
        prevPitchOut = pitchOut;
    }
    return true;
}

bool testInputPhasePrevMidAndPrev2AndTransition()
{
    constexpr float kSens = 0.08f;

    // 1. R4: PrevMidSimStart (~1.5-frame lag) locks cleanly even when PrevSimStart correlation is ~0.99
    //    and PrevMidSimStart is ~0.998.
    {
        CameraTracker tracker;
        const int32_t seq[] = { 4, 8, 12, 16, 20, 22, 20, 16, 12, 8, 4, 0, -4, -8, -12, -16, -20, -22, -20, -16 };
        for (size_t i = 2; i < sizeof(seq) / sizeof(seq[0]); ++i)
        {
            const int32_t dStart = seq[i];
            const int32_t dEnd = dStart + ((i % 2 == 0) ? 2 : -2);
            const int32_t dPrev = seq[i - 1];
            const int32_t dPrev2 = seq[i - 2];
            const float jitterDeg = (i % 2 == 0) ? 0.04f : -0.04f;
            const float yawDeg = 0.5f * static_cast<float>(dPrev + dPrev2) * kSens + jitterDeg;
            tracker.observeInputPhaseSample(yawDeg, 0.0f, dStart, 0, true, dEnd, 0, true, dPrev, 0, true, dPrev2, 0,
                                            true);
        }
        float cStart = 0.0f, cEnd = 0.0f, cPrev = 0.0f, cPrevMid = 0.0f, cPrev2 = 0.0f;
        tracker.inputPhaseCorrelations(cStart, cEnd, cPrev, cPrevMid, cPrev2);
        if (!tracker.isInputAnchorPhaseLocked() ||
            tracker.detectedInputAnchorPhase() != InputAnchorPhase::PrevMidSimStart || cPrevMid < 0.995f ||
            cPrev < 0.97f)
        {
            std::fprintf(stderr,
                         "R4 PrevMidSimStart lock failed: locked=%d phase=%d corr=(%.4f, %.4f, %.4f, %.4f, %.4f)\n",
                         tracker.isInputAnchorPhaseLocked() ? 1 : 0,
                         static_cast<int>(tracker.detectedInputAnchorPhase()), cStart, cEnd, cPrev, cPrevMid, cPrev2);
            return false;
        }
    }

    // 2. R4: Prev2SimStart (fid - 2 lag) locks cleanly.
    {
        CameraTracker tracker;
        const int32_t seq[] = { 12, -10, 14, -8, 16, -12, 10, -14, 12, -8, 16, -10, 14, -12, 10, -16, 12, -10 };
        for (size_t i = 2; i < sizeof(seq) / sizeof(seq[0]); ++i)
        {
            const int32_t dStart = seq[i];
            const int32_t dEnd = dStart + ((i % 2 == 0) ? 3 : -3);
            const int32_t dPrev = seq[i - 1];
            const int32_t dPrev2 = seq[i - 2];
            const float yawDeg = static_cast<float>(dPrev2) * kSens;
            tracker.observeInputPhaseSample(yawDeg, 0.0f, dStart, 0, true, dEnd, 0, true, dPrev, 0, true, dPrev2, 0,
                                            true);
        }
        float cStart = 0.0f, cEnd = 0.0f, cPrev = 0.0f, cPrevMid = 0.0f, cPrev2 = 0.0f;
        tracker.inputPhaseCorrelations(cStart, cEnd, cPrev, cPrevMid, cPrev2);
        if (!tracker.isInputAnchorPhaseLocked() ||
            tracker.detectedInputAnchorPhase() != InputAnchorPhase::Prev2SimStart || cPrev2 < 0.99f)
        {
            std::fprintf(stderr,
                         "R4 Prev2SimStart lock failed: locked=%d phase=%d corr=(%.4f, %.4f, %.4f, %.4f, %.4f)\n",
                         tracker.isInputAnchorPhaseLocked() ? 1 : 0,
                         static_cast<int>(tracker.detectedInputAnchorPhase()), cStart, cEnd, cPrev, cPrevMid, cPrev2);
            return false;
        }
    }

    // 3. R4: Simulated TLOU2 1x -> 4x transition switches cleanly from PrevMidSimStart to SimStart without thrashing.
    {
        CameraTracker tracker;
        const int32_t wave1x[] = { 4, 8, 12, 16, 20, 22, 20, 16, 12, 8, 4, 0, -4, -8, -12, -16, -20, -22, -20, -16 };
        for (size_t i = 2; i < sizeof(wave1x) / sizeof(wave1x[0]); ++i)
        {
            const int32_t dStart = wave1x[i];
            const int32_t dEnd = dStart + ((i % 2 == 0) ? 2 : -2);
            const int32_t dPrev = wave1x[i - 1];
            const int32_t dPrev2 = wave1x[i - 2];
            const float yawDeg = 0.5f * static_cast<float>(dPrev + dPrev2) * kSens;
            tracker.observeInputPhaseSample(yawDeg, 0.0f, dStart, 0, true, dEnd, 0, true, dPrev, 0, true, dPrev2, 0,
                                            true);
        }
        if (!tracker.isInputAnchorPhaseLocked() ||
            tracker.detectedInputAnchorPhase() != InputAnchorPhase::PrevMidSimStart)
        {
            std::fprintf(stderr, "R4 1x->4x test failed to lock PrevMidSimStart during 1x (phase=%d)\n",
                         static_cast<int>(tracker.detectedInputAnchorPhase()));
            return false;
        }

        // Switch to 4x FG cadence where camera aligns with SimStart.
        const int32_t wave4x[] = { 14, -12, 16, -14, 12, -16, 10, -10 };
        int32_t prev1 = 0;
        int32_t prev2 = 0;
        int switches = 0;
        InputAnchorPhase lastPhase = tracker.detectedInputAnchorPhase();
        for (int i = 0; i < 64; ++i)
        {
            const int32_t dStart = wave4x[i % 8];
            const int32_t dEnd = dStart + ((i % 2 == 0) ? 4 : -4);
            const float yawDeg = static_cast<float>(dStart) * kSens;
            tracker.observeInputPhaseSample(yawDeg, 0.0f, dStart, 0, true, dEnd, 0, true, prev1, 0, true, prev2, 0,
                                            true);
            prev2 = prev1;
            prev1 = dStart;
            const InputAnchorPhase curPhase = tracker.detectedInputAnchorPhase();
            if (curPhase != lastPhase)
            {
                ++switches;
                lastPhase = curPhase;
            }
        }
        if (tracker.detectedInputAnchorPhase() != InputAnchorPhase::SimStart || switches != 1)
        {
            std::fprintf(stderr, "R4 1x->4x transition failed: finalPhase=%d switches=%d\n",
                         static_cast<int>(tracker.detectedInputAnchorPhase()), switches);
            return false;
        }
    }

    // 4. R4: Tie-breaking stability when SimStart == SimEnd with 5-arg query.
    {
        CameraTracker tracker;
        const int32_t seq[] = { 10, -8, 12, -6, 9, -10, 8, -7, 11, -9, 13, -11, 7, -8, 10, -12 };
        for (size_t i = 2; i < sizeof(seq) / sizeof(seq[0]); ++i)
        {
            const int32_t d = seq[i];
            const float yawDeg = static_cast<float>(d) * kSens;
            tracker.observeInputPhaseSample(yawDeg, 0.0f, d, 0, true, d, 0, true, seq[i - 1], 0, true, seq[i - 2], 0,
                                            true);
        }
        float cStart = 0.0f, cEnd = 0.0f, cPrev = 0.0f, cPrevMid = 0.0f, cPrev2 = 0.0f;
        tracker.inputPhaseCorrelations(cStart, cEnd, cPrev, cPrevMid, cPrev2);
        if (tracker.isInputAnchorPhaseLocked() || tracker.detectedInputAnchorPhase() != InputAnchorPhase::SimStart ||
            std::fabs(cStart - cEnd) > 1e-4f)
        {
            std::fprintf(stderr, "R4 tie-break failed: locked=%d phase=%d cStart=%.4f cEnd=%.4f\n",
                         tracker.isInputAnchorPhaseLocked() ? 1 : 0,
                         static_cast<int>(tracker.detectedInputAnchorPhase()), cStart, cEnd);
            return false;
        }
    }
    return true;
}

bool testModerateSensShiftAndInvertYNoDeadlock()
{
    // 1. Moderate sensitivity increases (1.5x and 1.75x) previously deadlocked at trust=0 because
    //    gainMismatchStreak stayed 0 and trustCut blocked pushCalibrationSample forever.
    for (float mult : { 1.50f, 1.75f })
    {
        for (int warmupFrames : { 9, 20 }) // test both trust == kTrustOn and trust == kTrustMax
        {
            CameraTracker tracker;
            constexpr float kBaseSens = 0.08f;
            for (int i = 0; i < warmupFrames; ++i)
                tracker.updateCalibrationFromAngles(40.0f * kBaseSens, 0.0f, 40, 0);
            if (!tracker.isYawTrusted())
            {
                std::fprintf(stderr, "moderate shift warmup failed (mult=%.2f warmup=%d)\n", mult, warmupFrames);
                return false;
            }
            const float newSens = kBaseSens * mult;
            for (int i = 0; i < 30; ++i)
                tracker.updateCalibrationFromAngles(40.0f * newSens, 0.0f, 40, 0);
            if (!tracker.isYawTrusted() || std::fabs(tracker.measuredYawDegPerCount() - newSens) > newSens * 0.08f)
            {
                std::fprintf(stderr, "moderate shift %.2fx (warmup=%d) deadlocked: trusted=%d sens=%.5f exp=%.5f\n",
                             mult, warmupFrames, tracker.isYawTrusted() ? 1 : 0, tracker.measuredYawDegPerCount(),
                             newSens);
                return false;
            }
        }
    }

    // 2. Toggling Invert-Y in-game flips pitch sign (-0.08 -> +0.08): must break out of contradicted
    //    state cleanly and converge to the inverted sign with full trust.
    {
        CameraTracker tracker;
        constexpr float kSens = 0.08f;
        for (int i = 0; i < 12; ++i)
            tracker.updateCalibrationFromAngles(0.0f, -25.0f * (-kSens), 0, -25);
        if (!tracker.isPitchTrusted() || tracker.detectedInvertY())
        {
            std::fprintf(stderr, "invert-Y toggle warmup failed\n");
            return false;
        }
        // Flip Invert-Y ON: negative mouse dy now pitches DOWN (-angle).
        for (int i = 0; i < 16; ++i)
            tracker.updateCalibrationFromAngles(0.0f, -25.0f * kSens, 0, -25);
        if (!tracker.isPitchTrusted() || !tracker.detectedInvertY() ||
            std::fabs(tracker.signedPitchDegPerCount() - kSens) > 0.006f)
        {
            std::fprintf(stderr, "invert-Y toggle deadlocked: trusted=%d inv=%d sens=%.5f\n",
                         tracker.isPitchTrusted() ? 1 : 0, tracker.detectedInvertY() ? 1 : 0,
                         tracker.signedPitchDegPerCount());
            return false;
        }
    }
    return true;
}

bool testAdsFrame6NoDropoutAndYawOnlyPreservesPitch()
{
    auto makeFovCam = [](uint32_t id, float fovDeg, float yawDeg, float pitchDeg)
    {
        CameraConstants c = makeCam(id, yawDeg, pitchDeg);
        c.fovYRad = math::degToRad(fovDeg);
        return c;
    };

    CameraTracker tracker;
    WarpConfig cfg {};
    cfg.autoSensitivity = true;
    cfg.latencyReduction = 1.0f;
    cfg.maxAngleDeg = 45.0f;
    uint32_t f = 1;
    float yaw = 0.0f;
    float pitch = 0.0f;

    // Calibrate 75 deg hipfire on BOTH yaw and pitch at 0.12 deg/ct.
    CameraConstants prev = makeFovCam(f++, 75.0f, yaw, pitch);
    for (int i = 0; i < 12; ++i)
    {
        yaw += 25.0f * 0.12f;
        CameraConstants cur = makeFovCam(f++, 75.0f, yaw, pitch);
        tracker.updateCalibration(prev, cur, 25, 0);
        prev = cur;
    }
    for (int i = 0; i < 12; ++i)
    {
        pitch += 20.0f * 0.12f;
        CameraConstants cur = makeFovCam(f++, 75.0f, yaw, pitch);
        tracker.updateCalibration(prev, cur, 0, -20);
        prev = cur;
    }

    // Enter 30 deg ADS scope (true sens = 0.045 deg/ct) and pan YAW-ONLY for 12 frames.
    // On EVERY frame (especially frames 6, 7, 8, 9 when yaw transitions known->trusted while pitch is untouched):
    // 1. Yaw warp must NEVER drop to 0%.
    // 2. Pitch warp must NEVER drop to 0% (independently keeps tan-scaled hipfire pitch).
    // 3. FG anchor warp must NEVER fail with CalibratingSensitivity.
    const float adsFovRad = math::degToRad(30.0f);
    prev = makeFovCam(f++, 30.0f, yaw, pitch);
    for (int step = 1; step <= 12; ++step)
    {
        yaw += 25.0f * 0.045f;
        CameraConstants cur = makeFovCam(f++, 30.0f, yaw, pitch);
        tracker.updateCalibration(prev, cur, 25, 0);
        prev = cur;

        CameraConstants target {};
        float yawOut = 0.0f;
        float pitchOut = 0.0f;
        WarpPauseReason pause = WarpPauseReason::None;
        if (!tracker.computeTargetCamera(cur, 20, -20, cfg, target, yawOut, pitchOut, pause) || yawOut < 0.5f ||
            pitchOut < 0.5f)
        {
            std::fprintf(stderr, "ADS step %d dropout: yawOut=%.4f pitchOut=%.4f pause=%d\n", step, yawOut, pitchOut,
                         static_cast<int>(pause));
            return false;
        }
        if (!tracker.isYawTrustedForFov(adsFovRad) || !tracker.isPitchTrustedForFov(adsFovRad) ||
            !tracker.hasUsableYawCalibration(adsFovRad) || !tracker.hasUsablePitchCalibration(adsFovRad))
        {
            std::fprintf(stderr, "ADS step %d lost FOV trust/usability: yt=%d pt=%d yu=%d pu=%d\n", step,
                         tracker.isYawTrustedForFov(adsFovRad) ? 1 : 0, tracker.isPitchTrustedForFov(adsFovRad) ? 1 : 0,
                         tracker.hasUsableYawCalibration(adsFovRad) ? 1 : 0,
                         tracker.hasUsablePitchCalibration(adsFovRad) ? 1 : 0);
            return false;
        }
        const CameraConstants fgSrc = makeFovCam(f, 30.0f, 0.0f, 0.0f);
        const CameraConstants fgAnc = makeFovCam(f + 1, 30.0f, 1.0f, 0.0f);
        f += 2;
        if (!tracker.computeTargetCameraFromAnchor(fgSrc, fgAnc, 20, -20, cfg, target, yawOut, pitchOut, pause) ||
            pause != WarpPauseReason::None)
        {
            std::fprintf(stderr, "ADS step %d broke FG anchor warp: pause=%d\n", step, static_cast<int>(pause));
            return false;
        }
    }
    if (std::fabs(tracker.signedYawDegPerCountForFov(adsFovRad) - 0.045f) > 0.005f)
    {
        std::fprintf(stderr, "ADS yaw did not converge to 0.045: got %.5f\n",
                     tracker.signedYawDegPerCountForFov(adsFovRad));
        return false;
    }
    return true;
}

bool testInputPhaseWithoutSimEndAndSteadyTurnNoFalseLock()
{
    constexpr float kSens = 0.08f;

    // 1. Game without eSimulationEnd (hasEnd == false): must still lock onto PrevSimStart cleanly.
    {
        CameraTracker tracker;
        const int32_t seq[] = { 12, 0, -10, 8, 0, 14, -9, 0, 11, -12, 0, 9, -8, 0, 10, -7 };
        int32_t prevStart = 0;
        for (size_t i = 0; i < 16; ++i)
        {
            const int32_t dStart = seq[i];
            const int32_t dPrev = prevStart;
            const float yawDeg = static_cast<float>(dPrev) * kSens;
            tracker.observeInputPhaseSample(yawDeg, 0.0f, dStart, 0, true, 0, 0, false, dPrev, 0, i >= 1);
            prevStart = dStart;
        }
        if (!tracker.isInputAnchorPhaseLocked() || tracker.detectedInputAnchorPhase() != InputAnchorPhase::PrevSimStart)
        {
            std::fprintf(stderr, "no-SimEnd PrevSimStart lock failed: locked=%d phase=%d\n",
                         tracker.isInputAnchorPhaseLocked() ? 1 : 0,
                         static_cast<int>(tracker.detectedInputAnchorPhase()));
            return false;
        }
    }

    // 2. Game without eSimulationEnd: must also lock onto Prev2SimStart cleanly.
    {
        CameraTracker tracker;
        const int32_t seq[] = { 12, -10, 14, -8, 16, -12, 10, -14, 12, -8, 16, -10, 14, -12, 10, -16 };
        for (size_t i = 2; i < 16; ++i)
        {
            const float yawDeg = static_cast<float>(seq[i - 2]) * kSens;
            tracker.observeInputPhaseSample(yawDeg, 0.0f, seq[i], 0, true, 0, 0, false, seq[i - 1], 0, true, seq[i - 2],
                                            0, true);
        }
        if (!tracker.isInputAnchorPhaseLocked() ||
            tracker.detectedInputAnchorPhase() != InputAnchorPhase::Prev2SimStart)
        {
            std::fprintf(stderr, "no-SimEnd Prev2SimStart lock failed: locked=%d phase=%d\n",
                         tracker.isInputAnchorPhaseLocked() ? 1 : 0,
                         static_cast<int>(tracker.detectedInputAnchorPhase()));
            return false;
        }
    }

    // 3. Steady unidirectional turn with tiny +/-1 count jitter must NOT false-lock onto an arbitrary lag.
    {
        CameraTracker tracker;
        for (int i = 0; i < 32; ++i)
        {
            const int32_t dStart = 20 + ((i % 2 == 0) ? 1 : -1);
            const int32_t dEnd = 20 + ((i % 3 == 0) ? 2 : -1);
            const int32_t dPrev = 20 + ((i % 2 == 0) ? -1 : 1);
            const float yawDeg = 20.0f * kSens;
            tracker.observeInputPhaseSample(yawDeg, 0.0f, dStart, 0, true, dEnd, 0, true, dPrev, 0, true, dStart, 0,
                                            true);
        }
        if (tracker.isInputAnchorPhaseLocked())
        {
            std::fprintf(stderr, "steady unidirectional turn false-locked onto phase=%d\n",
                         static_cast<int>(tracker.detectedInputAnchorPhase()));
            return false;
        }
    }
    return true;
}

bool testUniversalModeFovBuckets()
{
    CameraTracker tracker;
    const float hipFov = math::degToRad(75.0f);
    const float adsFov = math::degToRad(35.0f);

    // Calibrate hipfire via Universal angle path with fovYRad.
    for (int i = 0; i < 12; ++i)
        tracker.updateCalibrationFromAngles(25.0f * 0.12f, -20.0f * (-0.12f), 25, -20, 25, -20, 16667ull, hipFov);
    if (tracker.cachedFovBucketCount() != 1u || !tracker.isYawTrustedForFov(hipFov) ||
        std::fabs(tracker.signedYawDegPerCountForFov(hipFov) - 0.12f) > 0.005f)
    {
        std::fprintf(stderr, "Universal hipfire FOV bucket failed (count=%zu sens=%.5f)\n",
                     tracker.cachedFovBucketCount(), tracker.signedYawDegPerCountForFov(hipFov));
        return false;
    }

    // Zoom transition frame (75 -> 55 -> 35) must not allocate buckets.
    tracker.updateCalibrationFromAngles(1.0f, 0.0f, 20, 0, 20, 0, 16667ull, math::degToRad(55.0f));
    tracker.updateCalibrationFromAngles(1.0f, 0.0f, 20, 0, 20, 0, 16667ull, adsFov);
    if (tracker.cachedFovBucketCount() != 1u)
    {
        std::fprintf(stderr, "Universal zoom ramp allocated spurious bucket: count=%zu\n",
                     tracker.cachedFovBucketCount());
        return false;
    }

    // Settle and calibrate ADS 35 deg at 0.05 deg/ct.
    for (int i = 0; i < 14; ++i)
        tracker.updateCalibrationFromAngles(25.0f * 0.05f, -20.0f * (-0.05f), 25, -20, 25, -20, 16667ull, adsFov);
    if (tracker.cachedFovBucketCount() != 2u ||
        std::fabs(tracker.signedYawDegPerCountForFov(adsFov) - 0.05f) > 0.005f ||
        std::fabs(tracker.signedYawDegPerCountForFov(hipFov) - 0.12f) > 0.005f)
    {
        std::fprintf(stderr, "Universal ADS bucket disturbed hipfire: count=%zu ads=%.5f hip=%.5f\n",
                     tracker.cachedFovBucketCount(), tracker.signedYawDegPerCountForFov(adsFov),
                     tracker.signedYawDegPerCountForFov(hipFov));
        return false;
    }
    return true;
}

bool testPitchClampNoStillPauseAndFrame0CursorPause()
{
    // 1. Pitch-only mouse motion at +-85 deg look-clamp must NOT trigger CameraStillDuringMouse.
    for (float clampPitch : { 85.0f, -85.0f })
    {
        CameraTracker tracker;
        // Confirm Y-up hint so -85 deg is unambiguous.
        for (uint32_t f = 1; f <= 4; ++f)
            tracker.recordCamera(makeCam(f, 0.0f, 0.0f));

        const CameraConstants clampedCam = makeCam(10, 0.0f, clampPitch);
        for (int i = 0; i < 6; ++i)
            tracker.updateCalibration(clampedCam, clampedCam, 0, -30, 0, -30);
        if (tracker.isPausedDueToStillCamera())
        {
            std::fprintf(stderr, "pitch-only input at %.1f deg clamp falsely triggered still-camera pause\n",
                         clampPitch);
            return false;
        }

        // Horizontal mouse motion at +-85 deg with still camera MUST still trigger menu pause.
        for (int i = 0; i < 4; ++i)
            tracker.updateCalibration(clampedCam, clampedCam, 30, 0, 30, 0);
        if (!tracker.isPausedDueToStillCamera())
        {
            std::fprintf(stderr, "horizontal mouse at %.1f deg still camera failed to trigger menu pause\n",
                         clampPitch);
            return false;
        }
    }

    // 2. Frame-0 external cursor visible pause hook (opt-in; default false for Proton/Wine safety).
    {
        CameraTracker tracker;
        WarpConfig cfg {};
        if (cfg.pauseOnVisibleCursor)
        {
            std::fprintf(stderr, "WarpConfig::pauseOnVisibleCursor must default to false\n");
            return false;
        }
        cfg.autoSensitivity = false;
        cfg.sensitivityYawDegPerCount = 0.10f;
        const CameraConstants cam = makeCam(1, 0.0f, 0.0f);
        CameraConstants target {};
        float yawOut = 0.0f;
        float pitchOut = 0.0f;
        WarpPauseReason pause = WarpPauseReason::None;

        tracker.setExternalCursorVisible(true);
        // Default pauseOnVisibleCursor=false has zero effect on warp, phase probing, or calibration.
        if (!tracker.isExternalCursorVisible() ||
            !tracker.computeTargetCamera(cam, 20, 0, cfg, target, yawOut, pitchOut, pause) ||
            pause != WarpPauseReason::None)
        {
            std::fprintf(stderr, "default pauseOnVisibleCursor=false failed to bypass cursor pause\n");
            return false;
        }

        const int32_t probeSeq[] = { 12, -10, 14, -8, 16, -12, 10, -14, 12, -8, 16, -10, 14, -12, 10, -16 };
        for (size_t i = 1; i < sizeof(probeSeq) / sizeof(probeSeq[0]); ++i)
        {
            const int32_t dStart = probeSeq[i];
            const int32_t dPrev = probeSeq[i - 1];
            const float yawDeg = static_cast<float>(dPrev) * 0.10f;
            tracker.observeInputPhaseSample(yawDeg, 0.0f, dStart, 0, true, dStart, 0, false, dPrev, 0, true);
        }
        if (!tracker.isInputAnchorPhaseLocked() || tracker.detectedInputAnchorPhase() != InputAnchorPhase::PrevSimStart)
        {
            std::fprintf(stderr, "default pauseOnVisibleCursor=false wrongly blocked phase probing\n");
            return false;
        }
        for (int i = 0; i < 8; ++i)
            tracker.updateCalibrationFromAngles(-2.0f, 0.0f, 20, 0, 20, 0, 16667ull);
        if (tracker.measuredYawDegPerCount() <= 0.01f)
        {
            std::fprintf(stderr, "default pauseOnVisibleCursor=false wrongly blocked calibration\n");
            return false;
        }

        // Opt-in pauseOnVisibleCursor=true returns CursorVisible (NOT CameraStillDuringMouse) and
        // gates warp, phase probing, and calibration consistently.
        CameraTracker gated;
        cfg.pauseOnVisibleCursor = true;
        gated.setPauseOnVisibleCursor(true);
        gated.setExternalCursorVisible(true);
        if (!gated.isPauseOnVisibleCursorEnabled() ||
            gated.computeTargetCamera(cam, 20, 0, cfg, target, yawOut, pitchOut, pause) ||
            pause != WarpPauseReason::CursorVisible)
        {
            std::fprintf(stderr, "external cursor visible did not return CursorVisible (pause=%d)\n",
                         static_cast<int>(pause));
            return false;
        }
        for (size_t i = 1; i < sizeof(probeSeq) / sizeof(probeSeq[0]); ++i)
        {
            const int32_t dStart = probeSeq[i];
            const int32_t dPrev = probeSeq[i - 1];
            gated.observeInputPhaseSample(static_cast<float>(dPrev) * 0.10f, 0.0f, dStart, 0, true, dStart, 0, false,
                                          dPrev, 0, true);
        }
        if (gated.isInputAnchorPhaseLocked())
        {
            std::fprintf(stderr, "pauseOnVisibleCursor=true failed to block phase probing\n");
            return false;
        }
        for (int i = 0; i < 10; ++i)
            gated.updateCalibrationFromAngles(-2.0f, 0.0f, 20, 0, 20, 0, 16667ull);
        if (gated.measuredYawDegPerCount() > 0.0f || gated.isPausedDueToStillCamera())
        {
            std::fprintf(stderr, "pauseOnVisibleCursor=true failed to block calibration\n");
            return false;
        }

        // Disabling pauseOnVisibleCursor bypasses the cursor pause hook.
        cfg.pauseOnVisibleCursor = false;
        gated.setPauseOnVisibleCursor(false);
        if (!gated.computeTargetCamera(cam, 20, 0, cfg, target, yawOut, pitchOut, pause) ||
            pause != WarpPauseReason::None)
        {
            std::fprintf(stderr, "pauseOnVisibleCursor=false failed to bypass cursor pause\n");
            return false;
        }

        // Hiding cursor resumes immediately on frame 0.
        cfg.pauseOnVisibleCursor = true;
        gated.setPauseOnVisibleCursor(true);
        gated.setExternalCursorVisible(false);
        if (gated.isExternalCursorVisible() ||
            !gated.computeTargetCamera(cam, 20, 0, cfg, target, yawOut, pitchOut, pause) ||
            pause != WarpPauseReason::None)
        {
            std::fprintf(stderr, "hiding external cursor failed to resume immediately\n");
            return false;
        }
    }
    return true;
}

bool testLowFpsFastFlickCalibration()
{
    CameraTracker tracker;
    // 30 FPS (33.33 ms): 35 deg flick is realistic (1050 deg/s) and must be accepted.
    CameraConstants c0 = makeCam(1, 0.0f, 0.0f);
    c0.timestampUs = 100000;
    CameraConstants c1 = makeCam(2, 35.0f, 0.0f);
    c1.timestampUs = 133333;
    float yawDeg = 0.0f;
    float pitchDeg = 0.0f;
    if (!tracker.extractCameraDeltaDeg(c0, c1, yawDeg, pitchDeg) || std::fabs(yawDeg - 35.0f) > 0.1f)
    {
        std::fprintf(stderr, "30 FPS 35 deg flick was wrongly rejected (yaw=%.3f)\n", yawDeg);
        return false;
    }

    // 120 FPS (8.33 ms): 35 deg in 8 ms (> 25 deg floor) must still be rejected as a cut/glitch.
    CameraConstants cFast = makeCam(3, 35.0f, 0.0f);
    cFast.timestampUs = 108333;
    if (tracker.extractCameraDeltaDeg(c0, cFast, yawDeg, pitchDeg))
    {
        std::fprintf(stderr, "120 FPS 35 deg jump should be rejected\n");
        return false;
    }

    // Calibration via updateCalibrationFromAngles at 33.33 ms accepts 35 deg flicks and locks 0.10 deg/ct.
    for (int i = 0; i < 10; ++i)
        tracker.updateCalibrationFromAngles(35.0f, 0.0f, 350, 0, 350, 0, 33333ull);
    if (!tracker.isYawTrusted() || std::fabs(tracker.measuredYawDegPerCount() - 0.10f) > 0.005f)
    {
        std::fprintf(stderr, "30 FPS fast flick calibration failed: trusted=%d sens=%.5f\n",
                     tracker.isYawTrusted() ? 1 : 0, tracker.measuredYawDegPerCount());
        return false;
    }
    return true;
}

bool testConcurrentCameraTrackerStress()
{
    CameraTracker tracker;
    std::atomic<bool> stop { false };
    std::atomic<bool> failed { false };

    std::thread camWriter(
        [&]()
        {
            float yaw = 0.0f;
            CameraConstants prev = makeCam(1, yaw, 0.0f);
            prev.timestampUs = 100000;
            tracker.recordCamera(prev);
            for (uint32_t f = 2; f <= 2000; ++f)
            {
                yaw += 2.0f;
                CameraConstants cur = makeCam(f, yaw, (f % 2 == 0) ? 5.0f : -5.0f);
                cur.timestampUs = 100000ull + static_cast<uint64_t>(f) * 16667ull;
                tracker.recordCamera(cur);
                tracker.updateCalibration(prev, cur, 20, (f % 2 == 0) ? -10 : 10, 20, 10);
                prev = cur;
            }
            stop.store(true, std::memory_order_release);
        });

    std::thread simWriter(
        [&]()
        {
            uint32_t f = 1;
            while (!stop.load(std::memory_order_acquire))
            {
                const uint64_t ts = 100000ull + static_cast<uint64_t>(f) * 16667ull;
                tracker.recordSimulationStart(f, ts, static_cast<int64_t>(f) * 20, 0, true, f);
                tracker.recordSimulationEnd(f, ts + 4000ull, static_cast<int64_t>(f) * 20 + 5, 0, true, f);
                const int32_t d = (f % 2 == 0) ? 12 : -12;
                tracker.observeInputPhaseSample(static_cast<float>(d) * 0.1f, 0.0f, d, 0, true, d + 2, 0, true, -d, 0,
                                                true);
                ++f;
            }
        });

    std::thread reader(
        [&]()
        {
            WarpConfig cfg {};
            cfg.autoSensitivity = true;
            cfg.latencyReduction = 1.0f;
            while (!stop.load(std::memory_order_acquire))
            {
                CameraConstants latest {};
                if (tracker.latestCamera(latest))
                {
                    CameraConstants target {};
                    float yawOut = 0.0f;
                    float pitchOut = 0.0f;
                    WarpPauseReason pause = WarpPauseReason::None;
                    tracker.computeTargetCamera(latest, 15, -5, cfg, target, yawOut, pitchOut, pause);
                    if (!std::isfinite(yawOut) || !std::isfinite(pitchOut))
                        failed.store(true, std::memory_order_release);
                }
                (void) tracker.isYawTrustedForFov(math::degToRad(75.0f));
                (void) tracker.signedYawDegPerCountForFov(math::degToRad(45.0f));
                (void) tracker.detectedInputAnchorPhase();
                float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f, c4 = 0.0f;
                tracker.inputPhaseCorrelations(c0, c1, c2, c3, c4);
                if (!std::isfinite(c0) || !std::isfinite(c4))
                    failed.store(true, std::memory_order_release);
            }
        });

    std::thread cursorToggler(
        [&]()
        {
            int iter = 0;
            while (!stop.load(std::memory_order_acquire))
            {
                tracker.setExternalCursorVisible((iter & 15) == 0);
                ++iter;
            }
            tracker.setExternalCursorVisible(false);
        });

    camWriter.join();
    simWriter.join();
    reader.join();
    cursorToggler.join();

    if (failed.load(std::memory_order_acquire))
    {
        std::fprintf(stderr, "concurrent CameraTracker stress test observed non-finite output\n");
        return false;
    }
    return true;
}

bool testTranslationParallaxLeadAndDamping()
{
    CameraTracker tracker;
    WarpConfig cfg {};
    cfg.enabled = true;
    cfg.translationLeadScale = 0.5f;
    cfg.maxTranslationLeadMeters = 0.15f;

    uint32_t f = 1;
    uint64_t ts = 100000ull;
    const uint64_t dtUs = 16000ull; // 0.016 s
    CameraConstants prev = makeCam(f++, 0.0f, 0.0f);
    prev.pos = { 0.0f, 0.0f, 0.0f };
    prev.timestampUs = ts;

    // 1. Steady lateral strafe at +6 m/s (0.096 m / 16 ms).
    for (int i = 0; i < 8; ++i)
    {
        ts += dtUs;
        CameraConstants cur = makeCam(f++, 0.0f, 0.0f);
        cur.pos = { prev.pos.x + 0.096f, 0.0f, 0.0f };
        cur.timestampUs = ts;
        tracker.updateCalibration(prev, cur, 0, 0);
        prev = cur;
    }

    const Vec3 vel = tracker.estimatedLinearVelocity();
    if (std::fabs(vel.x - 6.0f) > 0.3f || std::fabs(vel.y) > 0.05f || std::fabs(vel.z) > 0.05f)
    {
        std::fprintf(stderr, "steady strafe velocity mismatch: (%.3f, %.3f, %.3f)\n", vel.x, vel.y, vel.z);
        return false;
    }

    float off[3] {};
    // 20 ms * 0.5 * 6 m/s = 0.06 m lead.
    if (!tracker.computeTranslationLeadOffset(0.020f, cfg, off) || std::fabs(off[0] - 0.06f) > 0.005f)
    {
        std::fprintf(stderr, "steady strafe lead mismatch: (%.4f, %.4f, %.4f)\n", off[0], off[1], off[2]);
        return false;
    }

    // 2. Opt-in default (translationLeadScale == 0) returns zero lead.
    WarpConfig zeroCfg = cfg;
    zeroCfg.translationLeadScale = 0.0f;
    if (tracker.computeTranslationLeadOffset(0.020f, zeroCfg, off) || off[0] != 0.0f)
    {
        std::fprintf(stderr, "zero translationLeadScale should disable lead\n");
        return false;
    }

    // 3. Max meters clamp (100 ms * 1.0 * 6 m/s = 0.6 m -> clamped to 0.15 m).
    WarpConfig clampCfg = cfg;
    clampCfg.translationLeadScale = 1.0f;
    if (!tracker.computeTranslationLeadOffset(0.100f, clampCfg, off) || std::fabs(off[0] - 0.15f) > 1e-4f)
    {
        std::fprintf(stderr, "translation lead max meters clamp failed: %.4f\n", off[0]);
        return false;
    }

    // 4. A/D reversal damping: sudden reversal to -6 m/s damps lead heavily instead of full overshoot.
    ts += dtUs;
    CameraConstants rev = makeCam(f++, 0.0f, 0.0f);
    rev.pos = { prev.pos.x - 0.096f, 0.0f, 0.0f };
    rev.timestampUs = ts;
    tracker.updateCalibration(prev, rev, 0, 0);
    prev = rev;
    if (!tracker.computeTranslationLeadOffset(0.020f, cfg, off) || std::fabs(off[0]) >= 0.02f)
    {
        std::fprintf(stderr, "A/D reversal was not damped: off.x=%.4f\n", off[0]);
        return false;
    }

    // 5. Pause suppression via visible cursor (opt-in; default false does not suppress).
    tracker.setExternalCursorVisible(true);
    if (!tracker.computeTranslationLeadOffset(0.020f, cfg, off))
    {
        std::fprintf(stderr, "default pauseOnVisibleCursor=false wrongly suppressed translation lead\n");
        return false;
    }
    cfg.pauseOnVisibleCursor = true;
    if (tracker.computeTranslationLeadOffset(0.020f, cfg, off) || off[0] != 0.0f)
    {
        std::fprintf(stderr, "visible cursor did not suppress translation lead\n");
        return false;
    }
    tracker.setExternalCursorVisible(false);

    // 6. Teleport rejection (50 m jump in 16 ms = 3125 m/s > 80 m/s).
    ts += dtUs;
    CameraConstants tele = makeCam(f++, 0.0f, 0.0f);
    tele.pos = { prev.pos.x + 50.0f, 0.0f, 0.0f };
    tele.timestampUs = ts;
    tracker.updateCalibration(prev, tele, 0, 0);
    if (tracker.computeTranslationLeadOffset(0.020f, cfg, off) ||
        math::vec3Length(tracker.estimatedLinearVelocity()) > 1e-4f)
    {
        std::fprintf(stderr, "teleport was not rejected from linear velocity\n");
        return false;
    }
    return true;
}

bool testSo3RollPreservationInAnchorWarp()
{
    CameraTracker tracker;
    WarpConfig cfg {};
    cfg.autoSensitivity = false;
    cfg.sensitivityYawDegPerCount = 0.1f;
    cfg.sensitivityPitchDegPerCount = 0.1f;
    cfg.latencyReduction = 0.5f;
    cfg.maxAngleDeg = 20.0f;
    cfg.preserveCameraRoll = true;

    const CameraConstants renderedFrom = makeCam(10, 0.0f, 0.0f);
    // Anchor camera leaned 20 deg roll + 4 deg yaw.
    CameraConstants anchor = makeCam(10, 4.0f, 0.0f);
    const float rollRad = math::degToRad(20.0f);
    const Vec3 rRolled = math::vec3Normalize(
        math::vec3Add(math::vec3Scale(anchor.right, std::cos(rollRad)), math::vec3Scale(anchor.up, std::sin(rollRad))));
    const Vec3 uRolled = math::vec3Normalize(math::vec3Cross(anchor.fwd, rRolled));
    anchor.right = rRolled;
    anchor.up = uRolled;
    anchor.worldToView = math::buildWorldToView(anchor.pos, anchor.right, anchor.up, anchor.fwd);

    CameraConstants target {};
    float yawOut = 0.0f;
    float pitchOut = 0.0f;
    WarpPauseReason pause = WarpPauseReason::None;
    if (!tracker.computeTargetCameraFromAnchor(renderedFrom, anchor, 0, 0, cfg, target, yawOut, pitchOut, pause))
    {
        std::fprintf(stderr, "SO(3) anchor warp failed: pause=%d\n", static_cast<int>(pause));
        return false;
    }
    const float rollDeg = math::radToDeg(std::asin(std::clamp(target.right.y, -1.0f, 1.0f)));
    if (std::fabs(rollDeg) < 8.0f || std::fabs(rollDeg) > 12.0f)
    {
        std::fprintf(stderr, "SO(3) anchor warp dropped camera roll: got %.3f deg expected ~10 deg\n", rollDeg);
        return false;
    }

    // Disabling preserveCameraRoll falls back to 2-DOF yaw/pitch extraction (roll flattened to ~0 deg).
    cfg.preserveCameraRoll = false;
    if (!tracker.computeTargetCameraFromAnchor(renderedFrom, anchor, 0, 0, cfg, target, yawOut, pitchOut, pause))
        return false;
    const float flatRollDeg = math::radToDeg(std::asin(std::clamp(target.right.y, -1.0f, 1.0f)));
    if (std::fabs(flatRollDeg) > 0.5f)
    {
        std::fprintf(stderr, "preserveCameraRoll=false should flatten roll, got %.3f deg\n", flatRollDeg);
        return false;
    }
    return true;
}

bool testOrbitPivotSurvivesSprintFovWobbleAndWalkTurn()
{
    auto makeOrbitCam =
        [](uint32_t frameId, uint64_t tsUs, float fovDeg, float yawDeg, float dist, float lat, Vec3 base = {})
    {
        CameraConstants c = makeCam(frameId, yawDeg, 0.0f);
        c.fovYRad = math::degToRad(fovDeg);
        c.timestampUs = tsUs;
        c.pos = { base.x - c.fwd.x * dist - c.right.x * lat, base.y - c.fwd.y * dist - c.right.y * lat,
                  base.z - c.fwd.z * dist - c.right.z * lat };
        return c;
    };

    CameraTracker tracker;
    uint32_t f = 1;
    uint64_t ts = 100000ull;
    float yaw = 0.0f;
    CameraConstants prev = makeOrbitCam(f++, ts, 75.0f, yaw, 3.0f, 0.5f);
    for (int i = 0; i < 12; ++i)
    {
        yaw += 3.0f;
        ts += 16000ull;
        CameraConstants cur = makeOrbitCam(f++, ts, 75.0f, yaw, 3.0f, 0.5f);
        tracker.updateCalibration(prev, cur, 25, 0);
        prev = cur;
    }
    if (std::fabs(tracker.estimatedPivotDistance() - 3.0f) > 0.15f)
    {
        std::fprintf(stderr, "orbit pivot sprint warmup failed: %.3f\n", tracker.estimatedPivotDistance());
        return false;
    }

    // Minor sprint FOV wobble (0.01 rad ~= 0.57 deg) must decay gently rather than wipe pivot to 0.
    yaw += 3.0f;
    ts += 16000ull;
    CameraConstants wobble = makeOrbitCam(f++, ts, 75.0f + math::radToDeg(0.01f), yaw, 3.0f, 0.5f);
    tracker.updateCalibration(prev, wobble, 25, 0);
    prev = wobble;
    if (tracker.pivotSampleCount() == 0u || std::fabs(tracker.estimatedPivotDistance() - 3.0f) > 0.25f)
    {
        std::fprintf(stderr, "minor sprint FOV wobble wiped pivot: count=%u dist=%.3f\n", tracker.pivotSampleCount(),
                     tracker.estimatedPivotDistance());
        return false;
    }

    // Walking slowly forward while orbiting preserves pivot lock (does not wipe).
    Vec3 playerPos {};
    for (int i = 0; i < 6; ++i)
    {
        yaw += 3.0f;
        ts += 16000ull;
        playerPos.z += 0.04f; // ~2.5 m/s walk
        CameraConstants cur = makeOrbitCam(f++, ts, 75.0f, yaw, 3.0f, 0.5f, playerPos);
        tracker.updateCalibration(prev, cur, 25, 0);
        prev = cur;
    }
    if (tracker.estimatedPivotDistance() <= 0.0f || std::fabs(tracker.estimatedPivotDistance() - 3.0f) > 0.4f)
    {
        std::fprintf(stderr, "walking+turning lost orbit pivot: %.3f\n", tracker.estimatedPivotDistance());
        return false;
    }
    return true;
}

bool testHuberIrlsFastCalibAndBootstrap()
{
    // 1. Huber-IRLS slope estimator rejects strong outlier spikes and converges cleanly.
    const float samples[6] = { 0.080f, 0.081f, 0.450f, 0.079f, 0.080f, 0.081f };
    const uint32_t weights[6] = { 20u, 20u, 20u, 20u, 20u, 20u };
    const float est = CameraTracker::computeHuberIrlsSlope(samples, weights, 6u, 0.08f, 0.015f);
    if (std::fabs(est - 0.080f) > 0.006f)
    {
        std::fprintf(stderr, "Huber-IRLS failed to reject spike: got %.5f expected ~0.080\n", est);
        return false;
    }

    // 2. Yaw -> pitch magnitude bootstrap: once yaw calibrates and pitch receives 1 clean vertical frame
    //    (|dy| >= 3, |pitch| >= 0.05 deg), pitch becomes immediately usable with correct sign before 6+ frames.
    CameraTracker tracker;
    const float fovRad = math::degToRad(75.0f);
    for (int i = 0; i < 10; ++i)
        tracker.updateCalibrationFromAngles(25.0f * 0.10f, 0.0f, 25, 0, 25, 0, 16667ull, fovRad);
    if (!tracker.isYawTrustedForFov(fovRad) || tracker.hasUsablePitchCalibration(fovRad))
    {
        std::fprintf(stderr, "bootstrap precondition mismatch\n");
        return false;
    }
    // Single clean vertical frame (non-inverted: negative dy -> positive pitch).
    tracker.updateCalibrationFromAngles(0.0f, 0.4f, 0, -4, 0, -4, 16667ull, fovRad);
    if (!tracker.hasUsablePitchCalibration(fovRad) || tracker.isPitchTrustedForFov(fovRad) ||
        std::fabs(tracker.signedPitchDegPerCountForFov(fovRad) - (-0.10f)) > 0.01f)
    {
        std::fprintf(stderr, "yaw->pitch bootstrap mismatch: usable=%d trusted=%d sens=%.5f\n",
                     tracker.hasUsablePitchCalibration(fovRad) ? 1 : 0, tracker.isPitchTrustedForFov(fovRad) ? 1 : 0,
                     tracker.signedPitchDegPerCountForFov(fovRad));
        return false;
    }
    return true;
}

bool testContinuousFovExponentAndMouseAccel()
{
    // 1. Game using constant deg/count across hipfire (75 deg) and ADS (35 deg) -> gamma converges toward 0.0.
    {
        CameraTracker tracker;
        const float hip = math::degToRad(75.0f);
        const float ads = math::degToRad(35.0f);
        for (int i = 0; i < 12; ++i)
            tracker.updateCalibrationFromAngles(25.0f * 0.10f, 0.0f, 25, 0, 25, 0, 16667ull, hip);
        for (int i = 0; i < 14; ++i)
            tracker.updateCalibrationFromAngles(25.0f * 0.10f, 0.0f, 25, 0, 25, 0, 16667ull, ads);
        if (tracker.fovScaleExponent() > 0.25f)
        {
            std::fprintf(stderr, "constant-sens FOV exponent should approach 0, got %.3f\n",
                         tracker.fovScaleExponent());
            return false;
        }
    }

    // 2. Game using tan(fov/2) scaling -> gamma stays near 1.0.
    {
        CameraTracker tracker;
        const float hip = math::degToRad(75.0f);
        const float ads = math::degToRad(35.0f);
        const float adsSens = 0.10f * (std::tan(ads * 0.5f) / std::tan(hip * 0.5f));
        for (int i = 0; i < 12; ++i)
            tracker.updateCalibrationFromAngles(25.0f * 0.10f, 0.0f, 25, 0, 25, 0, 16667ull, hip);
        for (int i = 0; i < 14; ++i)
            tracker.updateCalibrationFromAngles(25.0f * adsSens, 0.0f, 25, 0, 25, 0, 16667ull, ads);
        if (tracker.fovScaleExponent() < 0.85f)
        {
            std::fprintf(stderr, "tan-scaled FOV exponent should stay near 1, got %.3f\n", tracker.fovScaleExponent());
            return false;
        }
    }

    // 3. Speed-dependent mouse accel detection: |deg/count| = 0.06 + 0.00001 * speed.
    {
        CameraTracker tracker;
        const int32_t counts[] = { 10, 25, 40, 60, 80, 100 };
        for (int cycle = 0; cycle < 4; ++cycle)
        {
            for (int32_t c : counts)
            {
                const float speed = static_cast<float>(c) / 0.016f;
                const float sens = 0.06f + 1e-5f * speed;
                tracker.updateCalibrationFromAngles(static_cast<float>(c) * sens, 0.0f, c, 0, c, 0, 16000ull);
            }
        }
        if (!tracker.isMouseAccelDetected())
        {
            std::fprintf(stderr, "expected speed-dependent mouse accel to be detected\n");
            return false;
        }
    }
    return true;
}

bool testProfileExportImportAndDpiOverride()
{
    CameraTracker src;
    src.recordCamera(makeCam(1, 0.0f, 0.0f));
    src.recordCamera(makeCam(2, 0.0f, 0.0f));
    src.recordCamera(makeCam(3, 0.0f, 0.0f));
    for (int i = 0; i < 12; ++i)
        src.updateCalibrationFromAngles(25.0f * 0.08f, -20.0f * (-0.08f), 25, -20, 25, -20, 16667ull,
                                        math::degToRad(75.0f));

    CalibrationProfile p {};
    src.exportProfile(p, 0xCAFEull, 1790000000ull);
    if (!isValidCalibrationProfile(p) || !p.hasWorldUp || std::fabs(p.hipfireYawPerCount - 0.08f) > 0.005f)
    {
        std::fprintf(stderr, "exportProfile invalid or mismatched\n");
        return false;
    }

    // Fresh tracker importing cached profile is trusted from frame 1 (zero warmup!).
    CameraTracker dst;
    if (!dst.importProfile(p) || !dst.isYawTrusted() || !dst.isPitchTrusted() ||
        std::fabs(dst.measuredYawDegPerCount() - 0.08f) > 0.005f)
    {
        std::fprintf(stderr, "importProfile failed to seed trusted zero-warmup state\n");
        return false;
    }

    // If user switched DPI (0.08 -> 0.14 deg/count = 1.75x), contradictionStreak cleanly revokes & recalibrates.
    for (int i = 0; i < 25; ++i)
        dst.updateCalibrationFromAngles(40.0f * 0.14f, 0.0f, 40, 0, 40, 0, 16667ull);
    if (!dst.isYawTrusted() || std::fabs(dst.measuredYawDegPerCount() - 0.14f) > 0.01f)
    {
        std::fprintf(stderr, "seeded profile failed to recalibrate after DPI shift: trusted=%d sens=%.5f\n",
                     dst.isYawTrusted() ? 1 : 0, dst.measuredYawDegPerCount());
        return false;
    }
    return true;
}

} // namespace

bool testInputPhaseLockedSwitchHysteresis()
{
    constexpr float kSens = 0.10f;
    CameraTracker tracker;
    // Lock onto PrevSimStart with a clear modulation wave where PrevSimStart == 1.00.
    const int32_t lockSeq[] = { 12, -10, 14, -8, 16, -12, 10, -14, 12, -8, 16, -10, 14, -12, 10, -16, 12, -10 };
    for (size_t i = 2; i < sizeof(lockSeq) / sizeof(lockSeq[0]); ++i)
    {
        const int32_t dStart = lockSeq[i];
        const int32_t dPrev = lockSeq[i - 1];
        const int32_t dPrev2 = lockSeq[i - 2];
        const int32_t dEnd = dStart + ((i % 2 == 0) ? 3 : -3);
        tracker.observeInputPhaseSample(static_cast<float>(dPrev) * kSens, 0.0f, dStart, 0, true, dEnd, 0, true, dPrev,
                                        0, true, dPrev2, 0, true);
    }
    if (!tracker.isInputAnchorPhaseLocked() || tracker.detectedInputAnchorPhase() != InputAnchorPhase::PrevSimStart)
    {
        std::fprintf(stderr, "hysteresis test failed to lock PrevSimStart (phase=%d)\n",
                     static_cast<int>(tracker.detectedInputAnchorPhase()));
        return false;
    }

    // Feed a smooth ramp where PrevMidSimStart is ~1.00 and PrevSimStart is ~0.99 (gap ~0.01 < 0.04):
    // must NOT flip away from the already-locked PrevSimStart phase (TLOU2 20:24:17 repro).
    const int32_t smoothWave[] = { 4, 8, 12, 16, 20, 22, 20, 16, 12, 8, 4, 0, -4, -8, -12, -16, -20, -22, -20, -16 };
    for (int rep = 0; rep < 2; ++rep)
    {
        for (size_t i = 2; i < sizeof(smoothWave) / sizeof(smoothWave[0]); ++i)
        {
            const int32_t dStart = smoothWave[i];
            const int32_t dPrev = smoothWave[i - 1];
            const int32_t dPrev2 = smoothWave[i - 2];
            const int32_t dEnd = dStart + ((i % 2 == 0) ? 2 : -2);
            const float yawDeg = 0.5f * static_cast<float>(dPrev + dPrev2) * kSens;
            tracker.observeInputPhaseSample(yawDeg, 0.0f, dStart, 0, true, dEnd, 0, true, dPrev, 0, true, dPrev2, 0,
                                            true);
        }
    }
    float cStart = 0.0f, cEnd = 0.0f, cPrev = 0.0f, cPrevMid = 0.0f, cPrev2 = 0.0f;
    tracker.inputPhaseCorrelations(cStart, cEnd, cPrev, cPrevMid, cPrev2);
    if (tracker.detectedInputAnchorPhase() != InputAnchorPhase::PrevSimStart)
    {
        std::fprintf(stderr,
                     "locked PrevSimStart wrongly flipped on tiny gap: phase=%d corr=(%.4f, %.4f, %.4f, %.4f, %.4f)\n",
                     static_cast<int>(tracker.detectedInputAnchorPhase()), cStart, cEnd, cPrev, cPrevMid, cPrev2);
        return false;
    }

    // Genuine phase shift (SimStart=1.00 vs PrevSimStart low): MUST switch cleanly.
    const int32_t shiftSeq[] = { 14, -12, 16, -14, 12, -16, 10, -10 };
    int32_t prev1 = 0;
    int32_t prev2 = 0;
    for (int i = 0; i < 48; ++i)
    {
        const int32_t dStart = shiftSeq[i % 8];
        const int32_t dEnd = dStart + ((i % 2 == 0) ? 4 : -4);
        tracker.observeInputPhaseSample(static_cast<float>(dStart) * kSens, 0.0f, dStart, 0, true, dEnd, 0, true, prev1,
                                        0, true, prev2, 0, true);
        prev2 = prev1;
        prev1 = dStart;
    }
    if (tracker.detectedInputAnchorPhase() != InputAnchorPhase::SimStart)
    {
        std::fprintf(stderr, "genuine phase shift failed to switch to SimStart (phase=%d)\n",
                     static_cast<int>(tracker.detectedInputAnchorPhase()));
        return false;
    }
    return true;
}

bool testLockedSensDampingAndRealShift()
{
    CameraTracker tracker;
    constexpr float kBaseSens = 0.110f;
    // Lock yaw and pitch cleanly at 0.110 deg/count.
    for (int i = 0; i < 20; ++i)
        tracker.updateCalibrationFromAngles(-20.0f * kBaseSens, -20.0f * kBaseSens, 20, 20, 20, 20, 16667ull);
    if (!tracker.isYawTrusted() || !tracker.isPitchTrusted() ||
        std::fabs(tracker.measuredYawDegPerCount() - kBaseSens) > 0.003f)
    {
        std::fprintf(stderr, "locked sens damping test failed to lock base sens (yaw=%.4f trusted=%d)\n",
                     tracker.measuredYawDegPerCount(), tracker.isYawTrusted() ? 1 : 0);
        return false;
    }

    // Feed alternating +-7% bursts around 0.110 (mimicking TLOU2 11.7% pp oscillation).
    // Locked EMA damping (0.015) must keep excursion tightly bounded under both short (8-frame)
    // and sustained (30-frame / 0.5 s @ 60 FPS) noise bursts.
    float minYaw = tracker.measuredYawDegPerCount();
    float maxYaw = minYaw;
    for (int i = 0; i < 60; ++i)
    {
        const float factor = ((i / 8) % 2 == 0) ? 1.07f : 0.93f;
        const float yawDeg = -20.0f * kBaseSens * factor;
        tracker.updateCalibrationFromAngles(yawDeg, -20.0f * kBaseSens, 20, 20, 20, 20, 16667ull);
        const float cur = tracker.measuredYawDegPerCount();
        minYaw = (std::min) (minYaw, cur);
        maxYaw = (std::max) (maxYaw, cur);
    }
    const float ppPct = ((maxYaw - minYaw) / kBaseSens) * 100.0f;
    if (ppPct > 2.5f)
    {
        std::fprintf(stderr, "locked sens swung too much under 8-frame +-7%% noise: [%.4f, %.4f] (%.2f%% pp)\n", minYaw,
                     maxYaw, ppPct);
        return false;
    }

    float burstMin = tracker.measuredYawDegPerCount();
    float burstMax = burstMin;
    for (int i = 0; i < 30; ++i)
    {
        const float yawDeg = -20.0f * kBaseSens * 1.07f;
        tracker.updateCalibrationFromAngles(yawDeg, -20.0f * kBaseSens, 20, 20, 20, 20, 16667ull);
        const float cur = tracker.measuredYawDegPerCount();
        burstMin = (std::min) (burstMin, cur);
        burstMax = (std::max) (burstMax, cur);
    }
    const float burstPpPct = ((burstMax - burstMin) / kBaseSens) * 100.0f;
    if (burstPpPct >= 5.0f)
    {
        std::fprintf(stderr, "locked sens swung too much under 30-frame +7%% burst: [%.4f, %.4f] (%.2f%% pp)\n",
                     burstMin, burstMax, burstPpPct);
        return false;
    }

    // Genuine 1.6x sensitivity shift must still re-lock cleanly via contradictionStreak.
    constexpr float kNewSens = 0.110f * 1.6f;
    for (int i = 0; i < 24; ++i)
        tracker.updateCalibrationFromAngles(-20.0f * kNewSens, -20.0f * kBaseSens, 20, 20, 20, 20, 16667ull);
    if (!tracker.isYawTrusted() || std::fabs(tracker.measuredYawDegPerCount() - kNewSens) > 0.015f)
    {
        std::fprintf(stderr, "real 1.6x sens shift failed to re-lock (yaw=%.4f expected=%.4f trusted=%d)\n",
                     tracker.measuredYawDegPerCount(), kNewSens, tracker.isYawTrusted() ? 1 : 0);
        return false;
    }
    return true;
}

bool testRollDiffHysteresis()
{
    auto makeRolledCam = [](uint32_t frameId, float yawDeg, float rollDeg) -> CameraConstants
    {
        CameraConstants c = makeCam(frameId, yawDeg, 0.0f);
        const float r = math::degToRad(rollDeg);
        const float cr = std::cos(r);
        const float sr = std::sin(r);
        const Vec3 baseR = c.right;
        const Vec3 baseU = c.up;
        c.right = math::vec3Add(math::vec3Scale(baseR, cr), math::vec3Scale(baseU, sr));
        c.up = math::vec3Add(math::vec3Scale(baseR, -sr), math::vec3Scale(baseU, cr));
        c.worldToView = math::buildWorldToView(c.pos, c.right, c.up, c.fwd, false);
        return c;
    };

    CameraTracker tracker;
    WarpConfig cfg {};
    cfg.enabled = true;
    cfg.autoSensitivity = false;
    cfg.sensitivityYawDegPerCount = 0.10f;
    cfg.sensitivityPitchDegPerCount = 0.10f;
    cfg.latencyReduction = 0.5f;
    cfg.preserveCameraRoll = true;
    cfg.maxAngleDeg = 20.0f;

    const CameraConstants renderedFrom = makeRolledCam(1, 0.0f, 0.0f);
    auto evalRoll = [&](float anchorRollDeg) -> float
    {
        const CameraConstants anchor = makeRolledCam(2, 10.0f, anchorRollDeg);
        CameraConstants target {};
        float yawOut = 0.0f;
        float pitchOut = 0.0f;
        WarpPauseReason pause = WarpPauseReason::None;
        if (!tracker.computeTargetCameraFromAnchor(renderedFrom, anchor, 0, 0, cfg, target, yawOut, pitchOut, pause))
            return -1.0f;
        return std::fabs(target.right.y);
    };

    // 1. Inside deadband [0.008, 0.015] from idle (~0.70 deg): stays in yaw/pitch branch (roll flattened to ~0).
    const float initMid = evalRoll(0.70f);
    if (initMid < 0.0f || initMid > 1e-4f)
    {
        std::fprintf(stderr, "roll hysteresis wrongly entered SO(3) inside deadband (|r.y|=%.5f)\n", initMid);
        return false;
    }

    // 2. Above 0.015 (~1.50 deg): enters SO(3) branch and preserves half roll (~0.0131).
    const float entered = evalRoll(1.50f);
    if (entered < 0.005f)
    {
        std::fprintf(stderr, "roll hysteresis failed to enter SO(3) above 0.015 (|r.y|=%.5f)\n", entered);
        return false;
    }

    // 3. Back inside deadband (~0.70 deg, sin=0.0122 and ~0.52 deg, sin=0.0091): must STAY in SO(3) branch.
    const float heldMid = evalRoll(0.70f);
    const float heldLow = evalRoll(0.52f);
    if (heldMid < 0.003f || heldLow < 0.002f)
    {
        std::fprintf(stderr, "roll hysteresis exited early inside deadband (mid=%.5f low=%.5f)\n", heldMid, heldLow);
        return false;
    }

    // 4. Below 0.008 (~0.25 deg, sin=0.0044): exits SO(3) branch cleanly back to yaw/pitch.
    const float exited = evalRoll(0.25f);
    if (exited < 0.0f || exited > 1e-4f)
    {
        std::fprintf(stderr, "roll hysteresis failed to exit SO(3) below 0.008 (|r.y|=%.5f)\n", exited);
        return false;
    }
    return true;
}

bool testResetInputAnchorPhasePreservesCalib()
{
    CameraTracker tracker;
    // Establish world-up hint and locked sensitivity.
    for (uint32_t f = 1; f <= 5; ++f)
        tracker.recordCamera(makeCam(f, 0.0f, 0.0f));
    for (int i = 0; i < 16; ++i)
        tracker.updateCalibrationFromAngles(-2.0f, -2.0f, 20, 20, 20, 20, 16667ull);

    // Lock PrevSimStart phase.
    const int32_t seq[] = { 12, -10, 14, -8, 16, -12, 10, -14, 12, -8, 16, -10, 14, -12, 10, -16 };
    for (size_t i = 1; i < sizeof(seq) / sizeof(seq[0]); ++i)
        tracker.observeInputPhaseSample(static_cast<float>(seq[i - 1]) * 0.10f, 0.0f, seq[i], 0, true, seq[i], 0, false,
                                        seq[i - 1], 0, true);

    if (!tracker.isYawTrusted() || !tracker.isPitchTrusted() || !tracker.isInputAnchorPhaseLocked() ||
        tracker.detectedInputAnchorPhase() != InputAnchorPhase::PrevSimStart)
    {
        std::fprintf(stderr, "resetInputAnchorPhase setup failed\n");
        return false;
    }
    const float yawBefore = tracker.measuredYawDegPerCount();
    Vec3 upBefore {};
    const bool hadUpBefore = tracker.getWorldUpHint(upBefore);

    tracker.resetInputAnchorPhase();

    float cStart = 1.0f, cEnd = 1.0f, cPrev = 1.0f, cMid = 1.0f, cPrev2 = 1.0f;
    tracker.inputPhaseCorrelations(cStart, cEnd, cPrev, cMid, cPrev2);
    Vec3 upAfter {};
    const bool hadUpAfter = tracker.getWorldUpHint(upAfter);
    if (tracker.isInputAnchorPhaseLocked() || tracker.detectedInputAnchorPhase() != InputAnchorPhase::SimStart ||
        cStart != 0.0f || cEnd != 0.0f || cPrev != 0.0f || cMid != 0.0f || cPrev2 != 0.0f)
    {
        std::fprintf(stderr, "resetInputAnchorPhase failed to clear phase state\n");
        return false;
    }
    if (!tracker.isYawTrusted() || !tracker.isPitchTrusted() ||
        std::fabs(tracker.measuredYawDegPerCount() - yawBefore) > 1e-6f || hadUpAfter != hadUpBefore)
    {
        std::fprintf(stderr, "resetInputAnchorPhase wrongly modified locked calib or world-up\n");
        return false;
    }
    return true;
}

bool testInputAnchorPhaseModeCache()
{
    constexpr float kSens = 0.10f;
    CameraTracker tracker;

    // 1. In 1x mode, lock PrevMidSimStart.
    const int32_t wave1x[] = { 4, 8, 12, 16, 20, 22, 20, 16, 12, 8, 4, 0, -4, -8, -12, -16, -20, -22, -20, -16 };
    for (size_t i = 2; i < sizeof(wave1x) / sizeof(wave1x[0]); ++i)
    {
        const int32_t dStart = wave1x[i];
        const int32_t dEnd = dStart + ((i % 2 == 0) ? 2 : -2);
        const int32_t dPrev = wave1x[i - 1];
        const int32_t dPrev2 = wave1x[i - 2];
        const float yawDeg = 0.5f * static_cast<float>(dPrev + dPrev2) * kSens;
        tracker.observeInputPhaseSample(yawDeg, 0.0f, dStart, 0, true, dEnd, 0, true, dPrev, 0, true, dPrev2, 0, true);
    }
    if (!tracker.isInputAnchorPhaseLocked() || tracker.detectedInputAnchorPhase() != InputAnchorPhase::PrevMidSimStart)
    {
        std::fprintf(stderr, "phase cache test failed to lock 1x PrevMidSimStart (phase=%d)\n",
                     static_cast<int>(tracker.detectedInputAnchorPhase()));
        return false;
    }

    // Same-mode call must be a no-op.
    tracker.switchInputAnchorPhaseMode(false);
    if (!tracker.isInputAnchorPhaseLocked() || tracker.detectedInputAnchorPhase() != InputAnchorPhase::PrevMidSimStart)
    {
        std::fprintf(stderr, "same-mode switchInputAnchorPhaseMode(false) should be a no-op\n");
        return false;
    }

    // 2. First switch to FG: no cached FG phase yet -> SimStart [probing].
    tracker.switchInputAnchorPhaseMode(true);
    if (tracker.isInputAnchorPhaseLocked() || tracker.detectedInputAnchorPhase() != InputAnchorPhase::SimStart)
    {
        std::fprintf(stderr, "first switch to FG should start at SimStart [probing] (locked=%d phase=%d)\n",
                     tracker.isInputAnchorPhaseLocked() ? 1 : 0, static_cast<int>(tracker.detectedInputAnchorPhase()));
        return false;
    }

    // Lock SimStart in FG.
    const int32_t waveFg[] = { 14, -12, 16, -14, 12, -16, 10, -10 };
    int32_t prev1 = 0;
    int32_t prev2 = 0;
    for (int i = 0; i < 16; ++i)
    {
        const int32_t dStart = waveFg[i % 8];
        const int32_t dEnd = dStart + ((i % 2 == 0) ? 4 : -4);
        tracker.observeInputPhaseSample(static_cast<float>(dStart) * kSens, 0.0f, dStart, 0, true, dEnd, 0, true, prev1,
                                        0, true, prev2, 0, true);
        prev2 = prev1;
        prev1 = dStart;
    }
    if (!tracker.isInputAnchorPhaseLocked() || tracker.detectedInputAnchorPhase() != InputAnchorPhase::SimStart)
    {
        std::fprintf(stderr, "phase cache test failed to lock FG SimStart (phase=%d)\n",
                     static_cast<int>(tracker.detectedInputAnchorPhase()));
        return false;
    }

    // 3. Switch back to 1x: immediately restores PrevMidSimStart [locked] with cleared correlations.
    tracker.switchInputAnchorPhaseMode(false);
    float cStart = 1.0f, cEnd = 1.0f, cPrev = 1.0f, cMid = 1.0f, cPrev2 = 1.0f;
    tracker.inputPhaseCorrelations(cStart, cEnd, cPrev, cMid, cPrev2);
    if (!tracker.isInputAnchorPhaseLocked() ||
        tracker.detectedInputAnchorPhase() != InputAnchorPhase::PrevMidSimStart || cStart != 0.0f || cMid != 0.0f)
    {
        std::fprintf(stderr, "switch FG->1x failed to restore cached PrevMidSimStart (locked=%d phase=%d mid=%.2f)\n",
                     tracker.isInputAnchorPhaseLocked() ? 1 : 0, static_cast<int>(tracker.detectedInputAnchorPhase()),
                     cMid);
        return false;
    }

    // 4. Switch back to FG: immediately restores SimStart [locked].
    tracker.switchInputAnchorPhaseMode(true);
    if (!tracker.isInputAnchorPhaseLocked() || tracker.detectedInputAnchorPhase() != InputAnchorPhase::SimStart)
    {
        std::fprintf(stderr, "switch 1x->FG failed to restore cached SimStart (locked=%d phase=%d)\n",
                     tracker.isInputAnchorPhaseLocked() ? 1 : 0, static_cast<int>(tracker.detectedInputAnchorPhase()));
        return false;
    }

    // 5. Background probing after restore can still switch away once coherent samples disagree.
    prev1 = 0;
    prev2 = 0;
    for (int i = 0; i < 24; ++i)
    {
        const int32_t dStart = waveFg[i % 8];
        const int32_t dEnd = dStart + ((i % 2 == 0) ? 4 : -4);
        const int32_t dPrev = prev1;
        tracker.observeInputPhaseSample(static_cast<float>(dPrev) * kSens, 0.0f, dStart, 0, true, dEnd, 0, true, dPrev,
                                        0, true, prev2, 0, true);
        prev2 = prev1;
        prev1 = dStart;
    }
    if (tracker.detectedInputAnchorPhase() != InputAnchorPhase::PrevSimStart)
    {
        std::fprintf(stderr, "restored FG phase failed to re-probe/switch on new cadence (phase=%d)\n",
                     static_cast<int>(tracker.detectedInputAnchorPhase()));
        return false;
    }

    // 6. reset() clears both cached mode phases.
    tracker.reset();
    tracker.switchInputAnchorPhaseMode(true);
    if (tracker.isInputAnchorPhaseLocked() || tracker.detectedInputAnchorPhase() != InputAnchorPhase::SimStart)
    {
        std::fprintf(stderr, "reset() failed to clear cached FG phase\n");
        return false;
    }
    tracker.switchInputAnchorPhaseMode(false);
    if (tracker.isInputAnchorPhaseLocked() || tracker.detectedInputAnchorPhase() != InputAnchorPhase::SimStart)
    {
        std::fprintf(stderr, "reset() failed to clear cached 1x phase\n");
        return false;
    }
    return true;
}

bool testInputAnchorPhaseMultiplierCache()
{
    constexpr float kSens = 0.10f;
    CameraTracker tracker;

    const auto lockPhase = [&](InputAnchorPhase target) -> bool
    {
        if (target == InputAnchorPhase::PrevMidSimStart)
        {
            const int32_t wave[] = { 4, 8, 12, 16, 20, 22, 20, 16, 12, 8, 4, 0, -4, -8, -12, -16, -20, -22, -20, -16 };
            for (size_t i = 2; i < sizeof(wave) / sizeof(wave[0]); ++i)
            {
                const int32_t dStart = wave[i];
                const int32_t dEnd = dStart + ((i % 2 == 0) ? 2 : -2);
                const int32_t dPrev = wave[i - 1];
                const int32_t dPrev2 = wave[i - 2];
                const float yawDeg = 0.5f * static_cast<float>(dPrev + dPrev2) * kSens;
                tracker.observeInputPhaseSample(yawDeg, 0.0f, dStart, 0, true, dEnd, 0, true, dPrev, 0, true, dPrev2, 0,
                                                true);
            }
        }
        else
        {
            const int32_t wave[] = { 14, -12, 16, -14, 12, -16, 10, -10 };
            int32_t prev1 = 0;
            int32_t prev2 = 0;
            for (int i = 0; i < 16; ++i)
            {
                const int32_t dStart = wave[i % 8];
                const int32_t dEnd = (i % 2 == 0) ? (dStart + 10) : (dStart - 10);
                int32_t driven = dStart;
                if (target == InputAnchorPhase::SimEnd)
                    driven = dEnd;
                else if (target == InputAnchorPhase::PrevSimStart)
                    driven = prev1;
                else if (target == InputAnchorPhase::Prev2SimStart)
                    driven = prev2;
                tracker.observeInputPhaseSample(static_cast<float>(driven) * kSens, 0.0f, dStart, 0, true, dEnd, 0,
                                                true, prev1, 0, true, prev2, 0, true);
                prev2 = prev1;
                prev1 = dStart;
            }
        }
        return tracker.isInputAnchorPhaseLocked() && tracker.detectedInputAnchorPhase() == target;
    };

    // 1. Lock PrevMidSimStart in 1x.
    if (!lockPhase(InputAnchorPhase::PrevMidSimStart))
    {
        std::fprintf(stderr, "mult phase cache failed to lock 1x PrevMidSimStart (phase=%d)\n",
                     static_cast<int>(tracker.detectedInputAnchorPhase()));
        return false;
    }

    // Same-multiplier calls (1u and 0u -> clamped 1u) must be no-ops preserving correlations.
    float cStart = 0.0f, cEnd = 0.0f, cPrev = 0.0f, cMid = 0.0f, cPrev2 = 0.0f;
    tracker.switchInputAnchorPhaseMultiplier(1u);
    tracker.switchInputAnchorPhaseMultiplier(0u);
    tracker.inputPhaseCorrelations(cStart, cEnd, cPrev, cMid, cPrev2);
    if (!tracker.isInputAnchorPhaseLocked() ||
        tracker.detectedInputAnchorPhase() != InputAnchorPhase::PrevMidSimStart || cMid <= 0.7f)
    {
        std::fprintf(stderr, "same-multiplier 1x/0u switch should be a no-op (locked=%d phase=%d mid=%.2f)\n",
                     tracker.isInputAnchorPhaseLocked() ? 1 : 0, static_cast<int>(tracker.detectedInputAnchorPhase()),
                     cMid);
        return false;
    }

    // 2. 1x -> 2x: fresh probing, lock SimStart.
    tracker.switchInputAnchorPhaseMultiplier(2u);
    if (tracker.isInputAnchorPhaseLocked() || tracker.detectedInputAnchorPhase() != InputAnchorPhase::SimStart)
    {
        std::fprintf(stderr, "1x->2x first switch should start at SimStart [probing]\n");
        return false;
    }
    if (!lockPhase(InputAnchorPhase::SimStart))
    {
        std::fprintf(stderr, "mult phase cache failed to lock 2x SimStart (phase=%d)\n",
                     static_cast<int>(tracker.detectedInputAnchorPhase()));
        return false;
    }

    // 3. 2x -> 4x: independent slot, fresh probing, lock PrevSimStart.
    tracker.switchInputAnchorPhaseMultiplier(4u);
    if (tracker.isInputAnchorPhaseLocked() || tracker.detectedInputAnchorPhase() != InputAnchorPhase::SimStart)
    {
        std::fprintf(stderr, "2x->4x first switch should start at SimStart [probing]\n");
        return false;
    }
    if (!lockPhase(InputAnchorPhase::PrevSimStart))
    {
        std::fprintf(stderr, "mult phase cache failed to lock 4x PrevSimStart (phase=%d)\n",
                     static_cast<int>(tracker.detectedInputAnchorPhase()));
        return false;
    }

    // 4. 4x -> 6x: independent slot, fresh probing, lock SimEnd.
    tracker.switchInputAnchorPhaseMultiplier(6u);
    if (tracker.isInputAnchorPhaseLocked() || tracker.detectedInputAnchorPhase() != InputAnchorPhase::SimStart)
    {
        std::fprintf(stderr, "4x->6x first switch should start at SimStart [probing]\n");
        return false;
    }
    if (!lockPhase(InputAnchorPhase::SimEnd))
    {
        std::fprintf(stderr, "mult phase cache failed to lock 6x SimEnd (phase=%d)\n",
                     static_cast<int>(tracker.detectedInputAnchorPhase()));
        return false;
    }

    // Clamping > kMaxPhaseCacheMultiplier (e.g. 9u -> 6u) must be a no-op while in 6x.
    tracker.switchInputAnchorPhaseMultiplier(9u);
    tracker.inputPhaseCorrelations(cStart, cEnd, cPrev, cMid, cPrev2);
    if (!tracker.isInputAnchorPhaseLocked() || tracker.detectedInputAnchorPhase() != InputAnchorPhase::SimEnd ||
        cEnd <= 0.7f)
    {
        std::fprintf(stderr, "same-multiplier clamped 9u->6u switch should be a no-op (locked=%d phase=%d end=%.2f)\n",
                     tracker.isInputAnchorPhaseLocked() ? 1 : 0, static_cast<int>(tracker.detectedInputAnchorPhase()),
                     cEnd);
        return false;
    }

    // 5. 6x -> 4x -> 1x (and check 2x / 6x): each restores its independent cached phase with cleared correlations.
    tracker.switchInputAnchorPhaseMultiplier(4u);
    tracker.inputPhaseCorrelations(cStart, cEnd, cPrev, cMid, cPrev2);
    if (!tracker.isInputAnchorPhaseLocked() || tracker.detectedInputAnchorPhase() != InputAnchorPhase::PrevSimStart ||
        cPrev != 0.0f)
    {
        std::fprintf(stderr, "6x->4x failed to restore cached PrevSimStart (locked=%d phase=%d prev=%.2f)\n",
                     tracker.isInputAnchorPhaseLocked() ? 1 : 0, static_cast<int>(tracker.detectedInputAnchorPhase()),
                     cPrev);
        return false;
    }

    tracker.switchInputAnchorPhaseMultiplier(1u);
    tracker.inputPhaseCorrelations(cStart, cEnd, cPrev, cMid, cPrev2);
    if (!tracker.isInputAnchorPhaseLocked() ||
        tracker.detectedInputAnchorPhase() != InputAnchorPhase::PrevMidSimStart || cMid != 0.0f)
    {
        std::fprintf(stderr, "4x->1x failed to restore cached PrevMidSimStart (locked=%d phase=%d mid=%.2f)\n",
                     tracker.isInputAnchorPhaseLocked() ? 1 : 0, static_cast<int>(tracker.detectedInputAnchorPhase()),
                     cMid);
        return false;
    }

    tracker.switchInputAnchorPhaseMultiplier(2u);
    if (!tracker.isInputAnchorPhaseLocked() || tracker.detectedInputAnchorPhase() != InputAnchorPhase::SimStart)
    {
        std::fprintf(stderr, "1x->2x failed to restore cached SimStart\n");
        return false;
    }

    tracker.switchInputAnchorPhaseMultiplier(6u);
    if (!tracker.isInputAnchorPhaseLocked() || tracker.detectedInputAnchorPhase() != InputAnchorPhase::SimEnd)
    {
        std::fprintf(stderr, "2x->6x failed to restore cached SimEnd\n");
        return false;
    }

    // 6. reset() clears all cached multiplier slots.
    tracker.reset();
    for (uint32_t mult : { 2u, 4u, 6u, 1u })
    {
        tracker.switchInputAnchorPhaseMultiplier(mult);
        if (tracker.isInputAnchorPhaseLocked() || tracker.detectedInputAnchorPhase() != InputAnchorPhase::SimStart)
        {
            std::fprintf(stderr, "reset() failed to clear cached phase for %ux\n", mult);
            return false;
        }
    }
    return true;
}

bool testFgAnchorCapConsistencyAndReversal()
{
    CameraTracker tracker;
    WarpConfig cfg {};
    cfg.enabled = true;
    cfg.autoSensitivity = false;
    cfg.sensitivityYawDegPerCount = 0.10f;
    cfg.sensitivityPitchDegPerCount = 0.10f;
    cfg.latencyReduction = 1.0f;
    cfg.maxAngleDeg = 2.48f;
    cfg.fovScaledMaxAngle = false;

    const auto worldYawDeg = [](const CameraConstants& c) -> float
    { return math::radToDeg(std::atan2(c.fwd.x, c.fwd.z)); };

    const CameraConstants anchor = makeCam(10, 0.0f, 0.0f);
    const float subframeYaws[4] = { -1.5f, -1.0f, -0.5f, 0.0f };

    // 1. Reversal above maxAngleDeg (prev=-2 deg, anchor=0 deg, anchorDx=-30 => -3.0 deg):
    //    all subframes (f1/4..base) must converge to the exact same capped world target yaw.
    float revTargetWorldYaws[4] {};
    for (int i = 0; i < 4; ++i)
    {
        const CameraConstants src = makeCam(10, subframeYaws[i], 0.0f);
        CameraConstants target {};
        float yawOut = 0.0f;
        float pitchOut = 0.0f;
        WarpPauseReason pause = WarpPauseReason::None;
        if (!tracker.computeTargetCameraFromAnchor(src, anchor, -30, 0, cfg, target, yawOut, pitchOut, pause))
        {
            std::fprintf(stderr, "reversal consistency test failed at subframe %d\n", i);
            return false;
        }
        revTargetWorldYaws[i] = worldYawDeg(target);
        if (std::fabs(revTargetWorldYaws[i] - revTargetWorldYaws[0]) > 0.02f)
        {
            std::fprintf(stderr, "reversal subframe %d diverged: %.4f vs %.4f deg\n", i, revTargetWorldYaws[i],
                         revTargetWorldYaws[0]);
            return false;
        }
    }

    // 2. Saturated forward pan (prev=-2 deg, anchor=0 deg, anchorDx=+90 => +9.0 deg):
    //    every subframe relative warp must respect maxAngleDeg and world yaw must increase strictly monotonically.
    float fwdWorldYaws[4] {};
    for (int i = 0; i < 4; ++i)
    {
        const CameraConstants src = makeCam(10, subframeYaws[i], 0.0f);
        CameraConstants target {};
        float yawOut = 0.0f;
        float pitchOut = 0.0f;
        WarpPauseReason pause = WarpPauseReason::None;
        if (!tracker.computeTargetCameraFromAnchor(src, anchor, 90, 0, cfg, target, yawOut, pitchOut, pause))
        {
            std::fprintf(stderr, "saturated forward pan test failed at subframe %d\n", i);
            return false;
        }
        if (std::fabs(yawOut) > cfg.maxAngleDeg + 1e-4f)
        {
            std::fprintf(stderr, "saturated forward pan subframe %d exceeded maxAngleDeg: %.4f > %.4f\n", i, yawOut,
                         cfg.maxAngleDeg);
            return false;
        }
        fwdWorldYaws[i] = worldYawDeg(target);
        if (i > 0 && !(fwdWorldYaws[i] > fwdWorldYaws[i - 1]))
        {
            std::fprintf(stderr, "saturated forward pan world yaw not monotonic: [%d]=%.4f <= [%d]=%.4f\n", i,
                         fwdWorldYaws[i], i - 1, fwdWorldYaws[i - 1]);
            return false;
        }
    }

    // 3. sameBasis C0-continuity at lr=0.5 and lr=1.0 when saturated above maxAngleDeg.
    for (float lr : { 0.5f, 1.0f })
    {
        cfg.latencyReduction = lr;
        const CameraConstants nearAnchor = makeCam(10, -0.001f, 0.0f);
        CameraConstants targetSame {};
        CameraConstants targetNear {};
        float yawSame = 0.0f, pitchSame = 0.0f;
        float yawNear = 0.0f, pitchNear = 0.0f;
        WarpPauseReason pause = WarpPauseReason::None;
        if (!tracker.computeTargetCameraFromAnchor(anchor, anchor, 90, 0, cfg, targetSame, yawSame, pitchSame, pause) ||
            !tracker.computeTargetCameraFromAnchor(nearAnchor, anchor, 90, 0, cfg, targetNear, yawNear, pitchNear,
                                                   pause))
        {
            std::fprintf(stderr, "sameBasis continuity test failed at lr=%.2f\n", lr);
            return false;
        }
        if (std::fabs(yawNear - yawSame) > 0.01f)
        {
            std::fprintf(stderr, "sameBasis discontinuity at lr=%.2f: near=%.4f same=%.4f\n", lr, yawNear, yawSame);
            return false;
        }
    }
    return true;
}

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
    if (!testHighFpsAndArrivedMenuPause())
        return 1;
    if (!testAngleCalibrationPath())
        return 1;
    if (!testEasedCameraToleranceAndSmoothFade())
        return 1;
    if (!testOrbitPivotAndFovScaling())
        return 1;
    if (!testDuplicateSimulationStartIgnored())
        return 1;
    if (!testPitchedYawCalibrationAndAnchor())
        return 1;
    if (!testUniversalMenuPauseRecovery())
        return 1;
    if (!testGeneratedFrameCalibrationGuard())
        return 1;
    if (!testFgGateFreshnessAutoAndSkipBuckets())
        return 1;
    if (!testEasedThirdPersonStartStopReversal())
        return 1;
    if (!testMismatchResetsEasingResidual())
        return 1;
    if (!testStretchResetOnUncommandedTurnAndTrustCut())
        return 1;
    if (!testCoastOvershootAndPoleClampResidual())
        return 1;
    if (!testPivotRejectsStrafeAndResetsOnStationaryTurn())
        return 1;
    if (!testWorldUpMultiFrameConfirmation())
        return 1;
    if (!testJitteredPoleClampDecaysResidual())
        return 1;
    if (!testFovBucketSwitchRetentionAndLru())
        return 1;
    if (!testOffAxisPivotRecoveryAndFallback())
        return 1;
    if (!testPivotConsecutiveStationaryAndDynamicBoom())
        return 1;
    if (!testRetainLastGoodSensAcrossTransientDip())
        return 1;
    if (!testHighDpiAndAdsNoFalseStillPause())
        return 1;
    if (!testSensitivityDropNoResidualTrustLockAndNoTrustCutPollute())
        return 1;
    if (!testSteepPitchWorldUpHardeningAndFastRecovery())
        return 1;
    if (!testSmoothAdsFovFallbackAndDynamicDrift())
        return 1;
    if (!testComputeTargetCameraRightHanded())
        return 1;
    if (!testSoftCapMonotonicityAndPivotSpikeRejection())
        return 1;
    if (!testSimulationEndRingAndDuplicates())
        return 1;
    if (!testInputPhaseDetectorPatternsAndHysteresis())
        return 1;
    if (!testAnchorPreservesSmallSourceDiff())
        return 1;
    if (!testSoftCapPerAxisDecouplingAndNarrowFovCap())
        return 1;
    if (!testInputPhasePrevMidAndPrev2AndTransition())
        return 1;
    if (!testModerateSensShiftAndInvertYNoDeadlock())
        return 1;
    if (!testAdsFrame6NoDropoutAndYawOnlyPreservesPitch())
        return 1;
    if (!testInputPhaseWithoutSimEndAndSteadyTurnNoFalseLock())
        return 1;
    if (!testUniversalModeFovBuckets())
        return 1;
    if (!testPitchClampNoStillPauseAndFrame0CursorPause())
        return 1;
    if (!testLowFpsFastFlickCalibration())
        return 1;
    if (!testConcurrentCameraTrackerStress())
        return 1;
    if (!testTranslationParallaxLeadAndDamping())
        return 1;
    if (!testSo3RollPreservationInAnchorWarp())
        return 1;
    if (!testOrbitPivotSurvivesSprintFovWobbleAndWalkTurn())
        return 1;
    if (!testHuberIrlsFastCalibAndBootstrap())
        return 1;
    if (!testContinuousFovExponentAndMouseAccel())
        return 1;
    if (!testProfileExportImportAndDpiOverride())
        return 1;
    if (!testInputPhaseLockedSwitchHysteresis())
        return 1;
    if (!testLockedSensDampingAndRealShift())
        return 1;
    if (!testRollDiffHysteresis())
        return 1;
    if (!testResetInputAnchorPhasePreservesCalib())
        return 1;
    if (!testInputAnchorPhaseModeCache())
        return 1;
    if (!testInputAnchorPhaseMultiplierCache())
        return 1;
    if (!testFgAnchorCapConsistencyAndReversal())
        return 1;
    std::printf("test_camera_tracker: all tests passed\n");
    return 0;
}
