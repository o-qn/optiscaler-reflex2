#include "reflex2/camera_tracker.h"
#include "reflex2/math.h"

#include <cmath>
#include <cstdio>

using namespace reflex2;

namespace
{

CameraConstants makeCam(uint32_t frameId, float yawDeg, float pitchDeg)
{
    CameraConstants cam {};
    cam.valid = true;
    cam.frameId = frameId;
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
    for (uint32_t f = 100; f < 120; ++f)
        tracker.recordCamera(makeCam(f, static_cast<float>(f), 0.0f));

    CameraConstants found {};
    bool exact = false;
    if (!tracker.findCamera(115, found, &exact) || found.frameId != 115 || !exact)
    {
        std::fprintf(stderr, "failed exact frameId lookup\n");
        return false;
    }

    // Frame 100 was evicted (ring size 16): should fall back to latest (119) with exact=false.
    if (!tracker.findCamera(100, found, &exact) || found.frameId != 119 || exact)
    {
        std::fprintf(stderr, "failed fallback to latest camera (got %u, exact=%d)\n", found.frameId, exact ? 1 : 0);
        return false;
    }
    return true;
}

bool testSimulationStartAndMouseWindowClamp()
{
    CameraTracker tracker;
    tracker.recordSimulationStart(42, 100000);
    tracker.recordSimulationStart(43, 116667);

    uint64_t simTs = 0;
    if (!tracker.findSimulationStart(42, simTs) || simTs != 100000)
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

bool testSensitivityAutoCalibration()
{
    CameraTracker tracker;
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

} // namespace

int main()
{
    if (!testRingLookupAndFallback())
        return 1;
    if (!testSimulationStartAndMouseWindowClamp())
        return 1;
    if (!testSensitivityAutoCalibration())
        return 1;
    if (!testPauseGatingAndAngleClamp())
        return 1;
    std::printf("test_camera_tracker: all tests passed\n");
    return 0;
}
