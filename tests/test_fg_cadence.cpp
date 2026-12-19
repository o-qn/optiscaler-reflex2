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
    for (uint32_t f = 1; f <= 3; ++f)
    {
        for (int k = 0; k < 4; ++k)
        {
            tracker.observePresent(f, ts);
            ts += 4000;
        }
    }

    const float expectedT[4] = { 0.25f, 0.50f, 0.75f, 1.00f };
    uint64_t prevEarlierUs = UINT64_MAX;
    for (uint32_t k = 0; k < 4; ++k)
    {
        const FgPresentPhase p = tracker.observePresent(4, ts);
        ts += 4000;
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
            std::fprintf(stderr, "4x targetEarlierUs[%u] did not decrease monotonically: %llu (prev %llu)\n", k,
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
        ts += 4000;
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

} // namespace

int main()
{
    if (!test1xCadence())
        return 1;
    if (!test2xCadence())
        return 1;
    if (!test4xCadence())
        return 1;
    if (!testInterpolateCamera())
        return 1;
    std::printf("test_fg_cadence: all tests passed\n");
    return 0;
}
