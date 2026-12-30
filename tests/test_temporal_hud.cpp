#include "reflex2/math.h"
#include "reflex2/temporal_hud.h"

#ifdef NDEBUG
#undef NDEBUG
#endif
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace
{

using namespace reflex2;

Mat4 makeLeftHandedReversedZProj(float fovYRad, float aspect, float nearZ)
{
    const float f = 1.0f / std::tan(fovYRad * 0.5f);
    Mat4 p {};
    std::memset(p.m, 0, sizeof(p.m));
    p.m[0] = f / aspect;
    p.m[5] = f;
    p.m[10] = 0.0f;
    p.m[11] = 1.0f;
    p.m[14] = nearZ;
    return p;
}

CameraConstants makeCam(uint32_t frameId, float yawDeg, float pitchDeg = 0.0f)
{
    CameraConstants cam {};
    cam.right = { 1.0f, 0.0f, 0.0f };
    cam.up = { 0.0f, 1.0f, 0.0f };
    cam.fwd = { 0.0f, 0.0f, 1.0f };
    math::rotateCameraBasis(cam.right, cam.up, cam.fwd, math::degToRad(yawDeg), math::degToRad(pitchDeg), cam.right,
                            cam.up, cam.fwd);
    cam.viewToClip = makeLeftHandedReversedZProj(math::degToRad(60.0f), 16.0f / 9.0f, 0.1f);
    cam.worldToView = math::buildWorldToView(cam.pos, cam.right, cam.up, cam.fwd);
    cam.frameId = frameId;
    cam.depthInverted = true;
    cam.valid = true;
    return cam;
}

bool approxEq(float a, float b, float eps = 1e-4f) { return std::fabs(a - b) <= eps; }

void testFirstFrameResets()
{
    TemporalHudTracker tracker;
    float mat[32] {};
    const TemporalHudStep s = tracker.prepareFrame(10u, makeCam(10u, 0.0f), mat);
    assert(s.reset);
    assert(!s.hasTurn);
    assert(approxEq(mat[0], 1.0f) && approxEq(mat[5], 1.0f) && approxEq(mat[10], 1.0f) && approxEq(mat[15], 1.0f));
}

void testDuplicateFrameHolds()
{
    TemporalHudTracker tracker;
    float mat[32] {};
    tracker.prepareFrame(10u, makeCam(10u, 0.0f), mat);
    const TemporalHudStep s = tracker.prepareFrame(10u, makeCam(10u, 3.0f), mat);
    assert(!s.reset);
    assert(!s.hasTurn);
    assert(approxEq(s.turnDeg, 0.0f));
    assert(approxEq(mat[0], 1.0f));
}

void testTinyJitterNotTurn()
{
    TemporalHudTracker tracker;
    float mat[32] {};
    tracker.prepareFrame(1u, makeCam(1u, 0.0f), mat);
    const TemporalHudStep s = tracker.prepareFrame(2u, makeCam(2u, 0.03f), mat);
    assert(!s.reset);
    assert(!s.hasTurn);
    assert(s.turnDeg < TemporalHudTracker::kMinTurnDeg);
}

void testTurnReprojectsToPrev()
{
    TemporalHudTracker tracker;
    float mat[32] {};
    tracker.prepareFrame(1u, makeCam(1u, 0.0f), mat);
    // Rotating camera right (+2 deg yaw) means center of current screen was to the RIGHT in previous frame (+NDC X).
    const TemporalHudStep s = tracker.prepareFrame(2u, makeCam(2u, 2.0f), mat);
    assert(!s.reset);
    assert(s.hasTurn);
    assert(approxEq(s.turnDeg, 2.0f, 0.05f));

    Mat4 toPrev {};
    std::memcpy(toPrev.m, mat, sizeof(float) * 16);
    const float centerClip[4] = { 0.0f, 0.0f, 0.0f, 1.0f }; // reversed-Z far plane
    float prevClip[4] {};
    math::mat4TransformRowVec4(centerClip, toPrev, prevClip);
    assert(prevClip[3] > 1e-5f);
    const float prevNdcX = prevClip[0] / prevClip[3];
    const float prevNdcY = prevClip[1] / prevClip[3];
    assert(prevNdcX > 0.01f);
    assert(std::fabs(prevNdcY) < 1e-3f);
}

void testSceneCutAndGapReset()
{
    TemporalHudTracker tracker;
    float mat[32] {};
    tracker.prepareFrame(1u, makeCam(1u, 0.0f), mat);
    const TemporalHudStep cut = tracker.prepareFrame(2u, makeCam(2u, 30.0f), mat);
    assert(cut.reset);

    // After cut, baseline updates to yaw=30 so next frame at yaw=31 is valid.
    const TemporalHudStep recover = tracker.prepareFrame(3u, makeCam(3u, 31.0f), mat);
    assert(!recover.reset);
    assert(recover.hasTurn);

    // Gap > 4 frames resets.
    const TemporalHudStep gap = tracker.prepareFrame(8u, makeCam(8u, 32.0f), mat);
    assert(gap.reset);

    // Backwards frameId resets.
    const TemporalHudStep back = tracker.prepareFrame(5u, makeCam(5u, 32.0f), mat);
    assert(back.reset);

    // Explicit reset() resets next frame.
    tracker.reset();
    const TemporalHudStep explicitReset = tracker.prepareFrame(6u, makeCam(6u, 32.0f), mat);
    assert(explicitReset.reset);
}

void testPrepareFromAnglesMatchesPose()
{
    TemporalHudTracker trackerA;
    TemporalHudTracker trackerB;
    float matA[32] {};
    float matB[32] {};
    const CameraConstants cam0 = makeCam(1u, 0.0f);
    const CameraConstants cam1 = makeCam(2u, 2.0f);
    trackerA.prepareFrame(1u, cam0, matA);
    const TemporalHudStep stepA = trackerA.prepareFrame(2u, cam1, matA);
    trackerB.prepareFrameFromAngles(1u, cam0, 0.0f, 0.0f, matB);
    const TemporalHudStep stepB = trackerB.prepareFrameFromAngles(2u, cam0, 2.0f, 0.0f, matB);
    assert(!stepA.reset && !stepB.reset);
    assert(stepA.hasTurn && stepB.hasTurn);
    for (int i = 0; i < 16; ++i)
        assert(approxEq(matA[i], matB[i], 1e-3f));
}

void testStripsTaaProjectionJitter()
{
    TemporalHudTracker cleanTracker;
    TemporalHudTracker jitteredTracker;
    float cleanMat[32] {};
    float jitteredMat[32] {};

    const CameraConstants clean0 = makeCam(1u, 0.0f);
    const CameraConstants clean1 = makeCam(2u, 2.5f);

    CameraConstants jit0 = clean0;
    jit0.viewToClip.m[8] = 0.0025f;
    jit0.viewToClip.m[9] = -0.0030f;

    CameraConstants jit1 = clean1;
    jit1.viewToClip.m[8] = -0.0035f;
    jit1.viewToClip.m[9] = 0.0020f;

    cleanTracker.prepareFrame(1u, clean0, cleanMat);
    const TemporalHudStep cleanStep = cleanTracker.prepareFrame(2u, clean1, cleanMat);

    jitteredTracker.prepareFrame(1u, jit0, jitteredMat);
    const TemporalHudStep jitStep = jitteredTracker.prepareFrame(2u, jit1, jitteredMat);

    assert(!cleanStep.reset && !jitStep.reset);
    assert(cleanStep.hasTurn && jitStep.hasTurn);
    for (int i = 0; i < 32; ++i)
        assert(approxEq(cleanMat[i], jitteredMat[i], 1e-5f));

    // Also verify prepareFrameFromAngles strips jitter from curCam.viewToClip.
    TemporalHudTracker angleClean;
    TemporalHudTracker angleJit;
    float matAC[32] {};
    float matAJ[32] {};
    angleClean.prepareFrameFromAngles(1u, clean0, 0.0f, 0.0f, matAC);
    angleClean.prepareFrameFromAngles(2u, clean1, 2.5f, 0.0f, matAC);
    angleJit.prepareFrameFromAngles(1u, jit0, 0.0f, 0.0f, matAJ);
    angleJit.prepareFrameFromAngles(2u, jit1, 2.5f, 0.0f, matAJ);
    for (int i = 0; i < 32; ++i)
        assert(approxEq(matAC[i], matAJ[i], 1e-5f));
}

void testColorModeThresholds()
{
    float sdrStill = 0.0f;
    float sdrBg = 0.0f;
    temporalHudThresholdsForColorMode(0u, sdrStill, sdrBg);
    assert(approxEq(sdrStill, 0.020f, 1e-5f));
    assert(approxEq(sdrBg, 0.055f, 1e-5f));

    float pqStill = 0.0f;
    float pqBg = 0.0f;
    temporalHudThresholdsForColorMode(1u, pqStill, pqBg);
    assert(pqStill > 0.0f && pqStill < sdrStill);
    assert(pqBg > pqStill && pqBg < sdrBg);

    float scrgbStill = 0.0f;
    float scrgbBg = 0.0f;
    temporalHudThresholdsForColorMode(2u, scrgbStill, scrgbBg);
    assert(approxEq(scrgbStill, pqStill, 1e-6f));
    assert(approxEq(scrgbBg, pqBg, 1e-6f));
}

} // namespace

int main()
{
    testFirstFrameResets();
    testDuplicateFrameHolds();
    testTinyJitterNotTurn();
    testTurnReprojectsToPrev();
    testSceneCutAndGapReset();
    testPrepareFromAnglesMatchesPose();
    testStripsTaaProjectionJitter();
    testColorModeThresholds();
    std::printf("test_temporal_hud: ALL PASSED\n");
    return 0;
}
