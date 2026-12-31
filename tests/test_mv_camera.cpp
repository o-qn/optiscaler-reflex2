#include "reflex2/math.h"
#include "reflex2/mv_camera.h"

#ifdef NDEBUG
#undef NDEBUG
#endif
#include <cassert>
#include <cmath>
#include <cstdio>

namespace
{

using namespace reflex2;

void synthesizeRotationGrid(MvProbeSample out[64], uint32_t mvW, uint32_t mvH, float fovYRad, float aspect,
                            float yawDeg, float pitchDeg, bool depthInverted, bool addForegroundOutliers)
{
    const CameraConstants curCam = math::buildViewSpaceCamera(2u, fovYRad, aspect, 0.1f, 1000.0f, depthInverted);
    Vec3 prevR {}, prevU {}, prevF {};
    math::rotateCameraBasis(curCam.right, curCam.up, curCam.fwd, math::degToRad(-yawDeg), math::degToRad(-pitchDeg),
                            prevR, prevU, prevF);
    const Mat4 prevW2V = math::buildWorldToView({ 0.0f, 0.0f, 0.0f }, prevR, prevU, prevF);
    const Mat4 prevVp = math::mat4Mul(prevW2V, curCam.viewToClip);
    Mat4 invCurVp {};
    assert(math::mat4Inverse(curCam.viewToClip, invCurVp));
    const Mat4 toPrev = math::mat4Mul(invCurVp, prevVp);

    const float farZ = depthInverted ? 0.0f : 1.0f;
    const float nearZ = depthInverted ? 0.85f : 0.15f;

    for (size_t idx = 0; idx < 64u; ++idx)
    {
        const size_t col = idx % 8u;
        const size_t row = idx / 8u;
        const float u = 0.20f + (static_cast<float>(col) + 0.5f) * (0.60f / 8.0f);
        const float v = 0.20f + (static_cast<float>(row) + 0.5f) * (0.60f / 8.0f);
        const float ndcX = u * 2.0f - 1.0f;
        const float ndcY = 1.0f - v * 2.0f;
        const float curClip[4] = { ndcX, ndcY, farZ, 1.0f };
        float prevClip[4] {};
        math::mat4TransformRowVec4(curClip, toPrev, prevClip);
        const float prevNdcX = prevClip[0] / prevClip[3];
        const float prevNdcY = prevClip[1] / prevClip[3];

        out[idx].mvPxX = (prevNdcX - ndcX) * 0.5f * static_cast<float>(mvW);
        out[idx].mvPxY = (ndcY - prevNdcY) * 0.5f * static_cast<float>(mvH);
        out[idx].depth = depthInverted ? 0.01f : 0.99f;
        out[idx].valid = 1.0f;

        if (addForegroundOutliers && row >= 6u)
        {
            out[idx].mvPxX += 42.0f;
            out[idx].mvPxY -= 28.0f;
            out[idx].depth = nearZ;
        }
    }
}

void testRotationRecovery()
{
    MvProbeSample samples[64] {};
    const float fovY = math::degToRad(60.0f);
    const float aspect = 16.0f / 9.0f;

    synthesizeRotationGrid(samples, 1280u, 720u, fovY, aspect, 2.5f, 0.0f, true, false);
    const MvRotationEstimate yawEst = estimateRotationFromMvGrid(samples, 1280u, 720u, fovY, aspect, true, true);
    assert(yawEst.valid);
    assert(std::fabs(yawEst.yawDeg - 2.5f) < 0.08f);
    assert(std::fabs(yawEst.pitchDeg) < 0.08f);

    synthesizeRotationGrid(samples, 1280u, 720u, fovY, aspect, 0.0f, 1.8f, true, false);
    const MvRotationEstimate pitchEst = estimateRotationFromMvGrid(samples, 1280u, 720u, fovY, aspect, true, true);
    assert(pitchEst.valid);
    assert(std::fabs(pitchEst.yawDeg) < 0.08f);
    assert(std::fabs(pitchEst.pitchDeg - 1.8f) < 0.08f);

    synthesizeRotationGrid(samples, 1280u, 720u, fovY, aspect, -3.0f, 1.2f, false, true);
    const MvRotationEstimate comboEst = estimateRotationFromMvGrid(samples, 1280u, 720u, fovY, aspect, false, true);
    assert(comboEst.valid);
    assert(std::fabs(comboEst.yawDeg - (-3.0f)) < 0.12f);
    assert(std::fabs(comboEst.pitchDeg - 1.2f) < 0.12f);

    synthesizeRotationGrid(samples, 1280u, 720u, fovY, aspect, 0.0f, 0.0f, true, false);
    const MvRotationEstimate zeroEst = estimateRotationFromMvGrid(samples, 1280u, 720u, fovY, aspect, true, true);
    assert(zeroEst.valid);
    assert(std::fabs(zeroEst.yawDeg) < 0.02f);
    assert(std::fabs(zeroEst.pitchDeg) < 0.02f);
}

void testWideFovAndUltrawideTurns()
{
    MvProbeSample samples[64] {};

    // vFOV=70 deg, 16:9, pure yaw 2.5 deg (previously ~51.6% inliers -> valid=false).
    {
        const float fovY = math::degToRad(70.0f);
        const float aspect = 16.0f / 9.0f;
        synthesizeRotationGrid(samples, 1280u, 720u, fovY, aspect, 2.5f, 0.0f, true, false);
        const MvRotationEstimate est = estimateRotationFromMvGrid(samples, 1280u, 720u, fovY, aspect, true, true);
        assert(est.valid);
        assert(est.usedSamples == 32u);
        assert(std::fabs(est.yawDeg - 2.5f) < 0.01f);
        assert(std::fabs(est.pitchDeg) < 0.01f);
    }

    // vFOV=80 deg, 16:9, pure yaw and combo yaw+pitch.
    {
        const float fovY = math::degToRad(80.0f);
        const float aspect = 16.0f / 9.0f;
        synthesizeRotationGrid(samples, 1920u, 1080u, fovY, aspect, 3.0f, 0.0f, true, false);
        const MvRotationEstimate estYaw = estimateRotationFromMvGrid(samples, 1920u, 1080u, fovY, aspect, true, false);
        assert(estYaw.valid);
        assert(estYaw.usedSamples == 64u);
        assert(std::fabs(estYaw.yawDeg - 3.0f) < 0.01f);
        assert(std::fabs(estYaw.pitchDeg) < 0.01f);

        synthesizeRotationGrid(samples, 1920u, 1080u, fovY, aspect, -4.0f, 2.5f, false, false);
        const MvRotationEstimate estCombo =
            estimateRotationFromMvGrid(samples, 1920u, 1080u, fovY, aspect, false, false);
        assert(estCombo.valid);
        assert(estCombo.usedSamples == 64u);
        assert(std::fabs(estCombo.yawDeg - (-4.0f)) < 0.01f);
        assert(std::fabs(estCombo.pitchDeg - 2.5f) < 0.01f);
    }

    // vFOV=70 deg, 21:9 ultrawide, pure yaw 4.0 deg (previously ~32.8% inliers -> valid=false).
    {
        const float fovY = math::degToRad(70.0f);
        const float aspect = 21.0f / 9.0f;
        synthesizeRotationGrid(samples, 3440u, 1440u, fovY, aspect, 4.0f, 0.0f, true, false);
        const MvRotationEstimate est = estimateRotationFromMvGrid(samples, 3440u, 1440u, fovY, aspect, true, true);
        assert(est.valid);
        assert(est.usedSamples == 32u);
        assert(std::fabs(est.yawDeg - 4.0f) < 0.01f);
        assert(std::fabs(est.pitchDeg) < 0.01f);
    }

    // Pure pitch 4.0 deg on 70 deg 21:9.
    {
        const float fovY = math::degToRad(70.0f);
        const float aspect = 21.0f / 9.0f;
        synthesizeRotationGrid(samples, 3440u, 1440u, fovY, aspect, 0.0f, 4.0f, true, false);
        const MvRotationEstimate est = estimateRotationFromMvGrid(samples, 3440u, 1440u, fovY, aspect, true, false);
        assert(est.valid);
        assert(est.usedSamples == 64u);
        assert(std::fabs(est.yawDeg) < 0.01f);
        assert(std::fabs(est.pitchDeg - 4.0f) < 0.01f);
    }
}

void testAsymmetricSkyGroundDepth()
{
    MvProbeSample samples[64] {};
    const float fovY = math::degToRad(75.0f);
    const float aspect = 21.0f / 9.0f;

    // Asymmetric sky in top-right quadrant (far depth) + closer ground/objects elsewhere,
    // which biases decoupled 1D atan2 medians via perspective cross-coupling.
    synthesizeRotationGrid(samples, 2560u, 1080u, fovY, aspect, 4.0f, 1.5f, true, false);
    for (size_t idx = 0; idx < 64u; ++idx)
    {
        const size_t col = idx % 8u;
        const size_t row = idx / 8u;
        const bool isSkyTopRight = (row < 4u && col >= 4u);
        samples[idx].depth = isSkyTopRight ? 0.001f : (0.05f + 0.02f * static_cast<float>(row));
    }

    const MvRotationEstimate est = estimateRotationFromMvGrid(samples, 2560u, 1080u, fovY, aspect, true, true);
    assert(est.valid);
    assert(est.usedSamples == 32u);
    assert(std::fabs(est.yawDeg - 4.0f) < 0.02f);
    assert(std::fabs(est.pitchDeg - 1.5f) < 0.02f);

    // Same asymmetric layout with non-inverted depth.
    synthesizeRotationGrid(samples, 2560u, 1080u, fovY, aspect, -3.5f, -2.0f, false, false);
    for (size_t idx = 0; idx < 64u; ++idx)
    {
        const size_t col = idx % 8u;
        const size_t row = idx / 8u;
        const bool isSkyTopLeft = (row < 4u && col < 4u);
        samples[idx].depth = isSkyTopLeft ? 0.999f : (0.90f - 0.02f * static_cast<float>(row));
    }

    const MvRotationEstimate estStd = estimateRotationFromMvGrid(samples, 2560u, 1080u, fovY, aspect, false, true);
    assert(estStd.valid);
    assert(estStd.usedSamples == 32u);
    assert(std::fabs(estStd.yawDeg - (-3.5f)) < 0.02f);
    assert(std::fabs(estStd.pitchDeg - (-2.0f)) < 0.02f);
}

void synthesizeTranslationGrid(MvProbeSample out[64], uint32_t mvW, uint32_t mvH, float fovYRad, float aspect,
                               Vec3 curDeltaPos, bool varyingDepth, float baseDepthM, bool depthInverted)
{
    const CameraConstants curCam = math::buildViewSpaceCamera(2u, fovYRad, aspect, 0.1f, 1000.0f, depthInverted);
    const Mat4 prevW2V = math::buildWorldToView(curDeltaPos, curCam.right, curCam.up, curCam.fwd);
    const float fy = 1.0f / std::tan(fovYRad * 0.5f);
    const float fx = fy / aspect;

    for (size_t idx = 0; idx < 64u; ++idx)
    {
        const size_t col = idx % 8u;
        const size_t row = idx / 8u;
        const float u = 0.20f + (static_cast<float>(col) + 0.5f) * (0.60f / 8.0f);
        const float v = 0.20f + (static_cast<float>(row) + 0.5f) * (0.60f / 8.0f);
        const float ndcX = u * 2.0f - 1.0f;
        const float ndcY = 1.0f - v * 2.0f;

        const float zMeters = varyingDepth ? (baseDepthM * (1.0f + 0.22f * static_cast<float>(col))) : baseDepthM;
        const float curWorld[4] = { (ndcX / fx) * zMeters, (ndcY / fy) * zMeters, zMeters, 1.0f };
        float prevView[4] {};
        math::mat4TransformRowVec4(curWorld, prevW2V, prevView);
        const float prevNdcX = (prevView[0] / prevView[2]) * fx;
        const float prevNdcY = (prevView[1] / prevView[2]) * fy;

        out[idx].mvPxX = (prevNdcX - ndcX) * 0.5f * static_cast<float>(mvW);
        out[idx].mvPxY = (ndcY - prevNdcY) * 0.5f * static_cast<float>(mvH);
        out[idx].depth = depthInverted ? (0.1f / zMeters) : (1.0f - 0.1f / zMeters);
        out[idx].valid = 1.0f;
    }
}

void testRejectsTranslationalParallax()
{
    MvProbeSample samples[64] {};
    const float fovY = math::degToRad(70.0f);
    const float aspect = 16.0f / 9.0f;

    // Forward dolly on constant-depth wall.
    synthesizeTranslationGrid(samples, 1920u, 1080u, fovY, aspect, { 0.0f, 0.0f, -0.5f }, false, 6.0f, true);
    assert(!estimateRotationFromMvGrid(samples, 1920u, 1080u, fovY, aspect, true, true).valid);

    // Lateral strafe with varying depth (parallax across far half that would pass loose 25% tol).
    synthesizeTranslationGrid(samples, 1920u, 1080u, fovY, aspect, { 0.8f, 0.0f, 0.0f }, true, 12.0f, true);
    assert(!estimateRotationFromMvGrid(samples, 1920u, 1080u, fovY, aspect, true, true).valid);

    // Vertical jump/crouch translation with varying depth.
    synthesizeTranslationGrid(samples, 1920u, 1080u, fovY, aspect, { 0.0f, 0.6f, 0.0f }, true, 10.0f, false);
    assert(!estimateRotationFromMvGrid(samples, 1920u, 1080u, fovY, aspect, false, true).valid);

    // Subtle lateral parallax inducing ~2.5 deg median shift with ~0.4 deg spread (strictly rejected).
    synthesizeTranslationGrid(samples, 1920u, 1080u, fovY, aspect, { 0.85f, 0.0f, 0.0f }, true, 16.0f, true);
    assert(!estimateRotationFromMvGrid(samples, 1920u, 1080u, fovY, aspect, true, false).valid);
}

void testSkyboxZeroMvDoesNotCollapseTurn()
{
    MvProbeSample samples[64] {};
    const float fovY = math::degToRad(60.0f);
    const float aspect = 16.0f / 9.0f;

    // 40% unwritten rev-Z skybox (26/64 samples with depth=0, mv=0) during +5 deg outdoor yaw turn.
    synthesizeRotationGrid(samples, 1920u, 1080u, fovY, aspect, 5.0f, 0.0f, true, false);
    for (size_t idx = 0; idx < 26u; ++idx)
    {
        samples[idx].mvPxX = 0.0f;
        samples[idx].mvPxY = 0.0f;
        samples[idx].depth = 0.0f;
    }
    const MvRotationEstimate estRev = estimateRotationFromMvGrid(samples, 1920u, 1080u, fovY, aspect, true, true);
    assert(estRev.valid);
    assert(std::fabs(estRev.yawDeg - 5.0f) < 0.05f);
    assert(std::fabs(estRev.pitchDeg) < 0.05f);

    // Same 40% unwritten skybox in standard-Z (depth=1.0, mv=0) during combo turn.
    synthesizeRotationGrid(samples, 1920u, 1080u, fovY, aspect, -4.0f, 2.0f, false, false);
    for (size_t idx = 0; idx < 26u; ++idx)
    {
        samples[idx].mvPxX = 0.0f;
        samples[idx].mvPxY = 0.0f;
        samples[idx].depth = 1.0f;
    }
    const MvRotationEstimate estStd = estimateRotationFromMvGrid(samples, 1920u, 1080u, fovY, aspect, false, true);
    assert(estStd.valid);
    assert(std::fabs(estStd.yawDeg - (-4.0f)) < 0.05f);
    assert(std::fabs(estStd.pitchDeg - 2.0f) < 0.05f);

    // Heavy ~70% unwritten skybox (44/64 samples) still recovers turn from remaining 20 geometry samples.
    synthesizeRotationGrid(samples, 1920u, 1080u, fovY, aspect, 5.0f, 0.0f, true, false);
    for (size_t idx = 0; idx < 44u; ++idx)
    {
        samples[idx].mvPxX = 0.0f;
        samples[idx].mvPxY = 0.0f;
        samples[idx].depth = 0.0f;
    }
    const MvRotationEstimate estHeavySky = estimateRotationFromMvGrid(samples, 1920u, 1080u, fovY, aspect, true, true);
    assert(estHeavySky.valid);
    assert(std::fabs(estHeavySky.yawDeg - 5.0f) < 0.05f);

    // Skybox WITH real camera MVs (depth=0, mv=turn) is retained and solves cleanly.
    synthesizeRotationGrid(samples, 1920u, 1080u, fovY, aspect, 5.0f, 0.0f, true, false);
    for (size_t idx = 0; idx < 26u; ++idx)
        samples[idx].depth = 0.0f;
    const MvRotationEstimate estValidSky = estimateRotationFromMvGrid(samples, 1920u, 1080u, fovY, aspect, true, true);
    assert(estValidSky.valid);
    assert(std::fabs(estValidSky.yawDeg - 5.0f) < 0.05f);

    // True stationary outdoor camera (40% skybox depth=0 mv=0 + 60% stationary geometry depth=0.05 mv=0)
    // still returns valid (0, 0).
    synthesizeRotationGrid(samples, 1920u, 1080u, fovY, aspect, 0.0f, 0.0f, true, false);
    for (size_t idx = 0; idx < 64u; ++idx)
        samples[idx].depth = (idx < 26u) ? 0.0f : 0.05f;
    const MvRotationEstimate estStillOutdoor =
        estimateRotationFromMvGrid(samples, 1920u, 1080u, fovY, aspect, true, true);
    assert(estStillOutdoor.valid);
    assert(std::fabs(estStillOutdoor.yawDeg) < 0.02f);
    assert(std::fabs(estStillOutdoor.pitchDeg) < 0.02f);

    // True stationary non-skybox scene (std-Z) returns valid (0, 0).
    synthesizeRotationGrid(samples, 1920u, 1080u, fovY, aspect, 0.0f, 0.0f, false, false);
    for (size_t idx = 0; idx < 64u; ++idx)
        samples[idx].depth = 0.95f;
    const MvRotationEstimate estStillStd = estimateRotationFromMvGrid(samples, 1920u, 1080u, fovY, aspect, false, true);
    assert(estStillStd.valid);
    assert(std::fabs(estStillStd.yawDeg) < 0.02f);
    assert(std::fabs(estStillStd.pitchDeg) < 0.02f);

    // 100% unwritten skybox (all depth=0, mv=0) is rejected rather than fabricating a stationary camera.
    for (size_t idx = 0; idx < 64u; ++idx)
    {
        samples[idx].mvPxX = 0.0f;
        samples[idx].mvPxY = 0.0f;
        samples[idx].depth = 0.0f;
        samples[idx].valid = 1.0f;
    }
    assert(!estimateRotationFromMvGrid(samples, 1920u, 1080u, fovY, aspect, true, true).valid);
}

void testRejectsCloseWallIndoorStrafe()
{
    MvProbeSample samples[64] {};
    const float fovY = math::degToRad(60.0f);
    const float aspect = 16.0f / 9.0f;
    const float strafeStepM = 5.0f / 60.0f; // 5 m/s @ 60 FPS

    // Flat 6m wall lateral strafe with zero rotation (previously returned valid=true, yaw~0.7 deg).
    synthesizeTranslationGrid(samples, 1920u, 1080u, fovY, aspect, { strafeStepM, 0.0f, 0.0f }, false, 6.0f, true);
    assert(!estimateRotationFromMvGrid(samples, 1920u, 1080u, fovY, aspect, true, true).valid);
    assert(!estimateRotationFromMvGrid(samples, 1920u, 1080u, fovY, aspect, true, false).valid);

    // Same flat 6m wall strafe in standard-Z.
    synthesizeTranslationGrid(samples, 1920u, 1080u, fovY, aspect, { -strafeStepM, 0.0f, 0.0f }, false, 6.0f, false);
    assert(!estimateRotationFromMvGrid(samples, 1920u, 1080u, fovY, aspect, false, true).valid);

    // Closer 3m wall strafe and vertical jump facing a 6m wall.
    synthesizeTranslationGrid(samples, 1920u, 1080u, fovY, aspect, { strafeStepM, 0.0f, 0.0f }, false, 3.0f, true);
    assert(!estimateRotationFromMvGrid(samples, 1920u, 1080u, fovY, aspect, true, true).valid);

    synthesizeTranslationGrid(samples, 1920u, 1080u, fovY, aspect, { 0.0f, strafeStepM, 0.0f }, false, 6.0f, true);
    assert(!estimateRotationFromMvGrid(samples, 1920u, 1080u, fovY, aspect, true, true).valid);

    // Multi-depth indoor room at narrow ADS FOV (25 deg): far 50% at 6m wall, mid 25% at 3m desk,
    // near 25% at 1.5m foreground. Strafing must be rejected by cross-stratum parallax.
    {
        const float adsFovY = math::degToRad(25.0f);
        const float fy = 1.0f / std::tan(adsFovY * 0.5f);
        const float fx = fy / aspect;
        for (size_t idx = 0; idx < 64u; ++idx)
        {
            const size_t col = idx % 8u;
            const size_t row = idx / 8u;
            const float u = 0.20f + (static_cast<float>(col) + 0.5f) * (0.60f / 8.0f);
            const float ndcX = u * 2.0f - 1.0f;
            const float zMeters = (row < 4u) ? 6.0f : ((row < 6u) ? 3.0f : 1.5f);
            const float prevNdcX = ndcX - (strafeStepM / zMeters) * fx;
            samples[idx].mvPxX = (prevNdcX - ndcX) * 0.5f * 1920.0f;
            samples[idx].mvPxY = 0.0f;
            samples[idx].depth = 0.1f / zMeters;
            samples[idx].valid = 1.0f;
        }
        assert(!estimateRotationFromMvGrid(samples, 1920u, 1080u, adsFovY, aspect, true, true).valid);
    }

    // Genuine 0.7 deg pure yaw (same magnitude as 6m wall strafe) still solves accurately at 60 deg & 25 deg ADS.
    synthesizeRotationGrid(samples, 1920u, 1080u, fovY, aspect, 0.7f, 0.0f, true, false);
    const MvRotationEstimate estSmallYaw = estimateRotationFromMvGrid(samples, 1920u, 1080u, fovY, aspect, true, true);
    assert(estSmallYaw.valid);
    assert(std::fabs(estSmallYaw.yawDeg - 0.7f) < 0.02f);

    const float adsFovY = math::degToRad(25.0f);
    synthesizeRotationGrid(samples, 1920u, 1080u, adsFovY, aspect, 0.7f, 0.0f, true, false);
    const MvRotationEstimate estAdsYaw = estimateRotationFromMvGrid(samples, 1920u, 1080u, adsFovY, aspect, true, true);
    assert(estAdsYaw.valid);
    assert(std::fabs(estAdsYaw.yawDeg - 0.7f) < 0.02f);

    // Genuine 3.0 deg turn in a multi-depth room with a camera-locked foreground weapon (mv=0 on bottom 2 rows)
    // must NOT be falsely rejected by the cross-stratum parallax check.
    synthesizeRotationGrid(samples, 1920u, 1080u, fovY, aspect, 3.0f, 0.0f, true, false);
    for (size_t idx = 0; idx < 64u; ++idx)
    {
        const size_t row = idx / 8u;
        if (row < 4u)
            samples[idx].depth = 0.1f / 10.0f;
        else if (row < 6u)
            samples[idx].depth = 0.1f / 4.0f;
        else
        {
            samples[idx].depth = 0.1f / 1.0f;
            samples[idx].mvPxX = 0.0f;
            samples[idx].mvPxY = 0.0f;
        }
    }
    const MvRotationEstimate estMultiDepthRot =
        estimateRotationFromMvGrid(samples, 1920u, 1080u, fovY, aspect, true, true);
    assert(estMultiDepthRot.valid);
    assert(std::fabs(estMultiDepthRot.yawDeg - 3.0f) < 0.02f);
}

void testRejectsInsufficientAndChaoticSamples()
{
    MvProbeSample samples[64] {};
    for (size_t i = 0; i < 6u; ++i)
    {
        samples[i].valid = 1.0f;
        samples[i].mvPxX = 5.0f;
    }
    assert(!estimateRotationFromMvGrid(samples, 1280u, 720u, math::degToRad(60.0f), 16.0f / 9.0f, true, false).valid);

    for (size_t i = 0; i < 64u; ++i)
    {
        samples[i].valid = 1.0f;
        samples[i].mvPxX = static_cast<float>((static_cast<int>(i % 7u) - 3) * 180);
        samples[i].mvPxY = static_cast<float>((static_cast<int>(i % 5u) - 2) * 120);
        samples[i].depth = 0.5f;
    }
    assert(!estimateRotationFromMvGrid(samples, 1280u, 720u, math::degToRad(60.0f), 16.0f / 9.0f, true, false).valid);
}

void synthesize6DofGrid(MvProbeSample out[192], uint32_t mvW, uint32_t mvH, float fovYRad, float aspect, float yawDeg,
                        float pitchDeg, float rollDeg, Vec3 transCur, bool depthInverted, float projM10, float projM14,
                        bool skyboxOnly, bool addOutliers)
{
    const float fy = 1.0f / std::tan(fovYRad * 0.5f);
    const float fx = fy / aspect;
    const float yR = math::degToRad(yawDeg);
    const float pR = math::degToRad(pitchDeg);
    const float rR = math::degToRad(rollDeg);

    // Construct R_prev_from_cur = R_y(yaw) * R_x(-pitch) * R_z(roll) matching our convention:
    // +yaw turns right (fwd -> +X), +pitch pitches up (fwd -> +Y), +roll tilts right down (-Y).
    const float cy = std::cos(yR), sy = std::sin(yR);
    const float cp = std::cos(pR), sp = std::sin(pR);
    const float cr = std::cos(rR), sr = std::sin(rR);
    const Vec3 rYp { cy, 0.0f, -sy };
    const Vec3 uYp { -sy * sp, cp, -cy * sp };
    const Vec3 fYp { sy * cp, sp, cy * cp };
    const Vec3 col0 { rYp.x * cr - uYp.x * sr, rYp.y * cr - uYp.y * sr, rYp.z * cr - uYp.z * sr };
    const Vec3 col1 { rYp.x * sr + uYp.x * cr, rYp.y * sr + uYp.y * cr, rYp.z * sr + uYp.z * cr };
    const Vec3 col2 = fYp;
    const Vec3 transPrev {
        col0.x * transCur.x + col1.x * transCur.y + col2.x * transCur.z,
        col0.y * transCur.x + col1.y * transCur.y + col2.y * transCur.z,
        col0.z * transCur.x + col1.z * transCur.y + col2.z * transCur.z,
    };

    for (size_t idx = 0; idx < 192u; ++idx)
    {
        const size_t col = idx % 16u;
        const size_t row = idx / 16u;
        const float u = 0.08f + (static_cast<float>(col) + 0.5f) * (0.84f / 16.0f);
        const float v = 0.08f + (static_cast<float>(row) + 0.5f) * (0.84f / 12.0f);
        const float ndcX = u * 2.0f - 1.0f;
        const float ndcY = 1.0f - v * 2.0f;
        const float cxRay = ndcX / fx;
        const float cyRay = ndcY / fy;

        const float zMeters = skyboxOnly ? 1e6f : (4.0f + 1.5f * static_cast<float>((col * 3u + row * 5u) % 9u));
        const float invZ = skyboxOnly ? 0.0f : (1.0f / zMeters);
        const float px = col0.x * cxRay + col1.x * cyRay + col2.x + invZ * transPrev.x;
        const float py = col0.y * cxRay + col1.y * cyRay + col2.y + invZ * transPrev.y;
        const float pz = col0.z * cxRay + col1.z * cyRay + col2.z + invZ * transPrev.z;
        const float prevNdcX = (px / pz) * fx;
        const float prevNdcY = (py / pz) * fy;

        out[idx].mvPxX = (prevNdcX - ndcX) * 0.5f * static_cast<float>(mvW);
        out[idx].mvPxY = (ndcY - prevNdcY) * 0.5f * static_cast<float>(mvH);
        out[idx].depth = skyboxOnly ? (depthInverted ? 0.0001f : 0.9999f) : (projM10 + projM14 * invZ);
        out[idx].valid = 1.0f;

        if (addOutliers && (idx % 4u) == 0u) // 25% moving foreground objects / weapon pixels
        {
            out[idx].mvPxX += 48.0f;
            out[idx].mvPxY -= 31.0f;
            out[idx].depth = projM10 + projM14 / 0.8f;
        }
    }
}

void testJoint6DofDecouplesStrafeAndRoll()
{
    constexpr uint32_t kW = 1920u;
    constexpr uint32_t kH = 1080u;
    const float fovY = math::degToRad(65.0f);
    const float aspect = 16.0f / 9.0f;
    const float nearZ = 0.1f;
    const float farZ = 1000.0f;

    // 1. Simultaneous rotation (yaw=3.5, pitch=-1.8, roll=1.2) + lateral/forward strafe (0.18, 0.04, 0.12)
    //    with 25% moving foreground outliers across both reversed-Z and standard-Z.
    for (bool invZ : { true, false })
    {
        const Mat4 proj = math::buildPerspectiveProjection(fovY, aspect, nearZ, farZ, invZ);
        MvProbeSample samples[192] {};
        synthesize6DofGrid(samples, kW, kH, fovY, aspect, 3.5f, -1.8f, 1.2f, { 0.18f, 0.04f, 0.12f }, invZ, proj.m[10],
                           proj.m[14], false, true);

        MvCamera6DofEstimate est {};
        assert(estimateCamera6DofFromMvGrid(samples, 192u, fovY, aspect, invZ, proj.m[10], proj.m[14], est, kW, kH));
        assert(est.valid);
        assert(est.inlierRatio >= 0.70f);
        assert(est.residualPx < 0.1f);
        assert(std::fabs(est.yawDeg - 3.5f) < 0.05f);
        assert(std::fabs(est.pitchDeg - (-1.8f)) < 0.05f);
        assert(std::fabs(est.rollDeg - 1.2f) < 0.05f);
        assert(std::fabs(est.transX - 0.18f) < 0.02f);
        assert(std::fabs(est.transY - 0.04f) < 0.02f);
        assert(std::fabs(est.transZ - 0.12f) < 0.02f);
    }

    // 2. Pure rotation / skybox-only (invZ ~= 0) stays well-conditioned with zero NaN/Inf.
    {
        const Mat4 proj = math::buildPerspectiveProjection(fovY, aspect, nearZ, farZ, true);
        MvProbeSample samples[192] {};
        synthesize6DofGrid(samples, kW, kH, fovY, aspect, -4.0f, 2.2f, -0.8f, { 0.0f, 0.0f, 0.0f }, true, proj.m[10],
                           proj.m[14], true, false);
        MvCamera6DofEstimate est {};
        assert(estimateCamera6DofFromMvGrid(samples, 192u, fovY, aspect, true, proj.m[10], proj.m[14], est, kW, kH));
        assert(std::isfinite(est.yawDeg) && std::isfinite(est.pitchDeg) && std::isfinite(est.rollDeg));
        assert(std::isfinite(est.transX) && std::isfinite(est.transY) && std::isfinite(est.transZ));
        assert(std::fabs(est.yawDeg - (-4.0f)) < 0.05f);
        assert(std::fabs(est.pitchDeg - 2.2f) < 0.05f);
        assert(std::fabs(est.rollDeg - (-0.8f)) < 0.05f);
        assert(std::fabs(est.transX) < 1e-3f && std::fabs(est.transY) < 1e-3f && std::fabs(est.transZ) < 1e-3f);
    }

    // 3. Extreme / degenerate inputs return false cleanly.
    {
        MvCamera6DofEstimate est {};
        assert(!estimateCamera6DofFromMvGrid(nullptr, 192u, fovY, aspect, true, 0.0f, 0.1f, est));
        MvProbeSample bad[192] {};
        assert(!estimateCamera6DofFromMvGrid(bad, 0u, fovY, aspect, true, 0.0f, 0.1f, est));
        assert(!estimateCamera6DofFromMvGrid(bad, 192u, 0.0f, aspect, true, 0.0f, 0.1f, est));
        for (MvProbeSample& s : bad)
        {
            s.mvPxX = 1.0f;
            s.depth = std::nanf("");
            s.valid = 1.0f;
        }
        assert(!estimateCamera6DofFromMvGrid(bad, 192u, fovY, aspect, true, 0.0f, 0.1f, est));
    }
}

void testVirtualPitchEstimator()
{
    // Pitched +30 deg upward, performing repeated horizontal world-up turns (alternating right/left).
    {
        VirtualPitchEstimator vpe;
        const float truePitchDeg = 30.0f;
        const float sinP = std::sin(math::degToRad(truePitchDeg));
        const float cosP = std::cos(math::degToRad(truePitchDeg));
        for (int i = 0; i < 12; ++i)
        {
            const float worldYaw = (i % 2 == 0) ? 4.0f : -3.5f;
            vpe.update(worldYaw * cosP, 0.0f, -worldYaw * sinP);
        }
        assert(vpe.hasLock());
        assert(std::fabs(vpe.pitchDeg() - truePitchDeg) < 0.5f);

        float wYaw = 0.0f, wPitch = 0.0f, resRoll = 0.0f;
        vpe.applyVirtualPitchCorrection(5.0f * cosP, 0.0f, -5.0f * sinP, wYaw, wPitch, resRoll);
        assert(std::fabs(wYaw - 5.0f) < 0.05f);
        assert(std::fabs(resRoll) < 0.05f);
    }

    // Pitched -45 deg downward, performing horizontal world-up turns.
    {
        VirtualPitchEstimator vpe;
        const float truePitchDeg = -45.0f;
        const float sinP = std::sin(math::degToRad(truePitchDeg));
        const float cosP = std::cos(math::degToRad(truePitchDeg));
        for (int i = 0; i < 16; ++i)
        {
            const float worldYaw = (i % 2 == 0) ? -5.0f : 4.5f;
            vpe.update(worldYaw * cosP, 0.0f, -worldYaw * sinP);
        }
        assert(vpe.hasLock());
        assert(std::fabs(vpe.pitchDeg() - truePitchDeg) < 0.6f);

        const float wYaw = vpe.worldUpYawDeg(-6.0f * cosP, 6.0f * sinP);
        assert(std::fabs(wYaw - (-6.0f)) < 0.1f);
    }
}

} // namespace

int main()
{
    testRotationRecovery();
    testWideFovAndUltrawideTurns();
    testAsymmetricSkyGroundDepth();
    testRejectsTranslationalParallax();
    testSkyboxZeroMvDoesNotCollapseTurn();
    testRejectsCloseWallIndoorStrafe();
    testRejectsInsufficientAndChaoticSamples();
    testJoint6DofDecouplesStrafeAndRoll();
    testVirtualPitchEstimator();
    std::printf("test_mv_camera: ALL PASSED\n");
    return 0;
}
