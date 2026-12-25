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

} // namespace

int main()
{
    testRotationRecovery();
    testRejectsInsufficientAndChaoticSamples();
    std::printf("test_mv_camera: ALL PASSED\n");
    return 0;
}
