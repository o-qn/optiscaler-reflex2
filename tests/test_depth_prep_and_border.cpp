#include "reflex2/math.h"
#include "reflex2/temporal_border.h"

#ifdef NDEBUG
#undef NDEBUG
#endif
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace
{

using namespace reflex2;

bool approxEq(float a, float b, float eps = 1e-4f) { return std::fabs(a - b) <= eps; }

Mat4 makePerspective(bool rightHanded, bool depthInverted, float fovYRad, float aspect, float nearZ, float farZ)
{
    const float h = 1.0f / std::tan(fovYRad * 0.5f);
    const float w = h / aspect;
    Mat4 p {};
    std::memset(p.m, 0, sizeof(p.m));
    p.m[0] = w;
    p.m[5] = h;
    if (!rightHanded)
    {
        p.m[11] = 1.0f;
        if (depthInverted)
        {
            p.m[10] = -nearZ / (farZ - nearZ);
            p.m[14] = (farZ * nearZ) / (farZ - nearZ);
        }
        else
        {
            p.m[10] = farZ / (farZ - nearZ);
            p.m[14] = -(farZ * nearZ) / (farZ - nearZ);
        }
    }
    else
    {
        p.m[11] = -1.0f;
        if (depthInverted)
        {
            p.m[10] = nearZ / (farZ - nearZ);
            p.m[14] = (farZ * nearZ) / (farZ - nearZ);
        }
        else
        {
            p.m[10] = -farZ / (farZ - nearZ);
            p.m[14] = -(farZ * nearZ) / (farZ - nearZ);
        }
    }
    return p;
}

float depthForDistance(float dist, float effM10, float projM14) { return effM10 + projM14 / dist; }

CameraConstants makeCamera(bool rightHanded, bool depthInverted, float yawDeg, float pitchDeg = 0.0f,
                           float fovDeg = 70.0f, float aspect = 16.0f / 9.0f)
{
    CameraConstants cam {};
    cam.right = { 1.0f, 0.0f, 0.0f };
    cam.up = { 0.0f, 1.0f, 0.0f };
    cam.fwd = { 0.0f, 0.0f, 1.0f };
    math::rotateCameraBasis(cam.right, cam.up, cam.fwd, math::degToRad(yawDeg), math::degToRad(pitchDeg), cam.right,
                            cam.up, cam.fwd);
    cam.fovYRad = math::degToRad(fovDeg);
    cam.aspectRatio = aspect;
    cam.nearPlane = 0.1f;
    cam.farPlane = 1000.0f;
    cam.depthInverted = depthInverted;
    cam.viewToClip = makePerspective(rightHanded, depthInverted, cam.fovYRad, aspect, cam.nearPlane, cam.farPlane);
    cam.worldToView = math::buildWorldToView(cam.pos, cam.right, cam.up, cam.fwd, rightHanded);
    cam.valid = true;
    return cam;
}

void testDepthPrepPyramidMultipleResolutions()
{
    struct Res
    {
        uint32_t w;
        uint32_t h;
    };
    const std::array<Res, 6> resolutions = { {
        { 1920u, 1080u },
        { 2560u, 1440u },
        { 3440u, 1440u },
        { 1280u, 720u },
        { 1366u, 768u }, // non-multiple-of-16 and non-multiple-of-4
        { 101u, 67u },   // prime non-multiple-of-16 / 4 stress case
    } };

    for (const Res& r : resolutions)
    {
        const size_t total = static_cast<size_t>(r.w) * static_cast<size_t>(r.h);
        std::vector<float> depth(total);
        for (uint32_t y = 0u; y < r.h; ++y)
        {
            for (uint32_t x = 0u; x < r.w; ++x)
            {
                const float pattern = 0.05f + 0.85f * (static_cast<float>((x * 37u + y * 17u) % 997u) / 996.0f);
                depth[static_cast<size_t>(y) * r.w + x] = pattern;
            }
        }

        std::vector<float> clean;
        std::vector<DepthPyramidTexel> pyr;
        std::vector<float> gunMask;
        uint32_t pyrW = 0u;
        uint32_t pyrH = 0u;
        evaluateDepthPrepGunMask(depth.data(), r.w, r.h, 0.0f, 0.1f, 0.0f, true, clean, pyr, pyrW, pyrH, gunMask);

        assert(clean.size() == total);
        assert(pyrW == (r.w + 3u) / 4u);
        assert(pyrH == (r.h + 3u) / 4u);
        assert(pyr.size() == static_cast<size_t>(pyrW) * static_cast<size_t>(pyrH));
        for (size_t i = 0u; i < total; ++i)
        {
            assert(clean[i] == depth[i]);
            assert(gunMask[i] == 0.0f);
        }

        // Brute-force verify every single 4x4 pyramid block (including partial edge blocks!).
        for (uint32_t py = 0u; py < pyrH; ++py)
        {
            for (uint32_t px = 0u; px < pyrW; ++px)
            {
                float refMin = 1e9f;
                float refMax = -1e9f;
                for (uint32_t oy = 0u; oy < 4u; ++oy)
                {
                    const uint32_t sy = py * 4u + oy;
                    if (sy >= r.h)
                        continue;
                    for (uint32_t ox = 0u; ox < 4u; ++ox)
                    {
                        const uint32_t sx = px * 4u + ox;
                        if (sx >= r.w)
                            continue;
                        const float v = depth[static_cast<size_t>(sy) * r.w + sx];
                        refMin = std::min(refMin, v);
                        refMax = std::max(refMax, v);
                    }
                }
                const DepthPyramidTexel& got = pyr[static_cast<size_t>(py) * pyrW + px];
                assert(got.minDepth == refMin);
                assert(got.maxDepth == refMax);
            }
        }
    }
}

void testGunMaskLhRhReversedAndStandardZ()
{
    for (bool rh : { false, true })
    {
        for (bool invZ : { true, false })
        {
            const Mat4 proj = makePerspective(rh, invZ, math::degToRad(70.0f), 16.0f / 9.0f, 0.1f, 1000.0f);
            const float wSign = (proj.m[11] < 0.0f) ? -1.0f : 1.0f;
            const float effM10 = wSign * proj.m[10];
            const float projM14 = proj.m[14];

            constexpr uint32_t kW = 32u;
            constexpr uint32_t kH = 32u;
            const float dWall = depthForDistance(20.0f, effM10, projM14);
            const float dGun = depthForDistance(0.45f, effM10, projM14);
            const float dCutoffBg = depthForDistance(0.78f, effM10, projM14);

            std::vector<float> depth(kW * kH, dWall);
            // Solid 10x10 weapon block at [10..19, 10..19] with a 1-px interior crack at (15, 15).
            for (uint32_t y = 10u; y < 20u; ++y)
                for (uint32_t x = 10u; x < 20u; ++x)
                    depth[y * kW + x] = dGun;
            depth[15u * kW + 15u] = dWall;
            // Isolated 1-px noise spike in far background at (3, 3).
            depth[3u * kW + 3u] = dGun;
            // Stock boundary pixel right past 0.75m cutoff at (9, 14) adjacent to the gun block.
            depth[14u * kW + 9u] = dCutoffBg;

            std::vector<float> clean;
            std::vector<DepthPyramidTexel> pyr;
            std::vector<float> gunMask;
            uint32_t pyrW = 0u, pyrH = 0u;
            evaluateDepthPrepGunMask(depth.data(), kW, kH, effM10, projM14, 0.75f, invZ, clean, pyr, pyrW, pyrH,
                                     gunMask);

            assert(gunMask[14u * kW + 14u] == 1.0f);        // interior held
            assert(gunMask[15u * kW + 15u] == 1.0f);        // 1-px edge/optic crack closed
            assert(gunMask[3u * kW + 3u] == 0.0f);          // isolated noise suppressed
            assert(gunMask[12u * kW + 9u] == 0.0f);         // far background neighbor -> zero halo
            assert(approxEq(gunMask[14u * kW + 9u], 0.5f)); // soft ramp at 0.75m cutoff plane
            assert(gunMask[0u] == 0.0f);
        }
    }
}

void testQuarterResCharMask4kAndFootContinuity()
{
    // 4K full-res -> 960x540 quarter-res pyramid.
    constexpr uint32_t kPyrW = 960u;
    constexpr uint32_t kPyrH = 540u;
    constexpr float kPivotDist = 3.0f;

    for (bool rh : { false, true })
    {
        const Mat4 proj = makePerspective(rh, true, math::degToRad(65.0f), 16.0f / 9.0f, 0.1f, 1000.0f);
        const float wSign = (proj.m[11] < 0.0f) ? -1.0f : 1.0f;
        const float effM10 = wSign * proj.m[10];
        const float projM14 = proj.m[14];
        const float dBg = depthForDistance(25.0f, effM10, projM14);

        std::vector<DepthPyramidTexel> pyr(static_cast<size_t>(kPyrW) * kPyrH, { dBg, dBg });

        // Wide 3P character torso (~22% of screen width = 212 px at 960 qres, spanning [374..585], y=[190..360]).
        const float dTorso = depthForDistance(3.0f, effM10, projM14);
        for (uint32_t y = 190u; y <= 360u; ++y)
            for (uint32_t x = 374u; x <= 585u; ++x)
                pyr[static_cast<size_t>(y) * kPyrW + x] = { dTorso, dTorso };

        // Narrow legs/ankles (y=[361..415], x=[455..475] and [485..505]) stepping linearly from 3.0m to 3.10m.
        for (uint32_t y = 361u; y <= 415u; ++y)
        {
            const float t = static_cast<float>(y - 360u) / 55.0f;
            const float dLeg = depthForDistance(3.0f + 0.10f * t, effM10, projM14);
            for (uint32_t x = 455u; x <= 475u; ++x)
                pyr[static_cast<size_t>(y) * kPyrW + x] = { dLeg, dLeg };
            for (uint32_t x = 485u; x <= 505u; ++x)
                pyr[static_cast<size_t>(y) * kPyrW + x] = { dLeg, dLeg };
        }

        // Flat horizontal ground plane beneath the feet (y=[416..539]), sloping gently 3.10m -> 2.60m.
        for (uint32_t y = 416u; y < kPyrH; ++y)
        {
            const float t = static_cast<float>(y - 416u) / static_cast<float>(kPyrH - 416u);
            const float dFloor = depthForDistance(3.10f - 0.50f * t, effM10, projM14);
            for (uint32_t x = 0u; x < kPyrW; ++x)
                pyr[static_cast<size_t>(y) * kPyrW + x] = { dFloor, dFloor };
        }

        std::vector<float> mask;
        evaluateQuarterResCharMask(pyr.data(), kPyrW, kPyrH, effM10, projM14, kPivotDist, true, mask);

        // 1. Center of wide 4K torso (22% screen width) must have ZERO hollow holes.
        assert(mask[275u * kPyrW + 480u] == 1.0f);
        assert(mask[275u * kPyrW + 400u] == 1.0f);
        assert(mask[275u * kPyrW + 560u] == 1.0f);

        // 2. Ankles/feet standing in front of background must stay locked to torso.
        assert(mask[400u * kPyrW + 465u] == 1.0f);
        assert(mask[400u * kPyrW + 495u] == 1.0f);

        // 3. Flat floor pixels at pivot depth (far from ankles) must be rejected (0.0f).
        assert(mask[460u * kPyrW + 250u] == 0.0f);
        assert(mask[460u * kPyrW + 480u] == 0.0f);
        assert(mask[460u * kPyrW + 700u] == 0.0f);

        // 4. 1-texel morphological dilation produces feathered edge next to torso silhouette.
        assert(mask[275u * kPyrW + 373u] == 0.75f);
        assert(mask[189u * kPyrW + 373u] == 0.45f);
        assert(mask[275u * kPyrW + 370u] == 0.0f);
    }
}

void testTemporalBorderTurnReversalAndDoubleUncovered()
{
    constexpr uint32_t kW = 320u;
    constexpr uint32_t kH = 180u;
    constexpr float kFarZ = 0.0f; // reversed-Z

    // 1. Matrix sanity + LH/RH parity + TAA jitter stripping.
    for (bool rh : { false, true })
    {
        const CameraConstants prevCam = makeCamera(rh, true, 0.0f);
        CameraConstants srcCam = makeCamera(rh, true, 8.0f);
        CameraConstants tgtCam = makeCamera(rh, true, 3.0f);
        srcCam.viewToClip.m[8] = 0.004f;
        srcCam.viewToClip.m[9] = -0.003f;
        tgtCam.viewToClip.m[8] = -0.005f;
        tgtCam.viewToClip.m[9] = 0.002f;

        Mat4 toDrawn {}, fromDrawn {}, toPrev {};
        assert(buildTemporalBorderMatrices(srcCam, &prevCam, tgtCam, toDrawn, fromDrawn, toPrev));

        const Mat4 prod = math::mat4Mul(toDrawn, fromDrawn);
        for (int i = 0; i < 16; ++i)
        {
            const float expected = ((i % 5) == 0) ? 1.0f : 0.0f;
            assert(approxEq(prod.m[i], expected, 1e-3f));
        }

        // Verify jitter-free equivalence against clean projections.
        const CameraConstants cleanSrc = makeCamera(rh, true, 8.0f);
        const CameraConstants cleanTgt = makeCamera(rh, true, 3.0f);
        Mat4 cleanTo {}, cleanFrom {}, cleanPrev {};
        assert(buildTemporalBorderMatrices(cleanSrc, &prevCam, cleanTgt, cleanTo, cleanFrom, cleanPrev));
        for (int i = 0; i < 16; ++i)
        {
            assert(approxEq(toDrawn.m[i], cleanTo.m[i], 1e-5f));
            assert(approxEq(toPrev.m[i], cleanPrev.m[i], 1e-5f));
        }

        // 2. Turn reversal (prev=0 deg -> source=+8 deg -> target=+3 deg):
        //    left uncovered border is covered by prev=0 deg and must recover >90% from PrevBackbuffer!
        const TemporalBorderStats revStats =
            evaluateTemporalBorderCoverage(kW, kH, kFarZ, toDrawn, toPrev, true, 0.005f);
        assert(!revStats.hasNonFinite);
        assert(revStats.uncoveredPixels > 0u);
        assert(revStats.recoveredFromPrevPixels * 10u > revStats.uncoveredPixels * 9u);
        assert(revStats.maxSeamBlend >= 0.99f);

        // 3. With prevMask blocking the entire left side, reprojection must reject masked pixels and fall back.
        std::vector<float> blockedPrevMask(kW * kH, 1.0f);
        const TemporalBorderStats maskedStats = evaluateTemporalBorderCoverage(kW, kH, kFarZ, toDrawn, toPrev, true,
                                                                               0.005f, blockedPrevMask.data(), kW, kH);
        assert(!maskedStats.hasNonFinite);
        assert(maskedStats.uncoveredPixels == revStats.uncoveredPixels);
        assert(maskedStats.recoveredFromPrevPixels == 0u);
        assert(maskedStats.fallbackInpaintPixels == maskedStats.uncoveredPixels);
    }

    // 4. Continued whip-turn in same direction (prev=0 -> source=+8 -> target=+20):
    //    right border is uncovered in BOTH source and prev -> clean 2D fallback, zero NaN/Inf.
    {
        const CameraConstants prevCam = makeCamera(false, true, 0.0f);
        const CameraConstants srcCam = makeCamera(false, true, 8.0f);
        const CameraConstants tgtCam = makeCamera(false, true, 20.0f);
        Mat4 toDrawn {}, fromDrawn {}, toPrev {};
        assert(buildTemporalBorderMatrices(srcCam, &prevCam, tgtCam, toDrawn, fromDrawn, toPrev));
        const TemporalBorderStats whipStats =
            evaluateTemporalBorderCoverage(kW, kH, kFarZ, toDrawn, toPrev, true, 0.01f);
        assert(!whipStats.hasNonFinite);
        assert(whipStats.uncoveredPixels > 0u);
        assert(whipStats.fallbackInpaintPixels == whipStats.uncoveredPixels);
        assert(whipStats.recoveredFromPrevPixels == 0u);
    }

    // 5. No previous frame -> 100% fallback cleanly.
    {
        const CameraConstants srcCam = makeCamera(false, true, 0.0f);
        const CameraConstants tgtCam = makeCamera(false, true, 8.0f);
        Mat4 toDrawn {}, fromDrawn {}, toPrev {};
        assert(buildTemporalBorderMatrices(srcCam, nullptr, tgtCam, toDrawn, fromDrawn, toPrev));
        const TemporalBorderStats noPrevStats =
            evaluateTemporalBorderCoverage(kW, kH, kFarZ, toDrawn, toPrev, false, 0.01f);
        assert(!noPrevStats.hasNonFinite);
        assert(noPrevStats.uncoveredPixels > 0u);
        assert(noPrevStats.recoveredFromPrevPixels == 0u);
        assert(noPrevStats.fallbackInpaintPixels == noPrevStats.uncoveredPixels);
    }

    // 6. HDR perceptual luma parity with PR 3 edge_blur_cs.
    assert(approxEq(evaluateTemporalBorderPerceptualLuma(0.5f, 0.5f, 0.5f), 0.5f, 1e-5f));
    assert(approxEq(evaluateTemporalBorderPerceptualLuma(1.0f, 1.0f, 1.0f), 1.0f, 1e-5f));
    assert(approxEq(evaluateTemporalBorderPerceptualLuma(16.0f, 16.0f, 16.0f), 2.0f, 1e-4f));
}

} // namespace

int main()
{
    testDepthPrepPyramidMultipleResolutions();
    testGunMaskLhRhReversedAndStandardZ();
    testQuarterResCharMask4kAndFootContinuity();
    testTemporalBorderTurnReversalAndDoubleUncovered();
    std::printf("test_depth_prep_and_border: ALL PASSED\n");
    return 0;
}
