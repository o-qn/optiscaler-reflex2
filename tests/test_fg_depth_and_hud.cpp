#include "reflex2/fg_depth_and_hud.h"
#include "reflex2/math.h"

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
#include <limits>
#include <vector>

namespace
{

using namespace reflex2;

bool approxEq(float a, float b, float eps = 1e-3f) { return std::fabs(a - b) <= eps; }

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
        p.m[10] = depthInverted ? (-nearZ / (farZ - nearZ)) : (farZ / (farZ - nearZ));
        p.m[14] = depthInverted ? ((farZ * nearZ) / (farZ - nearZ)) : (-(farZ * nearZ) / (farZ - nearZ));
    }
    else
    {
        p.m[11] = -1.0f;
        p.m[10] = depthInverted ? (nearZ / (farZ - nearZ)) : (-farZ / (farZ - nearZ));
        p.m[14] = depthInverted ? ((farZ * nearZ) / (farZ - nearZ)) : (-(farZ * nearZ) / (farZ - nearZ));
    }
    return p;
}

CameraConstants makeCam(bool rightHanded, bool depthInverted, float yawDeg, float pitchDeg = 0.0f, float fovDeg = 70.0f,
                        float aspect = 16.0f / 9.0f)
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

void fillUniformPatch(HudRgb patch[9], HudRgb val)
{
    for (int i = 0; i < 9; ++i)
        patch[i] = val;
}

void testDepthReprojectionAccuracyAndMerge()
{
    constexpr uint32_t kW = 1920u;
    constexpr uint32_t kH = 1080u;

    // 1. Fast 10-deg turn on 2x (phaseT = 0.5) and 3x (phaseT = 0.333) across LH/RH and rev-Z/std-Z.
    for (bool rh : { false, true })
    {
        for (bool invZ : { true, false })
        {
            const float farZ = invZ ? 0.0f : 1.0f;
            const CameraConstants prevCam = makeCam(rh, invZ, 0.0f);
            const CameraConstants curCam = makeCam(rh, invZ, 10.0f);

            for (float phaseT : { 0.5f, 1.0f / 3.0f })
            {
                const CameraConstants phaseCam = makeCam(rh, invZ, 10.0f * phaseT);
                const float rawErr = evaluateDepthReprojectErrorPx(phaseCam, curCam, kW, kH, farZ, false);
                const float reprojErr = evaluateDepthReprojectErrorPx(phaseCam, curCam, kW, kH, farZ, true);
                assert(rawErr > 60.0f);
                assert(reprojErr <= 1.5f);

                // Closest-depth merge between curDepth (far) and prevDepth (near foreground pillar).
                constexpr uint32_t kSmallW = 64u;
                constexpr uint32_t kSmallH = 64u;
                const float nearVal = invZ ? 0.25f : 0.05f;
                const float farVal = invZ ? 0.01f : 0.99f;
                std::vector<float> curBuf(kSmallW * kSmallH, farVal);
                std::vector<float> prevBuf(kSmallW * kSmallH, nearVal);
                Mat4 p2c {}, p2p {};
                assert(buildDepthReprojectMatrices(phaseCam, curCam, &prevCam, p2c, p2p));
                const float merged = reprojectDepthSample(32u, 32u, kSmallW, kSmallH, curBuf.data(), kSmallW, kSmallH,
                                                          prevBuf.data(), kSmallW, kSmallH, p2c, p2p, invZ, farZ, true);
                assert(approxEq(merged, nearVal, 1e-5f));
            }
        }
    }

    // 2. TAA jitter stripping produces identical phaseToCur matrices.
    CameraConstants phaseClean = makeCam(false, true, 5.0f);
    CameraConstants curClean = makeCam(false, true, 10.0f);
    CameraConstants phaseJit = phaseClean;
    CameraConstants curJit = curClean;
    phaseJit.viewToClip.m[8] = 0.004f;
    phaseJit.viewToClip.m[9] = -0.003f;
    curJit.viewToClip.m[8] = -0.005f;
    curJit.viewToClip.m[9] = 0.002f;
    Mat4 a0 {}, a1 {}, b0 {}, b1 {};
    assert(buildDepthReprojectMatrices(phaseClean, curClean, nullptr, a0, a1));
    assert(buildDepthReprojectMatrices(phaseJit, curJit, nullptr, b0, b1));
    for (int i = 0; i < 16; ++i)
        assert(approxEq(a0.m[i], b0.m[i], 1e-5f));
}

void testDepthReprojectionNoMvSingleSilhouette()
{
    // TLOU2-like LH std-Z (near=0.24, far=5000) moving foreground object at 3m shifting 0.15m/frame laterally
    // while camera is static (pure object motion: zero camera-rotation diff between prevCam, phaseCam, curCam).
    constexpr uint32_t kW = 256u;
    constexpr uint32_t kH = 144u;
    constexpr float kNear = 0.24f;
    constexpr float kFar = 5000.0f;
    constexpr float kFovDeg = 70.0f;
    const float aspect = static_cast<float>(kW) / static_cast<float>(kH);
    const Mat4 proj = makePerspective(false, false, math::degToRad(kFovDeg), aspect, kNear, kFar);
    auto makeStdCam = [&](float yawDeg)
    {
        CameraConstants cam = makeCam(false, false, yawDeg, 0.0f, kFovDeg, aspect);
        cam.nearPlane = kNear;
        cam.farPlane = kFar;
        cam.viewToClip = proj;
        return cam;
    };
    auto depthAtZ = [&](float z) { return (proj.m[10] * z + proj.m[14]) / z; };

    const float bgDepth = depthAtZ(20.0f);
    const float fgDepth = depthAtZ(3.0f);
    assert(bgDepth - fgDepth > 0.02f); // triggers silhouette guard if enabled

    const CameraConstants prevCam = makeStdCam(0.0f);
    const CameraConstants phaseCam = makeStdCam(0.0f);
    const CameraConstants curCam = makeStdCam(0.0f);
    Mat4 p2c {}, p2p {};
    assert(buildDepthReprojectMatrices(phaseCam, curCam, &prevCam, p2c, p2p));

    // Place a 6px-wide object at x=[100..105] in prevDepth (N-1) and shifted to x=[108..113] in curDepth (N).
    std::vector<float> prevBuf(kW * kH, bgDepth);
    std::vector<float> curBuf(kW * kH, bgDepth);
    for (uint32_t y = 60u; y < 84u; ++y)
    {
        for (uint32_t x = 100u; x < 106u; ++x)
            prevBuf[static_cast<size_t>(y) * kW + x] = fgDepth;
        for (uint32_t x = 108u; x < 114u; ++x)
            curBuf[static_cast<size_t>(y) * kW + x] = fgDepth;
    }

    // With hasMv=false:
    //  - prev-only position (x=102) stays background (no double-depth stamp from prevDepth).
    //  - 1px outside cur silhouette (x=107) stays background (no +-1px silhouette-guard halo).
    //  - cur position (x=110) retains its single foreground depth.
    const float prevSpotNoMv = reprojectDepthSample(102u, 72u, kW, kH, curBuf.data(), kW, kH, prevBuf.data(), kW, kH,
                                                    p2c, p2p, false, 1.0f, /*hasMv=*/false);
    const float haloSpotNoMv = reprojectDepthSample(107u, 72u, kW, kH, curBuf.data(), kW, kH, prevBuf.data(), kW, kH,
                                                    p2c, p2p, false, 1.0f, /*hasMv=*/false);
    const float curSpotNoMv = reprojectDepthSample(110u, 72u, kW, kH, curBuf.data(), kW, kH, prevBuf.data(), kW, kH,
                                                   p2c, p2p, false, 1.0f, /*hasMv=*/false);
    assert(approxEq(prevSpotNoMv, bgDepth, 1e-5f));
    assert(approxEq(haloSpotNoMv, bgDepth, 1e-5f));
    assert(approxEq(curSpotNoMv, fgDepth, 1e-5f));

    // Contrast with hasMv=true: both prevDepth merge and 3x3 silhouette guard remain active for MV-backed callers.
    const float prevSpotMv = reprojectDepthSample(102u, 72u, kW, kH, curBuf.data(), kW, kH, prevBuf.data(), kW, kH, p2c,
                                                  p2p, false, 1.0f, /*hasMv=*/true);
    const float haloSpotMv = reprojectDepthSample(107u, 72u, kW, kH, curBuf.data(), kW, kH, prevBuf.data(), kW, kH, p2c,
                                                  p2p, false, 1.0f, /*hasMv=*/true);
    assert(approxEq(prevSpotMv, fgDepth, 1e-5f));
    assert(approxEq(haloSpotMv, fgDepth, 1e-5f));
}

void testHdrOpaqueWhiteAndDarkHud()
{
    HudRgb bb[9] {};
    HudRgb hl[9] {};

    // 1. Opaque 250-nit white HUD in HDR10 PQ (mode 1) over black, 10-nit, and 100-nit backgrounds.
    const float pq250 = fgdetail::linearNitsToPqCh(250.0f);
    for (float bgNits : { 0.0f, 10.0f, 100.0f })
    {
        const float pqBg = fgdetail::linearNitsToPqCh(bgNits);
        fillUniformPatch(bb, { pq250, pq250, pq250 });
        fillUniformPatch(hl, { pqBg, pqBg, pqBg });
        const HudMatteResult r = evaluateLinearHudMattePixel(bb, hl, 1, 1, 0.03f, 250.0f, 1.0f, 0.75f);
        assert(!r.hasNonFinite);
        assert(r.alpha >= 0.99f);
        assert(approxEq(r.uiPremul.r, 1.0f, 0.02f));
        assert(approxEq(r.uiPremul.g, 1.0f, 0.02f));
        assert(approxEq(r.uiPremul.b, 1.0f, 0.02f));
    }

    // 2. Opaque 250-nit white HUD in FP16 linear scRGB (mode 2: 250 / 80 = 3.125).
    for (float bgNits : { 0.0f, 10.0f, 100.0f })
    {
        const float bgS = bgNits / 80.0f;
        fillUniformPatch(bb, { 3.125f, 3.125f, 3.125f });
        fillUniformPatch(hl, { bgS, bgS, bgS });
        const HudMatteResult r = evaluateLinearHudMattePixel(bb, hl, 2, 1, 0.03f, 250.0f, 1.0f, 0.75f);
        assert(!r.hasNonFinite);
        assert(r.alpha >= 0.99f);
        assert(approxEq(r.uiPremul.r, 1.0f, 0.01f));
    }

    // 3. Opaque dark HUD (e.g. minimap backing ~5 nits) over bright sky (600 nits scRGB).
    const float darkS = 5.0f / 80.0f;
    const float skyS = 600.0f / 80.0f;
    fillUniformPatch(bb, { darkS, darkS, darkS });
    fillUniformPatch(hl, { skyS, skyS, skyS });
    const HudMatteResult darkRes = evaluateLinearHudMattePixel(bb, hl, 2, 1, 0.03f, 250.0f, 1.0f, 0.75f);
    assert(!darkRes.hasNonFinite);
    assert(darkRes.alpha >= 0.95f);
    assert(darkRes.uiPremul.r < 0.05f); // dark UI preserved without sky bleed-through!

    // 4. SDR sRGB opaque white HUD -> alpha 1.0, premul 1.0.
    fillUniformPatch(bb, { 1.0f, 1.0f, 1.0f });
    fillUniformPatch(hl, { 0.3f, 0.3f, 0.3f });
    const HudMatteResult sdrRes = evaluateLinearHudMattePixel(bb, hl, 0, 1, 0.03f, 250.0f, 1.0f, 0.75f);
    assert(!sdrRes.hasNonFinite);
    assert(sdrRes.alpha >= 0.999f);
    assert(approxEq(sdrRes.uiPremul.r, 1.0f, 1e-3f));
}

void testSemiTransparentColorLineMatting()
{
    // 50% translucent colored HUD U = (0.9, 0.2, 0.1) in linear UI units (peak = 250 nits)
    // over a textured moving background alternating H1 = (0.1, 0.5, 0.2) and H2 = (0.6, 0.1, 0.7).
    const HudRgb U { 0.9f, 0.2f, 0.1f };
    const float trueAlpha = 0.5f;
    const HudRgb H1 { 0.1f, 0.5f, 0.2f };
    const HudRgb H2 { 0.6f, 0.1f, 0.7f };

    auto composeScrgb = [&](HudRgb h) -> HudRgb
    {
        const float peakScale = 250.0f / 80.0f;
        return {
            (trueAlpha * U.r + (1.0f - trueAlpha) * h.r) * peakScale,
            (trueAlpha * U.g + (1.0f - trueAlpha) * h.g) * peakScale,
            (trueAlpha * U.b + (1.0f - trueAlpha) * h.b) * peakScale,
        };
    };
    auto toScrgb = [](HudRgb h) -> HudRgb
    {
        const float peakScale = 250.0f / 80.0f;
        return { h.r * peakScale, h.g * peakScale, h.b * peakScale };
    };

    HudRgb bb[9] {};
    HudRgb hl[9] {};
    for (int i = 0; i < 9; ++i)
    {
        const HudRgb h = ((i % 2) == 0) ? H1 : H2;
        hl[i] = toScrgb(h);
        bb[i] = composeScrgb(h);
    }

    const HudMatteResult res = evaluateLinearHudMattePixel(bb, hl, 2, 1, 0.03f, 250.0f, 1.0f, 0.75f);
    assert(!res.hasNonFinite);
    assert(approxEq(res.alpha, trueAlpha, 0.02f));
    assert(approxEq(res.uiPremul.r, trueAlpha * U.r, 0.02f));
    assert(approxEq(res.uiPremul.g, trueAlpha * U.g, 0.02f));
    assert(approxEq(res.uiPremul.b, trueAlpha * U.b, 0.02f));

    // Verify compositing onto a completely different background H2 recovers ground truth with zero H1 ghost!
    const HudRgb warpedH2 = H2;
    const HudRgb comp = {
        res.uiPremul.r + (1.0f - res.alpha) * warpedH2.r,
        res.uiPremul.g + (1.0f - res.alpha) * warpedH2.g,
        res.uiPremul.b + (1.0f - res.alpha) * warpedH2.b,
    };
    const HudRgb expectedComp = {
        trueAlpha * U.r + (1.0f - trueAlpha) * warpedH2.r,
        trueAlpha * U.g + (1.0f - trueAlpha) * warpedH2.g,
        trueAlpha * U.b + (1.0f - trueAlpha) * warpedH2.b,
    };
    assert(approxEq(comp.r, expectedComp.r, 0.02f));
    assert(approxEq(comp.g, expectedComp.g, 0.02f));
    assert(approxEq(comp.b, expectedComp.b, 0.02f));

    // 2. Regression: 50% translucent HUD (U = 0.5) over varying 500-1200 nit HDR sun/sky highlights
    //    (H = 2.0..4.8 in 250-nit UI units) must NOT saturate alpha to 1.0 via raw |B - H| apart.
    const HudRgb uHalf { 0.5f, 0.5f, 0.5f };
    const HudRgb hSun1 { 2.0f, 1.8f, 1.6f }; // ~500 nits
    const HudRgb hSun2 { 4.8f, 4.4f, 4.0f }; // ~1200 nits
    HudRgb bbSun[9] {};
    HudRgb hlSun[9] {};
    for (int i = 0; i < 9; ++i)
    {
        const HudRgb h = ((i % 2) == 0) ? hSun2 : hSun1;
        hlSun[i] = toScrgb(h);
        const float peakScale = 250.0f / 80.0f;
        bbSun[i] = {
            (0.5f * uHalf.r + 0.5f * h.r) * peakScale,
            (0.5f * uHalf.g + 0.5f * h.g) * peakScale,
            (0.5f * uHalf.b + 0.5f * h.b) * peakScale,
        };
    }
    const HudMatteResult sunRes = evaluateLinearHudMattePixel(bbSun, hlSun, 2, 1, 0.03f, 250.0f, 1.0f, 0.75f);
    assert(!sunRes.hasNonFinite);
    assert(approxEq(sunRes.alpha, 0.5f, 0.02f));
    assert(approxEq(sunRes.uiPremul.r, 0.25f, 0.02f));
    assert(approxEq(sunRes.uiPremul.g, 0.25f, 0.02f));
    assert(approxEq(sunRes.uiPremul.b, 0.25f, 0.02f));
}

void testGrainRejectionClosureAndExtremeHdrSafety()
{
    HudRgb bb[9] {};
    HudRgb hl[9] {};

    // 1. Isolated 1-px grain/dither below 4*hi is killed to alpha == 0.0.
    fillUniformPatch(hl, { 0.40f, 0.40f, 0.40f });
    fillUniformPatch(bb, { 0.40f, 0.40f, 0.40f });
    bb[4] = { 0.42f, 0.42f, 0.42f };
    const HudMatteResult grain = evaluateLinearHudMattePixel(bb, hl, 0, 1, 0.03f, 250.0f, 1.0f, 0.75f);
    assert(!grain.hasNonFinite);
    assert(grain.alpha == 0.0f);

    // 2. Solid mid-gray interior surrounded by strong high-alpha border pixels closes cleanly.
    fillUniformPatch(hl, { 0.2f, 0.2f, 0.2f });
    fillUniformPatch(bb, { 1.0f, 1.0f, 1.0f });
    bb[4] = { 0.2f, 0.2f, 0.2f };
    const HudMatteResult closed = evaluateLinearHudMattePixel(bb, hl, 0, 1, 0.03f, 250.0f, 1.0f, 1.0f);
    assert(!closed.hasNonFinite);
    assert(closed.alpha >= 0.99f);

    // 3. Extreme HDR values (0, 10000 nits, negative scRGB, NaN/Inf) produce zero NaN/Inf.
    const float inf = std::numeric_limits<float>::infinity();
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    for (HudRgb extreme : {
             HudRgb { 0.0f, 0.0f, 0.0f },
             HudRgb { 125.0f, 125.0f, 125.0f }, // 10,000 nits scRGB
             HudRgb { -0.5f, 0.2f, 2.0f },      // negative out-of-gamut scRGB
             HudRgb { qnan, inf, -inf },        // corrupt input guard
         })
    {
        fillUniformPatch(bb, extreme);
        fillUniformPatch(hl, { 0.0f, 0.0f, 0.0f });
        const HudMatteResult r = evaluateLinearHudMattePixel(bb, hl, 2, 1, 0.03f, 250.0f, 1.0f, 0.75f);
        assert(!r.hasNonFinite);
        assert(r.alpha >= 0.0f && r.alpha <= 1.0f);
    }

    // 4. Roundtrip PQ & sRGB encode/decode sanity.
    const HudRgb origPq = { fgdetail::linearNitsToPqCh(120.0f), fgdetail::linearNitsToPqCh(250.0f),
                            fgdetail::linearNitsToPqCh(1000.0f) };
    const HudRgb decPq = decodeToLinearUiUnits(origPq, 1, 250.0f);
    const HudRgb encPq = encodeFromLinearUiUnits(decPq, 1, 250.0f);
    assert(approxEq(decPq.g, 1.0f, 1e-3f));
    assert(approxEq(encPq.r, origPq.r, 1e-3f));
    assert(approxEq(encPq.g, origPq.g, 1e-3f));
    assert(approxEq(encPq.b, origPq.b, 1e-3f));
}

} // namespace

int main()
{
    testDepthReprojectionAccuracyAndMerge();
    testDepthReprojectionNoMvSingleSilhouette();
    testHdrOpaqueWhiteAndDarkHud();
    testSemiTransparentColorLineMatting();
    testGrainRejectionClosureAndExtremeHdrSafety();
    std::printf("test_fg_depth_and_hud: ALL PASSED\n");
    return 0;
}
