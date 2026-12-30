#include "reflex2/math.h"
#include "reflex2/temporal_hud.h"

#ifdef NDEBUG
#undef NDEBUG
#endif
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>

namespace
{

using namespace reflex2;

struct Float3
{
    float r = 0.0f;
    float g = 0.0f;
    float b = 0.0f;
};

float saturate(float x) { return std::clamp(x, 0.0f, 1.0f); }

float smoothstep(float edge0, float edge1, float x)
{
    const float t = saturate((x - edge0) / (edge1 - edge0));
    return t * t * (3.0f - 2.0f * t);
}

float linearScrgbToPqChannel(float c)
{
    constexpr float m1 = 2610.0f / 16384.0f;
    constexpr float m2 = 2523.0f / 32.0f;
    constexpr float c1 = 3424.0f / 4096.0f;
    constexpr float c2 = 2413.0f / 128.0f;
    constexpr float c3 = 2392.0f / 128.0f;
    const float y = saturate(std::fabs(c) * (80.0f / 10000.0f));
    if (y < 1e-12f)
        return 0.0f;
    const float ym1 = std::pow(std::max(y, 1e-12f), m1);
    const float pq = saturate(std::pow(std::max((c1 + c2 * ym1) / (1.0f + c3 * ym1), 1e-12f), m2));
    return (c < 0.0f) ? -pq : pq;
}

Float3 normalizeHudColor(Float3 c, float colorMode)
{
    if (colorMode > 1.5f)
        return { linearScrgbToPqChannel(c.r), linearScrgbToPqChannel(c.g), linearScrgbToPqChannel(c.b) };
    return { saturate(c.r), saturate(c.g), saturate(c.b) };
}

// CPU reference matching shaders/hud_diff_cs.hlsl.
float evalHudDiffAlpha(Float3 backbuffer, Float3 hudless, float colorMode, float diffThreshold = 0.03f)
{
    const Float3 b = normalizeHudColor(backbuffer, colorMode);
    const Float3 h = normalizeHudColor(hudless, colorMode);
    const bool isPq = (colorMode > 0.5f);
    constexpr float kHdrUiPeakPq = 0.6020f;

    auto channelAlpha = [&](float bc, float hc)
    {
        const float apart = std::fabs(bc - hc);
        const float bClamped = saturate(bc);
        const float hClamped = saturate(hc);
        const float litCeiling =
            isPq ? (kHdrUiPeakPq + (1.0f - kHdrUiPeakPq) * smoothstep(kHdrUiPeakPq * 0.75f, 1.0f, hClamped)) : 1.0f;
        const float lit = (bClamped - hClamped) / std::max(litCeiling - hClamped, 1.0f / 255.0f);
        const float dimmed = (hClamped - bClamped) / std::max(hClamped, 1.0f / 255.0f);
        return std::max(std::max(lit, dimmed), apart);
    };

    const float eaR = channelAlpha(b.r, h.r);
    const float eaG = channelAlpha(b.g, h.g);
    const float eaB = channelAlpha(b.b, h.b);
    const float gap = std::max(std::fabs(b.r - h.r), std::max(std::fabs(b.g - h.g), std::fabs(b.b - h.b)));

    const float baseLo = isPq ? (2.0f / 1023.0f) : (1.5f / 255.0f);
    const float baseHi = isPq ? (8.0f / 1023.0f) : (4.0f / 255.0f);
    const float scale = (diffThreshold > 0.0f) ? std::clamp(diffThreshold / 0.03f, 0.1f, 10.0f) : 1.0f;
    return saturate(std::max(eaR, std::max(eaG, eaB))) * smoothstep(baseLo * scale, baseHi * scale, gap);
}

// CPU reference matching shaders/edge_blur_cs.hlsl perceptualLuma().
float evalEdgeBlurPerceptualLuma(Float3 rgb)
{
    const float y = std::max(0.0f, rgb.r * 0.2126f + rgb.g * 0.7152f + rgb.b * 0.0722f);
    return (y <= 1.0f) ? y : (1.0f + 0.25f * std::log2(y));
}

// CPU reference matching shaders/character_mask_cs.hlsl horizontal/vertical probe stride.
int evalCharMaskDx(uint32_t depthH) { return std::clamp(static_cast<int>(static_cast<float>(depthH) * 0.05f), 2, 160); }
int evalCharMaskDy(uint32_t depthH)
{
    return std::clamp(static_cast<int>(static_cast<float>(depthH) * 0.045f), 2, 144);
}

void testHdrHudOpacityFix()
{
    // 1. FP16 linear scRGB (ColorMode = 2): 250-nit opaque white HUD (250 / 80 = 3.125)
    //    over pure black (0 nits), dark 10-nit scene (0.125), and 50-nit midtone (0.625)
    //    must reach a >= 0.99 (previously capped at ~0.43-0.60).
    const Float3 hud250Scrgb { 3.125f, 3.125f, 3.125f };
    const Float3 hud300Scrgb { 3.75f, 3.75f, 3.75f };
    assert(evalHudDiffAlpha(hud250Scrgb, { 0.0f, 0.0f, 0.0f }, 2.0f) >= 0.995f);
    assert(evalHudDiffAlpha(hud250Scrgb, { 0.125f, 0.125f, 0.125f }, 2.0f) >= 0.995f);
    assert(evalHudDiffAlpha(hud250Scrgb, { 0.625f, 0.625f, 0.625f }, 2.0f) >= 0.995f);
    assert(evalHudDiffAlpha(hud300Scrgb, { 1.25f, 1.25f, 1.25f }, 2.0f) >= 0.995f);

    // 2. HDR10 PQ (ColorMode = 1): 250-nit PQ (~0.6020) over 10-nit PQ (~0.300) reaches 1.0.
    const float pq250 = linearScrgbToPqChannel(3.125f);
    const float pq10 = linearScrgbToPqChannel(0.125f);
    assert(std::fabs(pq250 - 0.6020f) < 0.002f);
    assert(evalHudDiffAlpha({ pq250, pq250, pq250 }, { pq10, pq10, pq10 }, 1.0f) >= 0.995f);

    // 3. Semi-transparent 25% 250-nit HUD over 10-nit scene produces smooth intermediate alpha (not hard 1.0).
    const float semiLinear = 0.25f * 3.125f + 0.75f * 0.125f;
    const float aSemi = evalHudDiffAlpha({ semiLinear, semiLinear, semiLinear }, { 0.125f, 0.125f, 0.125f }, 2.0f);
    assert(aSemi > 0.30f && aSemi < 0.85f);

    // 4. Tiny bloom diff (+0.02 PQ) in a bright 600-nit sky (PQ ~= 0.70) must NOT explode to 1.0.
    const float aBloom = evalHudDiffAlpha({ 0.72f, 0.72f, 0.72f }, { 0.70f, 0.70f, 0.70f }, 1.0f);
    assert(aBloom < 0.40f);

    // 5. SDR (ColorMode = 0) behavior remains exact: opaque white -> 1.0, identical -> 0.0.
    assert(evalHudDiffAlpha({ 1.0f, 1.0f, 1.0f }, { 0.2f, 0.2f, 0.2f }, 0.0f) >= 0.999f);
    assert(evalHudDiffAlpha({ 0.4f, 0.4f, 0.4f }, { 0.4f, 0.4f, 0.4f }, 0.0f) == 0.0f);
}

void testMirrorPadLayoutNoDepthColumnSkipping()
{
    struct Case
    {
        uint32_t outW;
        uint32_t outH;
        uint32_t padPx;
        uint32_t depthW;
        uint32_t depthH;
    };
    const std::array<Case, 8> cases = { {
        { 3840u, 2160u, 8u, 1920u, 1080u },  // 4K DLSS Performance
        { 3840u, 2160u, 8u, 1280u, 720u },   // 4K DLSS Ultra Performance
        { 3840u, 2160u, 8u, 1600u, 900u },   // 4K custom DRS (previously rounded down!)
        { 2560u, 1440u, 8u, 1707u, 960u },   // 1440p DLSS Quality (previously rounded down!)
        { 2560u, 1440u, 24u, 1707u, 960u },  // 1440p DLSS Quality 24px pad
        { 2560u, 1440u, 64u, 1485u, 835u },  // 1440p DLSS Balanced
        { 1920u, 1080u, 16u, 1280u, 720u },  // 1080p DLSS Quality
        { 3840u, 2160u, 128u, 2560u, 1440u } // 4K DLSS Quality max pad
    } };

    for (const Case& c : cases)
    {
        const math::MirrorPadLayout l = math::computeMirrorPadLayout(c.outW, c.outH, c.padPx, c.depthW, c.depthH);
        assert(l.paddedW == c.outW + 2u * c.padPx);
        assert(l.paddedH == c.outH + 2u * c.padPx);
        // Interior depth texel step per padded depth texel must never exceed 1.0 (zero skipped columns/rows).
        const double stepX =
            static_cast<double>(l.scaleX) * static_cast<double>(c.depthW) / static_cast<double>(l.paddedDepthW);
        const double stepY =
            static_cast<double>(l.scaleY) * static_cast<double>(c.depthH) / static_cast<double>(l.paddedDepthH);
        assert(stepX <= 1.0 + 1e-6);
        assert(stepY <= 1.0 + 1e-6);

        // Verify every source depth column [0..depthW-1] is hit at least once by mirror_pad_r_cs mapping.
        uint32_t prevSrc = 0u;
        bool sawZero = false;
        bool sawMax = false;
        for (uint32_t x = 0u; x < l.paddedDepthW; ++x)
        {
            const float uPad = (static_cast<float>(x) + 0.5f) / static_cast<float>(l.paddedDepthW);
            const float u = (uPad - 0.5f) * l.scaleX + 0.5f;
            if (u >= 0.0f && u < 1.0f)
            {
                const uint32_t src =
                    std::min(c.depthW - 1u, static_cast<uint32_t>(std::floor(u * static_cast<float>(c.depthW))));
                if (src == 0u)
                    sawZero = true;
                if (src == c.depthW - 1u)
                    sawMax = true;
                if (sawZero)
                    assert(src <= prevSrc + 1u); // Never skips a column!
                prevSrc = src;
            }
        }
        assert(sawZero && sawMax);
    }
}

void testCharacterMask4kProbeReach()
{
    // Verify 4*dx reaches 20% of screen height consistently from 1080p through 4K (2160p) and 5K (2880p).
    for (uint32_t depthH : { 720u, 1080u, 1440u, 2160u, 2880u })
    {
        const int dx = evalCharMaskDx(depthH);
        const int dy = evalCharMaskDy(depthH);
        const float horizReachFrac = static_cast<float>(4 * dx) / static_cast<float>(depthH);
        const float vertReachFrac = static_cast<float>(3 * dy) / static_cast<float>(depthH);
        assert(horizReachFrac >= 0.195f && horizReachFrac <= 0.205f);
        assert(vertReachFrac >= 0.130f && vertReachFrac <= 0.140f);
    }
}

void testEdgeBlurLumaAndCrossFade()
{
    // 1. SDR/PQ range [0, 1] preserves linear identity (no y/(1+y) contrast halving).
    assert(std::fabs(evalEdgeBlurPerceptualLuma({ 0.25f, 0.25f, 0.25f }) - 0.25f) < 1e-5f);
    assert(std::fabs(evalEdgeBlurPerceptualLuma({ 0.75f, 0.75f, 0.75f }) - 0.75f) < 1e-5f);
    assert(std::fabs(evalEdgeBlurPerceptualLuma({ 1.0f, 1.0f, 1.0f }) - 1.0f) < 1e-5f);

    // 2. FP16 linear scRGB highlights (>1.0) increase strictly logarithmically without saturating.
    const float l80 = evalEdgeBlurPerceptualLuma({ 1.0f, 1.0f, 1.0f });
    const float l320 = evalEdgeBlurPerceptualLuma({ 4.0f, 4.0f, 4.0f });
    const float l1280 = evalEdgeBlurPerceptualLuma({ 16.0f, 16.0f, 16.0f });
    const float l5120 = evalEdgeBlurPerceptualLuma({ 64.0f, 64.0f, 64.0f });
    assert(std::fabs((l320 - l80) - 0.5f) < 1e-4f);
    assert(std::fabs((l1280 - l320) - 0.5f) < 1e-4f);
    assert(std::fabs((l5120 - l1280) - 0.5f) < 1e-4f);

    // 3. Border cross-fade ramp smoothly transitions [0..5 px] without hard seam discontinuity.
    assert(smoothstep(0.0f, 5.0f, 0.0f) == 0.0f);
    assert(smoothstep(0.0f, 5.0f, 0.5f) < 0.05f);
    assert(smoothstep(0.0f, 5.0f, 2.5f) == 0.5f);
    assert(smoothstep(0.0f, 5.0f, 5.0f) == 1.0f);
}

void testTemporalHudSemiTransparentHold()
{
    // Verify softened temporal HUD semi-transparent branch does not wipe confidence
    // when a 50% translucent overlay sits over scrolling high-contrast world textures.
    float stillTol = 0.0f;
    float bgMoveMin = 0.0f;
    temporalHudThresholdsForColorMode(0u, stillTol, bgMoveMin);

    const float bgChange = 0.20f;
    const float stillErr = 0.06f;  // (1 - 0.7) * 0.20: previously > 1.8*0.02 = 0.036 -> wiped!
    const float reprojErr = 0.14f; // differs from world motion because of overlay
    const bool tracksWorld = (reprojErr < stillErr * 0.85f && reprojErr < stillTol * 1.6f);
    const bool largeUnexplainedShift = (stillErr > std::max(stillTol * 2.5f, bgChange * 0.72f));
    assert(!tracksWorld);
    assert(!largeUnexplainedShift);
    const bool promotesSemi =
        (bgChange >= bgMoveMin * 1.4f && stillErr <= std::min(bgChange * 0.58f, stillTol * 4.0f) &&
         reprojErr >= stillErr * 1.65f + stillTol);
    assert(promotesSemi);
}

void testMvProbe3x3MedoidRejectsOutliers()
{
    // 7 background pixels with MV ~(10, -2) plus 2 outlier pixels (foliage/reticle at (0, 0) and (80, 40)).
    struct Sample
    {
        float x;
        float y;
        float depth;
    };
    const std::array<Sample, 9> patch = { {
        { 10.1f, -2.0f, 0.02f },
        { 9.9f, -2.1f, 0.02f },
        { 0.0f, 0.0f, 0.90f }, // crosshair outlier
        { 10.0f, -1.9f, 0.02f },
        { 80.0f, 40.0f, 0.50f }, // particle outlier
        { 10.2f, -2.0f, 0.02f },
        { 9.8f, -2.0f, 0.02f },
        { 10.0f, -2.0f, 0.02f },
        { 10.1f, -2.1f, 0.02f },
    } };

    size_t bestIdx = 0u;
    float bestScore = 1e30f;
    for (size_t i = 0; i < patch.size(); ++i)
    {
        float score = 0.0f;
        for (size_t j = 0; j < patch.size(); ++j)
            score += std::fabs(patch[i].x - patch[j].x) + std::fabs(patch[i].y - patch[j].y);
        if (score < bestScore)
        {
            bestScore = score;
            bestIdx = i;
        }
    }
    assert(std::fabs(patch[bestIdx].x - 10.0f) <= 0.2f);
    assert(std::fabs(patch[bestIdx].y + 2.0f) <= 0.2f);
    assert(std::fabs(patch[bestIdx].depth - 0.02f) <= 1e-4f);
}

} // namespace

int main()
{
    testHdrHudOpacityFix();
    testMirrorPadLayoutNoDepthColumnSkipping();
    testCharacterMask4kProbeReach();
    testEdgeBlurLumaAndCrossFade();
    testTemporalHudSemiTransparentHold();
    testMvProbe3x3MedoidRejectsOutliers();
    std::printf("test_shader_math: ALL PASSED\n");
    return 0;
}
