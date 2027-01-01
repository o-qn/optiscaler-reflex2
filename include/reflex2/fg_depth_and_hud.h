#pragma once

#include "reflex2/math.h"
#include "reflex2/types.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace reflex2
{

struct HudRgb
{
    float r = 0.0f;
    float g = 0.0f;
    float b = 0.0f;
};

struct HudMatteResult
{
    HudRgb uiPremul {}; // premultiplied UI RGB (linear UI units or encoded per outputMode)
    float alpha = 0.0f;
    bool hasNonFinite = false;
};

namespace fgdetail
{

inline float sat(float x) { return std::clamp(x, 0.0f, 1.0f); }

inline float smooth(float edge0, float edge1, float x)
{
    if (edge1 <= edge0)
        return (x >= edge1) ? 1.0f : 0.0f;
    const float t = sat((x - edge0) / (edge1 - edge0));
    return t * t * (3.0f - 2.0f * t);
}

inline HudRgb sanitize(HudRgb c)
{
    return { std::isfinite(c.r) ? c.r : 0.0f, std::isfinite(c.g) ? c.g : 0.0f, std::isfinite(c.b) ? c.b : 0.0f };
}

inline float dotRgb(HudRgb a, HudRgb b) { return a.r * b.r + a.g * b.g + a.b * b.b; }

inline HudRgb subRgb(HudRgb a, HudRgb b) { return { a.r - b.r, a.g - b.g, a.b - b.b }; }

inline HudRgb absRgb(HudRgb a) { return { std::fabs(a.r), std::fabs(a.g), std::fabs(a.b) }; }

inline float maxRgb(HudRgb a) { return (std::max) (a.r, (std::max) (a.g, a.b)); }

inline Mat4 stripJitter(const Mat4& proj)
{
    Mat4 clean = proj;
    clean.m[8] = 0.0f;
    clean.m[9] = 0.0f;
    return clean;
}

inline void mat4ToD(const Mat4& m, double out[16])
{
    for (int i = 0; i < 16; ++i)
        out[i] = static_cast<double>(m.m[i]);
}

inline Mat4 dToMat4(const double d[16])
{
    Mat4 out {};
    for (int i = 0; i < 16; ++i)
        out.m[i] = static_cast<float>(d[i]);
    return out;
}

inline void mat4MulD(const double a[16], const double b[16], double out[16])
{
    double tmp[16] {};
    for (int r = 0; r < 4; ++r)
    {
        for (int c = 0; c < 4; ++c)
        {
            double sum = 0.0;
            for (int k = 0; k < 4; ++k)
                sum += a[r * 4 + k] * b[k * 4 + c];
            tmp[r * 4 + c] = sum;
        }
    }
    std::memcpy(out, tmp, sizeof(tmp));
}

inline bool mat4InverseD(const double m[16], double out[16])
{
    double aug[4][8] {};
    for (int r = 0; r < 4; ++r)
    {
        for (int c = 0; c < 4; ++c)
        {
            const double val = m[r * 4 + c];
            if (!std::isfinite(val))
                return false;
            aug[r][c] = val;
            aug[r][c + 4] = (r == c) ? 1.0 : 0.0;
        }
    }
    for (int col = 0; col < 4; ++col)
    {
        int pivot = col;
        double best = std::fabs(aug[col][col]);
        for (int r = col + 1; r < 4; ++r)
        {
            const double cand = std::fabs(aug[r][col]);
            if (cand > best)
            {
                best = cand;
                pivot = r;
            }
        }
        if (best < 1e-12)
            return false;
        if (pivot != col)
        {
            for (int c = 0; c < 8; ++c)
                std::swap(aug[col][c], aug[pivot][c]);
        }
        const double invP = 1.0 / aug[col][col];
        for (int c = 0; c < 8; ++c)
            aug[col][c] *= invP;
        for (int r = 0; r < 4; ++r)
        {
            if (r == col)
                continue;
            const double f = aug[r][col];
            if (f == 0.0)
                continue;
            for (int c = 0; c < 8; ++c)
                aug[r][c] -= f * aug[col][c];
        }
    }
    for (int r = 0; r < 4; ++r)
    {
        for (int c = 0; c < 4; ++c)
        {
            const double v = aug[r][c + 4];
            if (!std::isfinite(v))
                return false;
            out[r * 4 + c] = v;
        }
    }
    return true;
}

inline float srgbToLinearCh(float c)
{
    const float x = sat(c);
    return (x <= 0.04045f) ? (x / 12.92f) : std::pow((std::max) ((x + 0.055f) / 1.055f, 1e-12f), 2.4f);
}

inline float linearToSrgbCh(float c)
{
    const float x = sat(c);
    return (x <= 0.0031308f) ? (x * 12.92f) : (1.055f * std::pow((std::max) (x, 1e-12f), 1.0f / 2.4f) - 0.055f);
}

inline float pqToLinearNitsCh(float p)
{
    constexpr float m1 = 2610.0f / 16384.0f;
    constexpr float m2 = 2523.0f / 32.0f;
    constexpr float c1 = 3424.0f / 4096.0f;
    constexpr float c2 = 2413.0f / 128.0f;
    constexpr float c3 = 2392.0f / 128.0f;
    const float x = sat(p);
    const float xp = std::pow((std::max) (x, 1e-12f), 1.0f / m2);
    const float num = (std::max) (xp - c1, 0.0f);
    if (num < 1e-12f)
        return 0.0f;
    const float den = (std::max) (c2 - c3 * xp, 1e-6f);
    return 10000.0f * std::pow((std::max) (num / den, 1e-12f), 1.0f / m1);
}

inline float linearNitsToPqCh(float nits)
{
    constexpr float m1 = 2610.0f / 16384.0f;
    constexpr float m2 = 2523.0f / 32.0f;
    constexpr float c1 = 3424.0f / 4096.0f;
    constexpr float c2 = 2413.0f / 128.0f;
    constexpr float c3 = 2392.0f / 128.0f;
    const float y = sat((std::max) (nits, 0.0f) / 10000.0f);
    if (y < 1e-12f)
        return 0.0f;
    const float ym1 = std::pow((std::max) (y, 1e-12f), m1);
    return sat(std::pow((std::max) ((c1 + c2 * ym1) / (1.0f + c3 * ym1), 1e-12f), m2));
}

inline HudRgb perceptualForGap(HudRgb raw, int colorMode)
{
    const HudRgb c = sanitize(raw);
    if (colorMode >= 2)
    {
        auto enc = [](float v)
        {
            const float pq = linearNitsToPqCh(std::fabs(v) * 80.0f);
            return (v < 0.0f) ? -pq : pq;
        };
        return { enc(c.r), enc(c.g), enc(c.b) };
    }
    return { sat(c.r), sat(c.g), sat(c.b) };
}

inline float singlePixelTightBound(HudRgb bLin, HudRgb hLin)
{
    auto ch = [](float bc, float hc)
    {
        const float bp = (std::max) (bc, 0.0f);
        const float hp = (std::max) (hc, 0.0f);
        const float lit = (hp <= 1.0f - 1.0f / 255.0f) ? ((bp - hp) / (std::max) (1.0f - hp, 1.0f / 255.0f)) : 0.0f;
        const float dim = (hp - bp) / (std::max) (hp, 1.0f / 255.0f);
        return (std::max) (lit, dim);
    };
    return sat((std::max) (ch(bLin.r, hLin.r), (std::max) (ch(bLin.g, hLin.g), ch(bLin.b, hLin.b))));
}

inline float singlePixelFlatBound(HudRgb bLin, HudRgb hLin)
{
    auto ch = [](float bc, float hc)
    {
        const float bp = (std::max) (bc, 0.0f);
        const float hp = (std::max) (hc, 0.0f);
        const float lit = (bp - hp) / (std::max) (1.0f - hp, 1.0f / 255.0f);
        const float dim = (hp - bp) / (std::max) (hp, 1.0f / 255.0f);
        const float apart = std::fabs(bc - hc);
        return (std::max) ((std::max) (lit, dim), apart);
    };
    return sat((std::max) (ch(bLin.r, hLin.r), (std::max) (ch(bLin.g, hLin.g), ch(bLin.b, hLin.b))));
}

inline float closerDepth(float a, float b, bool depthInverted)
{
    return depthInverted ? (std::max) (a, b) : (std::min) (a, b);
}

} // namespace fgdetail

// Builds FP64-inverted camera-centered matrices for shaders/depth_reproject_cs.hlsl
// (TAA projection jitter stripped; LH and RH safe).
inline bool buildDepthReprojectMatrices(const CameraConstants& phaseCam, const CameraConstants& curCam,
                                        const CameraConstants* prevCam, Mat4& outPhaseToCur, Mat4& outPhaseToPrev)
{
    outPhaseToCur = math::mat4Identity();
    outPhaseToPrev = math::mat4Identity();
    if (!phaseCam.valid || !curCam.valid)
        return false;

    const Vec3 zeroPos { 0.0f, 0.0f, 0.0f };
    const Mat4 phProj = fgdetail::stripJitter(phaseCam.viewToClip);
    const Mat4 curProj = fgdetail::stripJitter(curCam.viewToClip);
    const Mat4 phW2V = math::buildWorldToView(zeroPos, phaseCam.right, phaseCam.up, phaseCam.fwd,
                                              math::isRightHandedViewToClip(phProj));
    const Mat4 curW2V =
        math::buildWorldToView(zeroPos, curCam.right, curCam.up, curCam.fwd, math::isRightHandedViewToClip(curProj));

    double phW2VD[16] {}, phProjD[16] {}, vpPhD[16] {}, invVpPhD[16] {};
    double curW2VD[16] {}, curProjD[16] {}, vpCurD[16] {}, toCurD[16] {};
    fgdetail::mat4ToD(phW2V, phW2VD);
    fgdetail::mat4ToD(phProj, phProjD);
    fgdetail::mat4ToD(curW2V, curW2VD);
    fgdetail::mat4ToD(curProj, curProjD);
    fgdetail::mat4MulD(phW2VD, phProjD, vpPhD);
    fgdetail::mat4MulD(curW2VD, curProjD, vpCurD);
    if (!fgdetail::mat4InverseD(vpPhD, invVpPhD))
        return false;

    fgdetail::mat4MulD(invVpPhD, vpCurD, toCurD);
    outPhaseToCur = fgdetail::dToMat4(toCurD);

    if (prevCam && prevCam->valid)
    {
        const Mat4 prevProj = fgdetail::stripJitter(prevCam->viewToClip);
        const Mat4 prevW2V = math::buildWorldToView(zeroPos, prevCam->right, prevCam->up, prevCam->fwd,
                                                    math::isRightHandedViewToClip(prevProj));
        double prevW2VD[16] {}, prevProjD[16] {}, vpPrevD[16] {}, toPrevD[16] {};
        fgdetail::mat4ToD(prevW2V, prevW2VD);
        fgdetail::mat4ToD(prevProj, prevProjD);
        fgdetail::mat4MulD(prevW2VD, prevProjD, vpPrevD);
        fgdetail::mat4MulD(invVpPhD, vpPrevD, toPrevD);
        outPhaseToPrev = fgdetail::dToMat4(toPrevD);
    }
    return true;
}

// Reprojects a pixel in phaseCam screen space via PhaseToCurClip / PhaseToPrevClip and returns the
// closest-depth merge when hasMv is true (with 3x3 silhouette guard on curDepth). When hasMv is false,
// reprojects single-source curDepth without dilation or prevDepth merging to prevent double silhouettes
// on moving foreground objects (handles both reversed-Z and standard-Z cleanly).
inline float reprojectDepthSample(uint32_t px, uint32_t py, uint32_t width, uint32_t height, const float* curDepth,
                                  uint32_t curW, uint32_t curH, const float* prevDepth, uint32_t prevW, uint32_t prevH,
                                  const Mat4& phaseToCur, const Mat4& phaseToPrev, bool depthInverted, float farZ,
                                  bool hasMv = true)
{
    if (!curDepth || width == 0u || height == 0u || curW == 0u || curH == 0u)
        return farZ;

    const float u = (static_cast<float>(px) + 0.5f) / static_cast<float>(width);
    const float v = (static_cast<float>(py) + 0.5f) / static_cast<float>(height);
    const float ndc[4] = { u * 2.0f - 1.0f, 1.0f - v * 2.0f, farZ, 1.0f };

    float outDepth = farZ;
    bool hasAny = false;

    const auto sampleWithGuard = [&](const float* buf, uint32_t bw, uint32_t bh, const Mat4& mat, bool guard)
    {
        float clip[4] {};
        math::mat4TransformRowVec4(ndc, mat, clip);
        if (clip[3] <= 1e-6f || !std::isfinite(clip[0]) || !std::isfinite(clip[1]))
            return;
        const float su = (clip[0] / clip[3]) * 0.5f + 0.5f;
        const float sv = (clip[1] / clip[3]) * -0.5f + 0.5f;
        if (su < 0.0f || su > 1.0f || sv < 0.0f || sv > 1.0f)
            return;
        const int maxX = static_cast<int>(bw) - 1;
        const int maxY = static_cast<int>(bh) - 1;
        const int cx = std::clamp(static_cast<int>(std::floor(su * static_cast<float>(bw))), 0, maxX);
        const int cy = std::clamp(static_cast<int>(std::floor(sv * static_cast<float>(bh))), 0, maxY);
        const float rawC = buf[static_cast<size_t>(cy) * bw + static_cast<size_t>(cx)];
        float d = std::isfinite(rawC) ? rawC : farZ;
        if (guard)
        {
            float best = d;
            for (int oy = -1; oy <= 1; ++oy)
            {
                for (int ox = -1; ox <= 1; ++ox)
                {
                    if (ox == 0 && oy == 0)
                        continue;
                    const int nx = std::clamp(cx + ox, 0, maxX);
                    const int ny = std::clamp(cy + oy, 0, maxY);
                    const float dn = buf[static_cast<size_t>(ny) * bw + static_cast<size_t>(nx)];
                    if (std::isfinite(dn))
                        best = fgdetail::closerDepth(best, dn, depthInverted);
                }
            }
            const float gap = depthInverted ? (best - d) : (d - best);
            if (gap > 0.02f)
                d = best;
        }
        outDepth = hasAny ? fgdetail::closerDepth(outDepth, d, depthInverted) : d;
        hasAny = true;
    };

    sampleWithGuard(curDepth, curW, curH, phaseToCur, hasMv);
    if (hasMv && prevDepth && prevW > 0u && prevH > 0u)
        sampleWithGuard(prevDepth, prevW, prevH, phaseToPrev, false);

    return std::isfinite(outDepth) ? outDepth : farZ;
}

// Measures screen-space pixel error between a world point in phaseCam and its depth source sample
// (unreprojected curCam vs reprojected via phaseToCur).
inline float evaluateDepthReprojectErrorPx(const CameraConstants& phaseCam, const CameraConstants& curCam,
                                           uint32_t width, uint32_t height, float farZ, bool applyReproject)
{
    const float clipCenter[4] = { 0.0f, 0.0f, farZ, 1.0f };
    Mat4 phaseToCur {}, unused {};
    if (!buildDepthReprojectMatrices(phaseCam, curCam, nullptr, phaseToCur, unused))
        return 0.0f;

    float curClip[4] {};
    math::mat4TransformRowVec4(clipCenter, phaseToCur, curClip);
    if (curClip[3] <= 1e-6f)
        return 0.0f;
    const float trueCurX = ((curClip[0] / curClip[3]) * 0.5f + 0.5f) * static_cast<float>(width);
    const float trueCurY = ((curClip[1] / curClip[3]) * -0.5f + 0.5f) * static_cast<float>(height);

    const float sampledX = applyReproject ? (std::floor(trueCurX) + 0.5f) : (0.5f * static_cast<float>(width));
    const float sampledY = applyReproject ? (std::floor(trueCurY) + 0.5f) : (0.5f * static_cast<float>(height));
    return std::hypot(trueCurX - sampledX, trueCurY - sampledY);
}

// Matches shaders/hud_matte_linear_cs.hlsl color-space decoding into linear UI-peak units.
// colorMode: 0 = SDR sRGB, 1 = HDR10 PQ, 2 = FP16 linear scRGB.
inline HudRgb decodeToLinearUiUnits(HudRgb raw, int colorMode, float uiPeakNits = 250.0f)
{
    const float peak = (uiPeakNits > 1.0f) ? uiPeakNits : 250.0f;
    const HudRgb c = fgdetail::sanitize(raw);
    if (colorMode >= 2)
        return { c.r * (80.0f / peak), c.g * (80.0f / peak), c.b * (80.0f / peak) };
    if (colorMode == 1)
    {
        return { fgdetail::pqToLinearNitsCh(c.r) / peak, fgdetail::pqToLinearNitsCh(c.g) / peak,
                 fgdetail::pqToLinearNitsCh(c.b) / peak };
    }
    return { fgdetail::srgbToLinearCh(c.r), fgdetail::srgbToLinearCh(c.g), fgdetail::srgbToLinearCh(c.b) };
}

inline HudRgb encodeFromLinearUiUnits(HudRgb linUi, int colorMode, float uiPeakNits = 250.0f)
{
    const float peak = (uiPeakNits > 1.0f) ? uiPeakNits : 250.0f;
    const HudRgb c = fgdetail::sanitize(linUi);
    if (colorMode >= 2)
        return { c.r * (peak / 80.0f), c.g * (peak / 80.0f), c.b * (peak / 80.0f) };
    if (colorMode == 1)
    {
        return { fgdetail::linearNitsToPqCh(c.r * peak), fgdetail::linearNitsToPqCh(c.g * peak),
                 fgdetail::linearNitsToPqCh(c.b * peak) };
    }
    return { fgdetail::linearToSrgbCh(c.r), fgdetail::linearToSrgbCh(c.g), fgdetail::linearToSrgbCh(c.b) };
}

// CPU reference matching shaders/hud_matte_linear_cs.hlsl over a 3x3 pixel patch (center = index 4).
// outputMode: 0 = premul-encoded, 1 = premul-linear UI units, 2 = alpha-only backcompat.
inline HudMatteResult evaluateLinearHudMattePixel(const HudRgb bb3x3[9], const HudRgb hl3x3[9], int colorMode,
                                                  int outputMode = 1, float diffThreshold = 0.03f,
                                                  float uiPeakNits = 250.0f, float grainSuppress = 1.0f,
                                                  float closureStrength = 0.75f)
{
    HudMatteResult res {};
    if (!bb3x3 || !hl3x3)
        return res;

    const float peak = (uiPeakNits > 1.0f) ? uiPeakNits : 250.0f;
    const bool isPq = (colorMode >= 1);
    const float baseLo = isPq ? (2.0f / 1023.0f) : (1.5f / 255.0f);
    const float baseHi = isPq ? (8.0f / 1023.0f) : (4.0f / 255.0f);
    const float scale = (diffThreshold > 0.0f) ? std::clamp(diffThreshold / 0.03f, 0.1f, 10.0f) : 1.0f;
    const float lo = baseLo * scale;
    const float hi = baseHi * scale;

    const HudRgb bCenter = decodeToLinearUiUnits(bb3x3[4], colorMode, peak);
    const HudRgb hCenter = decodeToLinearUiUnits(hl3x3[4], colorMode, peak);
    const float gapCenter = fgdetail::maxRgb(fgdetail::absRgb(fgdetail::subRgb(
        fgdetail::perceptualForGap(bb3x3[4], colorMode), fgdetail::perceptualForGap(hl3x3[4], colorMode))));

    const float tightBound = fgdetail::singlePixelTightBound(bCenter, hCenter);
    const float flatBound = fgdetail::singlePixelFlatBound(bCenter, hCenter);
    const float gateCenter = fgdetail::smooth(lo, hi, gapCenter);

    float sumBH = 0.0f;
    float sumHH = 0.0f;
    float sumBB = 0.0f;
    int activeNeighbors = 0;
    int strongNeighbors = 0;

    for (int i = 0; i < 9; ++i)
    {
        if (i == 4)
            continue;
        const HudRgb bn = decodeToLinearUiUnits(bb3x3[i], colorMode, peak);
        const HudRgb hn = decodeToLinearUiUnits(hl3x3[i], colorMode, peak);
        const float gapN = fgdetail::maxRgb(fgdetail::absRgb(fgdetail::subRgb(
            fgdetail::perceptualForGap(bb3x3[i], colorMode), fgdetail::perceptualForGap(hl3x3[i], colorMode))));
        if (gapN > lo)
        {
            ++activeNeighbors;
            const float an = fgdetail::singlePixelFlatBound(bn, hn) * fgdetail::smooth(lo, hi, gapN);
            if (an >= 0.70f)
                ++strongNeighbors;
        }
        const HudRgb dB = fgdetail::subRgb(bn, bCenter);
        const HudRgb dH = fgdetail::subRgb(hn, hCenter);
        sumBH += fgdetail::dotRgb(dB, dH);
        sumHH += fgdetail::dotRgb(dH, dH);
        sumBB += fgdetail::dotRgb(dB, dB);
    }

    float alpha = flatBound * gateCenter;
    if (sumHH > 0.002f && gapCenter > lo)
    {
        const float oneMinusA = std::clamp(sumBH / sumHH, 0.0f, 1.0f);
        const float residualSq = (std::max) (sumBB - 2.0f * oneMinusA * sumBH + oneMinusA * oneMinusA * sumHH, 0.0f);
        const float fitQuality = 1.0f - fgdetail::sat(residualSq / (std::max) (sumHH * 0.25f, 1e-4f));
        const float aLine = 1.0f - oneMinusA;
        if (fitQuality > 0.5f)
            alpha = alpha + ((std::max) (aLine, tightBound) * gateCenter - alpha) * fitQuality;
    }

    if (grainSuppress > 0.01f && activeNeighbors == 0 && gapCenter < hi * 4.0f)
        alpha *= (1.0f - fgdetail::sat(grainSuppress));

    if (closureStrength > 0.01f && alpha < 0.5f && strongNeighbors >= 5)
        alpha += (1.0f - alpha) * fgdetail::sat(closureStrength);

    alpha = fgdetail::sat(alpha);
    res.alpha = alpha;

    if (outputMode >= 2)
    {
        res.uiPremul = { 0.0f, 0.0f, 0.0f };
        return res;
    }

    HudRgb uiPremul = {
        bCenter.r - (1.0f - alpha) * hCenter.r,
        bCenter.g - (1.0f - alpha) * hCenter.g,
        bCenter.b - (1.0f - alpha) * hCenter.b,
    };
    if (colorMode < 2)
    {
        uiPremul.r = (std::max) (uiPremul.r, 0.0f);
        uiPremul.g = (std::max) (uiPremul.g, 0.0f);
        uiPremul.b = (std::max) (uiPremul.b, 0.0f);
    }
    uiPremul = fgdetail::sanitize(uiPremul);
    res.uiPremul = (outputMode == 1) ? uiPremul : encodeFromLinearUiUnits(uiPremul, colorMode, peak);
    res.hasNonFinite = !std::isfinite(res.alpha) || !std::isfinite(res.uiPremul.r) || !std::isfinite(res.uiPremul.g) ||
                       !std::isfinite(res.uiPremul.b);
    return res;
}

} // namespace reflex2
