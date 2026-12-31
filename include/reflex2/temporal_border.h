#pragma once

#include "reflex2/math.h"
#include "reflex2/types.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace reflex2
{

namespace detail
{

inline float tbSaturate(float x) { return std::clamp(x, 0.0f, 1.0f); }

inline float tbSmoothstep(float edge0, float edge1, float x)
{
    if (edge1 <= edge0)
        return (x >= edge1) ? 1.0f : 0.0f;
    const float t = tbSaturate((x - edge0) / (edge1 - edge0));
    return t * t * (3.0f - 2.0f * t);
}

inline Mat4 tbStripJitter(const Mat4& proj)
{
    Mat4 clean = proj;
    clean.m[8] = 0.0f;
    clean.m[9] = 0.0f;
    return clean;
}

inline bool tbMat4InverseD(const double m[16], double out[16])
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
        int pivotRow = col;
        double maxAbs = std::fabs(aug[col][col]);
        for (int r = col + 1; r < 4; ++r)
        {
            const double cand = std::fabs(aug[r][col]);
            if (cand > maxAbs)
            {
                maxAbs = cand;
                pivotRow = r;
            }
        }
        if (maxAbs < 1e-12)
            return false;
        if (pivotRow != col)
        {
            for (int c = 0; c < 8; ++c)
                std::swap(aug[col][c], aug[pivotRow][c]);
        }
        const double invPivot = 1.0 / aug[col][col];
        for (int c = 0; c < 8; ++c)
            aug[col][c] *= invPivot;
        for (int r = 0; r < 4; ++r)
        {
            if (r == col)
                continue;
            const double factor = aug[r][col];
            if (factor == 0.0)
                continue;
            for (int c = 0; c < 8; ++c)
                aug[r][c] -= factor * aug[col][c];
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

inline void tbMat4MulD(const double a[16], const double b[16], double out[16])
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

inline void tbMat4ToD(const Mat4& m, double out[16])
{
    for (int i = 0; i < 16; ++i)
        out[i] = static_cast<double>(m.m[i]);
}

inline Mat4 tbDToMat4(const double d[16])
{
    Mat4 out {};
    for (int i = 0; i < 16; ++i)
        out.m[i] = static_cast<float>(d[i]);
    return out;
}

inline float tbLinearDist(float d, float effM10, float projM14)
{
    return std::fabs(projM14 / (std::max) (std::fabs(d - effM10), 1e-6f));
}

inline bool tbIsHeldDepth(float d, float nearestDepth, bool inverted)
{
    return inverted ? (d > nearestDepth) : (d < nearestDepth);
}

} // namespace detail

struct DepthPyramidTexel
{
    float minDepth = 0.0f;
    float maxDepth = 0.0f;
};

struct TemporalBorderStats
{
    uint32_t totalPixels = 0u;
    uint32_t uncoveredPixels = 0u;
    uint32_t recoveredFromPrevPixels = 0u;
    uint32_t fallbackInpaintPixels = 0u;
    float maxSeamBlend = 0.0f;
    bool hasNonFinite = false;
};

// Matches shaders/temporal_border_cs.hlsl and shaders/edge_blur_cs.hlsl perceptualLuma().
inline float evaluateTemporalBorderPerceptualLuma(float r, float g, float b)
{
    const float y = (std::max) (0.0f, r * 0.2126f + g * 0.7152f + b * 0.0722f);
    return (y <= 1.0f) ? y : (1.0f + 0.25f * std::log2(y));
}

// Builds camera-centered FP64-inverted matrices for shaders/temporal_border_cs.hlsl:
//   outToDrawn:     target clip -> source rendered clip
//   outFromDrawn:   source rendered clip -> target clip
//   outToPrevDrawn: target clip -> previous rendered clip (identity when prevCam is null/invalid)
inline bool buildTemporalBorderMatrices(const CameraConstants& sourceCam, const CameraConstants* prevCam,
                                        const CameraConstants& targetCam, Mat4& outToDrawn, Mat4& outFromDrawn,
                                        Mat4& outToPrevDrawn)
{
    outToDrawn = math::mat4Identity();
    outFromDrawn = math::mat4Identity();
    outToPrevDrawn = math::mat4Identity();

    if (!sourceCam.valid || !targetCam.valid)
        return false;

    const Vec3 zeroPos { 0.0f, 0.0f, 0.0f };
    const Mat4 srcProj = detail::tbStripJitter(sourceCam.viewToClip);
    const Mat4 tgtProj = detail::tbStripJitter(targetCam.viewToClip);
    const Mat4 srcW2V = math::buildWorldToView(zeroPos, sourceCam.right, sourceCam.up, sourceCam.fwd,
                                               math::isRightHandedViewToClip(srcProj));
    const Mat4 tgtW2V = math::buildWorldToView(zeroPos, targetCam.right, targetCam.up, targetCam.fwd,
                                               math::isRightHandedViewToClip(tgtProj));

    double srcW2VD[16] {}, srcProjD[16] {}, vpSrcD[16] {};
    double tgtW2VD[16] {}, tgtProjD[16] {}, vpTgtD[16] {};
    detail::tbMat4ToD(srcW2V, srcW2VD);
    detail::tbMat4ToD(srcProj, srcProjD);
    detail::tbMat4ToD(tgtW2V, tgtW2VD);
    detail::tbMat4ToD(tgtProj, tgtProjD);
    detail::tbMat4MulD(srcW2VD, srcProjD, vpSrcD);
    detail::tbMat4MulD(tgtW2VD, tgtProjD, vpTgtD);

    double invVpSrcD[16] {}, invVpTgtD[16] {};
    if (!detail::tbMat4InverseD(vpSrcD, invVpSrcD) || !detail::tbMat4InverseD(vpTgtD, invVpTgtD))
        return false;

    double toDrawnD[16] {}, fromDrawnD[16] {};
    detail::tbMat4MulD(invVpTgtD, vpSrcD, toDrawnD);
    detail::tbMat4MulD(invVpSrcD, vpTgtD, fromDrawnD);
    outToDrawn = detail::tbDToMat4(toDrawnD);
    outFromDrawn = detail::tbDToMat4(fromDrawnD);

    if (prevCam && prevCam->valid)
    {
        const Mat4 prevProj = detail::tbStripJitter(prevCam->viewToClip);
        const Mat4 prevW2V = math::buildWorldToView(zeroPos, prevCam->right, prevCam->up, prevCam->fwd,
                                                    math::isRightHandedViewToClip(prevProj));
        double prevW2VD[16] {}, prevProjD[16] {}, vpPrevD[16] {}, toPrevD[16] {};
        detail::tbMat4ToD(prevW2V, prevW2VD);
        detail::tbMat4ToD(prevProj, prevProjD);
        detail::tbMat4MulD(prevW2VD, prevProjD, vpPrevD);
        detail::tbMat4MulD(invVpTgtD, vpPrevD, toPrevD);
        outToPrevDrawn = detail::tbDToMat4(toPrevD);
    }

    return true;
}

// CPU reference matching shaders/depth_prep_cs.hlsl (16x16 tile -> 4x4 min/max pyramid + 3x3 gun mask).
inline void evaluateDepthPrepGunMask(const float* rawDepth, uint32_t width, uint32_t height, float effM10,
                                     float projM14, float gunDistMeters, bool depthInverted,
                                     std::vector<float>& outCleanDepth, std::vector<DepthPyramidTexel>& outPyramid,
                                     uint32_t& outPyrW, uint32_t& outPyrH, std::vector<float>& outGunMask)
{
    outCleanDepth.clear();
    outPyramid.clear();
    outGunMask.clear();
    outPyrW = 0u;
    outPyrH = 0u;

    if (!rawDepth || width == 0u || height == 0u)
        return;

    const size_t total = static_cast<size_t>(width) * static_cast<size_t>(height);
    outCleanDepth.assign(rawDepth, rawDepth + total);
    outPyrW = (width + 3u) / 4u;
    outPyrH = (height + 3u) / 4u;
    outPyramid.resize(static_cast<size_t>(outPyrW) * static_cast<size_t>(outPyrH));
    outGunMask.assign(total, 0.0f);

    const auto loadClamped = [&](int x, int y) -> float
    {
        const int cx = std::clamp(x, 0, static_cast<int>(width) - 1);
        const int cy = std::clamp(y, 0, static_cast<int>(height) - 1);
        return rawDepth[static_cast<size_t>(cy) * width + static_cast<size_t>(cx)];
    };

    const uint32_t groupsX = (width + 15u) / 16u;
    const uint32_t groupsY = (height + 15u) / 16u;
    for (uint32_t gy = 0u; gy < groupsY; ++gy)
    {
        for (uint32_t gx = 0u; gx < groupsX; ++gx)
        {
            float sMin16[16][16] {};
            float sMax16[16][16] {};
            for (uint32_t ty = 0u; ty < 16u; ++ty)
            {
                for (uint32_t tx = 0u; tx < 16u; ++tx)
                {
                    const float d = loadClamped(static_cast<int>(gx * 16u + tx), static_cast<int>(gy * 16u + ty));
                    sMin16[ty][tx] = d;
                    sMax16[ty][tx] = d;
                }
            }

            float sMin8[8][8] {};
            float sMax8[8][8] {};
            for (uint32_t ty = 0u; ty < 8u; ++ty)
            {
                for (uint32_t tx = 0u; tx < 8u; ++tx)
                {
                    const uint32_t sx = tx * 2u;
                    const uint32_t sy = ty * 2u;
                    sMin8[ty][tx] = (std::min) ((std::min) (sMin16[sy][sx], sMin16[sy][sx + 1u]),
                                                (std::min) (sMin16[sy + 1u][sx], sMin16[sy + 1u][sx + 1u]));
                    sMax8[ty][tx] = (std::max) ((std::max) (sMax16[sy][sx], sMax16[sy][sx + 1u]),
                                                (std::max) (sMax16[sy + 1u][sx], sMax16[sy + 1u][sx + 1u]));
                }
            }

            for (uint32_t ty = 0u; ty < 4u; ++ty)
            {
                for (uint32_t tx = 0u; tx < 4u; ++tx)
                {
                    const uint32_t px = gx * 4u + tx;
                    const uint32_t py = gy * 4u + ty;
                    if (px >= outPyrW || py >= outPyrH)
                        continue;
                    const uint32_t sx = tx * 2u;
                    const uint32_t sy = ty * 2u;
                    const float mn = (std::min) ((std::min) (sMin8[sy][sx], sMin8[sy][sx + 1u]),
                                                 (std::min) (sMin8[sy + 1u][sx], sMin8[sy + 1u][sx + 1u]));
                    const float mx = (std::max) ((std::max) (sMax8[sy][sx], sMax8[sy][sx + 1u]),
                                                 (std::max) (sMax8[sy + 1u][sx], sMax8[sy + 1u][sx + 1u]));
                    outPyramid[static_cast<size_t>(py) * outPyrW + px] = { mn, mx };
                }
            }
        }
    }

    if (gunDistMeters <= 0.01f || std::fabs(projM14) <= 1e-6f)
        return;

    const float nearestDepth = effM10 + projM14 / gunDistMeters;
    for (uint32_t y = 0u; y < height; ++y)
    {
        for (uint32_t x = 0u; x < width; ++x)
        {
            const float dCenter = loadClamped(static_cast<int>(x), static_cast<int>(y));
            const bool centerHeld = detail::tbIsHeldDepth(dCenter, nearestDepth, depthInverted);
            const float zCenter = detail::tbLinearDist(dCenter, effM10, projM14);

            int heldNeighbors = 0;
            int held4Neighbors = 0;
            float minHeldZ = 1e9f;
            for (int oy = -1; oy <= 1; ++oy)
            {
                for (int ox = -1; ox <= 1; ++ox)
                {
                    if (ox == 0 && oy == 0)
                        continue;
                    const float dn = loadClamped(static_cast<int>(x) + ox, static_cast<int>(y) + oy);
                    if (detail::tbIsHeldDepth(dn, nearestDepth, depthInverted))
                    {
                        ++heldNeighbors;
                        if (ox == 0 || oy == 0)
                        {
                            ++held4Neighbors;
                            minHeldZ = (std::min) (minHeldZ, detail::tbLinearDist(dn, effM10, projM14));
                        }
                    }
                }
            }

            float maskVal = 0.0f;
            if (centerHeld)
                maskVal = (heldNeighbors >= 1) ? 1.0f : 0.0f;
            else if (held4Neighbors >= 2 && minHeldZ < zCenter * 0.90f)
                maskVal = 1.0f;
            else if (held4Neighbors >= 1 && zCenter <= gunDistMeters * 1.08f)
                maskVal = 0.5f;

            outGunMask[static_cast<size_t>(y) * width + x] = detail::tbSaturate(maskVal);
        }
    }
}

// CPU reference matching shaders/character_mask_qres_cs.hlsl (depth-only path + foot-to-ground continuity).
inline void evaluateQuarterResCharMask(const DepthPyramidTexel* pyramid, uint32_t outW, uint32_t outH, float effM10,
                                       float projM14, float pivotDist, bool depthInverted, std::vector<float>& outMask)
{
    outMask.clear();
    if (!pyramid || outW == 0u || outH == 0u)
        return;

    const size_t total = static_cast<size_t>(outW) * static_cast<size_t>(outH);
    outMask.assign(total, 0.0f);
    if (pivotDist < 0.4f || std::fabs(projM14) <= 1e-6f)
        return;

    const auto nearDepthAt = [&](int x, int y) -> float
    {
        const int cx = std::clamp(x, 0, static_cast<int>(outW) - 1);
        const int cy = std::clamp(y, 0, static_cast<int>(outH) - 1);
        const DepthPyramidTexel& mm = pyramid[static_cast<size_t>(cy) * outW + static_cast<size_t>(cx)];
        return depthInverted ? mm.maxDepth : mm.minDepth;
    };
    const auto nearDistAt = [&](int x, int y) -> float
    { return detail::tbLinearDist(nearDepthAt(x, y), effM10, projM14); };

    const int stepX =
        (std::max) (2,
                    static_cast<int>((std::min) (static_cast<float>(outW) * 0.04f, static_cast<float>(outH) * 0.085f)));
    const int stepY = (std::max) (2, static_cast<int>(static_cast<float>(outH) * 0.055f));

    const auto isSilhouetteCore = [&](int x, int y, float z, float& outLeft, float& outRight) -> bool
    {
        const float zThresh = z * 1.09f;
        float left = nearDistAt(x - stepX, y);
        if (left <= zThresh)
            left = (std::max) (left, nearDistAt(x - 3 * stepX, y));
        if (left <= zThresh)
            left = (std::max) (left, nearDistAt(x - 6 * stepX, y));

        float right = nearDistAt(x + stepX, y);
        if (right <= zThresh)
            right = (std::max) (right, nearDistAt(x + 3 * stepX, y));
        if (right <= zThresh)
            right = (std::max) (right, nearDistAt(x + 6 * stepX, y));

        outLeft = left;
        outRight = right;
        if (left > zThresh && right > zThresh)
            return true;

        float up = nearDistAt(x, y - stepY);
        if (up <= zThresh)
            up = (std::max) (up, nearDistAt(x, y - 3 * stepY));
        if (up <= zThresh)
            up = (std::max) (up, nearDistAt(x, y - 6 * stepY));
        if (up > zThresh)
        {
            float down = nearDistAt(x, y + stepY);
            if (down <= zThresh)
                down = (std::max) (down, nearDistAt(x, y + 3 * stepY));
            if (down <= zThresh)
                down = (std::max) (down, nearDistAt(x, y + 6 * stepY));
            return (down > zThresh);
        }
        return false;
    };

    const int footStepPx = (std::max) (1, static_cast<int>(static_cast<float>(outH) * 0.015f));
    std::vector<uint8_t> core(total, 0u);
    const float invH = 1.0f / static_cast<float>(outH);
    const float halfW = 0.5f * static_cast<float>(outW);
    const float halfH = 0.5f * static_cast<float>(outH);

    for (uint32_t y = 0u; y < outH; ++y)
    {
        for (uint32_t x = 0u; x < outW; ++x)
        {
            const float offX = (static_cast<float>(x) + 0.5f - halfW) * invH;
            const float offY = (static_cast<float>(y) + 0.5f - halfH) * invH;
            if (std::fabs(offX) > 0.67f || offY < -0.42f)
                continue;

            const float z = nearDistAt(static_cast<int>(x), static_cast<int>(y));
            if (z < pivotDist * 0.25f || z > pivotDist * 1.40f || z >= 500.0f)
                continue;

            float leftDist = z;
            float rightDist = z;
            if (isSilhouetteCore(static_cast<int>(x), static_cast<int>(y), z, leftDist, rightDist))
            {
                core[static_cast<size_t>(y) * outW + x] = 1u;
                continue;
            }

            if (!(leftDist > z + 0.15f && rightDist > z + 0.15f))
                continue;

            float zPrev = z;
            for (int s = 1; s <= 8; ++s)
            {
                const int upY = static_cast<int>(y) - s * footStepPx;
                if (upY < 0)
                    break;
                const float zu = nearDistAt(static_cast<int>(x), upY);
                if (std::fabs(zu - zPrev) > 0.15f)
                    break;
                zPrev = zu;
                float ul = zu;
                float ur = zu;
                if (isSilhouetteCore(static_cast<int>(x), upY, zu, ul, ur))
                {
                    core[static_cast<size_t>(y) * outW + x] = 1u;
                    break;
                }
            }
        }
    }

    const auto coreAt = [&](int x, int y) -> uint8_t
    {
        if (x < 0 || y < 0 || x >= static_cast<int>(outW) || y >= static_cast<int>(outH))
            return 0u;
        return core[static_cast<size_t>(y) * outW + static_cast<size_t>(x)];
    };

    for (uint32_t y = 0u; y < outH; ++y)
    {
        for (uint32_t x = 0u; x < outW; ++x)
        {
            const int ix = static_cast<int>(x);
            const int iy = static_cast<int>(y);
            if (coreAt(ix, iy) != 0u)
            {
                outMask[static_cast<size_t>(y) * outW + x] = 1.0f;
            }
            else if (coreAt(ix - 1, iy) || coreAt(ix + 1, iy) || coreAt(ix, iy - 1) || coreAt(ix, iy + 1))
            {
                outMask[static_cast<size_t>(y) * outW + x] = 0.75f;
            }
            else if (coreAt(ix - 1, iy - 1) || coreAt(ix + 1, iy - 1) || coreAt(ix - 1, iy + 1) ||
                     coreAt(ix + 1, iy + 1))
            {
                outMask[static_cast<size_t>(y) * outW + x] = 0.45f;
            }
        }
    }
}

// CPU reference matching shaders/temporal_border_cs.hlsl coverage classification & recovery stats.
inline TemporalBorderStats evaluateTemporalBorderCoverage(uint32_t width, uint32_t height, float farZ,
                                                          const Mat4& toDrawn, const Mat4& toPrevDrawn,
                                                          bool hasPrevFrame, float padMarginUv = 0.01f,
                                                          const float* prevMask = nullptr, uint32_t maskW = 0u,
                                                          uint32_t maskH = 0u, const float* curMask = nullptr)
{
    TemporalBorderStats stats {};
    if (width == 0u || height == 0u)
        return stats;

    stats.totalPixels = width * height;
    const float wF = static_cast<float>(width);
    const float hF = static_cast<float>(height);
    const float margin = std::clamp(padMarginUv, 0.0f, 0.25f);

    const auto sampleMask = [&](const float* buf, float u, float v) -> float
    {
        if (!buf || maskW == 0u || maskH == 0u)
            return 0.0f;
        const int mx = std::clamp(static_cast<int>(std::floor(detail::tbSaturate(u) * static_cast<float>(maskW))), 0,
                                  static_cast<int>(maskW) - 1);
        const int my = std::clamp(static_cast<int>(std::floor(detail::tbSaturate(v) * static_cast<float>(maskH))), 0,
                                  static_cast<int>(maskH) - 1);
        return buf[static_cast<size_t>(my) * maskW + static_cast<size_t>(mx)];
    };

    for (uint32_t y = 0u; y < height; ++y)
    {
        for (uint32_t x = 0u; x < width; ++x)
        {
            const float u = (static_cast<float>(x) + 0.5f) / wF;
            const float v = (static_cast<float>(y) + 0.5f) / hF;
            const float ndcX = u * 2.0f - 1.0f;
            const float ndcY = 1.0f - v * 2.0f;
            const float clipIn[4] = { ndcX, ndcY, farZ, 1.0f };
            float from[4] {};
            math::mat4TransformRowVec4(clipIn, toDrawn, from);

            if (!std::isfinite(from[0]) || !std::isfinite(from[1]) || !std::isfinite(from[3]))
            {
                stats.hasNonFinite = true;
                continue;
            }
            if (from[3] <= 1e-6f || (std::fabs(from[0]) <= from[3] && std::fabs(from[1]) <= from[3]))
                continue;
            if (curMask && sampleMask(curMask, u, v) >= 0.5f)
                continue;

            ++stats.uncoveredPixels;
            const float overX = (std::max) (std::fabs(from[0]) / from[3] - 1.0f, 0.0f) * (0.5f * wF);
            const float overY = (std::max) (std::fabs(from[1]) / from[3] - 1.0f, 0.0f) * (0.5f * hF);
            const float seamRamp = detail::tbSmoothstep(0.0f, 5.0f, (std::max) (overX, overY));
            stats.maxSeamBlend = (std::max) (stats.maxSeamBlend, seamRamp);

            float prevConf = 0.0f;
            if (hasPrevFrame)
            {
                float prevClip[4] {};
                math::mat4TransformRowVec4(clipIn, toPrevDrawn, prevClip);
                if (!std::isfinite(prevClip[0]) || !std::isfinite(prevClip[1]) || !std::isfinite(prevClip[3]))
                {
                    stats.hasNonFinite = true;
                }
                else if (prevClip[3] > 1e-6f)
                {
                    const float pu = (prevClip[0] / prevClip[3]) * 0.5f + 0.5f;
                    const float pv = (prevClip[1] / prevClip[3]) * -0.5f + 0.5f;
                    const float edgeDist = (std::min) ((std::min) (pu - margin, (1.0f - margin) - pu),
                                                       (std::min) (pv - margin, (1.0f - margin) - pv));
                    if (edgeDist >= 0.0f && sampleMask(prevMask, pu, pv) < 0.05f)
                        prevConf = detail::tbSmoothstep(0.0f, (std::max) (margin, 0.005f), edgeDist);
                }
            }

            if (prevConf >= 0.999f)
                ++stats.recoveredFromPrevPixels;
            else
                ++stats.fallbackInpaintPixels;
        }
    }
    return stats;
}

} // namespace reflex2
