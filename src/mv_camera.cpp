#include "reflex2/mv_camera.h"

#include "reflex2/math.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>

namespace reflex2
{

namespace
{

constexpr size_t kGridDim = 8u;
constexpr size_t kGridCount = kGridDim * kGridDim;
constexpr size_t kMinSamples = 12u;

float computeMedian(float* values, size_t count)
{
    std::sort(values, values + count);
    if ((count & 1u) != 0u)
        return values[count / 2u];
    return 0.5f * (values[count / 2u - 1u] + values[count / 2u]);
}

struct Candidate
{
    float u = 0.0f;
    float v = 0.0f;
    float mvPxX = 0.0f;
    float mvPxY = 0.0f;
    float depth = 0.0f;
};

} // namespace

MvRotationEstimate estimateRotationFromMvGrid(const MvProbeSample samples[64], uint32_t mvWidth, uint32_t mvHeight,
                                              float fovYRad, float aspect, bool depthInverted, bool hasDepth)
{
    MvRotationEstimate result {};
    if (!samples || mvWidth == 0u || mvHeight == 0u)
        return result;

    if (!std::isfinite(fovYRad) || fovYRad < 0.15f || fovYRad > 2.8f)
        return result;

    const float safeAspect = (std::isfinite(aspect) && aspect > 0.1f && aspect < 10.0f) ? aspect : (16.0f / 9.0f);
    const float maxMvX = static_cast<float>(mvWidth) * 0.45f;
    const float maxMvY = static_cast<float>(mvHeight) * 0.45f;

    std::array<Candidate, kGridCount> candidates {};
    size_t count = 0;

    for (size_t idx = 0; idx < kGridCount; ++idx)
    {
        const MvProbeSample& s = samples[idx];
        if (s.valid <= 0.5f || !std::isfinite(s.mvPxX) || !std::isfinite(s.mvPxY) || !std::isfinite(s.depth))
            continue;
        if (std::fabs(s.mvPxX) > maxMvX || std::fabs(s.mvPxY) > maxMvY)
            continue;

        const size_t col = idx % kGridDim;
        const size_t row = idx / kGridDim;
        Candidate c {};
        c.u = 0.20f + (static_cast<float>(col) + 0.5f) * (0.60f / static_cast<float>(kGridDim));
        c.v = 0.20f + (static_cast<float>(row) + 0.5f) * (0.60f / static_cast<float>(kGridDim));
        c.mvPxX = s.mvPxX;
        c.mvPxY = s.mvPxY;
        c.depth = s.depth;
        candidates[count++] = c;
    }

    if (count < kMinSamples)
        return result;

    size_t keepCount = count;
    if (hasDepth)
    {
        std::sort(candidates.begin(), candidates.begin() + static_cast<ptrdiff_t>(count),
                  [depthInverted](const Candidate& a, const Candidate& b)
                  { return depthInverted ? (a.depth < b.depth) : (a.depth > b.depth); });
        keepCount = std::max(kMinSamples, count / 2u);
        keepCount = std::min(keepCount, count);
    }

    const float fy = 1.0f / std::tan(fovYRad * 0.5f);
    const float fx = fy / safeAspect;
    const float invW = 2.0f / static_cast<float>(mvWidth);
    const float invH = 2.0f / static_cast<float>(mvHeight);

    std::array<float, kGridCount> yawSamples {};
    std::array<float, kGridCount> pitchSamples {};
    size_t angleCount = 0;

    for (size_t i = 0; i < keepCount; ++i)
    {
        const Candidate& c = candidates[i];
        const float ndcX = c.u * 2.0f - 1.0f;
        const float ndcY = 1.0f - c.v * 2.0f;
        const float prevNdcX = ndcX + c.mvPxX * invW;
        const float prevNdcY = ndcY - c.mvPxY * invH;

        if (std::fabs(prevNdcX) > 2.5f || std::fabs(prevNdcY) > 2.5f)
            continue;

        const float curX = ndcX / fx;
        const float curY = ndcY / fy;
        const float prevX = prevNdcX / fx;
        const float prevY = prevNdcY / fy;

        const float dYaw = math::radToDeg(std::atan2(prevX, 1.0f) - std::atan2(curX, 1.0f));
        const float dPitch = math::radToDeg(std::atan2(prevY, 1.0f) - std::atan2(curY, 1.0f));
        if (!std::isfinite(dYaw) || !std::isfinite(dPitch))
            continue;

        yawSamples[angleCount] = dYaw;
        pitchSamples[angleCount] = dPitch;
        ++angleCount;
    }

    if (angleCount < kMinSamples)
        return result;

    std::array<float, kGridCount> yawSorted = yawSamples;
    std::array<float, kGridCount> pitchSorted = pitchSamples;
    const float medYaw = computeMedian(yawSorted.data(), angleCount);
    const float medPitch = computeMedian(pitchSorted.data(), angleCount);

    const float yawTol = std::max(0.15f, 0.25f * std::fabs(medYaw));
    const float pitchTol = std::max(0.15f, 0.25f * std::fabs(medPitch));
    size_t inliers = 0;
    for (size_t i = 0; i < angleCount; ++i)
    {
        if (std::fabs(yawSamples[i] - medYaw) <= yawTol && std::fabs(pitchSamples[i] - medPitch) <= pitchTol)
            ++inliers;
    }

    if (inliers * 100u < angleCount * 55u)
        return result;

    result.yawDeg = medYaw;
    result.pitchDeg = medPitch;
    result.usedSamples = static_cast<uint32_t>(inliers);
    result.valid = true;
    return result;
}

} // namespace reflex2
