#include "reflex2/fg_cadence.h"

#include "reflex2/math.h"

#include <algorithm>

namespace reflex2
{

namespace
{

Vec3 lerpVec3(const Vec3& a, const Vec3& b, float t)
{
    return { a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t, a.z + (b.z - a.z) * t };
}

} // namespace

void FgCadenceTracker::reset()
{
    initialized_ = false;
    currentFrameId_ = 0;
    cycleCount_ = 0;
    lastPresentUs_ = 0;
    lastFrameStartUs_ = 0;
    baseFrameUs_ = 16667;
    cycleSpanUs_ = 0;
    pendingMult_ = 1;
    pendingMatchStreak_ = 0;
    confirmedMult_ = 1;
    steadyCycles_ = 0;
}

FgPresentPhase FgCadenceTracker::observePresent(uint32_t latestCameraFrameId, uint64_t timestampUs)
{
    if (!initialized_ ||
        (lastPresentUs_ != 0 && timestampUs > lastPresentUs_ && (timestampUs - lastPresentUs_) > kGapResetUs))
    {
        initialized_ = true;
        currentFrameId_ = latestCameraFrameId;
        cycleCount_ = 1;
        lastPresentUs_ = timestampUs;
        lastFrameStartUs_ = timestampUs;
        baseFrameUs_ = 16667;
        cycleSpanUs_ = 0;
        pendingMult_ = 1;
        pendingMatchStreak_ = 0;
        confirmedMult_ = 1;
        steadyCycles_ = 0;
        return FgPresentPhase { 1u, 0u, 1.0f, false, false, false, 0u };
    }

    const uint64_t prevPresentUs = lastPresentUs_;
    lastPresentUs_ = timestampUs;

    if (latestCameraFrameId != currentFrameId_)
    {
        if (cycleCount_ > 1u && prevPresentUs >= lastFrameStartUs_)
        {
            const uint64_t rawSpan = std::clamp<uint64_t>(prevPresentUs - lastFrameStartUs_, 0ull, 100000ull);
            cycleSpanUs_ = (cycleSpanUs_ == 0ull) ? rawSpan : (cycleSpanUs_ * 3ull + rawSpan) / 4ull;
        }
        if (lastFrameStartUs_ != 0 && timestampUs > lastFrameStartUs_)
        {
            const uint64_t dt = std::clamp<uint64_t>(timestampUs - lastFrameStartUs_, 2000ull, 100000ull);
            baseFrameUs_ = (baseFrameUs_ * 3ull + dt) / 4ull;
        }
        lastFrameStartUs_ = timestampUs;

        const uint32_t completedCount = std::clamp(cycleCount_, 1u, kMaxMultiplier);
        if (completedCount == confirmedMult_)
            steadyCycles_ = std::min(steadyCycles_ + 1u, 1000u);
        else
            steadyCycles_ = 0u;

        if (completedCount == 1u)
        {
            if (confirmedMult_ != 1u)
                cycleSpanUs_ = 0ull;
            confirmedMult_ = 1u;
            pendingMult_ = 1u;
            pendingMatchStreak_ = 0;
        }
        else
        {
            if (completedCount == pendingMult_)
                ++pendingMatchStreak_;
            else
            {
                pendingMult_ = completedCount;
                pendingMatchStreak_ = 1;
            }

            if (pendingMatchStreak_ >= 2)
            {
                if (confirmedMult_ != pendingMult_)
                {
                    steadyCycles_ = 1u;
                    cycleSpanUs_ = 0ull;
                }
                confirmedMult_ = pendingMult_;
            }
        }

        currentFrameId_ = latestCameraFrameId;
        cycleCount_ = 1;
    }
    else
    {
        if (cycleCount_ < kMaxMultiplier)
            ++cycleCount_;
    }

    const bool overflow = (cycleCount_ > confirmedMult_);
    const bool isSteady = (steadyCycles_ >= 2u) && !overflow;
    if (confirmedMult_ <= 1u)
        return FgPresentPhase { 1u, 0u, 1.0f, false, isSteady, overflow, 0u };

    const uint32_t subIndex = std::min(cycleCount_ - 1u, confirmedMult_ - 1u);
    const float phaseT = std::clamp(static_cast<float>(subIndex + 1u) / static_cast<float>(confirmedMult_), 0.0f, 1.0f);
    const bool isGenerated = (subIndex + 1u) < confirmedMult_;
    const uint64_t idealSpanUs =
        (baseFrameUs_ * static_cast<uint64_t>(confirmedMult_ - 1u)) / static_cast<uint64_t>(confirmedMult_);
    const uint64_t clampedSpanUs = std::min(cycleSpanUs_, idealSpanUs);
    const uint64_t unspacedSpanUs = idealSpanUs - clampedSpanUs;
    const uint64_t targetEarlierUs = isGenerated
                                         ? (unspacedSpanUs * static_cast<uint64_t>(confirmedMult_ - 1u - subIndex)) /
                                               static_cast<uint64_t>(confirmedMult_ - 1u)
                                         : 0ull;

    return FgPresentPhase { confirmedMult_, subIndex, phaseT, isGenerated, isSteady, overflow, targetEarlierUs };
}

CameraConstants interpolateCamera(const CameraConstants& prevCam, const CameraConstants& curCam, float t)
{
    const float alpha = std::clamp(t, 0.0f, 1.0f);
    if (!prevCam.valid || alpha >= 1.0f - 1e-5f)
        return curCam;
    if (!curCam.valid || alpha <= 1e-5f)
        return prevCam;

    CameraConstants out = curCam;
    out.pos = lerpVec3(prevCam.pos, curCam.pos, alpha);

    Vec3 fwd = math::vec3Normalize(lerpVec3(prevCam.fwd, curCam.fwd, alpha));
    Vec3 right = lerpVec3(prevCam.right, curCam.right, alpha);
    Vec3 up = lerpVec3(prevCam.up, curCam.up, alpha);

    if (math::vec3Length(fwd) < 0.1f)
        return curCam;

    right = math::vec3Normalize(math::vec3Sub(right, math::vec3Scale(fwd, math::vec3Dot(right, fwd))));
    up = math::vec3Normalize(math::vec3Sub(math::vec3Sub(up, math::vec3Scale(fwd, math::vec3Dot(up, fwd))),
                                           math::vec3Scale(right, math::vec3Dot(up, right))));

    if (math::vec3Length(right) < 0.1f || math::vec3Length(up) < 0.1f)
        return curCam;

    out.fwd = fwd;
    out.right = right;
    out.up = up;
    out.worldToView = math::buildWorldToView(out.pos, out.right, out.up, out.fwd);
    out.timestampUs =
        prevCam.timestampUs + static_cast<uint64_t>(static_cast<double>(curCam.timestampUs - prevCam.timestampUs) *
                                                    static_cast<double>(alpha));
    return out;
}

} // namespace reflex2
