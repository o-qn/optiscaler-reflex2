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
    singleFrameDropStreak_ = 0;
    continuousValid_ = false;
    continuousStep_ = 0;
    realignStreak_ = 0;
}

FgPresentPhase FgCadenceTracker::observePresent(uint32_t latestCameraFrameId, uint64_t timestampUs,
                                                FgTimingMode timingMode, bool hostFgActive)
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
        singleFrameDropStreak_ = 0;
        continuousValid_ = false;
        continuousStep_ = 0;
        realignStreak_ = 0;
        return FgPresentPhase { 1u, 0u, 1.0f, false, false, false, 0, 0u };
    }

    const uint64_t prevPresentUs = lastPresentUs_;
    const uint64_t dt = (timestampUs > prevPresentUs) ? (timestampUs - prevPresentUs) : 0ull;
    const bool newFrame = (latestCameraFrameId != currentFrameId_);
    const int32_t frameAdvance = newFrame ? static_cast<int32_t>(latestCameraFrameId - currentFrameId_) : 0;
    uint32_t completedCount = 0;
    lastPresentUs_ = timestampUs;

    if (newFrame)
    {
        if (cycleCount_ > 1u && prevPresentUs >= lastFrameStartUs_)
        {
            const uint64_t rawSpan = std::clamp<uint64_t>(prevPresentUs - lastFrameStartUs_, 0ull, 100000ull);
            cycleSpanUs_ = (cycleSpanUs_ == 0ull) ? rawSpan : (cycleSpanUs_ * 3ull + rawSpan) / 4ull;
        }
        if (lastFrameStartUs_ != 0 && timestampUs > lastFrameStartUs_)
        {
            const uint64_t frameDt = std::clamp<uint64_t>(timestampUs - lastFrameStartUs_, 2000ull, 100000ull);
            baseFrameUs_ = (baseFrameUs_ * 3ull + frameDt) / 4ull;
        }
        lastFrameStartUs_ = timestampUs;
        completedCount = std::clamp(cycleCount_, 1u, kMaxMultiplier);
        if (completedCount == confirmedMult_)
            steadyCycles_ = std::min(steadyCycles_ + 1u, 1000u);
        else
            steadyCycles_ = 0u;
    }
    else
    {
        if (cycleCount_ < kMaxMultiplier + 2u)
            ++cycleCount_;
    }

    // Advance the continuous spaced-present tracker BEFORE potentially changing confirmedMult_,
    // so back-to-back marker jitter (e.g. 4,6 followed by 6,4 at fixed 5x) never falsely switches M.
    uint64_t idealSpanUs = 0;
    bool spacedCadence = false;
    if (confirmedMult_ >= 2u)
    {
        idealSpanUs =
            (baseFrameUs_ * static_cast<uint64_t>(confirmedMult_ - 1u)) / static_cast<uint64_t>(confirmedMult_);
        const uint64_t subDt = std::max<uint64_t>(baseFrameUs_ / static_cast<uint64_t>(confirmedMult_), 250ull);
        if (timingMode == FgTimingMode::Original)
            spacedCadence = false;
        else if (timingMode == FgTimingMode::Spaced)
            spacedCadence = true;
        else
            spacedCadence = (cycleSpanUs_ * 2ull >= idealSpanUs);
        const bool evenDelivery = spacedCadence && (dt * 3ull >= subDt * 2ull) && (dt * 2ull <= subDt * 3ull);

        if (timingMode == FgTimingMode::Original)
        {
            continuousValid_ = false;
            continuousStep_ = 0;
            realignStreak_ = 0;
        }
        else if (continuousValid_)
        {
            if (evenDelivery && (frameAdvance == 0 || frameAdvance == 1))
            {
                continuousStep_ += (frameAdvance == 1) ? (1 - static_cast<int32_t>(confirmedMult_)) : 1;
                if (continuousStep_ < 0 || continuousStep_ > static_cast<int32_t>(confirmedMult_ + 1u))
                {
                    continuousValid_ = false;
                    continuousStep_ = 0;
                    realignStreak_ = 0;
                }
                else if (newFrame)
                {
                    if (completedCount == confirmedMult_ && continuousStep_ != 1)
                    {
                        if (++realignStreak_ >= 6u)
                        {
                            continuousStep_ = 1;
                            realignStreak_ = 0;
                        }
                    }
                    else
                    {
                        realignStreak_ = 0;
                    }
                }
            }
            else
            {
                continuousValid_ = false;
                continuousStep_ = 0;
                realignStreak_ = 0;
            }
        }
    }

    if (newFrame)
    {
        if (!continuousValid_)
        {
            if (completedCount == 1u)
            {
                if (confirmedMult_ != 1u)
                {
                    ++singleFrameDropStreak_;
                    const uint32_t dropThreshold = hostFgActive ? 6u : 3u;
                    if (singleFrameDropStreak_ >= dropThreshold)
                    {
                        cycleSpanUs_ = 0ull;
                        continuousValid_ = false;
                        continuousStep_ = 0;
                        realignStreak_ = 0;
                        confirmedMult_ = 1u;
                        pendingMult_ = 1u;
                        pendingMatchStreak_ = 0;
                        singleFrameDropStreak_ = 0;
                    }
                }
                else
                {
                    confirmedMult_ = 1u;
                    pendingMult_ = 1u;
                    pendingMatchStreak_ = 0;
                    singleFrameDropStreak_ = 0;
                }
            }
            else
            {
                singleFrameDropStreak_ = 0;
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
                        continuousValid_ = false;
                        continuousStep_ = 0;
                        realignStreak_ = 0;
                    }
                    confirmedMult_ = pendingMult_;
                }
            }
        }
        else
        {
            singleFrameDropStreak_ = 0;
            pendingMult_ = confirmedMult_;
            pendingMatchStreak_ = 0;
        }

        currentFrameId_ = latestCameraFrameId;
        cycleCount_ = 1;
    }

    if (confirmedMult_ <= 1u)
    {
        const bool overflow = (cycleCount_ > confirmedMult_);
        const bool isSteady = (steadyCycles_ >= 2u) && !overflow;
        return FgPresentPhase { 1u, 0u, 1.0f, false, isSteady, overflow, 0, 0u };
    }

    idealSpanUs = (baseFrameUs_ * static_cast<uint64_t>(confirmedMult_ - 1u)) / static_cast<uint64_t>(confirmedMult_);
    if (timingMode == FgTimingMode::Original)
        spacedCadence = false;
    else if (timingMode == FgTimingMode::Spaced)
        spacedCadence = true;
    else
        spacedCadence = (cycleSpanUs_ * 2ull >= idealSpanUs);

    if (!continuousValid_ && spacedCadence && newFrame && steadyCycles_ >= 2u)
    {
        continuousValid_ = true;
        continuousStep_ = 1;
        realignStreak_ = 0;
    }

    uint32_t subIndex = 0;
    float phaseT = 1.0f;
    bool isGenerated = false;
    bool isSteady = false;
    bool overflow = false;
    int32_t frameOffset = 0;

    if (continuousValid_)
    {
        overflow = false;
        isSteady = true;
        const int32_t m = static_cast<int32_t>(confirmedMult_);
        if (continuousStep_ == 0)
        {
            frameOffset = -1;
            subIndex = confirmedMult_ - 1u;
            phaseT = 1.0f;
            isGenerated = false;
        }
        else if (continuousStep_ <= m)
        {
            frameOffset = 0;
            subIndex = static_cast<uint32_t>(continuousStep_ - 1);
            phaseT = static_cast<float>(continuousStep_) / static_cast<float>(confirmedMult_);
            isGenerated = (continuousStep_ < m);
        }
        else
        {
            frameOffset = 1;
            subIndex = 0u;
            phaseT = 1.0f / static_cast<float>(confirmedMult_);
            isGenerated = true;
        }
    }
    else
    {
        overflow = (cycleCount_ > confirmedMult_);
        isSteady = (steadyCycles_ >= 2u) && !overflow;
        frameOffset = 0;
        subIndex = std::min(cycleCount_ - 1u, confirmedMult_ - 1u);
        phaseT = std::clamp(static_cast<float>(subIndex + 1u) / static_cast<float>(confirmedMult_), 0.0f, 1.0f);
        isGenerated = (subIndex + 1u) < confirmedMult_;
    }

    uint64_t targetEarlierUs = 0ull;
    if (isGenerated)
    {
        if (timingMode == FgTimingMode::Spaced)
        {
            targetEarlierUs = 0ull;
        }
        else
        {
            const uint64_t unspacedSpanUs = (timingMode == FgTimingMode::Original)
                                                ? idealSpanUs
                                                : (idealSpanUs - std::min(cycleSpanUs_, idealSpanUs));
            targetEarlierUs = (unspacedSpanUs * static_cast<uint64_t>(confirmedMult_ - 1u - subIndex)) /
                              static_cast<uint64_t>(confirmedMult_ - 1u);
        }
    }

    return FgPresentPhase { confirmedMult_, subIndex, phaseT,      isGenerated,
                            isSteady,       overflow, frameOffset, targetEarlierUs };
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
    if (curCam.timestampUs >= prevCam.timestampUs)
    {
        out.timestampUs =
            prevCam.timestampUs + static_cast<uint64_t>(static_cast<double>(curCam.timestampUs - prevCam.timestampUs) *
                                                        static_cast<double>(alpha));
    }
    else
    {
        out.timestampUs =
            curCam.timestampUs + static_cast<uint64_t>(static_cast<double>(prevCam.timestampUs - curCam.timestampUs) *
                                                       static_cast<double>(1.0f - alpha));
    }
    return out;
}

} // namespace reflex2
