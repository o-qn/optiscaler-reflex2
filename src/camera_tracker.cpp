#include "reflex2/camera_tracker.h"

#include "reflex2/math.h"

#include <algorithm>
#include <cmath>

namespace reflex2
{

namespace
{

constexpr float kMinCalibrationMouseCounts = 8.0f;
constexpr float kMinCalibrationAngleDeg = 0.08f;
constexpr float kMinStillMouseCounts = 12.0f;
constexpr float kMaxStillAngleDeg = 0.04f;
constexpr uint32_t kStillStreakToPause = 3;

float updateEma(float current, float sample, uint32_t sampleCount)
{
    if (sampleCount == 0)
        return sample;
    const float alpha = std::max(0.10f, 1.0f / static_cast<float>(std::min(sampleCount + 1, 16u)));
    return current * (1.0f - alpha) + sample * alpha;
}

} // namespace

void CameraTracker::reset()
{
    std::scoped_lock lock(mutex_);
    ring_.fill(CameraConstants {});
    writeIndex_ = 0;
    count_ = 0;
    simStartRing_.fill(SimStartEntry {});
    simStartWriteIndex_ = 0;
    simStartCount_ = 0;
    hasMeasuredYaw_ = false;
    hasMeasuredPitch_ = false;
    measuredYaw_ = 0.0f;
    measuredPitch_ = 0.0f;
    invertYDetected_ = false;
    yawSamples_ = 0;
    pitchSamples_ = 0;
    stillMouseStreak_ = 0;
    cameraStillDuringMouse_ = false;
}

void CameraTracker::recordCamera(const CameraConstants& cam)
{
    if (!cam.valid)
        return;

    std::scoped_lock lock(mutex_);
    ring_[writeIndex_] = cam;
    writeIndex_ = (writeIndex_ + 1) % kRingSize;
    if (count_ < kRingSize)
        ++count_;
}

void CameraTracker::recordSimulationStart(uint32_t frameId, uint64_t timestampUs)
{
    if (timestampUs == 0)
        return;

    std::scoped_lock lock(mutex_);
    simStartRing_[simStartWriteIndex_] = SimStartEntry { frameId, timestampUs, true };
    simStartWriteIndex_ = (simStartWriteIndex_ + 1) % kSimStartRingSize;
    if (simStartCount_ < kSimStartRingSize)
        ++simStartCount_;
}

bool CameraTracker::findSimulationStart(uint32_t frameId, uint64_t& outTimestampUs) const
{
    outTimestampUs = 0;
    std::scoped_lock lock(mutex_);
    for (size_t i = 0; i < simStartCount_; ++i)
    {
        const size_t idx = (simStartWriteIndex_ + kSimStartRingSize - 1 - i) % kSimStartRingSize;
        if (simStartRing_[idx].valid && simStartRing_[idx].frameId == frameId)
        {
            outTimestampUs = simStartRing_[idx].timestampUs;
            return true;
        }
    }
    return false;
}

uint64_t CameraTracker::clampMouseWindowStartUs(uint64_t frameTimestampUs, uint64_t targetEndUs, float maxWindowMs)
{
    if (frameTimestampUs >= targetEndUs)
        return targetEndUs;

    const float clampedMs = std::clamp(maxWindowMs, 1.0f, 100.0f);
    const uint64_t maxWindowUs = static_cast<uint64_t>(clampedMs * 1000.0f);
    const uint64_t minStartUs = (targetEndUs > maxWindowUs) ? (targetEndUs - maxWindowUs) : 0ull;
    return std::max(frameTimestampUs, minStartUs);
}

bool CameraTracker::findCamera(uint32_t frameId, CameraConstants& outCam, bool* outExactMatch) const
{
    if (outExactMatch)
        *outExactMatch = false;

    std::scoped_lock lock(mutex_);
    if (count_ == 0)
        return false;

    for (size_t i = 0; i < count_; ++i)
    {
        const size_t idx = (writeIndex_ + kRingSize - 1 - i) % kRingSize;
        if (ring_[idx].valid && ring_[idx].frameId == frameId)
        {
            outCam = ring_[idx];
            if (outExactMatch)
                *outExactMatch = true;
            return true;
        }
    }

    const size_t latestIdx = (writeIndex_ + kRingSize - 1) % kRingSize;
    if (ring_[latestIdx].valid)
    {
        outCam = ring_[latestIdx];
        return true;
    }
    return false;
}

bool CameraTracker::latestCamera(CameraConstants& outCam) const
{
    std::scoped_lock lock(mutex_);
    if (count_ == 0)
        return false;
    const size_t latestIdx = (writeIndex_ + kRingSize - 1) % kRingSize;
    if (!ring_[latestIdx].valid)
        return false;
    outCam = ring_[latestIdx];
    return true;
}

bool CameraTracker::latestTwoCameras(CameraConstants& outPrev, CameraConstants& outCur) const
{
    std::scoped_lock lock(mutex_);
    if (count_ < 2)
        return false;

    const size_t latestIdx = (writeIndex_ + kRingSize - 1) % kRingSize;
    if (!ring_[latestIdx].valid)
        return false;
    outCur = ring_[latestIdx];

    for (size_t i = 1; i < count_; ++i)
    {
        const size_t idx = (writeIndex_ + kRingSize - 1 - i) % kRingSize;
        if (ring_[idx].valid && ring_[idx].frameId != outCur.frameId)
        {
            outPrev = ring_[idx];
            return true;
        }
    }
    return false;
}

void CameraTracker::updateCalibration(const CameraConstants& prevCam, const CameraConstants& curCam, int32_t mouseDx,
                                      int32_t mouseDy)
{
    if (!prevCam.valid || !curCam.valid)
        return;

    // Ignore long pauses/hitches (>100 ms) so stalled mouse sums cannot poison calibration.
    if (curCam.timestampUs > prevCam.timestampUs && (curCam.timestampUs - prevCam.timestampUs) > 100000ull)
        return;

    const Vec3 prevFwd = math::vec3Normalize(prevCam.fwd);
    const Vec3 prevRight = math::vec3Normalize(prevCam.right);
    const Vec3 prevUp = math::vec3Normalize(prevCam.up);
    const Vec3 curFwd = math::vec3Normalize(curCam.fwd);

    const float fwdProj = math::vec3Dot(curFwd, prevFwd);
    if (fwdProj <= 0.25f)
        return; // Huge camera cut/teleported view: ignore for calibration.

    const float yawDeg = math::radToDeg(std::atan2(math::vec3Dot(curFwd, prevRight), fwdProj));
    const float pitchDeg = math::radToDeg(std::atan2(math::vec3Dot(curFwd, prevUp), fwdProj));

    const float absDx = static_cast<float>(std::abs(mouseDx));
    const float absDy = static_cast<float>(std::abs(mouseDy));
    const float absYaw = std::fabs(yawDeg);
    const float absPitch = std::fabs(pitchDeg);

    std::scoped_lock lock(mutex_);

    if ((absDx >= kMinStillMouseCounts || absDy >= kMinStillMouseCounts) && absYaw < kMaxStillAngleDeg &&
        absPitch < kMaxStillAngleDeg)
    {
        ++stillMouseStreak_;
        if (stillMouseStreak_ >= kStillStreakToPause)
            cameraStillDuringMouse_ = true;
        return;
    }

    if (absDx >= kMinCalibrationMouseCounts && absYaw >= kMinCalibrationAngleDeg)
    {
        // Only learn horizontal sensitivity when mouse direction matches camera yaw direction.
        const bool sameSign = (mouseDx > 0 && yawDeg > 0.0f) || (mouseDx < 0 && yawDeg < 0.0f);
        if (sameSign)
        {
            const float sample = absYaw / absDx;
            if (sample >= 0.001f && sample <= 5.0f)
            {
                measuredYaw_ = updateEma(measuredYaw_, sample, yawSamples_);
                ++yawSamples_;
                hasMeasuredYaw_ = true;
                stillMouseStreak_ = 0;
                cameraStillDuringMouse_ = false;
            }
        }
    }

    if (absDy >= kMinCalibrationMouseCounts && absPitch >= kMinCalibrationAngleDeg)
    {
        const float sample = absPitch / absDy;
        if (sample >= 0.001f && sample <= 5.0f)
        {
            // Standard non-inverted mouse: negative dy (mouse moved up) increases pitch (look up).
            const bool normalY = (mouseDy < 0 && pitchDeg > 0.0f) || (mouseDy > 0 && pitchDeg < 0.0f);
            const bool invertedY = (mouseDy > 0 && pitchDeg > 0.0f) || (mouseDy < 0 && pitchDeg < 0.0f);
            if (normalY || invertedY)
            {
                measuredPitch_ = updateEma(measuredPitch_, sample, pitchSamples_);
                ++pitchSamples_;
                hasMeasuredPitch_ = true;
                invertYDetected_ = invertedY;
                stillMouseStreak_ = 0;
                cameraStillDuringMouse_ = false;
            }
        }
    }
}

bool CameraTracker::computeTargetCamera(const CameraConstants& rendered, int32_t pendingDx, int32_t pendingDy,
                                        const WarpConfig& cfg, CameraConstants& outTarget, float& outYawDeg,
                                        float& outPitchDeg, WarpPauseReason& outPauseReason) const
{
    outYawDeg = 0.0f;
    outPitchDeg = 0.0f;
    outPauseReason = WarpPauseReason::None;

    if (!cfg.enabled)
    {
        outPauseReason = WarpPauseReason::Disabled;
        return false;
    }

    if (!rendered.valid)
    {
        outPauseReason = WarpPauseReason::NoCameraConstants;
        return false;
    }

    float yawSens = cfg.sensitivityYawDegPerCount;
    float pitchSens = cfg.sensitivityPitchDegPerCount;
    bool invertY = cfg.invertY;
    bool stillPause = false;

    {
        std::scoped_lock lock(mutex_);
        if (cfg.autoSensitivity)
        {
            if (hasMeasuredYaw_)
                yawSens = measuredYaw_;
            if (hasMeasuredPitch_)
            {
                pitchSens = measuredPitch_;
                invertY = invertYDetected_;
            }
        }
        stillPause = cfg.skipWhenCameraStill && cameraStillDuringMouse_;
    }

    if (stillPause)
    {
        outPauseReason = WarpPauseReason::CameraStillDuringMouse;
        return false;
    }

    const float scale = std::clamp(cfg.latencyReduction, 0.0f, 1.0f);
    float rawYawDeg = static_cast<float>(pendingDx) * yawSens * scale;
    const float pitchSign = invertY ? 1.0f : -1.0f;
    float rawPitchDeg = static_cast<float>(pendingDy) * pitchSens * pitchSign * scale;

    const float maxAngle = std::clamp(cfg.maxAngleDeg, 0.5f, 45.0f);
    const float totalDeg = std::sqrt(rawYawDeg * rawYawDeg + rawPitchDeg * rawPitchDeg);
    if (totalDeg > maxAngle && totalDeg > 1e-6f)
    {
        const float clampScale = maxAngle / totalDeg;
        rawYawDeg *= clampScale;
        rawPitchDeg *= clampScale;
    }

    outYawDeg = rawYawDeg;
    outPitchDeg = rawPitchDeg;

    outTarget = rendered;
    Vec3 newRight {}, newUp {}, newFwd {};
    math::rotateCameraBasis(rendered.right, rendered.up, rendered.fwd, math::degToRad(rawYawDeg),
                            math::degToRad(rawPitchDeg), newRight, newUp, newFwd);
    outTarget.right = newRight;
    outTarget.up = newUp;
    outTarget.fwd = newFwd;
    outTarget.worldToView = math::buildWorldToView(rendered.pos, newRight, newUp, newFwd);
    return true;
}

bool CameraTracker::isPausedDueToStillCamera() const
{
    std::scoped_lock lock(mutex_);
    return cameraStillDuringMouse_;
}

float CameraTracker::measuredYawDegPerCount() const
{
    std::scoped_lock lock(mutex_);
    return measuredYaw_;
}

float CameraTracker::measuredPitchDegPerCount() const
{
    std::scoped_lock lock(mutex_);
    return measuredPitch_;
}

bool CameraTracker::detectedInvertY() const
{
    std::scoped_lock lock(mutex_);
    return invertYDetected_;
}

} // namespace reflex2
