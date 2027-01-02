#include "reflex2/camera_tracker.h"

#include "reflex2/math.h"

#include <algorithm>
#include <cmath>

namespace reflex2
{

namespace
{

constexpr float kMinCalibrationAngleDeg = 0.05f;
constexpr float kMaxStillAngleDeg = 0.04f;
constexpr uint32_t kStillFramesToPause = 3u;
constexpr float kMinStillMouseAccum = 16.0f;
constexpr float kMinStillExpectedDeg = 0.85f;
constexpr float kStillAccumDecay = 0.85f;
constexpr float kPitchClampGuardDeg = 80.0f;

float maxCalibrationDeltaDeg(uint64_t dtUs)
{
    // Default 16.67 ms (60 FPS) -> 25 deg; scale up to 60 deg for 30-45 FPS flicks
    // while staying well below the 75.5 deg camera-cut/teleport threshold.
    const float dtSec = (dtUs > 0ull) ? (static_cast<float>(dtUs) * 1e-6f) : (1.0f / 60.0f);
    return std::clamp(dtSec * 1500.0f, 25.0f, 60.0f);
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
    simEndRing_.fill(SimStartEntry {});
    simEndWriteIndex_ = 0;
    simEndCount_ = 0;
    simEndObserved_ = false;
    resetInputAnchorPhaseLocked();
    hasCachedPhaseByMult_.fill(false);
    cachedPhaseByMult_.fill(InputAnchorPhase::SimStart);
    currentPhaseMult_ = 1u;
    fovBuckets_.fill(FovBucket {});
    activeBucket_ = 0;
    bucketTick_ = 0;
    stableFovRefRad_ = 0.0f;
    prevAngleFovRad_ = 0.0f;
    fovStableFrames_ = 0;
    fovScaleExponent_ = 1.0f;
    resetPivotLocked();
    resetLinearVelocityLocked();
    worldUpHint_ = Vec3 {};
    hasWorldUpHint_ = false;
    worldUpVotesY_ = 0;
    worldUpVotesZ_ = 0;
    lastWorldUpFrameId_ = 0;
    hasLastWorldUpFrameId_ = false;
    stillMouseFrames_ = 0;
    stillMouseAccum_ = 0.0f;
    stillExpectedDegAccum_ = 0.0f;
    cameraStillDuringMouse_ = false;
    externalCursorVisible_ = false;
    rollDiffActive_ = false;
}

void CameraTracker::resetInputAnchorPhaseLocked()
{
    phaseWindow_.fill(InputPhaseSample {});
    phaseNext_ = 0;
    phaseCount_ = 0;
    inputAnchorPhase_ = InputAnchorPhase::SimStart;
    inputPhaseLocked_ = false;
    samplesSincePhaseChange_ = 0;
    inputPhaseCorrStart_ = 0.0f;
    inputPhaseCorrEnd_ = 0.0f;
    inputPhaseCorrPrevStart_ = 0.0f;
    inputPhaseCorrPrevMid_ = 0.0f;
    inputPhaseCorrPrev2_ = 0.0f;
}

void CameraTracker::resetInputAnchorPhase()
{
    std::scoped_lock lock(mutex_);
    resetInputAnchorPhaseLocked();
}

void CameraTracker::switchInputAnchorPhaseMultiplier(uint32_t multiplier)
{
    const uint32_t clamped = (multiplier == 0u) ? 1u : (std::min) (multiplier, kMaxPhaseCacheMultiplier);
    std::scoped_lock lock(mutex_);
    if (clamped == currentPhaseMult_)
        return;

    if (inputPhaseLocked_)
    {
        cachedPhaseByMult_[currentPhaseMult_] = inputAnchorPhase_;
        hasCachedPhaseByMult_[currentPhaseMult_] = true;
    }

    resetInputAnchorPhaseLocked();
    currentPhaseMult_ = clamped;

    if (hasCachedPhaseByMult_[clamped])
    {
        inputAnchorPhase_ = cachedPhaseByMult_[clamped];
        inputPhaseLocked_ = true;
        // Allow switching immediately once a full switch window of fresh samples disagrees.
        samplesSincePhaseChange_ = kInputPhaseMinSwitchSamples;
    }
}

void CameraTracker::switchInputAnchorPhaseMode(bool fgActive) { switchInputAnchorPhaseMultiplier(fgActive ? 2u : 1u); }

void CameraTracker::recordCamera(const CameraConstants& cam)
{
    if (!cam.valid)
        return;

    std::scoped_lock lock(mutex_);
    updateWorldUpHintLocked(cam);
    ring_[writeIndex_] = cam;
    writeIndex_ = (writeIndex_ + 1) % kRingSize;
    if (count_ < kRingSize)
        ++count_;
}

void CameraTracker::recordSimulationStart(uint32_t frameId, uint64_t timestampUs, int64_t mouseX, int64_t mouseY,
                                          bool hasMouse, uint64_t mouseSeq, uint64_t travelX, uint64_t travelY)
{
    if (timestampUs == 0)
        return;

    std::scoped_lock lock(mutex_);
    for (size_t i = 0; i < simStartCount_; ++i)
    {
        const size_t idx = (simStartWriteIndex_ + kSimStartRingSize - 1 - i) % kSimStartRingSize;
        if (simStartRing_[idx].valid && simStartRing_[idx].frameId == frameId)
            return;
    }

    simStartRing_[simStartWriteIndex_] =
        SimStartEntry { frameId, timestampUs, mouseX, mouseY, mouseSeq, travelX, travelY, hasMouse, true };
    simStartWriteIndex_ = (simStartWriteIndex_ + 1) % kSimStartRingSize;
    if (simStartCount_ < kSimStartRingSize)
        ++simStartCount_;
}

bool CameraTracker::findSimulationStart(uint32_t frameId, uint64_t& outTimestampUs, int64_t* outMouseX,
                                        int64_t* outMouseY, bool* outHasMouse, uint64_t* outMouseSeq,
                                        uint64_t* outTravelX, uint64_t* outTravelY) const
{
    outTimestampUs = 0;
    if (outMouseX)
        *outMouseX = 0;
    if (outMouseY)
        *outMouseY = 0;
    if (outHasMouse)
        *outHasMouse = false;
    if (outMouseSeq)
        *outMouseSeq = 0;
    if (outTravelX)
        *outTravelX = 0;
    if (outTravelY)
        *outTravelY = 0;

    std::scoped_lock lock(mutex_);
    for (size_t i = 0; i < simStartCount_; ++i)
    {
        const size_t idx = (simStartWriteIndex_ + kSimStartRingSize - 1 - i) % kSimStartRingSize;
        if (simStartRing_[idx].valid && simStartRing_[idx].frameId == frameId)
        {
            outTimestampUs = simStartRing_[idx].timestampUs;
            if (outMouseX)
                *outMouseX = simStartRing_[idx].mouseX;
            if (outMouseY)
                *outMouseY = simStartRing_[idx].mouseY;
            if (outHasMouse)
                *outHasMouse = simStartRing_[idx].hasMouse;
            if (outMouseSeq)
                *outMouseSeq = simStartRing_[idx].mouseSeq;
            if (outTravelX)
                *outTravelX = simStartRing_[idx].travelX;
            if (outTravelY)
                *outTravelY = simStartRing_[idx].travelY;
            return true;
        }
    }
    return false;
}

void CameraTracker::recordSimulationEnd(uint32_t frameId, uint64_t timestampUs, int64_t mouseX, int64_t mouseY,
                                        bool hasMouse, uint64_t mouseSeq, uint64_t travelX, uint64_t travelY)
{
    if (timestampUs == 0)
        return;

    std::scoped_lock lock(mutex_);
    simEndObserved_ = true;

    for (size_t i = 0; i < simEndCount_; ++i)
    {
        const size_t idx = (simEndWriteIndex_ + kSimStartRingSize - 1 - i) % kSimStartRingSize;
        if (simEndRing_[idx].valid && simEndRing_[idx].frameId == frameId)
            return;
    }

    simEndRing_[simEndWriteIndex_] =
        SimStartEntry { frameId, timestampUs, mouseX, mouseY, mouseSeq, travelX, travelY, hasMouse, true };
    simEndWriteIndex_ = (simEndWriteIndex_ + 1) % kSimStartRingSize;
    if (simEndCount_ < kSimStartRingSize)
        ++simEndCount_;
}

bool CameraTracker::findSimulationEnd(uint32_t frameId, uint64_t& outTimestampUs, int64_t* outMouseX,
                                      int64_t* outMouseY, bool* outHasMouse, uint64_t* outMouseSeq,
                                      uint64_t* outTravelX, uint64_t* outTravelY) const
{
    outTimestampUs = 0;
    if (outMouseX)
        *outMouseX = 0;
    if (outMouseY)
        *outMouseY = 0;
    if (outHasMouse)
        *outHasMouse = false;
    if (outMouseSeq)
        *outMouseSeq = 0;
    if (outTravelX)
        *outTravelX = 0;
    if (outTravelY)
        *outTravelY = 0;

    std::scoped_lock lock(mutex_);
    for (size_t i = 0; i < simEndCount_; ++i)
    {
        const size_t idx = (simEndWriteIndex_ + kSimStartRingSize - 1 - i) % kSimStartRingSize;
        if (simEndRing_[idx].valid && simEndRing_[idx].frameId == frameId)
        {
            outTimestampUs = simEndRing_[idx].timestampUs;
            if (outMouseX)
                *outMouseX = simEndRing_[idx].mouseX;
            if (outMouseY)
                *outMouseY = simEndRing_[idx].mouseY;
            if (outHasMouse)
                *outHasMouse = simEndRing_[idx].hasMouse;
            if (outMouseSeq)
                *outMouseSeq = simEndRing_[idx].mouseSeq;
            if (outTravelX)
                *outTravelX = simEndRing_[idx].travelX;
            if (outTravelY)
                *outTravelY = simEndRing_[idx].travelY;
            return true;
        }
    }
    return false;
}

bool CameraTracker::extractCameraDeltaDeg(const CameraConstants& prevCam, const CameraConstants& curCam,
                                          float& outYawDeg, float& outPitchDeg) const
{
    outYawDeg = 0.0f;
    outPitchDeg = 0.0f;
    if (!prevCam.valid || !curCam.valid)
        return false;

    const bool validPrevFov = isValidFovYRad(prevCam.fovYRad);
    const bool validCurFov = isValidFovYRad(curCam.fovYRad);
    if (validPrevFov && validCurFov && std::fabs(curCam.fovYRad - prevCam.fovYRad) > 1e-3f)
        return false;

    if (curCam.timestampUs > prevCam.timestampUs && (curCam.timestampUs - prevCam.timestampUs) > 100000ull)
        return false;

    const Vec3 prevFwd = math::vec3Normalize(prevCam.fwd);
    const Vec3 curFwd = math::vec3Normalize(curCam.fwd);
    if (math::vec3Dot(curFwd, prevFwd) <= 0.25f)
        return false;

    Vec3 hint {};
    bool hasHint = false;
    {
        std::scoped_lock lock(mutex_);
        hint = worldUpHint_;
        hasHint = hasWorldUpHint_;
    }

    float yawRad = 0.0f;
    float pitchRad = 0.0f;
    math::extractCameraDeltaAngles(prevCam.right, prevCam.up, prevCam.fwd, curCam.right, curCam.up, curCam.fwd, yawRad,
                                   pitchRad, hasHint ? &hint : nullptr);
    const float yawDeg = math::radToDeg(yawRad);
    const float pitchDeg = math::radToDeg(pitchRad);
    const uint64_t dtUs =
        (curCam.timestampUs > prevCam.timestampUs) ? (curCam.timestampUs - prevCam.timestampUs) : 0ull;
    const float maxDeltaDeg = maxCalibrationDeltaDeg(dtUs);
    if (!std::isfinite(yawDeg) || !std::isfinite(pitchDeg) || std::fabs(yawDeg) > maxDeltaDeg ||
        std::fabs(pitchDeg) > maxDeltaDeg)
        return false;

    outYawDeg = yawDeg;
    outPitchDeg = pitchDeg;
    return true;
}

void CameraTracker::observeInputPhaseSample(float yawDeg, float pitchDeg, int32_t dStartX, int32_t dStartY,
                                            bool hasStart, int32_t dEndX, int32_t dEndY, bool hasEnd,
                                            int32_t dPrevStartX, int32_t dPrevStartY, bool hasPrevStart,
                                            int32_t dPrev2StartX, int32_t dPrev2StartY, bool hasPrev2Start)
{
    if (!std::isfinite(yawDeg) || !std::isfinite(pitchDeg) || std::fabs(yawDeg) > 60.0f || std::fabs(pitchDeg) > 60.0f)
        return;

    std::scoped_lock lock(mutex_);
    if (hasEnd)
        simEndObserved_ = true;

    if (cameraStillDuringMouse_ || (pauseOnVisibleCursor_ && externalCursorVisible_) || !hasStart ||
        (!hasEnd && !hasPrevStart))
        return;

    const bool diffStartEnd = hasEnd && ((std::abs(dEndX - dStartX) >= 2) || (std::abs(dEndY - dStartY) >= 2));
    const bool diffStartPrev =
        hasPrevStart && ((std::abs(dStartX - dPrevStartX) >= 2) || (std::abs(dStartY - dPrevStartY) >= 2));
    const bool diffEndPrev =
        hasEnd && hasPrevStart && ((std::abs(dEndX - dPrevStartX) >= 2) || (std::abs(dEndY - dPrevStartY) >= 2));
    const bool diffPrevPrev2 =
        hasPrevStart && hasPrev2Start &&
        ((std::abs(dPrevStartX - dPrev2StartX) >= 2) || (std::abs(dPrevStartY - dPrev2StartY) >= 2));
    if (!diffStartEnd && !diffStartPrev && !diffEndPrev && !diffPrevPrev2)
        return;

    const bool camTurned = (std::fabs(yawDeg) >= 0.04f) || (std::fabs(pitchDeg) >= 0.04f);
    const bool anyMotion = (std::abs(dStartX) >= 4) || (std::abs(dStartY) >= 4) ||
                           (hasEnd && ((std::abs(dEndX) >= 4) || (std::abs(dEndY) >= 4))) ||
                           (hasPrevStart && ((std::abs(dPrevStartX) >= 4) || (std::abs(dPrevStartY) >= 4))) ||
                           (hasPrev2Start && ((std::abs(dPrev2StartX) >= 4) || (std::abs(dPrev2StartY) >= 4)));
    if (!camTurned && !anyMotion)
        return;

    phaseWindow_[phaseNext_] =
        InputPhaseSample { yawDeg,      pitchDeg,     dStartX,      dStartY, dEndX,        dEndY,        dPrevStartX,
                           dPrevStartY, dPrev2StartX, dPrev2StartY, hasEnd,  hasPrevStart, hasPrev2Start };
    phaseNext_ = (phaseNext_ + 1u) % kInputPhaseWindowSize;
    phaseCount_ = std::min(kInputPhaseWindowSize, phaseCount_ + 1u);
    if (inputPhaseLocked_ && samplesSincePhaseChange_ < 100000u)
        ++samplesSincePhaseChange_;

    const auto computeCandidateCorr = [&](auto getMx, auto getMy, bool requireEnd, bool requirePrev, bool requirePrev2,
                                          size_t& outUsedCount, double& outAcRatio) -> float
    {
        double sumYaw = 0.0;
        double sumPitch = 0.0;
        double sumMx = 0.0;
        double sumMy = 0.0;
        double sumYaw2 = 0.0;
        double sumPitch2 = 0.0;
        double sumMx2 = 0.0;
        double sumMy2 = 0.0;
        double sumYawMx = 0.0;
        double sumPitchMy = 0.0;
        size_t used = 0;

        for (size_t i = 0; i < phaseCount_; ++i)
        {
            const InputPhaseSample& s = phaseWindow_[i];
            if (requireEnd && !s.hasEnd)
                continue;
            if (requirePrev && !s.hasPrevStart)
                continue;
            if (requirePrev2 && !s.hasPrev2Start)
                continue;
            const double yaw = static_cast<double>(s.yawDeg);
            const double pitch = static_cast<double>(s.pitchDeg);
            const double mx = static_cast<double>(getMx(s));
            const double my = static_cast<double>(getMy(s));
            sumYaw += yaw;
            sumPitch += pitch;
            sumMx += mx;
            sumMy += my;
            sumYaw2 += yaw * yaw;
            sumPitch2 += pitch * pitch;
            sumMx2 += mx * mx;
            sumMy2 += my * my;
            sumYawMx += yaw * mx;
            sumPitchMy += pitch * my;
            ++used;
        }
        outUsedCount = used;
        outAcRatio = 0.0;
        if (used == 0u)
            return 0.0f;

        const double invN = 1.0 / static_cast<double>(used);
        const double varYaw = std::max(0.0, sumYaw2 - sumYaw * sumYaw * invN);
        const double varPitch = std::max(0.0, sumPitch2 - sumPitch * sumPitch * invN);
        const double covYawMx = sumYawMx - sumYaw * sumMx * invN;
        const double covPitchMy = sumPitchMy - sumPitch * sumMy * invN;

        const double totalEnergy = sumYaw2 + sumPitch2;
        if (totalEnergy > 1e-6)
            outAcRatio = std::sqrt(std::clamp((varYaw + varPitch) / totalEnergy, 0.0, 1.0));

        double num = 0.0;
        double den = 0.0;
        if (sumYaw2 > 1e-4)
        {
            const double wYaw = std::sqrt(sumYaw2);
            double rYaw = (sumMx2 > 1e-2) ? (std::fabs(sumYawMx) / std::sqrt(sumYaw2 * sumMx2)) : 0.0;
            // Reject candidates whose AC fluctuations oppose their DC sign (anti-phase lag).
            if (varYaw > 0.05 * sumYaw2 && (sumYawMx * covYawMx) < -1e-6)
                rYaw = 0.0;
            num += wYaw * rYaw;
            den += wYaw;
        }
        if (sumPitch2 > 1e-4)
        {
            const double wPitch = std::sqrt(sumPitch2);
            double rPitch = (sumMy2 > 1e-2) ? (std::fabs(sumPitchMy) / std::sqrt(sumPitch2 * sumMy2)) : 0.0;
            if (varPitch > 0.05 * sumPitch2 && (sumPitchMy * covPitchMy) < -1e-6)
                rPitch = 0.0;
            num += wPitch * rPitch;
            den += wPitch;
        }
        if (den <= 1e-6)
            return 0.0f;
        return static_cast<float>(std::clamp(num / den, 0.0, 1.0));
    };

    size_t startCount = 0;
    size_t endCount = 0;
    size_t prevCount = 0;
    size_t prevMidCount = 0;
    size_t prev2Count = 0;
    double acRatioStart = 0.0;
    double acRatioEnd = 0.0;
    double acRatioPrev = 0.0;
    double acRatioPrevMid = 0.0;
    double acRatioPrev2 = 0.0;
    inputPhaseCorrStart_ =
        computeCandidateCorr([](const InputPhaseSample& s) { return s.dStartX; }, [](const InputPhaseSample& s)
                             { return s.dStartY; }, false, false, false, startCount, acRatioStart);
    inputPhaseCorrEnd_ =
        computeCandidateCorr([](const InputPhaseSample& s) { return s.dEndX; }, [](const InputPhaseSample& s)
                             { return s.dEndY; }, true, false, false, endCount, acRatioEnd);
    inputPhaseCorrPrevStart_ =
        computeCandidateCorr([](const InputPhaseSample& s) { return s.dPrevStartX; }, [](const InputPhaseSample& s)
                             { return s.dPrevStartY; }, false, true, false, prevCount, acRatioPrev);
    inputPhaseCorrPrevMid_ = computeCandidateCorr(
        [](const InputPhaseSample& s)
        { return 0.5 * (static_cast<double>(s.dPrevStartX) + static_cast<double>(s.dPrev2StartX)); },
        [](const InputPhaseSample& s)
        { return 0.5 * (static_cast<double>(s.dPrevStartY) + static_cast<double>(s.dPrev2StartY)); }, false, true, true,
        prevMidCount, acRatioPrevMid);
    inputPhaseCorrPrev2_ =
        computeCandidateCorr([](const InputPhaseSample& s) { return s.dPrev2StartX; }, [](const InputPhaseSample& s)
                             { return s.dPrev2StartY; }, false, true, true, prev2Count, acRatioPrev2);
    (void) startCount;
    (void) prevMidCount;

    constexpr float kMinBestCorr = 0.70f;
    constexpr float kLockMargin = 0.05f;
    constexpr float kSwitchMargin = 0.08f;
    constexpr float kMinSwitchAbsMargin = 0.04f;
    // Require meaningful speed modulation (start/stop, ramp, or reversal) before locking/switching
    // so steady unidirectional turns with tiny jitter cannot false-lock onto an arbitrary lag.
    constexpr double kMinAcModulationRatio = 0.30;

    const float corrs[5] = {
        inputPhaseCorrStart_,
        (endCount >= kInputPhaseMinLockSamples) ? inputPhaseCorrEnd_ : 0.0f,
        (prevCount >= kInputPhaseMinLockSamples) ? inputPhaseCorrPrevStart_ : 0.0f,
        (prev2Count >= kInputPhaseMinLockSamples) ? inputPhaseCorrPrevMid_ : 0.0f,
        (prev2Count >= kInputPhaseMinLockSamples) ? inputPhaseCorrPrev2_ : 0.0f,
    };
    const double acRatios[5] = { acRatioStart, acRatioEnd, acRatioPrev, acRatioPrevMid, acRatioPrev2 };

    size_t bestIdx = 0;
    for (size_t i = 1; i < 5; ++i)
    {
        if (corrs[i] > corrs[bestIdx])
            bestIdx = i;
    }

    float secondBest = 0.0f;
    for (size_t i = 0; i < 5; ++i)
    {
        if (i != bestIdx)
            secondBest = std::max(secondBest, corrs[i]);
    }

    const auto hasMargin = [](float cHi, float cLo, float linearMargin, float minErrRatio,
                              float minAbsMargin = 0.0f) -> bool
    {
        if ((cHi - cLo) >= linearMargin)
            return true;
        if (cHi >= 0.96f && (cHi - cLo) >= minAbsMargin && (1.0f - cLo) >= minErrRatio * (std::max) (1e-4f, 1.0f - cHi))
            return true;
        return false;
    };

    const float bestCorr = corrs[bestIdx];
    const bool hasModulation = acRatios[bestIdx] >= kMinAcModulationRatio;
    if (!inputPhaseLocked_)
    {
        if (phaseCount_ >= kInputPhaseMinLockSamples && hasModulation && bestCorr >= kMinBestCorr &&
            hasMargin(bestCorr, secondBest, kLockMargin, 2.2f))
        {
            inputAnchorPhase_ = static_cast<InputAnchorPhase>(bestIdx);
            inputPhaseLocked_ = true;
            samplesSincePhaseChange_ = 0;
        }
        else
        {
            inputAnchorPhase_ = InputAnchorPhase::SimStart;
        }
    }
    else
    {
        const size_t curIdx = static_cast<size_t>(inputAnchorPhase_);
        const bool eligible = ((bestIdx != 1u) || (endCount >= kInputPhaseMinSwitchSamples)) &&
                              ((bestIdx != 2u) || (prevCount >= kInputPhaseMinSwitchSamples)) &&
                              ((bestIdx != 3u && bestIdx != 4u) || (prev2Count >= kInputPhaseMinSwitchSamples));
        if (phaseCount_ >= kInputPhaseMinSwitchSamples && samplesSincePhaseChange_ >= kInputPhaseMinSwitchSamples &&
            bestIdx != curIdx && eligible && hasModulation && bestCorr >= kMinBestCorr &&
            hasMargin(bestCorr, corrs[curIdx], kSwitchMargin, 2.5f, kMinSwitchAbsMargin) &&
            hasMargin(bestCorr, secondBest, kLockMargin, 2.0f))
        {
            inputAnchorPhase_ = static_cast<InputAnchorPhase>(bestIdx);
            samplesSincePhaseChange_ = 0;
        }
    }
}

InputAnchorPhase CameraTracker::detectedInputAnchorPhase() const
{
    std::scoped_lock lock(mutex_);
    return inputAnchorPhase_;
}

bool CameraTracker::isInputAnchorPhaseLocked() const
{
    std::scoped_lock lock(mutex_);
    return inputPhaseLocked_;
}

void CameraTracker::inputPhaseCorrelations(float& outStart, float& outEnd, float& outPrevStart) const
{
    std::scoped_lock lock(mutex_);
    outStart = inputPhaseCorrStart_;
    outEnd = inputPhaseCorrEnd_;
    outPrevStart = inputPhaseCorrPrevStart_;
}

void CameraTracker::inputPhaseCorrelations(float& outStart, float& outEnd, float& outPrevStart, float& outPrevMidStart,
                                           float& outPrev2Start) const
{
    std::scoped_lock lock(mutex_);
    outStart = inputPhaseCorrStart_;
    outEnd = inputPhaseCorrEnd_;
    outPrevStart = inputPhaseCorrPrevStart_;
    outPrevMidStart = inputPhaseCorrPrevMid_;
    outPrev2Start = inputPhaseCorrPrev2_;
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

bool CameraTracker::findCameraPair(uint32_t frameId, CameraConstants& outPrev, CameraConstants& outCur) const
{
    if (frameId == 0)
        return false;

    std::scoped_lock lock(mutex_);
    bool foundPrev = false;
    bool foundCur = false;
    const uint32_t prevFrameId = frameId - 1u;

    for (size_t i = 0; i < count_; ++i)
    {
        const size_t idx = (writeIndex_ + kRingSize - 1 - i) % kRingSize;
        if (!ring_[idx].valid)
            continue;
        if (!foundCur && ring_[idx].frameId == frameId)
        {
            outCur = ring_[idx];
            foundCur = true;
        }
        else if (!foundPrev && ring_[idx].frameId == prevFrameId)
        {
            outPrev = ring_[idx];
            foundPrev = true;
        }
        if (foundCur && foundPrev)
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

float CameraTracker::axisConfidence(const AxisCalib& axis)
{
    if (axis.known && axis.trust >= kTrustOn)
        return 1.0f;
    const float trustFrac =
        (axis.known && axis.trust > 0) ? (static_cast<float>(axis.trust) / static_cast<float>(kTrustOn)) : 0.0f;
    if (axis.hasLastGood && !axis.contradicted)
        return std::max(0.5f, trustFrac);
    return trustFrac;
}

float CameraTracker::axisEffectivePerCount(const AxisCalib& axis)
{
    if (axis.known && axis.trust > 0)
        return axis.perCount;
    if (axis.hasLastGood && !axis.contradicted)
        return axis.lastGoodPerCount;
    if (axis.known)
        return axis.perCount;
    return 0.0f;
}

bool CameraTracker::axisUsable(const AxisCalib& axis)
{
    if (axis.known && axis.trust >= kTrustOn)
        return true;
    return axis.hasLastGood && !axis.contradicted;
}

namespace
{

void resetStretch(auto& axis)
{
    axis.stretchCounts = 0;
    axis.stretchTravel = 0;
    axis.stretchAngleDeg = 0.0f;
    axis.stretchFrames = 0;
}

void resetIrlsAndAccel(auto& axis)
{
    axis.irlsPerCount = 0.0f;
    axis.irlsWeight = 0.0f;
    axis.hasIrls = false;
    axis.speedSumW = 0.0f;
    axis.speedSumX = 0.0f;
    axis.speedSumY = 0.0f;
    axis.speedSumXX = 0.0f;
    axis.speedSumXY = 0.0f;
    axis.speedSumYY = 0.0f;
    axis.accelK0 = 0.0f;
    axis.accelK1 = 0.0f;
    axis.accelActive = false;
    axis.bootstrapSignLocked = false;
    axis.seededFromProfile = false;
}

void pushCalibrationSample(auto& axis, float sample, int32_t absCounts = 20, uint64_t dtUs = 16667ull)
{
    if (!std::isfinite(sample) || std::fabs(sample) < 0.0005f || std::fabs(sample) > 5.0f)
        return;

    // Update online Huber-IRLS fast estimator (lambda = 0.92 exponential forgetting).
    constexpr float kForget = 0.92f;
    const float baseW = static_cast<float>((std::min) (absCounts, 200));
    if (!axis.hasIrls)
    {
        axis.irlsPerCount = sample;
        axis.irlsWeight = baseW;
        axis.hasIrls = true;
    }
    else
    {
        const float delta = (std::max) (0.002f, 0.25f * std::fabs(axis.irlsPerCount));
        const float err = std::fabs(sample - axis.irlsPerCount);
        const float huberW = (err <= delta) ? 1.0f : (delta / err);
        const float decayedW = axis.irlsWeight * kForget;
        const float newW = baseW * huberW;
        const float totalW = decayedW + newW;
        if (totalW > 1e-6f)
        {
            axis.irlsPerCount = (axis.irlsPerCount * decayedW + sample * newW) / totalW;
            axis.irlsWeight = totalW;
        }
    }

    // Update optional 2-parameter mouse acceleration regression: |deg/count| = k0 + k1 * speed (counts/sec).
    if (dtUs >= 1000ull && dtUs <= 100000ull && absCounts >= 4)
    {
        const float speed = static_cast<float>(absCounts) / (static_cast<float>(dtUs) * 1e-6f);
        const float absSample = std::fabs(sample);
        if (std::isfinite(speed) && speed > 0.0f && speed < 500000.0f)
        {
            constexpr float kAccelForget = 0.96f;
            axis.speedSumW = axis.speedSumW * kAccelForget + 1.0f;
            axis.speedSumX = axis.speedSumX * kAccelForget + speed;
            axis.speedSumY = axis.speedSumY * kAccelForget + absSample;
            axis.speedSumXX = axis.speedSumXX * kAccelForget + speed * speed;
            axis.speedSumXY = axis.speedSumXY * kAccelForget + speed * absSample;
            axis.speedSumYY = axis.speedSumYY * kAccelForget + absSample * absSample;
            if (axis.speedSumW >= 10.0f)
            {
                const double w = axis.speedSumW;
                const double sxx = static_cast<double>(axis.speedSumXX) -
                                   static_cast<double>(axis.speedSumX) * static_cast<double>(axis.speedSumX) / w;
                const double syy = static_cast<double>(axis.speedSumYY) -
                                   static_cast<double>(axis.speedSumY) * static_cast<double>(axis.speedSumY) / w;
                const double sxy = static_cast<double>(axis.speedSumXY) -
                                   static_cast<double>(axis.speedSumX) * static_cast<double>(axis.speedSumY) / w;
                if (sxx > 1e6 && syy > 1e-7)
                {
                    const double r = sxy / std::sqrt(sxx * syy);
                    const double k1 = sxy / sxx;
                    const double k0 =
                        (static_cast<double>(axis.speedSumY) - k1 * static_cast<double>(axis.speedSumX)) / w;
                    if (r >= 0.80 && k1 > 1e-7 && k0 > 0.0005 && k0 < 5.0)
                    {
                        axis.accelK0 = static_cast<float>(k0);
                        axis.accelK1 = static_cast<float>(k1);
                        axis.accelActive = true;
                    }
                    else if (r < 0.55)
                    {
                        axis.accelActive = false;
                    }
                }
            }
        }
    }

    axis.window[axis.next] = sample;
    axis.next = (axis.next + 1) % CameraTracker::kCalibWindowSize;
    axis.count = (std::min) (CameraTracker::kCalibWindowSize, axis.count + 1);
    if (axis.count < 6)
        return;

    std::array<float, CameraTracker::kCalibWindowSize> sorted {};
    std::copy_n(axis.window.begin(), axis.count, sorted.begin());
    for (size_t i = 1; i < axis.count; ++i)
    {
        const float key = sorted[i];
        size_t j = i;
        while (j > 0 && sorted[j - 1] > key)
        {
            sorted[j] = sorted[j - 1];
            --j;
        }
        sorted[j] = key;
    }
    const float mid = sorted[axis.count / 2];
    int agree = 0;
    for (size_t i = 0; i < axis.count; ++i)
    {
        if (std::fabs(sorted[i] - mid) <= 0.25f * std::fabs(mid))
            ++agree;
    }

    if (std::fabs(mid) > 0.001f && agree * 10 >= static_cast<int>(axis.count) * 6)
    {
        if (axis.known && (axis.perCount * mid) > 0.0f)
        {
            // Damp updates strongly once locked and agreeing with the current estimate so
            // minor per-frame measurement noise does not swing locked sensitivity.
            const bool lockedStable = (axis.trust >= CameraTracker::kTrustOn) && !axis.contradicted &&
                                      (std::fabs(mid - axis.perCount) <= 0.10f * std::fabs(axis.perCount));
            const float alpha = lockedStable ? 0.015f : 0.25f;
            axis.perCount = axis.perCount * (1.0f - alpha) + mid * alpha;
        }
        else
        {
            axis.perCount = mid;
        }
        axis.known = true;
    }
}

} // namespace

float CameraTracker::computeHuberIrlsSlope(const float* samples, const uint32_t* weights, size_t count,
                                           float prevEstimate, float huberDelta)
{
    if (!samples || count == 0u)
        return prevEstimate;

    double est = (std::isfinite(prevEstimate) && std::fabs(prevEstimate) > 1e-6f) ? static_cast<double>(prevEstimate)
                                                                                  : static_cast<double>(samples[0]);
    const double delta = (std::isfinite(huberDelta) && huberDelta > 1e-5f) ? static_cast<double>(huberDelta) : 0.02;
    constexpr double kForget = 0.92;

    for (int iter = 0; iter < 5; ++iter)
    {
        double num = 0.0;
        double den = 0.0;
        for (size_t i = 0; i < count; ++i)
        {
            const double val = static_cast<double>(samples[i]);
            if (!std::isfinite(val))
                continue;
            const double baseW = weights ? static_cast<double>(weights[i]) : 1.0;
            if (baseW <= 0.0)
                continue;
            const double age = static_cast<double>(count - 1u - i);
            const double decay = std::pow(kForget, age);
            const double err = std::fabs(val - est);
            const double huberW = (err <= delta) ? 1.0 : (delta / err);
            const double w = baseW * decay * huberW;
            num += w * val;
            den += w;
        }
        if (den <= 1e-9)
            break;
        est = num / den;
    }
    return static_cast<float>(est);
}

void CameraTracker::updateAxis(AxisCalib& axis, int32_t counts, float angleDeg, uint64_t dtUs)
{
    if (counts == 0)
    {
        // Camera turned without mouse input (cutscene, vehicle, gamepad): allow bounded
        // ease-out coasting explained by recent lag residual before slashing trust.
        bool coastExplained = false;
        if (std::fabs(angleDeg) > 0.6f)
        {
            coastExplained = axis.known && (angleDeg * axis.easingResidualDeg) > 0.0f &&
                             std::fabs(angleDeg) <= std::fabs(axis.easingResidualDeg) * 1.35f + 0.35f;
            if (coastExplained)
            {
                if ((axis.easingResidualDeg > 0.0f && angleDeg >= axis.easingResidualDeg) ||
                    (axis.easingResidualDeg < 0.0f && angleDeg <= axis.easingResidualDeg))
                {
                    axis.easingResidualDeg = 0.0f;
                }
                else
                {
                    axis.easingResidualDeg -= angleDeg;
                    if (std::fabs(axis.easingResidualDeg) < 0.05f)
                        axis.easingResidualDeg = 0.0f;
                }
            }
            else
            {
                axis.easingResidualDeg = 0.0f;
                axis.trust = std::max(0, axis.trust - kTrustCut);
                axis.contradicted = true;
                axis.gainMismatchStreak = 0;
                axis.contradictionStreak = 0;
            }
        }
        else
        {
            coastExplained = true;
            axis.easingResidualDeg *= 0.5f;
            if (std::fabs(axis.easingResidualDeg) < 0.05f)
                axis.easingResidualDeg = 0.0f;
        }

        if (coastExplained && axis.stretchFrames > 0u && axis.stretchCounts != 0 &&
            (axis.stretchAngleDeg == 0.0f || (angleDeg * axis.stretchAngleDeg) > 0.0f))
        {
            axis.stretchAngleDeg += angleDeg;
            ++axis.stretchFrames;
            if (axis.stretchFrames > 16u)
                resetStretch(axis);
        }
        else
        {
            resetStretch(axis);
        }
        return;
    }

    bool trustCut = false;
    if (axis.known)
    {
        const float told = axis.perCount * static_cast<float>(counts);
        const float toldWithLag = told + axis.easingResidualDeg;
        const bool sameSignDirect = (angleDeg * told) > 0.0f;
        const bool sameSignLag = (angleDeg * toldWithLag) > 0.0f;
        const bool sameSign = sameSignDirect || sameSignLag;

        const float absPerCount = std::fabs(axis.perCount);
        const float absTold = std::fabs(told);
        const float absAngle = std::fabs(angleDeg);
        const float errDirect = std::fabs(angleDeg - told);
        const float tightDirect = 1.5f * absPerCount + 0.25f * absTold + 0.10f;
        const float looseDirect = 2.0f * absPerCount + 0.45f * absTold + 0.20f;

        // Compare residual-adjusted error against its own bounded tolerance so easingResidualDeg
        // can never inflate tightDirect and promote trust during real 4x-10x sensitivity drops.
        const float errLag = std::fabs(angleDeg - toldWithLag);
        const float boundedLagRef = std::min(std::fabs(toldWithLag), absTold * 2.0f + 1.5f);
        const float tightLag = 1.5f * absPerCount + 0.25f * boundedLagRef + 0.10f;
        const float looseLag = 2.0f * absPerCount + 0.45f * boundedLagRef + 0.20f;

        const bool isTight = (errDirect <= tightDirect) || (sameSignLag && errLag <= tightLag);
        const bool isLoose = sameSign && ((errDirect <= looseDirect) || (sameSignLag && errLag <= looseLag));

        const bool severeGainMismatch = !isTight && sameSignDirect && (absTold > 0.4f || absAngle > 0.4f) &&
                                        (absAngle < 0.55f * absTold || absAngle > 1.85f * absTold);
        if (isTight)
            axis.gainMismatchStreak = 0u;
        else if (severeGainMismatch)
            ++axis.gainMismatchStreak;
        else
            axis.gainMismatchStreak = 0u;

        const bool easeIn = sameSignDirect && axis.gainMismatchStreak <= 2u && absAngle <= absTold + tightDirect;
        const bool laggedCoast = !sameSignDirect && (angleDeg * axis.easingResidualDeg) > 0.0f &&
                                 absAngle <= std::fabs(axis.easingResidualDeg) * 1.35f + 0.35f;

        if (isTight)
        {
            axis.trust = std::min(kTrustMax, axis.trust + 1);
            axis.contradicted = false;
            axis.contradictionStreak = 0u;
            if (axis.trust >= kTrustOn)
            {
                axis.lastGoodPerCount = axis.perCount;
                axis.hasLastGood = true;
            }
        }
        else if (isLoose || easeIn || laggedCoast)
        {
            // Eased/accelerated cameras (e.g. 3rd-person): hold already-locked axes steady
            // without promoting untrusted axes.
            axis.contradictionStreak = 0u;
            if (axis.trust > kTrustOn)
                --axis.trust;
        }
        else if (sameSign && (axis.trust >= kTrustOn || (axis.hasLastGood && !axis.contradicted && axis.trust > 0)) &&
                 axis.gainMismatchStreak < 3u)
        {
            // Gentle 1-step decay on locked or retained same-sign eased outliers instead of instant drop-out.
            axis.contradictionStreak = 0u;
            --axis.trust;
        }
        else
        {
            axis.trust = std::max(0, axis.trust - kTrustCut);
            axis.easingResidualDeg = 0.0f;
            axis.contradicted = true;
            ++axis.contradictionStreak;
            resetStretch(axis);
            trustCut = true;
            if (axis.trust == 0 && (axis.contradictionStreak >= 3u || axis.gainMismatchStreak >= 3u))
            {
                // Sustained sensitivity change (including moderate 1.46x-1.85x DPI/sens shifts)
                // or sign flip (e.g. Invert-Y toggle): clear stale calibration state and immediately
                // admit this sample so the axis converges cleanly instead of deadlocking.
                axis.known = false;
                axis.hasLastGood = false;
                axis.lastGoodPerCount = 0.0f;
                axis.count = 0;
                axis.next = 0;
                axis.contradicted = false;
                axis.gainMismatchStreak = 0u;
                axis.contradictionStreak = 0u;
                resetIrlsAndAccel(axis);
                trustCut = false;
            }
        }

        if (!trustCut)
        {
            const float stallThreshold = std::max(0.05f, 0.1f * absTold);
            if (absAngle < stallThreshold)
            {
                axis.easingResidualDeg *= 0.5f;
                if (std::fabs(axis.easingResidualDeg) < 0.05f)
                    axis.easingResidualDeg = 0.0f;
            }
            else
            {
                const float nextRes = axis.easingResidualDeg + (told - angleDeg);
                if (sameSignDirect && absAngle > absTold && (nextRes * told) < 0.0f)
                    axis.easingResidualDeg = 0.0f;
                else
                    axis.easingResidualDeg = std::clamp(nextRes, -12.0f, 12.0f);
            }
        }
    }

    const int32_t absCounts = std::abs(counts);
    if (!trustCut)
    {
        if (absCounts >= 3 && std::fabs(angleDeg) >= kMinCalibrationAngleDeg && !axis.bootstrapSignLocked)
        {
            axis.bootstrapSign = ((angleDeg / static_cast<float>(counts)) >= 0.0f) ? 1.0f : -1.0f;
            axis.bootstrapSignLocked = true;
        }
        if (absCounts >= 6 && absCounts <= 4000 && std::fabs(angleDeg) >= kMinCalibrationAngleDeg)
            pushCalibrationSample(axis, angleDeg / static_cast<float>(counts), absCounts, dtUs);

        if (axis.stretchCounts != 0 && ((axis.stretchCounts > 0) != (counts > 0)))
            resetStretch(axis);
        axis.stretchCounts += counts;
        axis.stretchTravel += absCounts;
        axis.stretchAngleDeg += angleDeg;
        ++axis.stretchFrames;

        if (axis.stretchFrames >= 6u && std::abs(axis.stretchCounts) >= 30 &&
            std::abs(axis.stretchCounts) * 10 >= axis.stretchTravel * 8 && std::fabs(axis.stretchAngleDeg) >= 0.25f)
        {
            pushCalibrationSample(axis, axis.stretchAngleDeg / static_cast<float>(axis.stretchCounts),
                                  std::abs(axis.stretchCounts), dtUs * axis.stretchFrames);
            resetStretch(axis);
        }

        if (axis.known && axis.trust >= kTrustOn)
        {
            axis.lastGoodPerCount = axis.perCount;
            axis.hasLastGood = true;
            axis.contradicted = false;
        }
    }
}

void CameraTracker::updateWorldUpHintLocked(const CameraConstants& cam)
{
    if (!cam.valid)
        return;

    if (hasLastWorldUpFrameId_ && cam.frameId == lastWorldUpFrameId_)
        return;
    hasLastWorldUpFrameId_ = true;
    lastWorldUpFrameId_ = cam.frameId;

    const Vec3 r = math::vec3Normalize(cam.right);
    const Vec3 u = math::vec3Normalize(cam.up);
    const Vec3 f = math::vec3Normalize(cam.fwd);

    // Require a genuinely near-level camera (~<=15 deg pitch) so steep pitch (e.g. -70 deg
    // facing +Z in Y-up) cannot falsely vote for a horizontal axis as world-up.
    const bool zCand = (u.z > 0.965f && std::fabs(r.z) < 0.12f && std::fabs(f.z) < 0.26f && std::fabs(u.y) < 0.26f);
    const bool yCand = (u.y > 0.965f && std::fabs(r.y) < 0.12f && std::fabs(f.y) < 0.26f && std::fabs(u.z) < 0.26f);
    if (zCand == yCand)
        return;

    if (zCand)
    {
        worldUpVotesZ_ = std::min<uint32_t>(worldUpVotesZ_ + 1u, kMaxWorldUpVotes);
        if (worldUpVotesY_ > 0u)
            --worldUpVotesY_;
        if (worldUpVotesZ_ >= kWorldUpConfirmFrames && worldUpVotesZ_ >= worldUpVotesY_ + kWorldUpConfirmFrames)
        {
            worldUpHint_ = { 0.0f, 0.0f, 1.0f };
            hasWorldUpHint_ = true;
        }
    }
    else
    {
        worldUpVotesY_ = std::min<uint32_t>(worldUpVotesY_ + 1u, kMaxWorldUpVotes);
        if (worldUpVotesZ_ > 0u)
            --worldUpVotesZ_;
        if (worldUpVotesY_ >= kWorldUpConfirmFrames && worldUpVotesY_ >= worldUpVotesZ_ + kWorldUpConfirmFrames)
        {
            worldUpHint_ = { 0.0f, 1.0f, 0.0f };
            hasWorldUpHint_ = true;
        }
    }
}

bool CameraTracker::isValidFovYRad(float fovYRad)
{
    return std::isfinite(fovYRad) && fovYRad > 0.01f && fovYRad < 3.0f;
}

int CameraTracker::findFovBucketLocked(float fovYRad) const
{
    if (!isValidFovYRad(fovYRad))
        return static_cast<int>(activeBucket_);

    int bestIdx = -1;
    float bestDiff = kFovBucketTolRad;
    for (size_t i = 0; i < kFovBucketCount; ++i)
    {
        const FovBucket& b = fovBuckets_[i];
        if (!b.used || !b.hasFov)
            continue;
        const float diff = std::fabs(b.fovYRad - fovYRad);
        if (diff <= bestDiff)
        {
            bestDiff = diff;
            bestIdx = static_cast<int>(i);
        }
    }
    if (bestIdx >= 0)
        return bestIdx;

    const FovBucket& active = fovBuckets_[activeBucket_];
    if (active.used && !active.hasFov)
        return static_cast<int>(activeBucket_);
    if (!active.used)
        return static_cast<int>(activeBucket_);
    return -1;
}

CameraTracker::ResolvedAxisValue CameraTracker::resolveAxisCalibLocked(float fovYRad, bool isPitch) const
{
    const auto getAxis = [isPitch](const FovBucket& b) -> const AxisCalib& { return isPitch ? b.pitch : b.yaw; };
    const int exactIdx = findFovBucketLocked(fovYRad);

    int refIdx = -1;
    float refScale = 1.0f;
    if (isValidFovYRad(fovYRad))
    {
        float bestDiff = 100.0f;
        for (size_t i = 0; i < kFovBucketCount; ++i)
        {
            if (static_cast<int>(i) == exactIdx)
                continue;
            const FovBucket& b = fovBuckets_[i];
            if (!b.used || !b.hasFov)
                continue;
            if (!axisUsable(getAxis(b)))
                continue;
            const float diff = std::fabs(b.fovYRad - fovYRad);
            if (diff < bestDiff)
            {
                bestDiff = diff;
                refIdx = static_cast<int>(i);
            }
        }
        if (refIdx >= 0)
        {
            const float tanTarget = std::tan(fovYRad * 0.5f);
            const float tanRef = std::tan(fovBuckets_[static_cast<size_t>(refIdx)].fovYRad * 0.5f);
            if (tanRef > 1e-4f && tanTarget > 1e-4f)
            {
                const float rawRatio = tanTarget / tanRef;
                refScale = std::clamp(std::pow(rawRatio, fovScaleExponent_), 0.15f, 4.0f);
            }
            else
            {
                refScale = 1.0f;
            }
        }
    }

    if (exactIdx >= 0)
    {
        const FovBucket& exactBkt = fovBuckets_[static_cast<size_t>(exactIdx)];
        const AxisCalib& exact = getAxis(exactBkt);
        // Optional yaw -> pitch magnitude bootstrap once pitch sign is locked on the first clean vertical frame,
        // before pitch has accumulated direct calibration samples.
        if (isPitch && !exact.known && !exact.hasLastGood && !exact.contradicted && exact.bootstrapSignLocked &&
            axisUsable(exactBkt.yaw))
        {
            ResolvedAxisValue out {};
            out.perCount = exact.bootstrapSign * std::fabs(axisEffectivePerCount(exactBkt.yaw));
            out.confidence = axisConfidence(exactBkt.yaw) * 0.8f;
            out.trusted = false; // keep FG strictly gated on independent pitch trust
            out.usable = true;
            return out;
        }
        if (!isValidFovYRad(fovYRad) || axisUsable(exact) || exact.contradicted || refIdx < 0)
        {
            ResolvedAxisValue out {};
            out.perCount = axisEffectivePerCount(exact);
            out.confidence = axisConfidence(exact);
            out.trusted = exact.known && exact.trust >= kTrustOn;
            out.usable = axisUsable(exact);
            return out;
        }

        // Exact FOV bucket exists for this axis but is still warming up (frames 1..5 unknown or
        // frames 6..8 known with trust < kTrustOn): keep tan(fov/2)-scaled reference active and
        // smoothly blend into exact as trust ramps 0 -> kTrustOn so ADS never drops to 0% or kills pitch.
        const AxisCalib& ref = getAxis(fovBuckets_[static_cast<size_t>(refIdx)]);
        const float refPerCount = axisEffectivePerCount(ref) * refScale;
        const float refConf = axisConfidence(ref);
        ResolvedAxisValue out {};
        if (exact.known && exact.trust > 0 && exact.trust < kTrustOn)
        {
            const float blend = static_cast<float>(exact.trust) / static_cast<float>(kTrustOn);
            out.perCount = refPerCount * (1.0f - blend) + exact.perCount * blend;
        }
        else
        {
            out.perCount = refPerCount;
        }
        out.confidence = refConf;
        out.trusted = true;
        out.usable = true;
        return out;
    }

    if (refIdx >= 0)
    {
        const AxisCalib& ref = getAxis(fovBuckets_[static_cast<size_t>(refIdx)]);
        ResolvedAxisValue out {};
        out.perCount = axisEffectivePerCount(ref) * refScale;
        out.confidence = axisConfidence(ref);
        out.trusted = axisUsable(ref);
        out.usable = axisUsable(ref);
        return out;
    }

    return ResolvedAxisValue {};
}

size_t CameraTracker::selectFovBucketLocked(float fovYRad)
{
    if (!isValidFovYRad(fovYRad))
        return activeBucket_;

    const size_t prevActive = activeBucket_;
    int bestIdx = -1;
    float bestDiff = kFovBucketTolRad;
    for (size_t i = 0; i < kFovBucketCount; ++i)
    {
        const FovBucket& b = fovBuckets_[i];
        if (!b.used || !b.hasFov)
            continue;
        const float diff = std::fabs(b.fovYRad - fovYRad);
        if (diff <= bestDiff)
        {
            bestDiff = diff;
            bestIdx = static_cast<int>(i);
        }
    }

    if (bestIdx >= 0)
    {
        activeBucket_ = static_cast<size_t>(bestIdx);
        fovBuckets_[activeBucket_].lastUsedTick = ++bucketTick_;
    }
    else if (fovBuckets_[0].used && !fovBuckets_[0].hasFov)
    {
        // Claim an FOV-less calibration bucket (from updateCalibrationFromAngles) without losing it.
        fovBuckets_[0].hasFov = true;
        fovBuckets_[0].fovYRad = fovYRad;
        fovBuckets_[0].lastUsedTick = ++bucketTick_;
        activeBucket_ = 0;
    }
    else
    {
        size_t target = 0;
        bool foundEmpty = false;
        for (size_t i = 0; i < kFovBucketCount; ++i)
        {
            if (!fovBuckets_[i].used)
            {
                target = i;
                foundEmpty = true;
                break;
            }
        }
        if (!foundEmpty)
        {
            // Prefer evicting an untrusted/empty bucket before evicting a calibrated trusted bucket.
            bool foundUntrusted = false;
            uint64_t oldestUntrustedTick = UINT64_MAX;
            uint64_t oldestTick = fovBuckets_[0].lastUsedTick;
            size_t oldestAnyIdx = 0;
            for (size_t i = 0; i < kFovBucketCount; ++i)
            {
                const FovBucket& b = fovBuckets_[i];
                const bool trusted =
                    (b.yaw.known && b.yaw.trust >= kTrustOn) || (b.pitch.known && b.pitch.trust >= kTrustOn);
                if (!trusted && b.lastUsedTick < oldestUntrustedTick)
                {
                    oldestUntrustedTick = b.lastUsedTick;
                    target = i;
                    foundUntrusted = true;
                }
                if (b.lastUsedTick < oldestTick)
                {
                    oldestTick = b.lastUsedTick;
                    oldestAnyIdx = i;
                }
            }
            if (!foundUntrusted)
                target = oldestAnyIdx;
        }
        FovBucket& dst = fovBuckets_[target];
        dst = FovBucket {};
        dst.fovYRad = fovYRad;
        dst.lastUsedTick = ++bucketTick_;
        dst.hasFov = true;
        dst.used = true;
        activeBucket_ = target;
    }

    if (activeBucket_ != prevActive)
    {
        // Clear transient easing/stretch state on bucket switch while preserving learned calibration & trust.
        FovBucket& cur = fovBuckets_[activeBucket_];
        cur.yaw.easingResidualDeg = 0.0f;
        cur.pitch.easingResidualDeg = 0.0f;
        resetStretch(cur.yaw);
        resetStretch(cur.pitch);
    }
    return activeBucket_;
}

void CameraTracker::resetLinearVelocityLocked()
{
    linearVel_ = Vec3 {};
    linearVelDamp_ = 1.0f;
    hasLinearVel_ = false;
    linearVelTeleported_ = false;
    lastVelFrameId_ = 0;
    hasLastVelFrameId_ = false;
}

void CameraTracker::updateLinearVelocityLocked(const CameraConstants& prevCam, const CameraConstants& curCam)
{
    if (!prevCam.valid || !curCam.valid)
        return;
    if (hasLastVelFrameId_ && curCam.frameId == lastVelFrameId_)
        return;
    hasLastVelFrameId_ = true;
    lastVelFrameId_ = curCam.frameId;

    const Vec3 prevFwd = math::vec3Normalize(prevCam.fwd);
    const Vec3 curFwd = math::vec3Normalize(curCam.fwd);
    if (math::vec3Dot(prevFwd, curFwd) <= 0.25f)
    {
        linearVel_ = Vec3 {};
        linearVelDamp_ = 0.0f;
        hasLinearVel_ = false;
        linearVelTeleported_ = true;
        return;
    }

    uint64_t dtUs = 0;
    if (curCam.timestampUs > prevCam.timestampUs)
        dtUs = curCam.timestampUs - prevCam.timestampUs;
    else
        dtUs = 16667ull; // default 60 FPS when timestamps are unset

    if (dtUs < 500ull || dtUs > 100000ull)
    {
        linearVel_ = Vec3 {};
        linearVelDamp_ = 0.0f;
        hasLinearVel_ = false;
        return;
    }

    const float dtSec = static_cast<float>(dtUs) * 1e-6f;
    const Vec3 dP = math::vec3Sub(curCam.pos, prevCam.pos);
    const Vec3 rawVel = math::vec3Scale(dP, 1.0f / dtSec);
    const float rawSpeed = math::vec3Length(rawVel);
    if (!std::isfinite(rawSpeed) || rawSpeed > 80.0f)
    {
        linearVel_ = Vec3 {};
        linearVelDamp_ = 0.0f;
        hasLinearVel_ = false;
        linearVelTeleported_ = true;
        return;
    }

    linearVelTeleported_ = false;
    if (!hasLinearVel_)
    {
        linearVel_ = rawVel;
        linearVelDamp_ = 1.0f;
        hasLinearVel_ = true;
        return;
    }

    const float prevSpeed = math::vec3Length(linearVel_);
    if (prevSpeed > 0.5f && rawSpeed > 0.5f)
    {
        const float cosDir = math::vec3Dot(rawVel, linearVel_) / (rawSpeed * prevSpeed);
        if (cosDir < -0.25f)
        {
            // Sharp direction reversal (e.g. A/D jiggle-peek): damp strongly so parallax lead
            // never overshoots opposite to the player's new strafe direction.
            linearVelDamp_ = 0.2f;
            linearVel_ = math::vec3Scale(rawVel, 0.5f);
            return;
        }
        if (cosDir < 0.5f)
            linearVelDamp_ = std::max(0.4f, linearVelDamp_ * 0.7f);
        else
            linearVelDamp_ = std::min(1.0f, linearVelDamp_ + 0.2f);
    }
    else
    {
        linearVelDamp_ = std::min(1.0f, linearVelDamp_ + 0.25f);
    }

    constexpr float kVelAlpha = 0.45f;
    linearVel_ = math::vec3Add(math::vec3Scale(linearVel_, 1.0f - kVelAlpha), math::vec3Scale(rawVel, kVelAlpha));
}

void CameraTracker::resetPivotLocked()
{
    pivotWindow_.fill(0.0f);
    pivotNext_ = 0;
    pivotCount_ = 0;
    pivotMeters_ = 0.0f;
    pivotLateralWindow_.fill(0.0f);
    pivotLateralNext_ = 0;
    pivotLateralCount_ = 0;
    pivotLateralMeters_ = 0.0f;
    pivotVerticalWindow_.fill(0.0f);
    pivotVerticalNext_ = 0;
    pivotVerticalCount_ = 0;
    pivotVerticalMeters_ = 0.0f;
    pivotStationaryFrames_ = 0;
}

void CameraTracker::decayPivotWindowLocked(float keepFraction)
{
    const float k = std::clamp(keepFraction, 0.0f, 1.0f);
    const size_t keepCount = static_cast<size_t>(std::round(static_cast<float>(pivotCount_) * k));
    if (keepCount == 0u)
    {
        resetPivotLocked();
        return;
    }
    if (keepCount < pivotCount_)
    {
        std::array<float, kPivotWindowSize> kept {};
        for (size_t i = 0; i < keepCount; ++i)
            kept[i] = pivotWindow_[(pivotNext_ + kPivotWindowSize - keepCount + i) % kPivotWindowSize];
        pivotWindow_.fill(0.0f);
        std::copy_n(kept.begin(), keepCount, pivotWindow_.begin());
        pivotNext_ = keepCount % kPivotWindowSize;
        pivotCount_ = keepCount;
    }
    const size_t keepLatCount = static_cast<size_t>(std::round(static_cast<float>(pivotLateralCount_) * k));
    if (keepLatCount < pivotLateralCount_)
    {
        std::array<float, kPivotWindowSize> kept {};
        for (size_t i = 0; i < keepLatCount; ++i)
            kept[i] = pivotLateralWindow_[(pivotLateralNext_ + kPivotWindowSize - keepLatCount + i) % kPivotWindowSize];
        pivotLateralWindow_.fill(0.0f);
        std::copy_n(kept.begin(), keepLatCount, pivotLateralWindow_.begin());
        pivotLateralNext_ = keepLatCount % kPivotWindowSize;
        pivotLateralCount_ = keepLatCount;
    }
    const size_t keepVertCount = static_cast<size_t>(std::round(static_cast<float>(pivotVerticalCount_) * k));
    if (keepVertCount < pivotVerticalCount_)
    {
        std::array<float, kPivotWindowSize> kept {};
        for (size_t i = 0; i < keepVertCount; ++i)
            kept[i] =
                pivotVerticalWindow_[(pivotVerticalNext_ + kPivotWindowSize - keepVertCount + i) % kPivotWindowSize];
        pivotVerticalWindow_.fill(0.0f);
        std::copy_n(kept.begin(), keepVertCount, pivotVerticalWindow_.begin());
        pivotVerticalNext_ = keepVertCount % kPivotWindowSize;
        pivotVerticalCount_ = keepVertCount;
    }
}

void CameraTracker::updatePivot(const CameraConstants& prevCam, const CameraConstants& curCam)
{
    if (!prevCam.valid || !curCam.valid)
        return;

    if (prevCam.fovYRad > 0.0f && curCam.fovYRad > 0.0f)
    {
        const float fovDelta = std::fabs(curCam.fovYRad - prevCam.fovYRad);
        if (fovDelta > 0.02f)
        {
            std::scoped_lock lock(mutex_);
            resetPivotLocked();
            return;
        }
        if (fovDelta > 0.005f)
        {
            // Tolerate minor sprint/dynamic FOV wobble by gently decaying pivot history rather than wiping it.
            std::scoped_lock lock(mutex_);
            decayPivotWindowLocked(0.75f);
            return;
        }
    }

    if (curCam.timestampUs > prevCam.timestampUs && (curCam.timestampUs - prevCam.timestampUs) > 100000ull)
        return;

    const Vec3 prevFwd = math::vec3Normalize(prevCam.fwd);
    const Vec3 curFwd = math::vec3Normalize(curCam.fwd);
    const float fwdDot = math::vec3Dot(prevFwd, curFwd);
    if (fwdDot <= 0.25f)
    {
        std::scoped_lock lock(mutex_);
        resetPivotLocked();
        return;
    }

    const float turnDeg = math::radToDeg(std::acos(std::clamp(fwdDot, -1.0f, 1.0f)));
    if (turnDeg < 0.3f || turnDeg > 30.0f)
        return;

    // For an orbiting camera rotating around pos + D * fwd + S * right + H * up:
    //   prevPos - curPos ~= D * (curFwd - prevFwd) + S * (curRight - prevRight) + H * (curUp - prevUp)
    const Vec3 dP = math::vec3Sub(prevCam.pos, curCam.pos);
    const Vec3 dF = math::vec3Sub(curFwd, prevFwd);
    const float dP2 = math::vec3Dot(dP, dP);
    const float dF2 = math::vec3Dot(dF, dF);
    if (dF2 < 1e-6f)
        return;
    if (dP2 < 1e-6f)
    {
        std::scoped_lock lock(mutex_);
        if (++pivotStationaryFrames_ >= 5u)
            resetPivotLocked();
        return;
    }

    float walkSlack2 = 0.0f;
    {
        std::scoped_lock lock(mutex_);
        pivotStationaryFrames_ = 0;
        if (hasLinearVel_ && !linearVelTeleported_ && curCam.timestampUs > prevCam.timestampUs)
        {
            const float dtSec = static_cast<float>(curCam.timestampUs - prevCam.timestampUs) * 1e-6f;
            const float expectedWalk = math::vec3Length(linearVel_) * dtSec;
            // Only grant walk-turning residual slack when an orbit lock is already established,
            // so initial FP strafing still gets strictly rejected.
            if (pivotMeters_ > 0.0f && expectedWalk > 0.01f && expectedWalk < 0.5f)
                walkSlack2 = (0.35f * expectedWalk) * (0.35f * expectedWalk);
        }
    }

    float dist = 0.0f;
    float lat = 0.0f;
    float vert = 0.0f;
    bool hasLat = false;
    bool hasVert = false;
    bool triedTwoParam = false;

    const Vec3 prevUp = math::vec3Normalize(prevCam.up);
    const Vec3 curUp = math::vec3Normalize(curCam.up);
    const Vec3 dU = math::vec3Sub(curUp, prevUp);
    const float dU2 = math::vec3Dot(dU, dU);

    if (turnDeg >= 0.5f)
    {
        const Vec3 prevRight = math::vec3Normalize(prevCam.right);
        const Vec3 curRight = math::vec3Normalize(curCam.right);
        if (math::vec3Length(prevRight) > 0.5f && math::vec3Length(curRight) > 0.5f)
        {
            const Vec3 dR = math::vec3Sub(curRight, prevRight);
            const float dR2 = math::vec3Dot(dR, dR);
            const float dFdR = math::vec3Dot(dF, dR);
            const float det = dF2 * dR2 - dFdR * dFdR;
            // Well-conditioned when dR has meaningful magnitude and is non-collinear with dF
            // (rejects pure pitch where dR ~= 0 and falls back to D-only).
            if (dR2 >= 0.05f * dF2 && det > 0.25f * dF2 * dR2)
            {
                triedTwoParam = true;
                const float rhsF = math::vec3Dot(dP, dF);
                const float rhsR = math::vec3Dot(dP, dR);
                const float dist2 = (dR2 * rhsF - dFdR * rhsR) / det;
                const float lat2 = (dF2 * rhsR - dFdR * rhsF) / det;
                if (!std::isfinite(dist2) || dist2 < 0.4f || dist2 > 6.5f || !std::isfinite(lat2) ||
                    std::fabs(lat2) > 1.5f || std::fabs(lat2) > 0.75f * dist2)
                {
                    return;
                }
                const Vec3 res =
                    math::vec3Sub(dP, math::vec3Add(math::vec3Scale(dF, dist2), math::vec3Scale(dR, lat2)));
                if (math::vec3Dot(res, res) > 0.15f * dP2 + walkSlack2)
                    return;
                dist = dist2;
                lat = lat2;
                hasLat = true;
                if (dU2 >= 0.02f * dF2)
                {
                    const float candVert = math::vec3Dot(res, dU) / dU2;
                    if (std::isfinite(candVert) && std::fabs(candVert) <= 1.2f)
                    {
                        vert = candVert;
                        hasVert = true;
                    }
                }
            }
        }
    }

    if (!triedTwoParam)
    {
        dist = math::vec3Dot(dP, dF) / dF2;
        if (!std::isfinite(dist) || dist < 0.4f || dist > 6.5f)
            return;

        const Vec3 res = math::vec3Sub(dP, math::vec3Scale(dF, dist));
        if (math::vec3Dot(res, res) > 0.15f * dP2 + walkSlack2)
            return;
        if (dU2 >= 0.05f * dF2)
        {
            const float candVert = math::vec3Dot(res, dU) / dU2;
            if (std::isfinite(candVert) && std::fabs(candVert) <= 1.2f)
            {
                vert = candVert;
                hasVert = true;
            }
        }
    }

    std::scoped_lock lock(mutex_);
    pivotWindow_[pivotNext_] = dist;
    pivotNext_ = (pivotNext_ + 1) % kPivotWindowSize;
    pivotCount_ = std::min(kPivotWindowSize, pivotCount_ + 1);
    if (hasLat)
    {
        pivotLateralWindow_[pivotLateralNext_] = lat;
        pivotLateralNext_ = (pivotLateralNext_ + 1) % kPivotWindowSize;
        pivotLateralCount_ = std::min(kPivotWindowSize, pivotLateralCount_ + 1);
    }
    if (hasVert)
    {
        pivotVerticalWindow_[pivotVerticalNext_] = vert;
        pivotVerticalNext_ = (pivotVerticalNext_ + 1) % kPivotWindowSize;
        pivotVerticalCount_ = std::min(kPivotWindowSize, pivotVerticalCount_ + 1);
    }

    if (pivotCount_ >= 5)
    {
        std::array<float, kPivotWindowSize> sorted {};
        std::copy_n(pivotWindow_.begin(), pivotCount_, sorted.begin());
        std::sort(sorted.begin(), sorted.begin() + static_cast<ptrdiff_t>(pivotCount_));
        const float med = sorted[pivotCount_ / 2];
        const float q1 = sorted[pivotCount_ / 4];
        const float q3 = sorted[(pivotCount_ * 3) / 4];
        const float iqr = q3 - q1;
        std::array<float, 5> recent {};
        for (size_t k = 0; k < recent.size(); ++k)
            recent[k] = pivotWindow_[(pivotNext_ + kPivotWindowSize - recent.size() + k) % kPivotWindowSize];
        std::array<float, 5> recentSorted = recent;
        std::sort(recentSorted.begin(), recentSorted.end());
        const float recentMed = recentSorted[2];
        const float recentIqr = recentSorted[3] - recentSorted[1];
        const bool recentTight = (recentIqr <= std::max(0.25f, 0.20f * recentMed));

        if (pivotCount_ > recent.size() && recentTight && std::fabs(recentMed - med) > std::max(0.25f, 0.20f * med))
        {
            pivotWindow_.fill(0.0f);
            std::copy(recent.begin(), recent.end(), pivotWindow_.begin());
            pivotNext_ = recent.size();
            pivotCount_ = recent.size();
            pivotMeters_ = recentMed;
        }
        else if (iqr <= std::max(0.25f, 0.20f * med))
        {
            pivotMeters_ = med;
        }
        else if (recentTight)
        {
            pivotWindow_.fill(0.0f);
            std::copy(recent.begin(), recent.end(), pivotWindow_.begin());
            pivotNext_ = recent.size();
            pivotCount_ = recent.size();
            pivotMeters_ = recentMed;
        }
        else
        {
            pivotMeters_ = 0.0f;
        }
    }

    if (pivotMeters_ <= 0.0f)
    {
        pivotLateralMeters_ = 0.0f;
    }
    else if (pivotLateralCount_ >= 5)
    {
        std::array<float, kPivotWindowSize> latSorted {};
        std::copy_n(pivotLateralWindow_.begin(), pivotLateralCount_, latSorted.begin());
        std::sort(latSorted.begin(), latSorted.begin() + static_cast<ptrdiff_t>(pivotLateralCount_));
        const float latMed = latSorted[pivotLateralCount_ / 2];
        const float latQ1 = latSorted[pivotLateralCount_ / 4];
        const float latQ3 = latSorted[(pivotLateralCount_ * 3) / 4];
        const float latIqr = latQ3 - latQ1;
        std::array<float, 5> recentLat {};
        for (size_t k = 0; k < recentLat.size(); ++k)
        {
            recentLat[k] =
                pivotLateralWindow_[(pivotLateralNext_ + kPivotWindowSize - recentLat.size() + k) % kPivotWindowSize];
        }
        std::array<float, 5> recentLatSorted = recentLat;
        std::sort(recentLatSorted.begin(), recentLatSorted.end());
        const float recentLatMed = recentLatSorted[2];
        const float recentLatIqr = recentLatSorted[3] - recentLatSorted[1];
        const bool recentLatTight = (recentLatIqr <= std::max(0.15f, 0.25f * std::fabs(recentLatMed)));

        if (pivotLateralCount_ > recentLat.size() && recentLatTight &&
            std::fabs(recentLatMed - latMed) > std::max(0.15f, 0.20f * std::fabs(latMed)))
        {
            pivotLateralWindow_.fill(0.0f);
            std::copy(recentLat.begin(), recentLat.end(), pivotLateralWindow_.begin());
            pivotLateralNext_ = recentLat.size();
            pivotLateralCount_ = recentLat.size();
            pivotLateralMeters_ = recentLatMed;
        }
        else if (latIqr <= std::max(0.15f, 0.25f * std::fabs(latMed)))
        {
            pivotLateralMeters_ = latMed;
        }
        else if (recentLatTight)
        {
            pivotLateralWindow_.fill(0.0f);
            std::copy(recentLat.begin(), recentLat.end(), pivotLateralWindow_.begin());
            pivotLateralNext_ = recentLat.size();
            pivotLateralCount_ = recentLat.size();
            pivotLateralMeters_ = recentLatMed;
        }
        else
        {
            pivotLateralMeters_ = 0.0f;
        }
    }

    if (pivotMeters_ <= 0.0f)
    {
        pivotVerticalMeters_ = 0.0f;
    }
    else if (pivotVerticalCount_ >= 5)
    {
        std::array<float, kPivotWindowSize> vertSorted {};
        std::copy_n(pivotVerticalWindow_.begin(), pivotVerticalCount_, vertSorted.begin());
        std::sort(vertSorted.begin(), vertSorted.begin() + static_cast<ptrdiff_t>(pivotVerticalCount_));
        const float vertMed = vertSorted[pivotVerticalCount_ / 2];
        const float vertIqr = vertSorted[(pivotVerticalCount_ * 3) / 4] - vertSorted[pivotVerticalCount_ / 4];
        if (vertIqr <= std::max(0.15f, 0.25f * std::fabs(vertMed)))
            pivotVerticalMeters_ = vertMed;
        else
            pivotVerticalMeters_ = 0.0f;
    }
}

void CameraTracker::updateCalibration(const CameraConstants& prevCam, const CameraConstants& curCam, int32_t mouseDx,
                                      int32_t mouseDy, int32_t arrivedDx, int32_t arrivedDy)
{
    if (!prevCam.valid || !curCam.valid)
        return;

    // Ignore zoom/ADS transitions where sensitivity scales with FOV.
    const bool validPrevFov = isValidFovYRad(prevCam.fovYRad);
    const bool validCurFov = isValidFovYRad(curCam.fovYRad);
    const float frameFovDelta = (validPrevFov && validCurFov) ? std::fabs(curCam.fovYRad - prevCam.fovYRad) : 0.0f;
    if (frameFovDelta > 1e-3f)
    {
        std::scoped_lock lock(mutex_);
        fovStableFrames_ = 0;
        stableFovRefRad_ = curCam.fovYRad;
        if (frameFovDelta > 0.02f)
            resetPivotLocked();
        else if (frameFovDelta > 0.005f)
            decayPivotWindowLocked(0.75f);
        return;
    }

    // Ignore long pauses/hitches (>100 ms) so stalled mouse sums cannot poison calibration.
    if (curCam.timestampUs > prevCam.timestampUs && (curCam.timestampUs - prevCam.timestampUs) > 100000ull)
        return;

    const Vec3 prevFwd = math::vec3Normalize(prevCam.fwd);
    const Vec3 curFwd = math::vec3Normalize(curCam.fwd);

    const float fwdProj = math::vec3Dot(curFwd, prevFwd);
    if (fwdProj <= 0.25f)
    {
        std::scoped_lock lock(mutex_);
        resetPivotLocked();
        return; // Huge camera cut/teleported view: ignore for calibration.
    }

    Vec3 hint {};
    bool hasHint = false;
    bool canCalibrateFov = true;
    {
        std::scoped_lock lock(mutex_);
        updateWorldUpHintLocked(prevCam);
        updateWorldUpHintLocked(curCam);
        hint = worldUpHint_;
        hasHint = hasWorldUpHint_;
        if (validCurFov)
        {
            const bool driftingFrame = (frameFovDelta > 1e-4f);
            if (driftingFrame || fovStableFrames_ == 0u || std::fabs(curCam.fovYRad - stableFovRefRad_) > 0.002f)
            {
                stableFovRefRad_ = curCam.fovYRad;
                fovStableFrames_ = driftingFrame ? 0u : 1u;
            }
            else
            {
                fovStableFrames_ = std::min(fovStableFrames_ + 1u, 1000u);
            }

            const int existingIdx = findFovBucketLocked(curCam.fovYRad);
            bool hasAnyFovBucket = false;
            for (const FovBucket& b : fovBuckets_)
            {
                if (b.used && b.hasFov)
                {
                    hasAnyFovBucket = true;
                    break;
                }
            }

            if (existingIdx >= 0 || !hasAnyFovBucket || fovStableFrames_ >= kFovBucketSettleFrames)
            {
                selectFovBucketLocked(curCam.fovYRad);
            }
            else
            {
                canCalibrateFov = false;
            }
        }
    }
    if (!canCalibrateFov)
        return;

    float yawRad = 0.0f;
    float pitchRad = 0.0f;
    math::extractCameraDeltaAngles(prevCam.right, prevCam.up, prevCam.fwd, curCam.right, curCam.up, curCam.fwd, yawRad,
                                   pitchRad, hasHint ? &hint : nullptr);
    const float yawDeg = math::radToDeg(yawRad);
    const float pitchDeg = math::radToDeg(pitchRad);
    const uint64_t dtUs =
        (curCam.timestampUs > prevCam.timestampUs) ? (curCam.timestampUs - prevCam.timestampUs) : 0ull;

    Vec3 wu {};
    bool nearPitchClamp = false;
    if (math::inferWorldUp(curCam.right, curCam.up, wu, hasHint ? &hint : nullptr))
    {
        const float elevDeg = math::radToDeg(std::asin(std::clamp(math::vec3Dot(curFwd, wu), -1.0f, 1.0f)));
        nearPitchClamp = std::fabs(elevDeg) >= kPitchClampGuardDeg;
    }

    updateCalibrationFromAnglesInternal(yawDeg, pitchDeg, mouseDx, mouseDy, arrivedDx, arrivedDy, dtUs, 0.0f,
                                        nearPitchClamp);
    {
        std::scoped_lock lock(mutex_);
        updateLinearVelocityLocked(prevCam, curCam);
    }
    updatePivot(prevCam, curCam);
}

void CameraTracker::updateCalibrationFromAngles(float yawDeg, float pitchDeg, int32_t mouseDx, int32_t mouseDy,
                                                int32_t arrivedDx, int32_t arrivedDy, uint64_t dtUs, float fovYRad)
{
    updateCalibrationFromAnglesInternal(yawDeg, pitchDeg, mouseDx, mouseDy, arrivedDx, arrivedDy, dtUs, fovYRad, false);
}

void CameraTracker::updateCalibrationFromAnglesInternal(float yawDeg, float pitchDeg, int32_t mouseDx, int32_t mouseDy,
                                                        int32_t arrivedDx, int32_t arrivedDy, uint64_t dtUs,
                                                        float fovYRad, bool nearPitchClamp)
{
    if (!std::isfinite(yawDeg) || !std::isfinite(pitchDeg))
        return;

    if (dtUs > 100000ull)
        return;

    const float maxDeltaDeg = maxCalibrationDeltaDeg(dtUs);
    if (std::fabs(yawDeg) > maxDeltaDeg || std::fabs(pitchDeg) > maxDeltaDeg)
        return;

    const float stillDx = static_cast<float>(std::max(std::abs(mouseDx), std::abs(arrivedDx)));
    const float stillDy = static_cast<float>(std::max(std::abs(mouseDy), std::abs(arrivedDy)));
    const float absYaw = std::fabs(yawDeg);
    const float absPitch = std::fabs(pitchDeg);

    std::scoped_lock lock(mutex_);
    if (pauseOnVisibleCursor_ && externalCursorVisible_)
        return;

    if (isValidFovYRad(fovYRad))
    {
        const float frameFovDelta = isValidFovYRad(prevAngleFovRad_) ? std::fabs(fovYRad - prevAngleFovRad_) : 0.0f;
        prevAngleFovRad_ = fovYRad;
        if (frameFovDelta > 1e-3f)
        {
            fovStableFrames_ = 0;
            stableFovRefRad_ = fovYRad;
            return;
        }
        const bool driftingFrame = (frameFovDelta > 1e-4f);
        if (driftingFrame || fovStableFrames_ == 0u || std::fabs(fovYRad - stableFovRefRad_) > 0.002f)
        {
            stableFovRefRad_ = fovYRad;
            fovStableFrames_ = driftingFrame ? 0u : 1u;
        }
        else
        {
            fovStableFrames_ = std::min(fovStableFrames_ + 1u, 1000u);
        }

        const int existingIdx = findFovBucketLocked(fovYRad);
        bool hasAnyFovBucket = false;
        for (const FovBucket& b : fovBuckets_)
        {
            if (b.used && b.hasFov)
            {
                hasAnyFovBucket = true;
                break;
            }
        }
        if (existingIdx >= 0 || !hasAnyFovBucket || fovStableFrames_ >= kFovBucketSettleFrames)
            selectFovBucketLocked(fovYRad);
        else
            return;
    }

    const FovBucket& activeBkt = fovBuckets_[activeBucket_];
    float calYawSens = axisUsable(activeBkt.yaw) ? std::fabs(axisEffectivePerCount(activeBkt.yaw)) : 0.0f;
    float calPitchSens = axisUsable(activeBkt.pitch) ? std::fabs(axisEffectivePerCount(activeBkt.pitch)) : 0.0f;
    if (activeBkt.hasFov)
    {
        if (calYawSens <= 0.0f)
        {
            const ResolvedAxisValue yawRes = resolveAxisCalibLocked(activeBkt.fovYRad, false);
            if (yawRes.usable)
                calYawSens = std::fabs(yawRes.perCount);
        }
        if (calPitchSens <= 0.0f)
        {
            const ResolvedAxisValue pitchRes = resolveAxisCalibLocked(activeBkt.fovYRad, true);
            if (pitchRes.usable)
                calPitchSens = std::fabs(pitchRes.perCount);
        }
    }
    const bool hasCalibSens = (calYawSens > 0.0f || calPitchSens > 0.0f);
    const float effYawSens = (calYawSens > 0.0f) ? calYawSens : calPitchSens;
    const float effPitchSens = (calPitchSens > 0.0f) ? calPitchSens : calYawSens;
    const float expectedDeg = hasCalibSens ? (stillDx * effYawSens + stillDy * effPitchSens) : 0.0f;
    const float actualDeg = absYaw + absPitch;

    // When sensitivity is calibrated, only treat a frame as "camera still during mouse" if actual
    // camera rotation is both below kMaxStillAngleDeg AND far smaller than the expected rotation.
    // This prevents false pauses during smooth high-DPI hipfire (e.g. 1600 DPI) or 4x ADS tracking.
    const bool cameraTracksMouse = hasCalibSens && expectedDeg > 0.005f && actualDeg >= 0.35f * expectedDeg;
    const bool isCameraStill = (absYaw < kMaxStillAngleDeg && absPitch < kMaxStillAngleDeg) && !cameraTracksMouse;

    if (isCameraStill)
    {
        // Suppress still-camera pause counting on pitch-only input when camera elevation is near +-80 deg
        // (game vertical look-clamp prevents camera pitch from moving further).
        if (nearPitchClamp && stillDx == 0.0f && stillDy > 0.0f)
            return;
        if (stillDx > 0.0f || stillDy > 0.0f)
        {
            if (hasCalibSens)
            {
                if (expectedDeg > 1e-5f)
                {
                    ++stillMouseFrames_;
                    stillExpectedDegAccum_ += expectedDeg;
                    if (stillMouseFrames_ >= kStillFramesToPause && stillExpectedDegAccum_ >= kMinStillExpectedDeg)
                        cameraStillDuringMouse_ = true;
                }
            }
            else
            {
                ++stillMouseFrames_;
                stillMouseAccum_ += stillDx + stillDy;
                if (stillMouseFrames_ >= kStillFramesToPause && stillMouseAccum_ >= kMinStillMouseAccum)
                    cameraStillDuringMouse_ = true;
            }
            return;
        }
        stillMouseAccum_ *= kStillAccumDecay;
        stillExpectedDegAccum_ *= kStillAccumDecay;
        if (stillMouseAccum_ < 1.0f && stillExpectedDegAccum_ < 0.05f)
        {
            stillMouseFrames_ = 0;
            stillMouseAccum_ = 0.0f;
            stillExpectedDegAccum_ = 0.0f;
        }
        return;
    }

    if (absYaw >= kMinCalibrationAngleDeg || absPitch >= kMinCalibrationAngleDeg || cameraTracksMouse)
    {
        stillMouseFrames_ = 0;
        stillMouseAccum_ = 0.0f;
        stillExpectedDegAccum_ = 0.0f;
        cameraStillDuringMouse_ = false;
    }

    FovBucket& bucket = fovBuckets_[activeBucket_];
    bucket.used = true;
    updateAxis(bucket.yaw, mouseDx, yawDeg, dtUs);
    updateAxis(bucket.pitch, mouseDy, pitchDeg, dtUs);
    if (bucket.hasFov && bucket.yaw.known && bucket.yaw.trust >= kTrustOn)
        updateFovScaleExponentLocked();
}

void CameraTracker::updateFovScaleExponentLocked()
{
    // Estimate continuous exponent gamma in [0..1] for sens(fov) / sens(fovRef) = (tan(fov/2) / tan(fovRef/2))^gamma
    // across all trusted FOV buckets once >= 2 distinct FOVs are calibrated.
    double num = 0.0;
    double den = 0.0;
    int refIdx = -1;
    float maxFov = 0.0f;
    for (size_t i = 0; i < kFovBucketCount; ++i)
    {
        const FovBucket& b = fovBuckets_[i];
        if (!b.used || !b.hasFov || !axisUsable(b.yaw))
            continue;
        if (b.fovYRad > maxFov)
        {
            maxFov = b.fovYRad;
            refIdx = static_cast<int>(i);
        }
    }
    if (refIdx < 0)
        return;

    const double refTan = std::tan(static_cast<double>(fovBuckets_[static_cast<size_t>(refIdx)].fovYRad) * 0.5);
    const double refSens =
        std::fabs(static_cast<double>(axisEffectivePerCount(fovBuckets_[static_cast<size_t>(refIdx)].yaw)));
    if (refTan <= 1e-4 || refSens <= 1e-5)
        return;

    for (size_t i = 0; i < kFovBucketCount; ++i)
    {
        if (static_cast<int>(i) == refIdx)
            continue;
        const FovBucket& b = fovBuckets_[i];
        if (!b.used || !b.hasFov || !axisUsable(b.yaw))
            continue;
        if (std::fabs(b.fovYRad - maxFov) < 0.08f)
            continue;
        const double curTan = std::tan(static_cast<double>(b.fovYRad) * 0.5);
        const double curSens = std::fabs(static_cast<double>(axisEffectivePerCount(b.yaw)));
        if (curTan <= 1e-4 || curSens <= 1e-5)
            continue;
        const double lx = std::log(curTan / refTan);
        const double ly = std::log(curSens / refSens);
        num += lx * ly;
        den += lx * lx;
    }
    if (den > 1e-3)
        fovScaleExponent_ = std::clamp(static_cast<float>(num / den), 0.0f, 1.0f);
}

float CameraTracker::effectiveMaxAngleDeg(const CameraConstants& cam, const WarpConfig& cfg, float reversalScale)
{
    float maxAngle = std::clamp(cfg.maxAngleDeg, 0.5f, 45.0f);
    if (cfg.fovScaledMaxAngle && std::isfinite(cam.viewToClip.m[0]) && std::fabs(cam.viewToClip.m[0]) > 1e-4f)
    {
        const float hFovDeg = 2.0f * math::radToDeg(std::atan(1.0f / std::fabs(cam.viewToClip.m[0])));
        maxAngle *= std::clamp(hFovDeg / 90.0f, 0.4f, 1.0f);
    }
    maxAngle *= std::clamp(reversalScale, 0.35f, 1.0f);
    return maxAngle;
}

float CameraTracker::softCapAngleDeg(float angleDeg, float maxAngleDeg)
{
    if (!std::isfinite(angleDeg) || !std::isfinite(maxAngleDeg) || maxAngleDeg <= 1e-6f)
        return 0.0f;
    const float mag = std::fabs(angleDeg);
    const float knee = 0.70f * maxAngleDeg;
    if (mag <= knee)
        return angleDeg;
    const float headroom = maxAngleDeg - knee;
    const float cappedMag = knee + headroom * std::tanh((mag - knee) / headroom);
    return (angleDeg >= 0.0f) ? cappedMag : -cappedMag;
}

bool CameraTracker::computeTargetCamera(const CameraConstants& rendered, int32_t pendingDx, int32_t pendingDy,
                                        const WarpConfig& cfg, CameraConstants& outTarget, float& outYawDeg,
                                        float& outPitchDeg, WarpPauseReason& outPauseReason, float reversalScale) const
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

    float signedYawPerCount = cfg.sensitivityYawDegPerCount;
    float signedPitchPerCount = cfg.invertY ? cfg.sensitivityPitchDegPerCount : -cfg.sensitivityPitchDegPerCount;
    bool stillPause = false;
    bool cursorPause = false;
    Vec3 hint {};
    bool hasHint = false;

    {
        std::scoped_lock lock(mutex_);
        if (cfg.autoSensitivity)
        {
            const ResolvedAxisValue yawVal = resolveAxisCalibLocked(rendered.fovYRad, false);
            const ResolvedAxisValue pitchVal = resolveAxisCalibLocked(rendered.fovYRad, true);
            signedYawPerCount = yawVal.perCount * yawVal.confidence;
            signedPitchPerCount = pitchVal.perCount * pitchVal.confidence;
        }
        stillPause = cfg.skipWhenCameraStill && cameraStillDuringMouse_;
        cursorPause = cfg.pauseOnVisibleCursor && externalCursorVisible_;
        hint = worldUpHint_;
        hasHint = hasWorldUpHint_;
    }

    if (stillPause)
    {
        outPauseReason = WarpPauseReason::CameraStillDuringMouse;
        return false;
    }
    if (cursorPause)
    {
        outPauseReason = WarpPauseReason::CursorVisible;
        return false;
    }

    const float scale = std::clamp(cfg.latencyReduction, 0.0f, 1.0f);
    float rawYawDeg = static_cast<float>(pendingDx) * signedYawPerCount * scale;
    float rawPitchDeg = static_cast<float>(pendingDy) * signedPitchPerCount * scale;

    const float maxAngle = effectiveMaxAngleDeg(rendered, cfg, reversalScale);
    rawYawDeg = softCapAngleDeg(rawYawDeg, maxAngle);
    rawPitchDeg = softCapAngleDeg(rawPitchDeg, maxAngle);

    outYawDeg = rawYawDeg;
    outPitchDeg = rawPitchDeg;

    outTarget = rendered;
    Vec3 newRight {}, newUp {}, newFwd {};
    math::rotateCameraBasis(rendered.right, rendered.up, rendered.fwd, math::degToRad(rawYawDeg),
                            math::degToRad(rawPitchDeg), newRight, newUp, newFwd, hasHint ? &hint : nullptr);
    outTarget.right = newRight;
    outTarget.up = newUp;
    outTarget.fwd = newFwd;
    outTarget.worldToView = math::buildWorldToView(rendered.pos, newRight, newUp, newFwd,
                                                   math::isRightHandedViewToClip(rendered.viewToClip));
    return true;
}

bool CameraTracker::computeTargetCameraFromAnchor(const CameraConstants& renderedFrom, const CameraConstants& anchorCam,
                                                  int32_t anchorDx, int32_t anchorDy, const WarpConfig& cfg,
                                                  CameraConstants& outTarget, float& outYawDeg, float& outPitchDeg,
                                                  WarpPauseReason& outPauseReason, float reversalScale) const
{
    outYawDeg = 0.0f;
    outPitchDeg = 0.0f;
    outPauseReason = WarpPauseReason::None;

    if (!cfg.enabled)
    {
        outPauseReason = WarpPauseReason::Disabled;
        return false;
    }
    if (!renderedFrom.valid || !anchorCam.valid)
    {
        outPauseReason = WarpPauseReason::NoCameraConstants;
        return false;
    }

    const Vec3 rFrom = math::vec3Normalize(renderedFrom.right);
    const Vec3 fFrom = math::vec3Normalize(renderedFrom.fwd);
    const Vec3 rAnc = math::vec3Normalize(anchorCam.right);
    const Vec3 fAnc = math::vec3Normalize(anchorCam.fwd);

    constexpr float kSameBasisChordTol = 1e-5f; // ~0.00057 deg
    const float fChord = math::vec3Length(math::vec3Sub(fFrom, fAnc));
    const float rChord = math::vec3Length(math::vec3Sub(rFrom, rAnc));
    if (fChord <= kSameBasisChordTol && rChord <= kSameBasisChordTol)
        return computeTargetCamera(renderedFrom, anchorDx, anchorDy, cfg, outTarget, outYawDeg, outPitchDeg,
                                   outPauseReason, reversalScale);

    // Never warp an interpolated/generated frame while auto-sensitivity has no usable calibration on either axis.
    // Retain last good calibrated sensitivity across non-contradicted transient trust dips and smooth ADS transitions.
    if (cfg.autoSensitivity)
    {
        std::scoped_lock lock(mutex_);
        const bool yawOk = resolveAxisCalibLocked(anchorCam.fovYRad, false).usable;
        const bool pitchOk = resolveAxisCalibLocked(anchorCam.fovYRad, true).usable;
        if (!yawOk || !pitchOk)
        {
            outPauseReason = WarpPauseReason::CalibratingSensitivity;
            return false;
        }
    }

    const float scale = std::clamp(cfg.latencyReduction, 0.0f, 1.0f);
    if (scale <= 1e-6f)
    {
        outTarget = renderedFrom;
        return true;
    }

    // Compute the shared anchor-capped target pose once so all interpolated subframes in an FG cycle
    // converge to the exact same capped world orientation instead of soft-capping independently.
    const float maxAngle = effectiveMaxAngleDeg(renderedFrom, cfg, reversalScale);
    const float anchorCapMax = (scale > 1e-4f) ? (std::min) (45.0f, maxAngle / scale) : 45.0f;
    WarpConfig fullCfg = cfg;
    fullCfg.latencyReduction = 1.0f;
    fullCfg.maxAngleDeg = anchorCapMax;
    fullCfg.fovScaledMaxAngle = false; // maxAngle already includes fovScaledMaxAngle & reversalScale
    CameraConstants fullTarget {};
    float unusedYaw = 0.0f;
    float unusedPitch = 0.0f;
    if (!computeTargetCamera(anchorCam, anchorDx, anchorDy, fullCfg, fullTarget, unusedYaw, unusedPitch, outPauseReason,
                             1.0f))
    {
        return false;
    }

    Vec3 hint {};
    bool hasHint = false;
    {
        std::scoped_lock lock(mutex_);
        hint = worldUpHint_;
        hasHint = hasWorldUpHint_;
    }

    float relYawRad = 0.0f;
    float relPitchRad = 0.0f;
    math::extractCameraDeltaAngles(renderedFrom.right, renderedFrom.up, renderedFrom.fwd, fullTarget.right,
                                   fullTarget.up, fullTarget.fwd, relYawRad, relPitchRad, hasHint ? &hint : nullptr);

    // Detect genuine 3-DOF roll difference between renderedFrom and fullTarget (e.g. leaning, banking,
    // head-bob, or rolled FG keyframes). When preserveCameraRoll is enabled and roll is present, scale the
    // relative rotation in SO(3) so roll survives intact instead of being flattened to yaw/pitch.
    if (cfg.preserveCameraRoll)
    {
        Vec3 wu {};
        const bool hasWu = math::inferWorldUp(renderedFrom.right, renderedFrom.up, wu, hasHint ? &hint : nullptr);
        bool hasRollDiff = false;
        if (hasWu)
        {
            const float rFromUp = math::vec3Dot(math::vec3Normalize(renderedFrom.right), wu);
            const float rTargUp = math::vec3Dot(math::vec3Normalize(fullTarget.right), wu);
            const float rollDiff = std::fabs(rTargUp - rFromUp);
            std::scoped_lock lock(mutex_);
            if (rollDiffActive_)
            {
                if (rollDiff < 0.008f)
                    rollDiffActive_ = false;
            }
            else if (rollDiff > 0.015f)
            {
                rollDiffActive_ = true;
            }
            hasRollDiff = rollDiffActive_;
        }
        else
        {
            // Already rolled beyond inferWorldUp threshold -> preserve full SO(3) orientation.
            std::scoped_lock lock(mutex_);
            rollDiffActive_ = true;
            hasRollDiff = true;
        }
        if (hasRollDiff)
        {
            Mat4 scaledW2V {};
            if (math::composeScaledRotationSO3(renderedFrom.worldToView, fullTarget.worldToView, scale, maxAngle,
                                               scaledW2V))
            {
                outTarget = renderedFrom;
                outTarget.worldToView = scaledW2V;
                const bool rhView = math::isRightHandedViewToClip(renderedFrom.viewToClip);
                const float zSign = rhView ? -1.0f : 1.0f;
                outTarget.right = { scaledW2V.m[0], scaledW2V.m[4], scaledW2V.m[8] };
                outTarget.up = { scaledW2V.m[1], scaledW2V.m[5], scaledW2V.m[9] };
                outTarget.fwd = { scaledW2V.m[2] * zSign, scaledW2V.m[6] * zSign, scaledW2V.m[10] * zSign };
                outYawDeg = std::clamp(math::radToDeg(relYawRad) * scale, -maxAngle, maxAngle);
                outPitchDeg = std::clamp(math::radToDeg(relPitchRad) * scale, -maxAngle, maxAngle);
                return true;
            }
        }
    }

    float relYawDeg = std::clamp(math::radToDeg(relYawRad) * scale, -maxAngle, maxAngle);
    float relPitchDeg = std::clamp(math::radToDeg(relPitchRad) * scale, -maxAngle, maxAngle);

    outYawDeg = relYawDeg;
    outPitchDeg = relPitchDeg;

    outTarget = renderedFrom;
    Vec3 newRight {}, newUp {}, newFwd {};
    math::rotateCameraBasis(renderedFrom.right, renderedFrom.up, renderedFrom.fwd, math::degToRad(relYawDeg),
                            math::degToRad(relPitchDeg), newRight, newUp, newFwd, hasHint ? &hint : nullptr);
    outTarget.right = newRight;
    outTarget.up = newUp;
    outTarget.fwd = newFwd;
    outTarget.worldToView = math::buildWorldToView(renderedFrom.pos, newRight, newUp, newFwd,
                                                   math::isRightHandedViewToClip(renderedFrom.viewToClip));
    return true;
}

void CameraTracker::setExternalCursorVisible(bool visible)
{
    std::scoped_lock lock(mutex_);
    externalCursorVisible_ = visible;
}

bool CameraTracker::isExternalCursorVisible() const
{
    std::scoped_lock lock(mutex_);
    return externalCursorVisible_;
}

void CameraTracker::setPauseOnVisibleCursor(bool enabled)
{
    std::scoped_lock lock(mutex_);
    pauseOnVisibleCursor_ = enabled;
}

bool CameraTracker::isPauseOnVisibleCursorEnabled() const
{
    std::scoped_lock lock(mutex_);
    return pauseOnVisibleCursor_;
}

bool CameraTracker::isPausedDueToStillCamera() const
{
    std::scoped_lock lock(mutex_);
    return cameraStillDuringMouse_;
}

bool CameraTracker::isYawTrusted() const
{
    std::scoped_lock lock(mutex_);
    const AxisCalib& yaw = fovBuckets_[activeBucket_].yaw;
    return yaw.known && yaw.trust >= kTrustOn;
}

bool CameraTracker::isPitchTrusted() const
{
    std::scoped_lock lock(mutex_);
    const AxisCalib& pitch = fovBuckets_[activeBucket_].pitch;
    return pitch.known && pitch.trust >= kTrustOn;
}

bool CameraTracker::isYawTrustedForFov(float fovYRad) const
{
    std::scoped_lock lock(mutex_);
    return resolveAxisCalibLocked(fovYRad, false).trusted;
}

bool CameraTracker::isPitchTrustedForFov(float fovYRad) const
{
    std::scoped_lock lock(mutex_);
    return resolveAxisCalibLocked(fovYRad, true).trusted;
}

bool CameraTracker::hasUsableYawCalibration(float fovYRad) const
{
    std::scoped_lock lock(mutex_);
    return resolveAxisCalibLocked(fovYRad, false).usable;
}

bool CameraTracker::hasUsablePitchCalibration(float fovYRad) const
{
    std::scoped_lock lock(mutex_);
    return resolveAxisCalibLocked(fovYRad, true).usable;
}

float CameraTracker::measuredYawDegPerCount() const
{
    std::scoped_lock lock(mutex_);
    return std::fabs(axisEffectivePerCount(fovBuckets_[activeBucket_].yaw));
}

float CameraTracker::measuredPitchDegPerCount() const
{
    std::scoped_lock lock(mutex_);
    return std::fabs(axisEffectivePerCount(fovBuckets_[activeBucket_].pitch));
}

float CameraTracker::signedYawDegPerCount() const
{
    std::scoped_lock lock(mutex_);
    return axisEffectivePerCount(fovBuckets_[activeBucket_].yaw);
}

float CameraTracker::signedPitchDegPerCount() const
{
    std::scoped_lock lock(mutex_);
    return axisEffectivePerCount(fovBuckets_[activeBucket_].pitch);
}

float CameraTracker::signedYawDegPerCountForFov(float fovYRad) const
{
    std::scoped_lock lock(mutex_);
    return resolveAxisCalibLocked(fovYRad, false).perCount;
}

float CameraTracker::signedPitchDegPerCountForFov(float fovYRad) const
{
    std::scoped_lock lock(mutex_);
    return resolveAxisCalibLocked(fovYRad, true).perCount;
}

bool CameraTracker::detectedInvertY() const
{
    std::scoped_lock lock(mutex_);
    const AxisCalib& pitch = fovBuckets_[activeBucket_].pitch;
    return pitch.known && pitch.perCount > 0.0f;
}

float CameraTracker::estimatedPivotDistance() const
{
    std::scoped_lock lock(mutex_);
    return pivotMeters_;
}

float CameraTracker::estimatedPivotLateralOffset() const
{
    std::scoped_lock lock(mutex_);
    return pivotLateralMeters_;
}

float CameraTracker::estimatedPivotVerticalOffset() const
{
    std::scoped_lock lock(mutex_);
    return pivotVerticalMeters_;
}

uint32_t CameraTracker::pivotSampleCount() const
{
    std::scoped_lock lock(mutex_);
    return static_cast<uint32_t>(pivotCount_);
}

Vec3 CameraTracker::estimatedLinearVelocity() const
{
    std::scoped_lock lock(mutex_);
    if (!hasLinearVel_ || linearVelTeleported_)
        return Vec3 {};
    return math::vec3Scale(linearVel_, linearVelDamp_);
}

bool CameraTracker::computeTranslationLeadOffset(float anchorAgeSec, const WarpConfig& cfg, float outOffset[3]) const
{
    if (!outOffset)
        return false;
    outOffset[0] = 0.0f;
    outOffset[1] = 0.0f;
    outOffset[2] = 0.0f;

    if (!cfg.enabled || !std::isfinite(anchorAgeSec) || anchorAgeSec <= 0.0f ||
        !std::isfinite(cfg.translationLeadScale) || cfg.translationLeadScale <= 0.0f)
    {
        return false;
    }

    const float leadScale = std::clamp(cfg.translationLeadScale, 0.0f, 1.0f);
    const float maxLead = std::clamp(cfg.maxTranslationLeadMeters, 0.0f, 0.5f);
    if (maxLead <= 0.0f)
        return false;

    Vec3 vel {};
    {
        std::scoped_lock lock(mutex_);
        if (!hasLinearVel_ || linearVelTeleported_ || (cfg.skipWhenCameraStill && cameraStillDuringMouse_) ||
            (cfg.pauseOnVisibleCursor && externalCursorVisible_))
        {
            return false;
        }
        vel = math::vec3Scale(linearVel_, linearVelDamp_);
    }

    const float clampedAge = std::clamp(anchorAgeSec, 0.0f, 0.1f);
    Vec3 offset = math::vec3Scale(vel, clampedAge * leadScale);
    const float mag = math::vec3Length(offset);
    if (!std::isfinite(mag) || mag <= 1e-6f)
        return false;
    if (mag > maxLead)
        offset = math::vec3Scale(offset, maxLead / mag);

    outOffset[0] = offset.x;
    outOffset[1] = offset.y;
    outOffset[2] = offset.z;
    return true;
}

bool CameraTracker::getWorldUpHint(Vec3& outHint) const
{
    std::scoped_lock lock(mutex_);
    if (!hasWorldUpHint_)
    {
        outHint = Vec3 {};
        return false;
    }
    outHint = worldUpHint_;
    return true;
}

float CameraTracker::fovScaleExponent() const
{
    std::scoped_lock lock(mutex_);
    return fovScaleExponent_;
}

bool CameraTracker::isMouseAccelDetected() const
{
    std::scoped_lock lock(mutex_);
    const FovBucket& b = fovBuckets_[activeBucket_];
    return b.yaw.accelActive || b.pitch.accelActive;
}

void CameraTracker::exportProfile(CalibrationProfile& outProfile, uint64_t exeHash, uint64_t unixSec) const
{
    std::scoped_lock lock(mutex_);
    CalibrationProfile p {};
    p.schemaVersion = kCalibrationProfileSchemaVersion;
    p.exeHash = exeHash;
    p.hasWorldUp = hasWorldUpHint_;
    p.worldUp = hasWorldUpHint_ ? worldUpHint_ : Vec3 { 0.0f, 1.0f, 0.0f };
    p.inputAnchorPhase = inputAnchorPhase_;
    p.fovScaleExponent = fovScaleExponent_;
    p.lastUpdatedUnixSec = unixSec;

    // Prefer widest calibrated FOV bucket (hipfire) as profile reference.
    const FovBucket* best = nullptr;
    for (size_t i = 0; i < kFovBucketCount; ++i)
    {
        const FovBucket& b = fovBuckets_[i];
        if (!b.used)
            continue;
        if (!axisUsable(b.yaw) && !axisUsable(b.pitch))
            continue;
        if (!best || (b.hasFov && (!best->hasFov || b.fovYRad > best->fovYRad)))
            best = &b;
    }
    if (!best)
        best = &fovBuckets_[activeBucket_];

    p.hipfireYawPerCount = axisEffectivePerCount(best->yaw);
    p.hipfirePitchPerCount = axisEffectivePerCount(best->pitch);
    p.invertY = (p.hipfirePitchPerCount > 0.0f);
    outProfile = p;
}

bool CameraTracker::importProfile(const CalibrationProfile& profile)
{
    if (!isValidCalibrationProfile(profile))
        return false;

    std::scoped_lock lock(mutex_);
    if (profile.hasWorldUp)
    {
        worldUpHint_ = math::vec3Normalize(profile.worldUp);
        hasWorldUpHint_ = true;
    }
    inputAnchorPhase_ = profile.inputAnchorPhase;
    fovScaleExponent_ = std::clamp(profile.fovScaleExponent, 0.0f, 1.0f);

    FovBucket& b = fovBuckets_[0];
    b = FovBucket {};
    b.used = true;
    b.hasFov = false; // claimed automatically on the first live FOV frame
    b.lastUsedTick = ++bucketTick_;
    activeBucket_ = 0;

    // Seed both axes as trusted-but-revocable: if the user changed DPI/sens between sessions,
    // contradictionStreak clears and re-calibrates cleanly within 3 frames.
    b.yaw.perCount = profile.hipfireYawPerCount;
    b.yaw.lastGoodPerCount = profile.hipfireYawPerCount;
    b.yaw.irlsPerCount = profile.hipfireYawPerCount;
    b.yaw.irlsWeight = 20.0f;
    b.yaw.hasIrls = true;
    b.yaw.known = true;
    b.yaw.hasLastGood = true;
    b.yaw.trust = kTrustOn;
    b.yaw.seededFromProfile = true;

    b.pitch.perCount = profile.hipfirePitchPerCount;
    b.pitch.lastGoodPerCount = profile.hipfirePitchPerCount;
    b.pitch.irlsPerCount = profile.hipfirePitchPerCount;
    b.pitch.irlsWeight = 20.0f;
    b.pitch.hasIrls = true;
    b.pitch.known = true;
    b.pitch.hasLastGood = true;
    b.pitch.trust = kTrustOn;
    b.pitch.seededFromProfile = true;
    return true;
}

size_t CameraTracker::cachedFovBucketCount() const
{
    std::scoped_lock lock(mutex_);
    size_t n = 0;
    for (const FovBucket& b : fovBuckets_)
    {
        if (b.used)
            ++n;
    }
    return n;
}

} // namespace reflex2
