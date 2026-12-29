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
constexpr float kStillAccumDecay = 0.85f;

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
    fovBuckets_.fill(FovBucket {});
    activeBucket_ = 0;
    bucketTick_ = 0;
    resetPivotLocked();
    worldUpHint_ = Vec3 {};
    hasWorldUpHint_ = false;
    worldUpVotesY_ = 0;
    worldUpVotesZ_ = 0;
    lastWorldUpFrameId_ = 0;
    hasLastWorldUpFrameId_ = false;
    stillMouseFrames_ = 0;
    stillMouseAccum_ = 0.0f;
    cameraStillDuringMouse_ = false;
}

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
    if (!axis.known || axis.trust <= 0)
        return 0.0f;
    if (axis.trust >= kTrustOn)
        return 1.0f;
    return static_cast<float>(axis.trust) / static_cast<float>(kTrustOn);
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

void pushCalibrationSample(auto& axis, float sample)
{
    if (!std::isfinite(sample) || std::fabs(sample) < 0.0005f || std::fabs(sample) > 5.0f)
        return;

    axis.window[axis.next] = sample;
    axis.next = (axis.next + 1) % CameraTracker::kCalibWindowSize;
    axis.count = std::min(CameraTracker::kCalibWindowSize, axis.count + 1);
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
            axis.perCount = axis.perCount * 0.75f + mid * 0.25f;
        else
            axis.perCount = mid;
        axis.known = true;
    }
}

} // namespace

void CameraTracker::updateAxis(AxisCalib& axis, int32_t counts, float angleDeg)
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
        const float refMag = std::max(std::fabs(told), std::fabs(toldWithLag));
        const float withinTight = 1.5f * std::fabs(axis.perCount) + 0.25f * refMag + 0.10f;
        const float withinLoose = 2.0f * std::fabs(axis.perCount) + 0.45f * refMag + 0.20f;
        const float err = std::min(std::fabs(angleDeg - told), std::fabs(angleDeg - toldWithLag));
        const bool easeIn = sameSignDirect && std::fabs(angleDeg) <= std::fabs(told) + withinTight;
        const bool laggedCoast = (angleDeg * axis.easingResidualDeg) > 0.0f &&
                                 std::fabs(angleDeg) <= std::fabs(axis.easingResidualDeg) * 1.35f + 0.35f;

        if (err <= withinTight)
            axis.trust = std::min(kTrustMax, axis.trust + 1);
        else if ((sameSign && err <= withinLoose) || easeIn || laggedCoast)
        {
            // Eased/accelerated cameras (e.g. 3rd-person): hold already-locked axes steady
            // without promoting untrusted axes.
            if (axis.trust > kTrustOn)
                --axis.trust;
        }
        else if (sameSign && axis.trust >= kTrustOn)
        {
            // Gentle 1-step decay on locked same-sign eased outliers instead of instant drop-out.
            --axis.trust;
        }
        else
        {
            axis.trust = std::max(0, axis.trust - kTrustCut);
            axis.easingResidualDeg = 0.0f;
            resetStretch(axis);
            trustCut = true;
        }

        if (!trustCut)
        {
            const float stallThreshold = std::max(0.05f, 0.1f * std::fabs(told));
            if (std::fabs(angleDeg) < stallThreshold)
            {
                axis.easingResidualDeg *= 0.5f;
                if (std::fabs(axis.easingResidualDeg) < 0.05f)
                    axis.easingResidualDeg = 0.0f;
            }
            else
            {
                axis.easingResidualDeg = std::clamp(axis.easingResidualDeg + (told - angleDeg), -12.0f, 12.0f);
            }
        }
    }

    const int32_t absCounts = std::abs(counts);
    if (absCounts >= 6 && absCounts <= 4000 && std::fabs(angleDeg) >= kMinCalibrationAngleDeg)
        pushCalibrationSample(axis, angleDeg / static_cast<float>(counts));

    if (!trustCut)
    {
        if (axis.stretchCounts != 0 && ((axis.stretchCounts > 0) != (counts > 0)))
            resetStretch(axis);
        axis.stretchCounts += counts;
        axis.stretchTravel += absCounts;
        axis.stretchAngleDeg += angleDeg;
        ++axis.stretchFrames;

        if (axis.stretchFrames >= 6u && std::abs(axis.stretchCounts) >= 30 &&
            std::abs(axis.stretchCounts) * 10 >= axis.stretchTravel * 8 && std::fabs(axis.stretchAngleDeg) >= 0.25f)
        {
            pushCalibrationSample(axis, axis.stretchAngleDeg / static_cast<float>(axis.stretchCounts));
            resetStretch(axis);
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
    if (hasWorldUpHint_ && math::vec3Dot(u, worldUpHint_) > 0.02f && std::fabs(math::vec3Dot(r, worldUpHint_)) < 0.15f)
        return;

    const Vec3 f = math::vec3Normalize(cam.fwd);
    const bool zCand = (u.z > 0.90f && std::fabs(r.z) < 0.15f && std::fabs(f.z) < 0.44f);
    const bool yCand = (u.y > 0.90f && std::fabs(r.y) < 0.15f && std::fabs(f.y) < 0.44f);
    if (zCand == yCand)
        return;

    if (zCand)
    {
        worldUpVotesZ_ = std::min<uint32_t>(worldUpVotesZ_ + 1u, 1000u);
        if (worldUpVotesZ_ >= kWorldUpConfirmFrames && worldUpVotesZ_ >= worldUpVotesY_ + kWorldUpConfirmFrames)
        {
            worldUpHint_ = { 0.0f, 0.0f, 1.0f };
            hasWorldUpHint_ = true;
        }
    }
    else
    {
        worldUpVotesY_ = std::min<uint32_t>(worldUpVotesY_ + 1u, 1000u);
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
            uint64_t oldestTick = fovBuckets_[0].lastUsedTick;
            for (size_t i = 1; i < kFovBucketCount; ++i)
            {
                if (fovBuckets_[i].lastUsedTick < oldestTick)
                {
                    oldestTick = fovBuckets_[i].lastUsedTick;
                    target = i;
                }
            }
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
    pivotStationaryFrames_ = 0;
}

void CameraTracker::updatePivot(const CameraConstants& prevCam, const CameraConstants& curCam)
{
    if (!prevCam.valid || !curCam.valid)
        return;

    if (prevCam.fovYRad > 0.0f && curCam.fovYRad > 0.0f && std::fabs(curCam.fovYRad - prevCam.fovYRad) > 0.005f)
    {
        std::scoped_lock lock(mutex_);
        resetPivotLocked();
        return;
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

    // For an orbiting camera rotating around pos + D * fwd + S * right:
    //   prevPos - curPos ~= D * (curFwd - prevFwd) + S * (curRight - prevRight)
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

    {
        std::scoped_lock lock(mutex_);
        pivotStationaryFrames_ = 0;
    }

    float dist = 0.0f;
    float lat = 0.0f;
    bool hasLat = false;
    bool triedTwoParam = false;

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
                if (!std::isfinite(dist2) || dist2 < 0.4f || dist2 > 15.0f || !std::isfinite(lat2) ||
                    std::fabs(lat2) > 1.5f || std::fabs(lat2) > 0.75f * dist2)
                {
                    return;
                }
                const Vec3 res =
                    math::vec3Sub(dP, math::vec3Add(math::vec3Scale(dF, dist2), math::vec3Scale(dR, lat2)));
                if (math::vec3Dot(res, res) > 0.15f * dP2)
                    return;
                dist = dist2;
                lat = lat2;
                hasLat = true;
            }
        }
    }

    if (!triedTwoParam)
    {
        dist = math::vec3Dot(dP, dF) / dF2;
        if (!std::isfinite(dist) || dist < 0.4f || dist > 15.0f)
            return;

        const Vec3 res = math::vec3Sub(dP, math::vec3Scale(dF, dist));
        if (math::vec3Dot(res, res) > 0.15f * dP2)
            return;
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
        const bool recentTight = (recentIqr <= std::max(0.25f, 0.25f * recentMed));

        if (pivotCount_ > recent.size() && recentTight && std::fabs(recentMed - med) > std::max(0.25f, 0.20f * med))
        {
            pivotWindow_.fill(0.0f);
            std::copy(recent.begin(), recent.end(), pivotWindow_.begin());
            pivotNext_ = recent.size();
            pivotCount_ = recent.size();
            pivotMeters_ = recentMed;
        }
        else if (iqr <= std::max(0.25f, 0.25f * med))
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
}

void CameraTracker::updateCalibration(const CameraConstants& prevCam, const CameraConstants& curCam, int32_t mouseDx,
                                      int32_t mouseDy, int32_t arrivedDx, int32_t arrivedDy)
{
    if (!prevCam.valid || !curCam.valid)
        return;

    // Ignore zoom/ADS transitions where sensitivity scales with FOV.
    if (curCam.fovYRad > 0.0f && prevCam.fovYRad > 0.0f && std::fabs(curCam.fovYRad - prevCam.fovYRad) > 1e-3f)
    {
        if (std::fabs(curCam.fovYRad - prevCam.fovYRad) > 0.005f)
        {
            std::scoped_lock lock(mutex_);
            resetPivotLocked();
        }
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
    {
        std::scoped_lock lock(mutex_);
        updateWorldUpHintLocked(prevCam);
        updateWorldUpHintLocked(curCam);
        hint = worldUpHint_;
        hasHint = hasWorldUpHint_;
        if (isValidFovYRad(curCam.fovYRad))
            selectFovBucketLocked(curCam.fovYRad);
    }

    float yawRad = 0.0f;
    float pitchRad = 0.0f;
    math::extractCameraDeltaAngles(prevCam.right, prevCam.up, prevCam.fwd, curCam.right, curCam.up, curCam.fwd, yawRad,
                                   pitchRad, hasHint ? &hint : nullptr);
    const float yawDeg = math::radToDeg(yawRad);
    const float pitchDeg = math::radToDeg(pitchRad);
    const uint64_t dtUs =
        (curCam.timestampUs > prevCam.timestampUs) ? (curCam.timestampUs - prevCam.timestampUs) : 0ull;
    updateCalibrationFromAngles(yawDeg, pitchDeg, mouseDx, mouseDy, arrivedDx, arrivedDy, dtUs);
    updatePivot(prevCam, curCam);
}

void CameraTracker::updateCalibrationFromAngles(float yawDeg, float pitchDeg, int32_t mouseDx, int32_t mouseDy,
                                                int32_t arrivedDx, int32_t arrivedDy, uint64_t dtUs)
{
    if (!std::isfinite(yawDeg) || !std::isfinite(pitchDeg))
        return;

    if (dtUs > 100000ull)
        return;

    if (std::fabs(yawDeg) > 25.0f || std::fabs(pitchDeg) > 25.0f)
        return;

    const float stillDx = static_cast<float>(std::max(std::abs(mouseDx), std::abs(arrivedDx)));
    const float stillDy = static_cast<float>(std::max(std::abs(mouseDy), std::abs(arrivedDy)));
    const float absYaw = std::fabs(yawDeg);
    const float absPitch = std::fabs(pitchDeg);

    std::scoped_lock lock(mutex_);

    if (absYaw < kMaxStillAngleDeg && absPitch < kMaxStillAngleDeg)
    {
        if (stillDx > 0.0f || stillDy > 0.0f)
        {
            ++stillMouseFrames_;
            stillMouseAccum_ += stillDx + stillDy;
            if (stillMouseFrames_ >= kStillFramesToPause && stillMouseAccum_ >= kMinStillMouseAccum)
                cameraStillDuringMouse_ = true;
            return;
        }
        stillMouseAccum_ *= kStillAccumDecay;
        if (stillMouseAccum_ < 1.0f)
        {
            stillMouseFrames_ = 0;
            stillMouseAccum_ = 0.0f;
        }
        return;
    }

    if (absYaw >= kMinCalibrationAngleDeg || absPitch >= kMinCalibrationAngleDeg)
    {
        stillMouseFrames_ = 0;
        stillMouseAccum_ = 0.0f;
        cameraStillDuringMouse_ = false;
    }

    FovBucket& bucket = fovBuckets_[activeBucket_];
    bucket.used = true;
    updateAxis(bucket.yaw, mouseDx, yawDeg);
    updateAxis(bucket.pitch, mouseDy, pitchDeg);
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
    Vec3 hint {};
    bool hasHint = false;

    {
        std::scoped_lock lock(mutex_);
        if (cfg.autoSensitivity)
        {
            const int bucketIdx = findFovBucketLocked(rendered.fovYRad);
            if (bucketIdx >= 0)
            {
                const FovBucket& bucket = fovBuckets_[static_cast<size_t>(bucketIdx)];
                signedYawPerCount = bucket.yaw.perCount * axisConfidence(bucket.yaw);
                signedPitchPerCount = bucket.pitch.perCount * axisConfidence(bucket.pitch);
            }
            else
            {
                signedYawPerCount = 0.0f;
                signedPitchPerCount = 0.0f;
            }
        }
        stillPause = cfg.skipWhenCameraStill && cameraStillDuringMouse_;
        hint = worldUpHint_;
        hasHint = hasWorldUpHint_;
    }

    if (stillPause)
    {
        outPauseReason = WarpPauseReason::CameraStillDuringMouse;
        return false;
    }

    const float scale = std::clamp(cfg.latencyReduction, 0.0f, 1.0f);
    float rawYawDeg = static_cast<float>(pendingDx) * signedYawPerCount * scale;
    float rawPitchDeg = static_cast<float>(pendingDy) * signedPitchPerCount * scale;

    const float maxAngle = effectiveMaxAngleDeg(rendered, cfg, reversalScale);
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
                            math::degToRad(rawPitchDeg), newRight, newUp, newFwd, hasHint ? &hint : nullptr);
    outTarget.right = newRight;
    outTarget.up = newUp;
    outTarget.fwd = newFwd;
    outTarget.worldToView = math::buildWorldToView(rendered.pos, newRight, newUp, newFwd);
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

    if (math::vec3Dot(fFrom, fAnc) > 0.99999f && math::vec3Dot(rFrom, rAnc) > 0.99999f)
        return computeTargetCamera(renderedFrom, anchorDx, anchorDy, cfg, outTarget, outYawDeg, outPitchDeg,
                                   outPauseReason, reversalScale);

    // Never warp an interpolated/generated frame while auto-sensitivity is still calibrating on either axis.
    if (cfg.autoSensitivity)
    {
        std::scoped_lock lock(mutex_);
        const int bucketIdx = findFovBucketLocked(anchorCam.fovYRad);
        bool yawOk = false;
        bool pitchOk = false;
        if (bucketIdx >= 0)
        {
            const FovBucket& bucket = fovBuckets_[static_cast<size_t>(bucketIdx)];
            yawOk = bucket.yaw.known && bucket.yaw.trust >= kTrustOn;
            pitchOk = bucket.pitch.known && bucket.pitch.trust >= kTrustOn;
        }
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

    // Compute the full target pose from the anchor frame (unscaled by latencyReduction).
    WarpConfig fullCfg = cfg;
    fullCfg.latencyReduction = 1.0f;
    fullCfg.maxAngleDeg = 45.0f;
    CameraConstants fullTarget {};
    float unusedYaw = 0.0f;
    float unusedPitch = 0.0f;
    if (!computeTargetCamera(anchorCam, anchorDx, anchorDy, fullCfg, fullTarget, unusedYaw, unusedPitch,
                             outPauseReason))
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
    float relYawDeg = math::radToDeg(relYawRad) * scale;
    float relPitchDeg = math::radToDeg(relPitchRad) * scale;

    const float maxAngle = effectiveMaxAngleDeg(renderedFrom, cfg, reversalScale);
    const float totalDeg = std::sqrt(relYawDeg * relYawDeg + relPitchDeg * relPitchDeg);
    if (totalDeg > maxAngle && totalDeg > 1e-6f)
    {
        const float clampScale = maxAngle / totalDeg;
        relYawDeg *= clampScale;
        relPitchDeg *= clampScale;
    }

    outYawDeg = relYawDeg;
    outPitchDeg = relPitchDeg;

    outTarget = renderedFrom;
    Vec3 newRight {}, newUp {}, newFwd {};
    math::rotateCameraBasis(renderedFrom.right, renderedFrom.up, renderedFrom.fwd, math::degToRad(relYawDeg),
                            math::degToRad(relPitchDeg), newRight, newUp, newFwd, hasHint ? &hint : nullptr);
    outTarget.right = newRight;
    outTarget.up = newUp;
    outTarget.fwd = newFwd;
    outTarget.worldToView = math::buildWorldToView(renderedFrom.pos, newRight, newUp, newFwd);
    return true;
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

float CameraTracker::measuredYawDegPerCount() const
{
    std::scoped_lock lock(mutex_);
    return std::fabs(fovBuckets_[activeBucket_].yaw.perCount);
}

float CameraTracker::measuredPitchDegPerCount() const
{
    std::scoped_lock lock(mutex_);
    return std::fabs(fovBuckets_[activeBucket_].pitch.perCount);
}

float CameraTracker::signedYawDegPerCount() const
{
    std::scoped_lock lock(mutex_);
    return fovBuckets_[activeBucket_].yaw.perCount;
}

float CameraTracker::signedPitchDegPerCount() const
{
    std::scoped_lock lock(mutex_);
    return fovBuckets_[activeBucket_].pitch.perCount;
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

uint32_t CameraTracker::pivotSampleCount() const
{
    std::scoped_lock lock(mutex_);
    return static_cast<uint32_t>(pivotCount_);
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
