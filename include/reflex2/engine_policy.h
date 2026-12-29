#pragma once

#include "reflex2/types.h"

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace reflex2
{

inline constexpr uint64_t kSnapshotFallbackMaxAgeUs = 100000ull; // ~100 ms max age for fallback snapshot slots
inline constexpr uint32_t kSnapshotFallbackMaxFrameDist = 1u;    // within 1 frame of targetFrameId
inline constexpr uint32_t kUniversalSameDomainMaxDist = 8u;

inline uint32_t frameIdDistance(uint32_t a, uint32_t b) { return (a >= b) ? (a - b) : (b - a); }

inline bool isSnapshotExactFresh(bool valid, uint32_t snapFrameId, uint32_t targetFrameId, uint64_t snapTimestampUs,
                                 uint64_t nowUs, uint64_t maxAgeUs = kStreamlineFreshWindowUs)
{
    return valid && snapFrameId == targetFrameId && isTimestampFreshUs(true, snapTimestampUs, nowUs, maxAgeUs);
}

inline bool isSnapshotFallbackFresh(bool valid, uint32_t snapFrameId, uint32_t targetFrameId, uint64_t snapTimestampUs,
                                    uint64_t nowUs, uint64_t maxAgeUs = kSnapshotFallbackMaxAgeUs,
                                    uint32_t maxFrameDist = kSnapshotFallbackMaxFrameDist)
{
    return valid && frameIdDistance(snapFrameId, targetFrameId) <= maxFrameDist &&
           isTimestampFreshUs(true, snapTimestampUs, nowUs, maxAgeUs);
}

inline bool isLiveDepthEligible(bool useUniversalPath, uint32_t fgMultiplier, bool hostFgActive, bool hasResource,
                                bool persistent, bool hasTaggedFrameId, uint32_t taggedFrameId, uint32_t targetFrameId,
                                uint32_t lifecycle, uint32_t validUntilPresentLifecycle, bool safeLiveCopyState,
                                bool usableLiveDepthResource)
{
    if (useUniversalPath || fgMultiplier != 1u || hostFgActive || !hasResource)
        return false;
    if (lifecycle != validUntilPresentLifecycle || !safeLiveCopyState || !usableLiveDepthResource)
        return false;
    return persistent || (hasTaggedFrameId && taggedFrameId == targetFrameId);
}

inline bool shouldSnapshotHudlessEarly(bool useHudless, uint32_t hudlessLifecycle, uint32_t validUntilPresentLifecycle)
{
    return useHudless && hudlessLifecycle != validUntilPresentLifecycle;
}

inline bool shouldExpireTaggedHudless(bool persistent, bool hasTaggedFrameId, uint32_t taggedFrameId,
                                      uint32_t targetFrameId, uint32_t maxFrames = 8u)
{
    return !persistent && hasTaggedFrameId && targetFrameId > taggedFrameId &&
           (targetFrameId - taggedFrameId) > maxFrames;
}

inline bool isSnapshotSlotInFlight(uint64_t slotFenceValue, uint64_t completedFence, bool deviceRemoved)
{
    return slotFenceValue != 0ull && (deviceRemoved || completedFence < slotFenceValue);
}

struct LegacyTagResolution
{
    uint32_t snapFrameId = 0;
    bool stampNow = false;
    bool markPending = false;
    bool markPersistent = false;
};

// Resolves the frame ID for slSetTag / slSetTagForFrame.
// Legacy slSetTag (explicitFrameId == 0) never overwrites an already-snapshotted slot of
// latestCamFrameId; instead it marks the tag pending for the next constants/evaluate frame.
// One-time eValidUntilPresent tags with explicitFrameId == 0 are marked persistent.
inline LegacyTagResolution resolveLegacyTagFrame(uint32_t explicitFrameId, uint32_t lifecycle,
                                                 uint32_t validUntilPresentLifecycle, bool hasLatestCam,
                                                 uint32_t latestCamFrameId, bool latestSlotAlreadySnapshotted)
{
    LegacyTagResolution res {};
    if (explicitFrameId != 0u)
    {
        res.snapFrameId = explicitFrameId;
        res.stampNow = true;
        return res;
    }

    res.markPersistent = (lifecycle == validUntilPresentLifecycle);
    if (!hasLatestCam || latestCamFrameId == 0u || latestSlotAlreadySnapshotted)
    {
        res.markPending = true;
        return res;
    }

    res.snapFrameId = latestCamFrameId;
    res.stampNow = true;
    return res;
}

struct UpscalerFrameState
{
    CameraConstants cam {};
    bool rawDepthInverted = true;
    uint64_t anchorUs = 0;
    int64_t anchorMouseX = 0;
    int64_t anchorMouseY = 0;
    uint64_t anchorMouseSeq = 0;
    uint64_t anchorTravelX = 0;
    uint64_t anchorTravelY = 0;
    int64_t anchorLeadX = 0;
    int64_t anchorLeadY = 0;
    int32_t deltaConsumedX = 0;
    int32_t deltaConsumedY = 0;
    bool hasAnchor = false;
    bool presented = false;
    bool valid = false;
};

template <size_t N>
inline bool hasFreshUpscalerFrame(const UpscalerFrameState (&ring)[N], uint64_t nowUs,
                                  uint64_t maxAgeUs = kStreamlineFreshWindowUs)
{
    for (size_t i = 0; i < N; ++i)
    {
        if (ring[i].valid && ring[i].cam.valid && isTimestampFreshUs(true, ring[i].cam.timestampUs, nowUs, maxAgeUs))
            return true;
    }
    return false;
}

// Selects the matching Universal-mode UpscalerFrameState slot for Present(presentFrameId).
// - When presentFrameId matches a fresh slot exactly, returns that slot so pipelined frame N+1
//   never clobbers Present N.
// - When presentFrameId is in the same frameId domain as the upscaler ring and exact frame N is
//   absent, returns -1 rather than advancing to N+1.
// - When presentFrameId == 0 or in a disjoint domain, selects the oldest unpresented fresh slot
//   (FIFO), or falls back to lastSlot marked outAlreadyPresented = true if all fresh slots were
//   already presented.
template <size_t N>
inline int selectUpscalerFrameSlot(const UpscalerFrameState (&ring)[N], int lastSlot, uint32_t presentFrameId,
                                   bool sawExactFrameIdDomain, uint64_t nowUs, bool& outExactMatch,
                                   bool& outAlreadyPresented, uint64_t maxAgeUs = kStreamlineFreshWindowUs)
{
    outExactMatch = false;
    outAlreadyPresented = false;

    const auto isFresh = [&](size_t idx) -> bool
    {
        return idx < N && ring[idx].valid && ring[idx].cam.valid &&
               isTimestampFreshUs(true, ring[idx].cam.timestampUs, nowUs, maxAgeUs);
    };

    if (!hasFreshUpscalerFrame(ring, nowUs, maxAgeUs))
        return -1;

    if (presentFrameId != 0u)
    {
        const size_t exactIdx = static_cast<size_t>(presentFrameId % static_cast<uint32_t>(N));
        if (isFresh(exactIdx) && ring[exactIdx].cam.frameId == presentFrameId)
        {
            outExactMatch = true;
            outAlreadyPresented = ring[exactIdx].presented;
            return static_cast<int>(exactIdx);
        }

        bool closeToAnyFresh = false;
        if (lastSlot >= 0 && isFresh(static_cast<size_t>(lastSlot)) &&
            frameIdDistance(presentFrameId, ring[lastSlot].cam.frameId) <= kUniversalSameDomainMaxDist)
        {
            closeToAnyFresh = true;
        }
        if (sawExactFrameIdDomain || closeToAnyFresh)
            return -1;
    }

    int oldestUnpresented = -1;
    for (size_t i = 0; i < N; ++i)
    {
        if (!isFresh(i) || ring[i].presented)
            continue;
        if (oldestUnpresented < 0)
        {
            oldestUnpresented = static_cast<int>(i);
        }
        else
        {
            const UpscalerFrameState& cand = ring[i];
            const UpscalerFrameState& best = ring[oldestUnpresented];
            if (cand.cam.timestampUs < best.cam.timestampUs ||
                (cand.cam.timestampUs == best.cam.timestampUs && cand.cam.frameId < best.cam.frameId))
            {
                oldestUnpresented = static_cast<int>(i);
            }
        }
    }
    if (oldestUnpresented >= 0)
        return oldestUnpresented;

    if (lastSlot >= 0 && isFresh(static_cast<size_t>(lastSlot)))
    {
        outAlreadyPresented = ring[lastSlot].presented;
        return lastSlot;
    }

    int newestFresh = -1;
    for (size_t i = 0; i < N; ++i)
    {
        if (!isFresh(i))
            continue;
        if (newestFresh < 0 || ring[i].cam.timestampUs > ring[newestFresh].cam.timestampUs)
            newestFresh = static_cast<int>(i);
    }
    if (newestFresh >= 0)
        outAlreadyPresented = ring[newestFresh].presented;
    return newestFresh;
}

inline bool shouldSkipUniversalFgPresent(bool hostFgActive, uint32_t fgMultiplier, bool isGenerated, bool isSteady,
                                         bool overflow, bool alreadyPresented)
{
    if (overflow || isGenerated)
        return true;
    const bool fgActive = hostFgActive || (fgMultiplier > 1u);
    if (!fgActive)
        return false;
    if (alreadyPresented)
        return true;
    // When host FG is active in Universal mode, never warp before cadence locks onto steady FG.
    if (hostFgActive && (fgMultiplier <= 1u || !isSteady))
        return true;
    return false;
}

struct ShiftedTargetResult
{
    uint32_t targetFrameId = 0;
    bool shouldSkip = false;
};

inline ShiftedTargetResult resolveShiftedTargetFrameId(uint32_t effectiveFrameId, int32_t frameOffset)
{
    if (frameOffset == 0)
        return { effectiveFrameId, false };
    if (frameOffset < 0)
    {
        if (effectiveFrameId == 0u)
            return { effectiveFrameId, true };
        return { effectiveFrameId - 1u, false };
    }
    return { effectiveFrameId + 1u, false };
}

// Computes reversal scale comparing physical net mouse displacement against physical mouse travel.
// Comparing like-for-like physical totals avoids falsely tripping reversalScale on unidirectional
// turns when Draw Ahead lead is active.
inline float computePhysicalReversalScale(int64_t targetX, int64_t targetY, uint64_t targetTravelX,
                                          uint64_t targetTravelY, int64_t anchorPhysicalX, int64_t anchorPhysicalY,
                                          uint64_t anchorTravelX, uint64_t anchorTravelY)
{
    if (targetTravelX < anchorTravelX || targetTravelY < anchorTravelY)
        return 1.0f;
    const double trvMag = std::hypot(static_cast<double>(targetTravelX - anchorTravelX),
                                     static_cast<double>(targetTravelY - anchorTravelY));
    const double physNetMag =
        std::hypot(static_cast<double>(targetX - anchorPhysicalX), static_cast<double>(targetY - anchorPhysicalY));
    if (trvMag > physNetMag + 4.0)
        return std::clamp(static_cast<float>(physNetMag / (std::max) (1.0, trvMag)), 0.35f, 1.0f);
    return 1.0f;
}

inline float smoothDrawAheadReachSec(float prevReachSec, float anchorAgeMs, bool fgActive)
{
    const float sampleSec = std::isfinite(anchorAgeMs) ? std::clamp(anchorAgeMs * 0.001f, 0.0f, 0.20f) : 0.0f;
    if (!std::isfinite(prevReachSec) || prevReachSec <= 1e-4f)
        return sampleSec;
    const float alpha = fgActive ? 0.12f : 0.25f;
    return std::clamp(prevReachSec * (1.0f - alpha) + sampleSec * alpha, 0.0f, 0.20f);
}

struct OrbitPivotParams
{
    float orbitMeters = 0.0f;
    float lateralMeters = 0.0f;
};

// Resolves 3rd-person orbit pivot distance and lateral offset.
// Manual thirdPersonPivotMeters (> 0.35m) is honoured under both 1x and FG regardless of charMaskActive.
inline OrbitPivotParams resolveOrbitPivot(const WarpConfig& cfg, bool useUniversalPath, uint32_t pivotSampleCount,
                                          float estimatedPivotDist, float estimatedPivotLateral)
{
    OrbitPivotParams out {};
    if (std::isfinite(cfg.thirdPersonPivotMeters) && cfg.thirdPersonPivotMeters > 0.35f)
    {
        out.orbitMeters = cfg.thirdPersonPivotMeters;
    }
    else if (cfg.thirdPersonCharMask && !useUniversalPath && pivotSampleCount >= 5u &&
             std::isfinite(estimatedPivotDist) && estimatedPivotDist > 0.35f)
    {
        out.orbitMeters = estimatedPivotDist;
    }

    if (out.orbitMeters > 0.0f && !useUniversalPath && std::isfinite(estimatedPivotLateral))
        out.lateralMeters = estimatedPivotLateral;
    return out;
}

} // namespace reflex2
