#pragma once

#include "reflex2/math.h"
#include "reflex2/types.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>

namespace reflex2
{

inline constexpr uint64_t kSnapshotFallbackMaxAgeUs = 100000ull; // ~100 ms max age for fallback snapshot slots
inline constexpr uint32_t kSnapshotFallbackMaxFrameDist = 1u;    // within 1 frame of targetFrameId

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
// - Otherwise falls through to FIFO (oldest unpresented fresh slot), then lastSlot/newest fresh
//   with outAlreadyPresented = true. This preserves N vs N+1 pipelining while remaining resilient
//   to splash/menu frame-counter offsets (e.g. DX11 evalCounter vs swapchain _frameCounter) and
//   Universal 2x/4x FG where Present increments on generated frames.
template <size_t N>
inline int selectUpscalerFrameSlot(const UpscalerFrameState (&ring)[N], int lastSlot, uint32_t presentFrameId,
                                   uint64_t nowUs, bool& outExactMatch, bool& outAlreadyPresented,
                                   uint64_t maxAgeUs = kStreamlineFreshWindowUs)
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

inline constexpr double kReversalMinTravelCounts = 24.0;
inline constexpr double kReversalDeadzoneCounts = 12.0;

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
    if (trvMag <= kReversalMinTravelCounts)
        return 1.0f;
    const double physNetMag =
        std::hypot(static_cast<double>(targetX - anchorPhysicalX), static_cast<double>(targetY - anchorPhysicalY));
    if (trvMag > physNetMag + kReversalDeadzoneCounts)
        return std::clamp(static_cast<float>(physNetMag / (std::max) (1.0, trvMag)), 0.35f, 1.0f);
    return 1.0f;
}

inline float smoothReversalScale(float prevScale, float rawScale)
{
    const float prev = std::isfinite(prevScale) ? std::clamp(prevScale, 0.35f, 1.0f) : 1.0f;
    const float raw = std::isfinite(rawScale) ? std::clamp(rawScale, 0.35f, 1.0f) : 1.0f;
    if (raw < prev)
    {
        constexpr float kDecayAlpha = 0.35f; // fast-ish decay on real whips, prevents 1.00 -> 0.35 single-frame snap
        return std::clamp(prev * (1.0f - kDecayAlpha) + raw * kDecayAlpha, 0.35f, 1.0f);
    }
    constexpr float kRecoverAlpha = 0.18f; // gentle recovery
    const float next = prev * (1.0f - kRecoverAlpha) + raw * kRecoverAlpha;
    return (next >= 0.995f && raw >= 0.999f) ? 1.0f : std::clamp(next, 0.35f, 1.0f);
}

inline WarpConfig buildEffectiveWarpConfig(const WarpConfig& baseCfg, const CameraConstants& sourceCam, bool fgActive,
                                           float fgScale, uint32_t padPxForCap = 0u, uint32_t widthForCap = 0u,
                                           bool mirrorPadActive = false)
{
    WarpConfig eff = baseCfg;
    eff.latencyReduction = std::clamp(baseCfg.latencyReduction, 0.0f, 1.0f) * std::clamp(fgScale, 0.0f, 1.0f);
    if (fgActive)
    {
        float userScaledCap = std::clamp(baseCfg.maxAngleDeg, 0.5f, 45.0f);
        if (baseCfg.fovScaledMaxAngle && std::isfinite(sourceCam.viewToClip.m[0]) &&
            std::fabs(sourceCam.viewToClip.m[0]) > 1e-4f)
        {
            const float hFovDeg = 2.0f * math::radToDeg(std::atan(1.0f / std::fabs(sourceCam.viewToClip.m[0])));
            userScaledCap *= std::clamp(hFovDeg / 90.0f, 0.4f, 1.0f);
        }

        const float tanX = (std::isfinite(sourceCam.viewToClip.m[0]) && std::fabs(sourceCam.viewToClip.m[0]) > 1e-4f)
                               ? (1.0f / std::fabs(sourceCam.viewToClip.m[0]))
                               : (std::tan(sourceCam.fovYRad * 0.5f) * sourceCam.aspectRatio);
        const float tanY = (std::isfinite(sourceCam.viewToClip.m[5]) && std::fabs(sourceCam.viewToClip.m[5]) > 1e-4f)
                               ? (1.0f / std::fabs(sourceCam.viewToClip.m[5]))
                               : std::tan(sourceCam.fovYRad * 0.5f);
        const float padBonus =
            (mirrorPadActive && widthForCap > 0u)
                ? (std::min) (0.06f, static_cast<float>(padPxForCap) / static_cast<float>(widthForCap))
                : 0.0f;
        const float edgeFraction = 0.06f + 0.5f * std::clamp(baseCfg.overscanZoomIn, 0.0f, 0.25f) + padBonus;
        const float fgEdgeCapDeg =
            (std::min) (math::edgeBudgetAngleDeg(tanX, edgeFraction), math::edgeBudgetAngleDeg(tanY, edgeFraction));
        if (fgEdgeCapDeg > 0.5f && fgEdgeCapDeg < userScaledCap)
        {
            eff.maxAngleDeg = fgEdgeCapDeg;
            eff.fovScaledMaxAngle = false;
        }
    }
    return eff;
}

inline int32_t roundHalfCountSum(int32_t a, int32_t b)
{
    const int64_t sum = static_cast<int64_t>(a) + static_cast<int64_t>(b);
    const int64_t rounded = (sum >= 0) ? ((sum + 1) / 2) : ((sum - 1) / 2);
    return static_cast<int32_t>(std::clamp<int64_t>(rounded,
                                                    static_cast<int64_t>((std::numeric_limits<int32_t>::min)()),
                                                    static_cast<int64_t>((std::numeric_limits<int32_t>::max)())));
}

struct CalibrationCountPair
{
    int32_t dx = 0;
    int32_t dy = 0;
};

inline CalibrationCountPair selectPhaseCalibrationCounts(InputAnchorPhase phase, int32_t dStartX, int32_t dStartY,
                                                         bool hasStart, int32_t dEndX, int32_t dEndY, bool hasEnd,
                                                         int32_t dPrevStartX, int32_t dPrevStartY, bool hasPrevStart,
                                                         int32_t dPrev2StartX, int32_t dPrev2StartY, bool hasPrev2Start,
                                                         int32_t arrivedDx, int32_t arrivedDy)
{
    if (phase == InputAnchorPhase::SimEnd && hasEnd)
        return { dEndX, dEndY };
    if (phase == InputAnchorPhase::PrevSimStart && hasPrevStart)
        return { dPrevStartX, dPrevStartY };
    if (phase == InputAnchorPhase::PrevMidSimStart)
    {
        if (hasPrevStart && hasPrev2Start)
            return { roundHalfCountSum(dPrevStartX, dPrev2StartX), roundHalfCountSum(dPrevStartY, dPrev2StartY) };
        if (hasPrevStart)
            return { dPrevStartX, dPrevStartY };
    }
    if (phase == InputAnchorPhase::Prev2SimStart)
    {
        if (hasPrev2Start)
            return { dPrev2StartX, dPrev2StartY };
        if (hasPrevStart)
            return { dPrevStartX, dPrevStartY };
    }
    if (hasStart)
        return { dStartX, dStartY };
    return { arrivedDx, arrivedDy };
}

inline float smoothDrawAheadReachSec(float prevReachSec, float anchorAgeMs, bool fgActive)
{
    const float sampleSec = std::isfinite(anchorAgeMs) ? std::clamp(anchorAgeMs * 0.001f, 0.0f, 0.20f) : 0.0f;
    if (!std::isfinite(prevReachSec) || prevReachSec <= 1e-4f)
        return sampleSec;
    const float alpha = fgActive ? 0.12f : 0.25f;
    return std::clamp(prevReachSec * (1.0f - alpha) + sampleSec * alpha, 0.0f, 0.20f);
}

inline constexpr float kMaxAutoOrbitPivotMeters = 5.0f;
inline constexpr float kMaxAutoOrbitLateralMeters = 1.2f;

struct OrbitPivotParams
{
    float orbitMeters = 0.0f;
    float lateralMeters = 0.0f;
};

// Resolves 3rd-person orbit pivot distance and lateral offset.
// Manual thirdPersonPivotMeters (> 0.35m) is honoured under both 1x and FG regardless of charMaskActive.
// Auto-estimated pivot distance is bounded to kMaxAutoOrbitPivotMeters so walking+turning spikes never
// over-translate foreground geometry on small turns.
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
        out.orbitMeters = std::min(estimatedPivotDist, kMaxAutoOrbitPivotMeters);
    }

    if (out.orbitMeters > 0.0f && !useUniversalPath && std::isfinite(estimatedPivotLateral))
        out.lateralMeters = std::clamp(estimatedPivotLateral, -kMaxAutoOrbitLateralMeters, kMaxAutoOrbitLateralMeters);
    return out;
}

// Smoothly blends per-present orbit pivot distance and lateral offset to prevent foreground eye-offset
// jumps during dynamic third-person camera boom changes (walk/cover/ADS transitions).
inline OrbitPivotParams smoothOrbitPivot(const OrbitPivotParams& prev, const OrbitPivotParams& target, bool fgActive)
{
    if (!std::isfinite(target.orbitMeters) || target.orbitMeters <= 1e-4f)
    {
        if (!std::isfinite(prev.orbitMeters) || prev.orbitMeters <= 0.05f)
            return {};
        const float decay = fgActive ? 0.90f : 0.85f;
        OrbitPivotParams out {};
        out.orbitMeters = prev.orbitMeters * decay;
        out.lateralMeters = std::isfinite(prev.lateralMeters) ? prev.lateralMeters * decay : 0.0f;
        if (out.orbitMeters <= 0.05f)
            return {};
        return out;
    }

    const float tgtLat = std::isfinite(target.lateralMeters) ? target.lateralMeters : 0.0f;
    if (!std::isfinite(prev.orbitMeters) || prev.orbitMeters <= 1e-4f)
        return { target.orbitMeters, tgtLat };

    const float prevLat = std::isfinite(prev.lateralMeters) ? prev.lateralMeters : 0.0f;
    const float alpha = fgActive ? 0.08f : 0.12f;
    return {
        prev.orbitMeters * (1.0f - alpha) + target.orbitMeters * alpha,
        prevLat * (1.0f - alpha) + tgtLat * alpha,
    };
}

// D3D12 resource state policy helpers (portable bitmasks matching D3D12_RESOURCE_STATES).
inline constexpr uint32_t kD3d12StateCommon = 0u;
inline constexpr uint32_t kD3d12StateNonPixelSrv = 0x40u;
inline constexpr uint32_t kD3d12StatePixelSrv = 0x80u;
inline constexpr uint32_t kD3d12StateCopySource = 0x800u;

inline bool isKnownResourceStatePolicy(uint32_t state) { return state != kUnknownResourceState; }

// Transitions any known state that does not already include COPY_SOURCE, including COMMON (0u),
// so mid-command-list copies never leave a resource implicitly promoted out of COMMON.
inline bool shouldTransitionToCopySourcePolicy(uint32_t state)
{
    return state != kUnknownResourceState && (state & kD3d12StateCopySource) == 0u;
}

// Safe states for Present-time live reads/copies: COMMON (0u), COPY_SOURCE, or pure SRV read states.
// kUnknownResourceState (UINT32_MAX) is always rejected.
inline bool isSafeLiveCopyStatePolicy(uint32_t state)
{
    if (state == kUnknownResourceState)
        return false;
    if (state == kD3d12StateCommon || (state & kD3d12StateCopySource) != 0u)
        return true;
    constexpr uint32_t kSafeSrvReadMask = kD3d12StateNonPixelSrv | kD3d12StatePixelSrv;
    return (state & kSafeSrvReadMask) != 0u && (state & ~kSafeSrvReadMask) == 0u;
}

// Projection parameters for linear-depth extraction in gun_mask_cs and character_mask_cs.
// Supports both left-handed (m[11] ~= +1) and right-handed (m[11] ~= -1) perspective matrices:
//   ndc.z = (m[10] * z_view + m[14]) / (m[11] * z_view) = (m[11] * m[10]) + m[14] / dist
// where dist = m[11] * z_view > 0.
struct DepthMaskProjectionParams
{
    float effM10 = 0.0f;
    float m14 = 0.0f;
    float nearestDepth = 0.0f;
    bool rightHanded = false;
};

inline bool tryComputeDepthMaskProjectionParams(const Mat4& viewToClip, float gunDistanceMeters,
                                                DepthMaskProjectionParams& out)
{
    out = DepthMaskProjectionParams {};
    const float m10 = viewToClip.m[10];
    const float m11 = viewToClip.m[11];
    const float m14 = viewToClip.m[14];
    if (!std::isfinite(m10) || !std::isfinite(m11) || !std::isfinite(m14))
        return false;
    if (std::fabs(std::fabs(m11) - 1.0f) >= 1e-3f || std::fabs(m14) <= 1e-6f)
        return false;

    const float wSign = (m11 < 0.0f) ? -1.0f : 1.0f;
    out.effM10 = wSign * m10;
    out.m14 = m14;
    out.rightHanded = (wSign < 0.0f);
    if (std::isfinite(gunDistanceMeters) && gunDistanceMeters > 1e-4f)
        out.nearestDepth = out.effM10 + m14 / gunDistanceMeters;
    return std::isfinite(out.effM10) && std::isfinite(out.nearestDepth);
}

// Portable DXGI format / color space constants used by HUD color-mode & compatibility policies.
inline constexpr uint32_t kDxgiFmtR16G16B16A16Typeless = 9u;
inline constexpr uint32_t kDxgiFmtR16G16B16A16Float = 10u;
inline constexpr uint32_t kDxgiFmtR10G10B10A2Typeless = 23u;
inline constexpr uint32_t kDxgiFmtR10G10B10A2Unorm = 24u;
inline constexpr uint32_t kDxgiFmtR11G11B10Float = 26u;
inline constexpr uint32_t kDxgiFmtR8G8B8A8Typeless = 27u;
inline constexpr uint32_t kDxgiFmtR8G8B8A8Unorm = 28u;
inline constexpr uint32_t kDxgiFmtR8G8B8A8UnormSrgb = 29u;
inline constexpr uint32_t kDxgiFmtB8G8R8A8Unorm = 87u;
inline constexpr uint32_t kDxgiFmtB8G8R8A8Typeless = 90u;
inline constexpr uint32_t kDxgiFmtB8G8R8A8UnormSrgb = 91u;

inline constexpr uint32_t kDxgiColorSpaceRgbFullG22P709 = 0u;
inline constexpr uint32_t kDxgiColorSpaceRgbFullG10P709 = 1u; // FP16 linear scRGB
inline constexpr uint32_t kDxgiColorSpaceRgbStudioG22P709 = 2u;
inline constexpr uint32_t kDxgiColorSpaceRgbFullG2084P2020 = 12u; // HDR10 PQ
inline constexpr uint32_t kDxgiColorSpaceRgbStudioG2084P2020 = 14u;
inline constexpr uint32_t kDxgiColorSpaceRgbFullG22P2020 = 17u;

// Maps (DXGI_FORMAT, optional DXGI_COLOR_SPACE_TYPE) to hud_diff_cs / temporal_hud_update_cs ColorMode:
//   0.0f = SDR UNORM, 1.0f = HDR10 PQ, 2.0f = FP16 linear scRGB.
// When dxgiColorSpace is provided (not kUnspecifiedColorSpace), it takes precedence so 10-bit SDR
// (R10G10B10A2_UNORM + G22_NONE_P709) is not misclassified as HDR10 PQ.
inline float hudColorModeForSwapChain(uint32_t readableDxgiFormat, uint32_t dxgiColorSpace = kUnspecifiedColorSpace)
{
    if (dxgiColorSpace != kUnspecifiedColorSpace)
    {
        if (dxgiColorSpace == kDxgiColorSpaceRgbFullG10P709)
            return 2.0f;
        if (dxgiColorSpace == kDxgiColorSpaceRgbFullG2084P2020 || dxgiColorSpace == kDxgiColorSpaceRgbStudioG2084P2020)
            return 1.0f;
        if (dxgiColorSpace == kDxgiColorSpaceRgbFullG22P709 || dxgiColorSpace == kDxgiColorSpaceRgbStudioG22P709 ||
            dxgiColorSpace == kDxgiColorSpaceRgbFullG22P2020)
            return 0.0f;
    }

    if (readableDxgiFormat == kDxgiFmtR16G16B16A16Float)
        return 2.0f;
    if (readableDxgiFormat == kDxgiFmtR10G10B10A2Unorm)
        return 1.0f;
    return 0.0f;
}

inline bool isSrgbColorFormatPolicy(uint32_t rawDxgiFormat)
{
    return rawDxgiFormat == kDxgiFmtR8G8B8A8UnormSrgb || rawDxgiFormat == kDxgiFmtB8G8R8A8UnormSrgb;
}

inline bool isLinearFloatColorFormatPolicy(uint32_t rawDxgiFormat)
{
    return rawDxgiFormat == kDxgiFmtR16G16B16A16Float || rawDxgiFormat == kDxgiFmtR16G16B16A16Typeless ||
           rawDxgiFormat == kDxgiFmtR11G11B10Float;
}

inline bool isSupportedHudlessColorFormatPolicy(uint32_t rawDxgiFormat)
{
    switch (rawDxgiFormat)
    {
    case kDxgiFmtR8G8B8A8Typeless:
    case kDxgiFmtR8G8B8A8Unorm:
    case kDxgiFmtR8G8B8A8UnormSrgb:
    case kDxgiFmtB8G8R8A8Typeless:
    case kDxgiFmtB8G8R8A8Unorm:
    case kDxgiFmtB8G8R8A8UnormSrgb:
    case kDxgiFmtR10G10B10A2Typeless:
    case kDxgiFmtR10G10B10A2Unorm:
    case kDxgiFmtR16G16B16A16Typeless:
    case kDxgiFmtR16G16B16A16Float:
    case kDxgiFmtR11G11B10Float:
        return true;
    default:
        return false;
    }
}

// Determines whether a HUD-less color buffer can be compared against the backbuffer in hud_diff_cs.
// Allows cross-format HDR/SDR pairs (e.g., FP16/R11G11B10 HUD-less vs R10G10B10A2 HDR10 swapchain,
// or R8G8B8A8 vs B8G8R8A8), while rejecting mismatched sRGB vs linear-float encodings.
inline bool areHudlessFormatsCompatible(uint32_t bbRawFormat, uint32_t hlRawFormat)
{
    if (!isSupportedHudlessColorFormatPolicy(bbRawFormat) || !isSupportedHudlessColorFormatPolicy(hlRawFormat))
        return false;

    if ((isSrgbColorFormatPolicy(bbRawFormat) && isLinearFloatColorFormatPolicy(hlRawFormat)) ||
        (isSrgbColorFormatPolicy(hlRawFormat) && isLinearFloatColorFormatPolicy(bbRawFormat)))
    {
        return false;
    }

    return true;
}

// Typed alternative to positional onStreamlineResources() arguments.
// All resource states default to kUnknownResourceState (never 0 / COMMON).
struct StreamlineResourceTag
{
    uint32_t frameId = 0u;
    void* depth = nullptr;
    uint32_t depthState = kUnknownResourceState;
    uint32_t depthWidth = 0u;
    uint32_t depthHeight = 0u;
    uint32_t depthLifecycle = 0u;

    void* hudless = nullptr;
    uint32_t hudlessState = kUnknownResourceState;
    uint32_t hudlessLifecycle = 0u;

    void* motionVectors = nullptr;
    uint32_t mvState = kUnknownResourceState;
    uint32_t mvWidth = 0u;
    uint32_t mvHeight = 0u;
    float mvScaleX = 1.0f;
    float mvScaleY = 1.0f;

    void* uiColorAlpha = nullptr;
    uint32_t uiColorAlphaState = kUnknownResourceState;
    uint32_t uiColorAlphaFormat = 0u;
    uint32_t uiColorAlphaWidth = 0u;
    uint32_t uiColorAlphaHeight = 0u;
    bool uiPremultiplied = false;
};

inline constexpr uint32_t kFgSourceModeAuto = 0u;
inline constexpr uint32_t kFgSourceModeExplicit = 1u; // OptiFG / FSR-FG / XeFG explicit per-present metadata
inline constexpr uint32_t kFgSourceModeDlssgQueue = 2u;

inline const char* fgSourceModeName(uint32_t mode)
{
    switch (mode)
    {
    case kFgSourceModeExplicit:
        return "explicit";
    case kFgSourceModeDlssgQueue:
        return "dlssg";
    default:
        return "auto";
    }
}

// Explicit per-present metadata (alternative to async ePresentStart cadence guessing).
struct PresentFrameMeta
{
    uint32_t frameId = 0u;
    bool hasExplicitFg = false;
    uint32_t prevFrameId = 0u;
    uint32_t curFrameId = 0u;
    float phaseT = 1.0f;
    bool isGenerated = false;
    uint32_t swapChainBackBufferIndex = UINT32_MAX;
    bool forceDisableUiHud = false;
    uint32_t fgSourceMode = 0u; // 0 = auto cadence, 1 = OptiFG/FSR-FG/XeFG explicit, 2 = DLSS-G queue
    uint32_t fgMultiplier = 0u; // 0 = legacy infer (2u/1u); >0 = exact multiplier (e.g. 4u)
    uint32_t fgSubIndex = 0u;   // 0-based: 0..M-2 for generated frames, M-1 for real/base frame
};

inline bool hasExplicitFgMeta(const PresentFrameMeta& meta)
{
    return meta.hasExplicitFg || meta.fgMultiplier > 1u || meta.fgSourceMode != kFgSourceModeAuto;
}

struct ExplicitFgParams
{
    uint32_t multiplier = 1u;
    uint32_t subIndex = 0u;
    float phaseT = 1.0f;
    bool isGenerated = false;
    uint32_t fgSourceMode = kFgSourceModeExplicit;
};

inline ExplicitFgParams resolveExplicitFgParams(const PresentFrameMeta& meta, bool hostFgActive,
                                                uint32_t maxMultiplier = 6u)
{
    ExplicitFgParams out {};
    out.fgSourceMode = (meta.fgSourceMode <= kFgSourceModeDlssgQueue) ? meta.fgSourceMode : kFgSourceModeExplicit;
    if (out.fgSourceMode == kFgSourceModeAuto)
        out.fgSourceMode = kFgSourceModeExplicit;
    out.phaseT = std::isfinite(meta.phaseT) ? std::clamp(meta.phaseT, 0.0f, 1.0f) : 1.0f;
    out.isGenerated = meta.isGenerated;
    if (meta.fgMultiplier > 0u)
    {
        const uint32_t cap = (maxMultiplier >= 1u) ? maxMultiplier : 6u;
        out.multiplier = std::clamp(meta.fgMultiplier, 1u, cap);
    }
    else
    {
        out.multiplier = (out.isGenerated || out.phaseT < 0.999f || hostFgActive) ? 2u : 1u;
    }

    if (out.multiplier <= 1u)
    {
        out.subIndex = 0u;
        out.isGenerated = false;
        out.phaseT = 1.0f;
    }
    else if (meta.fgMultiplier > 0u)
    {
        out.subIndex = (meta.fgSubIndex < (out.multiplier - 1u)) ? meta.fgSubIndex : (out.multiplier - 1u);
    }
    else
    {
        out.subIndex = out.isGenerated ? 0u : (out.multiplier - 1u);
    }
    return out;
}

// Computes a shared FG soft-cap angle (degrees) anchored on the common (anchorCam -> targetCam) delta.
// Returns the exact same C0-continuous cap in [0.5, baseMaxDeg] for both generated frames (any fgPhaseT)
// and real frames so generated frames never hit a tighter cap early and sawtooth.
inline float computeUnifiedFgMaxAngleDeg(float baseMaxDeg, float fgPhaseT, float anchorToTargetYawDeg,
                                         float anchorToTargetPitchDeg, bool isGenerated)
{
    (void) fgPhaseT;
    (void) isGenerated;
    const float safeBase = std::isfinite(baseMaxDeg) ? std::clamp(baseMaxDeg, 0.5f, 45.0f) : 0.5f;
    const float yaw = std::isfinite(anchorToTargetYawDeg) ? anchorToTargetYawDeg : 0.0f;
    const float pitch = std::isfinite(anchorToTargetPitchDeg) ? anchorToTargetPitchDeg : 0.0f;
    const float anchorDelta = std::hypot(yaw, pitch);
    if (!std::isfinite(anchorDelta) || anchorDelta <= safeBase)
        return safeBase;

    const float knee = 0.70f * safeBase;
    const float headroom = safeBase - knee;
    const float cappedShared =
        (headroom > 1e-5f) ? (knee + headroom * std::tanh((anchorDelta - knee) / headroom)) : safeBase;
    const float excess = (anchorDelta - safeBase) / safeBase;
    const float blend = std::tanh(excess * 2.0f);
    const float unified = safeBase * (1.0f - blend) + cappedShared * blend;
    return std::clamp(unified, 0.5f, safeBase);
}

// Latewarp.IsRenderedFrame policy:
// - In 1x (!fgActive), every frame is genuinely rendered -> true (1u).
// - Under FG (2x-6x), always send 0u (restoring v0.8.1's ghost-free behavior); toggling 1u/0u
//   causes heavy ghosting in nvngx_latewarp.dll on XeFG.
inline bool computeIsRenderedFrame(bool fgActive, bool hasExplicitFgSource, bool isGenerated)
{
    (void) hasExplicitFgSource;
    (void) isGenerated;
    return !fgActive;
}

// Rejects stale/fallback cameras when updating native Turn-to-GPU latency while disabled.
inline bool shouldUpdateDisabledNativeLatency(bool exactCameraMatch, bool streamlineCamFresh,
                                              bool streamlineMarkersFresh, uint64_t nowUs, uint64_t anchorUs)
{
    return exactCameraMatch && streamlineCamFresh && streamlineMarkersFresh && nowUs > anchorUs &&
           (nowUs - anchorUs) <= 150000ull;
}

// Resets latency EMAs across enable/disable toggles and FG multiplier transitions (e.g. 1x <-> 4x).
inline bool shouldResetLatencyEmas(bool prevValid, bool prevEnabled, bool curEnabled, uint32_t prevFgMult,
                                   uint32_t curFgMult)
{
    if (!prevValid)
        return false;
    if (prevEnabled != curEnabled)
        return true;
    return prevFgMult > 0u && curFgMult > 0u && prevFgMult != curFgMult;
}

// Resets the input-anchor phase probe on 1x <-> FG transitions or steady FG multiplier changes
// so a phase locked under FG (e.g. simStart in 4x) does not persist after toggling to 1x.
inline bool shouldResetInputAnchorPhaseOnFgChange(uint32_t prevFgMult, uint32_t curFgMult, bool curIsSteady)
{
    if (prevFgMult == 0u || curFgMult == 0u || prevFgMult == curFgMult)
        return false;
    const bool prevIsFg = prevFgMult > 1u;
    const bool curIsFg = curFgMult > 1u;
    if (prevIsFg != curIsFg)
        return true;
    return curIsSteady;
}

// Bounded fade-out state for small CameraStillDuringMouse exits in 1x (avoids hard ~0.5 deg snaps
// to raw unwarped frames without ever holding stale warps over pause menus or large flicks).
inline constexpr float kStillFadeDecay = 0.62f;
inline constexpr float kStillFadeMinDeg = 0.04f;
inline constexpr float kStillFadeMaxStartDeg = 2.5f;
inline constexpr uint32_t kStillFadeMaxFrames = 8u;

inline bool stepStillFadeOut(bool fgActive, float prevYawDeg, float prevPitchDeg, uint32_t& ioFramesUsed,
                             float& outYawDeg, float& outPitchDeg)
{
    outYawDeg = 0.0f;
    outPitchDeg = 0.0f;
    if (fgActive || !std::isfinite(prevYawDeg) || !std::isfinite(prevPitchDeg) || ioFramesUsed >= kStillFadeMaxFrames)
    {
        ioFramesUsed = 0u;
        return false;
    }
    const float magDeg = std::hypot(prevYawDeg, prevPitchDeg);
    if (ioFramesUsed == 0u && magDeg > kStillFadeMaxStartDeg)
        return false;
    const float nextYaw = prevYawDeg * kStillFadeDecay;
    const float nextPitch = prevPitchDeg * kStillFadeDecay;
    if (std::hypot(nextYaw, nextPitch) < kStillFadeMinDeg)
    {
        ioFramesUsed = 0u;
        return false;
    }
    ++ioFramesUsed;
    outYawDeg = nextYaw;
    outPitchDeg = nextPitch;
    return true;
}

struct ExplicitFgTimingResult
{
    float baseMs = 0.0f;
    float spanMs = 0.0f;
    uint64_t targetEarlierUs = 0ull;
};

// Tracks per-subIndex arrival timing relative to the real (base) present for explicit FG sources
// (e.g. XeFGPacing hints, DlssgQueue). Compensates non-linear burst clumping under FgTimingMode::Auto
// without adding latency when presents are already evenly spaced.
class ExplicitFgTimingTracker
{
  public:
    static constexpr uint32_t kMaxMult = 6u;
    static constexpr uint64_t kMinBaseUs = 2000ull;
    static constexpr uint64_t kMaxBaseUs = 250000ull;

    void reset()
    {
        activeMult_ = 0u;
        lastCurFrameId_ = 0u;
        lastCurFrameStartUs_ = 0ull;
        baseFrameUs_ = 0ull;
        cycleFrameId_ = 0u;
        subPresentUs_.fill(0ull);
        subPresentValid_.fill(false);
        beforeBaseUs_.fill(0ull);
        beforeBaseValid_.fill(false);
    }

    ExplicitFgTimingResult observe(uint32_t curFrameId, uint32_t multiplier, uint32_t subIndex, bool isGenerated,
                                   uint64_t presentNowUs, FgTimingMode timingMode)
    {
        const uint32_t mult = std::clamp(multiplier, 1u, kMaxMult);
        const uint32_t sub = (std::min) (subIndex, mult - 1u);
        if (mult <= 1u)
        {
            reset();
            return {};
        }
        if (activeMult_ != mult)
        {
            reset();
            activeMult_ = mult;
        }

        // Track base frame period via curFrameId transitions (or subIndex == 0 when curFrameId == 0).
        if (curFrameId != 0u)
        {
            if (curFrameId != lastCurFrameId_)
            {
                if (lastCurFrameId_ != 0u && lastCurFrameStartUs_ != 0ull && presentNowUs > lastCurFrameStartUs_)
                {
                    const uint64_t rawDtUs = presentNowUs - lastCurFrameStartUs_;
                    if (rawDtUs >= kMinBaseUs && rawDtUs <= kMaxBaseUs)
                    {
                        baseFrameUs_ = (baseFrameUs_ > 0ull) ? ((baseFrameUs_ * 3ull + rawDtUs) / 4ull) : rawDtUs;
                    }
                }
                lastCurFrameId_ = curFrameId;
                lastCurFrameStartUs_ = presentNowUs;
            }
        }
        else if (sub == 0u)
        {
            if (lastCurFrameStartUs_ != 0ull && presentNowUs > lastCurFrameStartUs_)
            {
                const uint64_t rawDtUs = presentNowUs - lastCurFrameStartUs_;
                if (rawDtUs >= kMinBaseUs && rawDtUs <= kMaxBaseUs)
                {
                    baseFrameUs_ = (baseFrameUs_ > 0ull) ? ((baseFrameUs_ * 3ull + rawDtUs) / 4ull) : rawDtUs;
                }
            }
            lastCurFrameStartUs_ = presentNowUs;
        }

        // Per-subIndex arrival timing relative to the cycle's real (base) present.
        if ((curFrameId != 0u && curFrameId != cycleFrameId_) || (curFrameId == 0u && sub == 0u))
        {
            subPresentValid_.fill(false);
            cycleFrameId_ = curFrameId;
        }

        if (isGenerated && (sub + 1u) < mult)
        {
            subPresentUs_[sub] = presentNowUs;
            subPresentValid_[sub] = true;
        }
        else if (!isGenerated)
        {
            for (uint32_t s = 0u; s + 1u < mult; ++s)
            {
                if (subPresentValid_[s] && presentNowUs >= subPresentUs_[s])
                {
                    const uint64_t dtBeforeBase = presentNowUs - subPresentUs_[s];
                    if (dtBeforeBase <= kMaxBaseUs)
                    {
                        beforeBaseUs_[s] =
                            beforeBaseValid_[s] ? ((beforeBaseUs_[s] * 3ull + dtBeforeBase) / 4ull) : dtBeforeBase;
                        beforeBaseValid_[s] = true;
                    }
                }
            }
            subPresentValid_.fill(false);
        }

        uint64_t targetEarlierUs = 0ull;
        if (isGenerated && baseFrameUs_ > 0ull)
        {
            const uint64_t idealBeforeBaseUs =
                (baseFrameUs_ * static_cast<uint64_t>(mult - 1u - sub)) / static_cast<uint64_t>(mult);
            if (timingMode == FgTimingMode::Spaced)
            {
                targetEarlierUs = 0ull;
            }
            else if (timingMode == FgTimingMode::Original)
            {
                targetEarlierUs = idealBeforeBaseUs;
            }
            else
            {
                if (beforeBaseValid_[sub])
                {
                    targetEarlierUs =
                        (idealBeforeBaseUs > beforeBaseUs_[sub]) ? (idealBeforeBaseUs - beforeBaseUs_[sub]) : 0ull;
                }
                else if (beforeBaseValid_[0] && mult > 1u)
                {
                    const uint64_t est =
                        (beforeBaseUs_[0] * static_cast<uint64_t>(mult - 1u - sub)) / static_cast<uint64_t>(mult - 1u);
                    targetEarlierUs = (idealBeforeBaseUs > est) ? (idealBeforeBaseUs - est) : 0ull;
                }
            }
        }

        return ExplicitFgTimingResult {
            baseFrameUs_ > 0ull ? (static_cast<float>(baseFrameUs_) / 1000.0f) : 0.0f,
            beforeBaseValid_[0] ? (static_cast<float>(beforeBaseUs_[0]) / 1000.0f) : 0.0f,
            targetEarlierUs,
        };
    }

  private:
    uint32_t activeMult_ = 0u;
    uint32_t lastCurFrameId_ = 0u;
    uint64_t lastCurFrameStartUs_ = 0ull;
    uint64_t baseFrameUs_ = 0ull;
    uint32_t cycleFrameId_ = 0u;
    std::array<uint64_t, kMaxMult> subPresentUs_ {};
    std::array<bool, kMaxMult> subPresentValid_ {};
    std::array<uint64_t, kMaxMult> beforeBaseUs_ {};
    std::array<bool, kMaxMult> beforeBaseValid_ {};
};

} // namespace reflex2
