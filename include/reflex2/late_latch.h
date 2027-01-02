#pragma once
// Portable header-only late-latching state machine, GPU clock calibration,
// and rolling telemetry metrics for Reflex 2 Frame Warp.
// Zero Win32/D3D12 dependencies so unit tests run on both Linux and Windows.

#include "reflex2/math.h"
#include "reflex2/raw_input.h"
#include "reflex2/types.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

namespace reflex2
{

enum class LateLatchSlotState : uint8_t
{
    Idle = 0,
    PreWarpSubmitted = 1,
    Latched = 2,
    TimedOut = 3,
    Cancelled = 4,
};

inline const char* lateLatchSlotStateName(LateLatchSlotState s)
{
    switch (s)
    {
    case LateLatchSlotState::Idle:
        return "Idle";
    case LateLatchSlotState::PreWarpSubmitted:
        return "PreWarpSubmitted";
    case LateLatchSlotState::Latched:
        return "Latched";
    case LateLatchSlotState::TimedOut:
        return "TimedOut";
    case LateLatchSlotState::Cancelled:
        return "Cancelled";
    }
    return "Unknown";
}

inline bool isValidLateLatchTransition(LateLatchSlotState from, LateLatchSlotState to)
{
    switch (from)
    {
    case LateLatchSlotState::Idle:
        return to == LateLatchSlotState::PreWarpSubmitted;
    case LateLatchSlotState::PreWarpSubmitted:
        return to == LateLatchSlotState::Latched || to == LateLatchSlotState::TimedOut ||
               to == LateLatchSlotState::Cancelled;
    case LateLatchSlotState::Latched:
    case LateLatchSlotState::TimedOut:
    case LateLatchSlotState::Cancelled:
        return to == LateLatchSlotState::Idle;
    }
    return false;
}

inline bool tryTransitionLateLatchState(std::atomic<LateLatchSlotState>& state, LateLatchSlotState expected,
                                        LateLatchSlotState next)
{
    if (!isValidLateLatchTransition(expected, next))
        return false;
    return state.compare_exchange_strong(expected, next, std::memory_order_acq_rel, std::memory_order_acquire);
}

inline void resetLateLatchState(std::atomic<LateLatchSlotState>& state)
{
    state.store(LateLatchSlotState::Idle, std::memory_order_release);
}

// Computes the bounded wait budget (microseconds) for LateLatchMode::BoundedPresentWait:
//   clamp(avgFrameTimeMs * 0.75f, 0.0f, maxWaitMs) * 1000.0f
inline uint64_t computeBoundedPresentWaitUs(float avgFrameTimeMs, float maxWaitMs)
{
    if (!std::isfinite(avgFrameTimeMs) || !std::isfinite(maxWaitMs) || avgFrameTimeMs <= 0.0f || maxWaitMs <= 0.0f)
        return 0ull;
    const float clampedMs = std::clamp(avgFrameTimeMs * 0.75f, 0.0f, maxWaitMs);
    const double us = std::round(static_cast<double>(clampedMs) * 1000.0);
    if (!std::isfinite(us) || us <= 0.0)
        return 0ull;
    if (us >= static_cast<double>((std::numeric_limits<uint64_t>::max)()))
        return (std::numeric_limits<uint64_t>::max)();
    return static_cast<uint64_t>(us);
}

namespace late_latch_detail
{

inline bool ticksToUsUnsignedRounded(uint64_t ticks, uint64_t freqHz, uint64_t& outUs)
{
    outUs = 0ull;
    if (freqHz == 0ull || freqHz == UINT64_MAX)
        return false;
    const uint64_t secs = ticks / freqHz;
    const uint64_t rem = ticks % freqHz;
    if (secs > (std::numeric_limits<uint64_t>::max)() / 1000000ull)
        return false;
    const uint64_t baseUs = secs * 1000000ull;
    uint64_t fracUs = 0ull;
    if (rem <= (std::numeric_limits<uint64_t>::max)() / 1000000ull)
    {
        const uint64_t num = rem * 1000000ull;
        const uint64_t half = freqHz / 2ull;
        fracUs = (num <= (std::numeric_limits<uint64_t>::max)() - half) ? ((num + half) / freqHz) : (num / freqHz);
    }
    else
    {
        const long double scaled = (static_cast<long double>(rem) * 1000000.0L) / static_cast<long double>(freqHz);
        if (!std::isfinite(scaled) || scaled < 0.0L)
            return false;
        fracUs = static_cast<uint64_t>(std::llround(scaled));
    }
    if (baseUs > (std::numeric_limits<uint64_t>::max)() - fracUs)
        return false;
    outUs = baseUs + fracUs;
    return true;
}

} // namespace late_latch_detail

// Converts a GPU timestamp tick into host QPC microseconds using a calibrated (gpuCalTick, cpuCalTick) pair.
// Uses split quotient/remainder arithmetic so large QPC/GPU tick counters avoid FP64 precision erosion.
inline bool tryComputeGpuClockCalibrationToUs(uint64_t gpuTick, uint64_t gpuFreqHz, uint64_t gpuCalTick,
                                              uint64_t cpuCalTick, uint64_t cpuFreqHz, int64_t& outUs)
{
    outUs = 0;
    if (gpuFreqHz == 0ull || gpuFreqHz == UINT64_MAX || cpuFreqHz == 0ull || cpuFreqHz == UINT64_MAX)
        return false;

    uint64_t cpuBaseUs = 0ull;
    if (!late_latch_detail::ticksToUsUnsignedRounded(cpuCalTick, cpuFreqHz, cpuBaseUs))
        return false;

    const bool forward = (gpuTick >= gpuCalTick);
    const uint64_t gpuMag = forward ? (gpuTick - gpuCalTick) : (gpuCalTick - gpuTick);
    uint64_t gpuDeltaUs = 0ull;
    if (!late_latch_detail::ticksToUsUnsignedRounded(gpuMag, gpuFreqHz, gpuDeltaUs))
        return false;

    constexpr uint64_t kI64Max = static_cast<uint64_t>((std::numeric_limits<int64_t>::max)());
    if (forward)
    {
        if (cpuBaseUs > kI64Max || gpuDeltaUs > kI64Max - cpuBaseUs)
            return false;
        outUs = static_cast<int64_t>(cpuBaseUs + gpuDeltaUs);
        return true;
    }

    if (cpuBaseUs >= gpuDeltaUs)
    {
        const uint64_t res = cpuBaseUs - gpuDeltaUs;
        if (res > kI64Max)
            return false;
        outUs = static_cast<int64_t>(res);
        return true;
    }
    const uint64_t negMag = gpuDeltaUs - cpuBaseUs;
    if (negMag > kI64Max)
        return false;
    outUs = -static_cast<int64_t>(negMag);
    return true;
}

inline int64_t computeGpuClockCalibrationToUs(uint64_t gpuTick, uint64_t gpuFreqHz, uint64_t gpuCalTick,
                                              uint64_t cpuCalTick, uint64_t cpuFreqHz)
{
    int64_t outUs = 0;
    return tryComputeGpuClockCalibrationToUs(gpuTick, gpuFreqHz, gpuCalTick, cpuCalTick, cpuFreqHz, outUs) ? outUs : 0;
}

struct LateLatchTelemetry
{
    uint64_t renderQueueWaitUs = 0;
    uint64_t lateLatchGainUs = 0;
    uint64_t totalTurnToGpuUs = 0;
};

// Computes late-latch and end-to-end Turn-to-GPU timing from microsecond timestamps.
// When anchorMouseUs == 0, totalTurnToGpuUs falls back to (gpuWarpDoneUs - submitUs).
inline LateLatchTelemetry computeLateLatchTelemetry(uint64_t submitUs, uint64_t preWarpDoneUs, uint64_t cpuLatchUs,
                                                    uint64_t gpuWarpDoneUs, uint64_t anchorMouseUs = 0ull)
{
    LateLatchTelemetry out {};
    out.renderQueueWaitUs = (preWarpDoneUs > submitUs) ? (preWarpDoneUs - submitUs) : 0ull;
    out.lateLatchGainUs = (cpuLatchUs > submitUs) ? (cpuLatchUs - submitUs) : 0ull;
    const uint64_t originUs = (anchorMouseUs > 0ull) ? anchorMouseUs : submitUs;
    out.totalTurnToGpuUs = (gpuWarpDoneUs > originUs) ? (gpuWarpDoneUs - originUs) : 0ull;
    return out;
}

// Rolling EMA + p95 tracker (last 128 latch samples) for late-latching diagnostics.
class LateLatchMetrics
{
  public:
    static constexpr size_t kWindowSize = 128u;

    void reset()
    {
        gainWindow_.fill(0.0f);
        gainNext_ = 0u;
        gainCount_ = 0u;
        avgGainMs_ = 0.0f;
        avgPreWarpWaitMs_ = 0.0f;
        latchCount_ = 0u;
        missedCount_ = 0u;
    }

    void recordLatch(double gainMs, double preWarpWaitMs)
    {
        const float safeGain =
            (std::isfinite(gainMs) && gainMs > 0.0) ? static_cast<float>((std::min) (gainMs, 200.0)) : 0.0f;
        const float safeWait = (std::isfinite(preWarpWaitMs) && preWarpWaitMs > 0.0)
                                   ? static_cast<float>((std::min) (preWarpWaitMs, 200.0))
                                   : 0.0f;

        gainWindow_[gainNext_] = safeGain;
        gainNext_ = (gainNext_ + 1u) % kWindowSize;
        if (gainCount_ < kWindowSize)
            ++gainCount_;

        if (latchCount_ == 0u)
            avgGainMs_ = safeGain;
        else
            avgGainMs_ = avgGainMs_ * 0.88f + safeGain * 0.12f;

        if (avgPreWarpWaitMs_ <= 0.0f)
            avgPreWarpWaitMs_ = safeWait;
        else
            avgPreWarpWaitMs_ = avgPreWarpWaitMs_ * 0.88f + safeWait * 0.12f;

        ++latchCount_;
    }

    void recordWatchdogMiss(double preWarpWaitMs = 0.0)
    {
        if (std::isfinite(preWarpWaitMs) && preWarpWaitMs > 0.0)
        {
            const float safeWait = static_cast<float>((std::min) (preWarpWaitMs, 200.0));
            avgPreWarpWaitMs_ = (avgPreWarpWaitMs_ <= 0.0f) ? safeWait : (avgPreWarpWaitMs_ * 0.88f + safeWait * 0.12f);
        }
        ++missedCount_;
    }

    float avgGainMs() const { return avgGainMs_; }
    float avgPreWarpWaitMs() const { return avgPreWarpWaitMs_; }
    uint64_t latchCount() const { return latchCount_; }
    uint64_t missedCount() const { return missedCount_; }

    float p95GainMs() const
    {
        if (gainCount_ == 0u)
            return 0.0f;
        std::array<float, kWindowSize> sorted {};
        std::memcpy(sorted.data(), gainWindow_.data(), gainCount_ * sizeof(float));
        std::sort(sorted.begin(), sorted.begin() + static_cast<ptrdiff_t>(gainCount_));
        const size_t idx = static_cast<size_t>(std::ceil(0.95 * static_cast<double>(gainCount_))) - 1u;
        return sorted[(std::min) (idx, gainCount_ - 1u)];
    }

  private:
    std::array<float, kWindowSize> gainWindow_ {};
    size_t gainNext_ = 0u;
    size_t gainCount_ = 0u;
    float avgGainMs_ = 0.0f;
    float avgPreWarpWaitMs_ = 0.0f;
    uint64_t latchCount_ = 0u;
    uint64_t missedCount_ = 0u;
};

// Immutable per-job snapshot handed from the present thread to LateLatchThread so the worker
// never touches stateMutex_ or CameraTracker::mutex_.
struct LateLatchJob
{
    uint32_t slotIdx = 0u;
    uint64_t latchSeq = 0ull;
    uint64_t submitUs = 0ull;
    uint64_t deadlineUs = 0ull;
    uint8_t* matrixMap = nullptr;

    CameraConstants sourceCam {};
    CameraConstants anchorCam {};
    Vec3 worldUpHint {};
    bool hasWorldUpHint = false;
    Mat4 centeredRenderedW2V {};
    Mat4 renderedProjForWarp {};
    float overscanZoomIn = 0.0f;
    float debugZoomOut = 0.0f;
    float padInvScaleX = 1.0f;
    float padInvScaleY = 1.0f;
    bool mirrorPadActive = false;

    float orbitMeters = 0.0f;
    float orbitLateralMeters = 0.0f;
    float translationLeadOffset[3] {};
    float latencyReduction = 1.0f;
    float maxAngleDeg = 20.0f;
    bool fovScaledMaxAngle = false;
    float prevReversalScaleEma = 1.0f;

    float signedYawDegPerCount = 0.0f;
    float signedPitchDegPerCount = 0.0f;
    bool hasAnchorMouse = false;
    uint64_t anchorMouseUs = 0ull;
    int64_t anchorMouseX = 0;
    int64_t anchorMouseY = 0;
    uint64_t anchorTravelX = 0ull;
    uint64_t anchorTravelY = 0ull;
    int64_t anchorLeadX = 0;
    int64_t anchorLeadY = 0;
    uint64_t floorSeq = 0ull;
    uint64_t floorUs = 0ull;
    uint64_t totalBackUs = 0ull;
    float maxMouseWindowMs = 25.0f;
    bool valid = false;
};

// Lock-free-compatible pure math matrix refresh executed by LateLatchThread (or BoundedPresentWait).
// Reads only lock-free MouseDeltaRing totals and immutable LateLatchJob fields.
inline bool recomputeLateLatchMatrix(const LateLatchJob& job, const MouseDeltaRing& ring, uint64_t sampleNowUs,
                                     float outMatrix32[32], uint64_t* outEffectiveUsedUs = nullptr,
                                     float* outYawDeg = nullptr, float* outPitchDeg = nullptr,
                                     float* outReversalScale = nullptr)
{
    if (!job.valid || !outMatrix32 || !job.sourceCam.valid || !job.anchorCam.valid)
        return false;

    uint64_t endUs = (sampleNowUs > job.totalBackUs) ? (sampleNowUs - job.totalBackUs) : sampleNowUs;
    int32_t anchorDx = 0;
    int32_t anchorDy = 0;
    float rawRevScale = 1.0f;
    if (job.hasAnchorMouse)
    {
        if (endUs < job.floorUs)
            endUs = job.floorUs;
        int64_t targetX = 0;
        int64_t targetY = 0;
        uint64_t targetTravelX = 0ull;
        uint64_t targetTravelY = 0ull;
        ring.totalsAndTravelAt(endUs, job.floorSeq, targetX, targetY, targetTravelX, targetTravelY);
        anchorDx = static_cast<int32_t>(targetX - job.anchorMouseX);
        anchorDy = static_cast<int32_t>(targetY - job.anchorMouseY);

        if (targetTravelX >= job.anchorTravelX && targetTravelY >= job.anchorTravelY)
        {
            const double trvMag = std::hypot(static_cast<double>(targetTravelX - job.anchorTravelX),
                                             static_cast<double>(targetTravelY - job.anchorTravelY));
            if (trvMag > 24.0)
            {
                const int64_t physAnchorX = job.anchorMouseX - job.anchorLeadX;
                const int64_t physAnchorY = job.anchorMouseY - job.anchorLeadY;
                const double physNetMag =
                    std::hypot(static_cast<double>(targetX - physAnchorX), static_cast<double>(targetY - physAnchorY));
                if (trvMag > physNetMag + 12.0)
                    rawRevScale = std::clamp(static_cast<float>(physNetMag / (std::max) (1.0, trvMag)), 0.35f, 1.0f);
            }
        }
    }
    else
    {
        const float clampedMs = std::clamp(job.maxMouseWindowMs, 1.0f, 100.0f);
        const uint64_t maxWindowUs = static_cast<uint64_t>(clampedMs * 1000.0f);
        const uint64_t minStartUs = (endUs > maxWindowUs) ? (endUs - maxWindowUs) : 0ull;
        const uint64_t startUs = (job.anchorMouseUs >= endUs) ? endUs : (std::max) (job.anchorMouseUs, minStartUs);
        int64_t fallbackX = 0;
        int64_t fallbackY = 0;
        int64_t targetX = 0;
        int64_t targetY = 0;
        ring.totalsAt(startUs, 0ull, fallbackX, fallbackY);
        ring.totalsAt(endUs, 0ull, targetX, targetY);
        anchorDx = static_cast<int32_t>(targetX - fallbackX);
        anchorDy = static_cast<int32_t>(targetY - fallbackY);
    }

    const float prevRev =
        std::isfinite(job.prevReversalScaleEma) ? std::clamp(job.prevReversalScaleEma, 0.35f, 1.0f) : 1.0f;
    const float revScale = (rawRevScale < prevRev)
                               ? std::clamp(prevRev * 0.65f + rawRevScale * 0.35f, 0.35f, 1.0f)
                               : (((prevRev * 0.82f + rawRevScale * 0.18f) >= 0.995f && rawRevScale >= 0.999f)
                                      ? 1.0f
                                      : std::clamp(prevRev * 0.82f + rawRevScale * 0.18f, 0.35f, 1.0f));

    const float scale = std::clamp(job.latencyReduction, 0.0f, 1.0f);
    float maxAngle = std::clamp(job.maxAngleDeg, 0.5f, 45.0f);
    if (job.fovScaledMaxAngle && std::isfinite(job.sourceCam.viewToClip.m[0]) &&
        std::fabs(job.sourceCam.viewToClip.m[0]) > 1e-4f)
    {
        const float hFovDeg = 2.0f * math::radToDeg(std::atan(1.0f / std::fabs(job.sourceCam.viewToClip.m[0])));
        maxAngle *= std::clamp(hFovDeg / 90.0f, 0.4f, 1.0f);
    }
    maxAngle *= std::clamp(revScale, 0.35f, 1.0f);

    const auto softCap = [](float angleDeg, float capDeg) -> float
    {
        if (!std::isfinite(angleDeg) || !std::isfinite(capDeg) || capDeg <= 0.0f)
            return 0.0f;
        const float mag = std::fabs(angleDeg);
        const float knee = 0.70f * capDeg;
        if (mag <= knee)
            return angleDeg;
        const float headroom = capDeg - knee;
        const float capped = knee + headroom * std::tanh((mag - knee) / headroom);
        return (angleDeg >= 0.0f) ? capped : -capped;
    };

    const Vec3 rFrom = math::vec3Normalize(job.sourceCam.right);
    const Vec3 fFrom = math::vec3Normalize(job.sourceCam.fwd);
    const Vec3 rAnc = math::vec3Normalize(job.anchorCam.right);
    const Vec3 fAnc = math::vec3Normalize(job.anchorCam.fwd);
    const bool sameBasis = (math::vec3Length(math::vec3Sub(fFrom, fAnc)) <= 1e-5f &&
                            math::vec3Length(math::vec3Sub(rFrom, rAnc)) <= 1e-5f);

    float relYawDeg = 0.0f;
    float relPitchDeg = 0.0f;
    const Vec3* upHint = job.hasWorldUpHint ? &job.worldUpHint : nullptr;
    if (sameBasis)
    {
        relYawDeg = softCap(static_cast<float>(anchorDx) * job.signedYawDegPerCount * scale, maxAngle);
        relPitchDeg = softCap(static_cast<float>(anchorDy) * job.signedPitchDegPerCount * scale, maxAngle);
    }
    else
    {
        const float anchorCapMax = (scale > 1e-4f) ? (std::min) (45.0f, maxAngle / scale) : 45.0f;
        const float fullYawDeg = softCap(static_cast<float>(anchorDx) * job.signedYawDegPerCount, anchorCapMax);
        const float fullPitchDeg = softCap(static_cast<float>(anchorDy) * job.signedPitchDegPerCount, anchorCapMax);
        Vec3 fullRight {}, fullUp {}, fullFwd {};
        math::rotateCameraBasis(job.anchorCam.right, job.anchorCam.up, job.anchorCam.fwd, math::degToRad(fullYawDeg),
                                math::degToRad(fullPitchDeg), fullRight, fullUp, fullFwd, upHint);
        float relYawRad = 0.0f;
        float relPitchRad = 0.0f;
        math::extractCameraDeltaAngles(job.sourceCam.right, job.sourceCam.up, job.sourceCam.fwd, fullRight, fullUp,
                                       fullFwd, relYawRad, relPitchRad, upHint);
        relYawDeg = std::clamp(math::radToDeg(relYawRad) * scale, -maxAngle, maxAngle);
        relPitchDeg = std::clamp(math::radToDeg(relPitchRad) * scale, -maxAngle, maxAngle);
    }

    Vec3 newRight {}, newUp {}, newFwd {};
    math::rotateCameraBasis(job.sourceCam.right, job.sourceCam.up, job.sourceCam.fwd, math::degToRad(relYawDeg),
                            math::degToRad(relPitchDeg), newRight, newUp, newFwd, upHint);

    const Vec3 orbitEyeOffset = math::computeOrbitEyeOffset(job.sourceCam.fwd, newFwd, job.orbitMeters,
                                                            job.sourceCam.right, newRight, job.orbitLateralMeters);
    Mat4 targetW2V = math::buildWorldToView(orbitEyeOffset, newRight, newUp, newFwd,
                                            math::isRightHandedViewToClip(job.sourceCam.viewToClip));
    if (job.translationLeadOffset[0] != 0.0f || job.translationLeadOffset[1] != 0.0f ||
        job.translationLeadOffset[2] != 0.0f)
    {
        math::applyTranslationLeadToWorldToView(targetW2V, job.translationLeadOffset);
    }
    Mat4 targetProj = math::applyProjectionZoom(job.sourceCam.viewToClip, job.overscanZoomIn, job.debugZoomOut);
    if (job.mirrorPadActive)
    {
        targetProj.m[0] *= job.padInvScaleX;
        targetProj.m[5] *= job.padInvScaleY;
        targetProj.m[8] *= job.padInvScaleX;
        targetProj.m[9] *= job.padInvScaleY;
    }

    if (!math::buildLatewarpMatrixBuffer(outMatrix32, targetW2V, targetProj, job.centeredRenderedW2V,
                                         job.renderedProjForWarp))
    {
        return false;
    }

    if (outEffectiveUsedUs)
    {
        *outEffectiveUsedUs =
            (endUs > job.anchorMouseUs)
                ? (job.anchorMouseUs +
                   static_cast<uint64_t>(static_cast<double>(endUs - job.anchorMouseUs) * static_cast<double>(scale)))
                : job.anchorMouseUs;
    }
    if (outYawDeg)
        *outYawDeg = relYawDeg;
    if (outPitchDeg)
        *outPitchDeg = relPitchDeg;
    if (outReversalScale)
        *outReversalScale = revScale;
    return true;
}

} // namespace reflex2
