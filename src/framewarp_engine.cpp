#include "reflex2/framewarp_engine.h"

#ifdef _WIN32

#include "d3d12_helpers.h"
#include "reflex2/math.h"
#include "reflex2/trace_log.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#if defined(_M_X64) || defined(_M_IX86) || defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#endif

namespace reflex2
{

FrameWarpEngine::~FrameWarpEngine() { shutdown(); }

bool FrameWarpEngine::isInitialized() const { return initialized_.load(std::memory_order_acquire); }

bool FrameWarpEngine::initialize(ID3D12Device* device, const NgxD3D12Callbacks& ngx, const std::wstring& latewarpDir,
                                 const std::wstring& logDir, bool startOwnRawInput)
{
    std::scoped_lock lock(stateMutex_);
    if (initialized_.load(std::memory_order_relaxed))
        return status_.ngxReady;

    device_ = device;
    if (!device_)
    {
        status_.pausedReason = WarpPauseReason::NgxUnavailable;
        status_.statusText = "missing D3D12 device";
        logMessage(LogLevel::Error, "FrameWarpEngine::initialize: missing D3D12 device");
        return false;
    }

    const bool ngxOk = latewarp_.init(device_, ngx, latewarpDir, logDir);
    status_.ngxReady = ngxOk;
    status_.lastNgxResult = latewarp_.lastResult();
    status_.statusText = latewarp_.status();
    if (!ngxOk)
    {
        status_.pausedReason = WarpPauseReason::NgxUnavailable;
        logMessage(LogLevel::Error, status_.statusText.c_str());
        return false;
    }

    if (!ensureCommandObjects())
    {
        releaseD3D12Resources();
        latewarp_.shutdown();
        status_.ngxReady = false;
        status_.pausedReason = WarpPauseReason::NgxUnavailable;
        status_.statusText = "failed to allocate D3D12 Frame Warp resources";
        logMessage(LogLevel::Error, status_.statusText.c_str());
        return false;
    }

    ensureAuxPipelines(); // Optional HUD separation and gun mask passes.

    rawInput_.setLiveMouseCallback(
        [](void* ctx) { static_cast<FrameWarpEngine*>(ctx)->liveMouseActive_.store(true, std::memory_order_release); },
        this);
    if (startOwnRawInput)
        rawInput_.start();
    deviceLost_.store(false, std::memory_order_release);
    initialized_.store(true, std::memory_order_release);
    status_.pausedReason = WarpPauseReason::None;
    presentStatus_ = status_;
    return true;
}

void FrameWarpEngine::shutdown()
{
    std::scoped_lock gpuLock(presentGpuMutex_);
    initialized_.store(false, std::memory_order_release);
    rawInput_.setLiveMouseCallback(nullptr, nullptr);
    rawInput_.stop();

    stopLateLatchWorker();
    waitForGpuFence(fenceValue_.load(std::memory_order_acquire), 2000u);

    std::scoped_lock lock(stateMutex_);

    // Mark snapshot and universal rings invalid before releasing GPU resources.
    for (uint32_t i = 0; i < kSnapshotSlots; ++i)
    {
        depthRing_[i].valid = false;
        upscalerDepthRing_[i].valid = false;
        hudlessRing_[i].valid = false;
        uiColorAlphaRing_[i].valid = false;
        mvRing_[i].valid = false;
        upscalerFrameRing_[i] = UpscalerFrameState {};
    }
    {
        std::scoped_lock simLock(simLeadMutex_);
        for (size_t i = 0; i < CameraTracker::kSimStartRingSize; ++i)
        {
            simLeadRing_[i] = SimLeadEntry {};
            simEndLeadRing_[i] = SimLeadEntry {};
        }
    }
    loggedInputPhaseLock_ = false;
    lastLoggedInputPhase_ = InputAnchorPhase::SimStart;
    lastPhaseObservedFrameId_ = 0;
    hasLastPhaseObservedFrameId_ = false;
    lastDepthSlot_ = -1;
    lastHudlessSlot_ = -1;
    lastUpscalerDepthSlot_ = -1;
    lastUpscalerMvSlot_ = -1;
    lastUpscalerFrameSlot_ = -1;

    latewarp_.shutdown();
    releaseD3D12Resources();
    cameraTracker_.reset();
    virtualPitchEstimator_.reset();
    lastVirtualPitchFrameId_ = 0;
    hasLastVirtualPitchFrameId_ = false;
    stickRing_.clear();
    {
        std::scoped_lock stickLock(stickMutex_);
        stickCalib_.reset();
        lastStickConsumedUs_ = 0;
        lastStickConsumedRx_ = 0.0f;
        lastStickConsumedRy_ = 0.0f;
    }
    liveStickActive_.store(false, std::memory_order_release);
    temporalHud_.reset();
    fgCadence_.reset();
    dlssgQueue_.reset();
    fgWarpGate_.reset();

    hasPrevCalibCam_ = false;
    prevCalibTimestampUs_ = 0;
    hasSeenStreamlineCam_ = false;
    lastStreamlineCamUs_ = 0;
    hasSeenStreamlineDepth_ = false;
    lastStreamlineDepthUs_ = 0;
    lastUpscalerDepthUs_ = 0;
    {
        std::scoped_lock extLock(externalMouseMutex_);
        externalMouse_ = ExternalMouseAnchor {};
    }
    lastConsumedExternalMouseUs_ = 0;
    {
        std::scoped_lock daLock(drawAheadMutex_);
        drawAheadState_ = DrawAheadRuntimeState {};
        drawAheadHand_ = DrawAheadHand {};
        drawAheadLeadX_ = 0;
        drawAheadLeadY_ = 0;
        drawAheadLastSettleUs_ = 0;
    }
    drawAheadReachEmaSec_ = 0.0f;
    prevUpscalerConsumedX_ = 0;
    prevUpscalerConsumedY_ = 0;
    prevUpscalerArrivedX_ = 0;
    prevUpscalerArrivedY_ = 0;
    prevUpscalerTsUs_ = 0;
    lastUpscalerDeltaConsumedX_ = 0;
    lastUpscalerDeltaConsumedY_ = 0;
    hasPrevUpscalerMouse_ = false;
    prevUpscalerUsedExternalAnchor_ = false;
    presentingFrameId_ = 0;
    hasPresentingFrameId_ = false;
    lastPresentStartUs_ = 0;
    presentCount_.store(0ull, std::memory_order_relaxed);

    taggedDepth_ = nullptr;
    taggedDepthW_ = 0;
    taggedDepthH_ = 0;
    taggedDepthState_ = kUnknownResourceState;
    taggedDepthLifecycle_ = 0;
    taggedDepthFrameId_ = 0;
    taggedDepthUs_ = 0;
    hasTaggedDepthFrameId_ = false;
    taggedDepthPending_ = false;
    taggedDepthPersistent_ = false;
    taggedDepthLiveUsable_ = false;
    taggedHudless_ = nullptr;
    taggedHudlessState_ = kUnknownResourceState;
    taggedHudlessLifecycle_ = 0;
    taggedHudlessFrameId_ = 0;
    hasTaggedHudlessFrameId_ = false;
    taggedHudlessPending_ = false;
    taggedHudlessPersistent_ = false;
    taggedUiAlpha_ = nullptr;
    taggedUiAlphaW_ = 0;
    taggedUiAlphaH_ = 0;
    taggedUiAlphaFormat_ = 0;
    taggedUiAlphaState_ = kUnknownResourceState;
    taggedUiAlphaFrameId_ = 0;
    hasTaggedUiAlphaFrameId_ = false;
    taggedUiAlphaPremul_ = false;
    uiMaskInSrvState_ = false;
    loggedAuxPipelineFail_ = false;
    loggedUnsupportedUavFormat_ = false;
    loggedMsaaDepth_ = false;
    loggedMsaaHudless_ = false;
    loggedMsaaMv_ = false;
    loggedInFlightDepthSkip_ = false;
    loggedInFlightHudlessSkip_ = false;
    loggedInFlightMvSkip_ = false;
    lastLoggedFgWarpScale_ = -1.0f;
    lastFgGateLogUs_ = 0;
    smoothedOrbitPivot_ = OrbitPivotParams {};
    reversalScaleEma_ = 1.0f;
    deviceLost_.store(false, std::memory_order_release);
    prevBackbufferFrameId_ = 0;
    hasPrevBackbufferFrameId_ = false;
    prevBorderCam_ = CameraConstants {};
    prevBorderFrameId_ = 0;
    prevBorderUniversal_ = false;
    hasPrevBorderCam_ = false;
    prevNoWarpMaskAllocW_ = 0;
    prevNoWarpMaskAllocH_ = 0;
    prevBorderMaskW_ = 0;
    prevBorderMaskH_ = 0;
    hasPrevBorderMask_ = false;
    prevTemporalUniversal_ = false;
    liveMouseActive_.store(false, std::memory_order_release);
    hostFgActive_.store(false, std::memory_order_release);
    backbufferHasSrvUsage_.store(false, std::memory_order_release);
    swapChainColorSpace_.store(kUnspecifiedColorSpace, std::memory_order_release);
    turnLatencyEmaMs_ = 0.0f;
    nativeLatencyEmaMs_ = 0.0f;
    gpuQueueEmaMs_ = 0.0f;
    hasPrevEnabledState_ = false;
    prevEnabledState_ = false;
    lastActiveFgMultiplier_ = 0u;
    lastPhaseFgMultiplier_ = 0u;
    lastExplicitCurFrameId_ = 0u;
    lastExplicitCurFrameUs_ = 0ull;
    explicitBaseFrameMs_ = 0.0f;
    lastWarpedYawDeg_ = 0.0f;
    lastWarpedPitchDeg_ = 0.0f;
    stillFadeFrames_ = 0u;
    for (uint32_t i = 0; i < kPresentSlots; ++i)
        pendingLatSamples_[i] = PendingLatencySample {};
    {
        std::scoped_lock lmLock(latchMetricsMutex_);
        lateLatchMetrics_.reset();
    }
    gpuQueueEmaMs_ = 0.0f;
    frameTimeEmaMs_ = 16.67f;
    lastPresentTimeUs_ = 0;
    loggedLateLatchDegrade_.store(false, std::memory_order_release);
    loggedClockCalFail_.store(false, std::memory_order_release);
    device_ = nullptr;
    status_ = WarpStatus {};
    presentStatus_ = WarpStatus {};
}

void FrameWarpEngine::setHostFrameGenActive(bool active) { hostFgActive_.store(active, std::memory_order_release); }

void FrameWarpEngine::setSwapChainColorSpace(uint32_t dxgiColorSpace)
{
    swapChainColorSpace_.store(dxgiColorSpace, std::memory_order_release);
}

void FrameWarpEngine::setBackbufferHasShaderResourceUsage(bool hasSrvUsage)
{
    backbufferHasSrvUsage_.store(hasSrvUsage, std::memory_order_release);
}

void FrameWarpEngine::onSwapChainResize()
{
    std::scoped_lock gpuLock(presentGpuMutex_);
    if (!initialized_.load(std::memory_order_acquire))
        return;

    drainLateLatchWorkerAndFences();
    latewarp_.releaseFeature();

    retireResource(colourCopy_, 0u);
    retireResource(uiColorAlphaTex_, 0u);
    retireResource(noWarpMaskTex_, 0u);
    retireResource(characterMaskTex_, 0u);
    retireResource(prevBackbuffer_, 0u);
    retirePrevBorderMaskTexture();
    retireResource(temporalHudConf_[0], 0u);
    retireResource(temporalHudConf_[1], 0u);
    retireResource(edgeBlurTex_, 0u);
    retireDepthPyramidTextures();
    retireReprojectedDepthTexture();
    retireMirrorPadTextures();
    retireResource(outputTex_, 0u);
    {
        std::scoped_lock lock(stateMutex_);
        dlssgQueue_.reset();
        for (uint32_t i = 0; i < kSnapshotSlots; ++i)
        {
            if (uiColorAlphaRing_[i].tex)
                retireResource(uiColorAlphaRing_[i].tex, 0u);
            uiColorAlphaRing_[i] = UiColorAlphaSnapshot {};
        }
        setTaggedResource(taggedUiAlpha_, nullptr);
        taggedUiAlphaW_ = 0;
        taggedUiAlphaH_ = 0;
        taggedUiAlphaFormat_ = 0;
        taggedUiAlphaState_ = kUnknownResourceState;
        taggedUiAlphaFrameId_ = 0;
        hasTaggedUiAlphaFrameId_ = false;
        taggedUiAlphaPremul_ = false;
    }

    colourCopy_ = nullptr;
    uiColorAlphaTex_ = nullptr;
    noWarpMaskTex_ = nullptr;
    characterMaskTex_ = nullptr;
    prevBackbuffer_ = nullptr;
    temporalHudConf_[0] = nullptr;
    temporalHudConf_[1] = nullptr;
    edgeBlurTex_ = nullptr;
    outputTex_ = nullptr;
    texWidth_ = 0;
    texHeight_ = 0;
    texFormat_ = 0;
    uiTexWidth_ = 0;
    uiTexHeight_ = 0;
    maskTexWidth_ = 0;
    maskTexHeight_ = 0;
    charMaskW_ = 0;
    charMaskH_ = 0;
    temporalHudW_ = 0;
    temporalHudH_ = 0;
    temporalHudFormat_ = 0;
    temporalHudPing_ = 0;
    prevBackbufferFrameId_ = 0;
    hasPrevBackbufferFrameId_ = false;
    prevBorderCam_ = CameraConstants {};
    prevBorderFrameId_ = 0;
    prevBorderUniversal_ = false;
    hasPrevBorderCam_ = false;
    temporalHud_.reset();
    virtualPitchEstimator_.reset();
    lastVirtualPitchFrameId_ = 0;
    hasLastVirtualPitchFrameId_ = false;
    for (uint32_t i = 0; i < kPresentSlots; ++i)
    {
        slots_[i].mvProbePending = false;
        slots_[i].mvProbeIs16x12 = false;
        slots_[i].mvProbeHasProjParams = false;
    }
    edgeBlurW_ = 0;
    edgeBlurH_ = 0;
    edgeBlurFormat_ = 0;
    uiMaskInSrvState_ = false;
    loggedUnsupportedUavFormat_ = false;
    for (uint32_t i = 0; i < kPresentSlots; ++i)
        pendingLatSamples_[i].valid = false;
    flushRetiredResources(true);
}

void FrameWarpEngine::setLogCallback(LogCallback callback, void* userContext)
{
    std::scoped_lock lock(stateMutex_);
    logCallback_ = callback;
    logUserContext_ = userContext;
}

void FrameWarpEngine::setTraceRecorder(TraceRecorder* recorder)
{
    traceRecorder_.store(recorder, std::memory_order_release);
}

void FrameWarpEngine::logMessage(LogLevel level, const char* message) const
{
    if (logCallback_ && message)
        logCallback_(logUserContext_, level, message);
}

void FrameWarpEngine::logFgWarpScaleIfChanged(uint64_t nowUs, float warpScale, float trustScale, float capScale,
                                              float ageScale, float effMult)
{
    const bool boundaryTransition =
        (lastLoggedFgWarpScale_ < 0.0f && warpScale < 0.99f) ||
        (lastLoggedFgWarpScale_ >= 0.0f && lastLoggedFgWarpScale_ > 0.01f && warpScale <= 0.01f) ||
        (lastLoggedFgWarpScale_ >= 0.0f && lastLoggedFgWarpScale_ <= 0.01f && warpScale > 0.01f) ||
        (lastLoggedFgWarpScale_ >= 0.0f && lastLoggedFgWarpScale_ < 0.99f && warpScale >= 0.99f);
    const bool cooldownElapsed = nowUs >= lastFgGateLogUs_ && (nowUs - lastFgGateLogUs_) >= 500000ull;
    const bool significantDelta =
        cooldownElapsed && lastLoggedFgWarpScale_ >= 0.0f && std::fabs(warpScale - lastLoggedFgWarpScale_) >= 0.25f;
    const bool periodicWhileFaded =
        warpScale < 0.99f && nowUs >= lastFgGateLogUs_ && (nowUs - lastFgGateLogUs_) >= 2000000ull;
    if (!boundaryTransition && !significantDelta && !periodicWhileFaded)
        return;

    char buf[160] {};
    std::snprintf(buf, sizeof(buf), "FG warp gate scale=%.2f (trust=%.2f cap=%.2f age=%.2f mult=%.2fx)", warpScale,
                  trustScale, capScale, ageScale, effMult);
    logMessage(LogLevel::Info, buf);
    lastLoggedFgWarpScale_ = warpScale;
    lastFgGateLogUs_ = nowUs;
}

void FrameWarpEngine::setConfig(const WarpConfig& cfg)
{
    std::scoped_lock lock(stateMutex_);
    config_ = cfg;
    cameraTracker_.setPauseOnVisibleCursor(cfg.pauseOnVisibleCursor);
}

WarpConfig FrameWarpEngine::config() const
{
    std::scoped_lock lock(stateMutex_);
    return config_;
}

WarpStatus FrameWarpEngine::status() const
{
    std::scoped_lock lock(stateMutex_);
    WarpStatus out = status_;
    out.measuredYawDegPerCount = cameraTracker_.measuredYawDegPerCount();
    out.measuredPitchDegPerCount = cameraTracker_.measuredPitchDegPerCount();
    out.yawTrusted = cameraTracker_.isYawTrusted();
    out.pitchTrusted = cameraTracker_.isPitchTrusted();
    out.liveMouseActive = liveMouseActive_.load(std::memory_order_acquire);
    out.inputAnchorPhase = cameraTracker_.detectedInputAnchorPhase();
    out.inputAnchorPhaseLocked = cameraTracker_.isInputAnchorPhaseLocked();
    cameraTracker_.inputPhaseCorrelations(out.inputPhaseCorrStart, out.inputPhaseCorrEnd, out.inputPhaseCorrPrevStart,
                                          out.inputPhaseCorrPrevMidSimStart, out.inputPhaseCorrPrev2SimStart);
    out.featureCreated = latewarp_.hasFeature();
    out.outputWidth = latewarp_.outputWidth();
    out.outputHeight = latewarp_.outputHeight();
    {
        std::scoped_lock lmLock(latchMetricsMutex_);
        out.lateLatchGainMs = lateLatchMetrics_.avgGainMs();
        out.lateLatchP95GainMs = lateLatchMetrics_.p95GainMs();
        out.preWarpQueueWaitMs = lateLatchMetrics_.avgPreWarpWaitMs();
        out.lateLatchCount = lateLatchMetrics_.latchCount();
        out.lateLatchWatchdogMisses = lateLatchMetrics_.missedCount();
    }
    if (deviceLost_.load(std::memory_order_acquire))
    {
        out.ngxReady = false;
        out.pausedReason = WarpPauseReason::NgxUnavailable;
    }
    return out;
}

void FrameWarpEngine::onRawMouseDelta(int32_t dx, int32_t dy)
{
    if (dx == 0 && dy == 0)
        return;
    const uint64_t nowUs = RawMouseInput::nowUs();
    if (TraceRecorder* tr = traceRecorder_.load(std::memory_order_acquire); tr && tr->isEnabled())
        tr->recordRawMouse(nowUs, dx, dy);
    const uint64_t seq = rawInput_.ring().push(dx, dy, nowUs);
    rawInput_.ring().markConsumed(seq);
}

uint64_t FrameWarpEngine::onRawMouseArrived(int32_t dx, int32_t dy)
{
    liveMouseActive_.store(true, std::memory_order_release);
    if (dx == 0 && dy == 0)
        return rawInput_.ring().currentSeq();
    const uint64_t nowUs = RawMouseInput::nowUs();
    if (TraceRecorder* tr = traceRecorder_.load(std::memory_order_acquire); tr && tr->isEnabled())
        tr->recordRawMouse(nowUs, dx, dy);
    return rawInput_.ring().push(dx, dy, nowUs);
}

void FrameWarpEngine::onRawMouseConsumed(uint64_t seq, int64_t leadTotalX, int64_t leadTotalY)
{
    rawInput_.ring().markConsumed(seq, leadTotalX, leadTotalY);
}

void FrameWarpEngine::onGamepadStickArrived(float rx, float ry, int64_t timestampUs)
{
    if (!std::isfinite(rx) || !std::isfinite(ry) || timestampUs < 0)
        return;
    liveStickActive_.store(true, std::memory_order_release);
    stickRing_.push(rx, ry, static_cast<uint64_t>(timestampUs));
}

void FrameWarpEngine::onGamepadStickConsumed(float rx, float ry, int64_t timestampUs)
{
    if (!std::isfinite(rx) || !std::isfinite(ry) || timestampUs < 0)
        return;
    liveStickActive_.store(true, std::memory_order_release);
    {
        std::scoped_lock stickLock(stickMutex_);
        lastStickConsumedRx_ = std::clamp(rx, -1.0f, 1.0f);
        lastStickConsumedRy_ = std::clamp(ry, -1.0f, 1.0f);
        lastStickConsumedUs_ = static_cast<uint64_t>(timestampUs);
    }
    // Never push into single-producer stickRing_ here; advance consumed anchor only.
    stickRing_.markConsumed(stickRing_.currentSeq());
}

bool FrameWarpEngine::saveCalibrationProfile(const std::string& path, uint64_t exeHash) const
{
    const auto nowSec =
        std::chrono::duration_cast<std::chrono::seconds>(std::chrono::system_clock::now().time_since_epoch()).count();
    const uint64_t unixSec = (nowSec > 0) ? static_cast<uint64_t>(nowSec) : 0ull;
    CalibrationProfile profile {};
    cameraTracker_.exportProfile(profile, exeHash, unixSec);
    return saveProfileToFile(path, profile);
}

bool FrameWarpEngine::loadCalibrationProfile(const std::string& path, uint64_t expectedExeHash)
{
    CalibrationProfile profile {};
    if (!loadProfileFromFile(path, profile))
        return false;
    if (expectedExeHash != 0ull && profile.exeHash != expectedExeHash)
        return false;
    return cameraTracker_.importProfile(profile);
}

void FrameWarpEngine::computeDrawAheadPacketDelta(int32_t rawDx, int32_t rawDy, int32_t& outAddDx, int32_t& outAddDy,
                                                  int64_t& outLeadTotalX, int64_t& outLeadTotalY)
{
    (void) rawDx;
    (void) rawDy;
    outAddDx = 0;
    outAddDy = 0;

    std::scoped_lock lock(drawAheadMutex_);
    const DrawAheadRuntimeState& st = drawAheadState_;
    const uint64_t nowUs = RawMouseInput::nowUs();
    const bool active = st.share > 0.0f && st.liveMouse && !st.paused && st.reachSec >= 0.001f &&
                        st.reachSec <= 0.200f && st.lastWarpedUs > 0u && nowUs >= st.lastWarpedUs &&
                        (nowUs - st.lastWarpedUs) <= 250000ull && (st.yawTrusted || (st.vertical && st.pitchTrusted));
    const double horizonSec =
        active ? (std::max) (0.0, static_cast<double>(st.reachSec * st.share) - static_cast<double>(st.inputDelaySec))
               : 0.0;

    const auto settleBounded = [&](int32_t& stepX, int32_t& stepY)
    {
        constexpr double kMaxSettleDegPerSec = 45.0;
        const double dtSec = (drawAheadLastSettleUs_ != 0u && nowUs > drawAheadLastSettleUs_)
                                 ? std::clamp(static_cast<double>(nowUs - drawAheadLastSettleUs_) * 1e-6, 0.0005, 0.050)
                                 : 0.004;
        drawAheadLastSettleUs_ = nowUs;
        const double absYawDeg = (std::isfinite(st.signedYawDegPerCount) && std::fabs(st.signedYawDegPerCount) > 1e-4f)
                                     ? std::fabs(static_cast<double>(st.signedYawDegPerCount))
                                     : 0.06;
        const double absPitchDeg =
            (std::isfinite(st.signedPitchDegPerCount) && std::fabs(st.signedPitchDegPerCount) > 1e-4f)
                ? std::fabs(static_cast<double>(st.signedPitchDegPerCount))
                : 0.06;
        stepX = stepDrawAheadSettleAxisTimed(drawAheadLeadX_, dtSec, kMaxSettleDegPerSec, absYawDeg, 1);
        stepY = stepDrawAheadSettleAxisTimed(drawAheadLeadY_, dtSec, kMaxSettleDegPerSec, absPitchDeg, 1);
    };

    if (!active || horizonSec <= 0.0)
    {
        settleBounded(outAddDx, outAddDy);
        outLeadTotalX = drawAheadLeadX_;
        outLeadTotalY = drawAheadLeadY_;
        return;
    }

    MouseSample samples[64] {};
    const size_t n = rawInput_.ring().latestSamples(samples, 64u);
    if (n == 0u)
    {
        outLeadTotalX = drawAheadLeadX_;
        outLeadTotalY = drawAheadLeadY_;
        return;
    }

    observeDrawAhead(drawAheadHand_, samples, n);
    const double sinceSec =
        (nowUs > drawAheadHand_.latestUs) ? (static_cast<double>(nowUs - drawAheadHand_.latestUs) * 1e-6) : 0.0;
    if (drawAheadRests(drawAheadHand_, sinceSec))
    {
        settleBounded(outAddDx, outAddDy);
        outLeadTotalX = drawAheadLeadX_;
        outLeadTotalY = drawAheadLeadY_;
        return;
    }
    drawAheadLastSettleUs_ = nowUs;

    const auto computeAxisTarget = [&](const DrawAheadAxis& axis, float signedDegPerCount) -> int64_t
    {
        const double absDeg = std::fabs(static_cast<double>(signedDegPerCount));
        if (!std::isfinite(absDeg) || absDeg < 1e-4)
            return 0;
        const double undoCounts = static_cast<double>(st.maxAngleDeg) / absDeg;
        const double maxDeg = (std::min) (20.0, static_cast<double>(st.maxAngleDeg) * 1.5);
        const double maxLeadCounts = maxDeg / absDeg;
        return std::llround(predictDrawAheadAxis(axis, sinceSec, horizonSec, undoCounts, maxLeadCounts));
    };

    const int64_t targetX = st.yawTrusted ? computeAxisTarget(drawAheadHand_.x, st.signedYawDegPerCount) : 0;
    const int64_t targetY =
        (st.vertical && st.pitchTrusted) ? computeAxisTarget(drawAheadHand_.y, st.signedPitchDegPerCount) : 0;

    outAddDx = static_cast<int32_t>(targetX - drawAheadLeadX_);
    outAddDy = static_cast<int32_t>(targetY - drawAheadLeadY_);
    drawAheadLeadX_ = targetX;
    drawAheadLeadY_ = targetY;
    outLeadTotalX = drawAheadLeadX_;
    outLeadTotalY = drawAheadLeadY_;
}

bool FrameWarpEngine::pollDrawAheadSettle(int32_t& outSettleDx, int32_t& outSettleDy, int64_t& outLeadTotalX,
                                          int64_t& outLeadTotalY)
{
    outSettleDx = 0;
    outSettleDy = 0;
    outLeadTotalX = 0;
    outLeadTotalY = 0;

    std::scoped_lock lock(drawAheadMutex_);
    if (drawAheadLeadX_ == 0 && drawAheadLeadY_ == 0)
        return false;

    const DrawAheadRuntimeState& st = drawAheadState_;
    const uint64_t nowUs = RawMouseInput::nowUs();
    const bool active = st.share > 0.0f && st.liveMouse && !st.paused && st.reachSec >= 0.001f &&
                        st.reachSec <= 0.200f && st.lastWarpedUs > 0u && nowUs >= st.lastWarpedUs &&
                        (nowUs - st.lastWarpedUs) <= 250000ull;
    const double sinceSec =
        (nowUs > drawAheadHand_.latestUs) ? (static_cast<double>(nowUs - drawAheadHand_.latestUs) * 1e-6) : 0.0;
    if (!active || drawAheadRests(drawAheadHand_, sinceSec))
    {
        constexpr double kMaxSettleDegPerSec = 45.0;
        const double dtSec = (drawAheadLastSettleUs_ != 0u && nowUs > drawAheadLastSettleUs_)
                                 ? std::clamp(static_cast<double>(nowUs - drawAheadLastSettleUs_) * 1e-6, 0.0005, 0.050)
                                 : 0.004;
        drawAheadLastSettleUs_ = nowUs;
        const double absYawDeg = (std::isfinite(st.signedYawDegPerCount) && std::fabs(st.signedYawDegPerCount) > 1e-4f)
                                     ? std::fabs(static_cast<double>(st.signedYawDegPerCount))
                                     : 0.06;
        const double absPitchDeg =
            (std::isfinite(st.signedPitchDegPerCount) && std::fabs(st.signedPitchDegPerCount) > 1e-4f)
                ? std::fabs(static_cast<double>(st.signedPitchDegPerCount))
                : 0.06;
        outSettleDx = stepDrawAheadSettleAxisTimed(drawAheadLeadX_, dtSec, kMaxSettleDegPerSec, absYawDeg, 1);
        outSettleDy = stepDrawAheadSettleAxisTimed(drawAheadLeadY_, dtSec, kMaxSettleDegPerSec, absPitchDeg, 1);
        outLeadTotalX = drawAheadLeadX_;
        outLeadTotalY = drawAheadLeadY_;
        return (outSettleDx != 0 || outSettleDy != 0);
    }

    outLeadTotalX = drawAheadLeadX_;
    outLeadTotalY = drawAheadLeadY_;
    return false;
}

void FrameWarpEngine::resetDrawAheadLead()
{
    std::scoped_lock lock(drawAheadMutex_);
    drawAheadLeadX_ = 0;
    drawAheadLeadY_ = 0;
    drawAheadLastSettleUs_ = 0;
    drawAheadHand_ = DrawAheadHand {};
}

void FrameWarpEngine::pauseDrawAhead()
{
    std::scoped_lock lock(drawAheadMutex_);
    drawAheadState_.paused = true;
    drawAheadState_.share = 0.0f;
}

uint64_t FrameWarpEngine::currentRawMouseSeq() const { return rawInput_.ring().currentSeq(); }

void FrameWarpEngine::onStreamlineConstants(const CameraConstants& cam)
{
    if (!cam.valid)
        return;

    CameraConstants stamped = cam;
    if (stamped.timestampUs == 0)
        stamped.timestampUs = RawMouseInput::nowUs();

    if (TraceRecorder* tr = traceRecorder_.load(std::memory_order_acquire); tr && tr->isEnabled())
        tr->recordCamera(stamped.timestampUs, stamped, true);

    cameraTracker_.recordCamera(stamped);

    std::scoped_lock lock(stateMutex_);
    hasSeenStreamlineCam_ = true;
    lastStreamlineCamUs_ = stamped.timestampUs;
    if (stamped.frameId != 0u)
    {
        if (taggedDepth_ && taggedDepthPending_)
        {
            taggedDepthFrameId_ = stamped.frameId;
            hasTaggedDepthFrameId_ = true;
            taggedDepthPending_ = false;
        }
        if (taggedHudless_ && taggedHudlessPending_)
        {
            taggedHudlessFrameId_ = stamped.frameId;
            hasTaggedHudlessFrameId_ = true;
            taggedHudlessPending_ = false;
        }
    }
    if (hasPrevCalibCam_ && stamped.frameId == prevCalibCam_.frameId + 1u)
    {
        int32_t arrivedDx = 0;
        int32_t arrivedDy = 0;
        if (stamped.timestampUs > prevCalibTimestampUs_)
            rawInput_.ring().sumRange(prevCalibTimestampUs_, stamped.timestampUs, arrivedDx, arrivedDy);

        const auto lookupPairDeltas = [&](uint32_t prevId, uint32_t curId, int32_t& outDStartX, int32_t& outDStartY,
                                          bool& outHasStart, int32_t& outDEndX, int32_t& outDEndY, bool& outHasEnd,
                                          int32_t& outDPrevStartX, int32_t& outDPrevStartY, bool& outHasPrevStart,
                                          int32_t& outDPrev2StartX, int32_t& outDPrev2StartY, bool& outHasPrev2Start)
        {
            outDStartX = 0;
            outDStartY = 0;
            outHasStart = false;
            outDEndX = 0;
            outDEndY = 0;
            outHasEnd = false;
            outDPrevStartX = 0;
            outDPrevStartY = 0;
            outHasPrevStart = false;
            outDPrev2StartX = 0;
            outDPrev2StartY = 0;
            outHasPrev2Start = false;

            uint64_t prevStartTs = 0;
            int64_t prevStartMx = 0;
            int64_t prevStartMy = 0;
            bool prevStartHasM = false;
            const bool foundPrevStart =
                cameraTracker_.findSimulationStart(prevId, prevStartTs, &prevStartMx, &prevStartMy, &prevStartHasM) &&
                prevStartHasM;

            uint64_t curStartTs = 0;
            int64_t curStartMx = 0;
            int64_t curStartMy = 0;
            bool curStartHasM = false;
            const bool foundCurStart =
                cameraTracker_.findSimulationStart(curId, curStartTs, &curStartMx, &curStartMy, &curStartHasM) &&
                curStartHasM;

            if (foundPrevStart && foundCurStart)
            {
                outDStartX = static_cast<int32_t>(curStartMx - prevStartMx);
                outDStartY = static_cast<int32_t>(curStartMy - prevStartMy);
                outHasStart = true;
            }

            uint64_t prevEndTs = 0;
            int64_t prevEndMx = 0;
            int64_t prevEndMy = 0;
            bool prevEndHasM = false;
            uint64_t curEndTs = 0;
            int64_t curEndMx = 0;
            int64_t curEndMy = 0;
            bool curEndHasM = false;
            if (cameraTracker_.findSimulationEnd(prevId, prevEndTs, &prevEndMx, &prevEndMy, &prevEndHasM) &&
                prevEndHasM && cameraTracker_.findSimulationEnd(curId, curEndTs, &curEndMx, &curEndMy, &curEndHasM) &&
                curEndHasM)
            {
                outDEndX = static_cast<int32_t>(curEndMx - prevEndMx);
                outDEndY = static_cast<int32_t>(curEndMy - prevEndMy);
                outHasEnd = true;
            }

            if (foundPrevStart && prevId > 0u)
            {
                uint64_t prevPrevStartTs = 0;
                int64_t prevPrevStartMx = 0;
                int64_t prevPrevStartMy = 0;
                bool prevPrevStartHasM = false;
                if (cameraTracker_.findSimulationStart(prevId - 1u, prevPrevStartTs, &prevPrevStartMx, &prevPrevStartMy,
                                                       &prevPrevStartHasM) &&
                    prevPrevStartHasM)
                {
                    outDPrevStartX = static_cast<int32_t>(prevStartMx - prevPrevStartMx);
                    outDPrevStartY = static_cast<int32_t>(prevStartMy - prevPrevStartMy);
                    outHasPrevStart = true;

                    if (prevId >= 2u)
                    {
                        uint64_t prev3StartTs = 0;
                        int64_t prev3StartMx = 0;
                        int64_t prev3StartMy = 0;
                        bool prev3StartHasM = false;
                        if (cameraTracker_.findSimulationStart(prevId - 2u, prev3StartTs, &prev3StartMx, &prev3StartMy,
                                                               &prev3StartHasM) &&
                            prev3StartHasM)
                        {
                            outDPrev2StartX = static_cast<int32_t>(prevPrevStartMx - prev3StartMx);
                            outDPrev2StartY = static_cast<int32_t>(prevPrevStartMy - prev3StartMy);
                            outHasPrev2Start = true;
                        }
                    }
                }
            }
        };

        int32_t dStartX = 0;
        int32_t dStartY = 0;
        bool hasStart = false;
        int32_t dEndX = 0;
        int32_t dEndY = 0;
        bool hasEnd = false;
        int32_t dPrevStartX = 0;
        int32_t dPrevStartY = 0;
        bool hasPrevStart = false;
        int32_t dPrev2StartX = 0;
        int32_t dPrev2StartY = 0;
        bool hasPrev2Start = false;
        lookupPairDeltas(prevCalibCam_.frameId, stamped.frameId, dStartX, dStartY, hasStart, dEndX, dEndY, hasEnd,
                         dPrevStartX, dPrevStartY, hasPrevStart, dPrev2StartX, dPrev2StartY, hasPrev2Start);

        if (hasStart && (hasEnd || hasPrevStart) &&
            (!hasLastPhaseObservedFrameId_ || lastPhaseObservedFrameId_ != stamped.frameId))
        {
            float yawDeg = 0.0f;
            float pitchDeg = 0.0f;
            if (cameraTracker_.extractCameraDeltaDeg(prevCalibCam_, stamped, yawDeg, pitchDeg))
            {
                cameraTracker_.observeInputPhaseSample(yawDeg, pitchDeg, dStartX, dStartY, hasStart, dEndX, dEndY,
                                                       hasEnd, dPrevStartX, dPrevStartY, hasPrevStart, dPrev2StartX,
                                                       dPrev2StartY, hasPrev2Start);
                lastPhaseObservedFrameId_ = stamped.frameId;
                hasLastPhaseObservedFrameId_ = true;
            }
        }
        else if (!hasEnd && prevCalibCam_.frameId > 0u &&
                 (!hasLastPhaseObservedFrameId_ || lastPhaseObservedFrameId_ != prevCalibCam_.frameId))
        {
            // Support single-threaded games that call slSetConstants(N) before eSimulationEnd(N)
            // by observing the just-completed pair (N-2, N-1) once eSimulationEnd(N-1) is available.
            CameraConstants prevPrevCam {};
            CameraConstants prevCamPair {};
            if (cameraTracker_.findCameraPair(prevCalibCam_.frameId, prevPrevCam, prevCamPair))
            {
                int32_t pStartX = 0;
                int32_t pStartY = 0;
                bool pHasStart = false;
                int32_t pEndX = 0;
                int32_t pEndY = 0;
                bool pHasEnd = false;
                int32_t pPrevX = 0;
                int32_t pPrevY = 0;
                bool pHasPrev = false;
                int32_t pPrev2X = 0;
                int32_t pPrev2Y = 0;
                bool pHasPrev2 = false;
                lookupPairDeltas(prevPrevCam.frameId, prevCamPair.frameId, pStartX, pStartY, pHasStart, pEndX, pEndY,
                                 pHasEnd, pPrevX, pPrevY, pHasPrev, pPrev2X, pPrev2Y, pHasPrev2);
                if (pHasStart && pHasEnd)
                {
                    float yawDeg = 0.0f;
                    float pitchDeg = 0.0f;
                    if (cameraTracker_.extractCameraDeltaDeg(prevPrevCam, prevCamPair, yawDeg, pitchDeg))
                    {
                        cameraTracker_.observeInputPhaseSample(yawDeg, pitchDeg, pStartX, pStartY, pHasStart, pEndX,
                                                               pEndY, pHasEnd, pPrevX, pPrevY, pHasPrev, pPrev2X,
                                                               pPrev2Y, pHasPrev2);
                        lastPhaseObservedFrameId_ = prevCamPair.frameId;
                        hasLastPhaseObservedFrameId_ = true;
                    }
                }
            }
        }

        const bool phaseLocked = cameraTracker_.isInputAnchorPhaseLocked();
        const InputAnchorPhase phase = cameraTracker_.detectedInputAnchorPhase();
        if (phaseLocked && (!loggedInputPhaseLock_ || phase != lastLoggedInputPhase_))
        {
            float cStart = 0.0f;
            float cEnd = 0.0f;
            float cPrev = 0.0f;
            float cPrevMid = 0.0f;
            float cPrev2 = 0.0f;
            cameraTracker_.inputPhaseCorrelations(cStart, cEnd, cPrev, cPrevMid, cPrev2);
            char buf[200] {};
            std::snprintf(buf, sizeof(buf),
                          "Input anchor phase %s: %s (corr start=%.2f end=%.2f prev=%.2f mid=%.2f prev2=%.2f)",
                          loggedInputPhaseLock_ ? "switched" : "locked", inputAnchorPhaseName(phase), cStart, cEnd,
                          cPrev, cPrevMid, cPrev2);
            logMessage(LogLevel::Info, buf);
            loggedInputPhaseLock_ = true;
            lastLoggedInputPhase_ = phase;
        }

        const CalibrationCountPair calibCounts = selectPhaseCalibrationCounts(
            phase, dStartX, dStartY, hasStart, dEndX, dEndY, hasEnd, dPrevStartX, dPrevStartY, hasPrevStart,
            dPrev2StartX, dPrev2StartY, hasPrev2Start, arrivedDx, arrivedDy);
        cameraTracker_.updateCalibration(prevCalibCam_, stamped, calibCounts.dx, calibCounts.dy, arrivedDx, arrivedDy);
    }
    prevCalibCam_ = stamped;
    prevCalibTimestampUs_ = stamped.timestampUs;
    hasPrevCalibCam_ = true;
}

void FrameWarpEngine::onSimulationStart(uint32_t frameId)
{
    int64_t mx = 0;
    int64_t my = 0;
    uint64_t seq = 0;
    uint64_t tx = 0;
    uint64_t ty = 0;
    int64_t leadX = 0;
    int64_t leadY = 0;
    if (liveMouseActive_.load(std::memory_order_acquire))
    {
        rawInput_.ring().consumedTravelAndLeadSnapshot(seq, mx, my, tx, ty, leadX, leadY);
    }
    else
    {
        rawInput_.ring().currentTotalsAndTravel(mx, my, tx, ty);
        seq = rawInput_.ring().currentSeq();
    }
    {
        std::scoped_lock simLock(simLeadMutex_);
        const size_t slot = frameId % CameraTracker::kSimStartRingSize;
        if (!(simLeadRing_[slot].valid && simLeadRing_[slot].frameId == frameId))
            simLeadRing_[slot] = SimLeadEntry { frameId, leadX, leadY, true };
    }
    // Include injected Draw Ahead lead in the frame's baseline so calibration and warp match the drawn view.
    const uint64_t nowUs = RawMouseInput::nowUs();
    if (TraceRecorder* tr = traceRecorder_.load(std::memory_order_acquire); tr && tr->isEnabled())
        tr->recordSimStart(nowUs, frameId, mx + leadX, my + leadY, true, tx, ty);
    cameraTracker_.recordSimulationStart(frameId, nowUs, mx + leadX, my + leadY, true, seq, tx, ty);
}

void FrameWarpEngine::onSimulationEnd(uint32_t frameId)
{
    int64_t mx = 0;
    int64_t my = 0;
    uint64_t seq = 0;
    uint64_t tx = 0;
    uint64_t ty = 0;
    int64_t leadX = 0;
    int64_t leadY = 0;
    if (liveMouseActive_.load(std::memory_order_acquire))
    {
        rawInput_.ring().consumedTravelAndLeadSnapshot(seq, mx, my, tx, ty, leadX, leadY);
    }
    else
    {
        rawInput_.ring().currentTotalsAndTravel(mx, my, tx, ty);
        seq = rawInput_.ring().currentSeq();
    }
    {
        std::scoped_lock simLock(simLeadMutex_);
        const size_t slot = frameId % CameraTracker::kSimStartRingSize;
        if (!(simEndLeadRing_[slot].valid && simEndLeadRing_[slot].frameId == frameId))
            simEndLeadRing_[slot] = SimLeadEntry { frameId, leadX, leadY, true };
    }
    // Include injected Draw Ahead lead in the frame's baseline so calibration and warp match the drawn view.
    const uint64_t nowUs = RawMouseInput::nowUs();
    if (TraceRecorder* tr = traceRecorder_.load(std::memory_order_acquire); tr && tr->isEnabled())
        tr->recordSimEnd(nowUs, frameId, mx + leadX, my + leadY, true, tx, ty);
    cameraTracker_.recordSimulationEnd(frameId, nowUs, mx + leadX, my + leadY, true, seq, tx, ty);
}

void FrameWarpEngine::onPresentStart(uint32_t frameId)
{
    const uint64_t nowUs = RawMouseInput::nowUs();
    if (TraceRecorder* tr = traceRecorder_.load(std::memory_order_acquire); tr && tr->isEnabled())
        tr->recordPresentStart(nowUs, frameId, hostFgActive_.load(std::memory_order_acquire));
    std::scoped_lock lock(stateMutex_);
    lastPresentStartUs_ = nowUs;
    if (hasPresentingFrameId_ && presentingFrameId_ == frameId)
        return;
    presentingFrameId_ = frameId;
    hasPresentingFrameId_ = true;
}

void FrameWarpEngine::onGameMouseRead()
{
    int64_t mx = 0;
    int64_t my = 0;
    uint64_t seq = 0;
    uint64_t tx = 0;
    uint64_t ty = 0;
    int64_t leadX = 0;
    int64_t leadY = 0;
    if (liveMouseActive_.load(std::memory_order_acquire))
    {
        rawInput_.ring().consumedTravelAndLeadSnapshot(seq, mx, my, tx, ty, leadX, leadY);
    }
    else
    {
        rawInput_.ring().currentTotalsAndTravel(mx, my, tx, ty);
        seq = rawInput_.ring().currentSeq();
    }

    int64_t arrivedX = 0;
    int64_t arrivedY = 0;
    rawInput_.ring().currentTotals(arrivedX, arrivedY);

    const uint64_t nowUs = RawMouseInput::nowUs();
    std::scoped_lock lock(externalMouseMutex_);
    externalMouse_.valid = true;
    externalMouse_.timestampUs = nowUs;
    externalMouse_.totalX = mx + leadX;
    externalMouse_.totalY = my + leadY;
    externalMouse_.seq = seq;
    externalMouse_.travelX = tx;
    externalMouse_.travelY = ty;
    externalMouse_.leadX = leadX;
    externalMouse_.leadY = leadY;
    externalMouse_.arrivedX = arrivedX;
    externalMouse_.arrivedY = arrivedY;
}

void FrameWarpEngine::onUpscalerInputs(const UpscalerFrameInputs& in, ID3D12GraphicsCommandList* cmdList)
{
    std::scoped_lock lock(stateMutex_);
    if (!initialized_.load(std::memory_order_relaxed) || !config_.enabled ||
        deviceLost_.load(std::memory_order_acquire) || !cmdList)
        return;

    const uint64_t nowUs = RawMouseInput::nowUs();
    const bool streamlineCamFresh = isTimestampFreshUs(hasSeenStreamlineCam_, lastStreamlineCamUs_, nowUs);
    const bool streamlineMarkersFresh = isTimestampFreshUs(hasPresentingFrameId_, lastPresentStartUs_, nowUs);
    const bool streamlineDepthFresh = isTimestampFreshUs(hasSeenStreamlineDepth_, lastStreamlineDepthUs_, nowUs);
    const bool needCameraAndMv =
        (config_.cameraSource == CameraSourceMode::Universal) ||
        (config_.cameraSource == CameraSourceMode::Auto && !(streamlineCamFresh && streamlineMarkersFresh));
    const bool needDepth = (config_.cameraSource == CameraSourceMode::Universal) || !streamlineDepthFresh;
    const bool needMvOnly = !needCameraAndMv && config_.thirdPersonCharMask;
    if (!needCameraAndMv && !needDepth && !needMvOnly)
        return;

    const uint32_t slot = in.frameId % kSnapshotSlots;
    if (needDepth && in.depth)
    {
        if (snapshotDepthOnCmdList(cmdList, in.frameId, static_cast<ID3D12Resource*>(in.depth), in.depthW, in.depthH,
                                   in.depthState, /*isUpscaler=*/true) &&
            upscalerDepthRing_[slot].valid && upscalerDepthRing_[slot].frameId == in.frameId &&
            upscalerDepthRing_[slot].tex)
        {
            lastUpscalerDepthSlot_ = static_cast<int>(slot);
            lastUpscalerDepthUs_ = nowUs;
        }
    }

    if (!needCameraAndMv)
    {
        if (needMvOnly && in.mv)
        {
            snapshotMvOnCmdList(cmdList, in, slot, 0, 0, 0, 0, 0);
            if (mvRing_[slot].valid && mvRing_[slot].frameId == in.frameId && mvRing_[slot].tex)
                lastUpscalerMvSlot_ = static_cast<int>(slot);
        }
        else if (!config_.thirdPersonCharMask)
        {
            lastUpscalerMvSlot_ = -1;
        }
        return;
    }

    const uint32_t w = (in.outputW != 0u) ? in.outputW : ((in.renderW != 0u) ? in.renderW : 1920u);
    const uint32_t h = (in.outputH != 0u) ? in.outputH : ((in.renderH != 0u) ? in.renderH : 1080u);
    const float aspect = (h > 0u) ? (static_cast<float>(w) / static_cast<float>(h)) : (16.0f / 9.0f);
    const float autoFovRad =
        (std::isfinite(in.fovYRad) && in.fovYRad > 0.15f && in.fovYRad < 2.8f) ? in.fovYRad : math::degToRad(60.0f);
    const float fovRad = (config_.manualFovDeg >= 20.0f && config_.manualFovDeg <= 140.0f)
                             ? math::degToRad(config_.manualFovDeg)
                             : autoFovRad;

    int64_t curConsumedX = 0;
    int64_t curConsumedY = 0;
    uint64_t curConsumedSeq = 0;
    uint64_t curConsumedTravelX = 0;
    uint64_t curConsumedTravelY = 0;
    int64_t curLeadX = 0;
    int64_t curLeadY = 0;
    ExternalMouseAnchor ext {};
    {
        std::scoped_lock extLock(externalMouseMutex_);
        ext = externalMouse_;
    }
    const bool useExternalAnchor = ext.valid && nowUs >= ext.timestampUs && (nowUs - ext.timestampUs) <= 100000ull &&
                                   (ext.timestampUs > lastConsumedExternalMouseUs_ || prevUpscalerUsedExternalAnchor_);
    uint64_t anchorTsUs = nowUs;
    if (useExternalAnchor)
    {
        curConsumedX = ext.totalX;
        curConsumedY = ext.totalY;
        curConsumedSeq = ext.seq;
        curConsumedTravelX = ext.travelX;
        curConsumedTravelY = ext.travelY;
        curLeadX = ext.leadX;
        curLeadY = ext.leadY;
        anchorTsUs = ext.timestampUs;
        if (ext.timestampUs > lastConsumedExternalMouseUs_)
            lastConsumedExternalMouseUs_ = ext.timestampUs;
    }
    else if (liveMouseActive_.load(std::memory_order_acquire))
    {
        rawInput_.ring().consumedTravelAndLeadSnapshot(curConsumedSeq, curConsumedX, curConsumedY, curConsumedTravelX,
                                                       curConsumedTravelY, curLeadX, curLeadY);
        // Include injected Draw Ahead lead in the frame's baseline so calibration and warp match the drawn view.
        curConsumedX += curLeadX;
        curConsumedY += curLeadY;
    }
    else
    {
        rawInput_.ring().currentTotalsAndTravel(curConsumedX, curConsumedY, curConsumedTravelX, curConsumedTravelY);
        curConsumedSeq = rawInput_.ring().currentSeq();
    }

    int64_t curArrivedX = 0;
    int64_t curArrivedY = 0;
    if (useExternalAnchor)
    {
        curArrivedX = ext.arrivedX;
        curArrivedY = ext.arrivedY;
    }
    else
    {
        rawInput_.ring().currentTotals(curArrivedX, curArrivedY);
    }

    int32_t dConsumedX = 0;
    int32_t dConsumedY = 0;
    int32_t dArrivedX = 0;
    int32_t dArrivedY = 0;
    uint64_t dtUs = 0;
    if (hasPrevUpscalerMouse_ && useExternalAnchor == prevUpscalerUsedExternalAnchor_)
    {
        dConsumedX = static_cast<int32_t>(curConsumedX - prevUpscalerConsumedX_);
        dConsumedY = static_cast<int32_t>(curConsumedY - prevUpscalerConsumedY_);
        dArrivedX = static_cast<int32_t>(curArrivedX - prevUpscalerArrivedX_);
        dArrivedY = static_cast<int32_t>(curArrivedY - prevUpscalerArrivedY_);
        dtUs = (anchorTsUs > prevUpscalerTsUs_) ? (anchorTsUs - prevUpscalerTsUs_) : 0ull;
    }
    prevUpscalerConsumedX_ = curConsumedX;
    prevUpscalerConsumedY_ = curConsumedY;
    prevUpscalerArrivedX_ = curArrivedX;
    prevUpscalerArrivedY_ = curArrivedY;
    prevUpscalerTsUs_ = anchorTsUs;
    prevUpscalerUsedExternalAnchor_ = useExternalAnchor;
    lastUpscalerDeltaConsumedX_ = dConsumedX;
    lastUpscalerDeltaConsumedY_ = dConsumedY;
    hasPrevUpscalerMouse_ = true;

    const bool effectiveDepthInverted = d3d12::resolveDepthInverted(in.depthInverted, config_.depthInvertedOverride);
    UpscalerFrameState& fs = upscalerFrameRing_[slot];
    fs.cam = math::buildViewSpaceCamera(in.frameId, fovRad, aspect, in.nearPlane, in.farPlane, effectiveDepthInverted,
                                        nowUs);
    fs.rawDepthInverted = in.depthInverted;
    fs.anchorUs = anchorTsUs;
    fs.anchorMouseX = curConsumedX;
    fs.anchorMouseY = curConsumedY;
    fs.anchorMouseSeq = curConsumedSeq;
    fs.anchorTravelX = curConsumedTravelX;
    fs.anchorTravelY = curConsumedTravelY;
    fs.anchorLeadX = curLeadX;
    fs.anchorLeadY = curLeadY;
    fs.deltaConsumedX = dConsumedX;
    fs.deltaConsumedY = dConsumedY;
    fs.hasAnchor = true;
    fs.presented = false;
    fs.valid = true;
    lastUpscalerFrameSlot_ = static_cast<int>(slot);

    if (in.mv)
    {
        snapshotMvOnCmdList(cmdList, in, slot, dConsumedX, dConsumedY, dArrivedX, dArrivedY, dtUs);
        if (mvRing_[slot].valid && mvRing_[slot].frameId == in.frameId && mvRing_[slot].tex)
            lastUpscalerMvSlot_ = static_cast<int>(slot);
    }
}

void FrameWarpEngine::onDlssgEvaluate(uint32_t frameToken, uint32_t prevFrameToken, uint32_t numFramesToGenerate,
                                      int64_t evalUs, uint64_t backbufferHint)
{
    std::scoped_lock lock(stateMutex_);
    if (!initialized_.load(std::memory_order_relaxed) || !config_.enabled ||
        deviceLost_.load(std::memory_order_acquire))
    {
        return;
    }
    const int64_t tsUs = (evalUs > 0) ? evalUs : static_cast<int64_t>(RawMouseInput::nowUs());
    dlssgQueue_.onDlssgEvaluate(frameToken, prevFrameToken, numFramesToGenerate, tsUs, backbufferHint);
}

void FrameWarpEngine::onStreamlineResources(ID3D12Resource* depth, uint32_t depthW, uint32_t depthH,
                                            ID3D12Resource* hudless, uint32_t hudlessW, uint32_t hudlessH,
                                            uint32_t depthState, uint32_t hudlessState, uint32_t frameId,
                                            ID3D12GraphicsCommandList* cmdList, uint32_t depthLifecycle,
                                            uint32_t hudlessLifecycle)
{
    StreamlineResourceTag tag {};
    tag.frameId = frameId;
    tag.depth = depth;
    tag.depthState = depthState;
    tag.depthWidth = depthW;
    tag.depthHeight = depthH;
    tag.depthLifecycle = depthLifecycle;
    tag.hudless = hudless;
    tag.hudlessState = hudlessState;
    tag.hudlessLifecycle = hudlessLifecycle;
    (void) hudlessW;
    (void) hudlessH;
    onStreamlineResources(tag, cmdList);
}

void FrameWarpEngine::onStreamlineResources(const StreamlineResourceTag& tag, ID3D12GraphicsCommandList* cmdList)
{
    std::scoped_lock lock(stateMutex_);
    if (!initialized_.load(std::memory_order_relaxed) || !config_.enabled ||
        deviceLost_.load(std::memory_order_acquire))
        return;

    auto* depth = static_cast<ID3D12Resource*>(tag.depth);
    auto* hudless = static_cast<ID3D12Resource*>(tag.hudless);
    auto* uiAlpha = static_cast<ID3D12Resource*>(tag.uiColorAlpha);

    CameraConstants latest {};
    const bool hasLatestCam = cameraTracker_.latestCamera(latest);

    if (depth)
    {
        const bool latestDepthSnapshotted = hasLatestCam && latest.frameId != 0u &&
                                            depthRing_[latest.frameId % kSnapshotSlots].valid &&
                                            depthRing_[latest.frameId % kSnapshotSlots].frameId == latest.frameId;
        const LegacyTagResolution depthRes =
            resolveLegacyTagFrame(tag.frameId, tag.depthLifecycle, d3d12::kResourceLifecycleValidUntilPresent,
                                  hasLatestCam, latest.frameId, latestDepthSnapshotted);

        setTaggedResource(taggedDepth_, depth);
        taggedDepthW_ = tag.depthWidth;
        taggedDepthH_ = tag.depthHeight;
        taggedDepthState_ = tag.depthState;
        taggedDepthLifecycle_ = tag.depthLifecycle;
        taggedDepthUs_ = RawMouseInput::nowUs();
        taggedDepthPersistent_ = depthRes.markPersistent;
        taggedDepthPending_ = depthRes.markPending;
        taggedDepthFrameId_ = depthRes.stampNow ? depthRes.snapFrameId : 0u;
        hasTaggedDepthFrameId_ = depthRes.stampNow && (depthRes.snapFrameId != 0u);
        taggedDepthLiveUsable_ = (tag.depthLifecycle == d3d12::kResourceLifecycleValidUntilPresent) &&
                                 d3d12::isSafeLiveCopyState(tag.depthState) && d3d12::isUsableLiveDepthResource(depth);

        if (cmdList && depthRes.stampNow && depthRes.snapFrameId != 0u)
        {
            if (snapshotDepthOnCmdList(cmdList, depthRes.snapFrameId, depth, tag.depthWidth, tag.depthHeight,
                                       tag.depthState,
                                       /*isUpscaler=*/false))
            {
                hasSeenStreamlineDepth_ = true;
                lastStreamlineDepthUs_ = RawMouseInput::nowUs();
            }
        }
    }
    if (hudless)
    {
        const bool latestHudlessSnapshotted = hasLatestCam && latest.frameId != 0u &&
                                              hudlessRing_[latest.frameId % kSnapshotSlots].valid &&
                                              hudlessRing_[latest.frameId % kSnapshotSlots].frameId == latest.frameId;
        const LegacyTagResolution hudlessRes =
            resolveLegacyTagFrame(tag.frameId, tag.hudlessLifecycle, d3d12::kResourceLifecycleValidUntilPresent,
                                  hasLatestCam, latest.frameId, latestHudlessSnapshotted);

        setTaggedResource(taggedHudless_, hudless);
        taggedHudlessState_ = tag.hudlessState;
        taggedHudlessLifecycle_ = tag.hudlessLifecycle;
        taggedHudlessPersistent_ = hudlessRes.markPersistent;
        taggedHudlessPending_ = hudlessRes.markPending;
        taggedHudlessFrameId_ = hudlessRes.stampNow ? hudlessRes.snapFrameId : 0u;
        hasTaggedHudlessFrameId_ = hudlessRes.stampNow && (hudlessRes.snapFrameId != 0u);

        // Defer eValidUntilPresent HUD-less buffers to Present-time live copy so early batch tags
        // before post-processing/tonemapping never lock an unrendered or previous-frame HUD-less buffer.
        if (cmdList && hudlessRes.stampNow && hudlessRes.snapFrameId != 0u &&
            shouldSnapshotHudlessEarly(config_.useHudless, tag.hudlessLifecycle,
                                       d3d12::kResourceLifecycleValidUntilPresent))
        {
            snapshotHudlessOnCmdList(cmdList, hudlessRes.snapFrameId, hudless, tag.hudlessState);
        }
    }
    if (uiAlpha)
    {
        const uint32_t uiFrameId = (tag.frameId != 0u) ? tag.frameId : (hasLatestCam ? latest.frameId : 0u);
        setTaggedResource(taggedUiAlpha_, uiAlpha);
        taggedUiAlphaW_ = tag.uiColorAlphaWidth;
        taggedUiAlphaH_ = tag.uiColorAlphaHeight;
        taggedUiAlphaFormat_ = tag.uiColorAlphaFormat;
        taggedUiAlphaState_ = tag.uiColorAlphaState;
        taggedUiAlphaFrameId_ = uiFrameId;
        hasTaggedUiAlphaFrameId_ = (uiFrameId != 0u);
        taggedUiAlphaPremul_ = tag.uiPremultiplied;

        if (cmdList && uiFrameId != 0u && d3d12::isKnownResourceState(tag.uiColorAlphaState))
        {
            snapshotUiColorAlphaOnCmdList(cmdList, uiFrameId, uiAlpha, tag.uiColorAlphaState, tag.uiPremultiplied);
        }
    }
}

void FrameWarpEngine::onStreamlineEvaluate(uint32_t frameId, ID3D12GraphicsCommandList* cmdList)
{
    std::scoped_lock lock(stateMutex_);
    if (!initialized_.load(std::memory_order_relaxed) || !config_.enabled ||
        deviceLost_.load(std::memory_order_acquire) || !cmdList)
        return;

    const uint32_t slot = frameId % kSnapshotSlots;
    const bool depthTagMatches =
        taggedDepthPersistent_ || taggedDepthPending_ || (hasTaggedDepthFrameId_ && taggedDepthFrameId_ == frameId);
    if (taggedDepth_ && depthTagMatches && !(depthRing_[slot].valid && depthRing_[slot].frameId == frameId))
    {
        if (taggedDepthPending_)
        {
            taggedDepthFrameId_ = frameId;
            hasTaggedDepthFrameId_ = (frameId != 0u);
            taggedDepthPending_ = false;
        }
        if (snapshotDepthOnCmdList(cmdList, frameId, taggedDepth_, taggedDepthW_, taggedDepthH_, taggedDepthState_,
                                   /*isUpscaler=*/false))
        {
            hasSeenStreamlineDepth_ = true;
            lastStreamlineDepthUs_ = RawMouseInput::nowUs();
        }
    }

    const bool hudlessTagMatches =
        taggedHudlessPending_ || (hasTaggedHudlessFrameId_ && taggedHudlessFrameId_ == frameId);
    if (taggedHudless_ && hudlessTagMatches &&
        shouldSnapshotHudlessEarly(config_.useHudless, taggedHudlessLifecycle_,
                                   d3d12::kResourceLifecycleValidUntilPresent) &&
        !(hudlessRing_[slot].valid && hudlessRing_[slot].frameId == frameId))
    {
        if (taggedHudlessPending_)
        {
            taggedHudlessFrameId_ = frameId;
            hasTaggedHudlessFrameId_ = (frameId != 0u);
            taggedHudlessPending_ = false;
        }
        snapshotHudlessOnCmdList(cmdList, frameId, taggedHudless_, taggedHudlessState_);
    }
}

void FrameWarpEngine::completePendingLatencySample(bool waitedOnPreviousFence)
{
    if (!fence_ || deviceLost_.load(std::memory_order_acquire))
        return;

    const UINT64 completed = fence_->GetCompletedValue();
    if (d3d12::isDeviceRemovedFence(completed))
    {
        markDeviceLost("D3D12 device removed (fence sentinel)");
        return;
    }

    const uint64_t afterWaitUs = RawMouseInput::nowUs();
    const uint64_t latestFence = fenceValue_.load(std::memory_order_acquire);

    for (uint32_t i = 0; i < kPresentSlots; ++i)
    {
        PendingLatencySample& s = pendingLatSamples_[i];
        if (!s.valid || completed < s.fenceValue)
            continue;

        const uint64_t elapsedUs = (afterWaitUs > s.submitUs) ? (afterWaitUs - s.submitUs) : 0ull;
        uint64_t gpuDoneUs = afterWaitUs;
        uint64_t tracePreWarpDoneUs = 0ull;
        uint64_t traceCpuLatchUs = s.cpuLatchUs;
        bool usedCalibratedTimestamps = false;

        if (s.hasTimestamps && timestampMap_ && s.timestampSlot < kPresentSlots)
        {
            const uint64_t startTick = timestampMap_[s.timestampSlot * 2u];
            const uint64_t endTick = timestampMap_[s.timestampSlot * 2u + 1u];
            slots_[s.timestampSlot].timestampPending = false;

            if (s.hasClockCal && s.cpuFreqHz > 0ull && s.timestampFreqHz > 0ull && endTick >= startTick)
            {
                int64_t preUsSigned = 0;
                int64_t doneUsSigned = 0;
                if (tryComputeGpuClockCalibrationToUs(startTick, s.timestampFreqHz, s.gpuCalTick, s.cpuCalTick,
                                                      s.cpuFreqHz, preUsSigned) &&
                    tryComputeGpuClockCalibrationToUs(endTick, s.timestampFreqHz, s.gpuCalTick, s.cpuCalTick,
                                                      s.cpuFreqHz, doneUsSigned) &&
                    preUsSigned > 0 && doneUsSigned >= preUsSigned)
                {
                    const uint64_t preUs = static_cast<uint64_t>(preUsSigned);
                    const uint64_t doneUs = static_cast<uint64_t>(doneUsSigned);
                    if (doneUs >= s.submitUs && (doneUs - s.submitUs) <= 200000ull)
                    {
                        gpuDoneUs = doneUs;
                        usedCalibratedTimestamps = true;

                        const uint64_t cpuLatchUs =
                            s.usedLateLatch ? slots_[s.timestampSlot].cpuLatchUs.load(std::memory_order_acquire)
                                            : s.cpuLatchUs;
                        tracePreWarpDoneUs = preUs;
                        traceCpuLatchUs = cpuLatchUs;
                        const LateLatchTelemetry tel =
                            computeLateLatchTelemetry(s.submitUs, preUs, cpuLatchUs, doneUs, s.anchorMouseUs);
                        const float qWaitMs =
                            std::clamp(static_cast<float>(tel.renderQueueWaitUs) / 1000.0f, 0.0f, 200.0f);
                        gpuQueueEmaMs_ =
                            (gpuQueueEmaMs_ <= 0.0f) ? qWaitMs : (gpuQueueEmaMs_ * 0.85f + qWaitMs * 0.15f);
                    }
                }
            }

            if (!usedCalibratedTimestamps)
            {
                double gpuMs = 0.0;
                if (d3d12::tryComputeGpuDurationMs(startTick, endTick, s.timestampFreqHz, gpuMs))
                {
                    const float execMs = std::clamp(static_cast<float>(gpuMs), 0.01f, 80.0f);
                    gpuQueueEmaMs_ = (gpuQueueEmaMs_ <= 0.0f) ? execMs : (gpuQueueEmaMs_ * 0.85f + execMs * 0.15f);
                    const uint64_t gpuExecUs =
                        std::min<uint64_t>(elapsedUs, static_cast<uint64_t>(std::llround(gpuMs * 1000.0)));
                    gpuDoneUs = s.submitUs + gpuExecUs;
                }
                else
                {
                    const uint64_t estExecUs =
                        (gpuQueueEmaMs_ > 0.1f)
                            ? std::min<uint64_t>(elapsedUs, static_cast<uint64_t>(gpuQueueEmaMs_ * 1000.0f))
                            : (elapsedUs / 2ull);
                    gpuDoneUs = s.submitUs + estExecUs;
                }
            }
        }
        else if (waitedOnPreviousFence && s.fenceValue == latestFence)
        {
            const float execMs = std::clamp(static_cast<float>(elapsedUs) / 1000.0f, 0.2f, 80.0f);
            gpuQueueEmaMs_ = (gpuQueueEmaMs_ <= 0.0f) ? execMs : (gpuQueueEmaMs_ * 0.85f + execMs * 0.15f);
        }
        else
        {
            const uint64_t estExecUs =
                (gpuQueueEmaMs_ > 0.1f) ? std::min<uint64_t>(elapsedUs, static_cast<uint64_t>(gpuQueueEmaMs_ * 1000.0f))
                                        : (elapsedUs / 2ull);
            gpuDoneUs = s.submitUs + estExecUs;
        }

        if (s.hasMotion)
        {
            uint64_t effUsedUs = s.effectiveUsedUs;
            if (s.usedLateLatch && s.timestampSlot < kPresentSlots)
            {
                const uint64_t latchedEff = slots_[s.timestampSlot].effectiveUsedUs.load(std::memory_order_acquire);
                if (latchedEff > 0ull)
                    effUsedUs = latchedEff;
            }
            const float nativeMs = std::clamp(
                static_cast<float>(gpuDoneUs > s.anchorMouseUs ? gpuDoneUs - s.anchorMouseUs : 0ull) / 1000.0f, 0.0f,
                200.0f);
            const float warpMs = std::clamp(
                static_cast<float>(gpuDoneUs > effUsedUs ? gpuDoneUs - effUsedUs : 0ull) / 1000.0f, 0.0f, nativeMs);
            nativeLatencyEmaMs_ =
                (nativeLatencyEmaMs_ <= 0.0f) ? nativeMs : (nativeLatencyEmaMs_ * 0.88f + nativeMs * 0.12f);
            turnLatencyEmaMs_ = (turnLatencyEmaMs_ <= 0.0f) ? warpMs : (turnLatencyEmaMs_ * 0.88f + warpMs * 0.12f);
            presentStatus_.nativeTurnLatencyMs = nativeLatencyEmaMs_;
            presentStatus_.turnLatencyMs = turnLatencyEmaMs_;
        }
        if (TraceRecorder* tr = traceRecorder_.load(std::memory_order_acquire); tr && tr->isEnabled())
        {
            if (s.usedLateLatch && traceCpuLatchUs == s.cpuLatchUs && s.timestampSlot < kPresentSlots)
            {
                const uint64_t latchedCpu = slots_[s.timestampSlot].cpuLatchUs.load(std::memory_order_acquire);
                if (latchedCpu > 0ull)
                    traceCpuLatchUs = latchedCpu;
            }
            TracePresentEvent ev {};
            ev.frameId = s.frameId;
            ev.width = s.width;
            ev.height = s.height;
            ev.hostFgActive = s.hostFgActive;
            ev.hasDepth = s.hasDepth;
            ev.hasLatchTelemetry = true;
            ev.lateLatchMode = s.lateLatchMode;
            ev.preWarpDoneUs = tracePreWarpDoneUs;
            ev.cpuLatchUs = traceCpuLatchUs;
            ev.gpuDoneUs = gpuDoneUs;
            ev.translationLeadMeters = s.translationLeadMeters;
            ev.borderUncoveredPct = s.borderUncoveredPct;
            ev.hasFgMeta = s.hasFgMeta;
            ev.fgPhaseT = s.fgPhaseT;
            ev.fgIsGenerated = s.fgIsGenerated;
            ev.fgSourceMode = s.fgSourceMode;
            ev.fgQueueDepth = s.fgQueueDepth;
            ev.hasUiAlpha = s.hasUiAlpha;
            tr->recordPresentWithTelemetry(s.submitUs, ev);
        }
        s.valid = false;
    }
}

bool FrameWarpEngine::ensureLateLatchWorker()
{
    if (latchWorkerActive_.load(std::memory_order_acquire))
        return true;

    std::scoped_lock lock(latchQueueMutex_);
    if (latchWorkerActive_.load(std::memory_order_relaxed))
        return true;
    if (!preWarpDoneFence_ || !cpuLatchReadyFence_ || !preWarpDoneEvent_)
        return false;

    latchWorkerStop_.store(false, std::memory_order_release);
    latchCancelPending_.store(false, std::memory_order_release);
    try
    {
        latchWorkerThread_ = std::thread([this]() { lateLatchThreadLoop(); });
        latchWorkerActive_.store(true, std::memory_order_release);
        return true;
    }
    catch (...)
    {
        latchWorkerActive_.store(false, std::memory_order_release);
        return false;
    }
}

void FrameWarpEngine::stopLateLatchWorker()
{
    latchWorkerStop_.store(true, std::memory_order_release);
    latchCancelPending_.store(true, std::memory_order_release);
    {
        std::scoped_lock lock(latchQueueMutex_);
        latchQueueCv_.notify_all();
    }
    if (preWarpDoneEvent_)
        SetEvent(static_cast<HANDLE>(preWarpDoneEvent_));
    if (latchWorkerThread_.joinable())
        latchWorkerThread_.join();
    latchWorkerActive_.store(false, std::memory_order_release);
    latchCancelPending_.store(false, std::memory_order_release);
}

void FrameWarpEngine::drainLateLatchWorkerAndFences()
{
    if (latchWorkerActive_.load(std::memory_order_acquire))
    {
        latchCancelPending_.store(true, std::memory_order_release);
        {
            std::unique_lock lock(latchQueueMutex_);
            latchQueueCv_.notify_all();
            if (preWarpDoneEvent_)
                SetEvent(static_cast<HANDLE>(preWarpDoneEvent_));
            latchQueueCv_.wait(lock, [this]() { return latchQueue_.empty() && !latchJobInFlight_; });
        }
        latchCancelPending_.store(false, std::memory_order_release);
    }
    waitForGpuFence(fenceValue_.load(std::memory_order_acquire), 2000u);
    for (uint32_t i = 0; i < kPresentSlots; ++i)
        resetLateLatchState(slots_[i].latchState);
}

void FrameWarpEngine::enqueueLateLatchJob(const LateLatchJob& job)
{
    std::scoped_lock lock(latchQueueMutex_);
    latchQueue_.push_back(job);
    latchQueueCv_.notify_one();
}

void FrameWarpEngine::lateLatchThreadLoop()
{
    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_TIME_CRITICAL);

    for (;;)
    {
        LateLatchJob job {};
        {
            std::unique_lock lock(latchQueueMutex_);
            latchQueueCv_.wait(lock, [this]() { return !latchQueue_.empty() || latchWorkerStop_.load(); });
            if (latchQueue_.empty() && latchWorkerStop_.load())
                return;
            job = latchQueue_.front();
            latchQueue_.pop_front();
            latchJobInFlight_ = true;
        }

        const bool cancelling =
            latchWorkerStop_.load(std::memory_order_acquire) || latchCancelPending_.load(std::memory_order_acquire);
        bool signaledReady = false;
        uint64_t wakeUs = RawMouseInput::nowUs();

        if (!cancelling && preWarpDoneFence_ && preWarpDoneEvent_ && !deviceLost_.load(std::memory_order_acquire))
        {
            const UINT64 completed = preWarpDoneFence_->GetCompletedValue();
            if (d3d12::isDeviceRemovedFence(completed))
            {
                markDeviceLost("D3D12 device removed (pre-warp fence sentinel)");
            }
            else if (completed >= job.latchSeq)
            {
                signaledReady = true;
            }
            else
            {
                ResetEvent(static_cast<HANDLE>(preWarpDoneEvent_));
                if (SUCCEEDED(
                        preWarpDoneFence_->SetEventOnCompletion(job.latchSeq, static_cast<HANDLE>(preWarpDoneEvent_))))
                {
                    const uint64_t nowUs = RawMouseInput::nowUs();
                    const DWORD timeoutMs = (job.deadlineUs > nowUs)
                                                ? static_cast<DWORD>(std::clamp<uint64_t>(
                                                      (job.deadlineUs - nowUs + 999ull) / 1000ull, 1ull, 16ull))
                                                : 0u;
                    const DWORD wr = WaitForSingleObject(static_cast<HANDLE>(preWarpDoneEvent_), timeoutMs);
                    if (wr == WAIT_OBJECT_0 && !latchWorkerStop_.load(std::memory_order_acquire) &&
                        !latchCancelPending_.load(std::memory_order_acquire) &&
                        !deviceLost_.load(std::memory_order_acquire))
                    {
                        signaledReady = true;
                    }
                }
            }
            wakeUs = RawMouseInput::nowUs();
        }

        FrameSlot& slot = slots_[job.slotIdx % kPresentSlots];
        const double waitMs = (wakeUs > job.submitUs) ? (static_cast<double>(wakeUs - job.submitUs) / 1000.0) : 0.0;

        if (signaledReady && job.matrixMap != nullptr)
        {
            float freshMat[32] {};
            uint64_t effUsedUs = 0ull;
            if (recomputeLateLatchMatrix(job, rawInput_.ring(), wakeUs, freshMat, &effUsedUs))
            {
                std::memcpy(job.matrixMap, freshMat, sizeof(freshMat));
#if defined(_M_X64) || defined(_M_IX86) || defined(__x86_64__) || defined(__i386__)
                _mm_sfence();
#endif
                std::atomic_thread_fence(std::memory_order_release);
                slot.cpuLatchUs.store(wakeUs, std::memory_order_release);
                slot.effectiveUsedUs.store(effUsedUs, std::memory_order_release);
                tryTransitionLateLatchState(slot.latchState, LateLatchSlotState::PreWarpSubmitted,
                                            LateLatchSlotState::Latched);
                std::scoped_lock lmLock(latchMetricsMutex_);
                lateLatchMetrics_.recordLatch(waitMs, waitMs);
            }
            else
            {
                tryTransitionLateLatchState(slot.latchState, LateLatchSlotState::PreWarpSubmitted,
                                            LateLatchSlotState::TimedOut);
                std::scoped_lock lmLock(latchMetricsMutex_);
                lateLatchMetrics_.recordWatchdogMiss(waitMs);
            }
        }
        else if (cancelling || latchWorkerStop_.load(std::memory_order_acquire) ||
                 latchCancelPending_.load(std::memory_order_acquire))
        {
            tryTransitionLateLatchState(slot.latchState, LateLatchSlotState::PreWarpSubmitted,
                                        LateLatchSlotState::Cancelled);
        }
        else
        {
            tryTransitionLateLatchState(slot.latchState, LateLatchSlotState::PreWarpSubmitted,
                                        LateLatchSlotState::TimedOut);
            std::scoped_lock lmLock(latchMetricsMutex_);
            lateLatchMetrics_.recordWatchdogMiss(waitMs);
        }

        // Unconditionally signal cpuLatchReadyFence_ so GPU queue->Wait() can never hang.
        if (cpuLatchReadyFence_)
            cpuLatchReadyFence_->Signal(job.latchSeq);

        {
            std::scoped_lock lock(latchQueueMutex_);
            latchJobInFlight_ = false;
            latchQueueCv_.notify_all();
        }
    }
}

void FrameWarpEngine::submitMvProbeOnly(ID3D12CommandQueue* queue, int depthSlot, bool depthFromUpscaler, int mvSlot)
{
    const bool hasAnyProbePso = (mvProbe16x12Pso_ && mvProbe16x12RootSig_) || (mvProbePso_ && mvProbeRootSig_);
    if (!initialized_.load(std::memory_order_relaxed) || deviceLost_.load(std::memory_order_acquire) || !queue ||
        !fence_ || mvSlot < 0 || mvRing_[mvSlot].probed || !cmdList_ || !hasAnyProbePso || !auxHeap_)
        return;

    const uint32_t presentSlotIdx =
        static_cast<uint32_t>(presentCount_.load(std::memory_order_relaxed) % kPresentSlots);
    FrameSlot& slot = slots_[presentSlotIdx];
    if (!slot.alloc || !slot.mvProbeReadback || !slot.mvProbeMap)
        return;

    const uint64_t slotFence = slot.fenceValue;
    bool needWait = false;
    if (fence_ && slotFence > 0ull)
    {
        const UINT64 completed = fence_->GetCompletedValue();
        if (d3d12::isDeviceRemovedFence(completed))
        {
            markDeviceLost("D3D12 device removed (fence sentinel)");
            return;
        }
        needWait = (completed < slotFence);
    }
    if (needWait && !waitForGpuFence(slotFence, 100u))
        return;

    completePendingLatencySample(needWait);
    processCompletedMvProbes();
    flushRetiredResources(false);
    if (deviceLost_.load(std::memory_order_acquire))
        return;

    if (FAILED(slot.alloc->Reset()) || FAILED(cmdList_->Reset(slot.alloc, nullptr)))
        return;

    ID3D12DescriptorHeap* heaps[] = { auxHeap_ };
    cmdList_->SetDescriptorHeaps(1, heaps);

    const bool didDepthExtract = dispatchDepthExtractPass(presentSlotIdx, depthSlot, depthFromUpscaler);
    const bool submitted = dispatchMvProbePass(presentSlotIdx, depthSlot, depthFromUpscaler, mvSlot, true);
    if (FAILED(cmdList_->Close()) || !submitted)
        return;

    ID3D12CommandList* lists[] = { cmdList_ };
    queue->ExecuteCommandLists(1, lists);
    const uint64_t nextFence = fenceValue_.load(std::memory_order_relaxed) + 1ull;
    const HRESULT sigHr = queue->Signal(fence_, nextFence);
    if (FAILED(sigHr))
    {
        markDeviceLost("D3D12 queue->Signal failed during MV probe");
        return;
    }
    fenceValue_.store(nextFence, std::memory_order_release);
    slot.fenceValue = nextFence;
    {
        std::scoped_lock lock(stateMutex_);
        if (depthSlot >= 0)
        {
            DepthSnapshot& d = depthSnapshotAt(depthSlot, depthFromUpscaler);
            d.inFlightFenceValue = nextFence;
            if (didDepthExtract)
                d.extracted = true;
        }
        mvRing_[mvSlot].inFlightFenceValue = nextFence;
        mvRing_[mvSlot].probed = true;
    }
    slot.mvProbeFenceValue = nextFence;
    slot.mvProbePending = true;
}

bool FrameWarpEngine::onBeforePresent(ID3D12CommandQueue* queue, ID3D12Resource* backbuffer, uint32_t frameId)
{
    PresentFrameMeta meta {};
    meta.frameId = frameId;
    return onBeforePresentEx(queue, backbuffer, meta);
}

bool FrameWarpEngine::onBeforePresentEx(ID3D12CommandQueue* queue, ID3D12Resource* backbuffer,
                                        const PresentFrameMeta& meta)
{
    const uint32_t frameId = meta.frameId;
    std::scoped_lock gpuLock(presentGpuMutex_);
    const uint64_t curPresent = presentCount_.fetch_add(1ull, std::memory_order_relaxed) + 1ull;
    flushRetiredResources(false);
    completePendingLatencySample(false);
    processCompletedMvProbes();

    presentStatus_.warpedThisFrame = false;
    presentStatus_.hudlessActive = false;
    presentStatus_.temporalHudActive = false;
    presentStatus_.gunMaskActive = false;
    presentStatus_.charMaskActive = false;
    presentStatus_.edgeBlurActive = false;
    presentStatus_.mirrorEdgePadActive = false;
    presentStatus_.usingDepthSnapshot = false;
    presentStatus_.usingUniversalCamera = false;
    presentStatus_.hasMotionVectors = false;
    presentStatus_.drawAheadActive = false;
    presentStatus_.hasCamera = false;
    presentStatus_.hasDepth = false;
    presentStatus_.hasPresentMarkers = false;
    presentStatus_.lateLatchActive = false;
    presentStatus_.lateLatchModeActive = 0u;
    presentStatus_.detectedPivotMeters = cameraTracker_.estimatedPivotDistance();
    const InputAnchorPhase activeInputPhase = cameraTracker_.detectedInputAnchorPhase();
    presentStatus_.inputAnchorPhase = activeInputPhase;
    presentStatus_.inputAnchorPhaseLocked = cameraTracker_.isInputAnchorPhaseLocked();
    cameraTracker_.inputPhaseCorrelations(
        presentStatus_.inputPhaseCorrStart, presentStatus_.inputPhaseCorrEnd, presentStatus_.inputPhaseCorrPrevStart,
        presentStatus_.inputPhaseCorrPrevMidSimStart, presentStatus_.inputPhaseCorrPrev2SimStart);

    int depthSlot = -1;
    int prevDepthSlot = -1;
    bool depthFromUpscaler = false;
    int mvSlot = -1;
    int reservedHudlessSlot = -1;
    int reservedUiAlphaSlot = -1;
    bool usedMvForWarp = false;
    int usedNativeUiAlphaSlot = -1;
    ID3D12Resource* liveDepthRef = nullptr;
    ID3D12Resource* liveHudlessRef = nullptr;

    const auto releaseLiveRefsAndReserved = [&](bool submitted, uint64_t signaledFence, bool didDepthExtract,
                                                bool submittedMvProbe, int usedHudlessSlot, int usedCharMvSlot)
    {
        if (submitted)
        {
            if (liveDepthRef)
            {
                retireResource(liveDepthRef, 4u);
                liveDepthRef = nullptr;
            }
            if (liveHudlessRef)
            {
                retireResource(liveHudlessRef, 4u);
                liveHudlessRef = nullptr;
            }
        }
        else
        {
            d3d12::safeRelease(liveDepthRef);
            d3d12::safeRelease(liveHudlessRef);
        }

        std::scoped_lock lock(stateMutex_);
        if (submitted)
        {
            if (depthSlot >= 0)
            {
                DepthSnapshot& d = depthSnapshotAt(depthSlot, depthFromUpscaler);
                d.inFlightFenceValue = signaledFence;
                if (didDepthExtract)
                    d.extracted = true;
            }
            if (prevDepthSlot >= 0 && prevDepthSlot != depthSlot)
                depthSnapshotAt(prevDepthSlot, depthFromUpscaler).inFlightFenceValue = signaledFence;
            if (usedHudlessSlot >= 0 && usedHudlessSlot < static_cast<int>(kSnapshotSlots))
                hudlessRing_[usedHudlessSlot].inFlightFenceValue = signaledFence;
            else if (reservedHudlessSlot >= 0 && reservedHudlessSlot < static_cast<int>(kSnapshotSlots))
                hudlessRing_[reservedHudlessSlot].inFlightFenceValue = 0ull;
            if (usedNativeUiAlphaSlot >= 0 && usedNativeUiAlphaSlot < static_cast<int>(kSnapshotSlots))
                uiColorAlphaRing_[usedNativeUiAlphaSlot].inFlightFenceValue = signaledFence;
            else if (reservedUiAlphaSlot >= 0 && reservedUiAlphaSlot < static_cast<int>(kSnapshotSlots))
                uiColorAlphaRing_[reservedUiAlphaSlot].inFlightFenceValue = 0ull;
            if (submittedMvProbe && mvSlot >= 0 && mvSlot < static_cast<int>(kSnapshotSlots))
            {
                mvRing_[mvSlot].inFlightFenceValue = signaledFence;
                mvRing_[mvSlot].probed = true;
            }
            else if (mvSlot >= 0 && mvSlot < static_cast<int>(kSnapshotSlots) && mvSlot != usedCharMvSlot &&
                     !usedMvForWarp)
            {
                mvRing_[mvSlot].inFlightFenceValue = 0ull;
            }
            else if (usedMvForWarp && mvSlot >= 0 && mvSlot < static_cast<int>(kSnapshotSlots))
            {
                mvRing_[mvSlot].inFlightFenceValue = signaledFence;
            }
            if (usedCharMvSlot >= 0 && usedCharMvSlot < static_cast<int>(kSnapshotSlots))
                mvRing_[usedCharMvSlot].inFlightFenceValue = signaledFence;
        }
        else
        {
            if (depthSlot >= 0)
                depthSnapshotAt(depthSlot, depthFromUpscaler).inFlightFenceValue = 0ull;
            if (prevDepthSlot >= 0 && prevDepthSlot != depthSlot)
                depthSnapshotAt(prevDepthSlot, depthFromUpscaler).inFlightFenceValue = 0ull;
            if (reservedHudlessSlot >= 0 && reservedHudlessSlot < static_cast<int>(kSnapshotSlots))
                hudlessRing_[reservedHudlessSlot].inFlightFenceValue = 0ull;
            if (reservedUiAlphaSlot >= 0 && reservedUiAlphaSlot < static_cast<int>(kSnapshotSlots))
                uiColorAlphaRing_[reservedUiAlphaSlot].inFlightFenceValue = 0ull;
            if (mvSlot >= 0 && mvSlot < static_cast<int>(kSnapshotSlots))
                mvRing_[mvSlot].inFlightFenceValue = 0ull;
        }
        status_ = presentStatus_;
    };

    const auto clearStillFade = [&]()
    {
        lastWarpedYawDeg_ = 0.0f;
        lastWarpedPitchDeg_ = 0.0f;
        stillFadeFrames_ = 0u;
    };

    const auto resetLatencyEmas = [&]()
    {
        nativeLatencyEmaMs_ = 0.0f;
        turnLatencyEmaMs_ = 0.0f;
        gpuQueueEmaMs_ = 0.0f;
        presentStatus_.nativeTurnLatencyMs = 0.0f;
        presentStatus_.turnLatencyMs = 0.0f;
        presentStatus_.lastAnchorAgeMs = 0.0f;
        for (uint32_t i = 0; i < kPresentSlots; ++i)
            pendingLatSamples_[i].valid = false;
    };

    const auto skipAndPause = [&](WarpPauseReason reason, WarpSkipBucket bucket) -> bool
    {
        clearStillFade();
        pauseDrawAhead();
        reversalScaleEma_ = 1.0f;
        hasPrevBorderCam_ = false;
        hasPrevBorderMask_ = false;
        prevBorderMaskW_ = 0u;
        prevBorderMaskH_ = 0u;
        recordWarpSkip(presentStatus_, reason, bucket);
        releaseLiveRefsAndReserved(false, 0ull, false, false, -1, -1);
        return false;
    };

    const auto bucketForPauseReason = [](WarpPauseReason reason) -> WarpSkipBucket
    {
        switch (reason)
        {
        case WarpPauseReason::CameraStillDuringMouse:
            return WarpSkipBucket::Still;
        case WarpPauseReason::CursorVisible:
            return WarpSkipBucket::Cursor;
        case WarpPauseReason::CalibratingSensitivity:
            return WarpSkipBucket::Calibrating;
        case WarpPauseReason::NoLiveMouse:
            return WarpSkipBucket::NoLiveMouse;
        case WarpPauseReason::Disabled:
            return WarpSkipBucket::Disabled;
        case WarpPauseReason::NoCameraConstants:
            return WarpSkipBucket::Camera;
        case WarpPauseReason::NoDepthBuffer:
            return WarpSkipBucket::NoDepth;
        case WarpPauseReason::NoPresentMarkers:
            return WarpSkipBucket::NoMarker;
        default:
            return WarpSkipBucket::Other;
        }
    };

    const uint64_t presentNowUs = RawMouseInput::nowUs();
    if (lastPresentTimeUs_ != 0ull && presentNowUs > lastPresentTimeUs_)
    {
        const uint64_t dtUs = presentNowUs - lastPresentTimeUs_;
        if (dtUs >= 1000ull && dtUs <= 250000ull)
        {
            const float sampleMs = std::clamp(static_cast<float>(dtUs) / 1000.0f, 2.0f, 100.0f);
            frameTimeEmaMs_ = frameTimeEmaMs_ * 0.85f + sampleMs * 0.15f;
        }
    }
    lastPresentTimeUs_ = presentNowUs;
    const bool hostFgActive = hostFgActive_.load(std::memory_order_acquire);
    const bool liveMouse = liveMouseActive_.load(std::memory_order_acquire);
    const uint32_t colorSpace = swapChainColorSpace_.load(std::memory_order_acquire);
    presentStatus_.liveMouseActive = liveMouse;

    bool useUniversalPath = false;
    bool streamlineDepthFresh = false;
    bool usingLiveDepth = false;
    uint32_t targetFrameId = frameId;
    uint32_t snapSlot = 0u;
    uint32_t fgSourceMode = 0u;
    uint32_t fgQueueDepth = 0u;
    uint32_t explicitPrevFrameId = 0u;
    uint32_t explicitCurFrameId = 0u;
    bool hasExplicitFgSource = false;
    FgPresentPhase fgPhase {};
    CameraConstants renderedCam {};
    UpscalerFrameState upscalerFrameSnap {};
    ID3D12Resource* depthTex = nullptr;
    uint32_t depthSrvFmt = 0u;
    uint32_t depthTexW = 0u;
    uint32_t depthTexH = 0u;
    uint32_t depthW = 0u;
    uint32_t depthH = 0u;
    bool depthMatchesFrame = false;
    uint32_t liveDepthOrigState = kUnknownResourceState;
    uint32_t liveHudlessState = kUnknownResourceState;
    bool liveHudlessMatches = false;
    uint32_t liveHudlessLifecycle = 0u;
    ID3D12Resource* prevDepthTex = nullptr;
    uint32_t prevDepthSrvFmt = 0u;
    uint32_t prevDepthSubW = 0u;
    uint32_t prevDepthSubH = 0u;
    bool prevDepthReady = false;
    CameraConstants reprojPrevCam {};
    CameraConstants reprojCurCam {};
    bool hasReprojCamPair = false;
    bool nativeUiAlphaValid = false;
    bool nativeUiAlphaPremul = false;
    ID3D12Resource* nativeUiAlphaTex = nullptr;
    uint32_t nativeUiAlphaW = 0u;
    uint32_t nativeUiAlphaH = 0u;
    uint32_t nativeUiAlphaFmt = 0u;

    // Brief stateMutex_ critical section: snapshot config, markers, cadence, and claim snapshot ring slots.
    {
        std::scoped_lock lock(stateMutex_);
        presentConfig_ = config_;
        presentStatus_.ngxReady = status_.ngxReady;

        if (!initialized_.load(std::memory_order_relaxed) || !presentStatus_.ngxReady ||
            deviceLost_.load(std::memory_order_acquire))
        {
            pauseDrawAhead();
            reversalScaleEma_ = 1.0f;
            recordWarpSkip(presentStatus_, WarpPauseReason::NgxUnavailable, WarpSkipBucket::Other);
            status_ = presentStatus_;
            return false;
        }

        if (!presentConfig_.enabled)
        {
            if (shouldResetLatencyEmas(hasPrevEnabledState_, prevEnabledState_, false, 0u, 0u))
                resetLatencyEmas();
            hasPrevEnabledState_ = true;
            prevEnabledState_ = false;
            lastActiveFgMultiplier_ = 0u;
            clearStillFade();

            const bool slCamFresh = isTimestampFreshUs(hasSeenStreamlineCam_, lastStreamlineCamUs_, presentNowUs);
            const bool slMarkersFresh = isTimestampFreshUs(hasPresentingFrameId_, lastPresentStartUs_, presentNowUs);
            const uint32_t effectiveFrameId = hasPresentingFrameId_ ? presentingFrameId_ : frameId;
            CameraConstants cam {};
            bool exact = false;
            if (slCamFresh && slMarkersFresh && cameraTracker_.findCamera(effectiveFrameId, cam, &exact) && exact)
            {
                uint64_t simUs = 0;
                uint64_t anchorUs = cam.timestampUs;
                bool foundSimUs = false;
                if (activeInputPhase == InputAnchorPhase::SimEnd)
                {
                    foundSimUs = cameraTracker_.findSimulationEnd(cam.frameId, simUs);
                }
                else if (activeInputPhase == InputAnchorPhase::PrevSimStart && cam.frameId > 0u)
                {
                    foundSimUs = cameraTracker_.findSimulationStart(cam.frameId - 1u, simUs);
                }
                else if (activeInputPhase == InputAnchorPhase::PrevMidSimStart)
                {
                    uint64_t us1 = 0;
                    uint64_t us2 = 0;
                    if (cam.frameId >= 2u && cameraTracker_.findSimulationStart(cam.frameId - 1u, us1) &&
                        cameraTracker_.findSimulationStart(cam.frameId - 2u, us2) && us1 >= us2)
                    {
                        simUs = us2 + (us1 - us2) / 2ull;
                        foundSimUs = true;
                    }
                    else if (cam.frameId > 0u)
                    {
                        foundSimUs = cameraTracker_.findSimulationStart(cam.frameId - 1u, simUs);
                    }
                }
                else if (activeInputPhase == InputAnchorPhase::Prev2SimStart)
                {
                    foundSimUs = (cam.frameId >= 2u && cameraTracker_.findSimulationStart(cam.frameId - 2u, simUs)) ||
                                 (cam.frameId > 0u && cameraTracker_.findSimulationStart(cam.frameId - 1u, simUs));
                }
                if (!foundSimUs)
                    foundSimUs = cameraTracker_.findSimulationStart(cam.frameId, simUs);
                if (foundSimUs)
                    anchorUs = simUs;
                const uint64_t nowUs = RawMouseInput::nowUs();
                if (shouldUpdateDisabledNativeLatency(exact, slCamFresh, slMarkersFresh, nowUs, anchorUs))
                {
                    const float ageMs = static_cast<float>(nowUs - anchorUs) / 1000.0f;
                    presentStatus_.lastAnchorAgeMs = ageMs;
                    const float sampleMs = std::clamp(ageMs + gpuQueueEmaMs_, 0.0f, 200.0f);
                    nativeLatencyEmaMs_ =
                        (nativeLatencyEmaMs_ <= 0.0f) ? sampleMs : (nativeLatencyEmaMs_ * 0.88f + sampleMs * 0.12f);
                    presentStatus_.nativeTurnLatencyMs = nativeLatencyEmaMs_;
                    presentStatus_.turnLatencyMs = nativeLatencyEmaMs_;
                }
            }
            temporalHud_.reset();
            virtualPitchEstimator_.reset();
            lastVirtualPitchFrameId_ = 0;
            hasLastVirtualPitchFrameId_ = false;
            dlssgQueue_.reset();
            fgWarpGate_.reset();
            reversalScaleEma_ = 1.0f;
            drawAheadReachEmaSec_ = 0.0f;
            smoothedOrbitPivot_ = OrbitPivotParams {};
            lastLoggedFgWarpScale_ = -1.0f;
            presentStatus_.fgWarpScale = 1.0f;
            presentStatus_.fgEffectiveMultiplier = 1.0f;
            setTaggedResource(taggedDepth_, nullptr);
            setTaggedResource(taggedHudless_, nullptr);
            setTaggedResource(taggedUiAlpha_, nullptr);
            hasTaggedDepthFrameId_ = false;
            taggedDepthPending_ = false;
            taggedDepthPersistent_ = false;
            taggedDepthLiveUsable_ = false;
            taggedDepthUs_ = 0;
            taggedDepthState_ = kUnknownResourceState;
            hasTaggedHudlessFrameId_ = false;
            taggedHudlessPending_ = false;
            taggedHudlessPersistent_ = false;
            taggedHudlessState_ = kUnknownResourceState;
            hasTaggedUiAlphaFrameId_ = false;
            taggedUiAlphaState_ = kUnknownResourceState;
            taggedUiAlphaPremul_ = false;
            pauseDrawAhead();
            recordWarpSkip(presentStatus_, WarpPauseReason::Disabled, WarpSkipBucket::Disabled);
            status_ = presentStatus_;
            return false;
        }

        if (shouldResetLatencyEmas(hasPrevEnabledState_, prevEnabledState_, true, 0u, 0u))
            resetLatencyEmas();
        hasPrevEnabledState_ = true;
        prevEnabledState_ = true;

        if (!queue || !backbuffer)
        {
            pauseDrawAhead();
            reversalScaleEma_ = 1.0f;
            recordWarpSkip(presentStatus_, WarpPauseReason::NoCameraConstants, WarpSkipBucket::Other);
            status_ = presentStatus_;
            return false;
        }

        const bool streamlineCamFresh = isTimestampFreshUs(hasSeenStreamlineCam_, lastStreamlineCamUs_, presentNowUs);
        const bool streamlineMarkersFresh =
            isTimestampFreshUs(hasPresentingFrameId_, lastPresentStartUs_, presentNowUs);
        streamlineDepthFresh = isTimestampFreshUs(hasSeenStreamlineDepth_, lastStreamlineDepthUs_, presentNowUs);
        const bool streamlineLiveDepthReady =
            !hostFgActive && taggedDepth_ != nullptr && taggedDepthLiveUsable_ &&
            (taggedDepthPersistent_ || isTimestampFreshUs(hasTaggedDepthFrameId_, taggedDepthUs_, presentNowUs));
        const bool upscalerDepthFresh =
            isTimestampFreshUs(lastUpscalerDepthSlot_ >= 0, lastUpscalerDepthUs_, presentNowUs);
        const bool universalCamFresh = hasFreshUpscalerFrame(upscalerFrameRing_, presentNowUs);
        presentStatus_.hasPresentMarkers = streamlineMarkersFresh;

        useUniversalPath =
            (presentConfig_.cameraSource == CameraSourceMode::Universal) ||
            (presentConfig_.cameraSource == CameraSourceMode::Auto &&
             !shouldPreferStreamlineAuto(streamlineCamFresh, streamlineMarkersFresh,
                                         streamlineDepthFresh || streamlineLiveDepthReady || upscalerDepthFresh,
                                         universalCamFresh));
        presentStatus_.usingUniversalCamera = useUniversalPath;
        presentStatus_.hasCamera = useUniversalPath ? universalCamFresh : streamlineCamFresh;
        presentStatus_.hasDepth = useUniversalPath
                                      ? upscalerDepthFresh
                                      : (streamlineDepthFresh || streamlineLiveDepthReady || upscalerDepthFresh);

        const uint32_t effectiveFrameId = hasPresentingFrameId_ ? presentingFrameId_ : frameId;

        int upscalerFrameSlot = -1;
        bool upscalerExactMatch = false;
        bool upscalerAlreadyPresented = false;
        DlssgPresentMatch dlssgMatch {};
        if (hasExplicitFgMeta(meta))
        {
            const ExplicitFgParams explicitFg =
                resolveExplicitFgParams(meta, hostFgActive, FgCadenceTracker::kMaxMultiplier);
            hasExplicitFgSource = true;
            fgSourceMode = explicitFg.fgSourceMode;
            fgQueueDepth = 0u;
            explicitPrevFrameId = meta.prevFrameId;
            explicitCurFrameId = meta.curFrameId;
            fgPhase.multiplier = explicitFg.multiplier;
            fgPhase.subIndex = explicitFg.subIndex;
            fgPhase.phaseT = explicitFg.phaseT;
            fgPhase.isGenerated = explicitFg.isGenerated;
            fgPhase.isSteady = true;
            fgPhase.overflow = false;
            presentStatus_.detectedFgMultiplier = fgPhase.multiplier;
            presentStatus_.fgEffectiveMultiplier = static_cast<float>(fgPhase.multiplier);
            presentStatus_.fgSourceMode = fgSourceMode;
            presentStatus_.fgIsGenerated = fgPhase.isGenerated;
            presentStatus_.fgPhaseT = fgPhase.phaseT;
            presentStatus_.lastEarlierMs = 0.0f;
            if (explicitCurFrameId != 0u)
            {
                if (explicitCurFrameId != lastExplicitCurFrameId_)
                {
                    if (lastExplicitCurFrameId_ != 0u && lastExplicitCurFrameUs_ != 0ull &&
                        presentNowUs > lastExplicitCurFrameUs_)
                    {
                        const uint64_t rawDtUs = presentNowUs - lastExplicitCurFrameUs_;
                        if (rawDtUs >= 2000ull && rawDtUs <= 250000ull)
                        {
                            const float sampleMs = static_cast<float>(rawDtUs) / 1000.0f;
                            explicitBaseFrameMs_ = (explicitBaseFrameMs_ > 0.0f)
                                                       ? (explicitBaseFrameMs_ * 0.75f + sampleMs * 0.25f)
                                                       : sampleMs;
                        }
                    }
                    lastExplicitCurFrameId_ = explicitCurFrameId;
                    lastExplicitCurFrameUs_ = presentNowUs;
                }
                if (explicitBaseFrameMs_ > 0.0f)
                    presentStatus_.fgBaseMs = explicitBaseFrameMs_;
            }
        }
        else if (meta.swapChainBackBufferIndex != UINT32_MAX && dlssgQueue_.queueDepth() > 0u &&
                 dlssgQueue_.onPresent(meta.swapChainBackBufferIndex, static_cast<int64_t>(presentNowUs), dlssgMatch,
                                       500000))
        {
            hasExplicitFgSource = true;
            fgSourceMode = kFgSourceModeDlssgQueue;
            fgQueueDepth = dlssgMatch.queueDepth;
            explicitPrevFrameId = dlssgMatch.prevFrameId;
            explicitCurFrameId = dlssgMatch.curFrameId;
            fgPhase.multiplier = dlssgMatch.multiplier;
            fgPhase.subIndex = dlssgMatch.subIndex;
            fgPhase.phaseT = dlssgMatch.phaseT;
            fgPhase.isGenerated = dlssgMatch.isGenerated;
            fgPhase.isSteady = true;
            fgPhase.overflow = false;
            presentStatus_.detectedFgMultiplier = fgPhase.multiplier;
            presentStatus_.fgEffectiveMultiplier = static_cast<float>(fgPhase.multiplier);
            presentStatus_.fgSourceMode = fgSourceMode;
            presentStatus_.fgIsGenerated = fgPhase.isGenerated;
            presentStatus_.fgPhaseT = fgPhase.phaseT;
            presentStatus_.lastEarlierMs = 0.0f;
            if (explicitCurFrameId != 0u)
            {
                if (explicitCurFrameId != lastExplicitCurFrameId_)
                {
                    if (lastExplicitCurFrameId_ != 0u && lastExplicitCurFrameUs_ != 0ull &&
                        presentNowUs > lastExplicitCurFrameUs_)
                    {
                        const uint64_t rawDtUs = presentNowUs - lastExplicitCurFrameUs_;
                        if (rawDtUs >= 2000ull && rawDtUs <= 250000ull)
                        {
                            const float sampleMs = static_cast<float>(rawDtUs) / 1000.0f;
                            explicitBaseFrameMs_ = (explicitBaseFrameMs_ > 0.0f)
                                                       ? (explicitBaseFrameMs_ * 0.75f + sampleMs * 0.25f)
                                                       : sampleMs;
                        }
                    }
                    lastExplicitCurFrameId_ = explicitCurFrameId;
                    lastExplicitCurFrameUs_ = presentNowUs;
                }
                if (explicitBaseFrameMs_ > 0.0f)
                    presentStatus_.fgBaseMs = explicitBaseFrameMs_;
            }
        }

        if (useUniversalPath)
        {
            upscalerFrameSlot = selectUpscalerFrameSlot(upscalerFrameRing_, lastUpscalerFrameSlot_, frameId,
                                                        presentNowUs, upscalerExactMatch, upscalerAlreadyPresented);
            (void) upscalerExactMatch;
            if (upscalerFrameSlot < 0)
            {
                pauseDrawAhead();
                reversalScaleEma_ = 1.0f;
                recordWarpSkip(presentStatus_, WarpPauseReason::NoCameraConstants, WarpSkipBucket::Camera);
                status_ = presentStatus_;
                return false;
            }

            upscalerFrameSnap = upscalerFrameRing_[upscalerFrameSlot];
            renderedCam = upscalerFrameSnap.cam;
            const bool effectiveUpscalerDepthInv =
                d3d12::resolveDepthInverted(upscalerFrameSnap.rawDepthInverted, presentConfig_.depthInvertedOverride);
            const float desiredFovRad = (presentConfig_.manualFovDeg >= 20.0f && presentConfig_.manualFovDeg <= 140.0f)
                                            ? math::degToRad(presentConfig_.manualFovDeg)
                                            : renderedCam.fovYRad;
            if (std::fabs(desiredFovRad - renderedCam.fovYRad) > 1e-3f ||
                effectiveUpscalerDepthInv != renderedCam.depthInverted)
            {
                renderedCam = math::buildViewSpaceCamera(renderedCam.frameId, desiredFovRad, renderedCam.aspectRatio,
                                                         renderedCam.nearPlane, renderedCam.farPlane,
                                                         effectiveUpscalerDepthInv, renderedCam.timestampUs);
            }
        }
        else if (hasExplicitFgSource && explicitCurFrameId != 0u)
        {
            bool exactCamMatch = false;
            if (!cameraTracker_.findCamera(explicitCurFrameId, renderedCam, &exactCamMatch) || !exactCamMatch)
            {
                pauseDrawAhead();
                reversalScaleEma_ = 1.0f;
                recordWarpSkip(presentStatus_, WarpPauseReason::NoCameraConstants, WarpSkipBucket::Camera);
                status_ = presentStatus_;
                return false;
            }
        }
        else
        {
            if (!streamlineMarkersFresh)
            {
                presentStatus_.hasDepth = streamlineDepthFresh || streamlineLiveDepthReady || upscalerDepthFresh;
                pauseDrawAhead();
                reversalScaleEma_ = 1.0f;
                recordWarpSkip(presentStatus_, WarpPauseReason::NoPresentMarkers, WarpSkipBucket::NoMarker);
                status_ = presentStatus_;
                return false;
            }

            bool exactCamMatch = false;
            if (!cameraTracker_.findCamera(presentingFrameId_, renderedCam, &exactCamMatch) || !exactCamMatch)
            {
                pauseDrawAhead();
                reversalScaleEma_ = 1.0f;
                recordWarpSkip(presentStatus_, WarpPauseReason::NoCameraConstants, WarpSkipBucket::Camera);
                status_ = presentStatus_;
                return false;
            }
        }

        if (!hasExplicitFgSource)
        {
            lastExplicitCurFrameId_ = 0u;
            lastExplicitCurFrameUs_ = 0ull;
            explicitBaseFrameMs_ = 0.0f;
            const uint32_t cadenceFrameId = (!useUniversalPath) ? presentingFrameId_ : renderedCam.frameId;
            fgPhase =
                fgCadence_.observePresent(cadenceFrameId, presentNowUs, presentConfig_.fgTimingMode, hostFgActive);
            presentStatus_.detectedFgMultiplier = fgPhase.multiplier;
            presentStatus_.fgEffectiveMultiplier = fgCadence_.effectiveMultiplier();
            presentStatus_.fgSourceMode = fgSourceMode;
            presentStatus_.fgIsGenerated = fgPhase.isGenerated;
            presentStatus_.fgPhaseT = fgPhase.phaseT;
            presentStatus_.fgBaseMs = static_cast<float>(fgCadence_.baseFrameIntervalUs()) / 1000.0f;
            presentStatus_.fgSpanMs = static_cast<float>(fgCadence_.cycleSpanUs()) / 1000.0f;
            presentStatus_.lastEarlierMs = static_cast<float>(fgPhase.targetEarlierUs) / 1000.0f;
        }

        if (fgPhase.overflow)
        {
            clearStillFade();
            pauseDrawAhead();
            reversalScaleEma_ = 1.0f;
            recordWarpSkip(presentStatus_, WarpPauseReason::NoCameraConstants, WarpSkipBucket::Overflow);
            status_ = presentStatus_;
            return false;
        }

        const uint32_t curFgMultForState = (fgPhase.multiplier > 0u) ? fgPhase.multiplier : (hostFgActive ? 2u : 1u);
        if (shouldResetLatencyEmas(true, true, true, lastActiveFgMultiplier_, curFgMultForState))
            resetLatencyEmas();
        lastActiveFgMultiplier_ = curFgMultForState;
        if (shouldResetInputAnchorPhaseOnFgChange(lastPhaseFgMultiplier_, curFgMultForState, fgPhase.isSteady))
        {
            cameraTracker_.switchInputAnchorPhaseMultiplier(curFgMultForState);
            loggedInputPhaseLock_ = false;
            lastPhaseObservedFrameId_ = 0;
            hasLastPhaseObservedFrameId_ = false;
            lastPhaseFgMultiplier_ = curFgMultForState;
        }
        else if (lastPhaseFgMultiplier_ == 0u || fgPhase.isSteady)
        {
            lastPhaseFgMultiplier_ = curFgMultForState;
        }

        if (useUniversalPath)
        {
            if (shouldSkipUniversalFgPresent(hostFgActive, fgPhase.multiplier, fgPhase.isGenerated, fgPhase.isSteady,
                                             fgPhase.overflow, upscalerAlreadyPresented))
            {
                pauseDrawAhead();
                reversalScaleEma_ = 1.0f;
                recordWarpSkip(presentStatus_, WarpPauseReason::NoCameraConstants, WarpSkipBucket::Camera);
                status_ = presentStatus_;
                return false;
            }
            upscalerFrameRing_[upscalerFrameSlot].presented = true;
        }

        // Apply continuous spaced-present marker jitter offset (-1 / 0 / +1) in Streamline mode.
        targetFrameId = useUniversalPath
                            ? renderedCam.frameId
                            : (hasExplicitFgSource && explicitCurFrameId != 0u ? explicitCurFrameId : effectiveFrameId);
        if (!useUniversalPath && !hasExplicitFgSource && fgPhase.frameOffset != 0)
        {
            const ShiftedTargetResult shifted = resolveShiftedTargetFrameId(effectiveFrameId, fgPhase.frameOffset);
            if (shifted.shouldSkip)
            {
                pauseDrawAhead();
                reversalScaleEma_ = 1.0f;
                recordWarpSkip(presentStatus_, WarpPauseReason::NoCameraConstants, WarpSkipBucket::Camera);
                status_ = presentStatus_;
                return false;
            }

            CameraConstants shiftedCam {};
            bool shiftedExact = false;
            if (!cameraTracker_.findCamera(shifted.targetFrameId, shiftedCam, &shiftedExact) || !shiftedExact)
            {
                pauseDrawAhead();
                reversalScaleEma_ = 1.0f;
                recordWarpSkip(presentStatus_, WarpPauseReason::NoCameraConstants, WarpSkipBucket::Camera);
                status_ = presentStatus_;
                return false;
            }

            renderedCam = shiftedCam;
            targetFrameId = shifted.targetFrameId;
        }

        // Pick a frame-matched depth snapshot. Fallback slots must be within 1 frame and <= 100 ms.
        const auto isDepthSlotUsable = [this](int slotIdx, bool fromUpscaler) -> bool
        {
            if (slotIdx < 0 || slotIdx >= static_cast<int>(kSnapshotSlots))
                return false;
            const DepthSnapshot& d = depthSnapshotAt(slotIdx, fromUpscaler);
            return d.valid && d.tex && (!d.needsExtract || (depthExtractPso_ && depthExtractRootSig_ && auxHeap_));
        };

        const auto selectExactDepth = [&](uint32_t slotIdx, bool fromUpscaler) -> bool
        {
            if (!isDepthSlotUsable(static_cast<int>(slotIdx), fromUpscaler))
                return false;
            const DepthSnapshot& d = depthSnapshotAt(static_cast<int>(slotIdx), fromUpscaler);
            if (!isSnapshotExactFresh(d.valid, d.frameId, targetFrameId, d.timestampUs, presentNowUs))
                return false;
            depthSlot = static_cast<int>(slotIdx);
            depthFromUpscaler = fromUpscaler;
            return true;
        };

        const auto selectFallbackDepth = [&](int slotIdx, bool fromUpscaler) -> bool
        {
            if (!isDepthSlotUsable(slotIdx, fromUpscaler))
                return false;
            const DepthSnapshot& d = depthSnapshotAt(slotIdx, fromUpscaler);
            if (!isSnapshotFallbackFresh(d.valid, d.frameId, targetFrameId, d.timestampUs, presentNowUs))
                return false;
            depthSlot = slotIdx;
            depthFromUpscaler = fromUpscaler;
            return true;
        };

        snapSlot = targetFrameId % kSnapshotSlots;
        if (useUniversalPath)
        {
            if (upscalerDepthFresh)
            {
                if (!selectExactDepth(snapSlot, true))
                    selectFallbackDepth(lastUpscalerDepthSlot_, true);
            }
        }
        else
        {
            bool foundDepth = false;
            if (streamlineDepthFresh)
            {
                foundDepth = selectExactDepth(snapSlot, false);
                if (!foundDepth)
                    foundDepth = selectFallbackDepth(lastDepthSlot_, false);
            }
            if (!foundDepth && upscalerDepthFresh)
            {
                foundDepth = selectExactDepth(snapSlot, true);
                if (!foundDepth)
                    selectFallbackDepth(lastUpscalerDepthSlot_, true);
            }
        }

        if (useUniversalPath)
        {
            if (mvRing_[snapSlot].tex &&
                isSnapshotExactFresh(mvRing_[snapSlot].valid, mvRing_[snapSlot].frameId, targetFrameId,
                                     mvRing_[snapSlot].timestampUs, presentNowUs))
            {
                mvSlot = static_cast<int>(snapSlot);
            }
            else if (lastUpscalerMvSlot_ >= 0 && lastUpscalerMvSlot_ < static_cast<int>(kSnapshotSlots) &&
                     mvRing_[lastUpscalerMvSlot_].tex &&
                     isSnapshotFallbackFresh(mvRing_[lastUpscalerMvSlot_].valid, mvRing_[lastUpscalerMvSlot_].frameId,
                                             targetFrameId, mvRing_[lastUpscalerMvSlot_].timestampUs, presentNowUs))
            {
                mvSlot = lastUpscalerMvSlot_;
            }
            presentStatus_.hasMotionVectors = (mvSlot >= 0);
        }
        else
        {
            if (mvRing_[snapSlot].valid && mvRing_[snapSlot].tex && mvRing_[snapSlot].frameId == targetFrameId)
                mvSlot = static_cast<int>(snapSlot);
            else if (lastUpscalerMvSlot_ >= 0 && lastUpscalerMvSlot_ < static_cast<int>(kSnapshotSlots) &&
                     mvRing_[lastUpscalerMvSlot_].valid && mvRing_[lastUpscalerMvSlot_].tex &&
                     mvRing_[lastUpscalerMvSlot_].frameId == targetFrameId)
                mvSlot = lastUpscalerMvSlot_;
            presentStatus_.hasMotionVectors = (mvSlot >= 0);
        }

        if (depthSlot >= 0)
        {
            const DepthSnapshot& d = depthSnapshotAt(depthSlot, depthFromUpscaler);
            depthTex = d.tex;
            depthSrvFmt = d.format;
            depthTexW = d.width;
            depthTexH = d.height;
            depthW = d.depthW;
            depthH = d.depthH;
            depthMatchesFrame = (d.frameId == targetFrameId);
            presentStatus_.usingDepthSnapshot = true;
        }
        else if (isLiveDepthEligible(useUniversalPath, fgPhase.multiplier, hostFgActive, taggedDepth_ != nullptr,
                                     taggedDepthPersistent_, hasTaggedDepthFrameId_, taggedDepthFrameId_, targetFrameId,
                                     taggedDepthLifecycle_, d3d12::kResourceLifecycleValidUntilPresent,
                                     d3d12::isSafeLiveCopyState(taggedDepthState_),
                                     d3d12::isUsableLiveDepthResource(taggedDepth_)))
        {
            const D3D12_RESOURCE_DESC liveDesc = taggedDepth_->GetDesc();
            const uint32_t liveW = static_cast<uint32_t>(liveDesc.Width);
            const uint32_t liveH = liveDesc.Height;
            liveDepthRef = taggedDepth_;
            liveDepthRef->AddRef();
            depthTex = liveDepthRef;
            depthSrvFmt = static_cast<uint32_t>(d3d12::toLiveDepthSrvFormat(liveDesc.Format));
            depthTexW = liveW;
            depthTexH = liveH;
            depthW = (taggedDepthW_ > 0u && taggedDepthW_ <= liveW) ? taggedDepthW_ : liveW;
            depthH = (taggedDepthH_ > 0u && taggedDepthH_ <= liveH) ? taggedDepthH_ : liveH;
            depthMatchesFrame = true;
            liveDepthOrigState = taggedDepthState_;
            usingLiveDepth = true;
        }

        if (shouldExpireTaggedHudless(taggedHudlessPersistent_, hasTaggedHudlessFrameId_, taggedHudlessFrameId_,
                                      targetFrameId))
        {
            setTaggedResource(taggedHudless_, nullptr);
            hasTaggedHudlessFrameId_ = false;
            taggedHudlessPending_ = false;
        }

        if (fgPhase.isGenerated)
        {
            bool gotPair = false;
            if (explicitPrevFrameId != 0u && explicitCurFrameId != 0u)
            {
                bool prevExact = false;
                bool curExact = false;
                gotPair = cameraTracker_.findCamera(explicitPrevFrameId, reprojPrevCam, &prevExact) &&
                          cameraTracker_.findCamera(explicitCurFrameId, reprojCurCam, &curExact) && prevExact &&
                          curExact;
            }
            if (!gotPair)
                gotPair = cameraTracker_.findCameraPair(targetFrameId, reprojPrevCam, reprojCurCam);
            if (gotPair)
            {
                hasReprojCamPair = true;
                if (depthSlot >= 0 && reprojPrevCam.frameId != 0u)
                {
                    // Bind prevDepth strictly to the matched camera pair's prevFrameId (never an evicted token).
                    const uint32_t prevSlotIdx = reprojPrevCam.frameId % kSnapshotSlots;
                    const DepthSnapshot& pd = depthSnapshotAt(static_cast<int>(prevSlotIdx), depthFromUpscaler);
                    if (pd.valid && pd.tex && pd.frameId == reprojPrevCam.frameId && (!pd.needsExtract || pd.extracted))
                    {
                        prevDepthSlot = static_cast<int>(prevSlotIdx);
                        prevDepthTex = pd.tex;
                        prevDepthSrvFmt = pd.format;
                        prevDepthSubW = (pd.depthW > 0u && pd.depthW <= pd.width) ? pd.depthW : pd.width;
                        prevDepthSubH = (pd.depthH > 0u && pd.depthH <= pd.height) ? pd.depthH : pd.height;
                        prevDepthReady = true;
                    }
                }
            }
        }

        if (!meta.forceDisableUiHud && uiColorAlphaRing_[snapSlot].valid && uiColorAlphaRing_[snapSlot].tex &&
            uiColorAlphaRing_[snapSlot].frameId == targetFrameId)
        {
            const UiColorAlphaSnapshot& ua = uiColorAlphaRing_[snapSlot];
            nativeUiAlphaValid = true;
            nativeUiAlphaPremul = ua.premultiplied;
            nativeUiAlphaTex = ua.tex;
            nativeUiAlphaW = ua.width;
            nativeUiAlphaH = ua.height;
            nativeUiAlphaFmt = ua.format;
        }

        if (presentConfig_.useHudless && !meta.forceDisableUiHud && !hostFgActive && fgPhase.multiplier == 1u &&
            fgPhase.isSteady && !fgPhase.isGenerated && taggedHudless_)
        {
            liveHudlessMatches =
                taggedHudlessPersistent_ || (hasTaggedHudlessFrameId_ && taggedHudlessFrameId_ == targetFrameId);
            if (liveHudlessMatches)
            {
                liveHudlessRef = taggedHudless_;
                liveHudlessRef->AddRef();
                liveHudlessState = taggedHudlessState_;
                liveHudlessLifecycle = taggedHudlessLifecycle_;
            }
        }

        // Reserve snapshot slots before unlocking stateMutex_ so concurrent game command-list hooks
        // cannot overwrite them while onBeforePresent records and submits outside stateMutex_.
        const uint64_t reservedFence = fenceValue_.load(std::memory_order_relaxed) + 1ull;
        if (depthSlot >= 0)
            depthSnapshotAt(depthSlot, depthFromUpscaler).inFlightFenceValue = reservedFence;
        if (prevDepthSlot >= 0 && prevDepthSlot != depthSlot)
            depthSnapshotAt(prevDepthSlot, depthFromUpscaler).inFlightFenceValue = reservedFence;
        if (mvSlot >= 0)
            mvRing_[mvSlot].inFlightFenceValue = reservedFence;
        if (nativeUiAlphaValid)
        {
            reservedUiAlphaSlot = static_cast<int>(snapSlot);
            uiColorAlphaRing_[snapSlot].inFlightFenceValue = reservedFence;
        }
        if (presentConfig_.useHudless && !meta.forceDisableUiHud && !hostFgActive && fgPhase.multiplier == 1u &&
            fgPhase.isSteady && !fgPhase.isGenerated)
        {
            reservedHudlessSlot = static_cast<int>(snapSlot);
            hudlessRing_[snapSlot].inFlightFenceValue = reservedFence;
        }
    }
    (void) streamlineDepthFresh;

    presentStatus_.hasDepth = (depthTex != nullptr);
    TraceRecorder* activeTrace = traceRecorder_.load(std::memory_order_acquire);
    const bool traceEnabled = (activeTrace != nullptr && activeTrace->isEnabled());
    const D3D12_RESOURCE_DESC traceBbDesc = traceEnabled ? backbuffer->GetDesc() : D3D12_RESOURCE_DESC {};
    struct PresentTraceGuard
    {
        TraceRecorder* tr = nullptr;
        uint64_t presentNowUs = 0;
        uint32_t frameId = 0;
        uint32_t width = 0;
        uint32_t height = 0;
        bool hostFgActive = false;
        bool hasDepth = false;
        bool hasFgMeta = false;
        float fgPhaseT = 1.0f;
        bool fgIsGenerated = false;
        uint32_t fgSourceMode = 0u;
        uint32_t fgQueueDepth = 0u;
        bool hasUiAlpha = false;
        bool committed = false;
        ~PresentTraceGuard()
        {
            if (tr && !committed)
            {
                if (hasFgMeta)
                {
                    tr->recordPresentEx(presentNowUs, frameId, width, height, hostFgActive, hasDepth, fgPhaseT,
                                        fgIsGenerated, fgSourceMode, fgQueueDepth, hasUiAlpha);
                }
                else
                {
                    tr->recordPresent(presentNowUs, frameId, width, height, hostFgActive, hasDepth);
                }
            }
        }
    };
    const bool traceHasFgMeta = hasExplicitFgSource || (fgPhase.multiplier > 1u) || hostFgActive || nativeUiAlphaValid;
    PresentTraceGuard presentTraceGuard {
        traceEnabled ? activeTrace : nullptr,
        presentNowUs,
        targetFrameId,
        traceEnabled ? static_cast<uint32_t>(traceBbDesc.Width) : 0u,
        traceEnabled ? traceBbDesc.Height : 0u,
        hostFgActive,
        depthTex != nullptr,
        traceHasFgMeta,
        fgPhase.phaseT,
        fgPhase.isGenerated,
        fgSourceMode,
        fgQueueDepth,
        nativeUiAlphaValid,
        false,
    };
#ifdef _WIN32
    cameraTracker_.setPauseOnVisibleCursor(presentConfig_.pauseOnVisibleCursor);
    if (presentConfig_.pauseOnVisibleCursor)
    {
        CURSORINFO ci {};
        ci.cbSize = sizeof(ci);
        cameraTracker_.setExternalCursorVisible(GetCursorInfo(&ci) != FALSE && (ci.flags & CURSOR_SHOWING) != 0);
    }
    else
    {
        cameraTracker_.setExternalCursorVisible(false);
    }
#endif
    if (!depthTex)
        return skipAndPause(WarpPauseReason::NoDepthBuffer, WarpSkipBucket::NoDepth);

    const bool fgActive = (fgPhase.multiplier > 1u) || hostFgActive;
    if (fgActive && !liveMouse)
    {
        FgWarpGateInput gateIn {};
        gateIn.fgActive = true;
        gateIn.autoSensitivity = presentConfig_.autoSensitivity;
        gateIn.liveMouse = false;
        gateIn.fgMultiplier = (fgPhase.multiplier > 1u) ? fgPhase.multiplier : 2u;
        fgWarpGate_.evaluate(gateIn);
        presentStatus_.fgWarpScale = 0.0f;
        return skipAndPause(WarpPauseReason::NoLiveMouse, WarpSkipBucket::NoLiveMouse);
    }

    const CameraConstants anchorCam = renderedCam;
    CameraConstants sourceCam = renderedCam;
    if (fgPhase.isGenerated)
    {
        if (!hasReprojCamPair)
            return skipAndPause(WarpPauseReason::NoCameraConstants, WarpSkipBucket::Camera);

        const float fwdDot =
            math::vec3Dot(math::vec3Normalize(reprojPrevCam.fwd), math::vec3Normalize(reprojCurCam.fwd));
        if (fwdDot <= 0.8f)
            return skipAndPause(WarpPauseReason::NoCameraConstants, WarpSkipBucket::Camera);

        sourceCam = interpolateCamera(reprojPrevCam, reprojCurCam, fgPhase.phaseT);
    }

    // Determine anchor mouse totals and floored target mouse totals.
    uint64_t anchorMouseUs = anchorCam.timestampUs;
    int64_t anchorMouseX = 0;
    int64_t anchorMouseY = 0;
    uint64_t anchorMouseSeq = 0;
    uint64_t anchorTravelX = 0;
    uint64_t anchorTravelY = 0;
    int64_t anchorLeadX = 0;
    int64_t anchorLeadY = 0;
    bool haveAnchorMouse = false;
    const auto findStreamlineAnchor = [&](uint32_t fid, uint64_t& outUs, int64_t& outMx, int64_t& outMy, bool& outHasM,
                                          uint64_t& outSeq, uint64_t& outTrvX, uint64_t& outTrvY, int64_t& outLeadX,
                                          int64_t& outLeadY) -> bool
    {
        const auto lookupStartAt = [&](uint32_t lookupFid, uint64_t& us, int64_t& mx, int64_t& my, bool& hasM,
                                       uint64_t& seq, uint64_t& trvX, uint64_t& trvY, int64_t& leadX,
                                       int64_t& leadY) -> bool
        {
            if (!cameraTracker_.findSimulationStart(lookupFid, us, &mx, &my, &hasM, &seq, &trvX, &trvY))
                return false;
            leadX = 0;
            leadY = 0;
            if (hasM)
            {
                std::scoped_lock simLock(simLeadMutex_);
                const SimLeadEntry& le = simLeadRing_[lookupFid % CameraTracker::kSimStartRingSize];
                if (le.valid && le.frameId == lookupFid)
                {
                    leadX = le.leadX;
                    leadY = le.leadY;
                }
            }
            return true;
        };

        const auto lookupStart = [&](uint32_t lookupFid) -> bool
        {
            return lookupStartAt(lookupFid, outUs, outMx, outMy, outHasM, outSeq, outTrvX, outTrvY, outLeadX, outLeadY);
        };

        const auto lookupEnd = [&](uint32_t lookupFid) -> bool
        {
            if (!cameraTracker_.findSimulationEnd(lookupFid, outUs, &outMx, &outMy, &outHasM, &outSeq, &outTrvX,
                                                  &outTrvY))
                return false;
            outLeadX = 0;
            outLeadY = 0;
            if (outHasM)
            {
                std::scoped_lock simLock(simLeadMutex_);
                const SimLeadEntry& le = simEndLeadRing_[lookupFid % CameraTracker::kSimStartRingSize];
                if (le.valid && le.frameId == lookupFid)
                {
                    outLeadX = le.leadX;
                    outLeadY = le.leadY;
                }
            }
            return true;
        };

        if (activeInputPhase == InputAnchorPhase::SimEnd)
            return lookupEnd(fid) || lookupStart(fid);
        if (activeInputPhase == InputAnchorPhase::PrevSimStart)
            return (fid > 0u && lookupStart(fid - 1u)) || lookupStart(fid);
        if (activeInputPhase == InputAnchorPhase::PrevMidSimStart)
        {
            uint64_t us1 = 0;
            uint64_t us2 = 0;
            int64_t mx1 = 0;
            int64_t my1 = 0;
            int64_t mx2 = 0;
            int64_t my2 = 0;
            bool hasM1 = false;
            bool hasM2 = false;
            uint64_t seq1 = 0;
            uint64_t seq2 = 0;
            uint64_t trvX1 = 0;
            uint64_t trvY1 = 0;
            uint64_t trvX2 = 0;
            uint64_t trvY2 = 0;
            int64_t leadX1 = 0;
            int64_t leadY1 = 0;
            int64_t leadX2 = 0;
            int64_t leadY2 = 0;
            if (fid >= 2u && lookupStartAt(fid - 1u, us1, mx1, my1, hasM1, seq1, trvX1, trvY1, leadX1, leadY1) &&
                lookupStartAt(fid - 2u, us2, mx2, my2, hasM2, seq2, trvX2, trvY2, leadX2, leadY2) && hasM1 && hasM2 &&
                us1 >= us2 && seq1 >= seq2)
            {
                outUs = us2 + (us1 - us2) / 2ull;
                int64_t rawMx = 0;
                int64_t rawMy = 0;
                rawInput_.ring().totalsAndTravelAt(outUs, seq2, rawMx, rawMy, outTrvX, outTrvY);
                outLeadX = (leadX1 + leadX2) / 2;
                outLeadY = (leadY1 + leadY2) / 2;
                outMx = rawMx + outLeadX;
                outMy = rawMy + outLeadY;
                outSeq = seq2;
                outHasM = true;
                return true;
            }
            return (fid > 0u && lookupStart(fid - 1u)) || lookupStart(fid);
        }
        if (activeInputPhase == InputAnchorPhase::Prev2SimStart)
            return (fid >= 2u && lookupStart(fid - 2u)) || (fid > 0u && lookupStart(fid - 1u)) || lookupStart(fid);
        return lookupStart(fid);
    };

    if (useUniversalPath)
    {
        if (upscalerFrameSnap.hasAnchor)
        {
            anchorMouseUs = upscalerFrameSnap.anchorUs;
            anchorMouseX = upscalerFrameSnap.anchorMouseX;
            anchorMouseY = upscalerFrameSnap.anchorMouseY;
            anchorMouseSeq = upscalerFrameSnap.anchorMouseSeq;
            anchorTravelX = upscalerFrameSnap.anchorTravelX;
            anchorTravelY = upscalerFrameSnap.anchorTravelY;
            anchorLeadX = upscalerFrameSnap.anchorLeadX;
            anchorLeadY = upscalerFrameSnap.anchorLeadY;
            haveAnchorMouse = true;
        }
    }
    else
    {
        uint64_t simUs = 0;
        int64_t simMx = 0;
        int64_t simMy = 0;
        uint64_t simSeq = 0;
        uint64_t simTrvX = 0;
        uint64_t simTrvY = 0;
        int64_t simLeadX = 0;
        int64_t simLeadY = 0;
        bool simHasM = false;
        if (findStreamlineAnchor(anchorCam.frameId, simUs, simMx, simMy, simHasM, simSeq, simTrvX, simTrvY, simLeadX,
                                 simLeadY))
        {
            anchorMouseUs = simUs;
            if (simHasM)
            {
                anchorMouseX = simMx;
                anchorMouseY = simMy;
                anchorMouseSeq = simSeq;
                anchorTravelX = simTrvX;
                anchorTravelY = simTrvY;
                anchorLeadX = simLeadX;
                anchorLeadY = simLeadY;
                haveAnchorMouse = true;
            }
        }
    }

    uint64_t floorSeq = anchorMouseSeq;
    uint64_t floorUs = anchorMouseUs;
    if (haveAnchorMouse)
    {
        const uint64_t maxAnchorAgeUs =
            fgActive ? (150000ull +
                        25000ull * static_cast<uint64_t>((fgPhase.multiplier > 2u) ? (fgPhase.multiplier - 2u) : 0u))
                     : 150000ull;
        if (presentNowUs > anchorMouseUs && (presentNowUs - anchorMouseUs) > maxAnchorAgeUs)
            return skipAndPause(WarpPauseReason::NoCameraConstants, WarpSkipBucket::Camera);

        if (!useUniversalPath && fgPhase.isGenerated && targetFrameId > 0)
        {
            uint64_t prevSimUs = 0;
            int64_t prevMx = 0;
            int64_t prevMy = 0;
            uint64_t prevSeq = 0;
            uint64_t prevTrvX = 0;
            uint64_t prevTrvY = 0;
            int64_t prevLeadX = 0;
            int64_t prevLeadY = 0;
            bool prevHasM = false;
            const uint32_t prevAnchorFrameId = (explicitPrevFrameId != 0u) ? explicitPrevFrameId : (targetFrameId - 1u);
            if (findStreamlineAnchor(prevAnchorFrameId, prevSimUs, prevMx, prevMy, prevHasM, prevSeq, prevTrvX,
                                     prevTrvY, prevLeadX, prevLeadY) &&
                prevHasM && prevSeq <= anchorMouseSeq && prevSimUs <= anchorMouseUs)
            {
                floorSeq = prevSeq;
                floorUs = prevSimUs + ((anchorMouseUs - prevSimUs) * static_cast<uint64_t>(fgPhase.subIndex + 1u)) /
                                          static_cast<uint64_t>(fgPhase.multiplier);
            }
        }
    }

    presentStatus_.lastAnchorAgeMs =
        (presentNowUs > anchorMouseUs) ? static_cast<float>(presentNowUs - anchorMouseUs) / 1000.0f : 0.0f;

    const uint64_t inputDelayUs = static_cast<uint64_t>(std::clamp(presentConfig_.inputDelayMs, 0.0f, 30.0f) * 1000.0f);
    const auto computeAnchorDelta =
        [&](uint64_t nowUs, int32_t& outDx, int32_t& outDy, uint64_t* outEndUs, float* outReversalScale)
    {
        const uint64_t totalBackUs = fgPhase.targetEarlierUs + inputDelayUs;
        uint64_t endUs = (nowUs > totalBackUs) ? (nowUs - totalBackUs) : nowUs;
        int64_t targetX = 0;
        int64_t targetY = 0;
        float rawRevScale = 1.0f;
        if (haveAnchorMouse)
        {
            if (endUs < floorUs)
                endUs = floorUs;
            uint64_t targetTravelX = 0;
            uint64_t targetTravelY = 0;
            rawInput_.ring().totalsAndTravelAt(endUs, floorSeq, targetX, targetY, targetTravelX, targetTravelY);
            outDx = static_cast<int32_t>(targetX - anchorMouseX);
            outDy = static_cast<int32_t>(targetY - anchorMouseY);
            rawRevScale =
                computePhysicalReversalScale(targetX, targetY, targetTravelX, targetTravelY, anchorMouseX - anchorLeadX,
                                             anchorMouseY - anchorLeadY, anchorTravelX, anchorTravelY);
        }
        else
        {
            const uint64_t startUs =
                CameraTracker::clampMouseWindowStartUs(anchorMouseUs, endUs, presentConfig_.maxMouseWindowMs);
            int64_t fallbackAnchorX = 0;
            int64_t fallbackAnchorY = 0;
            rawInput_.ring().totalsAt(startUs, 0, fallbackAnchorX, fallbackAnchorY);
            rawInput_.ring().totalsAt(endUs, 0, targetX, targetY);
            outDx = static_cast<int32_t>(targetX - fallbackAnchorX);
            outDy = static_cast<int32_t>(targetY - fallbackAnchorY);
        }
        const float revScale = smoothReversalScale(reversalScaleEma_, rawRevScale);
        if (outEndUs)
            *outEndUs = endUs;
        if (outReversalScale)
            *outReversalScale = revScale;
    };

    int32_t anchorDx = 0;
    int32_t anchorDy = 0;
    uint64_t finalEndUs = presentNowUs;
    float reversalScale = 1.0f;
    computeAnchorDelta(presentNowUs, anchorDx, anchorDy, &finalEndUs, &reversalScale);

    float fgAnchorYawDeg = 0.0f;
    float fgAnchorPitchDeg = 0.0f;
    const auto buildEffectiveConfig = [&](uint32_t padPxForCap, uint32_t widthForCap, bool mirrorPadActive,
                                          float fgScale) -> WarpConfig
    {
        WarpConfig eff = buildEffectiveWarpConfig(presentConfig_, sourceCam, fgActive, fgScale, padPxForCap,
                                                  widthForCap, mirrorPadActive);
        if (fgActive)
        {
            eff.maxAngleDeg = computeUnifiedFgMaxAngleDeg(eff.maxAngleDeg, fgPhase.phaseT, fgAnchorYawDeg,
                                                          fgAnchorPitchDeg, fgPhase.isGenerated);
        }
        return eff;
    };

    float fgWarpScale = 1.0f;
    if (fgActive)
    {
        WarpConfig probeCfg = presentConfig_;
        probeCfg.maxAngleDeg = 45.0f;
        CameraConstants probeTarget {};
        float probeYawDeg = 0.0f;
        float probePitchDeg = 0.0f;
        WarpPauseReason probePause = WarpPauseReason::None;
        const bool probeOk = cameraTracker_.computeTargetCamera(anchorCam, anchorDx, anchorDy, probeCfg, probeTarget,
                                                                probeYawDeg, probePitchDeg, probePause, 1.0f);
        if (probeOk)
        {
            fgAnchorYawDeg = probeYawDeg;
            fgAnchorPitchDeg = probePitchDeg;
        }
        if (!probeOk && probePause == WarpPauseReason::CameraStillDuringMouse)
        {
            temporalHud_.reset();
            if (useUniversalPath && mvSlot >= 0)
                submitMvProbeOnly(queue, depthSlot, depthFromUpscaler, mvSlot);
            return skipAndPause(WarpPauseReason::CameraStillDuringMouse, WarpSkipBucket::Still);
        }

        const WarpConfig preFgCapCfg = buildEffectiveConfig(0u, 0u, false, 1.0f);
        const float requestedAngleDeg = probeOk ? (std::max) (std::fabs(probeYawDeg), std::fabs(probePitchDeg)) : 0.0f;
        const float fgEdgeCapDeg = CameraTracker::effectiveMaxAngleDeg(sourceCam, preFgCapCfg, reversalScale);
        const bool yawTrustedForFov = cameraTracker_.isYawTrustedForFov(sourceCam.fovYRad);
        const bool pitchTrustedForFov = cameraTracker_.isPitchTrustedForFov(sourceCam.fovYRad);
        const bool usableCalib =
            !presentConfig_.autoSensitivity || (cameraTracker_.hasUsableYawCalibration(sourceCam.fovYRad) &&
                                                cameraTracker_.hasUsablePitchCalibration(sourceCam.fovYRad));

        FgWarpGateInput gateIn {};
        gateIn.fgActive = true;
        gateIn.autoSensitivity = presentConfig_.autoSensitivity;
        gateIn.yawTrusted = yawTrustedForFov && usableCalib;
        gateIn.pitchTrusted = pitchTrustedForFov && usableCalib;
        gateIn.liveMouse = liveMouse;
        gateIn.fgMultiplier = (fgPhase.multiplier > 1u) ? fgPhase.multiplier : 2u;
        gateIn.requestedAngleDeg = requestedAngleDeg;
        gateIn.maxAngleDeg = fgEdgeCapDeg;
        gateIn.anchorAgeMs = presentStatus_.lastAnchorAgeMs;

        const FgWarpGateResult gateRes = fgWarpGate_.evaluate(gateIn);
        fgWarpScale = gateRes.warpScale;
        presentStatus_.fgWarpScale = fgWarpScale;
        logFgWarpScaleIfChanged(presentNowUs, gateRes.warpScale, gateRes.trustScale, gateRes.capScale, gateRes.ageScale,
                                fgCadence_.effectiveMultiplier());

        if (gateRes.shouldSkip || !usableCalib || !probeOk)
        {
            const WarpPauseReason reason =
                (gateRes.pauseReason != WarpPauseReason::None)
                    ? gateRes.pauseReason
                    : ((!usableCalib || probePause == WarpPauseReason::CalibratingSensitivity)
                           ? WarpPauseReason::CalibratingSensitivity
                           : (probeOk ? WarpPauseReason::None : probePause));
            return skipAndPause(reason, bucketForPauseReason(reason));
        }
    }
    else
    {
        FgWarpGateInput gateIn {};
        gateIn.fgActive = false;
        gateIn.autoSensitivity = presentConfig_.autoSensitivity;
        gateIn.yawTrusted = cameraTracker_.isYawTrustedForFov(sourceCam.fovYRad);
        gateIn.pitchTrusted = cameraTracker_.isPitchTrustedForFov(sourceCam.fovYRad);
        gateIn.liveMouse = liveMouse;
        gateIn.fgMultiplier = 1u;
        fgWarpGate_.evaluate(gateIn);
        presentStatus_.fgWarpScale = 1.0f;
        lastLoggedFgWarpScale_ = -1.0f;
    }

    const D3D12_RESOURCE_DESC bbDesc = backbuffer->GetDesc();
    const uint32_t width = static_cast<uint32_t>(bbDesc.Width);
    const uint32_t height = static_cast<uint32_t>(bbDesc.Height);
    const DXGI_FORMAT bbComparableFmt = d3d12::makeReadableColorFormat(bbDesc.Format);
    if (width == 0 || height == 0)
        return skipAndPause(WarpPauseReason::None, WarpSkipBucket::Other);

    const uint32_t presentSlotIdx = static_cast<uint32_t>(curPresent % kPresentSlots);
    FrameSlot& slot = slots_[presentSlotIdx];
    if (!fence_)
        return skipAndPause(WarpPauseReason::NgxUnavailable, WarpSkipBucket::Other);

    // Wait only on this ring slot's fence (N-4) in steady state, keeping CPU-GPU pipelining intact.
    // All single-buffered GPU textures on the same queue are FIFO-ordered by D3D12 barriers.
    const uint64_t slotFence = slot.fenceValue;
    bool waitedOnSlot = false;
    if (slotFence > 0ull)
    {
        const UINT64 completed = fence_->GetCompletedValue();
        if (d3d12::isDeviceRemovedFence(completed))
        {
            markDeviceLost("D3D12 device removed (fence sentinel)");
            return skipAndPause(WarpPauseReason::NgxUnavailable, WarpSkipBucket::Other);
        }
        waitedOnSlot = (completed < slotFence);
    }
    if (waitedOnSlot && !waitForGpuFence(slotFence, 100u))
    {
        if (deviceLost_.load(std::memory_order_acquire))
            return skipAndPause(WarpPauseReason::NgxUnavailable, WarpSkipBucket::Other);
        logMessage(LogLevel::Warn, "GPU slot fence wait timed out; skipping frame to avoid overwriting in-flight work");
        return skipAndPause(WarpPauseReason::None, WarpSkipBucket::Fence);
    }
    completePendingLatencySample(waitedOnSlot);
    resetLateLatchState(slot.latchState);
    processCompletedMvProbes();
    flushRetiredResources(false);
    if (deviceLost_.load(std::memory_order_acquire))
        return skipAndPause(WarpPauseReason::NgxUnavailable, WarpSkipBucket::Other);

    // Resolve mirror-pad geometry and validate target camera + Latewarp matrix BEFORE opening cmdList_
    // so paused/invalid frames execute zero wasted pre-warp GPU passes.
    const uint32_t padPx = std::min<uint32_t>((presentConfig_.mirrorEdgePadPx + 7u) & ~7u, 128u);
    if (padPx == 0u)
        retireMirrorPadTextures();

    const bool debugZoomOutActive = (presentConfig_.debugZoomOut > 0.01f);
    const bool canMirrorPad = !debugZoomOutActive && padPx > 0u && mirrorPadRgbaPso_ && mirrorPadRgbaRootSig_ &&
                              mirrorPadRPso_ && mirrorPadRRootSig_ && auxHeap_ && depthTex != nullptr &&
                              depthTexW > 0u && depthTexH > 0u &&
                              (depthSrvFmt == static_cast<uint32_t>(DXGI_FORMAT_R32_FLOAT) ||
                               depthSrvFmt == static_cast<uint32_t>(DXGI_FORMAT_R16_UNORM));
    const uint32_t depthSubW = (depthW > 0u && depthW <= depthTexW) ? depthW : depthTexW;
    const uint32_t depthSubH = (depthH > 0u && depthH <= depthTexH) ? depthH : depthTexH;
    const math::MirrorPadLayout tentativePadLayout =
        canMirrorPad ? math::computeMirrorPadLayout(width, height, padPx, depthSubW, depthSubH)
                     : math::MirrorPadLayout {};
    const bool expectMirrorPad = canMirrorPad && tentativePadLayout.paddedW > 0u;

    const WarpConfig preRecordCfg = buildEffectiveConfig(padPx, width, expectMirrorPad, fgWarpScale);
    computeAnchorDelta(RawMouseInput::nowUs(), anchorDx, anchorDy, &finalEndUs, &reversalScale);

    CameraConstants targetCam {};
    float yawDeltaDeg = 0.0f;
    float pitchDeltaDeg = 0.0f;
    WarpPauseReason pauseReason = WarpPauseReason::None;
    bool stillFadeActive = false;
    if (!cameraTracker_.computeTargetCameraFromAnchor(sourceCam, anchorCam, anchorDx, anchorDy, preRecordCfg, targetCam,
                                                      yawDeltaDeg, pitchDeltaDeg, pauseReason, reversalScale))
    {
        if (pauseReason == WarpPauseReason::CameraStillDuringMouse)
        {
            float fadeYawDeg = 0.0f;
            float fadePitchDeg = 0.0f;
            if (stepStillFadeOut(fgActive, lastWarpedYawDeg_, lastWarpedPitchDeg_, stillFadeFrames_, fadeYawDeg,
                                 fadePitchDeg))
            {
                Vec3 worldUpHint {};
                const bool hasWorldUpHint = cameraTracker_.getWorldUpHint(worldUpHint);
                targetCam = sourceCam;
                math::rotateCameraBasis(sourceCam.right, sourceCam.up, sourceCam.fwd, math::degToRad(fadeYawDeg),
                                        math::degToRad(fadePitchDeg), targetCam.right, targetCam.up, targetCam.fwd,
                                        hasWorldUpHint ? &worldUpHint : nullptr);
                yawDeltaDeg = fadeYawDeg;
                pitchDeltaDeg = fadePitchDeg;
                stillFadeActive = true;
            }
            else
            {
                temporalHud_.reset();
                if (useUniversalPath && mvSlot >= 0)
                    submitMvProbeOnly(queue, depthSlot, depthFromUpscaler, mvSlot);
                return skipAndPause(pauseReason, bucketForPauseReason(pauseReason));
            }
        }
        else
        {
            if (pauseReason == WarpPauseReason::CursorVisible)
            {
                temporalHud_.reset();
                if (useUniversalPath && mvSlot >= 0)
                    submitMvProbeOnly(queue, depthSlot, depthFromUpscaler, mvSlot);
            }
            return skipAndPause(pauseReason, bucketForPauseReason(pauseReason));
        }
    }
    else
    {
        stillFadeFrames_ = 0u;
    }

    const Vec3 zeroPos { 0.0f, 0.0f, 0.0f };
    const bool sourceRhView = math::isRightHandedViewToClip(sourceCam.viewToClip);
    const Mat4 centeredRenderedW2V =
        math::buildWorldToView(zeroPos, sourceCam.right, sourceCam.up, sourceCam.fwd, sourceRhView);

    const OrbitPivotParams rawPivot =
        resolveOrbitPivot(presentConfig_, useUniversalPath, cameraTracker_.pivotSampleCount(),
                          cameraTracker_.estimatedPivotDistance(), cameraTracker_.estimatedPivotLateralOffset());
    const OrbitPivotParams nextOrbitPivot = smoothOrbitPivot(smoothedOrbitPivot_, rawPivot, fgActive);
    const Vec3 initialOrbitEyeOffset =
        math::computeOrbitEyeOffset(sourceCam.fwd, targetCam.fwd, nextOrbitPivot.orbitMeters, sourceCam.right,
                                    targetCam.right, nextOrbitPivot.lateralMeters);
    Mat4 centeredTargetW2V = math::buildWorldToView(initialOrbitEyeOffset, targetCam.right, targetCam.up, targetCam.fwd,
                                                    math::isRightHandedViewToClip(targetCam.viewToClip));
    float transLeadOffset[3] {};
    float transLeadMeters = 0.0f;
    const bool hasTransLead =
        (presentConfig_.translationLeadScale > 0.0f && !useUniversalPath &&
         cameraTracker_.computeTranslationLeadOffset((std::max) (0.0f, presentStatus_.lastAnchorAgeMs * 0.001f),
                                                     presentConfig_, transLeadOffset));
    if (hasTransLead)
    {
        math::applyTranslationLeadToWorldToView(centeredTargetW2V, transLeadOffset);
        transLeadMeters = std::sqrt(transLeadOffset[0] * transLeadOffset[0] + transLeadOffset[1] * transLeadOffset[1] +
                                    transLeadOffset[2] * transLeadOffset[2]);
    }
    Mat4 targetProj =
        math::applyProjectionZoom(targetCam.viewToClip, presentConfig_.overscanZoomIn, presentConfig_.debugZoomOut);
    Mat4 renderedProjForWarp = sourceCam.viewToClip;
    Mat4 targetProjForWarp = targetProj;
    if (expectMirrorPad)
    {
        renderedProjForWarp.m[0] *= tentativePadLayout.invScaleX;
        renderedProjForWarp.m[5] *= tentativePadLayout.invScaleY;
        renderedProjForWarp.m[8] *= tentativePadLayout.invScaleX;
        renderedProjForWarp.m[9] *= tentativePadLayout.invScaleY;
        targetProjForWarp.m[0] *= tentativePadLayout.invScaleX;
        targetProjForWarp.m[5] *= tentativePadLayout.invScaleY;
        targetProjForWarp.m[8] *= tentativePadLayout.invScaleX;
        targetProjForWarp.m[9] *= tentativePadLayout.invScaleY;
    }

    float matrixPayload[32] {};
    if (!math::buildLatewarpMatrixBuffer(matrixPayload, centeredTargetW2V, targetProjForWarp, centeredRenderedW2V,
                                         renderedProjForWarp))
    {
        return skipAndPause(WarpPauseReason::InvalidMatrix, WarpSkipBucket::Other);
    }

    if (!ensureTextures(width, height, static_cast<uint32_t>(bbDesc.Format)))
        return skipAndPause(WarpPauseReason::None, WarpSkipBucket::Other);

    if (FAILED(slot.alloc->Reset()) || FAILED(cmdList_->Reset(slot.alloc, nullptr)))
        return skipAndPause(WarpPauseReason::None, WarpSkipBucket::Other);

    UINT64 timestampFreqHz = 0ull;
    const bool canQueryTimestamps = timestampQueryHeap_ && timestampReadback_ && timestampMap_ &&
                                    SUCCEEDED(queue->GetTimestampFrequency(&timestampFreqHz)) &&
                                    timestampFreqHz != 0ull && timestampFreqHz != UINT64_MAX;
    if (canQueryTimestamps)
        gpuTimestampFreq_ = timestampFreqHz;
    UINT64 gpuCalTick = 0ull;
    UINT64 cpuCalTick = 0ull;
    UINT64 cpuFreqHz = 0ull;
    bool hasClockCal = false;
    if (canQueryTimestamps)
    {
        static const uint64_t sQpcFreqHz = []() -> uint64_t
        {
            LARGE_INTEGER f {};
            return (QueryPerformanceFrequency(&f) && f.QuadPart > 0) ? static_cast<uint64_t>(f.QuadPart) : 0ull;
        }();
        cpuFreqHz = sQpcFreqHz;
        if (cpuFreqHz > 0ull && SUCCEEDED(queue->GetClockCalibration(&gpuCalTick, &cpuCalTick)))
        {
            hasClockCal = true;
        }
        else if (!loggedClockCalFail_.exchange(true, std::memory_order_relaxed))
        {
            logMessage(LogLevel::Warn,
                       "GetClockCalibration unavailable; falling back to relative GPU timestamp duration");
        }
    }
    const uint32_t tsBase = slot.timestampBaseIndex;

    const bool calibReadyForLatch =
        !presentConfig_.autoSensitivity || (cameraTracker_.isYawTrustedForFov(sourceCam.fovYRad) &&
                                            cameraTracker_.isPitchTrustedForFov(sourceCam.fovYRad));
    const bool twoStageAvailable = cmdListWarp_ && slot.allocWarp && preWarpDoneFence_ && cpuLatchReadyFence_ &&
                                   preWarpDoneEvent_ &&
                                   !latewarp_.willRecreateFor(expectMirrorPad ? tentativePadLayout.paddedW : width,
                                                              expectMirrorPad ? tentativePadLayout.paddedH : height,
                                                              static_cast<uint32_t>(bbComparableFmt)) &&
                                   latewarp_.consecutiveEvalFailures() < 2u;

    LateLatchMode activeLatchMode = LateLatchMode::Off;
    if (!stillFadeActive && presentConfig_.lateLatchMode != LateLatchMode::Off && calibReadyForLatch)
    {
        if (!twoStageAvailable)
        {
            if (cmdListWarp_ == nullptr || preWarpDoneFence_ == nullptr || cpuLatchReadyFence_ == nullptr ||
                preWarpDoneEvent_ == nullptr)
            {
                if (!loggedLateLatchDegrade_.exchange(true, std::memory_order_relaxed))
                    logMessage(LogLevel::Warn,
                               "two-stage late-latch objects unavailable; degrading to LateLatchMode::Off");
            }
        }
        else if (presentConfig_.lateLatchMode == LateLatchMode::QueueWait)
        {
            if (ensureLateLatchWorker())
                activeLatchMode = LateLatchMode::QueueWait;
            else if (!loggedLateLatchDegrade_.exchange(true, std::memory_order_relaxed))
                logMessage(LogLevel::Warn, "failed to start LateLatchThread; degrading to LateLatchMode::Off");
        }
        else if (presentConfig_.lateLatchMode == LateLatchMode::BoundedPresentWait)
        {
            // Ensure no prior QueueWait job owns preWarpDoneEvent_.
            if (latchWorkerActive_.load(std::memory_order_acquire))
            {
                std::unique_lock lk(latchQueueMutex_);
                latchQueueCv_.wait(lk, [this]() { return latchQueue_.empty() && !latchJobInFlight_; });
            }
            activeLatchMode = LateLatchMode::BoundedPresentWait;
        }
    }

    bool wroteStartTimestamp = false;
    if (canQueryTimestamps && activeLatchMode == LateLatchMode::Off)
    {
        cmdList_->EndQuery(timestampQueryHeap_, D3D12_QUERY_TYPE_TIMESTAMP, tsBase);
        wroteStartTimestamp = true;
    }

    if (auxHeap_)
    {
        ID3D12DescriptorHeap* heaps[] = { auxHeap_ };
        cmdList_->SetDescriptorHeaps(1, heaps);
    }

    bool nextUiMaskInSrvState = uiMaskInSrvState_;

    // Opt-in direct swapchain backbuffer SRV fast path (requires DXGI_USAGE_SHADER_INPUT from host).
    // Skips full-screen backbuffer -> colourCopy_ copy when HUD, border-history, mirror-pad, and host-FG are inactive.
    const bool steady1xPre = !hostFgActive && !fgPhase.isGenerated && fgPhase.multiplier == 1u && fgPhase.isSteady;
    const bool mayNeedColourCopy =
        presentConfig_.autoStaticHud || (!meta.forceDisableUiHud && presentConfig_.useHudless) ||
        (!meta.forceDisableUiHud && nativeUiAlphaValid) || expectMirrorPad || hostFgActive ||
        (!debugZoomOutActive && presentConfig_.edgeBlur && presentConfig_.edgeBlurStrength > 0.01f &&
         activeLatchMode != LateLatchMode::QueueWait && temporalBorderPso_ && temporalBorderRootSig_ && auxHeap_ &&
         slot.temporalBorderCbBuf && slot.temporalBorderCbMap && steady1xPre);
    const bool useDirectBackbufferSrv = backbufferHasSrvUsage_.load(std::memory_order_acquire) && !mayNeedColourCopy &&
                                        (bbDesc.Flags & D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE) == 0u &&
                                        d3d12::makeReadableColorFormat(bbDesc.Format) != DXGI_FORMAT_UNKNOWN;

    ID3D12Resource* colourForWarp = useDirectBackbufferSrv ? backbuffer : colourCopy_;
    if (useDirectBackbufferSrv)
    {
        d3d12::pushTransition(cmdList_, backbuffer, D3D12_RESOURCE_STATE_PRESENT,
                              D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    }
    else
    {
        // Copy rendered backbuffer into colourCopy_ for Latewarp SRV input.
        d3d12::pushTransition(cmdList_, backbuffer, D3D12_RESOURCE_STATE_PRESENT, D3D12_RESOURCE_STATE_COPY_SOURCE);
        cmdList_->CopyResource(colourCopy_, backbuffer);
        d3d12::pushTransition(cmdList_, colourCopy_, D3D12_RESOURCE_STATE_COPY_DEST,
                              D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    }

    // Transition live depth to NON_PIXEL_SHADER_RESOURCE once before aux passes and Latewarp so
    // gun mask, 3P character mask, mirror pad, and Latewarp all read it safely.
    const bool transitionLiveDepth = usingLiveDepth && d3d12::isKnownResourceState(liveDepthOrigState) &&
                                     (liveDepthOrigState & D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE) == 0u;
    const D3D12_RESOURCE_STATES depthOrigState = static_cast<D3D12_RESOURCE_STATES>(liveDepthOrigState);
    if (transitionLiveDepth)
        d3d12::pushTransition(cmdList_, depthTex, depthOrigState, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

    // Extract plane 0 (depth) and build quarter-res min/max pyramid (+ optional fused gun mask).
    const bool depthInverted =
        d3d12::resolveDepthInverted(sourceCam.depthInverted, presentConfig_.depthInvertedOverride);

    // HUD separation: prefer Streamline native UIColorAlpha when available, else linear HUD matting / hud_diff_cs.
    int usedHudlessSlot = -1;
    bool useNativeUiAlpha = false;
    bool useNativePremulUi = false;
    ID3D12Resource* nativeUiBindTex = nullptr;
    ID3D12Resource* nativeUiBackbuffer = nullptr;
    if (!meta.forceDisableUiHud && !expectMirrorPad && nativeUiAlphaValid && nativeUiAlphaTex &&
        nativeUiAlphaW == width && nativeUiAlphaH == height &&
        areHudlessFormatsCompatible(static_cast<uint32_t>(bbDesc.Format), nativeUiAlphaFmt))
    {
        if (nativeUiAlphaPremul)
        {
            useNativeUiAlpha = true;
            useNativePremulUi = true;
            nativeUiBindTex = nativeUiAlphaTex;
            usedNativeUiAlphaSlot = static_cast<int>(snapSlot);
            if (!hostFgActive && fgPhase.multiplier == 1u && hudlessRing_[snapSlot].valid &&
                hudlessRing_[snapSlot].frameId == targetFrameId && hudlessRing_[snapSlot].tex &&
                hudlessRing_[snapSlot].width == width && hudlessRing_[snapSlot].height == height &&
                areHudlessFormatsCompatible(static_cast<uint32_t>(bbDesc.Format), hudlessRing_[snapSlot].format))
            {
                colourForWarp = hudlessRing_[snapSlot].tex;
                nativeUiBackbuffer = colourCopy_;
                usedHudlessSlot = static_cast<int>(snapSlot);
            }
        }
        else if (!hostFgActive && fgPhase.multiplier == 1u && hudlessRing_[snapSlot].valid &&
                 hudlessRing_[snapSlot].frameId == targetFrameId && hudlessRing_[snapSlot].tex &&
                 hudlessRing_[snapSlot].width == width && hudlessRing_[snapSlot].height == height &&
                 areHudlessFormatsCompatible(static_cast<uint32_t>(bbDesc.Format), hudlessRing_[snapSlot].format))
        {
            useNativeUiAlpha = true;
            useNativePremulUi = false;
            nativeUiBindTex = nativeUiAlphaTex;
            nativeUiBackbuffer = colourCopy_;
            colourForWarp = hudlessRing_[snapSlot].tex;
            usedHudlessSlot = static_cast<int>(snapSlot);
            usedNativeUiAlphaSlot = static_cast<int>(snapSlot);
        }
    }

    const bool useHudPairThisFrame =
        (!meta.forceDisableUiHud && !useNativeUiAlpha)
            ? dispatchHudCoverPass(presentSlotIdx, width, height, static_cast<uint32_t>(bbDesc.Format),
                                   static_cast<uint32_t>(bbComparableFmt), colorSpace, targetFrameId, snapSlot,
                                   hostFgActive, fgPhase, colourForWarp, nextUiMaskInSrvState, usedHudlessSlot,
                                   liveHudlessRef, liveHudlessState, liveHudlessMatches, liveHudlessLifecycle)
            : false;
    presentTraceGuard.hasUiAlpha = useNativeUiAlpha || useHudPairThisFrame;
    if (useNativeUiAlpha || useHudPairThisFrame)
        presentTraceGuard.hasFgMeta = true;

    const bool steady1xForMask = !hostFgActive && !fgPhase.isGenerated && fgPhase.multiplier == 1u && fgPhase.isSteady;
    const bool willRunAutoStaticHud = presentConfig_.autoStaticHud && !useHudPairThisFrame && !useNativeUiAlpha &&
                                      steady1xForMask && temporalHudUpdatePso_ && temporalHudUpdateRootSig_ &&
                                      temporalHudMaskPso_ && temporalHudMaskRootSig_ && auxHeap_ &&
                                      slot.temporalMatrixBuf && slot.temporalMatrixMap;
    const bool wantFusedGunMask = !willRunAutoStaticHud && !hostFgActive && !fgPhase.isGenerated &&
                                  fgPhase.multiplier == 1u && depthMatchesFrame &&
                                  presentConfig_.gunMaskDistanceMeters > 0.01f &&
                                  (depthSrvFmt == static_cast<uint32_t>(DXGI_FORMAT_R32_FLOAT) ||
                                   depthSrvFmt == static_cast<uint32_t>(DXGI_FORMAT_R16_UNORM));

    bool didDepthExtract = false;
    bool depthPyramidReady = false;
    bool fusedGunMaskReady = false;
    const bool isPackedDepthExtract = (depthSlot >= 0 && depthSnapshotAt(depthSlot, depthFromUpscaler).needsExtract &&
                                       !depthSnapshotAt(depthSlot, depthFromUpscaler).extracted);
    if (isPackedDepthExtract)
    {
        const DepthSnapshot& d = depthSnapshotAt(depthSlot, depthFromUpscaler);
        if (dispatchDepthPrepPass(presentSlotIdx, d.rawTex, d.rawSrvFormat, d.width, d.height, d.depthW, d.depthH, true,
                                  d.tex, sourceCam, depthInverted, wantFusedGunMask, depthPyramidReady,
                                  fusedGunMaskReady))
        {
            didDepthExtract = true;
        }
        else
        {
            didDepthExtract = dispatchDepthExtractPass(presentSlotIdx, depthSlot, depthFromUpscaler);
        }
    }
    else if (presentConfig_.thirdPersonCharMask && charMaskQresPso_ && charMaskQresRootSig_ && !hostFgActive &&
             !fgPhase.isGenerated && fgPhase.multiplier == 1u && depthMatchesFrame && depthTex && depthTexW > 0u &&
             depthTexH > 0u &&
             (depthSrvFmt == static_cast<uint32_t>(DXGI_FORMAT_R32_FLOAT) ||
              depthSrvFmt == static_cast<uint32_t>(DXGI_FORMAT_R16_UNORM)))
    {
        dispatchDepthPrepPass(presentSlotIdx, depthTex, depthSrvFmt, depthTexW, depthTexH, depthSubW, depthSubH, false,
                              nullptr, sourceCam, depthInverted, wantFusedGunMask, depthPyramidReady,
                              fusedGunMaskReady);
    }

    // Reproject generated FG frame depth into the interpolated sourceCam(phaseT) frustum (HasMv = 0.0f).
    ID3D12Resource* depthTexForWarp = depthTex;
    uint32_t depthSrvFmtForWarp = depthSrvFmt;
    if (fgPhase.isGenerated && hasReprojCamPair && !usingLiveDepth && depthMatchesFrame && depthTex != nullptr &&
        depthSubW > 0u && depthSubH > 0u)
    {
        if (dispatchDepthReprojectPass(presentSlotIdx, sourceCam, reprojCurCam,
                                       prevDepthReady ? &reprojPrevCam : nullptr, fgPhase.phaseT, depthTex, depthSrvFmt,
                                       depthSubW, depthSubH, prevDepthReady ? prevDepthTex : nullptr, prevDepthSrvFmt,
                                       prevDepthSubW, prevDepthSubH, depthInverted))
        {
            depthTexForWarp = reprojectedDepthTex_;
            depthSrvFmtForWarp = static_cast<uint32_t>(DXGI_FORMAT_R32_FLOAT);
        }
    }

    // NoWarpMask: temporal static-HUD lock (unioned with optional gun mask), fused gun mask, or standalone gun mask.
    ID3D12Resource* noWarpMaskForEval = nullptr;
    uint32_t maskW = 0;
    uint32_t maskH = 0;
    bool updatePrevBackbuffer = false;
    uint32_t nextTemporalPing = temporalHudPing_;
    dispatchNoWarpMaskPass(presentSlotIdx, width, height, static_cast<uint32_t>(bbDesc.Format),
                           static_cast<uint32_t>(bbComparableFmt), colorSpace, targetFrameId, depthTex, depthSrvFmt,
                           depthTexW, depthTexH, depthW, depthH, depthMatchesFrame, depthInverted, useUniversalPath,
                           hostFgActive, useHudPairThisFrame, fgPhase, sourceCam, fusedGunMaskReady, noWarpMaskForEval,
                           maskW, maskH, updatePrevBackbuffer, nextTemporalPing);

    // Third-person character protection mask (quarter-res pyramid when available, else fallback shader).
    int usedCharMvSlot = -1;
    dispatchCharacterMaskPass(presentSlotIdx, targetFrameId, depthTex, depthSrvFmt, depthTexW, depthTexH, depthW,
                              depthH, depthMatchesFrame, depthPyramidReady, mvSlot, useUniversalPath, hostFgActive,
                              fgPhase, sourceCam, noWarpMaskForEval, maskW, maskH, usedCharMvSlot);

    // 16x12 depth-edge-filtered 6-DOF MV camera probe (falls back to 8x8 rotation-only probe).
    const bool submitMvProbe =
        dispatchMvProbePass(presentSlotIdx, depthSlot, depthFromUpscaler, mvSlot, useUniversalPath);

    const bool useMirrorPad =
        expectMirrorPad &&
        ensureMirrorPadTextures(width, height, padPx, static_cast<uint32_t>(bbDesc.Format), depthSubW, depthSubH,
                                useHudPairThisFrame, noWarpMaskForEval != nullptr);
    const math::MirrorPadLayout padLayout = useMirrorPad ? tentativePadLayout : math::MirrorPadLayout {};

    // Final fresh mouse refresh right before Latewarp; if mirror-pad fell back or mouse updated,
    // recompute cleanly, falling back to the pre-validated matrix if refresh cannot produce one.
    const WarpConfig postEffectiveCfg = buildEffectiveConfig(padPx, width, useMirrorPad, fgWarpScale);
    if (!stillFadeActive)
    {
        int32_t freshDx = anchorDx;
        int32_t freshDy = anchorDy;
        uint64_t freshEndUs = finalEndUs;
        float freshRevScale = reversalScale;
        computeAnchorDelta(RawMouseInput::nowUs(), freshDx, freshDy, &freshEndUs, &freshRevScale);

        CameraConstants freshTargetCam {};
        float freshYawDeg = yawDeltaDeg;
        float freshPitchDeg = pitchDeltaDeg;
        WarpPauseReason freshPause = WarpPauseReason::None;
        const bool refreshedOk = cameraTracker_.computeTargetCameraFromAnchor(
            sourceCam, anchorCam, freshDx, freshDy, postEffectiveCfg, freshTargetCam, freshYawDeg, freshPitchDeg,
            freshPause, freshRevScale);
        if (refreshedOk)
        {
            const Vec3 freshOrbitOffset =
                math::computeOrbitEyeOffset(sourceCam.fwd, freshTargetCam.fwd, nextOrbitPivot.orbitMeters,
                                            sourceCam.right, freshTargetCam.right, nextOrbitPivot.lateralMeters);
            Mat4 freshW2V =
                math::buildWorldToView(freshOrbitOffset, freshTargetCam.right, freshTargetCam.up, freshTargetCam.fwd,
                                       math::isRightHandedViewToClip(freshTargetCam.viewToClip));
            if (hasTransLead)
                math::applyTranslationLeadToWorldToView(freshW2V, transLeadOffset);
            Mat4 freshRenderedProj = sourceCam.viewToClip;
            Mat4 freshTargetProj = math::applyProjectionZoom(freshTargetCam.viewToClip, presentConfig_.overscanZoomIn,
                                                             presentConfig_.debugZoomOut);
            if (useMirrorPad)
            {
                freshRenderedProj.m[0] *= padLayout.invScaleX;
                freshRenderedProj.m[5] *= padLayout.invScaleY;
                freshRenderedProj.m[8] *= padLayout.invScaleX;
                freshRenderedProj.m[9] *= padLayout.invScaleY;
                freshTargetProj.m[0] *= padLayout.invScaleX;
                freshTargetProj.m[5] *= padLayout.invScaleY;
                freshTargetProj.m[8] *= padLayout.invScaleX;
                freshTargetProj.m[9] *= padLayout.invScaleY;
            }
            float freshPayload[32] {};
            if (math::buildLatewarpMatrixBuffer(freshPayload, freshW2V, freshTargetProj, centeredRenderedW2V,
                                                freshRenderedProj))
            {
                anchorDx = freshDx;
                anchorDy = freshDy;
                finalEndUs = freshEndUs;
                reversalScale = freshRevScale;
                targetCam = freshTargetCam;
                yawDeltaDeg = freshYawDeg;
                pitchDeltaDeg = freshPitchDeg;
                centeredTargetW2V = freshW2V;
                renderedProjForWarp = freshRenderedProj;
                targetProjForWarp = freshTargetProj;
                std::memcpy(matrixPayload, freshPayload, sizeof(matrixPayload));
            }
        }
        else if (expectMirrorPad && !useMirrorPad)
        {
            // Recompute unpadded projection matrices if mirror-pad texture allocation failed.
            renderedProjForWarp = sourceCam.viewToClip;
            targetProjForWarp = targetProj;
            math::buildLatewarpMatrixBuffer(matrixPayload, centeredTargetW2V, targetProjForWarp, centeredRenderedW2V,
                                            renderedProjForWarp);
        }
    }
    else if (expectMirrorPad && !useMirrorPad)
    {
        renderedProjForWarp = sourceCam.viewToClip;
        targetProjForWarp = targetProj;
        math::buildLatewarpMatrixBuffer(matrixPayload, centeredTargetW2V, targetProjForWarp, centeredRenderedW2V,
                                        renderedProjForWarp);
    }

    reversalScaleEma_ = reversalScale;
    smoothedOrbitPivot_ = nextOrbitPivot;
    std::memcpy(slot.matrixMap, matrixPayload, sizeof(matrixPayload));

    if (useMirrorPad)
    {
        dispatchMirrorPadPasses(presentSlotIdx, width, height, static_cast<uint32_t>(bbComparableFmt), padLayout.scaleX,
                                padLayout.scaleY, colourForWarp, useHudPairThisFrame, depthTexForWarp,
                                depthSrvFmtForWarp, depthSubW, depthSubH, noWarpMaskForEval, maskW, maskH);
    }

    // Build immutable LateLatchJob snapshot if two-stage mode is active (zero locks on worker thread).
    LateLatchJob latchJob {};
    if (activeLatchMode != LateLatchMode::Off)
    {
        latchJob.slotIdx = presentSlotIdx;
        latchJob.latchSeq = nextLatchSeq_ + 1ull;
        latchJob.matrixMap = slot.matrixMap;
        latchJob.sourceCam = sourceCam;
        latchJob.anchorCam = anchorCam;
        latchJob.hasWorldUpHint = cameraTracker_.getWorldUpHint(latchJob.worldUpHint);
        latchJob.centeredRenderedW2V = centeredRenderedW2V;
        latchJob.renderedProjForWarp = renderedProjForWarp;
        latchJob.overscanZoomIn = presentConfig_.overscanZoomIn;
        latchJob.debugZoomOut = presentConfig_.debugZoomOut;
        latchJob.padInvScaleX = useMirrorPad ? padLayout.invScaleX : 1.0f;
        latchJob.padInvScaleY = useMirrorPad ? padLayout.invScaleY : 1.0f;
        latchJob.mirrorPadActive = useMirrorPad;
        latchJob.orbitMeters = nextOrbitPivot.orbitMeters;
        latchJob.orbitLateralMeters = nextOrbitPivot.lateralMeters;
        if (hasTransLead)
            std::memcpy(latchJob.translationLeadOffset, transLeadOffset, sizeof(transLeadOffset));
        latchJob.latencyReduction = postEffectiveCfg.latencyReduction;
        latchJob.maxAngleDeg = postEffectiveCfg.maxAngleDeg;
        latchJob.fovScaledMaxAngle = postEffectiveCfg.fovScaledMaxAngle;
        latchJob.prevReversalScaleEma = reversalScale;
        if (!presentConfig_.autoSensitivity)
        {
            latchJob.signedYawDegPerCount = presentConfig_.sensitivityYawDegPerCount;
            latchJob.signedPitchDegPerCount = presentConfig_.invertY ? presentConfig_.sensitivityPitchDegPerCount
                                                                     : -presentConfig_.sensitivityPitchDegPerCount;
        }
        else
        {
            latchJob.signedYawDegPerCount = cameraTracker_.signedYawDegPerCountForFov(sourceCam.fovYRad);
            latchJob.signedPitchDegPerCount = cameraTracker_.signedPitchDegPerCountForFov(sourceCam.fovYRad);
        }
        latchJob.hasAnchorMouse = haveAnchorMouse;
        latchJob.anchorMouseUs = anchorMouseUs;
        latchJob.anchorMouseX = anchorMouseX;
        latchJob.anchorMouseY = anchorMouseY;
        latchJob.anchorTravelX = anchorTravelX;
        latchJob.anchorTravelY = anchorTravelY;
        latchJob.anchorLeadX = anchorLeadX;
        latchJob.anchorLeadY = anchorLeadY;
        latchJob.floorSeq = floorSeq;
        latchJob.floorUs = floorUs;
        latchJob.totalBackUs = fgPhase.targetEarlierUs + inputDelayUs;
        latchJob.maxMouseWindowMs = presentConfig_.maxMouseWindowMs;
        latchJob.valid = true;
    }

    // RAII swap so Stage 2 reuses dispatchEdgeBlurPass() on cmdListWarp_ without editing framewarp_aux_passes.cpp.
    struct CmdListSwapGuard
    {
        ID3D12GraphicsCommandList*& a;
        ID3D12GraphicsCommandList*& b;
        bool active = false;
        CmdListSwapGuard(ID3D12GraphicsCommandList*& primary, ID3D12GraphicsCommandList*& secondary)
            : a(primary), b(secondary)
        {
        }
        void swapIn()
        {
            if (!active)
            {
                std::swap(a, b);
                active = true;
            }
        }
        ~CmdListSwapGuard()
        {
            if (active)
                std::swap(a, b);
        }
    };

    CameraConstants borderTargetCam = targetCam;
    borderTargetCam.viewToClip = targetProj;

    const bool allowTemporalBorder = (activeLatchMode != LateLatchMode::QueueWait) && !debugZoomOutActive &&
                                     presentConfig_.edgeBlur && presentConfig_.edgeBlurStrength > 0.01f &&
                                     temporalBorderPso_ && temporalBorderRootSig_ && auxHeap_ &&
                                     slot.temporalBorderCbBuf && slot.temporalBorderCbMap;
    const bool wantBorderHistory = allowTemporalBorder && steady1xForMask && !useMirrorPad && !useDirectBackbufferSrv;

    bool saveHudlessPrevCopy = false;
    bool saveBorderPrevSwap = false;
    if (wantBorderHistory && !updatePrevBackbuffer)
    {
        if ((useHudPairThisFrame || (useNativeUiAlpha && nativeUiBackbuffer != nullptr)) && usedHudlessSlot >= 0 &&
            usedHudlessSlot < static_cast<int>(kSnapshotSlots))
        {
            const HudlessSnapshot& hl = hudlessRing_[usedHudlessSlot];
            const DXGI_FORMAT hlReadableFmt = d3d12::makeReadableColorFormat(static_cast<DXGI_FORMAT>(hl.format));
            const DXGI_FORMAT bbReadableFmt = d3d12::makeReadableColorFormat(static_cast<DXGI_FORMAT>(bbDesc.Format));
            if (hl.tex && hl.width == width && hl.height == height && hlReadableFmt == bbReadableFmt &&
                ensurePrevBackbufferTexture(width, height, static_cast<uint32_t>(bbDesc.Format)))
            {
                saveHudlessPrevCopy = true;
            }
        }
        else if (!useHudPairThisFrame &&
                 ensurePrevBackbufferTexture(width, height, static_cast<uint32_t>(bbDesc.Format)))
        {
            saveBorderPrevSwap = true;
        }
    }

    const bool doPingPongSwap = (updatePrevBackbuffer || saveBorderPrevSwap) && prevBackbuffer_ != nullptr;
    const bool willSavePrevBorder = (doPingPongSwap || saveHudlessPrevCopy) && prevBackbuffer_ != nullptr;

    ID3D12Resource* srcPrevMaskRes = nullptr;
    uint32_t srcPrevMaskAllocW = 0u;
    uint32_t srcPrevMaskAllocH = 0u;
    bool swapPrevMaskFromGun = false;
    bool swapPrevMaskFromChar = false;
    bool copyPrevMask = false;
    if (willSavePrevBorder && allowTemporalBorder && !useMirrorPad && noWarpMaskForEval != nullptr && maskW > 0u &&
        maskH > 0u)
    {
        if (noWarpMaskForEval == noWarpMaskTex_ && maskTexWidth_ > 0u && maskTexHeight_ > 0u)
        {
            srcPrevMaskRes = noWarpMaskTex_;
            srcPrevMaskAllocW = maskTexWidth_;
            srcPrevMaskAllocH = maskTexHeight_;
            if (prevNoWarpMaskTex_ && prevNoWarpMaskAllocW_ == srcPrevMaskAllocW &&
                prevNoWarpMaskAllocH_ == srcPrevMaskAllocH)
            {
                swapPrevMaskFromGun = true;
            }
        }
        else if (noWarpMaskForEval == characterMaskTex_ && charMaskW_ > 0u && charMaskH_ > 0u)
        {
            srcPrevMaskRes = characterMaskTex_;
            srcPrevMaskAllocW = charMaskW_;
            srcPrevMaskAllocH = charMaskH_;
            if (prevNoWarpMaskTex_ && prevNoWarpMaskAllocW_ == srcPrevMaskAllocW &&
                prevNoWarpMaskAllocH_ == srcPrevMaskAllocH)
            {
                swapPrevMaskFromChar = true;
            }
        }
        if (srcPrevMaskRes && !swapPrevMaskFromGun && !swapPrevMaskFromChar)
        {
            if (ensurePrevNoWarpMaskTexture(srcPrevMaskAllocW, srcPrevMaskAllocH))
                copyPrevMask = true;
        }
    }

    const auto commitPrevBorderHistory = [&]()
    {
        if (doPingPongSwap)
        {
            std::swap(colourCopy_, prevBackbuffer_);
            if (updatePrevBackbuffer)
            {
                temporalHudPing_ = nextTemporalPing;
                prevBackbufferFrameId_ = targetFrameId;
                hasPrevBackbufferFrameId_ = true;
            }
            else
            {
                hasPrevBackbufferFrameId_ = false;
                temporalHud_.reset();
            }
        }
        else if (saveHudlessPrevCopy)
        {
            hasPrevBackbufferFrameId_ = false;
            temporalHud_.reset();
        }
        if (willSavePrevBorder)
        {
            prevBorderCam_ = sourceCam;
            prevBorderFrameId_ = targetFrameId;
            prevBorderUniversal_ = useUniversalPath;
            hasPrevBorderCam_ = true;
            if (swapPrevMaskFromGun)
            {
                std::swap(noWarpMaskTex_, prevNoWarpMaskTex_);
                prevBorderMaskW_ = maskW;
                prevBorderMaskH_ = maskH;
                hasPrevBorderMask_ = true;
            }
            else if (swapPrevMaskFromChar)
            {
                std::swap(characterMaskTex_, prevNoWarpMaskTex_);
                prevBorderMaskW_ = maskW;
                prevBorderMaskH_ = maskH;
                hasPrevBorderMask_ = true;
            }
            else if (copyPrevMask)
            {
                prevBorderMaskW_ = maskW;
                prevBorderMaskH_ = maskH;
                hasPrevBorderMask_ = true;
            }
            else
            {
                prevBorderMaskW_ = 0u;
                prevBorderMaskH_ = 0u;
                hasPrevBorderMask_ = false;
            }
        }
        else
        {
            hasPrevBorderCam_ = false;
            prevBorderMaskW_ = 0u;
            prevBorderMaskH_ = 0u;
            hasPrevBorderMask_ = false;
        }
    };

    const auto recordStage2OutputAndClose = [&](bool evalOkLocal, bool& outResolvedTs) -> bool
    {
        presentStatus_.lastNgxResult = latewarp_.lastResult();
        presentStatus_.ngxReady = latewarp_.isReady();
        presentStatus_.statusText = latewarp_.status();

        d3d12::BarrierBatch<8> postCopyBarriers;
        D3D12_RESOURCE_STATES bbCurState =
            useDirectBackbufferSrv ? D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE : D3D12_RESOURCE_STATE_COPY_SOURCE;
        const auto ensureBackbufferCopySource = [&]()
        {
            if (bbCurState != D3D12_RESOURCE_STATE_COPY_SOURCE)
            {
                d3d12::pushTransition(cmdList_, backbuffer, bbCurState, D3D12_RESOURCE_STATE_COPY_SOURCE);
                bbCurState = D3D12_RESOURCE_STATE_COPY_SOURCE;
            }
        };
        if (evalOkLocal)
        {
            const bool temporalBorderHasPrev =
                hasPrevBorderCam_ && prevBackbuffer_ != nullptr && steady1xForMask &&
                targetFrameId >= prevBorderFrameId_ &&
                (targetFrameId - prevBorderFrameId_) <= (useUniversalPath ? 1u : TemporalHudTracker::kMaxFrameGap) &&
                (useUniversalPath == prevBorderUniversal_);
            const bool temporalBorderHasPrevMask = temporalBorderHasPrev && hasPrevBorderMask_ &&
                                                   prevNoWarpMaskTex_ != nullptr && prevBorderMaskW_ > 0u &&
                                                   prevBorderMaskH_ > 0u;

            bool wroteBackbuffer = false;
            if (useMirrorPad)
            {
                d3d12::BarrierBatch<4> preCopyBarriers;
                preCopyBarriers.transition(cmdList_, paddedOutputTex_, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                           D3D12_RESOURCE_STATE_COPY_SOURCE);
                preCopyBarriers.transition(cmdList_, backbuffer, bbCurState, D3D12_RESOURCE_STATE_COPY_DEST);
                preCopyBarriers.flush(cmdList_);

                D3D12_TEXTURE_COPY_LOCATION dstLoc {};
                dstLoc.pResource = backbuffer;
                dstLoc.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
                dstLoc.SubresourceIndex = 0;

                D3D12_TEXTURE_COPY_LOCATION srcLoc {};
                srcLoc.pResource = paddedOutputTex_;
                srcLoc.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
                srcLoc.SubresourceIndex = 0;

                D3D12_BOX cropBox {};
                cropBox.left = paddedPad_;
                cropBox.top = paddedPad_;
                cropBox.front = 0;
                cropBox.right = paddedPad_ + width;
                cropBox.bottom = paddedPad_ + height;
                cropBox.back = 1;

                cmdList_->CopyTextureRegion(&dstLoc, 0, 0, 0, &srcLoc, &cropBox);
                postCopyBarriers.transition(cmdList_, backbuffer, D3D12_RESOURCE_STATE_COPY_DEST,
                                            D3D12_RESOURCE_STATE_PRESENT);
                postCopyBarriers.transition(cmdList_, paddedOutputTex_, D3D12_RESOURCE_STATE_COPY_SOURCE,
                                            D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                presentStatus_.edgeBlurActive = false;
                presentStatus_.mirrorEdgePadActive = true;
                wroteBackbuffer = true;
            }
            if (!wroteBackbuffer && allowTemporalBorder)
            {
                ensureBackbufferCopySource();
                if (dispatchTemporalBorderPass(
                        presentSlotIdx, backbuffer, width, height, static_cast<uint32_t>(bbDesc.Format),
                        static_cast<uint32_t>(bbComparableFmt), depthInverted, sourceCam, borderTargetCam,
                        temporalBorderHasPrev ? &prevBorderCam_ : nullptr, temporalBorderHasPrev,
                        temporalBorderHasPrevMask, prevBorderMaskW_, prevBorderMaskH_, noWarpMaskForEval, maskW, maskH,
                        depthTexForWarp, depthSrvFmtForWarp, nextUiMaskInSrvState))
                {
                    presentStatus_.edgeBlurActive = true;
                    wroteBackbuffer = true;
                }
            }
            if (!wroteBackbuffer && !debugZoomOutActive && presentConfig_.edgeBlur &&
                presentConfig_.edgeBlurStrength > 0.01f && edgeBlurPso_ && edgeBlurRootSig_ && auxHeap_)
            {
                ensureBackbufferCopySource();
                if (dispatchEdgeBlurPass(presentSlotIdx, backbuffer, width, height,
                                         static_cast<uint32_t>(bbDesc.Format), static_cast<uint32_t>(bbComparableFmt),
                                         depthInverted, useHudPairThisFrame, nextUiMaskInSrvState, noWarpMaskForEval,
                                         maskW, maskH))
                {
                    presentStatus_.edgeBlurActive = true;
                    wroteBackbuffer = true;
                }
            }
            if (!wroteBackbuffer)
            {
                d3d12::BarrierBatch<4> preCopyBarriers;
                preCopyBarriers.transition(cmdList_, outputTex_, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                           D3D12_RESOURCE_STATE_COPY_SOURCE);
                preCopyBarriers.transition(cmdList_, backbuffer, bbCurState, D3D12_RESOURCE_STATE_COPY_DEST);
                preCopyBarriers.flush(cmdList_);
                cmdList_->CopyResource(backbuffer, outputTex_);
                postCopyBarriers.transition(cmdList_, backbuffer, D3D12_RESOURCE_STATE_COPY_DEST,
                                            D3D12_RESOURCE_STATE_PRESENT);
                postCopyBarriers.transition(cmdList_, outputTex_, D3D12_RESOURCE_STATE_COPY_SOURCE,
                                            D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                presentStatus_.edgeBlurActive = false;
            }
        }
        else
        {
            postCopyBarriers.transition(cmdList_, backbuffer, bbCurState, D3D12_RESOURCE_STATE_PRESENT);
        }

        // Restore live depth after temporal_border_cs finishes reading t3.
        if (transitionLiveDepth)
            postCopyBarriers.transition(cmdList_, depthTex, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                                        depthOrigState);

        // Save HUD-less scenery (format-checked) and/or non-swappable mask history after Stage 2 reads.
        const bool doHudlessCopyLocal = evalOkLocal && saveHudlessPrevCopy && prevBackbuffer_ != nullptr &&
                                        usedHudlessSlot >= 0 && usedHudlessSlot < static_cast<int>(kSnapshotSlots) &&
                                        hudlessRing_[usedHudlessSlot].tex != nullptr;
        const bool doMaskCopyLocal =
            evalOkLocal && copyPrevMask && srcPrevMaskRes != nullptr && prevNoWarpMaskTex_ != nullptr;
        if (doHudlessCopyLocal || doMaskCopyLocal)
        {
            d3d12::BarrierBatch<4> preSaveBarriers;
            if (doHudlessCopyLocal)
            {
                preSaveBarriers.transition(cmdList_, prevBackbuffer_, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                                           D3D12_RESOURCE_STATE_COPY_DEST);
                preSaveBarriers.transition(cmdList_, hudlessRing_[usedHudlessSlot].tex,
                                           D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                                           D3D12_RESOURCE_STATE_COPY_SOURCE);
            }
            if (doMaskCopyLocal)
            {
                preSaveBarriers.transition(cmdList_, prevNoWarpMaskTex_, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                                           D3D12_RESOURCE_STATE_COPY_DEST);
                preSaveBarriers.transition(cmdList_, srcPrevMaskRes, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                                           D3D12_RESOURCE_STATE_COPY_SOURCE);
            }
            preSaveBarriers.flush(cmdList_);
            if (doHudlessCopyLocal)
            {
                cmdList_->CopyResource(prevBackbuffer_, hudlessRing_[usedHudlessSlot].tex);
                postCopyBarriers.transition(cmdList_, hudlessRing_[usedHudlessSlot].tex,
                                            D3D12_RESOURCE_STATE_COPY_SOURCE,
                                            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
                postCopyBarriers.transition(cmdList_, prevBackbuffer_, D3D12_RESOURCE_STATE_COPY_DEST,
                                            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            }
            if (doMaskCopyLocal)
            {
                cmdList_->CopyResource(prevNoWarpMaskTex_, srcPrevMaskRes);
                postCopyBarriers.transition(cmdList_, srcPrevMaskRes, D3D12_RESOURCE_STATE_COPY_SOURCE,
                                            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
                postCopyBarriers.transition(cmdList_, prevNoWarpMaskTex_, D3D12_RESOURCE_STATE_COPY_DEST,
                                            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            }
        }

        outResolvedTs = canQueryTimestamps && wroteStartTimestamp && evalOkLocal;
        if (outResolvedTs)
        {
            cmdList_->EndQuery(timestampQueryHeap_, D3D12_QUERY_TYPE_TIMESTAMP, tsBase + 1u);
            cmdList_->ResolveQueryData(timestampQueryHeap_, D3D12_QUERY_TYPE_TIMESTAMP, tsBase, 2u, timestampReadback_,
                                       static_cast<UINT64>(tsBase) * sizeof(uint64_t));
        }

        if (doPingPongSwap)
        {
            postCopyBarriers.transition(cmdList_, prevBackbuffer_, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                                        D3D12_RESOURCE_STATE_COPY_DEST);
        }
        else if (!useDirectBackbufferSrv)
        {
            postCopyBarriers.transition(cmdList_, colourCopy_, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                                        D3D12_RESOURCE_STATE_COPY_DEST);
        }
        postCopyBarriers.flush(cmdList_);
        return SUCCEEDED(cmdList_->Close());
    };

    LatewarpInputs inputs {};
    inputs.colour = useMirrorPad ? paddedColourTex_ : colourForWarp;
    if (useNativeUiAlpha)
    {
        inputs.backbuffer = nativeUiBackbuffer;
        inputs.uiColorAlpha = nativeUiBindTex;
        inputs.usePremultiplyUiAlpha = useNativePremulUi;
    }
    else
    {
        inputs.backbuffer = useHudPairThisFrame ? (useMirrorPad ? paddedBackbufferTex_ : colourCopy_) : nullptr;
        inputs.uiColorAlpha = useHudPairThisFrame ? (useMirrorPad ? paddedUiTex_ : uiColorAlphaTex_) : nullptr;
    }
    inputs.depth = useMirrorPad ? paddedDepthTex_ : depthTexForWarp;
    if (!useMirrorPad && !fgPhase.isGenerated && mvSlot >= 0 && mvSlot < static_cast<int>(kSnapshotSlots) &&
        mvRing_[mvSlot].valid && mvRing_[mvSlot].tex && mvRing_[mvSlot].frameId == targetFrameId)
    {
        inputs.motionVectors = mvRing_[mvSlot].tex;
        inputs.mvWidth = mvRing_[mvSlot].mvW ? mvRing_[mvSlot].mvW : mvRing_[mvSlot].width;
        inputs.mvHeight = mvRing_[mvSlot].mvH ? mvRing_[mvSlot].mvH : mvRing_[mvSlot].height;
        inputs.mvScaleX = mvRing_[mvSlot].mvScaleX;
        inputs.mvScaleY = mvRing_[mvSlot].mvScaleY;
        usedMvForWarp = true;
    }
    inputs.noWarpMask = noWarpMaskForEval ? (useMirrorPad ? paddedNoWarpMaskTex_ : noWarpMaskForEval) : nullptr;
    inputs.maskWidth = noWarpMaskForEval ? (useMirrorPad ? paddedW_ : maskW) : 0u;
    inputs.maskHeight = noWarpMaskForEval ? (useMirrorPad ? paddedH_ : maskH) : 0u;
    inputs.output = useMirrorPad ? paddedOutputTex_ : outputTex_;
    inputs.width = useMirrorPad ? paddedW_ : width;
    inputs.height = useMirrorPad ? paddedH_ : height;
    inputs.dxgiFormat = static_cast<uint32_t>(bbComparableFmt);
    inputs.depthWidth = useMirrorPad ? paddedDepthW_ : (depthW ? depthW : width);
    inputs.depthHeight = useMirrorPad ? paddedDepthH_ : (depthH ? depthH : height);
    inputs.depthInverted = depthInverted;
    inputs.isRenderedFrame = computeIsRenderedFrame(fgActive, hasExplicitFgSource, fgPhase.isGenerated);
    inputs.renderedWorldToView = centeredRenderedW2V.m;
    inputs.renderedViewToClip = renderedProjForWarp.m;
    inputs.targetWorldToView = centeredTargetW2V.m;
    inputs.targetViewToClip = targetProjForWarp.m;
    inputs.matrixBuffer = slot.matrixBuf;
    static_assert(kPresentSlots == LatewarpSession::kMatrixRingSlots,
                  "FrameWarpEngine::kPresentSlots must match LatewarpSession::kMatrixRingSlots");
    inputs.slotIndex = presentSlotIdx;

    // If mirror-pad allocation fell back to unpadded dimensions and Latewarp must recreate,
    // fall back to single-stage Off for this recreate frame after draining prior GPU work.
    if (activeLatchMode != LateLatchMode::Off &&
        latewarp_.willRecreateFor(inputs.width, inputs.height, inputs.dxgiFormat))
    {
        drainLateLatchWorkerAndFences();
        activeLatchMode = LateLatchMode::Off;
    }

    bool evalOk = false;
    bool resolvedTimestamps = false;
    uint64_t nextFence = fenceValue_.load(std::memory_order_relaxed) + 1ull;
    uint64_t submitDoneUs = 0ull;
    uint64_t recordedCpuLatchUs = 0ull;
    bool usedLateLatch = false;

    if (activeLatchMode == LateLatchMode::QueueWait)
    {
        if (canQueryTimestamps)
        {
            cmdList_->EndQuery(timestampQueryHeap_, D3D12_QUERY_TYPE_TIMESTAMP, tsBase);
            wroteStartTimestamp = true;
        }
        if (FAILED(cmdList_->Close()))
        {
            logMessage(LogLevel::Error, "failed to close Frame Warp pre-warp command list");
            return skipAndPause(WarpPauseReason::None, WarpSkipBucket::Other);
        }

        // Open and record Stage 2 BEFORE submitting Stage 1 so any failure aborts cleanly without GPU side effects.
        if (FAILED(slot.allocWarp->Reset()) || FAILED(cmdListWarp_->Reset(slot.allocWarp, nullptr)))
        {
            logMessage(LogLevel::Error, "failed to reset Frame Warp late-latch command list");
            return skipAndPause(WarpPauseReason::None, WarpSkipBucket::Other);
        }

        bool stage2Closed = false;
        {
            CmdListSwapGuard swapGuard(cmdList_, cmdListWarp_);
            swapGuard.swapIn();
            if (auxHeap_)
            {
                ID3D12DescriptorHeap* heaps[] = { auxHeap_ };
                cmdList_->SetDescriptorHeaps(1, heaps);
            }
            evalOk = latewarp_.evaluate(cmdList_, inputs);
            presentStatus_.hudlessActive = useHudPairThisFrame || (usedHudlessSlot >= 0);
            stage2Closed = recordStage2OutputAndClose(evalOk, resolvedTimestamps);
        }
        if (!stage2Closed)
        {
            logMessage(LogLevel::Error, "failed to close Frame Warp late-latch command list");
            return skipAndPause(WarpPauseReason::None, WarpSkipBucket::Other);
        }

        uiMaskInSrvState_ = nextUiMaskInSrvState;
        commitPrevBorderHistory();

        const uint64_t latchSeq = ++nextLatchSeq_;
        latchJob.latchSeq = latchSeq;
        const uint64_t submitUs = RawMouseInput::nowUs();
        const float watchdogMs = std::clamp(presentConfig_.lateLatchWatchdogMs, 0.5f, 16.0f);
        latchJob.submitUs = submitUs;
        latchJob.deadlineUs = submitUs + static_cast<uint64_t>(std::llround(static_cast<double>(watchdogMs) * 1000.0));
        slot.latchSeq = latchSeq;
        slot.cpuLatchUs.store(submitUs, std::memory_order_release);
        slot.effectiveUsedUs.store(0ull, std::memory_order_release);
        slot.latchState.store(LateLatchSlotState::Idle, std::memory_order_release);
        tryTransitionLateLatchState(slot.latchState, LateLatchSlotState::Idle, LateLatchSlotState::PreWarpSubmitted);

        ID3D12CommandList* preLists[] = { cmdList_ };
        queue->ExecuteCommandLists(1, preLists);
        if (FAILED(queue->Signal(preWarpDoneFence_, latchSeq)))
        {
            resetLateLatchState(slot.latchState);
            markDeviceLost("D3D12 pre-warp queue->Signal failed");
            return skipAndPause(WarpPauseReason::NgxUnavailable, WarpSkipBucket::Other);
        }

        enqueueLateLatchJob(latchJob);

        if (FAILED(queue->Wait(cpuLatchReadyFence_, latchSeq)))
        {
            drainLateLatchWorkerAndFences();
            markDeviceLost("D3D12 queue->Wait(cpuLatchReadyFence_) failed");
            return skipAndPause(WarpPauseReason::NgxUnavailable, WarpSkipBucket::Other);
        }

        ID3D12CommandList* warpLists[] = { cmdListWarp_ };
        queue->ExecuteCommandLists(1, warpLists);
        if (FAILED(queue->Signal(fence_, nextFence)))
        {
            markDeviceLost("D3D12 queue->Signal failed");
            return skipAndPause(WarpPauseReason::NgxUnavailable, WarpSkipBucket::Other);
        }

        submitDoneUs = submitUs;
        recordedCpuLatchUs = submitUs;
        usedLateLatch = true;
        presentStatus_.lateLatchActive = true;
        presentStatus_.lateLatchModeActive = static_cast<uint32_t>(LateLatchMode::QueueWait);
    }
    else if (activeLatchMode == LateLatchMode::BoundedPresentWait)
    {
        if (canQueryTimestamps)
        {
            cmdList_->EndQuery(timestampQueryHeap_, D3D12_QUERY_TYPE_TIMESTAMP, tsBase);
            wroteStartTimestamp = true;
        }
        if (FAILED(cmdList_->Close()))
        {
            logMessage(LogLevel::Error, "failed to close Frame Warp pre-warp command list");
            return skipAndPause(WarpPauseReason::None, WarpSkipBucket::Other);
        }
        if (FAILED(slot.allocWarp->Reset()) || FAILED(cmdListWarp_->Reset(slot.allocWarp, nullptr)))
        {
            logMessage(LogLevel::Error, "failed to reset Frame Warp bounded-wait command list");
            return skipAndPause(WarpPauseReason::None, WarpSkipBucket::Other);
        }

        const uint64_t latchSeq = ++nextLatchSeq_;
        const uint64_t submitUs = RawMouseInput::nowUs();
        slot.latchSeq = latchSeq;
        slot.latchState.store(LateLatchSlotState::Idle, std::memory_order_release);
        tryTransitionLateLatchState(slot.latchState, LateLatchSlotState::Idle, LateLatchSlotState::PreWarpSubmitted);

        ID3D12CommandList* preLists[] = { cmdList_ };
        queue->ExecuteCommandLists(1, preLists);
        if (FAILED(queue->Signal(preWarpDoneFence_, latchSeq)))
        {
            resetLateLatchState(slot.latchState);
            markDeviceLost("D3D12 pre-warp queue->Signal failed");
            return skipAndPause(WarpPauseReason::NgxUnavailable, WarpSkipBucket::Other);
        }

        const float maxWaitMs = std::clamp(presentConfig_.lateLatchMaxPresentWaitMs, 0.5f, 30.0f);
        const uint64_t waitBudgetUs = computeBoundedPresentWaitUs(frameTimeEmaMs_, maxWaitMs);
        bool signaledPreWarp = false;
        const UINT64 preDone = preWarpDoneFence_->GetCompletedValue();
        if (d3d12::isDeviceRemovedFence(preDone))
        {
            markDeviceLost("D3D12 device removed (pre-warp fence sentinel)");
            return skipAndPause(WarpPauseReason::NgxUnavailable, WarpSkipBucket::Other);
        }
        if (preDone >= latchSeq)
        {
            signaledPreWarp = true;
        }
        else if (waitBudgetUs > 0ull)
        {
            ResetEvent(static_cast<HANDLE>(preWarpDoneEvent_));
            if (SUCCEEDED(preWarpDoneFence_->SetEventOnCompletion(latchSeq, static_cast<HANDLE>(preWarpDoneEvent_))))
            {
                const DWORD timeoutMs = static_cast<DWORD>((waitBudgetUs + 999ull) / 1000ull);
                signaledPreWarp =
                    (WaitForSingleObject(static_cast<HANDLE>(preWarpDoneEvent_), timeoutMs) == WAIT_OBJECT_0);
            }
        }

        const uint64_t wakeUs = RawMouseInput::nowUs();
        const double waitMs = (wakeUs > submitUs) ? (static_cast<double>(wakeUs - submitUs) / 1000.0) : 0.0;
        if (signaledPreWarp)
        {
            float freshMat[32] {};
            uint64_t effUsedUs = 0ull;
            float fYaw = yawDeltaDeg;
            float fPitch = pitchDeltaDeg;
            float fRev = reversalScale;
            if (recomputeLateLatchMatrix(latchJob, rawInput_.ring(), wakeUs, freshMat, &effUsedUs, &fYaw, &fPitch,
                                         &fRev))
            {
                std::memcpy(slot.matrixMap, freshMat, sizeof(freshMat));
                yawDeltaDeg = fYaw;
                pitchDeltaDeg = fPitch;
                math::rotateCameraBasis(latchJob.sourceCam.right, latchJob.sourceCam.up, latchJob.sourceCam.fwd,
                                        math::degToRad(fYaw), math::degToRad(fPitch), borderTargetCam.right,
                                        borderTargetCam.up, borderTargetCam.fwd,
                                        latchJob.hasWorldUpHint ? &latchJob.worldUpHint : nullptr);
                reversalScaleEma_ = fRev;
                finalEndUs = (wakeUs > latchJob.totalBackUs) ? (wakeUs - latchJob.totalBackUs) : wakeUs;
                if (haveAnchorMouse && finalEndUs < floorUs)
                    finalEndUs = floorUs;
                slot.cpuLatchUs.store(wakeUs, std::memory_order_release);
                slot.effectiveUsedUs.store(effUsedUs, std::memory_order_release);
                recordedCpuLatchUs = wakeUs;
                tryTransitionLateLatchState(slot.latchState, LateLatchSlotState::PreWarpSubmitted,
                                            LateLatchSlotState::Latched);
                std::scoped_lock lmLock(latchMetricsMutex_);
                lateLatchMetrics_.recordLatch(waitMs, waitMs);
            }
            else
            {
                recordedCpuLatchUs = submitUs;
                tryTransitionLateLatchState(slot.latchState, LateLatchSlotState::PreWarpSubmitted,
                                            LateLatchSlotState::TimedOut);
                std::scoped_lock lmLock(latchMetricsMutex_);
                lateLatchMetrics_.recordWatchdogMiss(waitMs);
            }
        }
        else
        {
            recordedCpuLatchUs = submitUs;
            tryTransitionLateLatchState(slot.latchState, LateLatchSlotState::PreWarpSubmitted,
                                        LateLatchSlotState::TimedOut);
            std::scoped_lock lmLock(latchMetricsMutex_);
            lateLatchMetrics_.recordWatchdogMiss(waitMs);
        }

        bool stage2Closed = false;
        {
            CmdListSwapGuard swapGuard(cmdList_, cmdListWarp_);
            swapGuard.swapIn();
            if (auxHeap_)
            {
                ID3D12DescriptorHeap* heaps[] = { auxHeap_ };
                cmdList_->SetDescriptorHeaps(1, heaps);
            }
            evalOk = latewarp_.evaluate(cmdList_, inputs);
            presentStatus_.hudlessActive = useHudPairThisFrame || (usedHudlessSlot >= 0);
            stage2Closed = recordStage2OutputAndClose(evalOk, resolvedTimestamps);
        }
        if (!stage2Closed)
        {
            logMessage(LogLevel::Error, "failed to close Frame Warp bounded-wait command list");
            return skipAndPause(WarpPauseReason::None, WarpSkipBucket::Other);
        }

        uiMaskInSrvState_ = nextUiMaskInSrvState;
        commitPrevBorderHistory();

        ID3D12CommandList* warpLists[] = { cmdListWarp_ };
        queue->ExecuteCommandLists(1, warpLists);
        if (FAILED(queue->Signal(fence_, nextFence)))
        {
            markDeviceLost("D3D12 queue->Signal failed");
            return skipAndPause(WarpPauseReason::NgxUnavailable, WarpSkipBucket::Other);
        }

        submitDoneUs = submitUs;
        usedLateLatch = true;
        presentStatus_.lateLatchActive = signaledPreWarp;
        presentStatus_.lateLatchModeActive = static_cast<uint32_t>(LateLatchMode::BoundedPresentWait);
    }
    else
    {
        // Single-stage LateLatchMode::Off path (default).
        // Drain all prior GPU frames ONLY when Latewarp will destroy/recreate its feature handle.
        if (latewarp_.willRecreateFor(inputs.width, inputs.height, inputs.dxgiFormat) ||
            latewarp_.consecutiveEvalFailures() >= 2u)
        {
            drainLateLatchWorkerAndFences();
        }

        evalOk = latewarp_.evaluate(cmdList_, inputs);
        presentStatus_.hudlessActive = useHudPairThisFrame || (usedHudlessSlot >= 0);

        if (!recordStage2OutputAndClose(evalOk, resolvedTimestamps))
        {
            logMessage(LogLevel::Error, "failed to close Frame Warp command list");
            return skipAndPause(WarpPauseReason::None, WarpSkipBucket::Other);
        }

        uiMaskInSrvState_ = nextUiMaskInSrvState;
        commitPrevBorderHistory();

        ID3D12CommandList* lists[] = { cmdList_ };
        queue->ExecuteCommandLists(1, lists);
        if (FAILED(queue->Signal(fence_, nextFence)))
        {
            markDeviceLost("D3D12 queue->Signal failed");
            return skipAndPause(WarpPauseReason::NgxUnavailable, WarpSkipBucket::Other);
        }
        submitDoneUs = RawMouseInput::nowUs();
        recordedCpuLatchUs = submitDoneUs;
    }

    fenceValue_.store(nextFence, std::memory_order_release);
    slot.fenceValue = nextFence;
    if (submitMvProbe)
    {
        slot.mvProbeFenceValue = nextFence;
        slot.mvProbePending = true;
    }

    if (!evalOk)
    {
        pauseDrawAhead();
        reversalScaleEma_ = 1.0f;
        hasPrevBorderCam_ = false;
        hasPrevBorderMask_ = false;
        prevBorderMaskW_ = 0u;
        prevBorderMaskH_ = 0u;
        recordWarpSkip(presentStatus_, WarpPauseReason::NgxUnavailable, WarpSkipBucket::Other);
        releaseLiveRefsAndReserved(true, nextFence, didDepthExtract, submitMvProbe, usedHudlessSlot, usedCharMvSlot);
        return false;
    }

    const double lr = std::clamp(static_cast<double>(presentConfig_.latencyReduction * fgWarpScale), 0.0, 1.0);
    const uint64_t effectiveUsedUs =
        (finalEndUs > anchorMouseUs)
            ? (anchorMouseUs + static_cast<uint64_t>(static_cast<double>(finalEndUs - anchorMouseUs) * lr))
            : anchorMouseUs;
    if (resolvedTimestamps)
    {
        slot.timestampFreqHz = timestampFreqHz;
        slot.timestampPending = true;
    }
    float borderUncoveredPct = 0.0f;
    if (width > 0u && height > 0u && std::isfinite(sourceCam.fovYRad) && sourceCam.fovYRad > 0.05f &&
        sourceCam.fovYRad < 3.0f && std::isfinite(yawDeltaDeg) && std::isfinite(pitchDeltaDeg))
    {
        const float aspect = static_cast<float>(width) / static_cast<float>(height);
        const float tanHalfV = (std::max) (std::tan(sourceCam.fovYRad * 0.5f), 1e-4f);
        const float tanHalfH = (std::max) (tanHalfV * aspect, 1e-4f);
        const float rawFx = std::tan((std::min) (std::fabs(math::degToRad(yawDeltaDeg)), 1.45f)) / (2.0f * tanHalfH);
        const float rawFy = std::tan((std::min) (std::fabs(math::degToRad(pitchDeltaDeg)), 1.45f)) / (2.0f * tanHalfV);
        const float padFracX = useMirrorPad ? (static_cast<float>(padPx) / static_cast<float>(width)) : 0.0f;
        const float padFracY = useMirrorPad ? (static_cast<float>(padPx) / static_cast<float>(height)) : 0.0f;
        const float fx = std::clamp(rawFx - padFracX, 0.0f, 1.0f);
        const float fy = std::clamp(rawFy - padFracY, 0.0f, 1.0f);
        borderUncoveredPct = std::clamp((1.0f - (1.0f - fx) * (1.0f - fy)) * 100.0f, 0.0f, 100.0f);
    }

    PendingLatencySample& ls = pendingLatSamples_[presentSlotIdx];
    ls.fenceValue = slot.fenceValue;
    ls.submitUs = submitDoneUs;
    ls.anchorMouseUs = anchorMouseUs;
    ls.effectiveUsedUs = effectiveUsedUs;
    ls.cpuLatchUs = recordedCpuLatchUs;
    ls.gpuCalTick = gpuCalTick;
    ls.cpuCalTick = cpuCalTick;
    ls.cpuFreqHz = cpuFreqHz;
    ls.frameId = targetFrameId;
    ls.width = width;
    ls.height = height;
    ls.timestampSlot = presentSlotIdx;
    ls.timestampFreqHz = resolvedTimestamps ? timestampFreqHz : 0ull;
    ls.lateLatchMode = static_cast<uint8_t>(activeLatchMode);
    ls.translationLeadMeters = transLeadMeters;
    ls.borderUncoveredPct = borderUncoveredPct;
    ls.hasFgMeta = presentTraceGuard.hasFgMeta;
    ls.fgPhaseT = fgPhase.phaseT;
    ls.fgIsGenerated = fgPhase.isGenerated;
    ls.fgSourceMode = fgSourceMode;
    ls.fgQueueDepth = fgQueueDepth;
    ls.hasUiAlpha = useNativeUiAlpha || useHudPairThisFrame;
    ls.hostFgActive = hostFgActive;
    ls.hasDepth = (depthTex != nullptr);
    ls.hasClockCal = hasClockCal;
    ls.hasTimestamps = resolvedTimestamps;
    ls.hasMotion = haveAnchorMouse && (anchorDx != 0 || anchorDy != 0);
    ls.usedLateLatch = usedLateLatch;
    ls.valid = true;
    presentTraceGuard.committed = true;

    presentStatus_.pausedReason = WarpPauseReason::None;
    presentStatus_.warpedThisFrame = true;
    presentStatus_.lastYawDeltaDeg = yawDeltaDeg;
    presentStatus_.lastPitchDeltaDeg = pitchDeltaDeg;
    lastWarpedYawDeg_ = yawDeltaDeg;
    lastWarpedPitchDeg_ = pitchDeltaDeg;
    ++presentStatus_.warpedFrames;

    drawAheadReachEmaSec_ = smoothDrawAheadReachSec(drawAheadReachEmaSec_, presentStatus_.lastAnchorAgeMs, fgActive);
    {
        std::scoped_lock daLock(drawAheadMutex_);
        drawAheadState_.share = std::clamp(presentConfig_.drawAhead, 0.0f, 1.5f);
        drawAheadState_.vertical = presentConfig_.drawAheadVertical;
        drawAheadState_.liveMouse = liveMouse;
        drawAheadState_.paused = false;
        drawAheadState_.yawTrusted = cameraTracker_.isYawTrustedForFov(sourceCam.fovYRad);
        drawAheadState_.pitchTrusted = cameraTracker_.isPitchTrustedForFov(sourceCam.fovYRad);
        drawAheadState_.signedYawDegPerCount = cameraTracker_.signedYawDegPerCountForFov(sourceCam.fovYRad);
        drawAheadState_.signedPitchDegPerCount = cameraTracker_.signedPitchDegPerCountForFov(sourceCam.fovYRad);
        drawAheadState_.maxAngleDeg =
            CameraTracker::effectiveMaxAngleDeg(sourceCam, postEffectiveCfg, 1.0f) * fgWarpScale;
        drawAheadState_.reachSec = drawAheadReachEmaSec_;
        drawAheadState_.inputDelaySec = std::clamp(presentConfig_.inputDelayMs, 0.0f, 30.0f) * 0.001f;
        drawAheadState_.lastWarpedUs = submitDoneUs;
        presentStatus_.drawAheadLeadX = static_cast<int32_t>(drawAheadLeadX_);
        presentStatus_.drawAheadLeadY = static_cast<int32_t>(drawAheadLeadY_);
        presentStatus_.drawAheadActive = drawAheadState_.share > 0.0f && (drawAheadLeadX_ != 0 || drawAheadLeadY_ != 0);
    }

    releaseLiveRefsAndReserved(true, nextFence, didDepthExtract, submitMvProbe, usedHudlessSlot, usedCharMvSlot);
    return true;
}

} // namespace reflex2

#endif
