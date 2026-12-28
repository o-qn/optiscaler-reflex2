#include "reflex2/framewarp_engine.h"

#ifdef _WIN32

#include "d3d12_helpers.h"
#include "reflex2/math.h"

#include <algorithm>
#include <cmath>
#include <cstring>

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

    if (startOwnRawInput)
        rawInput_.start();
    deviceLost_ = false;
    initialized_.store(true, std::memory_order_release);
    status_.pausedReason = WarpPauseReason::None;
    return true;
}

void FrameWarpEngine::shutdown()
{
    std::scoped_lock lock(stateMutex_);
    rawInput_.stop();

    waitForGpuFence(fenceValue_, 1000u);

    latewarp_.shutdown();
    releaseD3D12Resources();
    cameraTracker_.reset();
    temporalHud_.reset();
    fgCadence_.reset();

    hasPrevCalibCam_ = false;
    prevCalibTimestampUs_ = 0;
    hasSeenStreamlineCam_ = false;
    lastStreamlineCamUs_ = 0;
    hasSeenStreamlineDepth_ = false;
    lastStreamlineDepthUs_ = 0;
    lastUpscalerDepthUs_ = 0;
    latestUpscalerCam_ = CameraConstants {};
    hasUpscalerAnchor_ = false;
    upscalerAnchorUs_ = 0;
    {
        std::scoped_lock extLock(externalMouseMutex_);
        externalMouse_ = ExternalMouseAnchor {};
    }
    lastConsumedExternalMouseUs_ = 0;
    upscalerAnchorMouseX_ = 0;
    upscalerAnchorMouseY_ = 0;
    upscalerAnchorMouseSeq_ = 0;
    upscalerAnchorTravelX_ = 0;
    upscalerAnchorTravelY_ = 0;
    {
        std::scoped_lock daLock(drawAheadMutex_);
        drawAheadState_ = DrawAheadRuntimeState {};
        drawAheadHand_ = DrawAheadHand {};
        drawAheadLeadX_ = 0;
        drawAheadLeadY_ = 0;
    }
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
    presentCount_ = 0;

    taggedDepth_ = nullptr;
    taggedDepthW_ = 0;
    taggedDepthH_ = 0;
    taggedDepthState_ = 0;
    taggedDepthLifecycle_ = 0;
    taggedDepthFrameId_ = 0;
    hasTaggedDepthFrameId_ = false;
    taggedHudless_ = nullptr;
    taggedHudlessW_ = 0;
    taggedHudlessH_ = 0;
    taggedHudlessState_ = 0;
    taggedHudlessLifecycle_ = 0;
    taggedHudlessFrameId_ = 0;
    hasTaggedHudlessFrameId_ = false;
    lastDepthSlot_ = -1;
    lastHudlessSlot_ = -1;
    lastUpscalerDepthSlot_ = -1;
    lastUpscalerMvSlot_ = -1;
    uiMaskInSrvState_ = false;
    loggedAuxPipelineFail_ = false;
    loggedMsaaDepth_ = false;
    loggedMsaaHudless_ = false;
    loggedMsaaMv_ = false;
    deviceLost_ = false;
    prevBackbufferFrameId_ = 0;
    hasPrevBackbufferFrameId_ = false;
    liveMouseActive_.store(false, std::memory_order_release);
    hostFgActive_.store(false, std::memory_order_release);
    turnLatencyEmaMs_ = 0.0f;
    nativeLatencyEmaMs_ = 0.0f;
    pendingLatSample_ = PendingLatencySample {};
    gpuQueueEmaMs_ = 0.0f;
    device_ = nullptr;
    initialized_.store(false, std::memory_order_release);
    status_ = WarpStatus {};
}

void FrameWarpEngine::setHostFrameGenActive(bool active) { hostFgActive_.store(active, std::memory_order_release); }

void FrameWarpEngine::setLogCallback(LogCallback callback, void* userContext)
{
    std::scoped_lock lock(stateMutex_);
    logCallback_ = callback;
    logUserContext_ = userContext;
}

void FrameWarpEngine::logMessage(LogLevel level, const char* message) const
{
    if (logCallback_ && message)
        logCallback_(logUserContext_, level, message);
}

void FrameWarpEngine::setConfig(const WarpConfig& cfg)
{
    std::scoped_lock lock(stateMutex_);
    config_ = cfg;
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
    out.featureCreated = latewarp_.hasFeature();
    out.outputWidth = latewarp_.outputWidth();
    out.outputHeight = latewarp_.outputHeight();
    return out;
}

void FrameWarpEngine::onRawMouseDelta(int32_t dx, int32_t dy)
{
    if (dx == 0 && dy == 0)
        return;
    const uint64_t seq = rawInput_.ring().push(dx, dy, RawMouseInput::nowUs());
    rawInput_.ring().markConsumed(seq);
}

uint64_t FrameWarpEngine::onRawMouseArrived(int32_t dx, int32_t dy)
{
    liveMouseActive_.store(true, std::memory_order_release);
    if (dx == 0 && dy == 0)
        return rawInput_.ring().currentSeq();
    return rawInput_.ring().push(dx, dy, RawMouseInput::nowUs());
}

void FrameWarpEngine::onRawMouseConsumed(uint64_t seq, int64_t leadTotalX, int64_t leadTotalY)
{
    rawInput_.ring().markConsumed(seq, leadTotalX, leadTotalY);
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

    if (!active || horizonSec <= 0.0)
    {
        outAddDx = static_cast<int32_t>(-drawAheadLeadX_);
        outAddDy = static_cast<int32_t>(-drawAheadLeadY_);
        drawAheadLeadX_ = 0;
        drawAheadLeadY_ = 0;
        outLeadTotalX = 0;
        outLeadTotalY = 0;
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
        outAddDx = static_cast<int32_t>(-drawAheadLeadX_);
        outAddDy = static_cast<int32_t>(-drawAheadLeadY_);
        drawAheadLeadX_ = 0;
        drawAheadLeadY_ = 0;
        outLeadTotalX = 0;
        outLeadTotalY = 0;
        return;
    }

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
        outSettleDx = static_cast<int32_t>(-drawAheadLeadX_);
        outSettleDy = static_cast<int32_t>(-drawAheadLeadY_);
        drawAheadLeadX_ = 0;
        drawAheadLeadY_ = 0;
        outLeadTotalX = 0;
        outLeadTotalY = 0;
        return true;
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

    cameraTracker_.recordCamera(stamped);

    std::scoped_lock lock(stateMutex_);
    hasSeenStreamlineCam_ = true;
    lastStreamlineCamUs_ = stamped.timestampUs;
    if (hasPrevCalibCam_ && stamped.frameId == prevCalibCam_.frameId + 1u)
    {
        int64_t prevMx = 0;
        int64_t prevMy = 0;
        int64_t curMx = 0;
        int64_t curMy = 0;
        uint64_t prevTs = 0;
        uint64_t curTs = 0;
        bool prevHasM = false;
        bool curHasM = false;

        int32_t dx = 0;
        int32_t dy = 0;
        int32_t arrivedDx = 0;
        int32_t arrivedDy = 0;
        if (stamped.timestampUs > prevCalibTimestampUs_)
            rawInput_.ring().sumRange(prevCalibTimestampUs_, stamped.timestampUs, arrivedDx, arrivedDy);

        if (cameraTracker_.findSimulationStart(prevCalibCam_.frameId, prevTs, &prevMx, &prevMy, &prevHasM) &&
            cameraTracker_.findSimulationStart(stamped.frameId, curTs, &curMx, &curMy, &curHasM) && prevHasM && curHasM)
        {
            dx = static_cast<int32_t>(curMx - prevMx);
            dy = static_cast<int32_t>(curMy - prevMy);
        }
        else
        {
            dx = arrivedDx;
            dy = arrivedDy;
        }
        cameraTracker_.updateCalibration(prevCalibCam_, stamped, dx, dy, arrivedDx, arrivedDy);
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
        rawInput_.ring().consumedTravelSnapshot(seq, mx, my, tx, ty);
        rawInput_.ring().consumedLead(leadX, leadY);
    }
    else
    {
        rawInput_.ring().currentTotalsAndTravel(mx, my, tx, ty);
        seq = rawInput_.ring().currentSeq();
    }
    // Include injected Draw Ahead lead in the frame's baseline so calibration and warp match the drawn view.
    cameraTracker_.recordSimulationStart(frameId, RawMouseInput::nowUs(), mx + leadX, my + leadY, true, seq, tx, ty);
}

void FrameWarpEngine::onPresentStart(uint32_t frameId)
{
    std::scoped_lock lock(stateMutex_);
    lastPresentStartUs_ = RawMouseInput::nowUs();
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
        rawInput_.ring().consumedTravelSnapshot(seq, mx, my, tx, ty);
        rawInput_.ring().consumedLead(leadX, leadY);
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
    externalMouse_.arrivedX = arrivedX;
    externalMouse_.arrivedY = arrivedY;
}

void FrameWarpEngine::onUpscalerInputs(const UpscalerFrameInputs& in, ID3D12GraphicsCommandList* cmdList)
{
    std::scoped_lock lock(stateMutex_);
    if (!initialized_.load(std::memory_order_relaxed) || !config_.enabled || deviceLost_ || !cmdList)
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
                                   ext.timestampUs > lastConsumedExternalMouseUs_;
    uint64_t anchorTsUs = nowUs;
    if (useExternalAnchor)
    {
        curConsumedX = ext.totalX;
        curConsumedY = ext.totalY;
        curConsumedSeq = ext.seq;
        curConsumedTravelX = ext.travelX;
        curConsumedTravelY = ext.travelY;
        anchorTsUs = ext.timestampUs;
        lastConsumedExternalMouseUs_ = ext.timestampUs;
    }
    else if (liveMouseActive_.load(std::memory_order_acquire))
    {
        rawInput_.ring().consumedTravelSnapshot(curConsumedSeq, curConsumedX, curConsumedY, curConsumedTravelX,
                                                curConsumedTravelY);
        rawInput_.ring().consumedLead(curLeadX, curLeadY);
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

    upscalerAnchorUs_ = anchorTsUs;
    upscalerAnchorMouseX_ = curConsumedX;
    upscalerAnchorMouseY_ = curConsumedY;
    upscalerAnchorMouseSeq_ = curConsumedSeq;
    upscalerAnchorTravelX_ = curConsumedTravelX;
    upscalerAnchorTravelY_ = curConsumedTravelY;
    hasUpscalerAnchor_ = true;

    latestUpscalerCam_ =
        math::buildViewSpaceCamera(in.frameId, fovRad, aspect, in.nearPlane, in.farPlane, in.depthInverted, nowUs);

    if (in.mv)
    {
        snapshotMvOnCmdList(cmdList, in, slot, dConsumedX, dConsumedY, dArrivedX, dArrivedY, dtUs);
        if (mvRing_[slot].valid && mvRing_[slot].frameId == in.frameId && mvRing_[slot].tex)
            lastUpscalerMvSlot_ = static_cast<int>(slot);
    }
}

void FrameWarpEngine::onStreamlineResources(ID3D12Resource* depth, uint32_t depthW, uint32_t depthH,
                                            ID3D12Resource* hudless, uint32_t hudlessW, uint32_t hudlessH,
                                            uint32_t depthState, uint32_t hudlessState, uint32_t frameId,
                                            ID3D12GraphicsCommandList* cmdList, uint32_t depthLifecycle,
                                            uint32_t hudlessLifecycle)
{
    std::scoped_lock lock(stateMutex_);
    if (!initialized_.load(std::memory_order_relaxed) || !config_.enabled || deviceLost_)
        return;

    uint32_t snapFrameId = frameId;
    if (snapFrameId == 0u)
    {
        CameraConstants latest {};
        if (cameraTracker_.latestCamera(latest))
            snapFrameId = latest.frameId;
    }

    if (depth)
    {
        setTaggedResource(taggedDepth_, depth);
        taggedDepthW_ = depthW;
        taggedDepthH_ = depthH;
        taggedDepthState_ = depthState;
        taggedDepthLifecycle_ = depthLifecycle;
        taggedDepthFrameId_ = snapFrameId;
        hasTaggedDepthFrameId_ = (snapFrameId != 0u);
    }
    if (hudless)
    {
        setTaggedResource(taggedHudless_, hudless);
        taggedHudlessW_ = hudlessW;
        taggedHudlessH_ = hudlessH;
        taggedHudlessState_ = hudlessState;
        taggedHudlessLifecycle_ = hudlessLifecycle;
        taggedHudlessFrameId_ = snapFrameId;
        hasTaggedHudlessFrameId_ = (snapFrameId != 0u);
    }

    if (depth)
    {
        bool depthUsable = false;
        if (cmdList && snapFrameId != 0u)
        {
            depthUsable = snapshotDepthOnCmdList(cmdList, snapFrameId, depth, depthW, depthH, depthState,
                                                 /*isUpscaler=*/false);
        }
        else
        {
            depthUsable = d3d12::isUsableLiveDepthResource(depth);
        }
        if (depthUsable)
        {
            hasSeenStreamlineDepth_ = true;
            lastStreamlineDepthUs_ = RawMouseInput::nowUs();
        }
    }

    if (!cmdList || snapFrameId == 0u)
        return;

    // Prefer synchronous HUD-less snapshot whenever a command list is available so Present
    // never has to replay a potentially stale taggedHudlessState_ barrier.
    if (hudless && config_.useHudless)
        snapshotHudlessOnCmdList(cmdList, snapFrameId, hudless, hudlessState);
}

void FrameWarpEngine::onStreamlineEvaluate(uint32_t frameId, ID3D12GraphicsCommandList* cmdList)
{
    std::scoped_lock lock(stateMutex_);
    if (!initialized_.load(std::memory_order_relaxed) || !config_.enabled || deviceLost_ || !cmdList)
        return;

    const uint32_t slot = frameId % kSnapshotSlots;
    if (taggedDepth_ && hasTaggedDepthFrameId_ && taggedDepthFrameId_ == frameId &&
        !(depthRing_[slot].valid && depthRing_[slot].frameId == frameId))
    {
        if (snapshotDepthOnCmdList(cmdList, frameId, taggedDepth_, taggedDepthW_, taggedDepthH_, taggedDepthState_,
                                   /*isUpscaler=*/false))
        {
            hasSeenStreamlineDepth_ = true;
            lastStreamlineDepthUs_ = RawMouseInput::nowUs();
        }
    }

    if (config_.useHudless && taggedHudless_ && hasTaggedHudlessFrameId_ && taggedHudlessFrameId_ == frameId &&
        !(hudlessRing_[slot].valid && hudlessRing_[slot].frameId == frameId))
    {
        snapshotHudlessOnCmdList(cmdList, frameId, taggedHudless_, taggedHudlessState_);
    }
}

void FrameWarpEngine::completePendingLatencySample(bool waitedOnPreviousFence)
{
    if (!pendingLatSample_.valid || !fence_ || deviceLost_)
        return;

    const UINT64 completed = fence_->GetCompletedValue();
    if (d3d12::isDeviceRemovedFence(completed))
    {
        markDeviceLost("D3D12 device removed (fence sentinel)");
        return;
    }
    if (completed < pendingLatSample_.fenceValue)
        return;

    const uint64_t afterWaitUs = RawMouseInput::nowUs();
    const uint64_t elapsedUs =
        (afterWaitUs > pendingLatSample_.submitUs) ? (afterWaitUs - pendingLatSample_.submitUs) : 0ull;
    uint64_t gpuDoneUs = afterWaitUs;
    double gpuMs = 0.0;
    const bool hasValidGpuTimestamp =
        pendingLatSample_.hasTimestamps && timestampMap_ && pendingLatSample_.timestampSlot < kPresentSlots &&
        d3d12::tryComputeGpuDurationMs(timestampMap_[pendingLatSample_.timestampSlot * 2u],
                                       timestampMap_[pendingLatSample_.timestampSlot * 2u + 1u],
                                       pendingLatSample_.timestampFreqHz, gpuMs);
    if (pendingLatSample_.hasTimestamps && pendingLatSample_.timestampSlot < kPresentSlots)
        slots_[pendingLatSample_.timestampSlot].timestampPending = false;

    if (hasValidGpuTimestamp)
    {
        const float execMs = std::clamp(static_cast<float>(gpuMs), 0.01f, 80.0f);
        gpuQueueEmaMs_ = (gpuQueueEmaMs_ <= 0.0f) ? execMs : (gpuQueueEmaMs_ * 0.85f + execMs * 0.15f);
        const uint64_t gpuExecUs = std::min<uint64_t>(elapsedUs, static_cast<uint64_t>(std::llround(gpuMs * 1000.0)));
        gpuDoneUs = pendingLatSample_.submitUs + gpuExecUs;
    }
    else if (waitedOnPreviousFence && pendingLatSample_.fenceValue == fenceValue_)
    {
        const float execMs = std::clamp(static_cast<float>(elapsedUs) / 1000.0f, 0.2f, 80.0f);
        gpuQueueEmaMs_ = (gpuQueueEmaMs_ <= 0.0f) ? execMs : (gpuQueueEmaMs_ * 0.85f + execMs * 0.15f);
    }
    else
    {
        const uint64_t estExecUs = (gpuQueueEmaMs_ > 0.1f)
                                       ? std::min<uint64_t>(elapsedUs, static_cast<uint64_t>(gpuQueueEmaMs_ * 1000.0f))
                                       : (elapsedUs / 2ull);
        gpuDoneUs = pendingLatSample_.submitUs + estExecUs;
    }

    if (pendingLatSample_.hasMotion)
    {
        const float nativeMs = std::clamp(static_cast<float>(gpuDoneUs > pendingLatSample_.anchorMouseUs
                                                                 ? gpuDoneUs - pendingLatSample_.anchorMouseUs
                                                                 : 0ull) /
                                              1000.0f,
                                          0.0f, 200.0f);
        const float warpMs = std::clamp(static_cast<float>(gpuDoneUs > pendingLatSample_.effectiveUsedUs
                                                               ? gpuDoneUs - pendingLatSample_.effectiveUsedUs
                                                               : 0ull) /
                                            1000.0f,
                                        0.0f, nativeMs);
        nativeLatencyEmaMs_ =
            (nativeLatencyEmaMs_ <= 0.0f) ? nativeMs : (nativeLatencyEmaMs_ * 0.88f + nativeMs * 0.12f);
        turnLatencyEmaMs_ = (turnLatencyEmaMs_ <= 0.0f) ? warpMs : (turnLatencyEmaMs_ * 0.88f + warpMs * 0.12f);
        status_.nativeTurnLatencyMs = nativeLatencyEmaMs_;
        status_.turnLatencyMs = turnLatencyEmaMs_;
    }
    pendingLatSample_.valid = false;
}

void FrameWarpEngine::submitMvProbeOnly(ID3D12CommandQueue* queue, int depthSlot, bool depthFromUpscaler, int mvSlot)
{
    if (!initialized_.load(std::memory_order_relaxed) || deviceLost_ || !queue || !fence_ || mvSlot < 0 ||
        mvRing_[mvSlot].probed || !cmdList_ || !mvProbePso_ || !mvProbeRootSig_ || !auxHeap_)
        return;

    const uint32_t presentSlotIdx = static_cast<uint32_t>(presentCount_ % kPresentSlots);
    FrameSlot& slot = slots_[presentSlotIdx];
    if (!slot.alloc || !slot.mvProbeReadback || !slot.mvProbeMap)
        return;

    bool needWait = false;
    if (fence_ && fenceValue_ > 0ull)
    {
        const UINT64 completed = fence_->GetCompletedValue();
        if (d3d12::isDeviceRemovedFence(completed))
        {
            markDeviceLost("D3D12 device removed (fence sentinel)");
            return;
        }
        needWait = (completed < fenceValue_);
    }
    if (needWait && !waitForGpuFence(fenceValue_, 100u))
        return;

    completePendingLatencySample(needWait);
    processCompletedMvProbes();
    flushRetiredResources(false);
    if (deviceLost_)
        return;

    if (FAILED(slot.alloc->Reset()) || FAILED(cmdList_->Reset(slot.alloc, nullptr)))
        return;

    const bool didDepthExtract = dispatchDepthExtractPass(presentSlotIdx, depthSlot, depthFromUpscaler);
    const bool submitted = dispatchMvProbePass(presentSlotIdx, depthSlot, depthFromUpscaler, mvSlot, true);
    if (FAILED(cmdList_->Close()) || !submitted)
        return;

    ID3D12CommandList* lists[] = { cmdList_ };
    queue->ExecuteCommandLists(1, lists);
    const uint64_t nextFence = fenceValue_ + 1ull;
    const HRESULT sigHr = queue->Signal(fence_, nextFence);
    if (FAILED(sigHr))
    {
        markDeviceLost("D3D12 queue->Signal failed during MV probe");
        return;
    }
    fenceValue_ = nextFence;
    slot.fenceValue = nextFence;
    if (didDepthExtract && depthSlot >= 0)
        depthSnapshotAt(depthSlot, depthFromUpscaler).extracted = true;
    slot.mvProbeFenceValue = nextFence;
    slot.mvProbePending = true;
    mvRing_[mvSlot].probed = true;
}

bool FrameWarpEngine::onBeforePresent(ID3D12CommandQueue* queue, ID3D12Resource* backbuffer, uint32_t frameId)
{
    std::scoped_lock lock(stateMutex_);
    ++presentCount_;
    flushRetiredResources(false);
    completePendingLatencySample(false);
    processCompletedMvProbes();

    status_.warpedThisFrame = false;
    status_.hudlessActive = false;
    status_.temporalHudActive = false;
    status_.gunMaskActive = false;
    status_.charMaskActive = false;
    status_.edgeBlurActive = false;
    status_.mirrorEdgePadActive = false;
    status_.usingDepthSnapshot = false;
    status_.usingUniversalCamera = false;
    status_.hasMotionVectors = false;
    status_.drawAheadActive = false;
    status_.hasCamera = false;
    status_.hasDepth = false;
    status_.hasPresentMarkers = false;
    status_.detectedPivotMeters = cameraTracker_.estimatedPivotDistance();

    if (!initialized_.load(std::memory_order_relaxed) || !status_.ngxReady || deviceLost_)
    {
        recordWarpSkip(status_, WarpPauseReason::NgxUnavailable, WarpSkipBucket::Other);
        return false;
    }

    if (!config_.enabled)
    {
        const uint32_t effectiveFrameId = hasPresentingFrameId_ ? presentingFrameId_ : frameId;
        CameraConstants cam {};
        bool exact = false;
        if (cameraTracker_.findCamera(effectiveFrameId, cam, &exact))
        {
            uint64_t simUs = 0;
            uint64_t anchorUs = cam.timestampUs;
            if (cameraTracker_.findSimulationStart(cam.frameId, simUs))
                anchorUs = simUs;
            const uint64_t nowUs = RawMouseInput::nowUs();
            if (nowUs > anchorUs && (nowUs - anchorUs) <= 150000ull)
            {
                const float ageMs = static_cast<float>(nowUs - anchorUs) / 1000.0f;
                status_.lastAnchorAgeMs = ageMs;
                const float sampleMs = std::clamp(ageMs + gpuQueueEmaMs_, 0.0f, 200.0f);
                nativeLatencyEmaMs_ =
                    (nativeLatencyEmaMs_ <= 0.0f) ? sampleMs : (nativeLatencyEmaMs_ * 0.88f + sampleMs * 0.12f);
                status_.nativeTurnLatencyMs = nativeLatencyEmaMs_;
                status_.turnLatencyMs = nativeLatencyEmaMs_;
            }
        }
        temporalHud_.reset();
        setTaggedResource(taggedDepth_, nullptr);
        setTaggedResource(taggedHudless_, nullptr);
        hasTaggedDepthFrameId_ = false;
        hasTaggedHudlessFrameId_ = false;
        {
            std::scoped_lock daLock(drawAheadMutex_);
            drawAheadState_.paused = true;
            drawAheadState_.share = 0.0f;
        }
        recordWarpSkip(status_, WarpPauseReason::Disabled, WarpSkipBucket::Disabled);
        return false;
    }

    if (!queue || !backbuffer)
    {
        recordWarpSkip(status_, WarpPauseReason::NoCameraConstants, WarpSkipBucket::Other);
        return false;
    }

    const uint64_t presentNowUs = RawMouseInput::nowUs();
    const bool streamlineCamFresh = isTimestampFreshUs(hasSeenStreamlineCam_, lastStreamlineCamUs_, presentNowUs);
    const bool streamlineMarkersFresh = isTimestampFreshUs(hasPresentingFrameId_, lastPresentStartUs_, presentNowUs);
    const bool streamlineDepthFresh = isTimestampFreshUs(hasSeenStreamlineDepth_, lastStreamlineDepthUs_, presentNowUs);
    const bool upscalerDepthFresh = isTimestampFreshUs(lastUpscalerDepthSlot_ >= 0, lastUpscalerDepthUs_, presentNowUs);
    status_.hasPresentMarkers = streamlineMarkersFresh;

    const bool useUniversalPath =
        (config_.cameraSource == CameraSourceMode::Universal) ||
        (config_.cameraSource == CameraSourceMode::Auto &&
         !shouldPreferStreamlineAuto(streamlineCamFresh, streamlineMarkersFresh,
                                     streamlineDepthFresh || upscalerDepthFresh, latestUpscalerCam_.valid));
    status_.usingUniversalCamera = useUniversalPath;
    status_.hasCamera = useUniversalPath ? latestUpscalerCam_.valid : streamlineCamFresh;
    status_.hasDepth = useUniversalPath ? upscalerDepthFresh
                                        : ((streamlineDepthFresh && (lastDepthSlot_ >= 0 || taggedDepth_ != nullptr)) ||
                                           upscalerDepthFresh);

    const uint32_t effectiveFrameId = hasPresentingFrameId_ ? presentingFrameId_ : frameId;

    CameraConstants renderedCam {};
    if (useUniversalPath)
    {
        if (!latestUpscalerCam_.valid)
        {
            recordWarpSkip(status_, WarpPauseReason::NoCameraConstants, WarpSkipBucket::Camera);
            return false;
        }
        renderedCam = latestUpscalerCam_;
        if (config_.manualFovDeg >= 20.0f && config_.manualFovDeg <= 140.0f)
        {
            const float manualFovRad = math::degToRad(config_.manualFovDeg);
            if (std::fabs(manualFovRad - renderedCam.fovYRad) > 1e-3f)
            {
                renderedCam = math::buildViewSpaceCamera(renderedCam.frameId, manualFovRad, renderedCam.aspectRatio,
                                                         renderedCam.nearPlane, renderedCam.farPlane,
                                                         renderedCam.depthInverted, renderedCam.timestampUs);
            }
        }
    }
    else
    {
        if (!streamlineMarkersFresh)
        {
            status_.hasDepth =
                (streamlineDepthFresh && (lastDepthSlot_ >= 0 || taggedDepth_ != nullptr)) || upscalerDepthFresh;
            recordWarpSkip(status_, WarpPauseReason::NoPresentMarkers, WarpSkipBucket::NoMarker);
            return false;
        }

        bool exactCamMatch = false;
        if (!cameraTracker_.findCamera(presentingFrameId_, renderedCam, &exactCamMatch) || !exactCamMatch)
        {
            recordWarpSkip(status_, WarpPauseReason::NoCameraConstants, WarpSkipBucket::Camera);
            return false;
        }
    }

    const bool liveMouse = liveMouseActive_.load(std::memory_order_acquire);
    status_.liveMouseActive = liveMouse;

    CameraConstants latestCam = renderedCam;
    if (!useUniversalPath)
        cameraTracker_.latestCamera(latestCam);
    const uint32_t cadenceFrameId = (!useUniversalPath) ? presentingFrameId_ : latestCam.frameId;
    const bool hostFgActive = hostFgActive_.load(std::memory_order_acquire);
    FgPresentPhase fgPhase =
        useUniversalPath ? FgPresentPhase {}
                         : fgCadence_.observePresent(cadenceFrameId, presentNowUs, config_.fgTimingMode, hostFgActive);
    if (useUniversalPath)
    {
        fgPhase.multiplier = 1u;
        fgPhase.isSteady = true;
    }
    status_.detectedFgMultiplier = useUniversalPath ? 1u : fgPhase.multiplier;
    status_.fgBaseMs = static_cast<float>(fgCadence_.baseFrameIntervalUs()) / 1000.0f;
    status_.fgSpanMs = static_cast<float>(fgCadence_.cycleSpanUs()) / 1000.0f;
    status_.lastEarlierMs = static_cast<float>(fgPhase.targetEarlierUs) / 1000.0f;

    if (!useUniversalPath && fgPhase.overflow)
    {
        recordWarpSkip(status_, WarpPauseReason::NoCameraConstants, WarpSkipBucket::Overflow);
        return false;
    }

    // Apply continuous spaced-present marker jitter offset (-1 / 0 / +1) in Streamline mode.
    uint32_t targetFrameId = useUniversalPath ? renderedCam.frameId : effectiveFrameId;
    if (!useUniversalPath)
    {
        if (fgPhase.frameOffset < 0 && effectiveFrameId > 0)
            targetFrameId = effectiveFrameId - 1u;
        else if (fgPhase.frameOffset > 0)
            targetFrameId = effectiveFrameId + 1u;

        if (targetFrameId != effectiveFrameId)
        {
            CameraConstants shiftedCam {};
            bool shiftedExact = false;
            if (cameraTracker_.findCamera(targetFrameId, shiftedCam, &shiftedExact) && shiftedExact)
                renderedCam = shiftedCam;
            else
                targetFrameId = effectiveFrameId;
        }
    }

    // Pick a frame-matched depth snapshot. Never read live game depth while FG is active.
    ID3D12Resource* depthTex = nullptr;
    int depthSlot = -1;
    bool depthFromUpscaler = false;
    uint32_t depthW = 0;
    uint32_t depthH = 0;
    bool usingLiveDepth = false;

    const auto isDepthSlotUsable = [this](int slotIdx, bool fromUpscaler) -> bool
    {
        if (slotIdx < 0 || slotIdx >= static_cast<int>(kSnapshotSlots))
            return false;
        const DepthSnapshot& d = depthSnapshotAt(slotIdx, fromUpscaler);
        return d.valid && d.tex && (!d.needsExtract || (depthExtractPso_ && depthExtractRootSig_ && auxHeap_));
    };

    const uint32_t snapSlot = targetFrameId % kSnapshotSlots;
    if (useUniversalPath)
    {
        if (upscalerDepthFresh)
        {
            if (isDepthSlotUsable(static_cast<int>(snapSlot), true) &&
                upscalerDepthRing_[snapSlot].frameId == targetFrameId)
            {
                depthSlot = static_cast<int>(snapSlot);
                depthFromUpscaler = true;
            }
            else if (isDepthSlotUsable(lastUpscalerDepthSlot_, true))
            {
                depthSlot = lastUpscalerDepthSlot_;
                depthFromUpscaler = true;
            }
        }
    }
    else
    {
        if (!streamlineDepthFresh && upscalerDepthFresh && isDepthSlotUsable(lastUpscalerDepthSlot_, true))
        {
            depthSlot = lastUpscalerDepthSlot_;
            depthFromUpscaler = true;
        }
        else if (streamlineDepthFresh && isDepthSlotUsable(static_cast<int>(snapSlot), false) &&
                 depthRing_[snapSlot].frameId == targetFrameId)
        {
            depthSlot = static_cast<int>(snapSlot);
            depthFromUpscaler = false;
        }
        else if (streamlineDepthFresh && isDepthSlotUsable(lastDepthSlot_, false))
        {
            depthSlot = lastDepthSlot_;
            depthFromUpscaler = false;
        }
    }

    int mvSlot = -1;
    if (useUniversalPath)
    {
        if (mvRing_[snapSlot].valid && mvRing_[snapSlot].frameId == targetFrameId && mvRing_[snapSlot].tex)
            mvSlot = static_cast<int>(snapSlot);
        else if (lastUpscalerMvSlot_ >= 0 && mvRing_[lastUpscalerMvSlot_].valid && mvRing_[lastUpscalerMvSlot_].tex)
            mvSlot = lastUpscalerMvSlot_;
        status_.hasMotionVectors = (mvSlot >= 0);
    }
    else if (!config_.thirdPersonCharMask)
    {
        lastUpscalerMvSlot_ = -1;
    }

    if (depthSlot >= 0)
    {
        const DepthSnapshot& d = depthSnapshotAt(depthSlot, depthFromUpscaler);
        depthTex = d.tex;
        depthW = d.depthW;
        depthH = d.depthH;
        status_.usingDepthSnapshot = true;
    }
    else if (!useUniversalPath && fgPhase.multiplier == 1u && !hostFgActive && streamlineDepthFresh && taggedDepth_ &&
             hasTaggedDepthFrameId_ && taggedDepthFrameId_ == targetFrameId &&
             d3d12::isUsableLiveDepthResource(taggedDepth_))
    {
        depthTex = taggedDepth_;
        depthW = taggedDepthW_;
        depthH = taggedDepthH_;
        usingLiveDepth = true;
    }

    status_.hasDepth = (depthTex != nullptr);
    if (!depthTex)
    {
        recordWarpSkip(status_, WarpPauseReason::NoDepthBuffer, WarpSkipBucket::NoDepth);
        return false;
    }

    if (!useUniversalPath)
    {
        const bool fgActive = (fgPhase.multiplier > 1u) || hostFgActive;
        const WarpPauseReason fgGate =
            evaluateFgWarpGate(fgActive, config_.autoSensitivity, cameraTracker_.isYawTrusted(),
                               cameraTracker_.isPitchTrusted(), liveMouse);
        if (fgGate == WarpPauseReason::NoLiveMouse)
        {
            recordWarpSkip(status_, WarpPauseReason::NoLiveMouse, WarpSkipBucket::NoLiveMouse);
            return false;
        }
        if (fgGate == WarpPauseReason::CalibratingSensitivity)
        {
            recordWarpSkip(status_, WarpPauseReason::CalibratingSensitivity, WarpSkipBucket::Calibrating);
            return false;
        }
    }

    const CameraConstants anchorCam = renderedCam;
    CameraConstants sourceCam = renderedCam;
    if (fgPhase.isGenerated)
    {
        if (!liveMouse)
        {
            recordWarpSkip(status_, WarpPauseReason::NoLiveMouse, WarpSkipBucket::NoLiveMouse);
            return false;
        }

        CameraConstants prevCam {};
        CameraConstants curCam {};
        if (!cameraTracker_.findCameraPair(targetFrameId, prevCam, curCam))
        {
            recordWarpSkip(status_, WarpPauseReason::NoCameraConstants, WarpSkipBucket::Camera);
            return false;
        }

        const float fwdDot = math::vec3Dot(math::vec3Normalize(prevCam.fwd), math::vec3Normalize(curCam.fwd));
        if (fwdDot <= 0.8f)
        {
            recordWarpSkip(status_, WarpPauseReason::NoCameraConstants, WarpSkipBucket::Camera);
            return false;
        }

        sourceCam = interpolateCamera(prevCam, curCam, fgPhase.phaseT);
    }

    // Determine anchor mouse totals and floored target mouse totals.
    uint64_t anchorMouseUs = anchorCam.timestampUs;
    int64_t anchorMouseX = 0;
    int64_t anchorMouseY = 0;
    uint64_t anchorMouseSeq = 0;
    uint64_t anchorTravelX = 0;
    uint64_t anchorTravelY = 0;
    bool haveAnchorMouse = false;
    {
        uint64_t simUs = 0;
        int64_t simMx = 0;
        int64_t simMy = 0;
        uint64_t simSeq = 0;
        uint64_t simTrvX = 0;
        uint64_t simTrvY = 0;
        bool simHasM = false;
        if (cameraTracker_.findSimulationStart(anchorCam.frameId, simUs, &simMx, &simMy, &simHasM, &simSeq, &simTrvX,
                                               &simTrvY))
        {
            anchorMouseUs = simUs;
            if (simHasM)
            {
                anchorMouseX = simMx;
                anchorMouseY = simMy;
                anchorMouseSeq = simSeq;
                anchorTravelX = simTrvX;
                anchorTravelY = simTrvY;
                haveAnchorMouse = true;
            }
        }
        else if (useUniversalPath && hasUpscalerAnchor_)
        {
            anchorMouseUs = upscalerAnchorUs_;
            anchorMouseX = upscalerAnchorMouseX_;
            anchorMouseY = upscalerAnchorMouseY_;
            anchorMouseSeq = upscalerAnchorMouseSeq_;
            anchorTravelX = upscalerAnchorTravelX_;
            anchorTravelY = upscalerAnchorTravelY_;
            haveAnchorMouse = true;
        }
    }

    uint64_t floorSeq = anchorMouseSeq;
    uint64_t floorUs = anchorMouseUs;
    if (haveAnchorMouse)
    {
        if (presentNowUs > anchorMouseUs && (presentNowUs - anchorMouseUs) > 150000ull)
        {
            recordWarpSkip(status_, WarpPauseReason::NoCameraConstants, WarpSkipBucket::Camera);
            return false;
        }

        if (fgPhase.isGenerated && targetFrameId > 0)
        {
            uint64_t prevSimUs = 0;
            int64_t prevMx = 0;
            int64_t prevMy = 0;
            uint64_t prevSeq = 0;
            bool prevHasM = false;
            if (cameraTracker_.findSimulationStart(targetFrameId - 1u, prevSimUs, &prevMx, &prevMy, &prevHasM,
                                                   &prevSeq) &&
                prevHasM && prevSeq <= anchorMouseSeq && prevSimUs <= anchorMouseUs)
            {
                floorSeq = prevSeq;
                floorUs = prevSimUs + ((anchorMouseUs - prevSimUs) * static_cast<uint64_t>(fgPhase.subIndex + 1u)) /
                                          static_cast<uint64_t>(fgPhase.multiplier);
            }
        }
    }

    status_.lastAnchorAgeMs =
        (presentNowUs > anchorMouseUs) ? static_cast<float>(presentNowUs - anchorMouseUs) / 1000.0f : 0.0f;

    const uint64_t inputDelayUs = static_cast<uint64_t>(std::clamp(config_.inputDelayMs, 0.0f, 30.0f) * 1000.0f);
    const auto computeAnchorDelta =
        [&](uint64_t nowUs, int32_t& outDx, int32_t& outDy, uint64_t* outEndUs, float* outReversalScale)
    {
        const uint64_t totalBackUs = fgPhase.targetEarlierUs + inputDelayUs;
        uint64_t endUs = (nowUs > totalBackUs) ? (nowUs - totalBackUs) : nowUs;
        int64_t targetX = 0;
        int64_t targetY = 0;
        float revScale = 1.0f;
        if (haveAnchorMouse)
        {
            if (endUs < floorUs)
                endUs = floorUs;
            uint64_t targetTravelX = 0;
            uint64_t targetTravelY = 0;
            rawInput_.ring().totalsAndTravelAt(endUs, floorSeq, targetX, targetY, targetTravelX, targetTravelY);
            outDx = static_cast<int32_t>(targetX - anchorMouseX);
            outDy = static_cast<int32_t>(targetY - anchorMouseY);
            if (targetTravelX >= anchorTravelX && targetTravelY >= anchorTravelY)
            {
                const double trvMag = std::hypot(static_cast<double>(targetTravelX - anchorTravelX),
                                                 static_cast<double>(targetTravelY - anchorTravelY));
                const double netMag = std::hypot(static_cast<double>(outDx), static_cast<double>(outDy));
                if (trvMag > netMag + 4.0)
                    revScale = std::clamp(static_cast<float>(netMag / (std::max) (1.0, trvMag)), 0.35f, 1.0f);
            }
        }
        else
        {
            const uint64_t startUs =
                CameraTracker::clampMouseWindowStartUs(anchorMouseUs, endUs, config_.maxMouseWindowMs);
            int64_t fallbackAnchorX = 0;
            int64_t fallbackAnchorY = 0;
            rawInput_.ring().totalsAt(startUs, 0, fallbackAnchorX, fallbackAnchorY);
            rawInput_.ring().totalsAt(endUs, 0, targetX, targetY);
            outDx = static_cast<int32_t>(targetX - fallbackAnchorX);
            outDy = static_cast<int32_t>(targetY - fallbackAnchorY);
        }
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

    const auto buildEffectiveConfig = [&](uint32_t padPxForCap, uint32_t widthForCap,
                                          bool mirrorPadActive) -> WarpConfig
    {
        WarpConfig eff = config_;
        const bool fgActive = (fgPhase.multiplier > 1u) || hostFgActive;
        if (fgActive)
        {
            const float tanX =
                (std::isfinite(sourceCam.viewToClip.m[0]) && std::fabs(sourceCam.viewToClip.m[0]) > 1e-4f)
                    ? (1.0f / std::fabs(sourceCam.viewToClip.m[0]))
                    : (std::tan(sourceCam.fovYRad * 0.5f) * sourceCam.aspectRatio);
            const float tanY =
                (std::isfinite(sourceCam.viewToClip.m[5]) && std::fabs(sourceCam.viewToClip.m[5]) > 1e-4f)
                    ? (1.0f / std::fabs(sourceCam.viewToClip.m[5]))
                    : std::tan(sourceCam.fovYRad * 0.5f);
            const float padBonus =
                (mirrorPadActive && widthForCap > 0u)
                    ? (std::min) (0.06f, static_cast<float>(padPxForCap) / static_cast<float>(widthForCap))
                    : 0.0f;
            const float edgeFraction = 0.06f + 0.5f * std::clamp(config_.overscanZoomIn, 0.0f, 0.25f) + padBonus;
            const float fgEdgeCapDeg =
                (std::min) (math::edgeBudgetAngleDeg(tanX, edgeFraction), math::edgeBudgetAngleDeg(tanY, edgeFraction));
            if (fgEdgeCapDeg > 0.5f)
                eff.maxAngleDeg = (std::min) (eff.maxAngleDeg, fgEdgeCapDeg);
        }
        return eff;
    };

    const WarpConfig preEffectiveCfg = buildEffectiveConfig(0u, 0u, false);

    CameraConstants targetCam {};
    float yawDeltaDeg = 0.0f;
    float pitchDeltaDeg = 0.0f;
    WarpPauseReason pauseReason = WarpPauseReason::None;
    if (!cameraTracker_.computeTargetCameraFromAnchor(sourceCam, anchorCam, anchorDx, anchorDy, preEffectiveCfg,
                                                      targetCam, yawDeltaDeg, pitchDeltaDeg, pauseReason,
                                                      reversalScale))
    {
        if (pauseReason == WarpPauseReason::CameraStillDuringMouse)
        {
            temporalHud_.reset();
            if (useUniversalPath && mvSlot >= 0)
                submitMvProbeOnly(queue, depthSlot, depthFromUpscaler, mvSlot);
        }
        {
            std::scoped_lock daLock(drawAheadMutex_);
            drawAheadState_.paused = true;
        }
        WarpSkipBucket bucket = WarpSkipBucket::Other;
        switch (pauseReason)
        {
        case WarpPauseReason::CameraStillDuringMouse:
            bucket = WarpSkipBucket::Still;
            break;
        case WarpPauseReason::CalibratingSensitivity:
            bucket = WarpSkipBucket::Calibrating;
            break;
        case WarpPauseReason::Disabled:
            bucket = WarpSkipBucket::Disabled;
            break;
        case WarpPauseReason::NoCameraConstants:
            bucket = WarpSkipBucket::Camera;
            break;
        default:
            bucket = WarpSkipBucket::Other;
            break;
        }
        recordWarpSkip(status_, pauseReason, bucket);
        return false;
    }

    // Use camera-centered worldToView (pos = {0, 0, 0}) for both rendered and target
    // to preserve FP32 precision in large worlds (e.g. Night City) and avoid translation erosion.
    const Vec3 zeroPos { 0.0f, 0.0f, 0.0f };
    const Mat4 centeredRenderedW2V = math::buildWorldToView(zeroPos, sourceCam.right, sourceCam.up, sourceCam.fwd);
    Mat4 centeredTargetW2V = math::buildWorldToView(zeroPos, targetCam.right, targetCam.up, targetCam.fwd);
    Mat4 targetProj = math::applyProjectionZoom(targetCam.viewToClip, config_.overscanZoomIn, config_.debugZoomOut);

    float matrixPayload[32] {};
    if (!math::buildLatewarpMatrixBuffer(matrixPayload, centeredTargetW2V, targetProj, centeredRenderedW2V,
                                         sourceCam.viewToClip))
    {
        recordWarpSkip(status_, WarpPauseReason::InvalidMatrix, WarpSkipBucket::Other);
        return false;
    }

    const D3D12_RESOURCE_DESC bbDesc = backbuffer->GetDesc();
    const uint32_t width = static_cast<uint32_t>(bbDesc.Width);
    const uint32_t height = static_cast<uint32_t>(bbDesc.Height);
    const DXGI_FORMAT bbComparableFmt = d3d12::makeReadableColorFormat(bbDesc.Format);
    if (width == 0 || height == 0)
    {
        recordWarpSkip(status_, WarpPauseReason::None, WarpSkipBucket::Other);
        return false;
    }

    const uint32_t presentSlotIdx = static_cast<uint32_t>(presentCount_ % kPresentSlots);
    FrameSlot& slot = slots_[presentSlotIdx];
    if (!fence_)
    {
        recordWarpSkip(status_, WarpPauseReason::NgxUnavailable, WarpSkipBucket::Other);
        return false;
    }

    // Serialize access to shared GPU textures, Latewarp's single feature handle (including
    // safe releaseFeature() on resize/mirror-pad changes), and post-wait fresh mouse sampling.
    bool needWait = false;
    if (fenceValue_ > 0ull)
    {
        const UINT64 completed = fence_->GetCompletedValue();
        if (d3d12::isDeviceRemovedFence(completed))
        {
            markDeviceLost("D3D12 device removed (fence sentinel)");
            recordWarpSkip(status_, WarpPauseReason::NgxUnavailable, WarpSkipBucket::Other);
            return false;
        }
        needWait = (completed < fenceValue_);
    }
    if (needWait && !waitForGpuFence(fenceValue_, 100u))
    {
        if (deviceLost_)
        {
            recordWarpSkip(status_, WarpPauseReason::NgxUnavailable, WarpSkipBucket::Other);
            return false;
        }
        logMessage(LogLevel::Warn, "GPU fence wait timed out; skipping frame to avoid overwriting in-flight work");
        recordWarpSkip(status_, WarpPauseReason::None, WarpSkipBucket::Fence);
        return false;
    }
    completePendingLatencySample(needWait);
    processCompletedMvProbes();
    flushRetiredResources(false);
    if (deviceLost_)
    {
        recordWarpSkip(status_, WarpPauseReason::NgxUnavailable, WarpSkipBucket::Other);
        return false;
    }

    if (!ensureTextures(width, height, static_cast<uint32_t>(bbDesc.Format)))
    {
        recordWarpSkip(status_, WarpPauseReason::None, WarpSkipBucket::Other);
        return false;
    }

    if (FAILED(slot.alloc->Reset()) || FAILED(cmdList_->Reset(slot.alloc, nullptr)))
    {
        recordWarpSkip(status_, WarpPauseReason::None, WarpSkipBucket::Other);
        return false;
    }

    UINT64 timestampFreqHz = 0ull;
    const bool canQueryTimestamps = timestampQueryHeap_ && timestampReadback_ && timestampMap_ &&
                                    SUCCEEDED(queue->GetTimestampFrequency(&timestampFreqHz)) &&
                                    timestampFreqHz != 0ull && timestampFreqHz != UINT64_MAX;
    const uint32_t tsBase = slot.timestampBaseIndex;
    if (canQueryTimestamps)
        cmdList_->EndQuery(timestampQueryHeap_, D3D12_QUERY_TYPE_TIMESTAMP, tsBase);

    bool nextUiMaskInSrvState = uiMaskInSrvState_;

    // Copy rendered backbuffer into colourCopy_ for Latewarp SRV input.
    d3d12::pushTransition(cmdList_, backbuffer, D3D12_RESOURCE_STATE_PRESENT, D3D12_RESOURCE_STATE_COPY_SOURCE);
    cmdList_->CopyResource(colourCopy_, backbuffer);
    d3d12::pushTransition(cmdList_, colourCopy_, D3D12_RESOURCE_STATE_COPY_DEST,
                          D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

    // Extract plane 0 (depth) from packed depth-stencil snapshots into clean R32_FLOAT.
    const bool didDepthExtract = dispatchDepthExtractPass(presentSlotIdx, depthSlot, depthFromUpscaler);

    bool depthInverted = sourceCam.depthInverted;
    if (config_.depthInvertedOverride == DepthInversionOverride::ForceNormal)
        depthInverted = false;
    else if (config_.depthInvertedOverride == DepthInversionOverride::ForceInverted)
        depthInverted = true;

    // HUD separation: strictly steady 1x mode with exact targetFrameId match and no stale fallback.
    ID3D12Resource* colourForWarp = colourCopy_;
    const bool useHudPairThisFrame =
        dispatchHudCoverPass(presentSlotIdx, width, height, static_cast<uint32_t>(bbComparableFmt), targetFrameId,
                             snapSlot, hostFgActive, fgPhase, colourForWarp, nextUiMaskInSrvState);

    // NoWarpMask: temporal static-HUD lock (unioned with optional gun mask) or standalone gun mask.
    ID3D12Resource* noWarpMaskForEval = nullptr;
    uint32_t maskW = 0;
    uint32_t maskH = 0;
    bool updatePrevBackbuffer = false;
    uint32_t nextTemporalPing = temporalHudPing_;
    dispatchNoWarpMaskPass(presentSlotIdx, width, height, static_cast<uint32_t>(bbDesc.Format),
                           static_cast<uint32_t>(bbComparableFmt), targetFrameId, depthSlot, depthFromUpscaler, depthW,
                           depthH, depthInverted, streamlineDepthFresh, useUniversalPath, hostFgActive,
                           useHudPairThisFrame, fgPhase, sourceCam, noWarpMaskForEval, maskW, maskH,
                           updatePrevBackbuffer, nextTemporalPing);

    // Third-person character protection mask (depth silhouette + optional MV residual).
    dispatchCharacterMaskPass(presentSlotIdx, targetFrameId, depthSlot, depthFromUpscaler, mvSlot, depthTex, depthW,
                              depthH, hostFgActive, fgPhase, sourceCam, noWarpMaskForEval, maskW, maskH);

    // Lightweight 8x8 motion-vector camera probe in Universal mode.
    const bool submitMvProbe =
        dispatchMvProbePass(presentSlotIdx, depthSlot, depthFromUpscaler, mvSlot, useUniversalPath);

    const uint32_t padPx = std::min<uint32_t>((config_.mirrorEdgePadPx + 7u) & ~7u, 128u);
    if (padPx == 0u)
        retireMirrorPadTextures();

    const DepthSnapshot* activeDepthSnap = (depthSlot >= 0) ? &depthSnapshotAt(depthSlot, depthFromUpscaler) : nullptr;
    const bool canMirrorPad = padPx > 0u && mirrorPadRgbaPso_ && mirrorPadRgbaRootSig_ && mirrorPadRPso_ &&
                              mirrorPadRRootSig_ && auxHeap_ && activeDepthSnap != nullptr &&
                              (activeDepthSnap->format == static_cast<uint32_t>(DXGI_FORMAT_R32_FLOAT) ||
                               activeDepthSnap->format == static_cast<uint32_t>(DXGI_FORMAT_R16_UNORM));
    const uint32_t depthSubW =
        activeDepthSnap ? ((depthW > 0u && depthW <= activeDepthSnap->width) ? depthW : activeDepthSnap->width) : 0u;
    const uint32_t depthSubH =
        activeDepthSnap ? ((depthH > 0u && depthH <= activeDepthSnap->height) ? depthH : activeDepthSnap->height) : 0u;
    const bool useMirrorPad =
        canMirrorPad && ensureMirrorPadTextures(width, height, padPx, static_cast<uint32_t>(bbDesc.Format), depthSubW,
                                                depthSubH, useHudPairThisFrame, noWarpMaskForEval != nullptr);

    const math::MirrorPadLayout padLayout =
        useMirrorPad ? math::computeMirrorPadLayout(width, height, padPx, depthSubW, depthSubH)
                     : math::MirrorPadLayout {};

    Mat4 renderedProjForWarp = sourceCam.viewToClip;
    Mat4 targetProjForWarp = targetProj;
    const float invPadScaleX = useMirrorPad ? padLayout.invScaleX : 1.0f;
    const float invPadScaleY = useMirrorPad ? padLayout.invScaleY : 1.0f;
    if (useMirrorPad)
    {
        renderedProjForWarp.m[0] *= invPadScaleX;
        renderedProjForWarp.m[5] *= invPadScaleY;
    }

    // Refresh pending mouse delta right before submitting EvaluateFeature, using the same
    // anchor baseline and floorSeq/floorUs so generated and real frames stay locked together.
    const WarpConfig postEffectiveCfg = buildEffectiveConfig(padPx, width, useMirrorPad);
    const float orbitMeters = (config_.thirdPersonCharMask && status_.charMaskActive)
                                  ? ((config_.thirdPersonPivotMeters > 0.35f)
                                         ? config_.thirdPersonPivotMeters
                                         : ((!useUniversalPath && cameraTracker_.pivotSampleCount() >= 5u &&
                                             cameraTracker_.estimatedPivotDistance() > 0.35f)
                                                ? cameraTracker_.estimatedPivotDistance()
                                                : 0.0f))
                                  : 0.0f;
    computeAnchorDelta(RawMouseInput::nowUs(), anchorDx, anchorDy, &finalEndUs, &reversalScale);
    const bool refreshedTarget =
        cameraTracker_.computeTargetCameraFromAnchor(sourceCam, anchorCam, anchorDx, anchorDy, postEffectiveCfg,
                                                     targetCam, yawDeltaDeg, pitchDeltaDeg, pauseReason, reversalScale);
    if (refreshedTarget || orbitMeters > 0.0f)
    {
        const Vec3 orbitEyeOffset = math::computeOrbitEyeOffset(sourceCam.fwd, targetCam.fwd, orbitMeters);
        centeredTargetW2V = math::buildWorldToView(orbitEyeOffset, targetCam.right, targetCam.up, targetCam.fwd);
        if (refreshedTarget)
            targetProj = math::applyProjectionZoom(targetCam.viewToClip, config_.overscanZoomIn, config_.debugZoomOut);
    }
    targetProjForWarp = targetProj;
    if (useMirrorPad)
    {
        targetProjForWarp.m[0] *= invPadScaleX;
        targetProjForWarp.m[5] *= invPadScaleY;
    }
    if (!math::buildLatewarpMatrixBuffer(matrixPayload, centeredTargetW2V, targetProjForWarp, centeredRenderedW2V,
                                         renderedProjForWarp))
    {
        d3d12::BarrierBatch<4> restoreBarriers;
        restoreBarriers.transition(cmdList_, backbuffer, D3D12_RESOURCE_STATE_COPY_SOURCE,
                                   D3D12_RESOURCE_STATE_PRESENT);
        restoreBarriers.transition(cmdList_, colourCopy_, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                                   D3D12_RESOURCE_STATE_COPY_DEST);
        restoreBarriers.flush(cmdList_);
        if (updatePrevBackbuffer)
        {
            temporalHud_.reset();
            hasPrevBackbufferFrameId_ = false;
        }
        if (SUCCEEDED(cmdList_->Close()))
        {
            uiMaskInSrvState_ = nextUiMaskInSrvState;
            ID3D12CommandList* lists[] = { cmdList_ };
            queue->ExecuteCommandLists(1, lists);
            const uint64_t nextFence = fenceValue_ + 1ull;
            const HRESULT sigHr = queue->Signal(fence_, nextFence);
            if (FAILED(sigHr))
            {
                markDeviceLost("D3D12 queue->Signal failed after invalid matrix");
            }
            else
            {
                fenceValue_ = nextFence;
                slot.fenceValue = nextFence;
                if (didDepthExtract && depthSlot >= 0)
                    depthSnapshotAt(depthSlot, depthFromUpscaler).extracted = true;
            }
        }
        recordWarpSkip(status_, WarpPauseReason::InvalidMatrix, WarpSkipBucket::Other);
        return false;
    }
    std::memcpy(slot.matrixMap, matrixPayload, sizeof(matrixPayload));

    if (useMirrorPad)
    {
        dispatchMirrorPadPasses(presentSlotIdx, width, height, static_cast<uint32_t>(bbComparableFmt), padLayout.scaleX,
                                padLayout.scaleY, colourForWarp, useHudPairThisFrame, depthSlot, depthFromUpscaler,
                                depthTex, depthSubW, depthSubH, noWarpMaskForEval, maskW, maskH);
    }

    const bool transitionDepth = !useMirrorPad && usingLiveDepth && taggedDepthState_ != UINT32_MAX &&
                                 taggedDepthState_ != 0u &&
                                 (taggedDepthState_ & D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE) == 0u;
    const D3D12_RESOURCE_STATES depthOrigState = static_cast<D3D12_RESOURCE_STATES>(taggedDepthState_);
    if (transitionDepth)
        d3d12::pushTransition(cmdList_, depthTex, depthOrigState, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

    LatewarpInputs inputs {};
    inputs.colour = useMirrorPad ? paddedColourTex_ : colourForWarp;
    inputs.backbuffer = useHudPairThisFrame ? (useMirrorPad ? paddedBackbufferTex_ : colourCopy_) : nullptr;
    inputs.uiColorAlpha = useHudPairThisFrame ? (useMirrorPad ? paddedUiTex_ : uiColorAlphaTex_) : nullptr;
    inputs.depth = useMirrorPad ? paddedDepthTex_ : depthTex;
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
    inputs.renderedWorldToView = centeredRenderedW2V.m;
    inputs.renderedViewToClip = renderedProjForWarp.m;
    inputs.targetWorldToView = centeredTargetW2V.m;
    inputs.targetViewToClip = targetProjForWarp.m;
    inputs.matrixBuffer = slot.matrixBuf;

    const bool evalOk = latewarp_.evaluate(cmdList_, inputs);
    status_.hudlessActive = useHudPairThisFrame;

    if (transitionDepth)
        d3d12::pushTransition(cmdList_, depthTex, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, depthOrigState);

    status_.lastNgxResult = latewarp_.lastResult();
    status_.ngxReady = latewarp_.isReady();
    status_.statusText = latewarp_.status();

    d3d12::BarrierBatch<8> postCopyBarriers;
    if (evalOk)
    {
        if (useMirrorPad)
        {
            d3d12::BarrierBatch<4> preCopyBarriers;
            preCopyBarriers.transition(cmdList_, paddedOutputTex_, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                       D3D12_RESOURCE_STATE_COPY_SOURCE);
            preCopyBarriers.transition(cmdList_, backbuffer, D3D12_RESOURCE_STATE_COPY_SOURCE,
                                       D3D12_RESOURCE_STATE_COPY_DEST);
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
            status_.edgeBlurActive = false;
            status_.mirrorEdgePadActive = true;
        }
        else if (dispatchEdgeBlurPass(presentSlotIdx, backbuffer, width, height, static_cast<uint32_t>(bbDesc.Format),
                                      static_cast<uint32_t>(bbComparableFmt), depthInverted, useHudPairThisFrame,
                                      nextUiMaskInSrvState, noWarpMaskForEval, maskW, maskH))
        {
            status_.edgeBlurActive = true;
        }
        else
        {
            d3d12::BarrierBatch<4> preCopyBarriers;
            preCopyBarriers.transition(cmdList_, outputTex_, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                       D3D12_RESOURCE_STATE_COPY_SOURCE);
            preCopyBarriers.transition(cmdList_, backbuffer, D3D12_RESOURCE_STATE_COPY_SOURCE,
                                       D3D12_RESOURCE_STATE_COPY_DEST);
            preCopyBarriers.flush(cmdList_);
            cmdList_->CopyResource(backbuffer, outputTex_);
            postCopyBarriers.transition(cmdList_, backbuffer, D3D12_RESOURCE_STATE_COPY_DEST,
                                        D3D12_RESOURCE_STATE_PRESENT);
            postCopyBarriers.transition(cmdList_, outputTex_, D3D12_RESOURCE_STATE_COPY_SOURCE,
                                        D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            status_.edgeBlurActive = false;
        }
    }
    else
    {
        postCopyBarriers.transition(cmdList_, backbuffer, D3D12_RESOURCE_STATE_COPY_SOURCE,
                                    D3D12_RESOURCE_STATE_PRESENT);
    }

    const bool resolvedTimestamps = canQueryTimestamps && evalOk;
    if (resolvedTimestamps)
    {
        cmdList_->EndQuery(timestampQueryHeap_, D3D12_QUERY_TYPE_TIMESTAMP, tsBase + 1u);
        cmdList_->ResolveQueryData(timestampQueryHeap_, D3D12_QUERY_TYPE_TIMESTAMP, tsBase, 2u, timestampReadback_,
                                   static_cast<UINT64>(tsBase) * sizeof(uint64_t));
    }

    // Prepare colourCopy_ for next frame's COPY_DEST (and save prevBackbuffer_ if temporal HUD lock ran).
    if (updatePrevBackbuffer && prevBackbuffer_)
    {
        postCopyBarriers.transition(cmdList_, colourCopy_, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                                    D3D12_RESOURCE_STATE_COPY_SOURCE);
        postCopyBarriers.transition(cmdList_, prevBackbuffer_, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                                    D3D12_RESOURCE_STATE_COPY_DEST);
        postCopyBarriers.flush(cmdList_);
        cmdList_->CopyResource(prevBackbuffer_, colourCopy_);
        postCopyBarriers.transition(cmdList_, prevBackbuffer_, D3D12_RESOURCE_STATE_COPY_DEST,
                                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        postCopyBarriers.transition(cmdList_, colourCopy_, D3D12_RESOURCE_STATE_COPY_SOURCE,
                                    D3D12_RESOURCE_STATE_COPY_DEST);
        postCopyBarriers.flush(cmdList_);
    }
    else
    {
        postCopyBarriers.transition(cmdList_, colourCopy_, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                                    D3D12_RESOURCE_STATE_COPY_DEST);
        postCopyBarriers.flush(cmdList_);
    }

    if (FAILED(cmdList_->Close()))
    {
        logMessage(LogLevel::Error, "failed to close Frame Warp command list");
        recordWarpSkip(status_, WarpPauseReason::None, WarpSkipBucket::Other);
        return false;
    }

    // Commit tracked GPU resource states only after the command list closes cleanly.
    uiMaskInSrvState_ = nextUiMaskInSrvState;
    if (updatePrevBackbuffer && prevBackbuffer_)
    {
        temporalHudPing_ = nextTemporalPing;
        prevBackbufferFrameId_ = targetFrameId;
        hasPrevBackbufferFrameId_ = true;
    }

    ID3D12CommandList* lists[] = { cmdList_ };
    queue->ExecuteCommandLists(1, lists);
    const uint64_t nextFence = fenceValue_ + 1ull;
    const HRESULT sigHr = queue->Signal(fence_, nextFence);
    if (FAILED(sigHr))
    {
        markDeviceLost("D3D12 queue->Signal failed");
        recordWarpSkip(status_, WarpPauseReason::NgxUnavailable, WarpSkipBucket::Other);
        return false;
    }
    fenceValue_ = nextFence;
    slot.fenceValue = nextFence;
    if (didDepthExtract && depthSlot >= 0)
        depthSnapshotAt(depthSlot, depthFromUpscaler).extracted = true;
    if (submitMvProbe)
    {
        slot.mvProbeFenceValue = nextFence;
        slot.mvProbePending = true;
        if (mvSlot >= 0)
            mvRing_[mvSlot].probed = true;
    }

    if (!evalOk)
    {
        recordWarpSkip(status_, WarpPauseReason::NgxUnavailable, WarpSkipBucket::Other);
        return false;
    }

    const uint64_t submitDoneUs = RawMouseInput::nowUs();
    const double lr = std::clamp(static_cast<double>(config_.latencyReduction), 0.0, 1.0);
    const uint64_t effectiveUsedUs =
        (finalEndUs > anchorMouseUs)
            ? (anchorMouseUs + static_cast<uint64_t>(static_cast<double>(finalEndUs - anchorMouseUs) * lr))
            : anchorMouseUs;
    if (resolvedTimestamps)
    {
        slot.timestampFreqHz = timestampFreqHz;
        slot.timestampPending = true;
    }
    pendingLatSample_.fenceValue = slot.fenceValue;
    pendingLatSample_.submitUs = submitDoneUs;
    pendingLatSample_.anchorMouseUs = anchorMouseUs;
    pendingLatSample_.effectiveUsedUs = effectiveUsedUs;
    pendingLatSample_.timestampSlot = presentSlotIdx;
    pendingLatSample_.timestampFreqHz = resolvedTimestamps ? timestampFreqHz : 0ull;
    pendingLatSample_.hasTimestamps = resolvedTimestamps;
    pendingLatSample_.hasMotion = haveAnchorMouse && (anchorDx != 0 || anchorDy != 0);
    pendingLatSample_.valid = true;

    status_.pausedReason = WarpPauseReason::None;
    status_.warpedThisFrame = true;
    status_.lastYawDeltaDeg = yawDeltaDeg;
    status_.lastPitchDeltaDeg = pitchDeltaDeg;
    ++status_.warpedFrames;

    {
        std::scoped_lock daLock(drawAheadMutex_);
        drawAheadState_.share = std::clamp(config_.drawAhead, 0.0f, 1.5f);
        drawAheadState_.vertical = config_.drawAheadVertical;
        drawAheadState_.liveMouse = liveMouse;
        drawAheadState_.paused = false;
        drawAheadState_.yawTrusted = cameraTracker_.isYawTrusted();
        drawAheadState_.pitchTrusted = cameraTracker_.isPitchTrusted();
        drawAheadState_.signedYawDegPerCount = cameraTracker_.signedYawDegPerCount();
        drawAheadState_.signedPitchDegPerCount = cameraTracker_.signedPitchDegPerCount();
        drawAheadState_.maxAngleDeg = CameraTracker::effectiveMaxAngleDeg(sourceCam, config_, 1.0f);
        drawAheadState_.reachSec = std::clamp(status_.lastAnchorAgeMs * 0.001f, 0.0f, 0.25f);
        drawAheadState_.inputDelaySec = std::clamp(config_.inputDelayMs, 0.0f, 30.0f) * 0.001f;
        drawAheadState_.lastWarpedUs = submitDoneUs;
        status_.drawAheadLeadX = static_cast<int32_t>(drawAheadLeadX_);
        status_.drawAheadLeadY = static_cast<int32_t>(drawAheadLeadY_);
        status_.drawAheadActive = drawAheadState_.share > 0.0f && (drawAheadLeadX_ != 0 || drawAheadLeadY_ != 0);
    }
    return true;
}

} // namespace reflex2

#endif
