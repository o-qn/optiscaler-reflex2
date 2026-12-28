#include "reflex2/framewarp_engine.h"

#include "reflex2/depth_extract_cs_bytecode.h"
#include "reflex2/edge_blur_cs_bytecode.h"
#include "reflex2/fg_apart_cs_bytecode.h"
#include "reflex2/fg_unhud_cs_bytecode.h"
#include "reflex2/gun_mask_cs_bytecode.h"
#include "reflex2/hud_diff_cs_bytecode.h"
#include "reflex2/math.h"

#ifdef _WIN32

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace reflex2
{

namespace
{

constexpr uint32_t kResourceLifecycleValidUntilPresent = 1u;

// Descriptor layout inside auxHeap_ (46 descriptors total):
//   [0..11]  (4 x 3): COVER         for hudlessRing_[s] (colourCopy_, hudlessRing_[s], uiColorAlphaTex_)
//   [12..23] (4 x 3): APART         for hudlessRing_[s] (colourCopy_, hudlessRing_[s], fgApartTex_)
//   [24..26] (1 x 3): UNHUD                             (colourCopy_, fgApartTex_, fgSceneTex_)
//   [27..34] (4 x 2): MASK          for depthRing_[s]   (depthRing_[s], noWarpMaskTex_)
//   [35..37] (1 x 3): EDGE_BLUR                         (outputTex_, uiColorAlphaTex_, edgeBlurTex_)
//   [38..45] (4 x 2): DEPTH_EXTRACT for depthRing_[s]   (rawTex plane0 SRV, tex R32F UAV)
constexpr uint32_t kCoverBaseDesc = 0u;
constexpr uint32_t kApartBaseDesc = 12u;
constexpr uint32_t kUnhudBaseDesc = 24u;
constexpr uint32_t kMaskBaseDesc = 27u;
constexpr uint32_t kEdgeBlurBaseDesc = 35u;
constexpr uint32_t kDepthExtractBaseDesc = 38u;
constexpr uint32_t kAuxHeapDescriptors = 46u;

template <typename T> void safeRelease(T*& ptr)
{
    if (ptr)
    {
        ptr->Release();
        ptr = nullptr;
    }
}

void pushTransitionSubresource(ID3D12GraphicsCommandList* cmdList, ID3D12Resource* res, UINT subresource,
                               D3D12_RESOURCE_STATES before, D3D12_RESOURCE_STATES after)
{
    if (!cmdList || !res || before == after)
        return;
    D3D12_RESOURCE_BARRIER b {};
    b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    b.Flags = D3D12_RESOURCE_BARRIER_FLAG_NONE;
    b.Transition.pResource = res;
    b.Transition.Subresource = subresource;
    b.Transition.StateBefore = before;
    b.Transition.StateAfter = after;
    cmdList->ResourceBarrier(1, &b);
}

void pushTransition(ID3D12GraphicsCommandList* cmdList, ID3D12Resource* res, D3D12_RESOURCE_STATES before,
                    D3D12_RESOURCE_STATES after)
{
    pushTransitionSubresource(cmdList, res, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, before, after);
}

D3D12_HEAP_PROPERTIES makeHeapProps(D3D12_HEAP_TYPE type)
{
    D3D12_HEAP_PROPERTIES hp {};
    hp.Type = type;
    hp.CPUPageProperty = D3D12_CPU_PAGE_PROPERTY_UNKNOWN;
    hp.MemoryPoolPreference = D3D12_MEMORY_POOL_UNKNOWN;
    hp.CreationNodeMask = 1;
    hp.VisibleNodeMask = 1;
    return hp;
}

D3D12_RESOURCE_DESC makeTex2DDesc(uint32_t width, uint32_t height, DXGI_FORMAT fmt, D3D12_RESOURCE_FLAGS flags)
{
    D3D12_RESOURCE_DESC desc {};
    desc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    desc.Alignment = 0;
    desc.Width = width;
    desc.Height = height;
    desc.DepthOrArraySize = 1;
    desc.MipLevels = 1;
    desc.Format = fmt;
    desc.SampleDesc.Count = 1;
    desc.SampleDesc.Quality = 0;
    desc.Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;
    desc.Flags = flags;
    return desc;
}

// Normalizes _TYPELESS and _SRGB formats to matching readable UNORM/FLOAT formats
// so Cyberpunk's R8G8B8A8_TYPELESS (27) HUD-less buffer matches R8G8B8A8_UNORM (28).
DXGI_FORMAT makeReadableColorFormat(DXGI_FORMAT fmt)
{
    switch (fmt)
    {
    case DXGI_FORMAT_R8G8B8A8_TYPELESS:
    case DXGI_FORMAT_R8G8B8A8_UNORM_SRGB:
        return DXGI_FORMAT_R8G8B8A8_UNORM;
    case DXGI_FORMAT_B8G8R8A8_TYPELESS:
    case DXGI_FORMAT_B8G8R8A8_UNORM_SRGB:
        return DXGI_FORMAT_B8G8R8A8_UNORM;
    case DXGI_FORMAT_R10G10B10A2_TYPELESS:
        return DXGI_FORMAT_R10G10B10A2_UNORM;
    case DXGI_FORMAT_R16G16B16A16_TYPELESS:
        return DXGI_FORMAT_R16G16B16A16_FLOAT;
    default:
        return fmt;
    }
}

bool classifyPackedDepthStencil(DXGI_FORMAT fmt, DXGI_FORMAT& outRawFormat, DXGI_FORMAT& outRawSrvFormat)
{
    switch (fmt)
    {
    case DXGI_FORMAT_R32G8X24_TYPELESS:
    case DXGI_FORMAT_D32_FLOAT_S8X24_UINT:
    case DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS:
    case DXGI_FORMAT_X32_TYPELESS_G8X24_UINT:
        outRawFormat = DXGI_FORMAT_R32G8X24_TYPELESS;
        outRawSrvFormat = DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS;
        return true;
    case DXGI_FORMAT_R24G8_TYPELESS:
    case DXGI_FORMAT_D24_UNORM_S8_UINT:
    case DXGI_FORMAT_R24_UNORM_X8_TYPELESS:
    case DXGI_FORMAT_X24_TYPELESS_G8_UINT:
        outRawFormat = DXGI_FORMAT_R24G8_TYPELESS;
        outRawSrvFormat = DXGI_FORMAT_R24_UNORM_X8_TYPELESS;
        return true;
    default:
        return false;
    }
}

DXGI_FORMAT toReadableDepthFormat(DXGI_FORMAT fmt, D3D12_RESOURCE_FLAGS srcFlags, D3D12_RESOURCE_FLAGS& outFlags)
{
    switch (fmt)
    {
    case DXGI_FORMAT_R32_TYPELESS:
    case DXGI_FORMAT_D32_FLOAT:
    case DXGI_FORMAT_R32_FLOAT:
        outFlags = D3D12_RESOURCE_FLAG_NONE;
        return DXGI_FORMAT_R32_FLOAT;
    case DXGI_FORMAT_R16_TYPELESS:
    case DXGI_FORMAT_D16_UNORM:
    case DXGI_FORMAT_R16_UNORM:
        outFlags = D3D12_RESOURCE_FLAG_NONE;
        return DXGI_FORMAT_R16_UNORM;
    default:
        outFlags = srcFlags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
        return fmt;
    }
}

bool shouldTransitionToCopySource(uint32_t state)
{
    return state != UINT32_MAX && state != 0u && (state & D3D12_RESOURCE_STATE_COPY_SOURCE) == 0u;
}

using PfnSerializeRootSig = HRESULT(WINAPI*)(const D3D12_ROOT_SIGNATURE_DESC*, D3D_ROOT_SIGNATURE_VERSION, ID3DBlob**,
                                             ID3DBlob**);

bool createComputePass(ID3D12Device* device, PfnSerializeRootSig serializeRootSig, UINT numSrvs, const void* bytecode,
                       size_t bytecodeSize, ID3D12RootSignature*& outRootSig, ID3D12PipelineState*& outPso)
{
    D3D12_DESCRIPTOR_RANGE ranges[2] {};
    ranges[0].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
    ranges[0].NumDescriptors = numSrvs;
    ranges[0].BaseShaderRegister = 0;
    ranges[0].RegisterSpace = 0;
    ranges[0].OffsetInDescriptorsFromTableStart = 0;

    ranges[1].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_UAV;
    ranges[1].NumDescriptors = 1;
    ranges[1].BaseShaderRegister = 0;
    ranges[1].RegisterSpace = 0;
    ranges[1].OffsetInDescriptorsFromTableStart = numSrvs;

    D3D12_ROOT_PARAMETER params[2] {};
    params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
    params[0].Constants.ShaderRegister = 0;
    params[0].Constants.RegisterSpace = 0;
    params[0].Constants.Num32BitValues = 4;
    params[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

    params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    params[1].DescriptorTable.NumDescriptorRanges = 2;
    params[1].DescriptorTable.pDescriptorRanges = ranges;
    params[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

    D3D12_ROOT_SIGNATURE_DESC rsDesc {};
    rsDesc.NumParameters = 2;
    rsDesc.pParameters = params;
    rsDesc.NumStaticSamplers = 0;
    rsDesc.pStaticSamplers = nullptr;
    rsDesc.Flags = D3D12_ROOT_SIGNATURE_FLAG_NONE;

    ID3DBlob* sigBlob = nullptr;
    ID3DBlob* errBlob = nullptr;
    if (FAILED(serializeRootSig(&rsDesc, D3D_ROOT_SIGNATURE_VERSION_1, &sigBlob, &errBlob)))
    {
        safeRelease(sigBlob);
        safeRelease(errBlob);
        return false;
    }
    safeRelease(errBlob);

    const HRESULT rsHr = device->CreateRootSignature(0, sigBlob->GetBufferPointer(), sigBlob->GetBufferSize(),
                                                     IID_PPV_ARGS(&outRootSig));
    safeRelease(sigBlob);
    if (FAILED(rsHr))
        return false;

    D3D12_COMPUTE_PIPELINE_STATE_DESC psoDesc {};
    psoDesc.pRootSignature = outRootSig;
    psoDesc.CS.pShaderBytecode = bytecode;
    psoDesc.CS.BytecodeLength = bytecodeSize;
    if (FAILED(device->CreateComputePipelineState(&psoDesc, IID_PPV_ARGS(&outPso))))
    {
        safeRelease(outRootSig);
        return false;
    }
    return true;
}

bool createEdgeBlurPass(ID3D12Device* device, PfnSerializeRootSig serializeRootSig, const void* bytecode,
                        size_t bytecodeSize, ID3D12RootSignature*& outRootSig, ID3D12PipelineState*& outPso)
{
    D3D12_DESCRIPTOR_RANGE ranges[2] {};
    ranges[0].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
    ranges[0].NumDescriptors = 2;
    ranges[0].BaseShaderRegister = 0;
    ranges[0].RegisterSpace = 0;
    ranges[0].OffsetInDescriptorsFromTableStart = 0;

    ranges[1].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_UAV;
    ranges[1].NumDescriptors = 1;
    ranges[1].BaseShaderRegister = 0;
    ranges[1].RegisterSpace = 0;
    ranges[1].OffsetInDescriptorsFromTableStart = 2;

    D3D12_ROOT_PARAMETER params[3] {};
    params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
    params[0].Descriptor.ShaderRegister = 0;
    params[0].Descriptor.RegisterSpace = 0;
    params[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

    params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
    params[1].Constants.ShaderRegister = 1;
    params[1].Constants.RegisterSpace = 0;
    params[1].Constants.Num32BitValues = 8;
    params[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

    params[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    params[2].DescriptorTable.NumDescriptorRanges = 2;
    params[2].DescriptorTable.pDescriptorRanges = ranges;
    params[2].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

    D3D12_ROOT_SIGNATURE_DESC rsDesc {};
    rsDesc.NumParameters = 3;
    rsDesc.pParameters = params;
    rsDesc.NumStaticSamplers = 0;
    rsDesc.pStaticSamplers = nullptr;
    rsDesc.Flags = D3D12_ROOT_SIGNATURE_FLAG_NONE;

    ID3DBlob* sigBlob = nullptr;
    ID3DBlob* errBlob = nullptr;
    if (FAILED(serializeRootSig(&rsDesc, D3D_ROOT_SIGNATURE_VERSION_1, &sigBlob, &errBlob)))
    {
        safeRelease(sigBlob);
        safeRelease(errBlob);
        return false;
    }
    safeRelease(errBlob);

    const HRESULT rsHr = device->CreateRootSignature(0, sigBlob->GetBufferPointer(), sigBlob->GetBufferSize(),
                                                     IID_PPV_ARGS(&outRootSig));
    safeRelease(sigBlob);
    if (FAILED(rsHr))
        return false;

    D3D12_COMPUTE_PIPELINE_STATE_DESC psoDesc {};
    psoDesc.pRootSignature = outRootSig;
    psoDesc.CS.pShaderBytecode = bytecode;
    psoDesc.CS.BytecodeLength = bytecodeSize;
    if (FAILED(device->CreateComputePipelineState(&psoDesc, IID_PPV_ARGS(&outPso))))
    {
        safeRelease(outRootSig);
        return false;
    }
    return true;
}

} // namespace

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
        return false;
    }

    const bool ngxOk = latewarp_.init(device_, ngx, latewarpDir, logDir);
    status_.ngxReady = ngxOk;
    status_.lastNgxResult = latewarp_.lastResult();
    status_.statusText = latewarp_.status();
    if (!ngxOk)
    {
        status_.pausedReason = WarpPauseReason::NgxUnavailable;
        return false;
    }

    if (!ensureCommandObjects())
    {
        releaseD3D12Resources();
        latewarp_.shutdown();
        status_.ngxReady = false;
        status_.pausedReason = WarpPauseReason::NgxUnavailable;
        status_.statusText = "failed to allocate D3D12 Frame Warp resources";
        return false;
    }

    ensureAuxPipelines(); // Optional HUD separation, FG un-HUD, and gun mask passes.

    if (startOwnRawInput)
        rawInput_.start();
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
    fgCadence_.reset();

    hasPrevCalibCam_ = false;
    prevCalibTimestampUs_ = 0;
    hasSeenStreamlineCam_ = false;
    lastStreamlineCamUs_ = 0;
    hasSeenStreamlineDepth_ = false;
    lastStreamlineDepthUs_ = 0;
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
    uiMaskInSrvState_ = false;
    hasValidFgApart_ = false;
    fgApartFrameId_ = 0;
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

void FrameWarpEngine::onRawMouseConsumed(uint64_t seq) { rawInput_.ring().markConsumed(seq); }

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
        if (cameraTracker_.findSimulationStart(prevCalibCam_.frameId, prevTs, &prevMx, &prevMy, &prevHasM) &&
            cameraTracker_.findSimulationStart(stamped.frameId, curTs, &curMx, &curMy, &curHasM) && prevHasM && curHasM)
        {
            dx = static_cast<int32_t>(curMx - prevMx);
            dy = static_cast<int32_t>(curMy - prevMy);
        }
        else if (stamped.timestampUs > prevCalibTimestampUs_)
        {
            rawInput_.ring().sumRange(prevCalibTimestampUs_, stamped.timestampUs, dx, dy);
        }
        cameraTracker_.updateCalibration(prevCalibCam_, stamped, dx, dy);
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
    if (liveMouseActive_.load(std::memory_order_acquire))
    {
        rawInput_.ring().consumedSnapshot(seq, mx, my);
    }
    else
    {
        rawInput_.ring().currentTotals(mx, my);
        seq = rawInput_.ring().currentSeq();
    }
    cameraTracker_.recordSimulationStart(frameId, RawMouseInput::nowUs(), mx, my, true, seq);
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

void FrameWarpEngine::onStreamlineResources(ID3D12Resource* depth, uint32_t depthW, uint32_t depthH,
                                            ID3D12Resource* hudless, uint32_t hudlessW, uint32_t hudlessH,
                                            uint32_t depthState, uint32_t hudlessState, uint32_t frameId,
                                            ID3D12GraphicsCommandList* cmdList, uint32_t depthLifecycle,
                                            uint32_t hudlessLifecycle)
{
    std::scoped_lock lock(stateMutex_);
    if (!initialized_.load(std::memory_order_relaxed) || !config_.enabled)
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
        hasSeenStreamlineDepth_ = true;
        lastStreamlineDepthUs_ = RawMouseInput::nowUs();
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

    if (!cmdList || snapFrameId == 0u)
        return;

    if (depth)
        snapshotDepthOnCmdList(cmdList, snapFrameId, depth, depthW, depthH, depthState);
    if (hudless && config_.useHudless && hudlessLifecycle != kResourceLifecycleValidUntilPresent)
        snapshotHudlessOnCmdList(cmdList, snapFrameId, hudless, hudlessState);
}

void FrameWarpEngine::onStreamlineEvaluate(uint32_t frameId, ID3D12GraphicsCommandList* cmdList)
{
    std::scoped_lock lock(stateMutex_);
    if (!initialized_.load(std::memory_order_relaxed) || !config_.enabled || !cmdList)
        return;

    const uint32_t slot = frameId % kSnapshotSlots;
    if (taggedDepth_ && hasTaggedDepthFrameId_ && taggedDepthFrameId_ == frameId &&
        !(depthRing_[slot].valid && depthRing_[slot].frameId == frameId))
    {
        snapshotDepthOnCmdList(cmdList, frameId, taggedDepth_, taggedDepthW_, taggedDepthH_, taggedDepthState_);
    }

    if (config_.useHudless && taggedHudless_ && hasTaggedHudlessFrameId_ && taggedHudlessFrameId_ == frameId &&
        taggedHudlessLifecycle_ != kResourceLifecycleValidUntilPresent &&
        !(hudlessRing_[slot].valid && hudlessRing_[slot].frameId == frameId))
    {
        snapshotHudlessOnCmdList(cmdList, frameId, taggedHudless_, taggedHudlessState_);
    }
}

void FrameWarpEngine::setTaggedResource(ID3D12Resource*& slot, ID3D12Resource* incoming)
{
    if (slot == incoming)
        return;
    if (slot)
        retireResource(slot, 4u);
    slot = incoming;
    if (slot)
        slot->AddRef();
}

void FrameWarpEngine::retireResource(ID3D12Resource* res, uint64_t delayPresents)
{
    if (!res)
        return;
    retiredResources_.push_back(RetiredResource { res, presentCount_ + delayPresents, fenceValue_ });
}

void FrameWarpEngine::flushRetiredResources(bool forceAll)
{
    const uint64_t completedFence = fence_ ? fence_->GetCompletedValue() : fenceValue_;
    size_t write = 0;
    for (size_t i = 0; i < retiredResources_.size(); ++i)
    {
        if (forceAll || (presentCount_ >= retiredResources_[i].retireAtPresent &&
                         completedFence >= retiredResources_[i].retireFenceValue))
        {
            if (retiredResources_[i].res)
                retiredResources_[i].res->Release();
        }
        else
        {
            retiredResources_[write++] = retiredResources_[i];
        }
    }
    retiredResources_.resize(write);
}

bool FrameWarpEngine::waitForGpuFence(uint64_t targetFence, uint32_t timeoutMs)
{
    if (!fence_ || !fenceEvent_ || targetFence == 0ull)
        return true;
    const UINT64 completed = fence_->GetCompletedValue();
    if (completed == UINT64_MAX)
        return false;
    if (completed >= targetFence)
        return true;
    ResetEvent(static_cast<HANDLE>(fenceEvent_));
    if (FAILED(fence_->SetEventOnCompletion(targetFence, static_cast<HANDLE>(fenceEvent_))))
        return false;
    return WaitForSingleObject(static_cast<HANDLE>(fenceEvent_), timeoutMs) == WAIT_OBJECT_0;
}

bool FrameWarpEngine::ensureCommandObjects()
{
    const D3D12_HEAP_PROPERTIES uploadHeap = makeHeapProps(D3D12_HEAP_TYPE_UPLOAD);
    D3D12_RESOURCE_DESC bufDesc {};
    bufDesc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    bufDesc.Width = 256;
    bufDesc.Height = 1;
    bufDesc.DepthOrArraySize = 1;
    bufDesc.MipLevels = 1;
    bufDesc.Format = DXGI_FORMAT_UNKNOWN;
    bufDesc.SampleDesc.Count = 1;
    bufDesc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    D3D12_RANGE readRange { 0, 0 };

    for (uint32_t i = 0; i < kPresentSlots; ++i)
    {
        if (!slots_[i].alloc)
        {
            if (FAILED(device_->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&slots_[i].alloc))))
                return false;
        }
        if (!slots_[i].matrixBuf)
        {
            if (FAILED(device_->CreateCommittedResource(&uploadHeap, D3D12_HEAP_FLAG_NONE, &bufDesc,
                                                        D3D12_RESOURCE_STATE_GENERIC_READ, nullptr,
                                                        IID_PPV_ARGS(&slots_[i].matrixBuf))))
            {
                return false;
            }
            if (FAILED(slots_[i].matrixBuf->Map(0, &readRange, reinterpret_cast<void**>(&slots_[i].matrixMap))))
            {
                safeRelease(slots_[i].matrixBuf);
                slots_[i].matrixMap = nullptr;
                return false;
            }
        }
    }

    if (!cmdList_)
    {
        if (FAILED(device_->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, slots_[0].alloc, nullptr,
                                              IID_PPV_ARGS(&cmdList_))))
        {
            return false;
        }
        cmdList_->Close();
    }

    if (!fence_)
    {
        if (FAILED(device_->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence_))))
            return false;
    }
    if (!fenceEvent_)
    {
        fenceEvent_ = CreateEventW(nullptr, FALSE, FALSE, nullptr);
        if (!fenceEvent_)
            return false;
    }
    return true;
}

bool FrameWarpEngine::ensureAuxPipelines()
{
    if (auxHeap_ && hudCoverPso_ && gunMaskPso_ && fgApartPso_ && fgUnhudPso_ && edgeBlurPso_ && depthExtractPso_)
        return true;

    HMODULE d3d12Mod = GetModuleHandleW(L"d3d12.dll");
    auto serializeRootSig = d3d12Mod ? reinterpret_cast<PfnSerializeRootSig>(reinterpret_cast<void*>(
                                           GetProcAddress(d3d12Mod, "D3D12SerializeRootSignature")))
                                     : nullptr;
    if (!serializeRootSig)
        return false;

    if (!hudCoverPso_)
    {
        createComputePass(device_, serializeRootSig, 2u, kHudDiffCsBytecode, sizeof(kHudDiffCsBytecode),
                          hudCoverRootSig_, hudCoverPso_);
    }
    if (!gunMaskPso_)
    {
        createComputePass(device_, serializeRootSig, 1u, kGunMaskCsBytecode, sizeof(kGunMaskCsBytecode),
                          gunMaskRootSig_, gunMaskPso_);
    }
    if (!fgApartPso_)
    {
        createComputePass(device_, serializeRootSig, 2u, kFgApartCsBytecode, sizeof(kFgApartCsBytecode),
                          fgApartRootSig_, fgApartPso_);
    }
    if (!fgUnhudPso_)
    {
        createComputePass(device_, serializeRootSig, 2u, kFgUnhudCsBytecode, sizeof(kFgUnhudCsBytecode),
                          fgUnhudRootSig_, fgUnhudPso_);
    }
    if (!edgeBlurPso_)
    {
        createEdgeBlurPass(device_, serializeRootSig, kEdgeBlurCsBytecode, sizeof(kEdgeBlurCsBytecode),
                           edgeBlurRootSig_, edgeBlurPso_);
    }
    if (!depthExtractPso_)
    {
        createComputePass(device_, serializeRootSig, 1u, kDepthExtractCsBytecode, sizeof(kDepthExtractCsBytecode),
                          depthExtractRootSig_, depthExtractPso_);
    }

    if (!auxHeap_)
    {
        D3D12_DESCRIPTOR_HEAP_DESC heapDesc {};
        heapDesc.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
        heapDesc.NumDescriptors = kAuxHeapDescriptors;
        heapDesc.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
        if (FAILED(device_->CreateDescriptorHeap(&heapDesc, IID_PPV_ARGS(&auxHeap_))))
            return false;
    }
    return true;
}

void FrameWarpEngine::updateAuxColorDescriptors(uint32_t slot)
{
    if (!device_ || !auxHeap_ || slot >= kSnapshotSlots)
        return;

    const UINT inc = device_->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    const D3D12_CPU_DESCRIPTOR_HANDLE heapStart = auxHeap_->GetCPUDescriptorHandleForHeapStart();

    // COVER: [kCoverBaseDesc + slot * 3] -> (colourCopy_, hudlessRing_[slot], uiColorAlphaTex_)
    D3D12_CPU_DESCRIPTOR_HANDLE cpu {};
    cpu.ptr = heapStart.ptr + static_cast<SIZE_T>(kCoverBaseDesc + slot * 3u) * inc;
    if (colourCopy_ && texFormat_ != 0u)
    {
        D3D12_SHADER_RESOURCE_VIEW_DESC srvBb {};
        srvBb.Format = makeReadableColorFormat(static_cast<DXGI_FORMAT>(texFormat_));
        srvBb.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
        srvBb.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        srvBb.Texture2D.MipLevels = 1;
        device_->CreateShaderResourceView(colourCopy_, &srvBb, cpu);
    }
    cpu.ptr += inc;
    if (hudlessRing_[slot].tex && hudlessRing_[slot].format != 0u)
    {
        D3D12_SHADER_RESOURCE_VIEW_DESC srvHl {};
        srvHl.Format = makeReadableColorFormat(static_cast<DXGI_FORMAT>(hudlessRing_[slot].format));
        srvHl.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
        srvHl.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        srvHl.Texture2D.MipLevels = 1;
        device_->CreateShaderResourceView(hudlessRing_[slot].tex, &srvHl, cpu);
    }
    cpu.ptr += inc;
    if (uiColorAlphaTex_)
    {
        D3D12_UNORDERED_ACCESS_VIEW_DESC uav {};
        uav.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
        uav.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
        device_->CreateUnorderedAccessView(uiColorAlphaTex_, nullptr, &uav, cpu);
    }

    // APART: [kApartBaseDesc + slot * 3] -> (colourCopy_, hudlessRing_[slot], fgApartTex_)
    cpu.ptr = heapStart.ptr + static_cast<SIZE_T>(kApartBaseDesc + slot * 3u) * inc;
    if (colourCopy_ && texFormat_ != 0u)
    {
        D3D12_SHADER_RESOURCE_VIEW_DESC srvBb {};
        srvBb.Format = makeReadableColorFormat(static_cast<DXGI_FORMAT>(texFormat_));
        srvBb.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
        srvBb.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        srvBb.Texture2D.MipLevels = 1;
        device_->CreateShaderResourceView(colourCopy_, &srvBb, cpu);
    }
    cpu.ptr += inc;
    if (hudlessRing_[slot].tex && hudlessRing_[slot].format != 0u)
    {
        D3D12_SHADER_RESOURCE_VIEW_DESC srvHl {};
        srvHl.Format = makeReadableColorFormat(static_cast<DXGI_FORMAT>(hudlessRing_[slot].format));
        srvHl.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
        srvHl.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        srvHl.Texture2D.MipLevels = 1;
        device_->CreateShaderResourceView(hudlessRing_[slot].tex, &srvHl, cpu);
    }
    cpu.ptr += inc;
    if (fgApartTex_)
    {
        D3D12_UNORDERED_ACCESS_VIEW_DESC uav {};
        uav.Format = DXGI_FORMAT_R16G16B16A16_FLOAT;
        uav.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
        device_->CreateUnorderedAccessView(fgApartTex_, nullptr, &uav, cpu);
    }
}

void FrameWarpEngine::updateAuxUnhudDescriptors()
{
    if (!device_ || !auxHeap_)
        return;

    const UINT inc = device_->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    D3D12_CPU_DESCRIPTOR_HANDLE cpu = auxHeap_->GetCPUDescriptorHandleForHeapStart();
    cpu.ptr += static_cast<SIZE_T>(kUnhudBaseDesc) * inc;

    if (colourCopy_ && texFormat_ != 0u)
    {
        D3D12_SHADER_RESOURCE_VIEW_DESC srv {};
        srv.Format = makeReadableColorFormat(static_cast<DXGI_FORMAT>(texFormat_));
        srv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
        srv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        srv.Texture2D.MipLevels = 1;
        device_->CreateShaderResourceView(colourCopy_, &srv, cpu);
    }
    cpu.ptr += inc;
    if (fgApartTex_)
    {
        D3D12_SHADER_RESOURCE_VIEW_DESC srv {};
        srv.Format = DXGI_FORMAT_R16G16B16A16_FLOAT;
        srv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
        srv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        srv.Texture2D.MipLevels = 1;
        device_->CreateShaderResourceView(fgApartTex_, &srv, cpu);
    }
    cpu.ptr += inc;
    if (fgSceneTex_ && texFormat_ != 0u)
    {
        D3D12_UNORDERED_ACCESS_VIEW_DESC uav {};
        uav.Format = makeReadableColorFormat(static_cast<DXGI_FORMAT>(texFormat_));
        uav.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
        device_->CreateUnorderedAccessView(fgSceneTex_, nullptr, &uav, cpu);
    }
}

void FrameWarpEngine::updateAuxMaskDescriptors(uint32_t slot)
{
    if (!device_ || !auxHeap_ || slot >= kSnapshotSlots)
        return;

    const UINT inc = device_->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    D3D12_CPU_DESCRIPTOR_HANDLE cpu = auxHeap_->GetCPUDescriptorHandleForHeapStart();
    cpu.ptr += static_cast<SIZE_T>(kMaskBaseDesc + slot * 2u) * inc;

    if (depthRing_[slot].tex && (depthRing_[slot].format == static_cast<uint32_t>(DXGI_FORMAT_R32_FLOAT) ||
                                 depthRing_[slot].format == static_cast<uint32_t>(DXGI_FORMAT_R16_UNORM)))
    {
        D3D12_SHADER_RESOURCE_VIEW_DESC srv {};
        srv.Format = static_cast<DXGI_FORMAT>(depthRing_[slot].format);
        srv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
        srv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        srv.Texture2D.MipLevels = 1;
        device_->CreateShaderResourceView(depthRing_[slot].tex, &srv, cpu);
    }
    cpu.ptr += inc;
    if (noWarpMaskTex_)
    {
        D3D12_UNORDERED_ACCESS_VIEW_DESC uav {};
        uav.Format = DXGI_FORMAT_R8_UNORM;
        uav.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
        device_->CreateUnorderedAccessView(noWarpMaskTex_, nullptr, &uav, cpu);
    }
}

void FrameWarpEngine::updateAuxDepthExtractDescriptors(uint32_t slot)
{
    if (!device_ || !auxHeap_ || slot >= kSnapshotSlots)
        return;

    const DepthSnapshot& d = depthRing_[slot];
    if (!d.needsExtract || !d.rawTex || !d.tex || d.rawSrvFormat == 0u)
        return;

    const UINT inc = device_->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    D3D12_CPU_DESCRIPTOR_HANDLE cpu = auxHeap_->GetCPUDescriptorHandleForHeapStart();
    cpu.ptr += static_cast<SIZE_T>(kDepthExtractBaseDesc + slot * 2u) * inc;

    D3D12_SHADER_RESOURCE_VIEW_DESC srv {};
    srv.Format = static_cast<DXGI_FORMAT>(d.rawSrvFormat);
    srv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
    srv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    srv.Texture2D.MipLevels = 1;
    srv.Texture2D.PlaneSlice = 0;
    device_->CreateShaderResourceView(d.rawTex, &srv, cpu);

    cpu.ptr += inc;
    D3D12_UNORDERED_ACCESS_VIEW_DESC uav {};
    uav.Format = DXGI_FORMAT_R32_FLOAT;
    uav.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
    device_->CreateUnorderedAccessView(d.tex, nullptr, &uav, cpu);
}

void FrameWarpEngine::updateAuxEdgeBlurDescriptors()
{
    if (!device_ || !auxHeap_)
        return;

    const UINT inc = device_->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    D3D12_CPU_DESCRIPTOR_HANDLE cpu = auxHeap_->GetCPUDescriptorHandleForHeapStart();
    cpu.ptr += static_cast<SIZE_T>(kEdgeBlurBaseDesc) * inc;

    if (outputTex_ && texFormat_ != 0u)
    {
        D3D12_SHADER_RESOURCE_VIEW_DESC srv {};
        srv.Format = makeReadableColorFormat(static_cast<DXGI_FORMAT>(texFormat_));
        srv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
        srv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        srv.Texture2D.MipLevels = 1;
        device_->CreateShaderResourceView(outputTex_, &srv, cpu);
    }
    cpu.ptr += inc;
    if (uiColorAlphaTex_)
    {
        D3D12_SHADER_RESOURCE_VIEW_DESC srv {};
        srv.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
        srv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
        srv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        srv.Texture2D.MipLevels = 1;
        device_->CreateShaderResourceView(uiColorAlphaTex_, &srv, cpu);
    }
    cpu.ptr += inc;
    if (edgeBlurTex_ && edgeBlurFormat_ != 0u)
    {
        D3D12_UNORDERED_ACCESS_VIEW_DESC uav {};
        uav.Format = makeReadableColorFormat(static_cast<DXGI_FORMAT>(edgeBlurFormat_));
        uav.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
        device_->CreateUnorderedAccessView(edgeBlurTex_, nullptr, &uav, cpu);
    }
}

void FrameWarpEngine::rebuildAllAuxDescriptors()
{
    for (uint32_t s = 0; s < kSnapshotSlots; ++s)
    {
        updateAuxColorDescriptors(s);
        updateAuxMaskDescriptors(s);
        updateAuxDepthExtractDescriptors(s);
    }
    updateAuxUnhudDescriptors();
    updateAuxEdgeBlurDescriptors();
}

bool FrameWarpEngine::ensureTextures(uint32_t width, uint32_t height, uint32_t dxgiFormat)
{
    if (colourCopy_ && outputTex_ && uiColorAlphaTex_ && fgApartTex_ && fgSceneTex_ && texWidth_ == width &&
        texHeight_ == height && texFormat_ == dxgiFormat)
        return true;

    retireResource(colourCopy_);
    retireResource(uiColorAlphaTex_);
    retireResource(fgApartTex_);
    retireResource(fgSceneTex_);
    retireResource(edgeBlurTex_);
    retireResource(outputTex_);
    colourCopy_ = nullptr;
    uiColorAlphaTex_ = nullptr;
    fgApartTex_ = nullptr;
    fgSceneTex_ = nullptr;
    edgeBlurTex_ = nullptr;
    outputTex_ = nullptr;
    texWidth_ = 0;
    texHeight_ = 0;
    texFormat_ = 0;
    edgeBlurW_ = 0;
    edgeBlurH_ = 0;
    edgeBlurFormat_ = 0;
    uiMaskInSrvState_ = false;
    hasValidFgApart_ = false;

    const DXGI_FORMAT texFmt = makeReadableColorFormat(static_cast<DXGI_FORMAT>(dxgiFormat));
    const D3D12_HEAP_PROPERTIES defaultHeap = makeHeapProps(D3D12_HEAP_TYPE_DEFAULT);

    const D3D12_RESOURCE_DESC copyDesc = makeTex2DDesc(width, height, texFmt, D3D12_RESOURCE_FLAG_NONE);
    if (FAILED(device_->CreateCommittedResource(&defaultHeap, D3D12_HEAP_FLAG_NONE, &copyDesc,
                                                D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&colourCopy_))))
    {
        return false;
    }

    const D3D12_RESOURCE_DESC outDesc =
        makeTex2DDesc(width, height, texFmt, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    if (FAILED(device_->CreateCommittedResource(&defaultHeap, D3D12_HEAP_FLAG_NONE, &outDesc,
                                                D3D12_RESOURCE_STATE_UNORDERED_ACCESS, nullptr,
                                                IID_PPV_ARGS(&outputTex_))))
    {
        safeRelease(colourCopy_);
        return false;
    }

    const D3D12_RESOURCE_DESC uiDesc =
        makeTex2DDesc(width, height, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    if (FAILED(device_->CreateCommittedResource(&defaultHeap, D3D12_HEAP_FLAG_NONE, &uiDesc,
                                                D3D12_RESOURCE_STATE_UNORDERED_ACCESS, nullptr,
                                                IID_PPV_ARGS(&uiColorAlphaTex_))))
    {
        safeRelease(outputTex_);
        safeRelease(colourCopy_);
        return false;
    }

    const D3D12_RESOURCE_DESC apartDesc =
        makeTex2DDesc(width, height, DXGI_FORMAT_R16G16B16A16_FLOAT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    if (FAILED(device_->CreateCommittedResource(&defaultHeap, D3D12_HEAP_FLAG_NONE, &apartDesc,
                                                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, nullptr,
                                                IID_PPV_ARGS(&fgApartTex_))))
    {
        safeRelease(uiColorAlphaTex_);
        safeRelease(outputTex_);
        safeRelease(colourCopy_);
        return false;
    }

    const D3D12_RESOURCE_DESC sceneDesc =
        makeTex2DDesc(width, height, texFmt, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    if (FAILED(device_->CreateCommittedResource(&defaultHeap, D3D12_HEAP_FLAG_NONE, &sceneDesc,
                                                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, nullptr,
                                                IID_PPV_ARGS(&fgSceneTex_))))
    {
        safeRelease(fgApartTex_);
        safeRelease(uiColorAlphaTex_);
        safeRelease(outputTex_);
        safeRelease(colourCopy_);
        return false;
    }

    texWidth_ = width;
    texHeight_ = height;
    texFormat_ = dxgiFormat;
    rebuildAllAuxDescriptors();
    return true;
}

bool FrameWarpEngine::ensureGunMaskTexture(uint32_t width, uint32_t height)
{
    if (noWarpMaskTex_ && maskTexWidth_ == width && maskTexHeight_ == height)
        return true;

    retireResource(noWarpMaskTex_);
    noWarpMaskTex_ = nullptr;
    maskTexWidth_ = 0;
    maskTexHeight_ = 0;

    const D3D12_HEAP_PROPERTIES defaultHeap = makeHeapProps(D3D12_HEAP_TYPE_DEFAULT);
    const D3D12_RESOURCE_DESC desc =
        makeTex2DDesc(width, height, DXGI_FORMAT_R8_UNORM, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    if (FAILED(device_->CreateCommittedResource(&defaultHeap, D3D12_HEAP_FLAG_NONE, &desc,
                                                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, nullptr,
                                                IID_PPV_ARGS(&noWarpMaskTex_))))
    {
        return false;
    }

    maskTexWidth_ = width;
    maskTexHeight_ = height;
    for (uint32_t s = 0; s < kSnapshotSlots; ++s)
        updateAuxMaskDescriptors(s);
    return true;
}

bool FrameWarpEngine::ensureEdgeBlurTexture(uint32_t width, uint32_t height, uint32_t dxgiFormat)
{
    if (edgeBlurTex_ && edgeBlurW_ == width && edgeBlurH_ == height && edgeBlurFormat_ == dxgiFormat)
        return true;

    retireResource(edgeBlurTex_);
    edgeBlurTex_ = nullptr;
    edgeBlurW_ = 0;
    edgeBlurH_ = 0;
    edgeBlurFormat_ = 0;

    const DXGI_FORMAT texFmt = makeReadableColorFormat(static_cast<DXGI_FORMAT>(dxgiFormat));
    const D3D12_HEAP_PROPERTIES defaultHeap = makeHeapProps(D3D12_HEAP_TYPE_DEFAULT);
    const D3D12_RESOURCE_DESC desc = makeTex2DDesc(width, height, texFmt, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    if (FAILED(device_->CreateCommittedResource(&defaultHeap, D3D12_HEAP_FLAG_NONE, &desc,
                                                D3D12_RESOURCE_STATE_COPY_SOURCE, nullptr,
                                                IID_PPV_ARGS(&edgeBlurTex_))))
    {
        return false;
    }

    edgeBlurW_ = width;
    edgeBlurH_ = height;
    edgeBlurFormat_ = dxgiFormat;
    updateAuxEdgeBlurDescriptors();
    return true;
}

bool FrameWarpEngine::ensureDepthSnapshot(uint32_t slot, uint32_t width, uint32_t height, uint32_t readableFormat,
                                          uint32_t flags, bool needsExtract, uint32_t rawFormat, uint32_t rawSrvFormat)
{
    if (slot >= kSnapshotSlots || width == 0 || height == 0)
        return false;

    DepthSnapshot& entry = depthRing_[slot];
    if (entry.tex && entry.width == width && entry.height == height && entry.format == readableFormat &&
        entry.needsExtract == needsExtract && (!needsExtract || (entry.rawTex && entry.rawFormat == rawFormat)))
        return true;

    retireResource(entry.tex);
    retireResource(entry.rawTex);
    entry = DepthSnapshot {};

    const D3D12_HEAP_PROPERTIES defaultHeap = makeHeapProps(D3D12_HEAP_TYPE_DEFAULT);
    if (needsExtract)
    {
        const D3D12_RESOURCE_DESC rawDesc =
            makeTex2DDesc(width, height, static_cast<DXGI_FORMAT>(rawFormat), D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL);
        if (FAILED(device_->CreateCommittedResource(&defaultHeap, D3D12_HEAP_FLAG_NONE, &rawDesc,
                                                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, nullptr,
                                                    IID_PPV_ARGS(&entry.rawTex))))
        {
            return false;
        }
    }

    const D3D12_RESOURCE_FLAGS texFlags =
        needsExtract ? D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS : static_cast<D3D12_RESOURCE_FLAGS>(flags);
    const D3D12_RESOURCE_DESC desc = makeTex2DDesc(width, height, static_cast<DXGI_FORMAT>(readableFormat), texFlags);
    if (FAILED(device_->CreateCommittedResource(&defaultHeap, D3D12_HEAP_FLAG_NONE, &desc,
                                                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, nullptr,
                                                IID_PPV_ARGS(&entry.tex))))
    {
        safeRelease(entry.rawTex);
        return false;
    }

    entry.width = width;
    entry.height = height;
    entry.format = readableFormat;
    entry.rawFormat = rawFormat;
    entry.rawSrvFormat = rawSrvFormat;
    entry.needsExtract = needsExtract;
    updateAuxMaskDescriptors(slot);
    updateAuxDepthExtractDescriptors(slot);
    return true;
}

bool FrameWarpEngine::ensureHudlessSnapshot(uint32_t slot, uint32_t width, uint32_t height, uint32_t rawFormat)
{
    if (slot >= kSnapshotSlots || width == 0 || height == 0)
        return false;

    HudlessSnapshot& entry = hudlessRing_[slot];
    if (entry.tex && entry.width == width && entry.height == height && entry.format == rawFormat)
        return true;

    retireResource(entry.tex);
    entry = HudlessSnapshot {};

    const DXGI_FORMAT fmt = makeReadableColorFormat(static_cast<DXGI_FORMAT>(rawFormat));
    const D3D12_HEAP_PROPERTIES defaultHeap = makeHeapProps(D3D12_HEAP_TYPE_DEFAULT);
    const D3D12_RESOURCE_DESC desc = makeTex2DDesc(width, height, fmt, D3D12_RESOURCE_FLAG_NONE);
    if (FAILED(device_->CreateCommittedResource(&defaultHeap, D3D12_HEAP_FLAG_NONE, &desc,
                                                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, nullptr,
                                                IID_PPV_ARGS(&entry.tex))))
    {
        return false;
    }

    entry.width = width;
    entry.height = height;
    entry.format = rawFormat;
    updateAuxColorDescriptors(slot);
    return true;
}

void FrameWarpEngine::snapshotDepthOnCmdList(ID3D12GraphicsCommandList* cmdList, uint32_t frameId, ID3D12Resource* src,
                                             uint32_t srcW, uint32_t srcH, uint32_t srcState)
{
    if (!initialized_.load(std::memory_order_acquire) || !device_ || !cmdList || !src)
        return;

    const D3D12_RESOURCE_DESC desc = src->GetDesc();
    if (desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D || desc.SampleDesc.Count != 1)
        return;

    DXGI_FORMAT rawFmt = DXGI_FORMAT_UNKNOWN;
    DXGI_FORMAT rawSrvFmt = DXGI_FORMAT_UNKNOWN;
    const bool isPacked = classifyPackedDepthStencil(desc.Format, rawFmt, rawSrvFmt);
    if (isPacked && (!depthExtractPso_ || !depthExtractRootSig_ || !auxHeap_))
        return;
    D3D12_RESOURCE_FLAGS snapFlags = D3D12_RESOURCE_FLAG_NONE;
    const DXGI_FORMAT readableFmt =
        isPacked ? DXGI_FORMAT_R32_FLOAT : toReadableDepthFormat(desc.Format, desc.Flags, snapFlags);
    const uint32_t width = static_cast<uint32_t>(desc.Width);
    const uint32_t height = desc.Height;
    const uint32_t slot = frameId % kSnapshotSlots;

    if (!ensureDepthSnapshot(slot, width, height, static_cast<uint32_t>(readableFmt), static_cast<uint32_t>(snapFlags),
                             isPacked, static_cast<uint32_t>(rawFmt), static_cast<uint32_t>(rawSrvFmt)))
    {
        return;
    }

    DepthSnapshot& entry = depthRing_[slot];
    const bool transitionSrc = shouldTransitionToCopySource(srcState);
    const D3D12_RESOURCE_STATES origState = static_cast<D3D12_RESOURCE_STATES>(srcState);

    if (isPacked)
    {
        pushTransitionSubresource(cmdList, entry.rawTex, 0, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                                  D3D12_RESOURCE_STATE_COPY_DEST);
        if (transitionSrc)
            pushTransitionSubresource(cmdList, src, 0, origState, D3D12_RESOURCE_STATE_COPY_SOURCE);

        D3D12_TEXTURE_COPY_LOCATION dstLoc {};
        dstLoc.pResource = entry.rawTex;
        dstLoc.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
        dstLoc.SubresourceIndex = 0;

        D3D12_TEXTURE_COPY_LOCATION srcLoc {};
        srcLoc.pResource = src;
        srcLoc.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
        srcLoc.SubresourceIndex = 0;

        cmdList->CopyTextureRegion(&dstLoc, 0, 0, 0, &srcLoc, nullptr);

        if (transitionSrc)
            pushTransitionSubresource(cmdList, src, 0, D3D12_RESOURCE_STATE_COPY_SOURCE, origState);
        pushTransitionSubresource(cmdList, entry.rawTex, 0, D3D12_RESOURCE_STATE_COPY_DEST,
                                  D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    }
    else
    {
        pushTransition(cmdList, entry.tex, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                       D3D12_RESOURCE_STATE_COPY_DEST);
        if (transitionSrc)
            pushTransition(cmdList, src, origState, D3D12_RESOURCE_STATE_COPY_SOURCE);

        D3D12_TEXTURE_COPY_LOCATION dstLoc {};
        dstLoc.pResource = entry.tex;
        dstLoc.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
        dstLoc.SubresourceIndex = 0;

        D3D12_TEXTURE_COPY_LOCATION srcLoc {};
        srcLoc.pResource = src;
        srcLoc.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
        srcLoc.SubresourceIndex = 0;

        cmdList->CopyTextureRegion(&dstLoc, 0, 0, 0, &srcLoc, nullptr);

        if (transitionSrc)
            pushTransition(cmdList, src, D3D12_RESOURCE_STATE_COPY_SOURCE, origState);
        pushTransition(cmdList, entry.tex, D3D12_RESOURCE_STATE_COPY_DEST,
                       D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    }

    entry.frameId = frameId;
    entry.depthW = (srcW != 0u) ? srcW : width;
    entry.depthH = (srcH != 0u) ? srcH : height;
    entry.valid = true;
    lastDepthSlot_ = static_cast<int>(slot);
}

void FrameWarpEngine::snapshotHudlessOnCmdList(ID3D12GraphicsCommandList* cmdList, uint32_t frameId,
                                               ID3D12Resource* src, uint32_t srcState)
{
    if (!initialized_.load(std::memory_order_acquire) || !device_ || !cmdList || !src)
        return;

    const D3D12_RESOURCE_DESC desc = src->GetDesc();
    if (desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D || desc.SampleDesc.Count != 1)
        return;

    const uint32_t width = static_cast<uint32_t>(desc.Width);
    const uint32_t height = desc.Height;
    const uint32_t slot = frameId % kSnapshotSlots;

    if (!ensureHudlessSnapshot(slot, width, height, static_cast<uint32_t>(desc.Format)))
        return;

    HudlessSnapshot& entry = hudlessRing_[slot];
    const bool transitionSrc = shouldTransitionToCopySource(srcState);
    const D3D12_RESOURCE_STATES origState = static_cast<D3D12_RESOURCE_STATES>(srcState);

    pushTransition(cmdList, entry.tex, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COPY_DEST);
    if (transitionSrc)
        pushTransition(cmdList, src, origState, D3D12_RESOURCE_STATE_COPY_SOURCE);

    cmdList->CopyResource(entry.tex, src);

    if (transitionSrc)
        pushTransition(cmdList, src, D3D12_RESOURCE_STATE_COPY_SOURCE, origState);
    pushTransition(cmdList, entry.tex, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

    entry.frameId = frameId;
    entry.valid = true;
    lastHudlessSlot_ = static_cast<int>(slot);
}

void FrameWarpEngine::releaseD3D12Resources()
{
    setTaggedResource(taggedDepth_, nullptr);
    setTaggedResource(taggedHudless_, nullptr);
    flushRetiredResources(true);
    for (uint32_t i = 0; i < kSnapshotSlots; ++i)
    {
        safeRelease(depthRing_[i].tex);
        safeRelease(depthRing_[i].rawTex);
        depthRing_[i] = DepthSnapshot {};
        safeRelease(hudlessRing_[i].tex);
        hudlessRing_[i] = HudlessSnapshot {};
    }
    for (uint32_t i = 0; i < kPresentSlots; ++i)
    {
        if (slots_[i].matrixBuf && slots_[i].matrixMap)
        {
            slots_[i].matrixBuf->Unmap(0, nullptr);
            slots_[i].matrixMap = nullptr;
        }
        safeRelease(slots_[i].matrixBuf);
        safeRelease(slots_[i].alloc);
        slots_[i].fenceValue = 0;
    }
    safeRelease(colourCopy_);
    safeRelease(uiColorAlphaTex_);
    safeRelease(fgApartTex_);
    safeRelease(fgSceneTex_);
    safeRelease(noWarpMaskTex_);
    safeRelease(edgeBlurTex_);
    safeRelease(outputTex_);
    safeRelease(auxHeap_);
    safeRelease(hudCoverPso_);
    safeRelease(hudCoverRootSig_);
    safeRelease(gunMaskPso_);
    safeRelease(gunMaskRootSig_);
    safeRelease(fgApartPso_);
    safeRelease(fgApartRootSig_);
    safeRelease(fgUnhudPso_);
    safeRelease(fgUnhudRootSig_);
    safeRelease(edgeBlurPso_);
    safeRelease(edgeBlurRootSig_);
    safeRelease(depthExtractPso_);
    safeRelease(depthExtractRootSig_);
    safeRelease(cmdList_);
    safeRelease(fence_);
    if (fenceEvent_)
    {
        CloseHandle(static_cast<HANDLE>(fenceEvent_));
        fenceEvent_ = nullptr;
    }
    fenceValue_ = 0;
    texWidth_ = 0;
    texHeight_ = 0;
    texFormat_ = 0;
    edgeBlurW_ = 0;
    edgeBlurH_ = 0;
    edgeBlurFormat_ = 0;
    maskTexWidth_ = 0;
    maskTexHeight_ = 0;
    lastDepthSlot_ = -1;
    lastHudlessSlot_ = -1;
    uiMaskInSrvState_ = false;
    hasValidFgApart_ = false;
    fgApartFrameId_ = 0;
}

bool FrameWarpEngine::onBeforePresent(ID3D12CommandQueue* queue, ID3D12Resource* backbuffer, uint32_t frameId)
{
    std::scoped_lock lock(stateMutex_);
    ++presentCount_;
    flushRetiredResources(false);

    status_.warpedThisFrame = false;
    status_.hasCamera = false;
    status_.hasDepth = false;
    status_.hasPresentMarkers = false;
    status_.hudlessActive = false;
    status_.gunMaskActive = false;
    status_.edgeBlurActive = false;
    status_.usingDepthSnapshot = false;

    if (!initialized_.load(std::memory_order_relaxed) || !status_.ngxReady)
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
        setTaggedResource(taggedDepth_, nullptr);
        setTaggedResource(taggedHudless_, nullptr);
        hasTaggedDepthFrameId_ = false;
        hasTaggedHudlessFrameId_ = false;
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
    status_.hasCamera = streamlineCamFresh;
    status_.hasPresentMarkers = streamlineMarkersFresh;
    status_.hasDepth = streamlineDepthFresh && (lastDepthSlot_ >= 0 || taggedDepth_ != nullptr);

    if (!streamlineMarkersFresh)
    {
        recordWarpSkip(status_, WarpPauseReason::NoPresentMarkers, WarpSkipBucket::NoMarker);
        return false;
    }

    const uint32_t effectiveFrameId = presentingFrameId_;

    CameraConstants renderedCam {};
    bool exactCamMatch = false;
    if (!cameraTracker_.findCamera(effectiveFrameId, renderedCam, &exactCamMatch) || !exactCamMatch)
    {
        recordWarpSkip(status_, WarpPauseReason::NoCameraConstants, WarpSkipBucket::Camera);
        return false;
    }

    const bool liveMouse = liveMouseActive_.load(std::memory_order_acquire);
    status_.liveMouseActive = liveMouse;

    CameraConstants latestCam = renderedCam;
    cameraTracker_.latestCamera(latestCam);
    const uint32_t cadenceFrameId = presentingFrameId_;
    const bool hostFgActive = hostFgActive_.load(std::memory_order_acquire);
    const FgPresentPhase fgPhase =
        fgCadence_.observePresent(cadenceFrameId, presentNowUs, config_.fgTimingMode, hostFgActive);
    status_.detectedFgMultiplier = fgPhase.multiplier;
    status_.fgBaseMs = static_cast<float>(fgCadence_.baseFrameIntervalUs()) / 1000.0f;
    status_.fgSpanMs = static_cast<float>(fgCadence_.cycleSpanUs()) / 1000.0f;
    status_.lastEarlierMs = static_cast<float>(fgPhase.targetEarlierUs) / 1000.0f;

    if (fgPhase.overflow)
    {
        recordWarpSkip(status_, WarpPauseReason::NoCameraConstants, WarpSkipBucket::Overflow);
        return false;
    }

    // Apply continuous spaced-present marker jitter offset (-1 / 0 / +1).
    uint32_t targetFrameId = effectiveFrameId;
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

    // Pick a frame-matched depth snapshot. Never read live game depth while FG is active.
    ID3D12Resource* depthTex = nullptr;
    int depthSlot = -1;
    uint32_t depthW = 0;
    uint32_t depthH = 0;
    bool usingLiveDepth = false;

    const auto isDepthSlotUsable = [this](int slotIdx) -> bool
    {
        if (slotIdx < 0)
            return false;
        const DepthSnapshot& d = depthRing_[slotIdx];
        return d.valid && d.tex && (!d.needsExtract || (depthExtractPso_ && depthExtractRootSig_ && auxHeap_));
    };

    const uint32_t snapSlot = targetFrameId % kSnapshotSlots;
    if (streamlineDepthFresh)
    {
        if (isDepthSlotUsable(static_cast<int>(snapSlot)) && depthRing_[snapSlot].frameId == targetFrameId)
        {
            depthSlot = static_cast<int>(snapSlot);
        }
        else if (isDepthSlotUsable(lastDepthSlot_))
        {
            depthSlot = lastDepthSlot_;
        }
    }

    if (depthSlot >= 0)
    {
        const DepthSnapshot& d = depthRing_[depthSlot];
        depthTex = d.tex;
        depthW = d.depthW;
        depthH = d.depthH;
        status_.usingDepthSnapshot = true;
    }
    else if (fgPhase.multiplier == 1u && !hostFgActive && streamlineDepthFresh && taggedDepth_)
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

    const bool fgActive = (fgPhase.multiplier > 1u) || hostFgActive;
    const WarpPauseReason fgGate = evaluateFgWarpGate(fgActive, config_.autoSensitivity, cameraTracker_.isYawTrusted(),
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
    bool haveAnchorMouse = false;
    {
        uint64_t simUs = 0;
        int64_t simMx = 0;
        int64_t simMy = 0;
        uint64_t simSeq = 0;
        bool simHasM = false;
        if (cameraTracker_.findSimulationStart(anchorCam.frameId, simUs, &simMx, &simMy, &simHasM, &simSeq))
        {
            anchorMouseUs = simUs;
            if (simHasM)
            {
                anchorMouseX = simMx;
                anchorMouseY = simMy;
                anchorMouseSeq = simSeq;
                haveAnchorMouse = true;
            }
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
    const auto computeAnchorDelta = [&](uint64_t nowUs, int32_t& outDx, int32_t& outDy, uint64_t* outEndUs)
    {
        const uint64_t totalBackUs = fgPhase.targetEarlierUs + inputDelayUs;
        uint64_t endUs = (nowUs > totalBackUs) ? (nowUs - totalBackUs) : nowUs;
        int64_t targetX = 0;
        int64_t targetY = 0;
        if (haveAnchorMouse)
        {
            if (endUs < floorUs)
                endUs = floorUs;
            rawInput_.ring().totalsAt(endUs, floorSeq, targetX, targetY);
            outDx = static_cast<int32_t>(targetX - anchorMouseX);
            outDy = static_cast<int32_t>(targetY - anchorMouseY);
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
    };

    int32_t anchorDx = 0;
    int32_t anchorDy = 0;
    uint64_t finalEndUs = presentNowUs;
    computeAnchorDelta(presentNowUs, anchorDx, anchorDy, &finalEndUs);

    WarpConfig effectiveCfg = config_;
    if (fgPhase.multiplier > 1u || hostFgActive)
    {
        const float tanX = (std::isfinite(sourceCam.viewToClip.m[0]) && std::fabs(sourceCam.viewToClip.m[0]) > 1e-4f)
                               ? (1.0f / std::fabs(sourceCam.viewToClip.m[0]))
                               : (std::tan(sourceCam.fovYRad * 0.5f) * sourceCam.aspectRatio);
        const float tanY = (std::isfinite(sourceCam.viewToClip.m[5]) && std::fabs(sourceCam.viewToClip.m[5]) > 1e-4f)
                               ? (1.0f / std::fabs(sourceCam.viewToClip.m[5]))
                               : std::tan(sourceCam.fovYRad * 0.5f);
        const float edgeFraction = 0.06f + 0.5f * std::clamp(config_.overscanZoomIn, 0.0f, 0.25f);
        const float fgEdgeCapDeg =
            (std::min) (math::edgeBudgetAngleDeg(tanX, edgeFraction), math::edgeBudgetAngleDeg(tanY, edgeFraction));
        if (fgEdgeCapDeg > 0.5f)
            effectiveCfg.maxAngleDeg = (std::min) (effectiveCfg.maxAngleDeg, fgEdgeCapDeg);
    }

    CameraConstants targetCam {};
    float yawDeltaDeg = 0.0f;
    float pitchDeltaDeg = 0.0f;
    WarpPauseReason pauseReason = WarpPauseReason::None;
    if (!cameraTracker_.computeTargetCameraFromAnchor(sourceCam, anchorCam, anchorDx, anchorDy, effectiveCfg, targetCam,
                                                      yawDeltaDeg, pitchDeltaDeg, pauseReason))
    {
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
    const DXGI_FORMAT bbComparableFmt = makeReadableColorFormat(bbDesc.Format);
    if (width == 0 || height == 0 || !ensureTextures(width, height, static_cast<uint32_t>(bbDesc.Format)))
    {
        recordWarpSkip(status_, WarpPauseReason::None, WarpSkipBucket::Other);
        return false;
    }

    // Serialize access to shared GPU textures (colourCopy_, outputTex_, uiColorAlphaTex_,
    // noWarpMaskTex_) and Latewarp's single feature handle across rapid-fire FG presents.
    FrameSlot& slot = slots_[presentCount_ % kPresentSlots];
    const bool needWait = (fenceValue_ > 0 && fence_->GetCompletedValue() < fenceValue_);
    if (needWait && !waitForGpuFence(fenceValue_, 100u))
    {
        recordWarpSkip(status_, WarpPauseReason::None, WarpSkipBucket::Fence);
        return false;
    }

    // Complete pending GPU-fence latency sample without adding any extra wait.
    if (pendingLatSample_.valid && fence_->GetCompletedValue() >= pendingLatSample_.fenceValue)
    {
        const uint64_t afterWaitUs = RawMouseInput::nowUs();
        uint64_t gpuDoneUs = afterWaitUs;
        if (needWait && pendingLatSample_.fenceValue == fenceValue_)
        {
            const float execMs = std::clamp(static_cast<float>(afterWaitUs > pendingLatSample_.submitUs
                                                                   ? afterWaitUs - pendingLatSample_.submitUs
                                                                   : 0ull) /
                                                1000.0f,
                                            0.2f, 80.0f);
            gpuQueueEmaMs_ = (gpuQueueEmaMs_ <= 0.0f) ? execMs : (gpuQueueEmaMs_ * 0.85f + execMs * 0.15f);
        }
        else
        {
            const uint64_t elapsedUs =
                (afterWaitUs > pendingLatSample_.submitUs) ? (afterWaitUs - pendingLatSample_.submitUs) : 0ull;
            const uint64_t estExecUs =
                (gpuQueueEmaMs_ > 0.1f) ? std::min<uint64_t>(elapsedUs, static_cast<uint64_t>(gpuQueueEmaMs_ * 1000.0f))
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

    if (FAILED(slot.alloc->Reset()) || FAILED(cmdList_->Reset(slot.alloc, nullptr)))
    {
        recordWarpSkip(status_, WarpPauseReason::None, WarpSkipBucket::Other);
        return false;
    }

    const UINT descInc = device_->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    const D3D12_GPU_DESCRIPTOR_HANDLE heapGpuStart =
        auxHeap_ ? auxHeap_->GetGPUDescriptorHandleForHeapStart() : D3D12_GPU_DESCRIPTOR_HANDLE {};

    // Copy rendered backbuffer into colourCopy_ for Latewarp SRV input.
    pushTransition(cmdList_, backbuffer, D3D12_RESOURCE_STATE_PRESENT, D3D12_RESOURCE_STATE_COPY_SOURCE);
    cmdList_->CopyResource(colourCopy_, backbuffer);
    pushTransition(cmdList_, colourCopy_, D3D12_RESOURCE_STATE_COPY_DEST,
                   D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

    // Extract plane 0 (depth) from packed depth-stencil snapshots into clean R32_FLOAT.
    if (depthSlot >= 0 && depthRing_[depthSlot].needsExtract && depthExtractPso_ && depthExtractRootSig_ && auxHeap_)
    {
        const DepthSnapshot& d = depthRing_[depthSlot];
        pushTransition(cmdList_, d.tex, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                       D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        ID3D12DescriptorHeap* heaps[] = { auxHeap_ };
        cmdList_->SetDescriptorHeaps(1, heaps);
        cmdList_->SetComputeRootSignature(depthExtractRootSig_);
        cmdList_->SetPipelineState(depthExtractPso_);
        uint32_t extConsts[4] { d.width, d.height, 0u, 0u };
        D3D12_GPU_DESCRIPTOR_HANDLE extGpu {};
        extGpu.ptr = heapGpuStart.ptr + static_cast<UINT64>(kDepthExtractBaseDesc + depthSlot * 2) * descInc;
        cmdList_->SetComputeRoot32BitConstants(0, 4, extConsts, 0);
        cmdList_->SetComputeRootDescriptorTable(1, extGpu);
        cmdList_->Dispatch((d.width + 7u) / 8u, (d.height + 7u) / 8u, 1u);
        pushTransition(cmdList_, d.tex, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                       D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    }

    bool depthInverted = sourceCam.depthInverted;
    if (config_.depthInvertedOverride == DepthInversionOverride::ForceNormal)
        depthInverted = false;
    else if (config_.depthInvertedOverride == DepthInversionOverride::ForceInverted)
        depthInverted = true;

    // Optional first-person gun/hands exclusion mask (Latewarp.NoWarpMask).
    // Restricted to exact-frame base depth in 1x mode so mismatched FG depth never masks the wrong silhouette.
    ID3D12Resource* noWarpMaskForEval = nullptr;
    uint32_t maskW = 0;
    uint32_t maskH = 0;
    if (config_.gunMaskDistanceMeters > 0.01f && !hostFgActive && !fgPhase.isGenerated && fgPhase.multiplier == 1u &&
        depthSlot >= 0 && depthRing_[depthSlot].frameId == targetFrameId && gunMaskPso_ && gunMaskRootSig_ &&
        auxHeap_ && std::fabs(sourceCam.viewToClip.m[11] - 1.0f) < 1e-3f &&
        std::fabs(sourceCam.viewToClip.m[14]) > 1e-6f)
    {
        const DepthSnapshot& d = depthRing_[depthSlot];
        if ((d.format == static_cast<uint32_t>(DXGI_FORMAT_R32_FLOAT) ||
             d.format == static_cast<uint32_t>(DXGI_FORMAT_R16_UNORM)) &&
            ensureGunMaskTexture(d.width, d.height))
        {
            const float nearestDepth =
                sourceCam.viewToClip.m[10] + sourceCam.viewToClip.m[14] / config_.gunMaskDistanceMeters;
            pushTransition(cmdList_, noWarpMaskTex_, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                           D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

            ID3D12DescriptorHeap* heaps[] = { auxHeap_ };
            cmdList_->SetDescriptorHeaps(1, heaps);
            cmdList_->SetComputeRootSignature(gunMaskRootSig_);
            cmdList_->SetPipelineState(gunMaskPso_);

            uint32_t maskConsts[4] {};
            maskConsts[0] = d.width;
            maskConsts[1] = d.height;
            std::memcpy(&maskConsts[2], &nearestDepth, sizeof(float));
            const float invFlag = depthInverted ? 1.0f : 0.0f;
            std::memcpy(&maskConsts[3], &invFlag, sizeof(float));
            D3D12_GPU_DESCRIPTOR_HANDLE maskGpu {};
            maskGpu.ptr = heapGpuStart.ptr + static_cast<UINT64>(kMaskBaseDesc + depthSlot * 2) * descInc;
            cmdList_->SetComputeRoot32BitConstants(0, 4, maskConsts, 0);
            cmdList_->SetComputeRootDescriptorTable(1, maskGpu);
            cmdList_->Dispatch((d.width + 7u) / 8u, (d.height + 7u) / 8u, 1u);

            pushTransition(cmdList_, noWarpMaskTex_, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                           D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            noWarpMaskForEval = noWarpMaskTex_;
            maskW = depthW ? depthW : d.width;
            maskH = depthH ? depthH : d.height;
            status_.gunMaskActive = true;
        }
    }

    // HUD separation: strictly steady 1x mode with exact targetFrameId match and no stale fallback.
    // Under External MFG (sl.dlss_g async present), variable queue depth causes COVER/APART/UNHUD
    // to diff mismatched frames and paint moving world pixels into the UI mask (double-vision ghosting).
    bool useHudPairThisFrame = false;
    ID3D12Resource* colourForWarp = colourCopy_;
    if (fgPhase.multiplier > 1u || !fgPhase.isSteady || fgPhase.isGenerated)
        hasValidFgApart_ = false;
    if (hasTaggedHudlessFrameId_ && targetFrameId > taggedHudlessFrameId_ &&
        (targetFrameId - taggedHudlessFrameId_) > 8u)
    {
        setTaggedResource(taggedHudless_, nullptr);
        hasTaggedHudlessFrameId_ = false;
    }

    if (config_.useHudless && !hostFgActive && fgPhase.multiplier == 1u && fgPhase.isSteady && !fgPhase.isGenerated &&
        auxHeap_ && hudCoverPso_ && hudCoverRootSig_)
    {
        if (!fgPhase.isGenerated)
        {
            int hudSlot = -1;
            if (hudlessRing_[snapSlot].valid && hudlessRing_[snapSlot].frameId == targetFrameId &&
                hudlessRing_[snapSlot].tex)
            {
                hudSlot = static_cast<int>(snapSlot);
            }

            bool validHudSlot = false;
            if (hudSlot >= 0)
            {
                const HudlessSnapshot& hl = hudlessRing_[hudSlot];
                const DXGI_FORMAT hlComparableFmt = makeReadableColorFormat(static_cast<DXGI_FORMAT>(hl.format));
                validHudSlot = (hl.width == width && hl.height == height && hlComparableFmt == bbComparableFmt);
            }

            // Fallback for eValidUntilPresent HUD-less tags in 1x mode when no snapshot was taken earlier.
            if (!validHudSlot && fgPhase.multiplier == 1u && taggedHudless_ && hasTaggedHudlessFrameId_ &&
                taggedHudlessFrameId_ == targetFrameId &&
                taggedHudlessLifecycle_ == kResourceLifecycleValidUntilPresent)
            {
                const D3D12_RESOURCE_DESC hlDesc = taggedHudless_->GetDesc();
                const DXGI_FORMAT hlComparableFmt = makeReadableColorFormat(hlDesc.Format);
                if (static_cast<uint32_t>(hlDesc.Width) == width && hlDesc.Height == height &&
                    hlComparableFmt == bbComparableFmt)
                {
                    snapshotHudlessOnCmdList(cmdList_, targetFrameId, taggedHudless_, taggedHudlessState_);
                    hudSlot = static_cast<int>(targetFrameId % kSnapshotSlots);
                    validHudSlot = hudlessRing_[hudSlot].valid && hudlessRing_[hudSlot].tex != nullptr;
                }
            }

            if (validHudSlot && hudSlot >= 0)
            {
                const HudlessSnapshot& hl = hudlessRing_[hudSlot];
                if (uiMaskInSrvState_)
                {
                    pushTransition(cmdList_, uiColorAlphaTex_, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                                   D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                    uiMaskInSrvState_ = false;
                }

                float hudColorMode = 0.0f;
                if (bbComparableFmt == DXGI_FORMAT_R16G16B16A16_FLOAT)
                    hudColorMode = 2.0f;
                else if (bbComparableFmt == DXGI_FORMAT_R10G10B10A2_UNORM)
                    hudColorMode = 1.0f;
                uint32_t rootConsts[4] { width, height, 0u, 0u };
                std::memcpy(&rootConsts[2], &hudColorMode, sizeof(float));
                ID3D12DescriptorHeap* heaps[] = { auxHeap_ };
                cmdList_->SetDescriptorHeaps(1, heaps);

                D3D12_GPU_DESCRIPTOR_HANDLE coverGpu {};
                coverGpu.ptr = heapGpuStart.ptr + static_cast<UINT64>(kCoverBaseDesc + hudSlot * 3) * descInc;
                cmdList_->SetComputeRootSignature(hudCoverRootSig_);
                cmdList_->SetPipelineState(hudCoverPso_);
                cmdList_->SetComputeRoot32BitConstants(0, 4, rootConsts, 0);
                cmdList_->SetComputeRootDescriptorTable(1, coverGpu);
                cmdList_->Dispatch((width + 7u) / 8u, (height + 7u) / 8u, 1u);

                pushTransition(cmdList_, uiColorAlphaTex_, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                               D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
                uiMaskInSrvState_ = true;

                if (fgPhase.multiplier >= 2u && fgApartPso_ && fgApartRootSig_)
                {
                    pushTransition(cmdList_, fgApartTex_, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                                   D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                    D3D12_GPU_DESCRIPTOR_HANDLE apartGpu {};
                    apartGpu.ptr = heapGpuStart.ptr + static_cast<UINT64>(kApartBaseDesc + hudSlot * 3) * descInc;
                    cmdList_->SetComputeRootSignature(fgApartRootSig_);
                    cmdList_->SetPipelineState(fgApartPso_);
                    cmdList_->SetComputeRoot32BitConstants(0, 4, rootConsts, 0);
                    cmdList_->SetComputeRootDescriptorTable(1, apartGpu);
                    cmdList_->Dispatch((width + 7u) / 8u, (height + 7u) / 8u, 1u);
                    pushTransition(cmdList_, fgApartTex_, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                   D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
                    hasValidFgApart_ = true;
                    fgApartFrameId_ = targetFrameId;
                }

                colourForWarp = hl.tex;
                useHudPairThisFrame = true;
            }
        }
        else if (fgPhase.multiplier >= 2u && hasValidFgApart_ && uiMaskInSrvState_ && fgUnhudPso_ && fgUnhudRootSig_ &&
                 targetFrameId >= fgApartFrameId_ && (targetFrameId - fgApartFrameId_) <= 2u)
        {
            pushTransition(cmdList_, fgSceneTex_, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                           D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            uint32_t rootConsts[4] { width, height, 0u, 0u };
            ID3D12DescriptorHeap* heaps[] = { auxHeap_ };
            D3D12_GPU_DESCRIPTOR_HANDLE unhudGpu {};
            unhudGpu.ptr = heapGpuStart.ptr + static_cast<UINT64>(kUnhudBaseDesc) * descInc;
            cmdList_->SetDescriptorHeaps(1, heaps);
            cmdList_->SetComputeRootSignature(fgUnhudRootSig_);
            cmdList_->SetPipelineState(fgUnhudPso_);
            cmdList_->SetComputeRoot32BitConstants(0, 4, rootConsts, 0);
            cmdList_->SetComputeRootDescriptorTable(1, unhudGpu);
            cmdList_->Dispatch((width + 7u) / 8u, (height + 7u) / 8u, 1u);
            pushTransition(cmdList_, fgSceneTex_, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                           D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            colourForWarp = fgSceneTex_;
            useHudPairThisFrame = true;
        }
    }

    // Refresh pending mouse delta right before submitting EvaluateFeature, using the same
    // anchor baseline and floorSeq/floorUs so generated and real frames stay locked together.
    computeAnchorDelta(RawMouseInput::nowUs(), anchorDx, anchorDy, &finalEndUs);
    if (cameraTracker_.computeTargetCameraFromAnchor(sourceCam, anchorCam, anchorDx, anchorDy, effectiveCfg, targetCam,
                                                     yawDeltaDeg, pitchDeltaDeg, pauseReason))
    {
        centeredTargetW2V = math::buildWorldToView(zeroPos, targetCam.right, targetCam.up, targetCam.fwd);
        targetProj = math::applyProjectionZoom(targetCam.viewToClip, config_.overscanZoomIn, config_.debugZoomOut);
        math::buildLatewarpMatrixBuffer(matrixPayload, centeredTargetW2V, targetProj, centeredRenderedW2V,
                                        sourceCam.viewToClip);
    }
    std::memcpy(slot.matrixMap, matrixPayload, sizeof(matrixPayload));

    const bool transitionDepth = usingLiveDepth && taggedDepthState_ != UINT32_MAX && taggedDepthState_ != 0u &&
                                 (taggedDepthState_ & D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE) == 0u;
    const D3D12_RESOURCE_STATES depthOrigState = static_cast<D3D12_RESOURCE_STATES>(taggedDepthState_);
    if (transitionDepth)
        pushTransition(cmdList_, depthTex, depthOrigState, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

    LatewarpInputs inputs {};
    inputs.colour = colourForWarp;
    inputs.backbuffer = useHudPairThisFrame ? colourCopy_ : nullptr;
    inputs.uiColorAlpha = useHudPairThisFrame ? uiColorAlphaTex_ : nullptr;
    inputs.depth = depthTex;
    inputs.noWarpMask = noWarpMaskForEval;
    inputs.maskWidth = maskW;
    inputs.maskHeight = maskH;
    inputs.output = outputTex_;
    inputs.width = width;
    inputs.height = height;
    inputs.depthWidth = depthW ? depthW : width;
    inputs.depthHeight = depthH ? depthH : height;
    inputs.depthInverted = depthInverted;
    inputs.renderedWorldToView = centeredRenderedW2V.m;
    inputs.renderedViewToClip = sourceCam.viewToClip.m;
    inputs.targetWorldToView = centeredTargetW2V.m;
    inputs.targetViewToClip = targetProj.m;
    inputs.matrixBuffer = slot.matrixBuf;

    const bool evalOk = latewarp_.evaluate(cmdList_, inputs);
    status_.hudlessActive = useHudPairThisFrame;

    if (transitionDepth)
        pushTransition(cmdList_, depthTex, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, depthOrigState);

    status_.lastNgxResult = latewarp_.lastResult();
    status_.ngxReady = latewarp_.isReady();
    status_.statusText = latewarp_.status();

    if (evalOk)
    {
        const bool runEdgeBlur = config_.edgeBlur && config_.edgeBlurStrength > 0.01f && edgeBlurPso_ &&
                                 edgeBlurRootSig_ && auxHeap_ &&
                                 ensureEdgeBlurTexture(width, height, static_cast<uint32_t>(bbDesc.Format));
        if (runEdgeBlur)
        {
            if (!uiMaskInSrvState_)
            {
                pushTransition(cmdList_, uiColorAlphaTex_, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                               D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
                uiMaskInSrvState_ = true;
            }
            pushTransition(cmdList_, outputTex_, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                           D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            pushTransition(cmdList_, edgeBlurTex_, D3D12_RESOURCE_STATE_COPY_SOURCE,
                           D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

            ID3D12DescriptorHeap* heaps[] = { auxHeap_ };
            cmdList_->SetDescriptorHeaps(1, heaps);
            cmdList_->SetComputeRootSignature(edgeBlurRootSig_);
            cmdList_->SetPipelineState(edgeBlurPso_);
            cmdList_->SetComputeRootConstantBufferView(0, slot.matrixBuf->GetGPUVirtualAddress());

            const float farZ = depthInverted ? 0.0f : 1.0f;
            const float strength = std::clamp(config_.edgeBlurStrength, 0.1f, 1.5f);
            const float hasCover = useHudPairThisFrame ? 1.0f : 0.0f;
            uint32_t blurConsts[8] {};
            blurConsts[0] = width;
            blurConsts[1] = height;
            std::memcpy(&blurConsts[2], &farZ, sizeof(float));
            std::memcpy(&blurConsts[3], &strength, sizeof(float));
            std::memcpy(&blurConsts[4], &hasCover, sizeof(float));
            D3D12_GPU_DESCRIPTOR_HANDLE blurGpu {};
            blurGpu.ptr = heapGpuStart.ptr + static_cast<UINT64>(kEdgeBlurBaseDesc) * descInc;
            cmdList_->SetComputeRoot32BitConstants(1, 8, blurConsts, 0);
            cmdList_->SetComputeRootDescriptorTable(2, blurGpu);
            cmdList_->Dispatch((width + 7u) / 8u, (height + 7u) / 8u, 1u);

            pushTransition(cmdList_, edgeBlurTex_, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                           D3D12_RESOURCE_STATE_COPY_SOURCE);
            pushTransition(cmdList_, outputTex_, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                           D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            pushTransition(cmdList_, backbuffer, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COPY_DEST);
            cmdList_->CopyResource(backbuffer, edgeBlurTex_);
            pushTransition(cmdList_, backbuffer, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PRESENT);
            status_.edgeBlurActive = true;
        }
        else
        {
            pushTransition(cmdList_, outputTex_, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                           D3D12_RESOURCE_STATE_COPY_SOURCE);
            pushTransition(cmdList_, backbuffer, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COPY_DEST);
            cmdList_->CopyResource(backbuffer, outputTex_);
            pushTransition(cmdList_, backbuffer, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PRESENT);
            pushTransition(cmdList_, outputTex_, D3D12_RESOURCE_STATE_COPY_SOURCE,
                           D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            status_.edgeBlurActive = false;
        }
    }
    else
    {
        pushTransition(cmdList_, backbuffer, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_PRESENT);
    }

    // Prepare colourCopy_ for next frame's COPY_DEST.
    pushTransition(cmdList_, colourCopy_, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                   D3D12_RESOURCE_STATE_COPY_DEST);

    if (FAILED(cmdList_->Close()))
    {
        recordWarpSkip(status_, WarpPauseReason::None, WarpSkipBucket::Other);
        return false;
    }

    ID3D12CommandList* lists[] = { cmdList_ };
    queue->ExecuteCommandLists(1, lists);
    slot.fenceValue = ++fenceValue_;
    queue->Signal(fence_, slot.fenceValue);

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
    pendingLatSample_.fenceValue = slot.fenceValue;
    pendingLatSample_.submitUs = submitDoneUs;
    pendingLatSample_.anchorMouseUs = anchorMouseUs;
    pendingLatSample_.effectiveUsedUs = effectiveUsedUs;
    pendingLatSample_.hasMotion = haveAnchorMouse && (anchorDx != 0 || anchorDy != 0);
    pendingLatSample_.valid = true;

    status_.pausedReason = WarpPauseReason::None;
    status_.warpedThisFrame = true;
    status_.lastYawDeltaDeg = yawDeltaDeg;
    status_.lastPitchDeltaDeg = pitchDeltaDeg;
    ++status_.warpedFrames;
    return true;
}

} // namespace reflex2

#endif
