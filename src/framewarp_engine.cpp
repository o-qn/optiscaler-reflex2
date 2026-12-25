#include "reflex2/framewarp_engine.h"

#include "reflex2/character_mask_cs_bytecode.h"
#include "reflex2/depth_extract_cs_bytecode.h"
#include "reflex2/edge_blur_cs_bytecode.h"
#include "reflex2/fg_apart_cs_bytecode.h"
#include "reflex2/fg_unhud_cs_bytecode.h"
#include "reflex2/gun_mask_cs_bytecode.h"
#include "reflex2/hud_diff_cs_bytecode.h"
#include "reflex2/math.h"
#include "reflex2/mirror_pad_r_cs_bytecode.h"
#include "reflex2/mirror_pad_rgba_cs_bytecode.h"
#include "reflex2/mv_camera_probe_cs_bytecode.h"
#include "reflex2/temporal_hud_mask_cs_bytecode.h"
#include "reflex2/temporal_hud_update_cs_bytecode.h"

#ifdef _WIN32

#include <algorithm>
#include <cmath>
#include <cstring>

namespace reflex2
{

namespace
{

constexpr uint32_t kResourceLifecycleValidUntilPresent = 1u;

// Descriptor layout inside auxHeap_ (168 descriptors total):
//   [0..11]   (4 x 3):   COVER                for hudlessRing_[s] (colourCopy_, hudlessRing_[s], uiColorAlphaTex_)
//   [12..23]  (4 x 3):   APART                for hudlessRing_[s] (colourCopy_, hudlessRing_[s], fgApartTex_)
//   [24..26]  (1 x 3):   UNHUD                                    (colourCopy_, fgApartTex_, fgSceneTex_)
//   [27..34]  (4 x 2):   MASK                 for depthRing_[s]   (depthRing_[s], noWarpMaskTex_)
//   [35..37]  (1 x 3):   (reserved legacy edge blur slot; dynamic edge blur uses [152..167])
//   [38..45]  (2 x 4):   TEMPORAL_UPDATE      for ping {0, 1}     (colourCopy_, prevBackbuffer_, conf[ping],
//   conf[1-ping]) [46..69]  (2x4x3):   TEMPORAL_MASK        for writeIdx, slot  (conf[writeIdx], depthRing_[s],
//   noWarpMaskTex_) [70..75]  (2 x 3):   TEMPORAL_MASK_NODEP  for writeIdx        (conf[writeIdx], conf[writeIdx],
//   noWarpMaskTex_) [76..87]  (4 x 3):   MV_PROBE             for mvRing_[s]      (mvRing_[s], depthRing_[s],
//   mvProbeTex_) [88..95]  (4 x 2):   DEPTH_EXTRACT        for depthRing_[s]   (rawTex plane0 SRV, tex R32F UAV)
//   [96..135] (4x5x2):   MIRROR_PAD           for present slot    (colour, backbuffer, ui, depth, noWarpMask)
//   [136..151](4 x 4):   CHAR_MASK            for present slot    (depth, mv, existingMask, characterMaskTex_)
//   [152..167](4 x 4):   EDGE_BLUR_DYN        for present slot    (outputTex_, uiColorAlphaTex_, mask, edgeBlurTex_)
constexpr uint32_t kCoverBaseDesc = 0u;
constexpr uint32_t kApartBaseDesc = 12u;
constexpr uint32_t kUnhudBaseDesc = 24u;
constexpr uint32_t kMaskBaseDesc = 27u;
constexpr uint32_t kTemporalUpdateBaseDesc = 38u;
constexpr uint32_t kTemporalMaskBaseDesc = 46u;
constexpr uint32_t kTemporalMaskNoDepthBaseDesc = 70u;
constexpr uint32_t kMvProbeBaseDesc = 76u;
constexpr uint32_t kDepthExtractBaseDesc = 88u;
constexpr uint32_t kMirrorPadBaseDesc = 96u;
constexpr uint32_t kCharMaskBaseDesc = 136u;
constexpr uint32_t kEdgeBlurDynBaseDesc = 152u;
constexpr uint32_t kAuxHeapDescriptors = 168u;
constexpr uint32_t kMvProbeRowPitch = 256u;
constexpr uint32_t kMvProbeBufferBytes = kMvProbeRowPitch * 8u;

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
    case DXGI_FORMAT_R16G16_TYPELESS:
        return DXGI_FORMAT_R16G16_FLOAT;
    case DXGI_FORMAT_R32G32_TYPELESS:
        return DXGI_FORMAT_R32G32_FLOAT;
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

float hudColorModeForFormat(DXGI_FORMAT fmt)
{
    if (fmt == DXGI_FORMAT_R16G16B16A16_FLOAT)
        return 2.0f;
    if (fmt == DXGI_FORMAT_R10G10B10A2_UNORM)
        return 1.0f;
    return 0.0f;
}

using PfnSerializeRootSig = HRESULT(WINAPI*)(const D3D12_ROOT_SIGNATURE_DESC*, D3D_ROOT_SIGNATURE_VERSION, ID3DBlob**,
                                             ID3DBlob**);

bool createComputePass(ID3D12Device* device, PfnSerializeRootSig serializeRootSig, UINT numSrvs, const void* bytecode,
                       size_t bytecodeSize, ID3D12RootSignature*& outRootSig, ID3D12PipelineState*& outPso,
                       UINT numConstants = 4u)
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
    params[0].Constants.Num32BitValues = numConstants;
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

bool createCbvComputePass(ID3D12Device* device, PfnSerializeRootSig serializeRootSig, UINT numSrvs, UINT numConstants,
                          const void* bytecode, size_t bytecodeSize, ID3D12RootSignature*& outRootSig,
                          ID3D12PipelineState*& outPso)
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

    D3D12_ROOT_PARAMETER params[3] {};
    params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
    params[0].Descriptor.ShaderRegister = 0;
    params[0].Descriptor.RegisterSpace = 0;
    params[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

    params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
    params[1].Constants.ShaderRegister = 1;
    params[1].Constants.RegisterSpace = 0;
    params[1].Constants.Num32BitValues = numConstants;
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

bool createEdgeBlurPass(ID3D12Device* device, PfnSerializeRootSig serializeRootSig, const void* bytecode,
                        size_t bytecodeSize, ID3D12RootSignature*& outRootSig, ID3D12PipelineState*& outPso)
{
    return createCbvComputePass(device, serializeRootSig, 3u, 8u, bytecode, bytecodeSize, outRootSig, outPso);
}

} // namespace

FrameWarpEngine::~FrameWarpEngine() { shutdown(); }

bool FrameWarpEngine::isInitialized() const
{
    std::scoped_lock lock(stateMutex_);
    return initialized_;
}

bool FrameWarpEngine::initialize(ID3D12Device* device, const NgxD3D12Callbacks& ngx, const std::wstring& latewarpDir,
                                 const std::wstring& logDir, bool startOwnRawInput)
{
    std::scoped_lock lock(stateMutex_);
    if (initialized_)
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
    initialized_ = true;
    status_.pausedReason = WarpPauseReason::None;
    return true;
}

void FrameWarpEngine::shutdown()
{
    std::scoped_lock lock(stateMutex_);
    rawInput_.stop();

    if (fence_ && fenceEvent_ && fenceValue_ > 0 && fence_->GetCompletedValue() < fenceValue_)
    {
        fence_->SetEventOnCompletion(fenceValue_, static_cast<HANDLE>(fenceEvent_));
        WaitForSingleObject(static_cast<HANDLE>(fenceEvent_), 1000);
    }

    latewarp_.shutdown();
    releaseD3D12Resources();
    cameraTracker_.reset();
    temporalHud_.reset();
    fgCadence_.reset();

    hasPrevCalibCam_ = false;
    prevCalibTimestampUs_ = 0;
    hasSeenStreamlineCam_ = false;
    lastStreamlineCamPresent_ = 0;
    hasSeenStreamlineDepth_ = false;
    lastStreamlineDepthPresent_ = 0;
    latestUpscalerCam_ = CameraConstants {};
    hasUpscalerAnchor_ = false;
    upscalerAnchorUs_ = 0;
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
    presentingFrameId_ = 0;
    hasPresentingFrameId_ = false;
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
    hasValidFgApart_ = false;
    fgApartFrameId_ = 0;
    liveMouseActive_.store(false, std::memory_order_release);
    hostFgActive_.store(false, std::memory_order_release);
    turnLatencyEmaMs_ = 0.0f;
    nativeLatencyEmaMs_ = 0.0f;
    pendingLatSample_ = PendingLatencySample {};
    gpuQueueEmaMs_ = 0.0f;
    device_ = nullptr;
    initialized_ = false;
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
    lastStreamlineCamPresent_ = presentCount_;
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
    if (hasPresentingFrameId_ && presentingFrameId_ == frameId)
        return;
    presentingFrameId_ = frameId;
    hasPresentingFrameId_ = true;
}

void FrameWarpEngine::onUpscalerInputs(const UpscalerFrameInputs& in, ID3D12GraphicsCommandList* cmdList)
{
    std::scoped_lock lock(stateMutex_);
    if (!initialized_ || !config_.enabled || !cmdList)
        return;

    const bool streamlineCamFresh = hasSeenStreamlineCam_ && presentCount_ >= lastStreamlineCamPresent_ &&
                                    (presentCount_ - lastStreamlineCamPresent_) <= 16ull;
    const bool streamlineDepthFresh = hasSeenStreamlineDepth_ && presentCount_ >= lastStreamlineDepthPresent_ &&
                                      (presentCount_ - lastStreamlineDepthPresent_) <= 16ull;
    const bool needCameraAndMv = (config_.cameraSource == CameraSourceMode::Universal) ||
                                 (config_.cameraSource == CameraSourceMode::Auto && !streamlineCamFresh);
    const bool needDepth = (config_.cameraSource == CameraSourceMode::Universal) || !streamlineDepthFresh;
    const bool needMvOnly = !needCameraAndMv && config_.thirdPersonCharMask;
    if (!needCameraAndMv && !needDepth && !needMvOnly)
        return;

    const uint32_t slot = in.frameId % kSnapshotSlots;
    if (needDepth && in.depth)
    {
        snapshotDepthOnCmdList(cmdList, in.frameId, static_cast<ID3D12Resource*>(in.depth), in.depthW, in.depthH,
                               in.depthState);
        if (depthRing_[slot].valid && depthRing_[slot].tex)
            lastUpscalerDepthSlot_ = static_cast<int>(slot);
    }

    if (!needCameraAndMv)
    {
        if (needMvOnly && in.mv)
        {
            snapshotMvOnCmdList(cmdList, in, slot, 0, 0, 0, 0, 0);
            if (mvRing_[slot].valid && mvRing_[slot].tex)
                lastUpscalerMvSlot_ = static_cast<int>(slot);
        }
        return;
    }

    const uint64_t nowUs = RawMouseInput::nowUs();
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
    if (liveMouseActive_.load(std::memory_order_acquire))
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
    rawInput_.ring().currentTotals(curArrivedX, curArrivedY);

    int32_t dConsumedX = 0;
    int32_t dConsumedY = 0;
    int32_t dArrivedX = 0;
    int32_t dArrivedY = 0;
    uint64_t dtUs = 0;
    if (hasPrevUpscalerMouse_)
    {
        dConsumedX = static_cast<int32_t>(curConsumedX - prevUpscalerConsumedX_);
        dConsumedY = static_cast<int32_t>(curConsumedY - prevUpscalerConsumedY_);
        dArrivedX = static_cast<int32_t>(curArrivedX - prevUpscalerArrivedX_);
        dArrivedY = static_cast<int32_t>(curArrivedY - prevUpscalerArrivedY_);
        dtUs = (nowUs > prevUpscalerTsUs_) ? (nowUs - prevUpscalerTsUs_) : 0ull;
    }
    prevUpscalerConsumedX_ = curConsumedX;
    prevUpscalerConsumedY_ = curConsumedY;
    prevUpscalerArrivedX_ = curArrivedX;
    prevUpscalerArrivedY_ = curArrivedY;
    prevUpscalerTsUs_ = nowUs;
    lastUpscalerDeltaConsumedX_ = dConsumedX;
    lastUpscalerDeltaConsumedY_ = dConsumedY;
    hasPrevUpscalerMouse_ = true;

    upscalerAnchorUs_ = nowUs;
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
        if (mvRing_[slot].valid && mvRing_[slot].tex)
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
        lastStreamlineDepthPresent_ = presentCount_;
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

    if (!initialized_ || !config_.enabled || !cmdList || snapFrameId == 0u)
        return;

    if (depth)
        snapshotDepthOnCmdList(cmdList, snapFrameId, depth, depthW, depthH, depthState);
    if (hudless && config_.useHudless && hudlessLifecycle != kResourceLifecycleValidUntilPresent)
        snapshotHudlessOnCmdList(cmdList, snapFrameId, hudless, hudlessState);
}

void FrameWarpEngine::onStreamlineEvaluate(uint32_t frameId, ID3D12GraphicsCommandList* cmdList)
{
    std::scoped_lock lock(stateMutex_);
    if (!initialized_ || !config_.enabled || !cmdList)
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
        if (!slots_[i].temporalMatrixBuf)
        {
            if (FAILED(device_->CreateCommittedResource(&uploadHeap, D3D12_HEAP_FLAG_NONE, &bufDesc,
                                                        D3D12_RESOURCE_STATE_GENERIC_READ, nullptr,
                                                        IID_PPV_ARGS(&slots_[i].temporalMatrixBuf))))
            {
                return false;
            }
            if (FAILED(slots_[i].temporalMatrixBuf->Map(0, &readRange,
                                                        reinterpret_cast<void**>(&slots_[i].temporalMatrixMap))))
            {
                safeRelease(slots_[i].temporalMatrixBuf);
                slots_[i].temporalMatrixMap = nullptr;
                return false;
            }
        }
        if (!slots_[i].charMaskCbBuf)
        {
            if (FAILED(device_->CreateCommittedResource(&uploadHeap, D3D12_HEAP_FLAG_NONE, &bufDesc,
                                                        D3D12_RESOURCE_STATE_GENERIC_READ, nullptr,
                                                        IID_PPV_ARGS(&slots_[i].charMaskCbBuf))))
            {
                return false;
            }
            if (FAILED(slots_[i].charMaskCbBuf->Map(0, &readRange, reinterpret_cast<void**>(&slots_[i].charMaskCbMap))))
            {
                safeRelease(slots_[i].charMaskCbBuf);
                slots_[i].charMaskCbMap = nullptr;
                return false;
            }
        }
        if (!slots_[i].mvProbeReadback)
        {
            const D3D12_HEAP_PROPERTIES readbackHeap = makeHeapProps(D3D12_HEAP_TYPE_READBACK);
            D3D12_RESOURCE_DESC rbDesc = bufDesc;
            rbDesc.Width = kMvProbeBufferBytes;
            D3D12_RANGE rbRange { 0, kMvProbeBufferBytes };
            if (FAILED(device_->CreateCommittedResource(&readbackHeap, D3D12_HEAP_FLAG_NONE, &rbDesc,
                                                        D3D12_RESOURCE_STATE_COPY_DEST, nullptr,
                                                        IID_PPV_ARGS(&slots_[i].mvProbeReadback))))
            {
                return false;
            }
            if (FAILED(slots_[i].mvProbeReadback->Map(0, &rbRange, reinterpret_cast<void**>(&slots_[i].mvProbeMap))))
            {
                safeRelease(slots_[i].mvProbeReadback);
                slots_[i].mvProbeMap = nullptr;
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
    if (auxHeap_ && hudCoverPso_ && gunMaskPso_ && fgApartPso_ && fgUnhudPso_ && edgeBlurPso_ &&
        temporalHudUpdatePso_ && temporalHudMaskPso_ && mvProbePso_ && depthExtractPso_ && mirrorPadRgbaPso_ &&
        mirrorPadRPso_ && charMaskPso_)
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
    if (!temporalHudUpdatePso_)
    {
        createCbvComputePass(device_, serializeRootSig, 3u, 8u, kTemporalHudUpdateCsBytecode,
                             sizeof(kTemporalHudUpdateCsBytecode), temporalHudUpdateRootSig_, temporalHudUpdatePso_);
    }
    if (!temporalHudMaskPso_)
    {
        createComputePass(device_, serializeRootSig, 2u, kTemporalHudMaskCsBytecode, sizeof(kTemporalHudMaskCsBytecode),
                          temporalHudMaskRootSig_, temporalHudMaskPso_, 8u);
    }
    if (!mvProbePso_)
    {
        createComputePass(device_, serializeRootSig, 2u, kMvCameraProbeCsBytecode, sizeof(kMvCameraProbeCsBytecode),
                          mvProbeRootSig_, mvProbePso_, 8u);
    }
    if (!depthExtractPso_)
    {
        createComputePass(device_, serializeRootSig, 1u, kDepthExtractCsBytecode, sizeof(kDepthExtractCsBytecode),
                          depthExtractRootSig_, depthExtractPso_, 4u);
    }
    if (!mirrorPadRgbaPso_)
    {
        createComputePass(device_, serializeRootSig, 1u, kMirrorPadRgbaCsBytecode, sizeof(kMirrorPadRgbaCsBytecode),
                          mirrorPadRgbaRootSig_, mirrorPadRgbaPso_, 8u);
    }
    if (!mirrorPadRPso_)
    {
        createComputePass(device_, serializeRootSig, 1u, kMirrorPadRCsBytecode, sizeof(kMirrorPadRCsBytecode),
                          mirrorPadRRootSig_, mirrorPadRPso_, 8u);
    }
    if (!charMaskPso_)
    {
        createCbvComputePass(device_, serializeRootSig, 3u, 16u, kCharacterMaskCsBytecode,
                             sizeof(kCharacterMaskCsBytecode), charMaskRootSig_, charMaskPso_);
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

void FrameWarpEngine::updateAuxEdgeBlurDescriptors()
{
    // Dynamic 4-descriptor edge-reflection tables are written per present slot at kEdgeBlurDynBaseDesc.
}

void FrameWarpEngine::updateAuxTemporalUpdateDescriptors()
{
    if (!device_ || !auxHeap_)
        return;

    const UINT inc = device_->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    const D3D12_CPU_DESCRIPTOR_HANDLE heapStart = auxHeap_->GetCPUDescriptorHandleForHeapStart();

    for (uint32_t ping = 0; ping < 2u; ++ping)
    {
        const uint32_t writeIdx = 1u - ping;
        D3D12_CPU_DESCRIPTOR_HANDLE cpu {};
        cpu.ptr = heapStart.ptr + static_cast<SIZE_T>(kTemporalUpdateBaseDesc + ping * 4u) * inc;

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
        if (prevBackbuffer_ && temporalHudFormat_ != 0u)
        {
            D3D12_SHADER_RESOURCE_VIEW_DESC srv {};
            srv.Format = makeReadableColorFormat(static_cast<DXGI_FORMAT>(temporalHudFormat_));
            srv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
            srv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
            srv.Texture2D.MipLevels = 1;
            device_->CreateShaderResourceView(prevBackbuffer_, &srv, cpu);
        }
        cpu.ptr += inc;
        if (temporalHudConf_[ping])
        {
            D3D12_SHADER_RESOURCE_VIEW_DESC srv {};
            srv.Format = DXGI_FORMAT_R8_UNORM;
            srv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
            srv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
            srv.Texture2D.MipLevels = 1;
            device_->CreateShaderResourceView(temporalHudConf_[ping], &srv, cpu);
        }
        cpu.ptr += inc;
        if (temporalHudConf_[writeIdx])
        {
            D3D12_UNORDERED_ACCESS_VIEW_DESC uav {};
            uav.Format = DXGI_FORMAT_R8_UNORM;
            uav.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
            device_->CreateUnorderedAccessView(temporalHudConf_[writeIdx], nullptr, &uav, cpu);
        }
    }
}

void FrameWarpEngine::updateAuxTemporalMaskDescriptors()
{
    if (!device_ || !auxHeap_)
        return;

    const UINT inc = device_->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    const D3D12_CPU_DESCRIPTOR_HANDLE heapStart = auxHeap_->GetCPUDescriptorHandleForHeapStart();

    for (uint32_t writeIdx = 0; writeIdx < 2u; ++writeIdx)
    {
        for (uint32_t slot = 0; slot < kSnapshotSlots; ++slot)
        {
            D3D12_CPU_DESCRIPTOR_HANDLE cpu {};
            cpu.ptr = heapStart.ptr +
                      static_cast<SIZE_T>(kTemporalMaskBaseDesc + (writeIdx * kSnapshotSlots + slot) * 3u) * inc;

            if (temporalHudConf_[writeIdx])
            {
                D3D12_SHADER_RESOURCE_VIEW_DESC srv {};
                srv.Format = DXGI_FORMAT_R8_UNORM;
                srv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
                srv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
                srv.Texture2D.MipLevels = 1;
                device_->CreateShaderResourceView(temporalHudConf_[writeIdx], &srv, cpu);
            }
            cpu.ptr += inc;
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
            else if (temporalHudConf_[writeIdx])
            {
                D3D12_SHADER_RESOURCE_VIEW_DESC srv {};
                srv.Format = DXGI_FORMAT_R8_UNORM;
                srv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
                srv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
                srv.Texture2D.MipLevels = 1;
                device_->CreateShaderResourceView(temporalHudConf_[writeIdx], &srv, cpu);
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

        D3D12_CPU_DESCRIPTOR_HANDLE noDepCpu {};
        noDepCpu.ptr = heapStart.ptr + static_cast<SIZE_T>(kTemporalMaskNoDepthBaseDesc + writeIdx * 3u) * inc;
        if (temporalHudConf_[writeIdx])
        {
            D3D12_SHADER_RESOURCE_VIEW_DESC srv {};
            srv.Format = DXGI_FORMAT_R8_UNORM;
            srv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
            srv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
            srv.Texture2D.MipLevels = 1;
            device_->CreateShaderResourceView(temporalHudConf_[writeIdx], &srv, noDepCpu);
            noDepCpu.ptr += inc;
            device_->CreateShaderResourceView(temporalHudConf_[writeIdx], &srv, noDepCpu);
            noDepCpu.ptr += inc;
        }
        else
        {
            noDepCpu.ptr += inc * 2u;
        }
        if (noWarpMaskTex_)
        {
            D3D12_UNORDERED_ACCESS_VIEW_DESC uav {};
            uav.Format = DXGI_FORMAT_R8_UNORM;
            uav.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
            device_->CreateUnorderedAccessView(noWarpMaskTex_, nullptr, &uav, noDepCpu);
        }
    }
}

void FrameWarpEngine::updateAuxMvProbeDescriptors()
{
    if (!device_ || !auxHeap_)
        return;

    const UINT inc = device_->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    const D3D12_CPU_DESCRIPTOR_HANDLE heapStart = auxHeap_->GetCPUDescriptorHandleForHeapStart();

    for (uint32_t slot = 0; slot < kSnapshotSlots; ++slot)
    {
        D3D12_CPU_DESCRIPTOR_HANDLE cpu {};
        cpu.ptr = heapStart.ptr + static_cast<SIZE_T>(kMvProbeBaseDesc + slot * 3u) * inc;

        if (mvRing_[slot].tex && mvRing_[slot].format != 0u)
        {
            D3D12_SHADER_RESOURCE_VIEW_DESC srv {};
            srv.Format = makeReadableColorFormat(static_cast<DXGI_FORMAT>(mvRing_[slot].format));
            srv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
            srv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
            srv.Texture2D.MipLevels = 1;
            device_->CreateShaderResourceView(mvRing_[slot].tex, &srv, cpu);
        }
        cpu.ptr += inc;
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
        else if (mvRing_[slot].tex && mvRing_[slot].format != 0u)
        {
            D3D12_SHADER_RESOURCE_VIEW_DESC srv {};
            srv.Format = makeReadableColorFormat(static_cast<DXGI_FORMAT>(mvRing_[slot].format));
            srv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
            srv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
            srv.Texture2D.MipLevels = 1;
            device_->CreateShaderResourceView(mvRing_[slot].tex, &srv, cpu);
        }
        cpu.ptr += inc;
        if (mvProbeTex_)
        {
            D3D12_UNORDERED_ACCESS_VIEW_DESC uav {};
            uav.Format = DXGI_FORMAT_R32G32B32A32_FLOAT;
            uav.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
            device_->CreateUnorderedAccessView(mvProbeTex_, nullptr, &uav, cpu);
        }
    }
}

void FrameWarpEngine::updateAuxDepthExtractDescriptors(uint32_t slot)
{
    if (!device_ || !auxHeap_ || slot >= kSnapshotSlots)
        return;

    const UINT inc = device_->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    D3D12_CPU_DESCRIPTOR_HANDLE cpu = auxHeap_->GetCPUDescriptorHandleForHeapStart();
    cpu.ptr += static_cast<SIZE_T>(kDepthExtractBaseDesc + slot * 2u) * inc;

    const DepthSnapshot& d = depthRing_[slot];
    if (d.needsExtract && d.rawTex && d.rawSrvFormat != 0u)
    {
        D3D12_SHADER_RESOURCE_VIEW_DESC srv {};
        srv.Format = static_cast<DXGI_FORMAT>(d.rawSrvFormat);
        srv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
        srv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        srv.Texture2D.MipLevels = 1;
        srv.Texture2D.PlaneSlice = 0;
        device_->CreateShaderResourceView(d.rawTex, &srv, cpu);
    }
    cpu.ptr += inc;
    if (d.needsExtract && d.tex)
    {
        D3D12_UNORDERED_ACCESS_VIEW_DESC uav {};
        uav.Format = DXGI_FORMAT_R32_FLOAT;
        uav.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
        device_->CreateUnorderedAccessView(d.tex, nullptr, &uav, cpu);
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
    updateAuxTemporalUpdateDescriptors();
    updateAuxTemporalMaskDescriptors();
    updateAuxMvProbeDescriptors();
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
    retireResource(prevBackbuffer_);
    retireResource(temporalHudConf_[0]);
    retireResource(temporalHudConf_[1]);
    retireResource(edgeBlurTex_);
    retireMirrorPadTextures();
    retireResource(outputTex_);
    colourCopy_ = nullptr;
    uiColorAlphaTex_ = nullptr;
    fgApartTex_ = nullptr;
    fgSceneTex_ = nullptr;
    prevBackbuffer_ = nullptr;
    temporalHudConf_[0] = nullptr;
    temporalHudConf_[1] = nullptr;
    edgeBlurTex_ = nullptr;
    outputTex_ = nullptr;
    texWidth_ = 0;
    texHeight_ = 0;
    texFormat_ = 0;
    temporalHudW_ = 0;
    temporalHudH_ = 0;
    temporalHudFormat_ = 0;
    temporalHudPing_ = 0;
    temporalHud_.reset();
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
    charMaskW_ = 0;
    charMaskH_ = 0;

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
    updateAuxTemporalMaskDescriptors();
    return true;
}

bool FrameWarpEngine::ensureTemporalHudTextures(uint32_t width, uint32_t height, uint32_t dxgiFormat)
{
    if (prevBackbuffer_ && temporalHudConf_[0] && temporalHudConf_[1] && temporalHudW_ == width &&
        temporalHudH_ == height && temporalHudFormat_ == dxgiFormat)
    {
        return true;
    }

    retireResource(prevBackbuffer_);
    retireResource(temporalHudConf_[0]);
    retireResource(temporalHudConf_[1]);
    prevBackbuffer_ = nullptr;
    temporalHudConf_[0] = nullptr;
    temporalHudConf_[1] = nullptr;
    temporalHudW_ = 0;
    temporalHudH_ = 0;
    temporalHudFormat_ = 0;
    temporalHudPing_ = 0;
    temporalHud_.reset();

    const DXGI_FORMAT texFmt = makeReadableColorFormat(static_cast<DXGI_FORMAT>(dxgiFormat));
    const D3D12_HEAP_PROPERTIES defaultHeap = makeHeapProps(D3D12_HEAP_TYPE_DEFAULT);

    const D3D12_RESOURCE_DESC prevDesc = makeTex2DDesc(width, height, texFmt, D3D12_RESOURCE_FLAG_NONE);
    if (FAILED(device_->CreateCommittedResource(&defaultHeap, D3D12_HEAP_FLAG_NONE, &prevDesc,
                                                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, nullptr,
                                                IID_PPV_ARGS(&prevBackbuffer_))))
    {
        return false;
    }

    const D3D12_RESOURCE_DESC confDesc =
        makeTex2DDesc(width, height, DXGI_FORMAT_R8_UNORM, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    for (uint32_t i = 0; i < 2u; ++i)
    {
        if (FAILED(device_->CreateCommittedResource(&defaultHeap, D3D12_HEAP_FLAG_NONE, &confDesc,
                                                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, nullptr,
                                                    IID_PPV_ARGS(&temporalHudConf_[i]))))
        {
            safeRelease(temporalHudConf_[0]);
            safeRelease(temporalHudConf_[1]);
            safeRelease(prevBackbuffer_);
            return false;
        }
    }

    temporalHudW_ = width;
    temporalHudH_ = height;
    temporalHudFormat_ = dxgiFormat;
    updateAuxTemporalUpdateDescriptors();
    updateAuxTemporalMaskDescriptors();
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

void FrameWarpEngine::retireCharacterMaskTexture()
{
    if (!characterMaskTex_)
        return;
    retireResource(characterMaskTex_);
    characterMaskTex_ = nullptr;
    charMaskW_ = 0u;
    charMaskH_ = 0u;
}

bool FrameWarpEngine::ensureCharacterMaskTexture(uint32_t width, uint32_t height)
{
    if (width == 0u || height == 0u)
        return false;
    if (characterMaskTex_ && charMaskW_ == width && charMaskH_ == height)
        return true;

    retireCharacterMaskTexture();
    const D3D12_HEAP_PROPERTIES defaultHeap = makeHeapProps(D3D12_HEAP_TYPE_DEFAULT);
    const D3D12_RESOURCE_DESC desc =
        makeTex2DDesc(width, height, DXGI_FORMAT_R8_UNORM, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    if (FAILED(device_->CreateCommittedResource(&defaultHeap, D3D12_HEAP_FLAG_NONE, &desc,
                                                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, nullptr,
                                                IID_PPV_ARGS(&characterMaskTex_))))
    {
        return false;
    }
    charMaskW_ = width;
    charMaskH_ = height;
    return true;
}

void FrameWarpEngine::retireMirrorPadTextures()
{
    if (!paddedColourTex_ && !paddedBackbufferTex_ && !paddedUiTex_ && !paddedDepthTex_ && !paddedNoWarpMaskTex_ &&
        !paddedOutputTex_)
    {
        return;
    }
    retireResource(paddedColourTex_);
    retireResource(paddedBackbufferTex_);
    retireResource(paddedUiTex_);
    retireResource(paddedDepthTex_);
    retireResource(paddedNoWarpMaskTex_);
    retireResource(paddedOutputTex_);
    paddedColourTex_ = nullptr;
    paddedBackbufferTex_ = nullptr;
    paddedUiTex_ = nullptr;
    paddedDepthTex_ = nullptr;
    paddedNoWarpMaskTex_ = nullptr;
    paddedOutputTex_ = nullptr;
    paddedW_ = 0u;
    paddedH_ = 0u;
    paddedPad_ = 0u;
    paddedFormat_ = 0u;
    paddedDepthW_ = 0u;
    paddedDepthH_ = 0u;
    paddedMaskW_ = 0u;
    paddedMaskH_ = 0u;
}

bool FrameWarpEngine::ensureMirrorPadTextures(uint32_t width, uint32_t height, uint32_t padPx, uint32_t dxgiFormat,
                                              uint32_t depthSubW, uint32_t depthSubH, bool needHudPair, bool needMask)
{
    if (width == 0u || height == 0u || padPx == 0u || depthSubW == 0u || depthSubH == 0u)
        return false;

    const math::MirrorPadLayout padLayout = math::computeMirrorPadLayout(width, height, padPx, depthSubW, depthSubH);
    if (padLayout.paddedW == 0u)
        return false;

    const uint32_t padW = padLayout.paddedW;
    const uint32_t padH = padLayout.paddedH;
    const uint32_t depthPadW = padLayout.paddedDepthW;
    const uint32_t depthPadH = padLayout.paddedDepthH;

    if (paddedW_ != padW || paddedH_ != padH || paddedPad_ != padPx || paddedFormat_ != dxgiFormat ||
        paddedDepthW_ != depthPadW || paddedDepthH_ != depthPadH)
    {
        retireMirrorPadTextures();
    }

    const DXGI_FORMAT texFmt = makeReadableColorFormat(static_cast<DXGI_FORMAT>(dxgiFormat));
    const D3D12_HEAP_PROPERTIES defaultHeap = makeHeapProps(D3D12_HEAP_TYPE_DEFAULT);

    if (!paddedColourTex_)
    {
        const D3D12_RESOURCE_DESC desc = makeTex2DDesc(padW, padH, texFmt, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        if (FAILED(device_->CreateCommittedResource(&defaultHeap, D3D12_HEAP_FLAG_NONE, &desc,
                                                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, nullptr,
                                                    IID_PPV_ARGS(&paddedColourTex_))))
        {
            retireMirrorPadTextures();
            return false;
        }
    }

    if (!paddedOutputTex_)
    {
        const D3D12_RESOURCE_DESC desc = makeTex2DDesc(padW, padH, texFmt, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        if (FAILED(device_->CreateCommittedResource(&defaultHeap, D3D12_HEAP_FLAG_NONE, &desc,
                                                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS, nullptr,
                                                    IID_PPV_ARGS(&paddedOutputTex_))))
        {
            retireMirrorPadTextures();
            return false;
        }
    }

    if (!paddedDepthTex_)
    {
        const D3D12_RESOURCE_DESC desc =
            makeTex2DDesc(depthPadW, depthPadH, DXGI_FORMAT_R32_FLOAT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        if (FAILED(device_->CreateCommittedResource(&defaultHeap, D3D12_HEAP_FLAG_NONE, &desc,
                                                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, nullptr,
                                                    IID_PPV_ARGS(&paddedDepthTex_))))
        {
            retireMirrorPadTextures();
            return false;
        }
    }

    if (needHudPair)
    {
        if (!paddedBackbufferTex_)
        {
            const D3D12_RESOURCE_DESC desc =
                makeTex2DDesc(padW, padH, texFmt, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
            if (FAILED(device_->CreateCommittedResource(&defaultHeap, D3D12_HEAP_FLAG_NONE, &desc,
                                                        D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, nullptr,
                                                        IID_PPV_ARGS(&paddedBackbufferTex_))))
            {
                retireMirrorPadTextures();
                return false;
            }
        }
        if (!paddedUiTex_)
        {
            const D3D12_RESOURCE_DESC desc =
                makeTex2DDesc(padW, padH, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
            if (FAILED(device_->CreateCommittedResource(&defaultHeap, D3D12_HEAP_FLAG_NONE, &desc,
                                                        D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, nullptr,
                                                        IID_PPV_ARGS(&paddedUiTex_))))
            {
                retireMirrorPadTextures();
                return false;
            }
        }
    }

    if (needMask && !paddedNoWarpMaskTex_)
    {
        const D3D12_RESOURCE_DESC desc =
            makeTex2DDesc(padW, padH, DXGI_FORMAT_R8_UNORM, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        if (FAILED(device_->CreateCommittedResource(&defaultHeap, D3D12_HEAP_FLAG_NONE, &desc,
                                                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, nullptr,
                                                    IID_PPV_ARGS(&paddedNoWarpMaskTex_))))
        {
            retireMirrorPadTextures();
            return false;
        }
    }

    paddedW_ = padW;
    paddedH_ = padH;
    paddedPad_ = padPx;
    paddedFormat_ = dxgiFormat;
    paddedDepthW_ = depthPadW;
    paddedDepthH_ = depthPadH;
    paddedMaskW_ = needMask ? padW : 0u;
    paddedMaskH_ = needMask ? padH : 0u;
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

        const D3D12_RESOURCE_DESC texDesc =
            makeTex2DDesc(width, height, DXGI_FORMAT_R32_FLOAT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        if (FAILED(device_->CreateCommittedResource(&defaultHeap, D3D12_HEAP_FLAG_NONE, &texDesc,
                                                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, nullptr,
                                                    IID_PPV_ARGS(&entry.tex))))
        {
            safeRelease(entry.rawTex);
            return false;
        }
    }
    else
    {
        const D3D12_RESOURCE_DESC desc = makeTex2DDesc(width, height, static_cast<DXGI_FORMAT>(readableFormat),
                                                       static_cast<D3D12_RESOURCE_FLAGS>(flags));
        if (FAILED(device_->CreateCommittedResource(&defaultHeap, D3D12_HEAP_FLAG_NONE, &desc,
                                                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, nullptr,
                                                    IID_PPV_ARGS(&entry.tex))))
        {
            return false;
        }
    }

    entry.width = width;
    entry.height = height;
    entry.format = readableFormat;
    entry.rawFormat = needsExtract ? rawFormat : 0u;
    entry.rawSrvFormat = needsExtract ? rawSrvFormat : 0u;
    entry.needsExtract = needsExtract;
    updateAuxDepthExtractDescriptors(slot);
    updateAuxMaskDescriptors(slot);
    updateAuxTemporalMaskDescriptors();
    updateAuxMvProbeDescriptors();
    return true;
}

bool FrameWarpEngine::ensureMvSnapshot(uint32_t slot, uint32_t width, uint32_t height, uint32_t readableFormat)
{
    if (slot >= kSnapshotSlots || width == 0u || height == 0u)
        return false;

    MvSnapshot& entry = mvRing_[slot];
    if (entry.tex && entry.width == width && entry.height == height && entry.format == readableFormat)
        return true;

    retireResource(entry.tex);
    entry = MvSnapshot {};

    const D3D12_HEAP_PROPERTIES defaultHeap = makeHeapProps(D3D12_HEAP_TYPE_DEFAULT);
    const D3D12_RESOURCE_DESC desc =
        makeTex2DDesc(width, height, static_cast<DXGI_FORMAT>(readableFormat), D3D12_RESOURCE_FLAG_NONE);
    if (FAILED(device_->CreateCommittedResource(&defaultHeap, D3D12_HEAP_FLAG_NONE, &desc,
                                                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, nullptr,
                                                IID_PPV_ARGS(&entry.tex))))
    {
        return false;
    }

    entry.width = width;
    entry.height = height;
    entry.format = readableFormat;
    updateAuxMvProbeDescriptors();
    return true;
}

bool FrameWarpEngine::ensureMvProbeTexture()
{
    if (mvProbeTex_)
        return true;

    const D3D12_HEAP_PROPERTIES defaultHeap = makeHeapProps(D3D12_HEAP_TYPE_DEFAULT);
    const D3D12_RESOURCE_DESC desc =
        makeTex2DDesc(8u, 8u, DXGI_FORMAT_R32G32B32A32_FLOAT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    if (FAILED(device_->CreateCommittedResource(&defaultHeap, D3D12_HEAP_FLAG_NONE, &desc,
                                                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, nullptr,
                                                IID_PPV_ARGS(&mvProbeTex_))))
    {
        return false;
    }

    updateAuxMvProbeDescriptors();
    return true;
}

void FrameWarpEngine::snapshotMvOnCmdList(ID3D12GraphicsCommandList* cmdList, const UpscalerFrameInputs& in,
                                          uint32_t slot, int32_t dConsumedX, int32_t dConsumedY, int32_t dArrivedX,
                                          int32_t dArrivedY, uint64_t dtUs)
{
    ID3D12Resource* src = static_cast<ID3D12Resource*>(in.mv);
    if (!initialized_ || !device_ || !cmdList || !src || slot >= kSnapshotSlots)
        return;

    const D3D12_RESOURCE_DESC desc = src->GetDesc();
    if (desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D || desc.SampleDesc.Count != 1)
        return;

    const DXGI_FORMAT readableFmt = makeReadableColorFormat(desc.Format);
    const uint32_t width = static_cast<uint32_t>(desc.Width);
    const uint32_t height = desc.Height;
    if (!ensureMvSnapshot(slot, width, height, static_cast<uint32_t>(readableFmt)))
        return;

    MvSnapshot& entry = mvRing_[slot];
    const bool transitionSrc = shouldTransitionToCopySource(in.mvState);
    const D3D12_RESOURCE_STATES origState = static_cast<D3D12_RESOURCE_STATES>(in.mvState);

    pushTransition(cmdList, entry.tex, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COPY_DEST);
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
    pushTransition(cmdList, entry.tex, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

    const uint32_t outW = (in.outputW != 0u) ? in.outputW : ((in.renderW != 0u) ? in.renderW : width);
    const uint32_t outH = (in.outputH != 0u) ? in.outputH : ((in.renderH != 0u) ? in.renderH : height);
    const float autoFovRad =
        (std::isfinite(in.fovYRad) && in.fovYRad > 0.15f && in.fovYRad < 2.8f) ? in.fovYRad : math::degToRad(60.0f);
    entry.frameId = in.frameId;
    entry.mvW = (in.mvW != 0u && in.mvW <= width) ? in.mvW : width;
    entry.mvH = (in.mvH != 0u && in.mvH <= height) ? in.mvH : height;
    entry.mvScaleX = (std::isfinite(in.mvScaleX) && std::fabs(in.mvScaleX) > 1e-6f) ? in.mvScaleX : 1.0f;
    entry.mvScaleY = (std::isfinite(in.mvScaleY) && std::fabs(in.mvScaleY) > 1e-6f) ? in.mvScaleY : 1.0f;
    entry.fovYRad = (config_.manualFovDeg >= 20.0f && config_.manualFovDeg <= 140.0f)
                        ? math::degToRad(config_.manualFovDeg)
                        : autoFovRad;
    entry.aspect = (outH > 0u) ? (static_cast<float>(outW) / static_cast<float>(outH)) : (16.0f / 9.0f);
    entry.depthInverted = in.depthInverted;
    entry.deltaConsumedX = dConsumedX;
    entry.deltaConsumedY = dConsumedY;
    entry.deltaArrivedX = dArrivedX;
    entry.deltaArrivedY = dArrivedY;
    entry.dtUs = dtUs;
    entry.valid = true;
}

void FrameWarpEngine::processCompletedMvProbes()
{
    if (!fence_)
        return;

    const uint64_t completed = fence_->GetCompletedValue();
    for (uint32_t i = 0; i < kPresentSlots; ++i)
    {
        FrameSlot& s = slots_[i];
        if (!s.mvProbePending || !s.mvProbeMap || completed < s.mvProbeFenceValue)
            continue;

        MvProbeSample samples[64] {};
        for (uint32_t row = 0; row < 8u; ++row)
        {
            std::memcpy(samples + row * 8u, s.mvProbeMap + row * kMvProbeRowPitch, 8u * sizeof(MvProbeSample));
        }

        const MvRotationEstimate est =
            estimateRotationFromMvGrid(samples, s.mvProbeW, s.mvProbeH, s.mvProbeFovYRad, s.mvProbeAspect,
                                       s.mvProbeDepthInverted, s.mvProbeHasDepth);
        if (est.valid)
        {
            cameraTracker_.updateCalibrationFromAngles(est.yawDeg, est.pitchDeg, s.mvProbeDeltaConsumedX,
                                                       s.mvProbeDeltaConsumedY, s.mvProbeDeltaArrivedX,
                                                       s.mvProbeDeltaArrivedY, s.mvProbeDtUs);
        }
        s.mvProbePending = false;
    }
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
    if (!initialized_ || !device_ || !cmdList || !src)
        return;

    const D3D12_RESOURCE_DESC desc = src->GetDesc();
    if (desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D || desc.SampleDesc.Count != 1)
        return;

    DXGI_FORMAT rawFmt = DXGI_FORMAT_UNKNOWN;
    DXGI_FORMAT rawSrvFmt = DXGI_FORMAT_UNKNOWN;
    const bool isPacked = classifyPackedDepthStencil(desc.Format, rawFmt, rawSrvFmt);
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
    if (!initialized_ || !device_ || !cmdList || !src)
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
        safeRelease(mvRing_[i].tex);
        mvRing_[i] = MvSnapshot {};
    }
    for (uint32_t i = 0; i < kPresentSlots; ++i)
    {
        if (slots_[i].matrixBuf && slots_[i].matrixMap)
        {
            slots_[i].matrixBuf->Unmap(0, nullptr);
            slots_[i].matrixMap = nullptr;
        }
        safeRelease(slots_[i].matrixBuf);
        if (slots_[i].temporalMatrixBuf && slots_[i].temporalMatrixMap)
        {
            slots_[i].temporalMatrixBuf->Unmap(0, nullptr);
            slots_[i].temporalMatrixMap = nullptr;
        }
        safeRelease(slots_[i].temporalMatrixBuf);
        if (slots_[i].charMaskCbBuf && slots_[i].charMaskCbMap)
        {
            slots_[i].charMaskCbBuf->Unmap(0, nullptr);
            slots_[i].charMaskCbMap = nullptr;
        }
        safeRelease(slots_[i].charMaskCbBuf);
        if (slots_[i].mvProbeReadback && slots_[i].mvProbeMap)
        {
            D3D12_RANGE emptyRange { 0, 0 };
            slots_[i].mvProbeReadback->Unmap(0, &emptyRange);
            slots_[i].mvProbeMap = nullptr;
        }
        safeRelease(slots_[i].mvProbeReadback);
        slots_[i].mvProbePending = false;
        slots_[i].mvProbeFenceValue = 0;
        safeRelease(slots_[i].alloc);
        slots_[i].fenceValue = 0;
    }
    safeRelease(colourCopy_);
    safeRelease(uiColorAlphaTex_);
    safeRelease(fgApartTex_);
    safeRelease(fgSceneTex_);
    safeRelease(noWarpMaskTex_);
    safeRelease(characterMaskTex_);
    safeRelease(prevBackbuffer_);
    safeRelease(temporalHudConf_[0]);
    safeRelease(temporalHudConf_[1]);
    safeRelease(mvProbeTex_);
    safeRelease(edgeBlurTex_);
    safeRelease(paddedColourTex_);
    safeRelease(paddedBackbufferTex_);
    safeRelease(paddedUiTex_);
    safeRelease(paddedDepthTex_);
    safeRelease(paddedNoWarpMaskTex_);
    safeRelease(paddedOutputTex_);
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
    safeRelease(temporalHudUpdatePso_);
    safeRelease(temporalHudUpdateRootSig_);
    safeRelease(temporalHudMaskPso_);
    safeRelease(temporalHudMaskRootSig_);
    safeRelease(mvProbePso_);
    safeRelease(mvProbeRootSig_);
    safeRelease(depthExtractPso_);
    safeRelease(depthExtractRootSig_);
    safeRelease(mirrorPadRgbaPso_);
    safeRelease(mirrorPadRgbaRootSig_);
    safeRelease(mirrorPadRPso_);
    safeRelease(mirrorPadRRootSig_);
    safeRelease(charMaskPso_);
    safeRelease(charMaskRootSig_);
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
    paddedW_ = 0;
    paddedH_ = 0;
    paddedPad_ = 0;
    paddedFormat_ = 0;
    paddedDepthW_ = 0;
    paddedDepthH_ = 0;
    paddedMaskW_ = 0;
    paddedMaskH_ = 0;
    maskTexWidth_ = 0;
    maskTexHeight_ = 0;
    charMaskW_ = 0;
    charMaskH_ = 0;
    temporalHudW_ = 0;
    temporalHudH_ = 0;
    temporalHudFormat_ = 0;
    temporalHudPing_ = 0;
    lastDepthSlot_ = -1;
    lastHudlessSlot_ = -1;
    lastUpscalerDepthSlot_ = -1;
    lastUpscalerMvSlot_ = -1;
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
    status_.detectedPivotMeters = cameraTracker_.estimatedPivotDistance();

    if (!initialized_ || !status_.ngxReady)
    {
        status_.pausedReason = WarpPauseReason::NgxUnavailable;
        ++status_.skippedFrames;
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
        {
            std::scoped_lock daLock(drawAheadMutex_);
            drawAheadState_.paused = true;
            drawAheadState_.share = 0.0f;
        }
        status_.pausedReason = WarpPauseReason::Disabled;
        ++status_.skippedFrames;
        return false;
    }

    if (!queue || !backbuffer)
    {
        status_.pausedReason = WarpPauseReason::NoCameraConstants;
        ++status_.skippedFrames;
        return false;
    }

    const uint32_t effectiveFrameId = hasPresentingFrameId_ ? presentingFrameId_ : frameId;
    processCompletedMvProbes();

    const bool streamlineFresh = hasSeenStreamlineCam_ && presentCount_ >= lastStreamlineCamPresent_ &&
                                 (presentCount_ - lastStreamlineCamPresent_) <= 16ull;
    const bool streamlineDepthFresh = hasSeenStreamlineDepth_ && presentCount_ >= lastStreamlineDepthPresent_ &&
                                      (presentCount_ - lastStreamlineDepthPresent_) <= 16ull;
    const bool useUniversalPath =
        (config_.cameraSource == CameraSourceMode::Universal) ||
        (config_.cameraSource == CameraSourceMode::Auto && !streamlineFresh && latestUpscalerCam_.valid);
    status_.usingUniversalCamera = useUniversalPath;

    CameraConstants renderedCam {};
    if (useUniversalPath)
    {
        if (!latestUpscalerCam_.valid)
        {
            status_.pausedReason = WarpPauseReason::NoCameraConstants;
            ++status_.skippedFrames;
            ++status_.cameraSkips;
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
        bool exactCamMatch = false;
        if (!cameraTracker_.findCamera(effectiveFrameId, renderedCam, &exactCamMatch) ||
            (hasPresentingFrameId_ && !exactCamMatch))
        {
            status_.pausedReason = WarpPauseReason::NoCameraConstants;
            ++status_.skippedFrames;
            ++status_.cameraSkips;
            return false;
        }
    }

    const bool liveMouse = liveMouseActive_.load(std::memory_order_acquire);
    status_.liveMouseActive = liveMouse;

    CameraConstants latestCam = renderedCam;
    if (!useUniversalPath)
        cameraTracker_.latestCamera(latestCam);
    const uint64_t presentNowUs = RawMouseInput::nowUs();
    const uint32_t cadenceFrameId =
        (!useUniversalPath && hasPresentingFrameId_) ? presentingFrameId_ : latestCam.frameId;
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
        status_.pausedReason = WarpPauseReason::NoCameraConstants;
        ++status_.skippedFrames;
        ++status_.overflowSkips;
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
    uint32_t depthW = 0;
    uint32_t depthH = 0;
    bool usingLiveDepth = false;

    const uint32_t snapSlot = targetFrameId % kSnapshotSlots;
    if (useUniversalPath)
    {
        if (depthRing_[snapSlot].valid && depthRing_[snapSlot].frameId == targetFrameId && depthRing_[snapSlot].tex)
            depthSlot = static_cast<int>(snapSlot);
        else if (lastUpscalerDepthSlot_ >= 0 && depthRing_[lastUpscalerDepthSlot_].valid &&
                 depthRing_[lastUpscalerDepthSlot_].tex)
            depthSlot = lastUpscalerDepthSlot_;
    }
    else
    {
        if (!streamlineDepthFresh && lastUpscalerDepthSlot_ >= 0 && depthRing_[lastUpscalerDepthSlot_].valid &&
            depthRing_[lastUpscalerDepthSlot_].tex)
            depthSlot = lastUpscalerDepthSlot_;
        else if (depthRing_[snapSlot].valid && depthRing_[snapSlot].frameId == targetFrameId &&
                 depthRing_[snapSlot].tex)
            depthSlot = static_cast<int>(snapSlot);
        else if (lastDepthSlot_ >= 0 && depthRing_[lastDepthSlot_].valid && depthRing_[lastDepthSlot_].tex)
            depthSlot = lastDepthSlot_;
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

    if (depthSlot >= 0)
    {
        const DepthSnapshot& d = depthRing_[depthSlot];
        depthTex = d.tex;
        depthW = d.depthW;
        depthH = d.depthH;
        status_.usingDepthSnapshot = true;
    }
    else if (fgPhase.multiplier == 1u && taggedDepth_)
    {
        depthTex = taggedDepth_;
        depthW = taggedDepthW_;
        depthH = taggedDepthH_;
        usingLiveDepth = true;
    }

    if (!depthTex)
    {
        status_.pausedReason = WarpPauseReason::NoCameraConstants;
        ++status_.skippedFrames;
        return false;
    }

    const CameraConstants anchorCam = renderedCam;
    CameraConstants sourceCam = renderedCam;
    if (fgPhase.isGenerated)
    {
        if (!liveMouse)
        {
            status_.pausedReason = WarpPauseReason::NoCameraConstants;
            ++status_.skippedFrames;
            return false;
        }

        CameraConstants prevCam {};
        CameraConstants curCam {};
        if (!cameraTracker_.findCameraPair(targetFrameId, prevCam, curCam))
        {
            status_.pausedReason = WarpPauseReason::NoCameraConstants;
            ++status_.skippedFrames;
            ++status_.cameraSkips;
            return false;
        }

        const float fwdDot = math::vec3Dot(math::vec3Normalize(prevCam.fwd), math::vec3Normalize(curCam.fwd));
        if (fwdDot <= 0.8f)
        {
            status_.pausedReason = WarpPauseReason::NoCameraConstants;
            ++status_.skippedFrames;
            ++status_.cameraSkips;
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
            status_.pausedReason = WarpPauseReason::NoCameraConstants;
            ++status_.skippedFrames;
            ++status_.cameraSkips;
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

    CameraConstants targetCam {};
    float yawDeltaDeg = 0.0f;
    float pitchDeltaDeg = 0.0f;
    WarpPauseReason pauseReason = WarpPauseReason::None;
    if (!cameraTracker_.computeTargetCameraFromAnchor(sourceCam, anchorCam, anchorDx, anchorDy, config_, targetCam,
                                                      yawDeltaDeg, pitchDeltaDeg, pauseReason, reversalScale))
    {
        if (pauseReason == WarpPauseReason::CameraStillDuringMouse)
            temporalHud_.reset();
        {
            std::scoped_lock daLock(drawAheadMutex_);
            drawAheadState_.paused = true;
        }
        status_.pausedReason = pauseReason;
        ++status_.skippedFrames;
        return false;
    }

    // Use camera-centered worldToView (pos = {0, 0, 0}) for both rendered and target
    // to preserve FP32 precision in large worlds (e.g. Night City).
    const Vec3 zeroPos { 0.0f, 0.0f, 0.0f };
    const Mat4 centeredRenderedW2V = math::buildWorldToView(zeroPos, sourceCam.right, sourceCam.up, sourceCam.fwd);
    Mat4 centeredTargetW2V = math::buildWorldToView(zeroPos, targetCam.right, targetCam.up, targetCam.fwd);
    Mat4 targetProj = math::applyProjectionZoom(targetCam.viewToClip, config_.overscanZoomIn, config_.debugZoomOut);

    float matrixPayload[32] {};
    if (!math::buildLatewarpMatrixBuffer(matrixPayload, centeredTargetW2V, targetProj, centeredRenderedW2V,
                                         sourceCam.viewToClip))
    {
        status_.pausedReason = WarpPauseReason::InvalidMatrix;
        ++status_.skippedFrames;
        return false;
    }

    const D3D12_RESOURCE_DESC bbDesc = backbuffer->GetDesc();
    const uint32_t width = static_cast<uint32_t>(bbDesc.Width);
    const uint32_t height = static_cast<uint32_t>(bbDesc.Height);
    const DXGI_FORMAT bbComparableFmt = makeReadableColorFormat(bbDesc.Format);
    if (width == 0 || height == 0 || !ensureTextures(width, height, static_cast<uint32_t>(bbDesc.Format)))
    {
        ++status_.skippedFrames;
        return false;
    }

    // Serialize access to shared GPU textures (colourCopy_, outputTex_, uiColorAlphaTex_,
    // noWarpMaskTex_) and Latewarp's single feature handle across rapid-fire FG presents.
    FrameSlot& slot = slots_[presentCount_ % kPresentSlots];
    const bool needWait = (fenceValue_ > 0 && fence_->GetCompletedValue() < fenceValue_);
    if (needWait)
    {
        fence_->SetEventOnCompletion(fenceValue_, static_cast<HANDLE>(fenceEvent_));
        WaitForSingleObject(static_cast<HANDLE>(fenceEvent_), 100);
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
        ++status_.skippedFrames;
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
    if (depthSlot >= 0 && depthRing_[depthSlot].needsExtract && depthRing_[depthSlot].rawTex &&
        depthRing_[depthSlot].tex && depthExtractPso_ && depthExtractRootSig_ && auxHeap_)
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

                const float hudColorMode = hudColorModeForFormat(bbComparableFmt);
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

    // NoWarpMask: either temporal static-HUD lock (unioned with optional gun mask) in steady 1x
    // when real Streamline HUD-less is unavailable, or the standalone depth-resolution gun mask.
    ID3D12Resource* noWarpMaskForEval = nullptr;
    uint32_t maskW = 0;
    uint32_t maskH = 0;
    bool updatePrevBackbuffer = false;
    uint32_t nextTemporalPing = temporalHudPing_;
    const bool steady1x = !hostFgActive && !fgPhase.isGenerated && fgPhase.multiplier == 1u && fgPhase.isSteady;
    if (!steady1x || !config_.autoStaticHud)
        temporalHud_.reset();

    const bool canAutoStaticHud = config_.autoStaticHud && !useHudPairThisFrame && steady1x && temporalHudUpdatePso_ &&
                                  temporalHudUpdateRootSig_ && temporalHudMaskPso_ && temporalHudMaskRootSig_ &&
                                  auxHeap_ && slot.temporalMatrixBuf && slot.temporalMatrixMap &&
                                  ensureTemporalHudTextures(width, height, static_cast<uint32_t>(bbDesc.Format)) &&
                                  ensureGunMaskTexture(width, height);
    if (canAutoStaticHud)
    {
        float temporalMatPayload[32] {};
        TemporalHudStep hudStep {};
        if (useUniversalPath)
        {
            float predYaw = 0.0f;
            float predPitch = 0.0f;
            if (cameraTracker_.isYawTrusted() && cameraTracker_.isPitchTrusted())
            {
                predYaw = static_cast<float>(lastUpscalerDeltaConsumedX_) * cameraTracker_.signedYawDegPerCount();
                predPitch = static_cast<float>(lastUpscalerDeltaConsumedY_) * cameraTracker_.signedPitchDegPerCount();
            }
            hudStep =
                temporalHud_.prepareFrameFromAngles(targetFrameId, sourceCam, predYaw, predPitch, temporalMatPayload);
        }
        else
        {
            hudStep = temporalHud_.prepareFrame(targetFrameId, sourceCam, temporalMatPayload);
        }
        std::memcpy(slot.temporalMatrixMap, temporalMatPayload, sizeof(temporalMatPayload));

        const uint32_t ping = temporalHudPing_ & 1u;
        const uint32_t writeIdx = 1u - ping;

        ID3D12DescriptorHeap* heaps[] = { auxHeap_ };
        cmdList_->SetDescriptorHeaps(1, heaps);

        // Pass 1: update temporal static-HUD confidence texture.
        pushTransition(cmdList_, temporalHudConf_[writeIdx], D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                       D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        cmdList_->SetComputeRootSignature(temporalHudUpdateRootSig_);
        cmdList_->SetPipelineState(temporalHudUpdatePso_);
        cmdList_->SetComputeRootConstantBufferView(0, slot.temporalMatrixBuf->GetGPUVirtualAddress());

        const float farZ = depthInverted ? 0.0f : 1.0f;
        const float colorMode = hudColorModeForFormat(bbComparableFmt);
        const float resetFlag = hudStep.reset ? 1.0f : 0.0f;
        const float hasTurnFlag = hudStep.hasTurn ? 1.0f : 0.0f;
        const float stillTol = 0.020f;
        const float bgMoveMin = 0.055f;
        uint32_t updConsts[8] {};
        updConsts[0] = width;
        updConsts[1] = height;
        std::memcpy(&updConsts[2], &farZ, sizeof(float));
        std::memcpy(&updConsts[3], &colorMode, sizeof(float));
        std::memcpy(&updConsts[4], &resetFlag, sizeof(float));
        std::memcpy(&updConsts[5], &hasTurnFlag, sizeof(float));
        std::memcpy(&updConsts[6], &stillTol, sizeof(float));
        std::memcpy(&updConsts[7], &bgMoveMin, sizeof(float));
        D3D12_GPU_DESCRIPTOR_HANDLE updGpu {};
        updGpu.ptr = heapGpuStart.ptr + static_cast<UINT64>(kTemporalUpdateBaseDesc + ping * 4u) * descInc;
        cmdList_->SetComputeRoot32BitConstants(1, 8, updConsts, 0);
        cmdList_->SetComputeRootDescriptorTable(2, updGpu);
        cmdList_->Dispatch((width + 7u) / 8u, (height + 7u) / 8u, 1u);
        pushTransition(cmdList_, temporalHudConf_[writeIdx], D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                       D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

        // Pass 2: 3x3 filter static-HUD confidence and union optional first-person gun depth mask.
        const bool depthMatchesFrame =
            depthSlot >= 0 && (depthRing_[depthSlot].frameId == targetFrameId ||
                               (!streamlineDepthFresh && depthSlot == lastUpscalerDepthSlot_));
        const bool readableDepth =
            depthMatchesFrame && (depthRing_[depthSlot].format == static_cast<uint32_t>(DXGI_FORMAT_R32_FLOAT) ||
                                  depthRing_[depthSlot].format == static_cast<uint32_t>(DXGI_FORMAT_R16_UNORM));
        const bool wantGunMask = readableDepth && config_.gunMaskDistanceMeters > 0.01f &&
                                 std::fabs(sourceCam.viewToClip.m[11] - 1.0f) < 1e-3f &&
                                 std::fabs(sourceCam.viewToClip.m[14]) > 1e-6f;
        const float nearestDepth =
            wantGunMask ? (sourceCam.viewToClip.m[10] + sourceCam.viewToClip.m[14] / config_.gunMaskDistanceMeters)
                        : 0.0f;
        const float invFlag = depthInverted ? 1.0f : 0.0f;
        const float useGunFlag = wantGunMask ? 1.0f : 0.0f;
        const float maskThreshold = 0.62f;
        uint32_t depthSubW = 0u;
        uint32_t depthSubH = 0u;
        if (wantGunMask)
        {
            const DepthSnapshot& d = depthRing_[depthSlot];
            depthSubW = (depthW > 0u && depthW <= d.width) ? depthW : d.width;
            depthSubH = (depthH > 0u && depthH <= d.height) ? depthH : d.height;
        }

        pushTransition(cmdList_, noWarpMaskTex_, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                       D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        cmdList_->SetComputeRootSignature(temporalHudMaskRootSig_);
        cmdList_->SetPipelineState(temporalHudMaskPso_);

        uint32_t maskConsts[8] {};
        maskConsts[0] = width;
        maskConsts[1] = height;
        maskConsts[2] = depthSubW;
        maskConsts[3] = depthSubH;
        std::memcpy(&maskConsts[4], &nearestDepth, sizeof(float));
        std::memcpy(&maskConsts[5], &invFlag, sizeof(float));
        std::memcpy(&maskConsts[6], &useGunFlag, sizeof(float));
        std::memcpy(&maskConsts[7], &maskThreshold, sizeof(float));
        D3D12_GPU_DESCRIPTOR_HANDLE maskGpu {};
        if (wantGunMask)
        {
            maskGpu.ptr =
                heapGpuStart.ptr +
                static_cast<UINT64>(kTemporalMaskBaseDesc + (writeIdx * kSnapshotSlots + depthSlot) * 3u) * descInc;
        }
        else
        {
            maskGpu.ptr =
                heapGpuStart.ptr + static_cast<UINT64>(kTemporalMaskNoDepthBaseDesc + writeIdx * 3u) * descInc;
        }
        cmdList_->SetComputeRoot32BitConstants(0, 8, maskConsts, 0);
        cmdList_->SetComputeRootDescriptorTable(1, maskGpu);
        cmdList_->Dispatch((width + 7u) / 8u, (height + 7u) / 8u, 1u);
        pushTransition(cmdList_, noWarpMaskTex_, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                       D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

        noWarpMaskForEval = noWarpMaskTex_;
        maskW = width;
        maskH = height;
        status_.temporalHudActive = true;
        status_.gunMaskActive = wantGunMask;
        updatePrevBackbuffer = true;
        nextTemporalPing = writeIdx;
    }
    else if (config_.gunMaskDistanceMeters > 0.01f && !hostFgActive && !fgPhase.isGenerated &&
             fgPhase.multiplier == 1u && depthSlot >= 0 &&
             (depthRing_[depthSlot].frameId == targetFrameId ||
              (!streamlineDepthFresh && depthSlot == lastUpscalerDepthSlot_)) &&
             gunMaskPso_ && gunMaskRootSig_ && auxHeap_ && std::fabs(sourceCam.viewToClip.m[11] - 1.0f) < 1e-3f &&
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

    // Third-person character protection mask (depth silhouette + optional MV residual).
    const uint32_t presentSlotIdx = static_cast<uint32_t>(presentCount_ % kPresentSlots);
    if (!config_.thirdPersonCharMask)
    {
        retireCharacterMaskTexture();
    }
    else if (!hostFgActive && !fgPhase.isGenerated && depthSlot >= 0 && charMaskPso_ && charMaskRootSig_ && auxHeap_ &&
             slot.charMaskCbBuf && slot.charMaskCbMap &&
             (depthRing_[depthSlot].format == static_cast<uint32_t>(DXGI_FORMAT_R32_FLOAT) ||
              depthRing_[depthSlot].format == static_cast<uint32_t>(DXGI_FORMAT_R16_UNORM)) &&
             std::fabs(sourceCam.viewToClip.m[11] - 1.0f) < 1e-3f && std::fabs(sourceCam.viewToClip.m[14]) > 1e-6f)
    {
        const float pivotDist =
            (config_.thirdPersonPivotMeters >= 0.4f) ? config_.thirdPersonPivotMeters : status_.detectedPivotMeters;
        const DepthSnapshot& d = depthRing_[depthSlot];
        const uint32_t dSubW = (depthW > 0u && depthW <= d.width) ? depthW : d.width;
        const uint32_t dSubH = (depthH > 0u && depthH <= d.height) ? depthH : d.height;
        const uint32_t outMaskW = noWarpMaskForEval ? maskW : dSubW;
        const uint32_t outMaskH = noWarpMaskForEval ? maskH : dSubH;
        if (pivotDist >= 0.4f && outMaskW > 0u && outMaskH > 0u && ensureCharacterMaskTexture(outMaskW, outMaskH))
        {
            Mat4 toPrevClip = math::mat4Identity();
            bool hasMvForCharMask = false;
            const int charMvSlot = (mvSlot >= 0) ? mvSlot : lastUpscalerMvSlot_;
            CameraConstants prevCam {};
            CameraConstants curCam {};
            if (charMvSlot >= 0 && mvRing_[charMvSlot].valid && mvRing_[charMvSlot].tex &&
                cameraTracker_.findCameraPair(targetFrameId, prevCam, curCam))
            {
                const Mat4 curW2V = math::buildWorldToView(zeroPos, curCam.right, curCam.up, curCam.fwd);
                const Vec3 prevPosRel = math::vec3Sub(prevCam.pos, curCam.pos);
                const Mat4 prevW2V = math::buildWorldToView(prevPosRel, prevCam.right, prevCam.up, prevCam.fwd);
                const Mat4 vpCur = math::mat4Mul(curW2V, curCam.viewToClip);
                const Mat4 vpPrev = math::mat4Mul(prevW2V, prevCam.viewToClip);
                Mat4 invVpCur {};
                if (math::mat4Inverse(vpCur, invVpCur))
                {
                    toPrevClip = math::mat4Mul(invVpCur, vpPrev);
                    hasMvForCharMask = true;
                }
            }
            std::memcpy(slot.charMaskCbMap, toPrevClip.m, sizeof(toPrevClip.m));

            const uint32_t baseDesc = kCharMaskBaseDesc + presentSlotIdx * 4u;
            D3D12_CPU_DESCRIPTOR_HANDLE cpu = auxHeap_->GetCPUDescriptorHandleForHeapStart();
            cpu.ptr += static_cast<SIZE_T>(baseDesc) * descInc;

            const DXGI_FORMAT depthFmt = static_cast<DXGI_FORMAT>(d.format);
            D3D12_SHADER_RESOURCE_VIEW_DESC depthSrv {};
            depthSrv.Format = depthFmt;
            depthSrv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
            depthSrv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
            depthSrv.Texture2D.MipLevels = 1;
            device_->CreateShaderResourceView(depthTex, &depthSrv, cpu);

            cpu.ptr += descInc;
            D3D12_SHADER_RESOURCE_VIEW_DESC mvSrv = depthSrv;
            if (hasMvForCharMask)
            {
                mvSrv.Format = makeReadableColorFormat(static_cast<DXGI_FORMAT>(mvRing_[charMvSlot].format));
                device_->CreateShaderResourceView(mvRing_[charMvSlot].tex, &mvSrv, cpu);
            }
            else
            {
                device_->CreateShaderResourceView(depthTex, &depthSrv, cpu);
            }

            cpu.ptr += descInc;
            const bool hasExisting = (noWarpMaskForEval != nullptr);
            if (hasExisting)
            {
                D3D12_SHADER_RESOURCE_VIEW_DESC exSrv = depthSrv;
                exSrv.Format = DXGI_FORMAT_R8_UNORM;
                device_->CreateShaderResourceView(noWarpMaskForEval, &exSrv, cpu);
            }
            else
            {
                device_->CreateShaderResourceView(depthTex, &depthSrv, cpu);
            }

            cpu.ptr += descInc;
            D3D12_UNORDERED_ACCESS_VIEW_DESC outUav {};
            outUav.Format = DXGI_FORMAT_R8_UNORM;
            outUav.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
            device_->CreateUnorderedAccessView(characterMaskTex_, nullptr, &outUav, cpu);

            D3D12_GPU_DESCRIPTOR_HANDLE charGpu = heapGpuStart;
            charGpu.ptr += static_cast<UINT64>(baseDesc) * descInc;

            pushTransition(cmdList_, characterMaskTex_, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                           D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            ID3D12DescriptorHeap* heaps[] = { auxHeap_ };
            cmdList_->SetDescriptorHeaps(1, heaps);
            cmdList_->SetComputeRootSignature(charMaskRootSig_);
            cmdList_->SetPipelineState(charMaskPso_);
            cmdList_->SetComputeRootConstantBufferView(0, slot.charMaskCbBuf->GetGPUVirtualAddress());

            const float projM10 = sourceCam.viewToClip.m[10];
            const float projM14 = sourceCam.viewToClip.m[14];
            const float mvScaleX = hasMvForCharMask ? mvRing_[charMvSlot].mvScaleX : 1.0f;
            const float mvScaleY = hasMvForCharMask ? mvRing_[charMvSlot].mvScaleY : 1.0f;
            const float hasMvFlag = hasMvForCharMask ? 1.0f : 0.0f;
            const float hasExFlag = hasExisting ? 1.0f : 0.0f;
            const float dilation = 2.0f;
            uint32_t cmConsts[16] {};
            cmConsts[0] = outMaskW;
            cmConsts[1] = outMaskH;
            cmConsts[2] = dSubW;
            cmConsts[3] = dSubH;
            cmConsts[4] = hasMvForCharMask ? mvRing_[charMvSlot].mvW : 0u;
            cmConsts[5] = hasMvForCharMask ? mvRing_[charMvSlot].mvH : 0u;
            cmConsts[6] = hasExisting ? maskW : 0u;
            cmConsts[7] = hasExisting ? maskH : 0u;
            std::memcpy(&cmConsts[8], &projM10, sizeof(float));
            std::memcpy(&cmConsts[9], &projM14, sizeof(float));
            std::memcpy(&cmConsts[10], &pivotDist, sizeof(float));
            std::memcpy(&cmConsts[11], &mvScaleX, sizeof(float));
            std::memcpy(&cmConsts[12], &mvScaleY, sizeof(float));
            std::memcpy(&cmConsts[13], &hasMvFlag, sizeof(float));
            std::memcpy(&cmConsts[14], &hasExFlag, sizeof(float));
            std::memcpy(&cmConsts[15], &dilation, sizeof(float));
            cmdList_->SetComputeRoot32BitConstants(1, 16, cmConsts, 0);
            cmdList_->SetComputeRootDescriptorTable(2, charGpu);
            cmdList_->Dispatch((outMaskW + 15u) / 16u, (outMaskH + 15u) / 16u, 1u);
            pushTransition(cmdList_, characterMaskTex_, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                           D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

            noWarpMaskForEval = characterMaskTex_;
            maskW = outMaskW;
            maskH = outMaskH;
            status_.charMaskActive = true;
        }
    }

    // Dispatch lightweight 8x8 motion-vector camera probe in Universal mode so sensitivity
    // auto-calibrates and still-camera menu pause works without Streamline constants.
    bool submitMvProbe = false;
    if (useUniversalPath && mvSlot >= 0 && mvProbePso_ && mvProbeRootSig_ && auxHeap_ && slot.mvProbeReadback &&
        slot.mvProbeMap && ensureMvProbeTexture())
    {
        const MvSnapshot& mvSnap = mvRing_[mvSlot];
        const bool probeHasDepth = (depthSlot == mvSlot) && depthRing_[mvSlot].valid &&
                                   depthRing_[mvSlot].tex != nullptr &&
                                   (depthRing_[mvSlot].format == static_cast<uint32_t>(DXGI_FORMAT_R32_FLOAT) ||
                                    depthRing_[mvSlot].format == static_cast<uint32_t>(DXGI_FORMAT_R16_UNORM));
        const float hasDepthFlag = probeHasDepth ? 1.0f : 0.0f;

        pushTransition(cmdList_, mvProbeTex_, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                       D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        ID3D12DescriptorHeap* heaps[] = { auxHeap_ };
        cmdList_->SetDescriptorHeaps(1, heaps);
        cmdList_->SetComputeRootSignature(mvProbeRootSig_);
        cmdList_->SetPipelineState(mvProbePso_);

        uint32_t probeConsts[8] {};
        probeConsts[0] = mvSnap.mvW;
        probeConsts[1] = mvSnap.mvH;
        probeConsts[2] = probeHasDepth ? depthRing_[mvSlot].depthW : 0u;
        probeConsts[3] = probeHasDepth ? depthRing_[mvSlot].depthH : 0u;
        std::memcpy(&probeConsts[4], &mvSnap.mvScaleX, sizeof(float));
        std::memcpy(&probeConsts[5], &mvSnap.mvScaleY, sizeof(float));
        std::memcpy(&probeConsts[6], &hasDepthFlag, sizeof(float));
        D3D12_GPU_DESCRIPTOR_HANDLE probeGpu {};
        probeGpu.ptr = heapGpuStart.ptr + static_cast<UINT64>(kMvProbeBaseDesc + mvSlot * 3u) * descInc;
        cmdList_->SetComputeRoot32BitConstants(0, 8, probeConsts, 0);
        cmdList_->SetComputeRootDescriptorTable(1, probeGpu);
        cmdList_->Dispatch(1u, 1u, 1u);

        pushTransition(cmdList_, mvProbeTex_, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
        D3D12_TEXTURE_COPY_LOCATION rbDst {};
        rbDst.pResource = slot.mvProbeReadback;
        rbDst.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
        rbDst.PlacedFootprint.Offset = 0;
        rbDst.PlacedFootprint.Footprint.Format = DXGI_FORMAT_R32G32B32A32_FLOAT;
        rbDst.PlacedFootprint.Footprint.Width = 8u;
        rbDst.PlacedFootprint.Footprint.Height = 8u;
        rbDst.PlacedFootprint.Footprint.Depth = 1u;
        rbDst.PlacedFootprint.Footprint.RowPitch = kMvProbeRowPitch;
        D3D12_TEXTURE_COPY_LOCATION rbSrc {};
        rbSrc.pResource = mvProbeTex_;
        rbSrc.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
        rbSrc.SubresourceIndex = 0;
        cmdList_->CopyTextureRegion(&rbDst, 0, 0, 0, &rbSrc, nullptr);
        pushTransition(cmdList_, mvProbeTex_, D3D12_RESOURCE_STATE_COPY_SOURCE,
                       D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

        slot.mvProbeW = mvSnap.mvW;
        slot.mvProbeH = mvSnap.mvH;
        slot.mvProbeFovYRad = mvSnap.fovYRad;
        slot.mvProbeAspect = mvSnap.aspect;
        slot.mvProbeDepthInverted = mvSnap.depthInverted;
        slot.mvProbeHasDepth = probeHasDepth;
        slot.mvProbeDeltaConsumedX = mvSnap.deltaConsumedX;
        slot.mvProbeDeltaConsumedY = mvSnap.deltaConsumedY;
        slot.mvProbeDeltaArrivedX = mvSnap.deltaArrivedX;
        slot.mvProbeDeltaArrivedY = mvSnap.deltaArrivedY;
        slot.mvProbeDtUs = mvSnap.dtUs;
        submitMvProbe = true;
    }

    const uint32_t padPx = std::min<uint32_t>((config_.mirrorEdgePadPx + 7u) & ~7u, 128u);
    if (padPx == 0u)
        retireMirrorPadTextures();

    // Refresh pending mouse delta right before submitting EvaluateFeature, using the same
    // anchor baseline and floorSeq/floorUs so generated and real frames stay locked together.
    const bool canMirrorPad = padPx > 0u && mirrorPadRgbaPso_ && mirrorPadRgbaRootSig_ && mirrorPadRPso_ &&
                              mirrorPadRRootSig_ && auxHeap_ && depthSlot >= 0 &&
                              (depthRing_[depthSlot].format == static_cast<uint32_t>(DXGI_FORMAT_R32_FLOAT) ||
                               depthRing_[depthSlot].format == static_cast<uint32_t>(DXGI_FORMAT_R16_UNORM));
    const uint32_t depthSubW =
        (depthSlot >= 0)
            ? ((depthW > 0u && depthW <= depthRing_[depthSlot].width) ? depthW : depthRing_[depthSlot].width)
            : 0u;
    const uint32_t depthSubH =
        (depthSlot >= 0)
            ? ((depthH > 0u && depthH <= depthRing_[depthSlot].height) ? depthH : depthRing_[depthSlot].height)
            : 0u;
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

    computeAnchorDelta(RawMouseInput::nowUs(), anchorDx, anchorDy, &finalEndUs, &reversalScale);
    if (cameraTracker_.computeTargetCameraFromAnchor(sourceCam, anchorCam, anchorDx, anchorDy, config_, targetCam,
                                                     yawDeltaDeg, pitchDeltaDeg, pauseReason, reversalScale))
    {
        centeredTargetW2V = math::buildWorldToView(zeroPos, targetCam.right, targetCam.up, targetCam.fwd);
        targetProj = math::applyProjectionZoom(targetCam.viewToClip, config_.overscanZoomIn, config_.debugZoomOut);
    }
    targetProjForWarp = targetProj;
    if (useMirrorPad)
    {
        targetProjForWarp.m[0] *= invPadScaleX;
        targetProjForWarp.m[5] *= invPadScaleY;
    }
    math::buildLatewarpMatrixBuffer(matrixPayload, centeredTargetW2V, targetProjForWarp, centeredRenderedW2V,
                                    renderedProjForWarp);
    std::memcpy(slot.matrixMap, matrixPayload, sizeof(matrixPayload));

    if (useMirrorPad)
    {
        const float colorScaleX = padLayout.scaleX;
        const float colorScaleY = padLayout.scaleY;

        ID3D12DescriptorHeap* heaps[] = { auxHeap_ };
        cmdList_->SetDescriptorHeaps(1, heaps);

        const auto dispatchMirrorPad = [&](uint32_t pairIndex, bool isRgba, ID3D12Resource* srcRes, DXGI_FORMAT srcFmt,
                                           ID3D12Resource* dstRes, DXGI_FORMAT dstFmt, uint32_t srcW, uint32_t srcH,
                                           uint32_t dstW, uint32_t dstH, float scaleX, float scaleY, float zeroOutside)
        {
            const uint32_t baseDesc = kMirrorPadBaseDesc + presentSlotIdx * 10u + pairIndex * 2u;
            D3D12_CPU_DESCRIPTOR_HANDLE cpu = auxHeap_->GetCPUDescriptorHandleForHeapStart();
            cpu.ptr += static_cast<SIZE_T>(baseDesc) * descInc;

            D3D12_SHADER_RESOURCE_VIEW_DESC srv {};
            srv.Format = srcFmt;
            srv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
            srv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
            srv.Texture2D.MipLevels = 1;
            device_->CreateShaderResourceView(srcRes, &srv, cpu);

            cpu.ptr += descInc;
            D3D12_UNORDERED_ACCESS_VIEW_DESC uav {};
            uav.Format = dstFmt;
            uav.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
            device_->CreateUnorderedAccessView(dstRes, nullptr, &uav, cpu);

            D3D12_GPU_DESCRIPTOR_HANDLE gpu = heapGpuStart;
            gpu.ptr += static_cast<UINT64>(baseDesc) * descInc;

            pushTransition(cmdList_, dstRes, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                           D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            cmdList_->SetComputeRootSignature(isRgba ? mirrorPadRgbaRootSig_ : mirrorPadRRootSig_);
            cmdList_->SetPipelineState(isRgba ? mirrorPadRgbaPso_ : mirrorPadRPso_);
            uint32_t consts[8] {};
            consts[0] = srcW;
            consts[1] = srcH;
            consts[2] = dstW;
            consts[3] = dstH;
            std::memcpy(&consts[4], &scaleX, sizeof(float));
            std::memcpy(&consts[5], &scaleY, sizeof(float));
            std::memcpy(&consts[6], &zeroOutside, sizeof(float));
            cmdList_->SetComputeRoot32BitConstants(0, 8, consts, 0);
            cmdList_->SetComputeRootDescriptorTable(1, gpu);
            cmdList_->Dispatch((dstW + 7u) / 8u, (dstH + 7u) / 8u, 1u);
            pushTransition(cmdList_, dstRes, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                           D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        };

        dispatchMirrorPad(0u, true, colourForWarp, bbComparableFmt, paddedColourTex_, bbComparableFmt, width, height,
                          paddedW_, paddedH_, colorScaleX, colorScaleY, 0.0f);
        if (useHudPairThisFrame)
        {
            dispatchMirrorPad(1u, true, colourCopy_, bbComparableFmt, paddedBackbufferTex_, bbComparableFmt, width,
                              height, paddedW_, paddedH_, colorScaleX, colorScaleY, 0.0f);
            dispatchMirrorPad(2u, true, uiColorAlphaTex_, DXGI_FORMAT_R8G8B8A8_UNORM, paddedUiTex_,
                              DXGI_FORMAT_R8G8B8A8_UNORM, width, height, paddedW_, paddedH_, colorScaleX, colorScaleY,
                              1.0f);
        }
        dispatchMirrorPad(3u, false, depthTex, static_cast<DXGI_FORMAT>(depthRing_[depthSlot].format), paddedDepthTex_,
                          DXGI_FORMAT_R32_FLOAT, depthSubW, depthSubH, paddedDepthW_, paddedDepthH_, colorScaleX,
                          colorScaleY, 0.0f);
        if (noWarpMaskForEval)
        {
            dispatchMirrorPad(4u, false, noWarpMaskForEval, DXGI_FORMAT_R8_UNORM, paddedNoWarpMaskTex_,
                              DXGI_FORMAT_R8_UNORM, maskW, maskH, paddedW_, paddedH_, colorScaleX, colorScaleY, 1.0f);
        }
    }

    const bool transitionDepth = !useMirrorPad && usingLiveDepth && taggedDepthState_ != UINT32_MAX &&
                                 taggedDepthState_ != 0u &&
                                 (taggedDepthState_ & D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE) == 0u;
    const D3D12_RESOURCE_STATES depthOrigState = static_cast<D3D12_RESOURCE_STATES>(taggedDepthState_);
    if (transitionDepth)
        pushTransition(cmdList_, depthTex, depthOrigState, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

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
        pushTransition(cmdList_, depthTex, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, depthOrigState);

    status_.lastNgxResult = latewarp_.lastResult();
    status_.ngxReady = latewarp_.isReady();
    status_.statusText = latewarp_.status();

    if (evalOk)
    {
        if (useMirrorPad)
        {
            pushTransition(cmdList_, paddedOutputTex_, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                           D3D12_RESOURCE_STATE_COPY_SOURCE);
            pushTransition(cmdList_, backbuffer, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COPY_DEST);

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
            pushTransition(cmdList_, backbuffer, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PRESENT);
            pushTransition(cmdList_, paddedOutputTex_, D3D12_RESOURCE_STATE_COPY_SOURCE,
                           D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            status_.edgeBlurActive = false;
            status_.mirrorEdgePadActive = true;
        }
        else if (const bool runEdgeBlur = config_.edgeBlur && config_.edgeBlurStrength > 0.01f && edgeBlurPso_ &&
                                          edgeBlurRootSig_ && auxHeap_ &&
                                          ensureEdgeBlurTexture(width, height, static_cast<uint32_t>(bbDesc.Format));
                 runEdgeBlur)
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

            const uint32_t edgeBaseDesc = kEdgeBlurDynBaseDesc + presentSlotIdx * 4u;
            D3D12_CPU_DESCRIPTOR_HANDLE eCpu = auxHeap_->GetCPUDescriptorHandleForHeapStart();
            eCpu.ptr += static_cast<SIZE_T>(edgeBaseDesc) * descInc;

            D3D12_SHADER_RESOURCE_VIEW_DESC picSrv {};
            picSrv.Format = bbComparableFmt;
            picSrv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
            picSrv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
            picSrv.Texture2D.MipLevels = 1;
            device_->CreateShaderResourceView(outputTex_, &picSrv, eCpu);

            eCpu.ptr += descInc;
            D3D12_SHADER_RESOURCE_VIEW_DESC covSrv = picSrv;
            covSrv.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
            device_->CreateShaderResourceView(uiColorAlphaTex_, &covSrv, eCpu);

            eCpu.ptr += descInc;
            if (noWarpMaskForEval)
            {
                D3D12_SHADER_RESOURCE_VIEW_DESC mSrv = picSrv;
                mSrv.Format = DXGI_FORMAT_R8_UNORM;
                device_->CreateShaderResourceView(noWarpMaskForEval, &mSrv, eCpu);
            }
            else
            {
                device_->CreateShaderResourceView(uiColorAlphaTex_, &covSrv, eCpu);
            }

            eCpu.ptr += descInc;
            D3D12_UNORDERED_ACCESS_VIEW_DESC outUav {};
            outUav.Format = makeReadableColorFormat(static_cast<DXGI_FORMAT>(edgeBlurFormat_));
            outUav.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
            device_->CreateUnorderedAccessView(edgeBlurTex_, nullptr, &outUav, eCpu);

            const float farZ = depthInverted ? 0.0f : 1.0f;
            const float strength = std::clamp(config_.edgeBlurStrength, 0.1f, 1.5f);
            const float hasCover = useHudPairThisFrame ? 1.0f : 0.0f;
            const float hasMask = noWarpMaskForEval ? 1.0f : 0.0f;
            const float mWf = static_cast<float>(noWarpMaskForEval ? maskW : 0u);
            const float mHf = static_cast<float>(noWarpMaskForEval ? maskH : 0u);
            uint32_t blurConsts[8] {};
            blurConsts[0] = width;
            blurConsts[1] = height;
            std::memcpy(&blurConsts[2], &farZ, sizeof(float));
            std::memcpy(&blurConsts[3], &strength, sizeof(float));
            std::memcpy(&blurConsts[4], &hasCover, sizeof(float));
            std::memcpy(&blurConsts[5], &hasMask, sizeof(float));
            std::memcpy(&blurConsts[6], &mWf, sizeof(float));
            std::memcpy(&blurConsts[7], &mHf, sizeof(float));
            D3D12_GPU_DESCRIPTOR_HANDLE blurGpu {};
            blurGpu.ptr = heapGpuStart.ptr + static_cast<UINT64>(edgeBaseDesc) * descInc;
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

    // Prepare colourCopy_ for next frame's COPY_DEST (and save prevBackbuffer_ if temporal HUD lock ran).
    if (updatePrevBackbuffer && prevBackbuffer_)
    {
        pushTransition(cmdList_, colourCopy_, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                       D3D12_RESOURCE_STATE_COPY_SOURCE);
        pushTransition(cmdList_, prevBackbuffer_, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                       D3D12_RESOURCE_STATE_COPY_DEST);
        cmdList_->CopyResource(prevBackbuffer_, colourCopy_);
        pushTransition(cmdList_, prevBackbuffer_, D3D12_RESOURCE_STATE_COPY_DEST,
                       D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        pushTransition(cmdList_, colourCopy_, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COPY_DEST);
        temporalHudPing_ = nextTemporalPing;
    }
    else
    {
        pushTransition(cmdList_, colourCopy_, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                       D3D12_RESOURCE_STATE_COPY_DEST);
    }

    if (FAILED(cmdList_->Close()))
    {
        ++status_.skippedFrames;
        return false;
    }

    ID3D12CommandList* lists[] = { cmdList_ };
    queue->ExecuteCommandLists(1, lists);
    slot.fenceValue = ++fenceValue_;
    queue->Signal(fence_, slot.fenceValue);
    if (submitMvProbe)
    {
        slot.mvProbeFenceValue = slot.fenceValue;
        slot.mvProbePending = true;
    }

    if (!evalOk)
    {
        status_.pausedReason = WarpPauseReason::NgxUnavailable;
        ++status_.skippedFrames;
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
