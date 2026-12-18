#include "reflex2/framewarp_engine.h"

#include "reflex2/hud_diff_cs_bytecode.h"
#include "reflex2/math.h"

#ifdef _WIN32

#include <cstring>

namespace reflex2
{

namespace
{

constexpr uint32_t kResourceLifecycleValidUntilPresent = 1u;
constexpr uint64_t kRetireAfterPresents = 60u;

template <typename T> void safeRelease(T*& ptr)
{
    if (ptr)
    {
        ptr->Release();
        ptr = nullptr;
    }
}

void pushTransition(ID3D12GraphicsCommandList* cmdList, ID3D12Resource* res, D3D12_RESOURCE_STATES before,
                    D3D12_RESOURCE_STATES after)
{
    if (!cmdList || !res || before == after)
        return;
    D3D12_RESOURCE_BARRIER b {};
    b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    b.Flags = D3D12_RESOURCE_BARRIER_FLAG_NONE;
    b.Transition.pResource = res;
    b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    b.Transition.StateBefore = before;
    b.Transition.StateAfter = after;
    cmdList->ResourceBarrier(1, &b);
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

DXGI_FORMAT makeTypelessOrUnormForUav(DXGI_FORMAT fmt)
{
    // Swapchain backbuffers commonly use _SRGB formats that disallow UAV creation.
    // Latewarp accepts the matching UNORM format on UAV outputs.
    switch (fmt)
    {
    case DXGI_FORMAT_R8G8B8A8_UNORM_SRGB:
        return DXGI_FORMAT_R8G8B8A8_UNORM;
    case DXGI_FORMAT_B8G8R8A8_UNORM_SRGB:
        return DXGI_FORMAT_B8G8R8A8_UNORM;
    default:
        return fmt;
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

    if (!ensureCommandObjects() || !ensureMatrixBuffer())
    {
        releaseD3D12Resources();
        latewarp_.shutdown();
        status_.ngxReady = false;
        status_.pausedReason = WarpPauseReason::NgxUnavailable;
        status_.statusText = "failed to allocate D3D12 Frame Warp resources";
        return false;
    }

    ensureHudDiffPipeline(); // Optional HUD separation; base warp still works if unavailable.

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
    fgCadence_.reset();

    hasPrevCalibCam_ = false;
    prevCalibTimestampUs_ = 0;
    presentingFrameId_ = 0;
    hasPresentingFrameId_ = false;
    presentCount_ = 0;

    taggedDepth_ = nullptr;
    taggedDepthW_ = 0;
    taggedDepthH_ = 0;
    taggedDepthState_ = 0;
    taggedDepthLifecycle_ = 0;
    taggedHudless_ = nullptr;
    taggedHudlessW_ = 0;
    taggedHudlessH_ = 0;
    taggedHudlessState_ = 0;
    taggedHudlessLifecycle_ = 0;
    lastDepthSlot_ = -1;
    lastHudlessSlot_ = -1;
    uiMaskInSrvState_ = false;
    device_ = nullptr;
    initialized_ = false;
    status_ = WarpStatus {};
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
    out.featureCreated = latewarp_.hasFeature();
    out.outputWidth = latewarp_.outputWidth();
    out.outputHeight = latewarp_.outputHeight();
    return out;
}

void FrameWarpEngine::onRawMouseDelta(int32_t dx, int32_t dy)
{
    if (dx == 0 && dy == 0)
        return;
    rawInput_.ring().push(dx, dy, RawMouseInput::nowUs());
}

void FrameWarpEngine::onStreamlineConstants(const CameraConstants& cam)
{
    if (!cam.valid)
        return;

    CameraConstants stamped = cam;
    if (stamped.timestampUs == 0)
        stamped.timestampUs = RawMouseInput::nowUs();

    cameraTracker_.recordCamera(stamped);

    std::scoped_lock lock(stateMutex_);
    if (hasPrevCalibCam_ && stamped.timestampUs > prevCalibTimestampUs_)
    {
        int32_t dx = 0;
        int32_t dy = 0;
        rawInput_.ring().sumRange(prevCalibTimestampUs_, stamped.timestampUs, dx, dy);
        cameraTracker_.updateCalibration(prevCalibCam_, stamped, dx, dy);
    }
    prevCalibCam_ = stamped;
    prevCalibTimestampUs_ = stamped.timestampUs;
    hasPrevCalibCam_ = true;
}

void FrameWarpEngine::onSimulationStart(uint32_t frameId)
{
    cameraTracker_.recordSimulationStart(frameId, RawMouseInput::nowUs());
}

void FrameWarpEngine::onPresentStart(uint32_t frameId)
{
    std::scoped_lock lock(stateMutex_);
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
    if (depth)
    {
        taggedDepth_ = depth;
        taggedDepthW_ = depthW;
        taggedDepthH_ = depthH;
        taggedDepthState_ = depthState;
        taggedDepthLifecycle_ = depthLifecycle;
    }
    if (hudless)
    {
        taggedHudless_ = hudless;
        taggedHudlessW_ = hudlessW;
        taggedHudlessH_ = hudlessH;
        taggedHudlessState_ = hudlessState;
        taggedHudlessLifecycle_ = hudlessLifecycle;
    }

    if (!initialized_ || !config_.enabled || !cmdList)
        return;

    uint32_t snapFrameId = frameId;
    if (snapFrameId == 0u)
    {
        CameraConstants latest {};
        if (!cameraTracker_.latestCamera(latest))
            return;
        snapFrameId = latest.frameId;
    }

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
    if (taggedDepth_ && !(depthRing_[slot].valid && depthRing_[slot].frameId == frameId))
        snapshotDepthOnCmdList(cmdList, frameId, taggedDepth_, taggedDepthW_, taggedDepthH_, taggedDepthState_);

    if (config_.useHudless && taggedHudless_ && taggedHudlessLifecycle_ != kResourceLifecycleValidUntilPresent &&
        !(hudlessRing_[slot].valid && hudlessRing_[slot].frameId == frameId))
    {
        snapshotHudlessOnCmdList(cmdList, frameId, taggedHudless_, taggedHudlessState_);
    }
}

void FrameWarpEngine::retireResource(ID3D12Resource* res)
{
    if (!res)
        return;
    retiredResources_.push_back(RetiredResource { res, presentCount_ + kRetireAfterPresents });
}

void FrameWarpEngine::flushRetiredResources(bool forceAll)
{
    size_t write = 0;
    for (size_t i = 0; i < retiredResources_.size(); ++i)
    {
        if (forceAll || presentCount_ >= retiredResources_[i].retireAtPresent)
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
    if (cmdAlloc_ && cmdList_ && fence_)
        return true;

    if (FAILED(device_->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&cmdAlloc_))))
        return false;
    if (FAILED(
            device_->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, cmdAlloc_, nullptr, IID_PPV_ARGS(&cmdList_))))
        return false;
    cmdList_->Close();

    if (FAILED(device_->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence_))))
        return false;
    fenceEvent_ = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    return fenceEvent_ != nullptr;
}

bool FrameWarpEngine::ensureMatrixBuffer()
{
    if (matrixBuffer_ && matrixMappedPtr_)
        return true;

    const D3D12_HEAP_PROPERTIES uploadHeap = makeHeapProps(D3D12_HEAP_TYPE_UPLOAD);
    D3D12_RESOURCE_DESC desc {};
    desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    desc.Width = 256; // Constant/Matrix buffer alignment
    desc.Height = 1;
    desc.DepthOrArraySize = 1;
    desc.MipLevels = 1;
    desc.Format = DXGI_FORMAT_UNKNOWN;
    desc.SampleDesc.Count = 1;
    desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;

    if (FAILED(device_->CreateCommittedResource(&uploadHeap, D3D12_HEAP_FLAG_NONE, &desc,
                                                D3D12_RESOURCE_STATE_GENERIC_READ, nullptr,
                                                IID_PPV_ARGS(&matrixBuffer_))))
    {
        return false;
    }

    D3D12_RANGE readRange { 0, 0 };
    if (FAILED(matrixBuffer_->Map(0, &readRange, reinterpret_cast<void**>(&matrixMappedPtr_))))
    {
        safeRelease(matrixBuffer_);
        matrixMappedPtr_ = nullptr;
        return false;
    }
    return true;
}

bool FrameWarpEngine::ensureHudDiffPipeline()
{
    if (hudDiffRootSig_ && hudDiffPso_ && hudDiffHeap_)
        return true;

    using PfnSerializeRootSig =
        HRESULT(WINAPI*)(const D3D12_ROOT_SIGNATURE_DESC*, D3D_ROOT_SIGNATURE_VERSION, ID3DBlob**, ID3DBlob**);
    HMODULE d3d12Mod = GetModuleHandleW(L"d3d12.dll");
    auto serializeRootSig = d3d12Mod ? reinterpret_cast<PfnSerializeRootSig>(reinterpret_cast<void*>(
                                           GetProcAddress(d3d12Mod, "D3D12SerializeRootSignature")))
                                     : nullptr;
    if (!serializeRootSig)
        return false;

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

    const HRESULT rsHr = device_->CreateRootSignature(0, sigBlob->GetBufferPointer(), sigBlob->GetBufferSize(),
                                                      IID_PPV_ARGS(&hudDiffRootSig_));
    safeRelease(sigBlob);
    if (FAILED(rsHr))
        return false;

    D3D12_COMPUTE_PIPELINE_STATE_DESC psoDesc {};
    psoDesc.pRootSignature = hudDiffRootSig_;
    psoDesc.CS.pShaderBytecode = kHudDiffCsBytecode;
    psoDesc.CS.BytecodeLength = sizeof(kHudDiffCsBytecode);
    if (FAILED(device_->CreateComputePipelineState(&psoDesc, IID_PPV_ARGS(&hudDiffPso_))))
    {
        safeRelease(hudDiffRootSig_);
        return false;
    }

    D3D12_DESCRIPTOR_HEAP_DESC heapDesc {};
    heapDesc.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
    heapDesc.NumDescriptors = kSnapshotSlots * 3u;
    heapDesc.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
    if (FAILED(device_->CreateDescriptorHeap(&heapDesc, IID_PPV_ARGS(&hudDiffHeap_))))
    {
        safeRelease(hudDiffPso_);
        safeRelease(hudDiffRootSig_);
        return false;
    }
    return true;
}

void FrameWarpEngine::updateHudDiffSlotDescriptors(uint32_t slot)
{
    if (!device_ || !hudDiffHeap_ || slot >= kSnapshotSlots)
        return;

    const UINT inc = device_->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    D3D12_CPU_DESCRIPTOR_HANDLE cpu = hudDiffHeap_->GetCPUDescriptorHandleForHeapStart();
    cpu.ptr += static_cast<SIZE_T>(slot * 3u) * inc;

    if (colourCopy_ && texFormat_ != 0u)
    {
        D3D12_SHADER_RESOURCE_VIEW_DESC srvBb {};
        srvBb.Format = makeTypelessOrUnormForUav(static_cast<DXGI_FORMAT>(texFormat_));
        srvBb.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
        srvBb.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        srvBb.Texture2D.MipLevels = 1;
        device_->CreateShaderResourceView(colourCopy_, &srvBb, cpu);
    }

    cpu.ptr += inc;
    if (hudlessRing_[slot].tex && hudlessRing_[slot].format != 0u)
    {
        D3D12_SHADER_RESOURCE_VIEW_DESC srvHl {};
        srvHl.Format = makeTypelessOrUnormForUav(static_cast<DXGI_FORMAT>(hudlessRing_[slot].format));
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
}

void FrameWarpEngine::rebuildAllHudDiffDescriptors()
{
    for (uint32_t s = 0; s < kSnapshotSlots; ++s)
        updateHudDiffSlotDescriptors(s);
}

bool FrameWarpEngine::ensureTextures(uint32_t width, uint32_t height, uint32_t dxgiFormat)
{
    if (colourCopy_ && outputTex_ && uiColorAlphaTex_ && texWidth_ == width && texHeight_ == height &&
        texFormat_ == dxgiFormat)
        return true;

    retireResource(colourCopy_);
    retireResource(uiColorAlphaTex_);
    retireResource(outputTex_);
    colourCopy_ = nullptr;
    uiColorAlphaTex_ = nullptr;
    outputTex_ = nullptr;
    texWidth_ = 0;
    texHeight_ = 0;
    texFormat_ = 0;
    uiMaskInSrvState_ = false;

    const DXGI_FORMAT texFmt = makeTypelessOrUnormForUav(static_cast<DXGI_FORMAT>(dxgiFormat));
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

    texWidth_ = width;
    texHeight_ = height;
    texFormat_ = dxgiFormat;
    rebuildAllHudDiffDescriptors();
    return true;
}

bool FrameWarpEngine::ensureDepthSnapshot(uint32_t slot, uint32_t width, uint32_t height, uint32_t readableFormat,
                                          uint32_t flags)
{
    if (slot >= kSnapshotSlots || width == 0 || height == 0)
        return false;

    DepthSnapshot& entry = depthRing_[slot];
    if (entry.tex && entry.width == width && entry.height == height && entry.format == readableFormat)
        return true;

    retireResource(entry.tex);
    entry = DepthSnapshot {};

    const D3D12_HEAP_PROPERTIES defaultHeap = makeHeapProps(D3D12_HEAP_TYPE_DEFAULT);
    const D3D12_RESOURCE_DESC desc = makeTex2DDesc(width, height, static_cast<DXGI_FORMAT>(readableFormat),
                                                   static_cast<D3D12_RESOURCE_FLAGS>(flags));
    if (FAILED(device_->CreateCommittedResource(&defaultHeap, D3D12_HEAP_FLAG_NONE, &desc,
                                                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, nullptr,
                                                IID_PPV_ARGS(&entry.tex))))
    {
        return false;
    }

    entry.width = width;
    entry.height = height;
    entry.format = readableFormat;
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

    const DXGI_FORMAT fmt = makeTypelessOrUnormForUav(static_cast<DXGI_FORMAT>(rawFormat));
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
    updateHudDiffSlotDescriptors(slot);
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

    D3D12_RESOURCE_FLAGS snapFlags = D3D12_RESOURCE_FLAG_NONE;
    const DXGI_FORMAT readableFmt = toReadableDepthFormat(desc.Format, desc.Flags, snapFlags);
    const uint32_t width = static_cast<uint32_t>(desc.Width);
    const uint32_t height = desc.Height;
    const uint32_t slot = frameId % kSnapshotSlots;

    if (!ensureDepthSnapshot(slot, width, height, static_cast<uint32_t>(readableFmt), static_cast<uint32_t>(snapFlags)))
    {
        return;
    }

    DepthSnapshot& entry = depthRing_[slot];
    const bool transitionSrc = shouldTransitionToCopySource(srcState);
    const D3D12_RESOURCE_STATES origState = static_cast<D3D12_RESOURCE_STATES>(srcState);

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
    flushRetiredResources(true);
    for (uint32_t i = 0; i < kSnapshotSlots; ++i)
    {
        safeRelease(depthRing_[i].tex);
        depthRing_[i] = DepthSnapshot {};
        safeRelease(hudlessRing_[i].tex);
        hudlessRing_[i] = HudlessSnapshot {};
    }
    if (matrixBuffer_ && matrixMappedPtr_)
    {
        matrixBuffer_->Unmap(0, nullptr);
        matrixMappedPtr_ = nullptr;
    }
    safeRelease(matrixBuffer_);
    safeRelease(colourCopy_);
    safeRelease(uiColorAlphaTex_);
    safeRelease(outputTex_);
    safeRelease(hudDiffHeap_);
    safeRelease(hudDiffPso_);
    safeRelease(hudDiffRootSig_);
    safeRelease(cmdList_);
    safeRelease(cmdAlloc_);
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
    lastDepthSlot_ = -1;
    lastHudlessSlot_ = -1;
    uiMaskInSrvState_ = false;
}

bool FrameWarpEngine::onBeforePresent(ID3D12CommandQueue* queue, ID3D12Resource* backbuffer, uint32_t frameId)
{
    std::scoped_lock lock(stateMutex_);
    ++presentCount_;
    flushRetiredResources(false);

    status_.warpedThisFrame = false;
    status_.hudlessActive = false;

    if (!initialized_ || !status_.ngxReady)
    {
        status_.pausedReason = WarpPauseReason::NgxUnavailable;
        ++status_.skippedFrames;
        return false;
    }

    if (!config_.enabled)
    {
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

    CameraConstants renderedCam {};
    if (!cameraTracker_.findCamera(effectiveFrameId, renderedCam, nullptr))
    {
        status_.pausedReason = WarpPauseReason::NoCameraConstants;
        ++status_.skippedFrames;
        return false;
    }

    CameraConstants latestCam = renderedCam;
    cameraTracker_.latestCamera(latestCam);
    const uint64_t presentNowUs = RawMouseInput::nowUs();
    const FgPresentPhase fgPhase = fgCadence_.observePresent(latestCam.frameId, presentNowUs);
    status_.detectedFgMultiplier = fgPhase.multiplier;

    // Pick a frame-matched depth snapshot. Never read live game depth while FG is active.
    ID3D12Resource* depthTex = nullptr;
    uint32_t depthW = 0;
    uint32_t depthH = 0;
    bool usingLiveDepth = false;

    const uint32_t snapSlot = effectiveFrameId % kSnapshotSlots;
    if (depthRing_[snapSlot].valid && depthRing_[snapSlot].frameId == effectiveFrameId && depthRing_[snapSlot].tex)
    {
        depthTex = depthRing_[snapSlot].tex;
        depthW = depthRing_[snapSlot].depthW;
        depthH = depthRing_[snapSlot].depthH;
    }
    else if (lastDepthSlot_ >= 0 && depthRing_[lastDepthSlot_].valid && depthRing_[lastDepthSlot_].tex)
    {
        const DepthSnapshot& d = depthRing_[lastDepthSlot_];
        depthTex = d.tex;
        depthW = d.depthW;
        depthH = d.depthH;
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

    CameraConstants sourceCam = renderedCam;
    if (fgPhase.isGenerated)
    {
        CameraConstants prevCam {};
        CameraConstants curCam {};
        if (cameraTracker_.latestTwoCameras(prevCam, curCam))
            sourceCam = interpolateCamera(prevCam, curCam, fgPhase.phaseT);
        else
            sourceCam = latestCam;
    }

    // Determine mouse lookback window capped by config_.maxMouseWindowMs.
    uint64_t baseMouseUs = sourceCam.timestampUs;
    if (!fgPhase.isGenerated)
    {
        uint64_t simUs = 0;
        if (cameraTracker_.findSimulationStart(sourceCam.frameId, simUs))
            baseMouseUs = simUs;
    }

    const uint64_t targetEndUs =
        (presentNowUs > fgPhase.targetEarlierUs) ? (presentNowUs - fgPhase.targetEarlierUs) : presentNowUs;
    const uint64_t windowStartUs =
        CameraTracker::clampMouseWindowStartUs(baseMouseUs, targetEndUs, config_.maxMouseWindowMs);

    int32_t pendingDx = 0;
    int32_t pendingDy = 0;
    rawInput_.ring().sumRange(windowStartUs, targetEndUs, pendingDx, pendingDy);

    CameraConstants targetCam {};
    float yawDeltaDeg = 0.0f;
    float pitchDeltaDeg = 0.0f;
    WarpPauseReason pauseReason = WarpPauseReason::None;
    if (!cameraTracker_.computeTargetCamera(sourceCam, pendingDx, pendingDy, config_, targetCam, yawDeltaDeg,
                                            pitchDeltaDeg, pauseReason))
    {
        status_.pausedReason = pauseReason;
        ++status_.skippedFrames;
        return false;
    }

    // Use camera-centered worldToView (pos = {0, 0, 0}) for both rendered and target
    // to preserve FP32 precision in large worlds (e.g. Night City).
    const Vec3 zeroPos { 0.0f, 0.0f, 0.0f };
    const Mat4 centeredRenderedW2V = math::buildWorldToView(zeroPos, sourceCam.right, sourceCam.up, sourceCam.fwd);
    Mat4 centeredTargetW2V = math::buildWorldToView(zeroPos, targetCam.right, targetCam.up, targetCam.fwd);

    float matrixPayload[32] {};
    if (!math::buildLatewarpMatrixBuffer(matrixPayload, centeredTargetW2V, targetCam.viewToClip, centeredRenderedW2V,
                                         sourceCam.viewToClip))
    {
        status_.pausedReason = WarpPauseReason::InvalidMatrix;
        ++status_.skippedFrames;
        return false;
    }

    const D3D12_RESOURCE_DESC bbDesc = backbuffer->GetDesc();
    const uint32_t width = static_cast<uint32_t>(bbDesc.Width);
    const uint32_t height = static_cast<uint32_t>(bbDesc.Height);
    const DXGI_FORMAT bbComparableFmt = makeTypelessOrUnormForUav(bbDesc.Format);
    if (width == 0 || height == 0 || !ensureTextures(width, height, static_cast<uint32_t>(bbDesc.Format)))
    {
        ++status_.skippedFrames;
        return false;
    }

    // Ensure previous Frame Warp submission finished before resetting our single allocator.
    if (fenceValue_ > 0 && fence_->GetCompletedValue() < fenceValue_)
    {
        fence_->SetEventOnCompletion(fenceValue_, static_cast<HANDLE>(fenceEvent_));
        WaitForSingleObject(static_cast<HANDLE>(fenceEvent_), 100);
    }

    if (FAILED(cmdAlloc_->Reset()) || FAILED(cmdList_->Reset(cmdAlloc_, nullptr)))
    {
        ++status_.skippedFrames;
        return false;
    }

    // Copy rendered backbuffer into colourCopy_ for Latewarp SRV input.
    pushTransition(cmdList_, backbuffer, D3D12_RESOURCE_STATE_PRESENT, D3D12_RESOURCE_STATE_COPY_SOURCE);
    cmdList_->CopyResource(colourCopy_, backbuffer);
    pushTransition(cmdList_, colourCopy_, D3D12_RESOURCE_STATE_COPY_DEST,
                   D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

    // Only separate HUD on real base frames with matching dimensions & format (never reuse stale mask on FG frames).
    bool useHudPairThisFrame = false;
    ID3D12Resource* hudlessForWarp = nullptr;
    if (config_.useHudless && !fgPhase.isGenerated && hudDiffPso_ && hudDiffRootSig_ && hudDiffHeap_)
    {
        int hudSlot = -1;
        if (hudlessRing_[snapSlot].valid && hudlessRing_[snapSlot].frameId == effectiveFrameId &&
            hudlessRing_[snapSlot].tex)
        {
            hudSlot = static_cast<int>(snapSlot);
        }
        else if (fgPhase.multiplier == 1u && lastHudlessSlot_ >= 0 && hudlessRing_[lastHudlessSlot_].valid &&
                 hudlessRing_[lastHudlessSlot_].tex)
        {
            hudSlot = lastHudlessSlot_;
        }

        bool validHudSlot = false;
        if (hudSlot >= 0)
        {
            const HudlessSnapshot& hl = hudlessRing_[hudSlot];
            const DXGI_FORMAT hlComparableFmt = makeTypelessOrUnormForUav(static_cast<DXGI_FORMAT>(hl.format));
            validHudSlot = (hl.width == width && hl.height == height && hlComparableFmt == bbComparableFmt);
        }

        // Fallback for eValidUntilPresent HUD-less tags in 1x mode when no snapshot was taken earlier.
        if (!validHudSlot && fgPhase.multiplier == 1u && taggedHudless_ &&
            taggedHudlessLifecycle_ == kResourceLifecycleValidUntilPresent)
        {
            const D3D12_RESOURCE_DESC hlDesc = taggedHudless_->GetDesc();
            const DXGI_FORMAT hlComparableFmt = makeTypelessOrUnormForUav(hlDesc.Format);
            if (static_cast<uint32_t>(hlDesc.Width) == width && hlDesc.Height == height &&
                hlComparableFmt == bbComparableFmt)
            {
                snapshotHudlessOnCmdList(cmdList_, effectiveFrameId, taggedHudless_, taggedHudlessState_);
                hudSlot = static_cast<int>(effectiveFrameId % kSnapshotSlots);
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

            const UINT inc = device_->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
            D3D12_GPU_DESCRIPTOR_HANDLE gpu = hudDiffHeap_->GetGPUDescriptorHandleForHeapStart();
            gpu.ptr += static_cast<UINT64>(hudSlot * 3) * inc;

            ID3D12DescriptorHeap* heaps[] = { hudDiffHeap_ };
            cmdList_->SetDescriptorHeaps(1, heaps);
            cmdList_->SetComputeRootSignature(hudDiffRootSig_);
            cmdList_->SetPipelineState(hudDiffPso_);

            uint32_t rootConsts[4] {};
            rootConsts[0] = width;
            rootConsts[1] = height;
            std::memcpy(&rootConsts[2], &config_.hudDiffThreshold, sizeof(float));
            cmdList_->SetComputeRoot32BitConstants(0, 4, rootConsts, 0);
            cmdList_->SetComputeRootDescriptorTable(1, gpu);
            cmdList_->Dispatch((width + 7u) / 8u, (height + 7u) / 8u, 1u);

            pushTransition(cmdList_, uiColorAlphaTex_, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                           D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            uiMaskInSrvState_ = true;
            hudlessForWarp = hl.tex;
            useHudPairThisFrame = true;
        }
    }

    // Refresh pending mouse delta right before submitting EvaluateFeature.
    const uint64_t evalNowUs = RawMouseInput::nowUs();
    const uint64_t evalEndUs =
        (evalNowUs > fgPhase.targetEarlierUs) ? (evalNowUs - fgPhase.targetEarlierUs) : evalNowUs;
    const uint64_t evalStartUs =
        CameraTracker::clampMouseWindowStartUs(baseMouseUs, evalEndUs, config_.maxMouseWindowMs);
    rawInput_.ring().sumRange(evalStartUs, evalEndUs, pendingDx, pendingDy);
    if (cameraTracker_.computeTargetCamera(sourceCam, pendingDx, pendingDy, config_, targetCam, yawDeltaDeg,
                                           pitchDeltaDeg, pauseReason))
    {
        centeredTargetW2V = math::buildWorldToView(zeroPos, targetCam.right, targetCam.up, targetCam.fwd);
        math::buildLatewarpMatrixBuffer(matrixPayload, centeredTargetW2V, targetCam.viewToClip, centeredRenderedW2V,
                                        sourceCam.viewToClip);
    }
    std::memcpy(matrixMappedPtr_, matrixPayload, sizeof(matrixPayload));

    bool depthInverted = sourceCam.depthInverted;
    if (config_.depthInvertedOverride == DepthInversionOverride::ForceNormal)
        depthInverted = false;
    else if (config_.depthInvertedOverride == DepthInversionOverride::ForceInverted)
        depthInverted = true;

    const bool transitionDepth = usingLiveDepth && taggedDepthState_ != UINT32_MAX && taggedDepthState_ != 0u &&
                                 (taggedDepthState_ & D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE) == 0u;
    const D3D12_RESOURCE_STATES depthOrigState = static_cast<D3D12_RESOURCE_STATES>(taggedDepthState_);
    if (transitionDepth)
        pushTransition(cmdList_, depthTex, depthOrigState, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

    LatewarpInputs inputs {};
    inputs.colour = useHudPairThisFrame ? hudlessForWarp : colourCopy_;
    inputs.backbuffer = useHudPairThisFrame ? colourCopy_ : nullptr;
    inputs.uiColorAlpha = useHudPairThisFrame ? uiColorAlphaTex_ : nullptr;
    inputs.depth = depthTex;
    inputs.output = outputTex_;
    inputs.width = width;
    inputs.height = height;
    inputs.depthWidth = depthW ? depthW : width;
    inputs.depthHeight = depthH ? depthH : height;
    inputs.depthInverted = depthInverted;
    inputs.renderedWorldToView = centeredRenderedW2V.m;
    inputs.renderedViewToClip = sourceCam.viewToClip.m;
    inputs.targetWorldToView = centeredTargetW2V.m;
    inputs.targetViewToClip = targetCam.viewToClip.m;
    inputs.matrixBuffer = matrixBuffer_;

    const bool evalOk = latewarp_.evaluate(cmdList_, inputs);
    status_.hudlessActive = useHudPairThisFrame;

    if (transitionDepth)
        pushTransition(cmdList_, depthTex, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, depthOrigState);

    status_.lastNgxResult = latewarp_.lastResult();
    status_.ngxReady = latewarp_.isReady();
    status_.statusText = latewarp_.status();

    if (evalOk)
    {
        pushTransition(cmdList_, outputTex_, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
        pushTransition(cmdList_, backbuffer, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COPY_DEST);
        cmdList_->CopyResource(backbuffer, outputTex_);
        pushTransition(cmdList_, backbuffer, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PRESENT);
        pushTransition(cmdList_, outputTex_, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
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
        ++status_.skippedFrames;
        return false;
    }

    ID3D12CommandList* lists[] = { cmdList_ };
    queue->ExecuteCommandLists(1, lists);
    queue->Signal(fence_, ++fenceValue_);

    if (!evalOk)
    {
        status_.pausedReason = WarpPauseReason::NgxUnavailable;
        ++status_.skippedFrames;
        return false;
    }

    status_.pausedReason = WarpPauseReason::None;
    status_.warpedThisFrame = true;
    status_.lastYawDeltaDeg = yawDeltaDeg;
    status_.lastPitchDeltaDeg = pitchDeltaDeg;
    ++status_.warpedFrames;
    return true;
}

} // namespace reflex2

#endif
