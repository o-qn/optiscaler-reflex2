#include "reflex2/framewarp_engine.h"

#include "reflex2/hud_diff_cs_bytecode.h"
#include "reflex2/math.h"

#ifdef _WIN32

#include <cstring>

namespace reflex2
{

namespace
{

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

} // namespace

FrameWarpEngine::~FrameWarpEngine() { shutdown(); }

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
    taggedDepth_ = nullptr;
    taggedDepthW_ = 0;
    taggedDepthH_ = 0;
    taggedDepthState_ = 0;
    taggedHudless_ = nullptr;
    taggedHudlessW_ = 0;
    taggedHudlessH_ = 0;
    taggedHudlessState_ = 0;
    hasValidUiMask_ = false;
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

void FrameWarpEngine::onStreamlineResources(ID3D12Resource* depth, uint32_t depthW, uint32_t depthH,
                                            ID3D12Resource* hudless, uint32_t hudlessW, uint32_t hudlessH,
                                            uint32_t depthState, uint32_t hudlessState)
{
    std::scoped_lock lock(stateMutex_);
    if (depth)
    {
        taggedDepth_ = depth;
        taggedDepthW_ = depthW;
        taggedDepthH_ = depthH;
        taggedDepthState_ = depthState;
    }
    if (hudless)
    {
        taggedHudless_ = hudless;
        taggedHudlessW_ = hudlessW;
        taggedHudlessH_ = hudlessH;
        taggedHudlessState_ = hudlessState;
    }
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
    heapDesc.NumDescriptors = 3;
    heapDesc.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
    if (FAILED(device_->CreateDescriptorHeap(&heapDesc, IID_PPV_ARGS(&hudDiffHeap_))))
    {
        safeRelease(hudDiffPso_);
        safeRelease(hudDiffRootSig_);
        return false;
    }
    return true;
}

bool FrameWarpEngine::ensureTextures(uint32_t width, uint32_t height, uint32_t dxgiFormat)
{
    if (colourCopy_ && outputTex_ && uiColorAlphaTex_ && texWidth_ == width && texHeight_ == height &&
        texFormat_ == dxgiFormat)
        return true;

    safeRelease(colourCopy_);
    safeRelease(hudlessCopy_);
    safeRelease(uiColorAlphaTex_);
    safeRelease(outputTex_);
    texWidth_ = 0;
    texHeight_ = 0;
    texFormat_ = 0;
    hudlessFormat_ = 0;
    hasValidUiMask_ = false;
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
    return true;
}

bool FrameWarpEngine::ensureHudlessCopy(uint32_t width, uint32_t height, uint32_t dxgiFormat)
{
    if (hudlessCopy_ && texWidth_ == width && texHeight_ == height && hudlessFormat_ == dxgiFormat)
        return true;

    safeRelease(hudlessCopy_);
    hudlessFormat_ = 0;

    const DXGI_FORMAT fmt = makeTypelessOrUnormForUav(static_cast<DXGI_FORMAT>(dxgiFormat));
    const D3D12_HEAP_PROPERTIES defaultHeap = makeHeapProps(D3D12_HEAP_TYPE_DEFAULT);
    const D3D12_RESOURCE_DESC desc = makeTex2DDesc(width, height, fmt, D3D12_RESOURCE_FLAG_NONE);
    if (FAILED(device_->CreateCommittedResource(&defaultHeap, D3D12_HEAP_FLAG_NONE, &desc,
                                                D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&hudlessCopy_))))
    {
        return false;
    }

    hudlessFormat_ = dxgiFormat;
    return true;
}

void FrameWarpEngine::releaseD3D12Resources()
{
    if (matrixBuffer_ && matrixMappedPtr_)
    {
        matrixBuffer_->Unmap(0, nullptr);
        matrixMappedPtr_ = nullptr;
    }
    safeRelease(matrixBuffer_);
    safeRelease(colourCopy_);
    safeRelease(hudlessCopy_);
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
    hudlessFormat_ = 0;
    hasValidUiMask_ = false;
    uiMaskInSrvState_ = false;
}

bool FrameWarpEngine::onBeforePresent(ID3D12CommandQueue* queue, ID3D12Resource* backbuffer, uint32_t frameId)
{
    std::scoped_lock lock(stateMutex_);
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

    if (!queue || !backbuffer || !taggedDepth_)
    {
        status_.pausedReason = WarpPauseReason::NoCameraConstants;
        ++status_.skippedFrames;
        return false;
    }

    CameraConstants renderedCam {};
    if (!cameraTracker_.findCamera(frameId, renderedCam))
    {
        status_.pausedReason = WarpPauseReason::NoCameraConstants;
        ++status_.skippedFrames;
        return false;
    }

    CameraConstants latestCam = renderedCam;
    cameraTracker_.latestCamera(latestCam);
    const FgPresentPhase fgPhase = fgCadence_.observePresent(latestCam.frameId, RawMouseInput::nowUs());
    status_.detectedFgMultiplier = fgPhase.multiplier;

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

    int32_t pendingDx = 0;
    int32_t pendingDy = 0;
    rawInput_.ring().sumSince(sourceCam.timestampUs, pendingDx, pendingDy);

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

    bool useHudPairThisFrame = false;
    bool copyHudlessThisFrame = false;
    if (config_.useHudless && taggedHudless_ && hudDiffPso_ && hudDiffRootSig_ && hudDiffHeap_)
    {
        const D3D12_RESOURCE_DESC hlDesc = taggedHudless_->GetDesc();
        const uint32_t hlW = static_cast<uint32_t>(hlDesc.Width);
        const uint32_t hlH = hlDesc.Height;
        if (!fgPhase.isGenerated && hlW == width && hlH == height &&
            ensureHudlessCopy(width, height, static_cast<uint32_t>(hlDesc.Format)))
        {
            const D3D12_RESOURCE_STATES hlOrigState = static_cast<D3D12_RESOURCE_STATES>(taggedHudlessState_);
            const bool transitionHl =
                taggedHudlessState_ != 0 && (taggedHudlessState_ & D3D12_RESOURCE_STATE_COPY_SOURCE) == 0;
            if (transitionHl)
                pushTransition(cmdList_, taggedHudless_, hlOrigState, D3D12_RESOURCE_STATE_COPY_SOURCE);
            cmdList_->CopyResource(hudlessCopy_, taggedHudless_);
            if (transitionHl)
                pushTransition(cmdList_, taggedHudless_, D3D12_RESOURCE_STATE_COPY_SOURCE, hlOrigState);
            pushTransition(cmdList_, hudlessCopy_, D3D12_RESOURCE_STATE_COPY_DEST,
                           D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

            if (uiMaskInSrvState_)
            {
                pushTransition(cmdList_, uiColorAlphaTex_, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                               D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                uiMaskInSrvState_ = false;
            }

            const UINT inc = device_->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
            D3D12_CPU_DESCRIPTOR_HANDLE cpu = hudDiffHeap_->GetCPUDescriptorHandleForHeapStart();

            D3D12_SHADER_RESOURCE_VIEW_DESC srvBb {};
            srvBb.Format = makeTypelessOrUnormForUav(static_cast<DXGI_FORMAT>(bbDesc.Format));
            srvBb.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
            srvBb.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
            srvBb.Texture2D.MipLevels = 1;
            device_->CreateShaderResourceView(colourCopy_, &srvBb, cpu);

            cpu.ptr += inc;
            D3D12_SHADER_RESOURCE_VIEW_DESC srvHl {};
            srvHl.Format = makeTypelessOrUnormForUav(hlDesc.Format);
            srvHl.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
            srvHl.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
            srvHl.Texture2D.MipLevels = 1;
            device_->CreateShaderResourceView(hudlessCopy_, &srvHl, cpu);

            cpu.ptr += inc;
            D3D12_UNORDERED_ACCESS_VIEW_DESC uav {};
            uav.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
            uav.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
            device_->CreateUnorderedAccessView(uiColorAlphaTex_, nullptr, &uav, cpu);

            ID3D12DescriptorHeap* heaps[] = { hudDiffHeap_ };
            cmdList_->SetDescriptorHeaps(1, heaps);
            cmdList_->SetComputeRootSignature(hudDiffRootSig_);
            cmdList_->SetPipelineState(hudDiffPso_);

            uint32_t rootConsts[4] {};
            rootConsts[0] = width;
            rootConsts[1] = height;
            std::memcpy(&rootConsts[2], &config_.hudDiffThreshold, sizeof(float));
            cmdList_->SetComputeRoot32BitConstants(0, 4, rootConsts, 0);
            cmdList_->SetComputeRootDescriptorTable(1, hudDiffHeap_->GetGPUDescriptorHandleForHeapStart());
            cmdList_->Dispatch((width + 7u) / 8u, (height + 7u) / 8u, 1u);

            pushTransition(cmdList_, uiColorAlphaTex_, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                           D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            uiMaskInSrvState_ = true;
            hasValidUiMask_ = true;
            copyHudlessThisFrame = true;
            useHudPairThisFrame = true;
        }
        else if (fgPhase.isGenerated && hasValidUiMask_ && uiMaskInSrvState_)
        {
            useHudPairThisFrame = true;
        }
    }

    // Refresh pending mouse delta right before submitting EvaluateFeature.
    rawInput_.ring().sumSince(sourceCam.timestampUs, pendingDx, pendingDy);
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

    const D3D12_RESOURCE_STATES depthOrigState = static_cast<D3D12_RESOURCE_STATES>(taggedDepthState_);
    const bool transitionDepth =
        taggedDepthState_ != 0 && (taggedDepthState_ & D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE) == 0;
    if (transitionDepth)
        pushTransition(cmdList_, taggedDepth_, depthOrigState, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

    LatewarpInputs inputs {};
    inputs.colour = (copyHudlessThisFrame ? hudlessCopy_ : colourCopy_);
    inputs.backbuffer = useHudPairThisFrame ? colourCopy_ : nullptr;
    inputs.uiColorAlpha = useHudPairThisFrame ? uiColorAlphaTex_ : nullptr;
    inputs.depth = taggedDepth_;
    inputs.output = outputTex_;
    inputs.width = width;
    inputs.height = height;
    inputs.depthWidth = taggedDepthW_ ? taggedDepthW_ : width;
    inputs.depthHeight = taggedDepthH_ ? taggedDepthH_ : height;
    inputs.depthInverted = depthInverted;
    inputs.renderedWorldToView = centeredRenderedW2V.m;
    inputs.renderedViewToClip = sourceCam.viewToClip.m;
    inputs.targetWorldToView = centeredTargetW2V.m;
    inputs.targetViewToClip = targetCam.viewToClip.m;
    inputs.matrixBuffer = matrixBuffer_;

    const bool evalOk = latewarp_.evaluate(cmdList_, inputs);
    status_.hudlessActive = useHudPairThisFrame;

    if (transitionDepth)
        pushTransition(cmdList_, taggedDepth_, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, depthOrigState);

    if (copyHudlessThisFrame)
    {
        pushTransition(cmdList_, hudlessCopy_, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                       D3D12_RESOURCE_STATE_COPY_DEST);
    }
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
