#include "reflex2/framewarp_engine.h"

#ifdef _WIN32

#include "d3d12_helpers.h"
#include "reflex2/fg_depth_and_hud.h"
#include "reflex2/math.h"
#include "reflex2/temporal_border.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace reflex2
{

void FrameWarpEngine::processCompletedMvProbes()
{
    if (!fence_ || deviceLost_)
        return;

    const uint64_t completed = fence_->GetCompletedValue();
    if (d3d12::isDeviceRemovedFence(completed))
    {
        markDeviceLost("D3D12 device removed (fence sentinel)");
        return;
    }
    bool skipMvCalib = false;
    {
        const uint64_t nowUs = RawMouseInput::nowUs();
        std::scoped_lock lock(stateMutex_);
        const bool slCamFresh = isTimestampFreshUs(hasSeenStreamlineCam_, lastStreamlineCamUs_, nowUs);
        skipMvCalib = (presentConfig_.cameraSource == CameraSourceMode::Streamline) ||
                      (presentConfig_.cameraSource == CameraSourceMode::Auto && slCamFresh);
    }

    for (uint32_t i = 0; i < kPresentSlots; ++i)
    {
        FrameSlot& s = slots_[i];
        if (!s.mvProbePending || !s.mvProbeMap || completed < s.mvProbeFenceValue)
            continue;

        if (s.mvProbeIs16x12)
        {
            MvProbeSample samples[d3d12::kMvProbe16x12Width * d3d12::kMvProbe16x12Height] {};
            for (uint32_t row = 0; row < d3d12::kMvProbe16x12Height; ++row)
            {
                std::memcpy(samples + row * d3d12::kMvProbe16x12Width,
                            s.mvProbeMap + row * d3d12::kMvProbe16x12RowPitch,
                            d3d12::kMvProbe16x12Width * sizeof(MvProbeSample));
            }

            const float projM10 = (s.mvProbeHasDepth && s.mvProbeHasProjParams) ? s.mvProbeProjM10 : 0.0f;
            const float projM14 = (s.mvProbeHasDepth && s.mvProbeHasProjParams) ? s.mvProbeProjM14 : 0.0f;
            MvCamera6DofEstimate est6 {};
            if (estimateCamera6DofFromMvGrid(samples, d3d12::kMvProbe16x12Width * d3d12::kMvProbe16x12Height,
                                             s.mvProbeFovYRad, s.mvProbeAspect, s.mvProbeDepthInverted, projM10,
                                             projM14, est6, s.mvProbeW, s.mvProbeH))
            {
                const bool discontinuity =
                    !hasLastVirtualPitchFrameId_ || s.mvProbeFrameId < lastVirtualPitchFrameId_ ||
                    (s.mvProbeFrameId - lastVirtualPitchFrameId_) > 4u || s.mvProbeDtUs > 250000ull;
                if (discontinuity)
                    virtualPitchEstimator_.reset();

                virtualPitchEstimator_.update(est6.yawDeg, est6.pitchDeg, est6.rollDeg);
                lastVirtualPitchFrameId_ = s.mvProbeFrameId;
                hasLastVirtualPitchFrameId_ = true;

                if (!skipMvCalib)
                {
                    const float worldYawDeg = virtualPitchEstimator_.worldUpYawDeg(est6.yawDeg, est6.rollDeg);
                    cameraTracker_.updateCalibrationFromAngles(worldYawDeg, est6.pitchDeg, s.mvProbeDeltaConsumedX,
                                                               s.mvProbeDeltaConsumedY, s.mvProbeDeltaArrivedX,
                                                               s.mvProbeDeltaArrivedY, s.mvProbeDtUs, s.mvProbeFovYRad);
                }
            }
        }
        else
        {
            MvProbeSample samples[64] {};
            for (uint32_t row = 0; row < 8u; ++row)
            {
                std::memcpy(samples + row * 8u, s.mvProbeMap + row * d3d12::kMvProbeRowPitch,
                            8u * sizeof(MvProbeSample));
            }

            const MvRotationEstimate est =
                estimateRotationFromMvGrid(samples, s.mvProbeW, s.mvProbeH, s.mvProbeFovYRad, s.mvProbeAspect,
                                           s.mvProbeDepthInverted, s.mvProbeHasDepth);
            if (est.valid && !skipMvCalib)
            {
                cameraTracker_.updateCalibrationFromAngles(est.yawDeg, est.pitchDeg, s.mvProbeDeltaConsumedX,
                                                           s.mvProbeDeltaConsumedY, s.mvProbeDeltaArrivedX,
                                                           s.mvProbeDeltaArrivedY, s.mvProbeDtUs, s.mvProbeFovYRad);
            }
        }
        s.mvProbeIs16x12 = false;
        s.mvProbeHasProjParams = false;
        s.mvProbePending = false;
    }
}

bool FrameWarpEngine::dispatchDepthExtractPass(uint32_t presentSlotIdx, int depthSlot, bool depthFromUpscaler)
{
    if (depthSlot < 0 || !depthExtractPso_ || !depthExtractRootSig_ || !auxHeap_)
        return false;

    const DepthSnapshot& d = depthSnapshotAt(depthSlot, depthFromUpscaler);
    if (!d.needsExtract || d.extracted || !d.rawTex || !d.tex || d.rawSrvFormat == 0u)
        return false;

    D3D12_CPU_DESCRIPTOR_HANDLE cpu {};
    D3D12_GPU_DESCRIPTOR_HANDLE gpu {};
    UINT descInc = 0;
    d3d12::auxDescriptorHandles(device_, auxHeap_, presentSlotIdx, d3d12::kSlotDepthExtractOff, cpu, gpu, descInc);
    d3d12::writeTex2DSrv(device_, d.rawTex, static_cast<DXGI_FORMAT>(d.rawSrvFormat), cpu, 0u);
    cpu.ptr += descInc;
    d3d12::writeTex2DUav(device_, d.tex, DXGI_FORMAT_R32_FLOAT, cpu);

    d3d12::pushTransition(cmdList_, d.tex, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                          D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    cmdList_->SetComputeRootSignature(depthExtractRootSig_);
    cmdList_->SetPipelineState(depthExtractPso_);
    uint32_t extConsts[4] { d.width, d.height, 0u, 0u };
    cmdList_->SetComputeRoot32BitConstants(0, 4, extConsts, 0);
    cmdList_->SetComputeRootDescriptorTable(1, gpu);
    cmdList_->Dispatch((d.width + 7u) / 8u, (d.height + 7u) / 8u, 1u);
    d3d12::pushTransition(cmdList_, d.tex, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                          D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    return true;
}

bool FrameWarpEngine::dispatchDepthPrepPass(uint32_t presentSlotIdx, ID3D12Resource* srcDepth, uint32_t srcSrvFmt,
                                            uint32_t srcW, uint32_t srcH, uint32_t depthSubW, uint32_t depthSubH,
                                            bool isPackedExtract, ID3D12Resource* cleanDepthOut,
                                            const CameraConstants& sourceCam, bool depthInverted, bool wantGunMask,
                                            bool& outPyramidReady, bool& outGunMaskReady)
{
    outPyramidReady = false;
    outGunMaskReady = false;

    if (!depthPrepPso_ || !depthPrepRootSig_ || !auxHeap_ || !srcDepth || srcW == 0u || srcH == 0u)
        return false;
    if (isPackedExtract && !cleanDepthOut)
        return false;

    const uint32_t dispatchW = (depthSubW > 0u && depthSubW <= srcW) ? depthSubW : srcW;
    const uint32_t dispatchH = (depthSubH > 0u && depthSubH <= srcH) ? depthSubH : srcH;
    const bool needCleanSink = !isPackedExtract;
    if (!ensureDepthPyramidTexture(dispatchW, dispatchH, needCleanSink))
        return false;

    ID3D12Resource* cleanOut = isPackedExtract ? cleanDepthOut : depthPrepCleanTex_;
    if (!cleanOut || !depthPyramidTex_)
        return false;

    // When gun mask is requested, size noWarpMaskTex_ to match depth_prep_cs exactly.
    // Otherwise reuse an existing mask texture (e.g. sized for temporal HUD) to avoid resize thrash.
    if (wantGunMask || !noWarpMaskTex_)
    {
        if (!ensureGunMaskTexture(dispatchW, dispatchH))
            return false;
    }

    float effM10 = 0.0f;
    float projM14 = 0.0f;
    float gunDistMeters = 0.0f;
    bool effectiveGun = false;
    if (wantGunMask && presentConfig_.gunMaskDistanceMeters > 0.01f && depthInverted == sourceCam.depthInverted)
    {
        DepthMaskProjectionParams gunProj {};
        if (tryComputeDepthMaskProjectionParams(sourceCam.viewToClip, presentConfig_.gunMaskDistanceMeters, gunProj))
        {
            effM10 = gunProj.effM10;
            projM14 = gunProj.m14;
            gunDistMeters = presentConfig_.gunMaskDistanceMeters;
            effectiveGun = true;
        }
    }

    D3D12_CPU_DESCRIPTOR_HANDLE cpu {};
    D3D12_GPU_DESCRIPTOR_HANDLE gpu {};
    UINT descInc = 0;
    d3d12::auxDescriptorHandles(device_, auxHeap_, presentSlotIdx, d3d12::kSlotDepthPrepOff, cpu, gpu, descInc);
    d3d12::writeTex2DSrv(device_, srcDepth, static_cast<DXGI_FORMAT>(srcSrvFmt), cpu, 0u);
    cpu.ptr += descInc;
    d3d12::writeTex2DUav(device_, cleanOut, DXGI_FORMAT_R32_FLOAT, cpu);
    cpu.ptr += descInc;
    d3d12::writeTex2DUav(device_, depthPyramidTex_, DXGI_FORMAT_R32G32_FLOAT, cpu);
    cpu.ptr += descInc;
    d3d12::writeTex2DUav(device_, noWarpMaskTex_, DXGI_FORMAT_R8_UNORM, cpu);

    d3d12::BarrierBatch<4> preBarriers;
    if (isPackedExtract)
    {
        preBarriers.transition(cmdList_, cleanOut, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                               D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    }
    preBarriers.transition(cmdList_, depthPyramidTex_, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                           D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    preBarriers.transition(cmdList_, noWarpMaskTex_, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                           D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    preBarriers.flush(cmdList_);

    cmdList_->SetComputeRootSignature(depthPrepRootSig_);
    cmdList_->SetPipelineState(depthPrepPso_);

    const float invFlag = depthInverted ? 1.0f : 0.0f;
    uint32_t prepConsts[8] {};
    prepConsts[0] = dispatchW;
    prepConsts[1] = dispatchH;
    prepConsts[2] = depthPyramidW_;
    prepConsts[3] = depthPyramidH_;
    std::memcpy(&prepConsts[4], &effM10, sizeof(float));
    std::memcpy(&prepConsts[5], &projM14, sizeof(float));
    std::memcpy(&prepConsts[6], &gunDistMeters, sizeof(float));
    std::memcpy(&prepConsts[7], &invFlag, sizeof(float));
    cmdList_->SetComputeRoot32BitConstants(0, 8, prepConsts, 0);
    cmdList_->SetComputeRootDescriptorTable(1, gpu);
    cmdList_->Dispatch((dispatchW + 15u) / 16u, (dispatchH + 15u) / 16u, 1u);

    d3d12::BarrierBatch<4> postBarriers;
    if (isPackedExtract)
    {
        postBarriers.transition(cmdList_, cleanOut, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    }
    postBarriers.transition(cmdList_, depthPyramidTex_, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    postBarriers.transition(cmdList_, noWarpMaskTex_, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    postBarriers.flush(cmdList_);

    outPyramidReady = true;
    outGunMaskReady = effectiveGun;
    return true;
}

bool FrameWarpEngine::dispatchDepthReprojectPass(uint32_t presentSlotIdx, const CameraConstants& phaseCam,
                                                 const CameraConstants& curCam, const CameraConstants* prevCam,
                                                 float phaseT, ID3D12Resource* curDepthTex, uint32_t curDepthSrvFmt,
                                                 uint32_t curDepthSubW, uint32_t curDepthSubH,
                                                 ID3D12Resource* prevDepthTex, uint32_t prevDepthSrvFmt,
                                                 uint32_t prevDepthSubW, uint32_t prevDepthSubH, bool depthInverted)
{
    FrameSlot& slot = slots_[presentSlotIdx];
    if (!depthReprojectPso_ || !depthReprojectRootSig_ || !auxHeap_ || !slot.depthReprojectCbBuf ||
        !slot.depthReprojectCbMap || !curDepthTex || curDepthSubW == 0u || curDepthSubH == 0u ||
        (curDepthSrvFmt != static_cast<uint32_t>(DXGI_FORMAT_R32_FLOAT) &&
         curDepthSrvFmt != static_cast<uint32_t>(DXGI_FORMAT_R16_UNORM)))
    {
        return false;
    }

    const bool hasPrev = prevCam != nullptr && prevCam->valid && prevDepthTex != nullptr && prevDepthSubW > 0u &&
                         prevDepthSubH > 0u &&
                         (prevDepthSrvFmt == static_cast<uint32_t>(DXGI_FORMAT_R32_FLOAT) ||
                          prevDepthSrvFmt == static_cast<uint32_t>(DXGI_FORMAT_R16_UNORM));
    Mat4 phaseToCur {};
    Mat4 phaseToPrev {};
    if (!buildDepthReprojectMatrices(phaseCam, curCam, hasPrev ? prevCam : nullptr, phaseToCur, phaseToPrev))
        return false;

    if (!ensureReprojectedDepthTexture(curDepthSubW, curDepthSubH))
        return false;

    std::memcpy(slot.depthReprojectCbMap + 0u, phaseToCur.m, sizeof(phaseToCur.m));
    std::memcpy(slot.depthReprojectCbMap + 64u, phaseToPrev.m, sizeof(phaseToPrev.m));

    D3D12_CPU_DESCRIPTOR_HANDLE cpu {};
    D3D12_GPU_DESCRIPTOR_HANDLE gpu {};
    UINT descInc = 0;
    d3d12::auxDescriptorHandles(device_, auxHeap_, presentSlotIdx, d3d12::kSlotDepthReprojectOff, cpu, gpu, descInc);

    const DXGI_FORMAT curFmt = static_cast<DXGI_FORMAT>(curDepthSrvFmt);
    d3d12::writeTex2DSrv(device_, curDepthTex, curFmt, cpu);
    cpu.ptr += descInc;
    if (hasPrev)
        d3d12::writeTex2DSrv(device_, prevDepthTex, static_cast<DXGI_FORMAT>(prevDepthSrvFmt), cpu);
    else
        d3d12::writeTex2DSrv(device_, curDepthTex, curFmt, cpu);
    cpu.ptr += descInc;
    // t2 requires object-relative MVs (camera rotation subtracted out); bind safe dummy SRV with HasMv = 0.0f.
    d3d12::writeTex2DSrv(device_, curDepthTex, curFmt, cpu);
    cpu.ptr += descInc;
    d3d12::writeTex2DUav(device_, reprojectedDepthTex_, DXGI_FORMAT_R32_FLOAT, cpu);

    d3d12::pushTransition(cmdList_, reprojectedDepthTex_, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                          D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    cmdList_->SetComputeRootSignature(depthReprojectRootSig_);
    cmdList_->SetPipelineState(depthReprojectPso_);
    cmdList_->SetComputeRootConstantBufferView(0, slot.depthReprojectCbBuf->GetGPUVirtualAddress());

    const float mvScaleOne = 1.0f;
    const float phaseClamped = std::clamp(phaseT, 0.0f, 1.0f);
    const float hasPrevFlag = hasPrev ? 1.0f : 0.0f;
    const float hasMvFlag = 0.0f;
    const float invFlag = depthInverted ? 1.0f : 0.0f;
    const float farZ = depthInverted ? 0.0f : 1.0f;
    const float pad0 = 0.0f;
    uint32_t rpConsts[16] {};
    rpConsts[0] = curDepthSubW;
    rpConsts[1] = curDepthSubH;
    rpConsts[2] = curDepthSubW;
    rpConsts[3] = curDepthSubH;
    rpConsts[4] = hasPrev ? prevDepthSubW : 0u;
    rpConsts[5] = hasPrev ? prevDepthSubH : 0u;
    rpConsts[6] = 0u;
    rpConsts[7] = 0u;
    std::memcpy(&rpConsts[8], &mvScaleOne, sizeof(float));
    std::memcpy(&rpConsts[9], &mvScaleOne, sizeof(float));
    std::memcpy(&rpConsts[10], &phaseClamped, sizeof(float));
    std::memcpy(&rpConsts[11], &hasPrevFlag, sizeof(float));
    std::memcpy(&rpConsts[12], &hasMvFlag, sizeof(float));
    std::memcpy(&rpConsts[13], &invFlag, sizeof(float));
    std::memcpy(&rpConsts[14], &farZ, sizeof(float));
    std::memcpy(&rpConsts[15], &pad0, sizeof(float));
    cmdList_->SetComputeRoot32BitConstants(1, 16, rpConsts, 0);
    cmdList_->SetComputeRootDescriptorTable(2, gpu);
    cmdList_->Dispatch((curDepthSubW + 7u) / 8u, (curDepthSubH + 7u) / 8u, 1u);
    d3d12::pushTransition(cmdList_, reprojectedDepthTex_, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                          D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    return true;
}

bool FrameWarpEngine::dispatchHudCoverPass(uint32_t presentSlotIdx, uint32_t width, uint32_t height, uint32_t bbRawFmt,
                                           uint32_t bbComparableFmt, uint32_t colorSpace, uint32_t targetFrameId,
                                           uint32_t snapSlot, bool hostFgActive, const FgPresentPhase& fgPhase,
                                           ID3D12Resource*& outColourForWarp, bool& inOutUiMaskInSrvState,
                                           int& outUsedHudlessSlot, ID3D12Resource* liveHudlessTex,
                                           uint32_t liveHudlessState, bool liveHudlessMatches,
                                           uint32_t liveHudlessLifecycle)
{
    outColourForWarp = colourCopy_;
    outUsedHudlessSlot = -1;

    if (!presentConfig_.useHudless || hostFgActive || fgPhase.multiplier != 1u || !fgPhase.isSteady ||
        fgPhase.isGenerated || !auxHeap_ ||
        (!(hudMatteLinearPso_ && hudMatteLinearRootSig_) && !(hudCoverPso_ && hudCoverRootSig_)))
    {
        return false;
    }

    const DXGI_FORMAT bbFmt = static_cast<DXGI_FORMAT>(bbComparableFmt);
    int hudSlot = -1;
    if (hudlessRing_[snapSlot].valid && hudlessRing_[snapSlot].frameId == targetFrameId && hudlessRing_[snapSlot].tex)
        hudSlot = static_cast<int>(snapSlot);

    bool validHudSlot = false;
    if (hudSlot >= 0)
    {
        const HudlessSnapshot& hl = hudlessRing_[hudSlot];
        validHudSlot = (hl.width == width && hl.height == height && areHudlessFormatsCompatible(bbRawFmt, hl.format));
    }

    // Fallback for eValidUntilPresent HUD-less tags in 1x mode when no snapshot was taken earlier.
    // Skip Present-time live copies unless the tracked state is guaranteed safe (COMMON / COPY_SOURCE / read-only SRV).
    if (!validHudSlot && liveHudlessTex && liveHudlessMatches &&
        liveHudlessLifecycle == d3d12::kResourceLifecycleValidUntilPresent &&
        d3d12::isSafeLiveCopyState(liveHudlessState))
    {
        const D3D12_RESOURCE_DESC hlDesc = liveHudlessTex->GetDesc();
        if (hlDesc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D && hlDesc.SampleDesc.Count == 1 &&
            static_cast<uint32_t>(hlDesc.Width) == width && hlDesc.Height == height &&
            areHudlessFormatsCompatible(bbRawFmt, static_cast<uint32_t>(hlDesc.Format)))
        {
            snapshotHudlessOnCmdList(cmdList_, targetFrameId, liveHudlessTex, liveHudlessState);
            hudSlot = static_cast<int>(targetFrameId % kSnapshotSlots);
            validHudSlot = hudlessRing_[hudSlot].valid && hudlessRing_[hudSlot].frameId == targetFrameId &&
                           hudlessRing_[hudSlot].tex != nullptr;
        }
    }

    if (!validHudSlot || hudSlot < 0)
        return false;

    const ID3D12Resource* prevUiTex = uiColorAlphaTex_;
    if (!ensureUiColorAlphaTexture(width, height))
        return false;
    if (uiColorAlphaTex_ != prevUiTex)
        inOutUiMaskInSrvState = false;

    const HudlessSnapshot& hl = hudlessRing_[hudSlot];
    if (inOutUiMaskInSrvState)
    {
        d3d12::pushTransition(cmdList_, uiColorAlphaTex_, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                              D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        inOutUiMaskInSrvState = false;
    }

    D3D12_CPU_DESCRIPTOR_HANDLE cpu {};
    D3D12_GPU_DESCRIPTOR_HANDLE gpu {};
    UINT descInc = 0;
    d3d12::auxDescriptorHandles(device_, auxHeap_, presentSlotIdx, d3d12::kSlotCoverOff, cpu, gpu, descInc);
    d3d12::writeTex2DSrv(device_, colourCopy_, d3d12::makeReadableColorFormat(static_cast<DXGI_FORMAT>(texFormat_)),
                         cpu);
    cpu.ptr += descInc;
    d3d12::writeTex2DSrv(device_, hl.tex, d3d12::makeReadableColorFormat(static_cast<DXGI_FORMAT>(hl.format)), cpu);
    cpu.ptr += descInc;
    d3d12::writeTex2DUav(device_, uiColorAlphaTex_, DXGI_FORMAT_R8G8B8A8_UNORM, cpu);

    const float hudColorMode = d3d12::hudColorModeForFormat(bbFmt, colorSpace);
    const float hudDiffThreshold =
        (std::isfinite(presentConfig_.hudDiffThreshold) && presentConfig_.hudDiffThreshold > 0.0f)
            ? std::clamp(presentConfig_.hudDiffThreshold, 0.003f, 0.30f)
            : 0.03f;

    if (hudMatteLinearPso_ && hudMatteLinearRootSig_)
    {
        // OutputMode = 2.0f (alpha-only backcompat) keeps existing Latewarp Backbuffer+Hudless+UIColorAlpha
        // pairing regression-free while upgrading alpha recovery to linear-light matting + grain/closure filters.
        const float outputMode = 2.0f;
        const float uiPeakNits = 250.0f;
        const float grainSuppress = 0.75f;
        const float closureStrength = 0.75f;
        uint32_t matteConsts[8] {};
        matteConsts[0] = width;
        matteConsts[1] = height;
        std::memcpy(&matteConsts[2], &hudColorMode, sizeof(float));
        std::memcpy(&matteConsts[3], &outputMode, sizeof(float));
        std::memcpy(&matteConsts[4], &hudDiffThreshold, sizeof(float));
        std::memcpy(&matteConsts[5], &uiPeakNits, sizeof(float));
        std::memcpy(&matteConsts[6], &grainSuppress, sizeof(float));
        std::memcpy(&matteConsts[7], &closureStrength, sizeof(float));
        cmdList_->SetComputeRootSignature(hudMatteLinearRootSig_);
        cmdList_->SetPipelineState(hudMatteLinearPso_);
        cmdList_->SetComputeRoot32BitConstants(0, 8, matteConsts, 0);
        cmdList_->SetComputeRootDescriptorTable(1, gpu);
        cmdList_->Dispatch((width + 7u) / 8u, (height + 7u) / 8u, 1u);
    }
    else
    {
        uint32_t rootConsts[4] { width, height, 0u, 0u };
        std::memcpy(&rootConsts[2], &hudColorMode, sizeof(float));
        std::memcpy(&rootConsts[3], &hudDiffThreshold, sizeof(float));

        cmdList_->SetComputeRootSignature(hudCoverRootSig_);
        cmdList_->SetPipelineState(hudCoverPso_);
        cmdList_->SetComputeRoot32BitConstants(0, 4, rootConsts, 0);
        cmdList_->SetComputeRootDescriptorTable(1, gpu);
        cmdList_->Dispatch((width + 7u) / 8u, (height + 7u) / 8u, 1u);
    }

    d3d12::pushTransition(cmdList_, uiColorAlphaTex_, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                          D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    inOutUiMaskInSrvState = true;
    outColourForWarp = hl.tex;
    outUsedHudlessSlot = hudSlot;
    return true;
}

void FrameWarpEngine::dispatchNoWarpMaskPass(uint32_t presentSlotIdx, uint32_t width, uint32_t height,
                                             uint32_t bbFormat, uint32_t bbComparableFmt, uint32_t colorSpace,
                                             uint32_t targetFrameId, ID3D12Resource* depthTex, uint32_t depthSrvFmt,
                                             uint32_t depthTexW, uint32_t depthTexH, uint32_t depthW, uint32_t depthH,
                                             bool depthMatchesFrame, bool depthInverted, bool useUniversalPath,
                                             bool hostFgActive, bool useHudPairThisFrame, const FgPresentPhase& fgPhase,
                                             const CameraConstants& sourceCam, bool fusedGunMaskReady,
                                             ID3D12Resource*& outMask, uint32_t& outMaskW, uint32_t& outMaskH,
                                             bool& outUpdatePrevBackbuffer, uint32_t& outNextTemporalPing)
{
    outMask = nullptr;
    outMaskW = 0u;
    outMaskH = 0u;
    outUpdatePrevBackbuffer = false;
    outNextTemporalPing = temporalHudPing_;

    const bool effectiveDepthInverted =
        d3d12::resolveDepthInverted(depthInverted, presentConfig_.depthInvertedOverride);
    const bool readableDepth = depthMatchesFrame && depthTex != nullptr && depthTexW > 0u && depthTexH > 0u &&
                               (depthSrvFmt == static_cast<uint32_t>(DXGI_FORMAT_R32_FLOAT) ||
                                depthSrvFmt == static_cast<uint32_t>(DXGI_FORMAT_R16_UNORM));
    DepthMaskProjectionParams gunProj {};
    const bool hasGunProj =
        presentConfig_.gunMaskDistanceMeters > 0.01f && effectiveDepthInverted == sourceCam.depthInverted &&
        tryComputeDepthMaskProjectionParams(sourceCam.viewToClip, presentConfig_.gunMaskDistanceMeters, gunProj);

    const bool steady1x = !hostFgActive && !fgPhase.isGenerated && fgPhase.multiplier == 1u && fgPhase.isSteady;
    if (!steady1x || !presentConfig_.autoStaticHud)
    {
        temporalHud_.reset();
        hasPrevBackbufferFrameId_ = false;
    }

    FrameSlot& slot = slots_[presentSlotIdx];
    const bool canAutoStaticHud = presentConfig_.autoStaticHud && !useHudPairThisFrame && steady1x &&
                                  temporalHudUpdatePso_ && temporalHudUpdateRootSig_ && temporalHudMaskPso_ &&
                                  temporalHudMaskRootSig_ && auxHeap_ && slot.temporalMatrixBuf &&
                                  slot.temporalMatrixMap && ensureTemporalHudTextures(width, height, bbFormat) &&
                                  ensureGunMaskTexture(width, height);
    if (canAutoStaticHud)
    {
        // In Universal mode the consumed mouse delta only covers 1 frame, so any frame gap > 1
        // means prevBackbuffer_ is >1 frame old and cannot be reprojected with a 1-frame delta.
        // Also reset when switching between Streamline and Universal frameId namespaces.
        if (useUniversalPath != prevTemporalUniversal_)
        {
            temporalHud_.reset();
            hasPrevBackbufferFrameId_ = false;
            prevTemporalUniversal_ = useUniversalPath;
        }
        const uint32_t maxFrameGap = useUniversalPath ? 1u : TemporalHudTracker::kMaxFrameGap;
        if (!hasPrevBackbufferFrameId_ || targetFrameId < prevBackbufferFrameId_ ||
            (targetFrameId - prevBackbufferFrameId_) > maxFrameGap)
        {
            temporalHud_.reset();
        }
        float temporalMatPayload[32] {};
        TemporalHudStep hudStep {};
        if (useUniversalPath)
        {
            int32_t deltaX = lastUpscalerDeltaConsumedX_;
            int32_t deltaY = lastUpscalerDeltaConsumedY_;
            const uint32_t mvSnapSlot = targetFrameId % kSnapshotSlots;
            if (mvRing_[mvSnapSlot].valid && mvRing_[mvSnapSlot].frameId == targetFrameId)
            {
                deltaX = mvRing_[mvSnapSlot].deltaConsumedX;
                deltaY = mvRing_[mvSnapSlot].deltaConsumedY;
            }
            else if (upscalerFrameRing_[mvSnapSlot].valid &&
                     upscalerFrameRing_[mvSnapSlot].cam.frameId == targetFrameId)
            {
                deltaX = upscalerFrameRing_[mvSnapSlot].deltaConsumedX;
                deltaY = upscalerFrameRing_[mvSnapSlot].deltaConsumedY;
            }

            float predYaw = 0.0f;
            float predPitch = 0.0f;
            if (!presentConfig_.autoSensitivity)
            {
                const float yawPerCount = presentConfig_.sensitivityYawDegPerCount;
                const float pitchPerCount = presentConfig_.invertY ? presentConfig_.sensitivityPitchDegPerCount
                                                                   : -presentConfig_.sensitivityPitchDegPerCount;
                if (std::isfinite(yawPerCount) && std::isfinite(pitchPerCount))
                {
                    predYaw = static_cast<float>(deltaX) * yawPerCount;
                    predPitch = static_cast<float>(deltaY) * pitchPerCount;
                }
            }
            else if (cameraTracker_.isYawTrustedForFov(sourceCam.fovYRad) &&
                     cameraTracker_.isPitchTrustedForFov(sourceCam.fovYRad))
            {
                predYaw = static_cast<float>(deltaX) * cameraTracker_.signedYawDegPerCountForFov(sourceCam.fovYRad);
                predPitch = static_cast<float>(deltaY) * cameraTracker_.signedPitchDegPerCountForFov(sourceCam.fovYRad);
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

        D3D12_CPU_DESCRIPTOR_HANDLE updCpu {};
        D3D12_GPU_DESCRIPTOR_HANDLE updGpu {};
        UINT descInc = 0;
        d3d12::auxDescriptorHandles(device_, auxHeap_, presentSlotIdx, d3d12::kSlotTemporalUpdateOff, updCpu, updGpu,
                                    descInc);
        const DXGI_FORMAT colorFmt = d3d12::makeReadableColorFormat(static_cast<DXGI_FORMAT>(texFormat_));
        const DXGI_FORMAT prevFmt = d3d12::makeReadableColorFormat(static_cast<DXGI_FORMAT>(temporalHudFormat_));
        d3d12::writeTex2DSrv(device_, colourCopy_, colorFmt, updCpu);
        updCpu.ptr += descInc;
        d3d12::writeTex2DSrv(device_, prevBackbuffer_, prevFmt, updCpu);
        updCpu.ptr += descInc;
        d3d12::writeTex2DSrv(device_, temporalHudConf_[ping], DXGI_FORMAT_R8_UNORM, updCpu);
        updCpu.ptr += descInc;
        d3d12::writeTex2DUav(device_, temporalHudConf_[writeIdx], DXGI_FORMAT_R8_UNORM, updCpu);

        // Pass 1: update temporal static-HUD confidence texture.
        d3d12::pushTransition(cmdList_, temporalHudConf_[writeIdx], D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                              D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        cmdList_->SetComputeRootSignature(temporalHudUpdateRootSig_);
        cmdList_->SetPipelineState(temporalHudUpdatePso_);
        cmdList_->SetComputeRootConstantBufferView(0, slot.temporalMatrixBuf->GetGPUVirtualAddress());

        const float farZ = effectiveDepthInverted ? 0.0f : 1.0f;
        const float colorMode = d3d12::hudColorModeForFormat(static_cast<DXGI_FORMAT>(bbComparableFmt), colorSpace);
        const float resetFlag = hudStep.reset ? 1.0f : 0.0f;
        const float hasTurnFlag = hudStep.hasTurn ? 1.0f : 0.0f;
        float stillTol = 0.020f;
        float bgMoveMin = 0.055f;
        temporalHudThresholdsForColorMode(static_cast<uint32_t>(colorMode + 0.5f), stillTol, bgMoveMin);
        uint32_t updConsts[8] {};
        updConsts[0] = width;
        updConsts[1] = height;
        std::memcpy(&updConsts[2], &farZ, sizeof(float));
        std::memcpy(&updConsts[3], &colorMode, sizeof(float));
        std::memcpy(&updConsts[4], &resetFlag, sizeof(float));
        std::memcpy(&updConsts[5], &hasTurnFlag, sizeof(float));
        std::memcpy(&updConsts[6], &stillTol, sizeof(float));
        std::memcpy(&updConsts[7], &bgMoveMin, sizeof(float));
        cmdList_->SetComputeRoot32BitConstants(1, 8, updConsts, 0);
        cmdList_->SetComputeRootDescriptorTable(2, updGpu);
        cmdList_->Dispatch((width + 7u) / 8u, (height + 7u) / 8u, 1u);

        // Pass 2: 3x3 filter static-HUD confidence and union optional first-person gun depth mask.
        const bool wantGunMask = readableDepth && hasGunProj;
        const float nearestDepth = wantGunMask ? gunProj.nearestDepth : 0.0f;
        const float invFlag = effectiveDepthInverted ? 1.0f : 0.0f;
        const float useGunFlag = wantGunMask ? 1.0f : 0.0f;
        const float maskThreshold = 0.62f;
        uint32_t depthSubW = 0u;
        uint32_t depthSubH = 0u;
        if (wantGunMask)
        {
            depthSubW = (depthW > 0u && depthW <= depthTexW) ? depthW : depthTexW;
            depthSubH = (depthH > 0u && depthH <= depthTexH) ? depthH : depthTexH;
        }

        D3D12_CPU_DESCRIPTOR_HANDLE maskCpu {};
        D3D12_GPU_DESCRIPTOR_HANDLE maskGpu {};
        d3d12::auxDescriptorHandles(device_, auxHeap_, presentSlotIdx, d3d12::kSlotTemporalMaskOff, maskCpu, maskGpu,
                                    descInc);
        d3d12::writeTex2DSrv(device_, temporalHudConf_[writeIdx], DXGI_FORMAT_R8_UNORM, maskCpu);
        maskCpu.ptr += descInc;
        if (wantGunMask)
        {
            d3d12::writeTex2DSrv(device_, depthTex, static_cast<DXGI_FORMAT>(depthSrvFmt), maskCpu);
        }
        else
        {
            d3d12::writeTex2DSrv(device_, temporalHudConf_[writeIdx], DXGI_FORMAT_R8_UNORM, maskCpu);
        }
        maskCpu.ptr += descInc;
        d3d12::writeTex2DUav(device_, noWarpMaskTex_, DXGI_FORMAT_R8_UNORM, maskCpu);

        d3d12::BarrierBatch<4> betweenBarriers;
        betweenBarriers.transition(cmdList_, temporalHudConf_[writeIdx], D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                   D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        betweenBarriers.transition(cmdList_, noWarpMaskTex_, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                                   D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        betweenBarriers.flush(cmdList_);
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
        cmdList_->SetComputeRoot32BitConstants(0, 8, maskConsts, 0);
        cmdList_->SetComputeRootDescriptorTable(1, maskGpu);
        cmdList_->Dispatch((width + 7u) / 8u, (height + 7u) / 8u, 1u);
        d3d12::pushTransition(cmdList_, noWarpMaskTex_, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                              D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

        outMask = noWarpMaskTex_;
        outMaskW = width;
        outMaskH = height;
        presentStatus_.temporalHudActive = true;
        presentStatus_.gunMaskActive = wantGunMask;
        outUpdatePrevBackbuffer = true;
        outNextTemporalPing = writeIdx;
        return;
    }

    if (fusedGunMaskReady && noWarpMaskTex_ && maskTexWidth_ > 0u && maskTexHeight_ > 0u && readableDepth &&
        !hostFgActive && !fgPhase.isGenerated && fgPhase.multiplier == 1u)
    {
        outMask = noWarpMaskTex_;
        outMaskW = maskTexWidth_;
        outMaskH = maskTexHeight_;
        presentStatus_.gunMaskActive = true;
        return;
    }

    if (readableDepth && hasGunProj && !hostFgActive && !fgPhase.isGenerated && fgPhase.multiplier == 1u &&
        gunMaskPso_ && gunMaskRootSig_ && auxHeap_ && ensureGunMaskTexture(depthTexW, depthTexH))
    {
        const uint32_t dispatchW = (depthW > 0u && depthW <= depthTexW) ? depthW : depthTexW;
        const uint32_t dispatchH = (depthH > 0u && depthH <= depthTexH) ? depthH : depthTexH;
        D3D12_CPU_DESCRIPTOR_HANDLE maskCpu {};
        D3D12_GPU_DESCRIPTOR_HANDLE maskGpu {};
        UINT descInc = 0;
        d3d12::auxDescriptorHandles(device_, auxHeap_, presentSlotIdx, d3d12::kSlotTemporalMaskOff, maskCpu, maskGpu,
                                    descInc);
        d3d12::writeTex2DSrv(device_, depthTex, static_cast<DXGI_FORMAT>(depthSrvFmt), maskCpu);
        maskCpu.ptr += descInc;
        d3d12::writeTex2DUav(device_, noWarpMaskTex_, DXGI_FORMAT_R8_UNORM, maskCpu);

        const float nearestDepth = gunProj.nearestDepth;
        d3d12::pushTransition(cmdList_, noWarpMaskTex_, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                              D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

        cmdList_->SetComputeRootSignature(gunMaskRootSig_);
        cmdList_->SetPipelineState(gunMaskPso_);

        uint32_t maskConsts[4] {};
        maskConsts[0] = dispatchW;
        maskConsts[1] = dispatchH;
        std::memcpy(&maskConsts[2], &nearestDepth, sizeof(float));
        const float invFlag = effectiveDepthInverted ? 1.0f : 0.0f;
        std::memcpy(&maskConsts[3], &invFlag, sizeof(float));
        cmdList_->SetComputeRoot32BitConstants(0, 4, maskConsts, 0);
        cmdList_->SetComputeRootDescriptorTable(1, maskGpu);
        cmdList_->Dispatch((dispatchW + 7u) / 8u, (dispatchH + 7u) / 8u, 1u);

        d3d12::pushTransition(cmdList_, noWarpMaskTex_, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                              D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        outMask = noWarpMaskTex_;
        outMaskW = dispatchW;
        outMaskH = dispatchH;
        presentStatus_.gunMaskActive = true;
    }
}

void FrameWarpEngine::dispatchCharacterMaskPass(uint32_t presentSlotIdx, uint32_t targetFrameId,
                                                ID3D12Resource* depthTex, uint32_t depthSrvFmt, uint32_t depthTexW,
                                                uint32_t depthTexH, uint32_t depthW, uint32_t depthH,
                                                bool depthMatchesFrame, bool depthPyramidReady, int mvSlot,
                                                bool useUniversalPath, bool hostFgActive, const FgPresentPhase& fgPhase,
                                                const CameraConstants& sourceCam, ID3D12Resource*& inOutMask,
                                                uint32_t& inOutMaskW, uint32_t& inOutMaskH, int& outUsedMvSlot)
{
    outUsedMvSlot = -1;
    if (!presentConfig_.thirdPersonCharMask)
    {
        retireCharacterMaskTexture();
        return;
    }

    FrameSlot& slot = slots_[presentSlotIdx];
    const bool effectiveDepthInverted =
        d3d12::resolveDepthInverted(sourceCam.depthInverted, presentConfig_.depthInvertedOverride);
    DepthMaskProjectionParams charProj {};
    const bool hasCharProj = tryComputeDepthMaskProjectionParams(sourceCam.viewToClip, 0.0f, charProj);
    // Keep full-res incoming masks (autoStaticHud / gunMask) on character_mask_cs so 1-2 px
    // crosshairs/sights are not point-sampled down to 1/4-res.
    const bool useQres = !inOutMask && depthPyramidReady && charMaskQresPso_ && charMaskQresRootSig_ &&
                         depthPyramidTex_ && depthPyramidW_ > 0u && depthPyramidH_ > 0u;
    if (hostFgActive || fgPhase.isGenerated || fgPhase.multiplier != 1u || !depthMatchesFrame || !depthTex ||
        depthTexW == 0u || depthTexH == 0u || effectiveDepthInverted != sourceCam.depthInverted ||
        (!useQres && (!charMaskPso_ || !charMaskRootSig_)) || !auxHeap_ || !slot.charMaskCbBuf || !slot.charMaskCbMap ||
        (depthSrvFmt != static_cast<uint32_t>(DXGI_FORMAT_R32_FLOAT) &&
         depthSrvFmt != static_cast<uint32_t>(DXGI_FORMAT_R16_UNORM)) ||
        !hasCharProj)
    {
        return;
    }

    const float pivotDist = (presentConfig_.thirdPersonPivotMeters >= 0.4f) ? presentConfig_.thirdPersonPivotMeters
                                                                            : presentStatus_.detectedPivotMeters;
    const uint32_t dSubW = (depthW > 0u && depthW <= depthTexW) ? depthW : depthTexW;
    const uint32_t dSubH = (depthH > 0u && depthH <= depthTexH) ? depthH : depthTexH;
    const bool useHalfRes = (!useQres && !inOutMask && dSubW >= 640u && dSubH >= 360u);
    const uint32_t outMaskW =
        useQres ? depthPyramidW_ : (inOutMask ? inOutMaskW : (useHalfRes ? ((dSubW + 1u) / 2u) : dSubW));
    const uint32_t outMaskH =
        useQres ? depthPyramidH_ : (inOutMask ? inOutMaskH : (useHalfRes ? ((dSubH + 1u) / 2u) : dSubH));
    if (pivotDist < 0.4f || outMaskW == 0u || outMaskH == 0u || !ensureCharacterMaskTexture(outMaskW, outMaskH))
        return;

    const Vec3 zeroPos { 0.0f, 0.0f, 0.0f };
    Mat4 toPrevClip = math::mat4Identity();
    bool hasMvForCharMask = false;
    int charMvSlot = -1;
    if (!useUniversalPath)
    {
        if (mvSlot >= 0 && mvSlot < static_cast<int>(kSnapshotSlots) && mvRing_[mvSlot].valid && mvRing_[mvSlot].tex &&
            mvRing_[mvSlot].frameId == targetFrameId)
        {
            charMvSlot = mvSlot;
        }
        else
        {
            const uint32_t mvRingSlot = targetFrameId % kSnapshotSlots;
            if (mvRing_[mvRingSlot].valid && mvRing_[mvRingSlot].tex && mvRing_[mvRingSlot].frameId == targetFrameId)
                charMvSlot = static_cast<int>(mvRingSlot);
            else if (lastUpscalerMvSlot_ >= 0 && lastUpscalerMvSlot_ < static_cast<int>(kSnapshotSlots) &&
                     mvRing_[lastUpscalerMvSlot_].valid && mvRing_[lastUpscalerMvSlot_].tex &&
                     mvRing_[lastUpscalerMvSlot_].frameId == targetFrameId)
                charMvSlot = lastUpscalerMvSlot_;
        }
    }
    CameraConstants prevCam {};
    CameraConstants curCam {};
    if (!useUniversalPath && charMvSlot >= 0 && cameraTracker_.findCameraPair(targetFrameId, prevCam, curCam))
    {
        const Mat4 curW2V = math::buildWorldToView(zeroPos, curCam.right, curCam.up, curCam.fwd,
                                                   math::isRightHandedViewToClip(curCam.viewToClip));
        const Vec3 prevPosRel = math::vec3Sub(prevCam.pos, curCam.pos);
        const Mat4 prevW2V = math::buildWorldToView(prevPosRel, prevCam.right, prevCam.up, prevCam.fwd,
                                                    math::isRightHandedViewToClip(prevCam.viewToClip));
        const Mat4 vpCur = math::mat4Mul(curW2V, curCam.viewToClip);
        const Mat4 vpPrev = math::mat4Mul(prevW2V, prevCam.viewToClip);
        Mat4 invVpCur {};
        if (math::mat4Inverse(vpCur, invVpCur))
        {
            toPrevClip = math::mat4Mul(invVpCur, vpPrev);
            hasMvForCharMask = true;
            outUsedMvSlot = charMvSlot;
        }
    }
    std::memcpy(slot.charMaskCbMap, toPrevClip.m, sizeof(toPrevClip.m));

    D3D12_CPU_DESCRIPTOR_HANDLE cpu {};
    D3D12_GPU_DESCRIPTOR_HANDLE charGpu {};
    UINT descInc = 0;
    d3d12::auxDescriptorHandles(device_, auxHeap_, presentSlotIdx, d3d12::kSlotCharMaskOff, cpu, charGpu, descInc);

    const DXGI_FORMAT primaryFmt = useQres ? DXGI_FORMAT_R32G32_FLOAT : static_cast<DXGI_FORMAT>(depthSrvFmt);
    ID3D12Resource* primaryRes = useQres ? depthPyramidTex_ : depthTex;
    d3d12::writeTex2DSrv(device_, primaryRes, primaryFmt, cpu);

    cpu.ptr += descInc;
    if (hasMvForCharMask)
    {
        d3d12::writeTex2DSrv(device_, mvRing_[charMvSlot].tex,
                             d3d12::makeReadableColorFormat(static_cast<DXGI_FORMAT>(mvRing_[charMvSlot].format)), cpu);
    }
    else
    {
        d3d12::writeTex2DSrv(device_, primaryRes, primaryFmt, cpu);
    }

    cpu.ptr += descInc;
    const bool hasExisting = (inOutMask != nullptr);
    if (hasExisting)
        d3d12::writeTex2DSrv(device_, inOutMask, DXGI_FORMAT_R8_UNORM, cpu);
    else
        d3d12::writeTex2DSrv(device_, primaryRes, primaryFmt, cpu);

    cpu.ptr += descInc;
    d3d12::writeTex2DUav(device_, characterMaskTex_, DXGI_FORMAT_R8_UNORM, cpu);

    d3d12::pushTransition(cmdList_, characterMaskTex_, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                          D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    cmdList_->SetComputeRootSignature(useQres ? charMaskQresRootSig_ : charMaskRootSig_);
    cmdList_->SetPipelineState(useQres ? charMaskQresPso_ : charMaskPso_);
    cmdList_->SetComputeRootConstantBufferView(0, slot.charMaskCbBuf->GetGPUVirtualAddress());

    const float projM10 = charProj.effM10;
    const float projM14 = charProj.m14;
    const float mvScaleX = hasMvForCharMask ? mvRing_[charMvSlot].mvScaleX : 1.0f;
    const float mvScaleY = hasMvForCharMask ? mvRing_[charMvSlot].mvScaleY : 1.0f;
    const float hasMvFlag = hasMvForCharMask ? 1.0f : 0.0f;
    const float hasExFlag = hasExisting ? 1.0f : 0.0f;
    const float slot15 = useQres ? (effectiveDepthInverted ? 1.0f : 0.0f) : (useHalfRes ? 1.0f : 2.0f);
    uint32_t cmConsts[16] {};
    cmConsts[0] = outMaskW;
    cmConsts[1] = outMaskH;
    cmConsts[2] = dSubW;
    cmConsts[3] = dSubH;
    cmConsts[4] = hasMvForCharMask ? mvRing_[charMvSlot].mvW : 0u;
    cmConsts[5] = hasMvForCharMask ? mvRing_[charMvSlot].mvH : 0u;
    cmConsts[6] = hasExisting ? inOutMaskW : 0u;
    cmConsts[7] = hasExisting ? inOutMaskH : 0u;
    std::memcpy(&cmConsts[8], &projM10, sizeof(float));
    std::memcpy(&cmConsts[9], &projM14, sizeof(float));
    std::memcpy(&cmConsts[10], &pivotDist, sizeof(float));
    std::memcpy(&cmConsts[11], &mvScaleX, sizeof(float));
    std::memcpy(&cmConsts[12], &mvScaleY, sizeof(float));
    std::memcpy(&cmConsts[13], &hasMvFlag, sizeof(float));
    std::memcpy(&cmConsts[14], &hasExFlag, sizeof(float));
    std::memcpy(&cmConsts[15], &slot15, sizeof(float));
    cmdList_->SetComputeRoot32BitConstants(1, 16, cmConsts, 0);
    cmdList_->SetComputeRootDescriptorTable(2, charGpu);
    cmdList_->Dispatch((outMaskW + 15u) / 16u, (outMaskH + 15u) / 16u, 1u);
    d3d12::pushTransition(cmdList_, characterMaskTex_, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                          D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

    inOutMask = characterMaskTex_;
    inOutMaskW = outMaskW;
    inOutMaskH = outMaskH;
    presentStatus_.charMaskActive = true;
}

bool FrameWarpEngine::dispatchMvProbePass(uint32_t presentSlotIdx, int depthSlot, bool depthFromUpscaler, int mvSlot,
                                          bool useUniversalPath)
{
    FrameSlot& slot = slots_[presentSlotIdx];
    if (!useUniversalPath || mvSlot < 0 || mvRing_[mvSlot].probed || !auxHeap_ || !slot.mvProbeReadback ||
        !slot.mvProbeMap)
    {
        return false;
    }

    const bool use16x12 = mvProbe16x12Pso_ && mvProbe16x12RootSig_ && ensureMvProbe16x12Texture();
    const bool use8x8 = !use16x12 && mvProbePso_ && mvProbeRootSig_ && ensureMvProbeTexture();
    if (!use16x12 && !use8x8)
        return false;

    const MvSnapshot& mvSnap = mvRing_[mvSlot];
    const DepthSnapshot& probeDepth = upscalerDepthRing_[mvSlot];
    const bool probeHasDepth = depthFromUpscaler && (depthSlot == mvSlot) && probeDepth.valid &&
                               probeDepth.tex != nullptr && probeDepth.frameId == mvSnap.frameId &&
                               (probeDepth.format == static_cast<uint32_t>(DXGI_FORMAT_R32_FLOAT) ||
                                probeDepth.format == static_cast<uint32_t>(DXGI_FORMAT_R16_UNORM));
    const bool effDepthInverted =
        d3d12::resolveDepthInverted(mvSnap.depthInverted, presentConfig_.depthInvertedOverride);
    const float hasDepthFlag = probeHasDepth ? 1.0f : 0.0f;

    float projM10 = 0.0f;
    float projM14 = 0.0f;
    bool hasProjParams = false;
    if (use16x12 && probeHasDepth)
    {
        const UpscalerFrameState& fs = upscalerFrameRing_[mvSlot];
        const float nearP = (fs.valid && fs.cam.frameId == mvSnap.frameId && std::isfinite(fs.cam.nearPlane) &&
                             fs.cam.nearPlane > 1e-4f)
                                ? fs.cam.nearPlane
                                : 0.1f;
        const float farP =
            (fs.valid && fs.cam.frameId == mvSnap.frameId && std::isfinite(fs.cam.farPlane) && fs.cam.farPlane > nearP)
                ? fs.cam.farPlane
                : 1000.0f;
        const CameraConstants probeCam =
            (fs.valid && fs.cam.frameId == mvSnap.frameId && fs.cam.depthInverted == effDepthInverted &&
             std::fabs(fs.cam.fovYRad - mvSnap.fovYRad) <= 1e-3f)
                ? fs.cam
                : math::buildViewSpaceCamera(mvSnap.frameId, mvSnap.fovYRad, mvSnap.aspect, nearP, farP,
                                             effDepthInverted, 0ull);
        DepthMaskProjectionParams proj {};
        if (tryComputeDepthMaskProjectionParams(probeCam.viewToClip, 1.0f, proj))
        {
            projM10 = proj.effM10;
            projM14 = proj.m14;
            hasProjParams = true;
        }
    }

    ID3D12Resource* probeOutTex = use16x12 ? mvProbe16x12Tex_ : mvProbeTex_;
    D3D12_CPU_DESCRIPTOR_HANDLE cpu {};
    D3D12_GPU_DESCRIPTOR_HANDLE probeGpu {};
    UINT descInc = 0;
    d3d12::auxDescriptorHandles(device_, auxHeap_, presentSlotIdx, d3d12::kSlotMvProbeOff, cpu, probeGpu, descInc);
    const DXGI_FORMAT mvFmt = d3d12::makeReadableColorFormat(static_cast<DXGI_FORMAT>(mvSnap.format));
    d3d12::writeTex2DSrv(device_, mvSnap.tex, mvFmt, cpu);
    cpu.ptr += descInc;
    if (probeHasDepth)
        d3d12::writeTex2DSrv(device_, probeDepth.tex, static_cast<DXGI_FORMAT>(probeDepth.format), cpu);
    else
        d3d12::writeTex2DSrv(device_, mvSnap.tex, mvFmt, cpu);
    cpu.ptr += descInc;
    d3d12::writeTex2DUav(device_, probeOutTex, DXGI_FORMAT_R32G32B32A32_FLOAT, cpu);

    if (use16x12)
    {
        cmdList_->SetComputeRootSignature(mvProbe16x12RootSig_);
        cmdList_->SetPipelineState(mvProbe16x12Pso_);

        const float edgeRelTol = 0.08f;
        const float marginX = 0.08f;
        const float marginY = 0.08f;
        uint32_t probeConsts[12] {};
        probeConsts[0] = mvSnap.mvW;
        probeConsts[1] = mvSnap.mvH;
        probeConsts[2] = probeHasDepth ? probeDepth.depthW : 0u;
        probeConsts[3] = probeHasDepth ? probeDepth.depthH : 0u;
        std::memcpy(&probeConsts[4], &mvSnap.mvScaleX, sizeof(float));
        std::memcpy(&probeConsts[5], &mvSnap.mvScaleY, sizeof(float));
        std::memcpy(&probeConsts[6], &hasDepthFlag, sizeof(float));
        std::memcpy(&probeConsts[7], &edgeRelTol, sizeof(float));
        std::memcpy(&probeConsts[8], &marginX, sizeof(float));
        std::memcpy(&probeConsts[9], &marginY, sizeof(float));
        cmdList_->SetComputeRoot32BitConstants(0, 12, probeConsts, 0);
        cmdList_->SetComputeRootDescriptorTable(1, probeGpu);
        cmdList_->Dispatch(1u, 1u, 1u);
    }
    else
    {
        cmdList_->SetComputeRootSignature(mvProbeRootSig_);
        cmdList_->SetPipelineState(mvProbePso_);

        uint32_t probeConsts[8] {};
        probeConsts[0] = mvSnap.mvW;
        probeConsts[1] = mvSnap.mvH;
        probeConsts[2] = probeHasDepth ? probeDepth.depthW : 0u;
        probeConsts[3] = probeHasDepth ? probeDepth.depthH : 0u;
        std::memcpy(&probeConsts[4], &mvSnap.mvScaleX, sizeof(float));
        std::memcpy(&probeConsts[5], &mvSnap.mvScaleY, sizeof(float));
        std::memcpy(&probeConsts[6], &hasDepthFlag, sizeof(float));
        cmdList_->SetComputeRoot32BitConstants(0, 8, probeConsts, 0);
        cmdList_->SetComputeRootDescriptorTable(1, probeGpu);
        cmdList_->Dispatch(1u, 1u, 1u);
    }

    d3d12::pushTransition(cmdList_, probeOutTex, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                          D3D12_RESOURCE_STATE_COPY_SOURCE);
    D3D12_TEXTURE_COPY_LOCATION rbDst {};
    rbDst.pResource = slot.mvProbeReadback;
    rbDst.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
    rbDst.PlacedFootprint.Offset = 0;
    rbDst.PlacedFootprint.Footprint.Format = DXGI_FORMAT_R32G32B32A32_FLOAT;
    rbDst.PlacedFootprint.Footprint.Width = use16x12 ? d3d12::kMvProbe16x12Width : 8u;
    rbDst.PlacedFootprint.Footprint.Height = use16x12 ? d3d12::kMvProbe16x12Height : 8u;
    rbDst.PlacedFootprint.Footprint.Depth = 1u;
    rbDst.PlacedFootprint.Footprint.RowPitch = use16x12 ? d3d12::kMvProbe16x12RowPitch : d3d12::kMvProbeRowPitch;
    D3D12_TEXTURE_COPY_LOCATION rbSrc {};
    rbSrc.pResource = probeOutTex;
    rbSrc.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
    rbSrc.SubresourceIndex = 0;
    cmdList_->CopyTextureRegion(&rbDst, 0, 0, 0, &rbSrc, nullptr);
    d3d12::pushTransition(cmdList_, probeOutTex, D3D12_RESOURCE_STATE_COPY_SOURCE,
                          D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

    slot.mvProbeFrameId = mvSnap.frameId;
    slot.mvProbeW = mvSnap.mvW;
    slot.mvProbeH = mvSnap.mvH;
    slot.mvProbeFovYRad = mvSnap.fovYRad;
    slot.mvProbeAspect = mvSnap.aspect;
    slot.mvProbeProjM10 = projM10;
    slot.mvProbeProjM14 = projM14;
    slot.mvProbeHasProjParams = hasProjParams;
    slot.mvProbeIs16x12 = use16x12;
    slot.mvProbeDepthInverted = effDepthInverted;
    slot.mvProbeHasDepth = probeHasDepth;
    slot.mvProbeDeltaConsumedX = mvSnap.deltaConsumedX;
    slot.mvProbeDeltaConsumedY = mvSnap.deltaConsumedY;
    slot.mvProbeDeltaArrivedX = mvSnap.deltaArrivedX;
    slot.mvProbeDeltaArrivedY = mvSnap.deltaArrivedY;
    slot.mvProbeDtUs = mvSnap.dtUs;
    return true;
}

void FrameWarpEngine::dispatchMirrorPadPasses(uint32_t presentSlotIdx, uint32_t width, uint32_t height,
                                              uint32_t bbComparableFmt, float scaleX, float scaleY,
                                              ID3D12Resource* colourForWarp, bool useHudPairThisFrame,
                                              ID3D12Resource* depthTex, uint32_t depthSrvFmt, uint32_t depthSubW,
                                              uint32_t depthSubH, ID3D12Resource* noWarpMaskForEval, uint32_t maskW,
                                              uint32_t maskH)
{
    const DXGI_FORMAT bbFmt = static_cast<DXGI_FORMAT>(bbComparableFmt);

    struct MirrorPadPair
    {
        uint32_t pairIndex;
        bool isRgba;
        ID3D12Resource* srcRes;
        DXGI_FORMAT srcFmt;
        ID3D12Resource* dstRes;
        DXGI_FORMAT dstFmt;
        uint32_t srcW;
        uint32_t srcH;
        uint32_t dstW;
        uint32_t dstH;
        float zeroOutside;
        ID3D12Resource* maskRes;
    };

    ID3D12Resource* borderMask = (!useHudPairThisFrame && noWarpMaskForEval) ? noWarpMaskForEval : nullptr;
    MirrorPadPair pairs[5] {};
    uint32_t pairCount = 0u;
    pairs[pairCount++] = { 0u,     true,     colourForWarp, bbFmt, paddedColourTex_, bbFmt, width,
                           height, paddedW_, paddedH_,      0.0f,  borderMask };
    if (useHudPairThisFrame)
    {
        pairs[pairCount++] = { 1u,       true,     colourCopy_, bbFmt,  paddedBackbufferTex_, bbFmt, width, height,
                               paddedW_, paddedH_, 0.0f,        nullptr };
        pairs[pairCount++] = { 2u,
                               true,
                               uiColorAlphaTex_,
                               DXGI_FORMAT_R8G8B8A8_UNORM,
                               paddedUiTex_,
                               DXGI_FORMAT_R8G8B8A8_UNORM,
                               width,
                               height,
                               paddedW_,
                               paddedH_,
                               1.0f,
                               nullptr };
    }
    pairs[pairCount++] = { 3u,
                           false,
                           depthTex,
                           static_cast<DXGI_FORMAT>(depthSrvFmt),
                           paddedDepthTex_,
                           DXGI_FORMAT_R32_FLOAT,
                           depthSubW,
                           depthSubH,
                           paddedDepthW_,
                           paddedDepthH_,
                           0.0f,
                           nullptr };
    if (noWarpMaskForEval)
    {
        pairs[pairCount++] = { 4u,
                               false,
                               noWarpMaskForEval,
                               DXGI_FORMAT_R8_UNORM,
                               paddedNoWarpMaskTex_,
                               DXGI_FORMAT_R8_UNORM,
                               maskW,
                               maskH,
                               paddedW_,
                               paddedH_,
                               1.0f,
                               nullptr };
    }

    // Batch all independent SRV->UAV transitions before dispatching and UAV->SRV after.
    d3d12::BarrierBatch<8> padBarriers;
    for (uint32_t i = 0u; i < pairCount; ++i)
    {
        padBarriers.transition(cmdList_, pairs[i].dstRes, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                               D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    }
    padBarriers.flush(cmdList_);

    for (uint32_t i = 0u; i < pairCount; ++i)
    {
        const MirrorPadPair& p = pairs[i];
        D3D12_CPU_DESCRIPTOR_HANDLE cpu {};
        D3D12_GPU_DESCRIPTOR_HANDLE gpu {};
        UINT descInc = 0;
        d3d12::auxDescriptorHandles(device_, auxHeap_, presentSlotIdx, d3d12::kSlotMirrorPadOff + p.pairIndex * 3u, cpu,
                                    gpu, descInc);
        d3d12::writeTex2DSrv(device_, p.srcRes, p.srcFmt, cpu);
        cpu.ptr += descInc;
        if (p.isRgba)
        {
            if (p.maskRes)
                d3d12::writeTex2DSrv(device_, p.maskRes, DXGI_FORMAT_R8_UNORM, cpu);
            else
                d3d12::writeTex2DSrv(device_, p.srcRes, p.srcFmt, cpu);
            cpu.ptr += descInc;
        }
        d3d12::writeTex2DUav(device_, p.dstRes, p.dstFmt, cpu);

        cmdList_->SetComputeRootSignature(p.isRgba ? mirrorPadRgbaRootSig_ : mirrorPadRRootSig_);
        cmdList_->SetPipelineState(p.isRgba ? mirrorPadRgbaPso_ : mirrorPadRPso_);
        const float hasMask = (p.isRgba && p.maskRes != nullptr) ? 1.0f : 0.0f;
        uint32_t consts[8] {};
        consts[0] = p.srcW;
        consts[1] = p.srcH;
        consts[2] = p.dstW;
        consts[3] = p.dstH;
        std::memcpy(&consts[4], &scaleX, sizeof(float));
        std::memcpy(&consts[5], &scaleY, sizeof(float));
        std::memcpy(&consts[6], &p.zeroOutside, sizeof(float));
        std::memcpy(&consts[7], &hasMask, sizeof(float));
        cmdList_->SetComputeRoot32BitConstants(0, 8, consts, 0);
        cmdList_->SetComputeRootDescriptorTable(1, gpu);
        cmdList_->Dispatch((p.dstW + 7u) / 8u, (p.dstH + 7u) / 8u, 1u);
    }

    for (uint32_t i = 0u; i < pairCount; ++i)
    {
        padBarriers.transition(cmdList_, pairs[i].dstRes, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                               D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    }
    padBarriers.flush(cmdList_);
}

bool FrameWarpEngine::dispatchTemporalBorderPass(uint32_t presentSlotIdx, ID3D12Resource* backbuffer, uint32_t width,
                                                 uint32_t height, uint32_t bbFormat, uint32_t bbComparableFmt,
                                                 bool depthInverted, const CameraConstants& sourceCam,
                                                 const CameraConstants& targetCam, const CameraConstants* prevCam,
                                                 bool hasPrevFrame, bool hasPrevMask, uint32_t prevMaskW,
                                                 uint32_t prevMaskH, ID3D12Resource* noWarpMaskForEval, uint32_t maskW,
                                                 uint32_t maskH, ID3D12Resource* depthTex, uint32_t depthSrvFmt,
                                                 bool& inOutUiMaskInSrvState)
{
    (void) inOutUiMaskInSrvState;
    FrameSlot& slot = slots_[presentSlotIdx];
    if (!presentConfig_.edgeBlur || presentConfig_.edgeBlurStrength <= 0.01f || !temporalBorderPso_ ||
        !temporalBorderRootSig_ || !auxHeap_ || !slot.temporalBorderCbBuf || !slot.temporalBorderCbMap ||
        !ensureEdgeBlurTexture(width, height, bbFormat))
    {
        return false;
    }

    const bool usePrev =
        hasPrevFrame && prevCam != nullptr && prevCam->valid && prevBackbuffer_ != nullptr && temporalHudFormat_ != 0u;
    Mat4 toDrawn {};
    Mat4 fromDrawn {};
    Mat4 toPrevDrawn {};
    if (!buildTemporalBorderMatrices(sourceCam, usePrev ? prevCam : nullptr, targetCam, toDrawn, fromDrawn,
                                     toPrevDrawn))
    {
        return false;
    }

    std::memcpy(slot.temporalBorderCbMap + 0u, toDrawn.m, sizeof(toDrawn.m));
    std::memcpy(slot.temporalBorderCbMap + 64u, fromDrawn.m, sizeof(fromDrawn.m));
    std::memcpy(slot.temporalBorderCbMap + 128u, toPrevDrawn.m, sizeof(toPrevDrawn.m));

    d3d12::BarrierBatch<4> preDispatchBarriers;
    preDispatchBarriers.transition(cmdList_, outputTex_, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                   D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    preDispatchBarriers.transition(cmdList_, edgeBlurTex_, D3D12_RESOURCE_STATE_COPY_SOURCE,
                                   D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    preDispatchBarriers.flush(cmdList_);

    ID3D12DescriptorHeap* heaps[] = { auxHeap_ };
    cmdList_->SetDescriptorHeaps(1, heaps);
    cmdList_->SetComputeRootSignature(temporalBorderRootSig_);
    cmdList_->SetPipelineState(temporalBorderPso_);
    cmdList_->SetComputeRootConstantBufferView(0, slot.temporalBorderCbBuf->GetGPUVirtualAddress());

    D3D12_CPU_DESCRIPTOR_HANDLE cpu {};
    D3D12_GPU_DESCRIPTOR_HANDLE gpu {};
    UINT descInc = 0;
    d3d12::auxDescriptorHandles(device_, auxHeap_, presentSlotIdx, d3d12::kSlotTemporalBorderOff, cpu, gpu, descInc);

    const DXGI_FORMAT bbFmt = static_cast<DXGI_FORMAT>(bbComparableFmt);
    const bool hasDepth = depthTex != nullptr && (depthSrvFmt == static_cast<uint32_t>(DXGI_FORMAT_R32_FLOAT) ||
                                                  depthSrvFmt == static_cast<uint32_t>(DXGI_FORMAT_R16_UNORM));
    const bool usePrevMask =
        usePrev && hasPrevMask && prevNoWarpMaskTex_ != nullptr && prevMaskW > 0u && prevMaskH > 0u;

    d3d12::writeTex2DSrv(device_, outputTex_, bbFmt, cpu);
    cpu.ptr += descInc;
    if (usePrev)
    {
        d3d12::writeTex2DSrv(device_, prevBackbuffer_,
                             d3d12::makeReadableColorFormat(static_cast<DXGI_FORMAT>(temporalHudFormat_)), cpu);
    }
    else
    {
        d3d12::writeTex2DSrv(device_, outputTex_, bbFmt, cpu);
    }
    cpu.ptr += descInc;
    if (noWarpMaskForEval)
        d3d12::writeTex2DSrv(device_, noWarpMaskForEval, DXGI_FORMAT_R8_UNORM, cpu);
    else
        d3d12::writeTex2DSrv(device_, outputTex_, bbFmt, cpu);
    cpu.ptr += descInc;
    if (hasDepth)
        d3d12::writeTex2DSrv(device_, depthTex, static_cast<DXGI_FORMAT>(depthSrvFmt), cpu);
    else
        d3d12::writeTex2DSrv(device_, outputTex_, bbFmt, cpu);
    cpu.ptr += descInc;
    if (usePrevMask)
        d3d12::writeTex2DSrv(device_, prevNoWarpMaskTex_, DXGI_FORMAT_R8_UNORM, cpu);
    else
        d3d12::writeTex2DSrv(device_, outputTex_, bbFmt, cpu);
    cpu.ptr += descInc;
    d3d12::writeTex2DUav(device_, edgeBlurTex_,
                         d3d12::makeReadableColorFormat(static_cast<DXGI_FORMAT>(edgeBlurFormat_)), cpu);

    const float farZ = depthInverted ? 0.0f : 1.0f;
    const float strength = std::clamp(presentConfig_.edgeBlurStrength, 0.1f, 1.5f);
    const float hasPrevFlag = usePrev ? 1.0f : 0.0f;
    const float hasMaskFlag = noWarpMaskForEval ? 1.0f : 0.0f;
    const float hasPrevMaskFlag = usePrevMask ? 1.0f : 0.0f;
    const float padMarginUv = 0.01f;
    const float mWf = static_cast<float>(noWarpMaskForEval ? maskW : 0u);
    const float mHf = static_cast<float>(noWarpMaskForEval ? maskH : 0u);
    const float hasDepthFlag = hasDepth ? 1.0f : 0.0f;
    const float pmWf = static_cast<float>(usePrevMask ? prevMaskW : 0u);
    const float pmHf = static_cast<float>(usePrevMask ? prevMaskH : 0u);
    const float pad0 = 0.0f;
    uint32_t borderConsts[16] {};
    borderConsts[0] = width;
    borderConsts[1] = height;
    std::memcpy(&borderConsts[2], &farZ, sizeof(float));
    std::memcpy(&borderConsts[3], &strength, sizeof(float));
    std::memcpy(&borderConsts[4], &hasPrevFlag, sizeof(float));
    std::memcpy(&borderConsts[5], &hasMaskFlag, sizeof(float));
    std::memcpy(&borderConsts[6], &hasPrevMaskFlag, sizeof(float));
    std::memcpy(&borderConsts[7], &padMarginUv, sizeof(float));
    std::memcpy(&borderConsts[8], &mWf, sizeof(float));
    std::memcpy(&borderConsts[9], &mHf, sizeof(float));
    std::memcpy(&borderConsts[10], &hasDepthFlag, sizeof(float));
    std::memcpy(&borderConsts[11], &pmWf, sizeof(float));
    std::memcpy(&borderConsts[12], &pmHf, sizeof(float));
    std::memcpy(&borderConsts[13], &pad0, sizeof(float));
    std::memcpy(&borderConsts[14], &pad0, sizeof(float));
    std::memcpy(&borderConsts[15], &pad0, sizeof(float));
    cmdList_->SetComputeRoot32BitConstants(1, 16, borderConsts, 0);
    cmdList_->SetComputeRootDescriptorTable(2, gpu);
    cmdList_->Dispatch((width + 7u) / 8u, (height + 7u) / 8u, 1u);

    d3d12::BarrierBatch<4> preCopyBarriers;
    preCopyBarriers.transition(cmdList_, edgeBlurTex_, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                               D3D12_RESOURCE_STATE_COPY_SOURCE);
    preCopyBarriers.transition(cmdList_, outputTex_, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                               D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    preCopyBarriers.transition(cmdList_, backbuffer, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COPY_DEST);
    preCopyBarriers.flush(cmdList_);
    cmdList_->CopyResource(backbuffer, edgeBlurTex_);
    d3d12::pushTransition(cmdList_, backbuffer, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PRESENT);
    return true;
}

bool FrameWarpEngine::dispatchEdgeBlurPass(uint32_t presentSlotIdx, ID3D12Resource* backbuffer, uint32_t width,
                                           uint32_t height, uint32_t bbFormat, uint32_t bbComparableFmt,
                                           bool depthInverted, bool useHudPairThisFrame, bool& inOutUiMaskInSrvState,
                                           ID3D12Resource* noWarpMaskForEval, uint32_t maskW, uint32_t maskH)
{
    if (!presentConfig_.edgeBlur || presentConfig_.edgeBlurStrength <= 0.01f || !edgeBlurPso_ || !edgeBlurRootSig_ ||
        !auxHeap_ || !ensureEdgeBlurTexture(width, height, bbFormat))
    {
        return false;
    }

    d3d12::BarrierBatch<4> preDispatchBarriers;
    const bool bindCover = useHudPairThisFrame && uiColorAlphaTex_ != nullptr;
    if (bindCover && !inOutUiMaskInSrvState)
    {
        preDispatchBarriers.transition(cmdList_, uiColorAlphaTex_, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                       D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        inOutUiMaskInSrvState = true;
    }
    preDispatchBarriers.transition(cmdList_, outputTex_, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                   D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    preDispatchBarriers.transition(cmdList_, edgeBlurTex_, D3D12_RESOURCE_STATE_COPY_SOURCE,
                                   D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    preDispatchBarriers.flush(cmdList_);

    FrameSlot& slot = slots_[presentSlotIdx];
    ID3D12DescriptorHeap* heaps[] = { auxHeap_ };
    cmdList_->SetDescriptorHeaps(1, heaps);
    cmdList_->SetComputeRootSignature(edgeBlurRootSig_);
    cmdList_->SetPipelineState(edgeBlurPso_);
    cmdList_->SetComputeRootConstantBufferView(0, slot.matrixBuf->GetGPUVirtualAddress());

    D3D12_CPU_DESCRIPTOR_HANDLE eCpu {};
    D3D12_GPU_DESCRIPTOR_HANDLE blurGpu {};
    UINT descInc = 0;
    d3d12::auxDescriptorHandles(device_, auxHeap_, presentSlotIdx, d3d12::kSlotEdgeBlurOff, eCpu, blurGpu, descInc);

    const DXGI_FORMAT bbFmt = static_cast<DXGI_FORMAT>(bbComparableFmt);
    d3d12::writeTex2DSrv(device_, outputTex_, bbFmt, eCpu);
    eCpu.ptr += descInc;
    if (bindCover)
        d3d12::writeTex2DSrv(device_, uiColorAlphaTex_, DXGI_FORMAT_R8G8B8A8_UNORM, eCpu);
    else
        d3d12::writeTex2DSrv(device_, outputTex_, bbFmt, eCpu);
    eCpu.ptr += descInc;
    if (noWarpMaskForEval)
        d3d12::writeTex2DSrv(device_, noWarpMaskForEval, DXGI_FORMAT_R8_UNORM, eCpu);
    else
        d3d12::writeTex2DSrv(device_, outputTex_, bbFmt, eCpu);
    eCpu.ptr += descInc;
    d3d12::writeTex2DUav(device_, edgeBlurTex_,
                         d3d12::makeReadableColorFormat(static_cast<DXGI_FORMAT>(edgeBlurFormat_)), eCpu);

    const float farZ = depthInverted ? 0.0f : 1.0f;
    const float strength = std::clamp(presentConfig_.edgeBlurStrength, 0.1f, 1.5f);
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
    cmdList_->SetComputeRoot32BitConstants(1, 8, blurConsts, 0);
    cmdList_->SetComputeRootDescriptorTable(2, blurGpu);
    cmdList_->Dispatch((width + 7u) / 8u, (height + 7u) / 8u, 1u);

    d3d12::BarrierBatch<4> preCopyBarriers;
    preCopyBarriers.transition(cmdList_, edgeBlurTex_, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                               D3D12_RESOURCE_STATE_COPY_SOURCE);
    preCopyBarriers.transition(cmdList_, outputTex_, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                               D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    preCopyBarriers.transition(cmdList_, backbuffer, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COPY_DEST);
    preCopyBarriers.flush(cmdList_);
    cmdList_->CopyResource(backbuffer, edgeBlurTex_);
    d3d12::pushTransition(cmdList_, backbuffer, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PRESENT);
    return true;
}

} // namespace reflex2

#endif // _WIN32
