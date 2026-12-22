#pragma once

#include "reflex2/camera_tracker.h"
#include "reflex2/fg_cadence.h"
#include "reflex2/latewarp_ngx.h"
#include "reflex2/raw_input.h"
#include "reflex2/temporal_hud.h"
#include "reflex2/types.h"

#include <atomic>
#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

#ifdef _WIN32
#include <d3d12.h>
#else
struct ID3D12CommandAllocator;
struct ID3D12CommandQueue;
struct ID3D12DescriptorHeap;
struct ID3D12Fence;
struct ID3D12GraphicsCommandList;
struct ID3D12PipelineState;
struct ID3D12RootSignature;
#endif

namespace reflex2
{

// High-level D3D12 in-place Frame Warp orchestrator for OptiScaler.
// Hooks feed Streamline constants, markers, and resource tags; onBeforePresent executes
// NVIDIA Reflex 2 Frame Warp cleanly on the game's present queue before Present().
class FrameWarpEngine
{
  public:
    static constexpr uint32_t kSnapshotSlots = 4;
    static constexpr uint32_t kPresentSlots = 4;
    static constexpr uint64_t kRetireAfterPresents = 60;

    FrameWarpEngine() = default;
    ~FrameWarpEngine();

    FrameWarpEngine(const FrameWarpEngine&) = delete;
    FrameWarpEngine& operator=(const FrameWarpEngine&) = delete;

    bool initialize(ID3D12Device* device, const NgxD3D12Callbacks& ngx, const std::wstring& latewarpDir,
                    const std::wstring& logDir = L"", bool startOwnRawInput = true);
    void shutdown();
    bool isInitialized() const;

    void onRawMouseDelta(int32_t dx, int32_t dy);
    uint64_t onRawMouseArrived(int32_t dx, int32_t dy);
    void onRawMouseConsumed(uint64_t seq);
    uint64_t currentRawMouseSeq() const;

    void setConfig(const WarpConfig& cfg);
    WarpConfig config() const;
    WarpStatus status() const;
    void setHostFrameGenActive(bool active);

    // Called from Streamline slSetConstants hook.
    void onStreamlineConstants(const CameraConstants& cam);

    // Called from Streamline slReflexSetMarker / slPCLSetMarker hooks.
    void onSimulationStart(uint32_t frameId);
    void onPresentStart(uint32_t frameId);

    // Called from Streamline slSetTag / slSetTagForFrame hook.
    void onStreamlineResources(ID3D12Resource* depth, uint32_t depthW, uint32_t depthH, ID3D12Resource* hudless,
                               uint32_t hudlessW, uint32_t hudlessH, uint32_t depthState = 0, uint32_t hudlessState = 0,
                               uint32_t frameId = 0, ID3D12GraphicsCommandList* cmdList = nullptr,
                               uint32_t depthLifecycle = 0, uint32_t hudlessLifecycle = 0);

    // Called from Streamline slEvaluateFeature hook (DLSS / DLSS-RR) to snapshot tagged resources
    // if they were not already copied during slSetTagForFrame.
    void onStreamlineEvaluate(uint32_t frameId, ID3D12GraphicsCommandList* cmdList);

    // Called right before SwapChain::Present() with backbuffer in PRESENT state.
    // Leaves backbuffer in PRESENT state on return.
    bool onBeforePresent(ID3D12CommandQueue* queue, ID3D12Resource* backbuffer, uint32_t frameId);

    CameraTracker& cameraTracker() { return cameraTracker_; }
    RawMouseInput& rawInput() { return rawInput_; }

  private:
    struct FrameSlot
    {
        ID3D12CommandAllocator* alloc = nullptr;
        ID3D12Resource* matrixBuf = nullptr;
        uint8_t* matrixMap = nullptr;
        ID3D12Resource* temporalMatrixBuf = nullptr;
        uint8_t* temporalMatrixMap = nullptr;
        uint64_t fenceValue = 0;
    };

    struct DepthSnapshot
    {
        ID3D12Resource* tex = nullptr;
        uint32_t width = 0;
        uint32_t height = 0;
        uint32_t format = 0;
        uint32_t frameId = 0;
        uint32_t depthW = 0;
        uint32_t depthH = 0;
        bool valid = false;
    };

    struct HudlessSnapshot
    {
        ID3D12Resource* tex = nullptr;
        uint32_t width = 0;
        uint32_t height = 0;
        uint32_t format = 0;
        uint32_t frameId = 0;
        bool valid = false;
    };

    struct RetiredResource
    {
        ID3D12Resource* res = nullptr;
        uint64_t retireAtPresent = 0;
        uint64_t retireFenceValue = 0;
    };

    bool ensureCommandObjects();
    bool ensureTextures(uint32_t width, uint32_t height, uint32_t dxgiFormat);
    bool ensureGunMaskTexture(uint32_t width, uint32_t height);
    bool ensureTemporalHudTextures(uint32_t width, uint32_t height, uint32_t dxgiFormat);
    bool ensureEdgeBlurTexture(uint32_t width, uint32_t height, uint32_t dxgiFormat);
    bool ensureDepthSnapshot(uint32_t slot, uint32_t width, uint32_t height, uint32_t readableFormat, uint32_t flags);
    bool ensureHudlessSnapshot(uint32_t slot, uint32_t width, uint32_t height, uint32_t rawFormat);
    void snapshotDepthOnCmdList(ID3D12GraphicsCommandList* cmdList, uint32_t frameId, ID3D12Resource* src,
                                uint32_t srcW, uint32_t srcH, uint32_t srcState);
    void snapshotHudlessOnCmdList(ID3D12GraphicsCommandList* cmdList, uint32_t frameId, ID3D12Resource* src,
                                  uint32_t srcState);
    bool ensureAuxPipelines();
    void updateAuxColorDescriptors(uint32_t slot);
    void updateAuxUnhudDescriptors();
    void updateAuxMaskDescriptors(uint32_t slot);
    void updateAuxTemporalUpdateDescriptors();
    void updateAuxTemporalMaskDescriptors();
    void updateAuxEdgeBlurDescriptors();
    void rebuildAllAuxDescriptors();
    void setTaggedResource(ID3D12Resource*& slot, ID3D12Resource* incoming);
    void retireResource(ID3D12Resource* res, uint64_t delayPresents = kRetireAfterPresents);
    void flushRetiredResources(bool forceAll);
    void releaseD3D12Resources();

    CameraTracker cameraTracker_;
    TemporalHudTracker temporalHud_;
    FgCadenceTracker fgCadence_;
    RawMouseInput rawInput_;
    LatewarpSession latewarp_;

    mutable std::mutex stateMutex_;
    WarpConfig config_ {};
    WarpStatus status_ {};

    CameraConstants prevCalibCam_ {};
    bool hasPrevCalibCam_ = false;
    uint64_t prevCalibTimestampUs_ = 0;

    uint32_t presentingFrameId_ = 0;
    bool hasPresentingFrameId_ = false;
    uint64_t presentCount_ = 0;

    ID3D12Resource* taggedDepth_ = nullptr;
    uint32_t taggedDepthW_ = 0;
    uint32_t taggedDepthH_ = 0;
    uint32_t taggedDepthState_ = 0;
    uint32_t taggedDepthLifecycle_ = 0;
    uint32_t taggedDepthFrameId_ = 0;
    bool hasTaggedDepthFrameId_ = false;
    ID3D12Resource* taggedHudless_ = nullptr;
    uint32_t taggedHudlessW_ = 0;
    uint32_t taggedHudlessH_ = 0;
    uint32_t taggedHudlessState_ = 0;
    uint32_t taggedHudlessLifecycle_ = 0;
    uint32_t taggedHudlessFrameId_ = 0;
    bool hasTaggedHudlessFrameId_ = false;

    DepthSnapshot depthRing_[kSnapshotSlots] {};
    HudlessSnapshot hudlessRing_[kSnapshotSlots] {};
    int lastDepthSlot_ = -1;
    int lastHudlessSlot_ = -1;
    std::vector<RetiredResource> retiredResources_;

    ID3D12Device* device_ = nullptr;
    FrameSlot slots_[kPresentSlots] {};
    ID3D12GraphicsCommandList* cmdList_ = nullptr;
    ID3D12Fence* fence_ = nullptr;
    void* fenceEvent_ = nullptr;
    uint64_t fenceValue_ = 0;

    ID3D12Resource* colourCopy_ = nullptr;
    ID3D12Resource* uiColorAlphaTex_ = nullptr;
    ID3D12Resource* fgApartTex_ = nullptr;
    ID3D12Resource* fgSceneTex_ = nullptr;
    ID3D12Resource* noWarpMaskTex_ = nullptr;
    ID3D12Resource* prevBackbuffer_ = nullptr;
    ID3D12Resource* temporalHudConf_[2] {};
    ID3D12Resource* edgeBlurTex_ = nullptr;
    ID3D12Resource* outputTex_ = nullptr;

    ID3D12RootSignature* hudCoverRootSig_ = nullptr;
    ID3D12PipelineState* hudCoverPso_ = nullptr;
    ID3D12RootSignature* gunMaskRootSig_ = nullptr;
    ID3D12PipelineState* gunMaskPso_ = nullptr;
    ID3D12RootSignature* fgApartRootSig_ = nullptr;
    ID3D12PipelineState* fgApartPso_ = nullptr;
    ID3D12RootSignature* fgUnhudRootSig_ = nullptr;
    ID3D12PipelineState* fgUnhudPso_ = nullptr;
    ID3D12RootSignature* edgeBlurRootSig_ = nullptr;
    ID3D12PipelineState* edgeBlurPso_ = nullptr;
    ID3D12RootSignature* temporalHudUpdateRootSig_ = nullptr;
    ID3D12PipelineState* temporalHudUpdatePso_ = nullptr;
    ID3D12RootSignature* temporalHudMaskRootSig_ = nullptr;
    ID3D12PipelineState* temporalHudMaskPso_ = nullptr;
    ID3D12DescriptorHeap* auxHeap_ = nullptr;

    bool uiMaskInSrvState_ = false;
    bool hasValidFgApart_ = false;
    uint32_t fgApartFrameId_ = 0;

    uint32_t texWidth_ = 0;
    uint32_t texHeight_ = 0;
    uint32_t texFormat_ = 0;
    uint32_t edgeBlurW_ = 0;
    uint32_t edgeBlurH_ = 0;
    uint32_t edgeBlurFormat_ = 0;
    uint32_t maskTexWidth_ = 0;
    uint32_t maskTexHeight_ = 0;
    uint32_t temporalHudW_ = 0;
    uint32_t temporalHudH_ = 0;
    uint32_t temporalHudFormat_ = 0;
    uint32_t temporalHudPing_ = 0;
    float turnLatencyEmaMs_ = 0.0f;
    float nativeLatencyEmaMs_ = 0.0f;
    struct PendingLatencySample
    {
        uint64_t fenceValue = 0;
        uint64_t submitUs = 0;
        uint64_t anchorMouseUs = 0;
        uint64_t effectiveUsedUs = 0;
        bool hasMotion = false;
        bool valid = false;
    };
    PendingLatencySample pendingLatSample_ {};
    float gpuQueueEmaMs_ = 0.0f;
    std::atomic<bool> hostFgActive_ { false };
    std::atomic<bool> liveMouseActive_ { false };
    bool initialized_ = false;
};

} // namespace reflex2
