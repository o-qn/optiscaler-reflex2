#pragma once

#include "reflex2/camera_tracker.h"
#include "reflex2/fg_cadence.h"
#include "reflex2/latewarp_ngx.h"
#include "reflex2/raw_input.h"
#include "reflex2/types.h"

#include <atomic>
#include <cstdint>
#include <mutex>
#include <string>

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
// Hooks feed Streamline constants + resource tags, and onBeforePresent executes
// NVIDIA Reflex 2 Frame Warp cleanly on the game's present queue before Present().
class FrameWarpEngine
{
  public:
    FrameWarpEngine() = default;
    ~FrameWarpEngine();

    FrameWarpEngine(const FrameWarpEngine&) = delete;
    FrameWarpEngine& operator=(const FrameWarpEngine&) = delete;

    bool initialize(ID3D12Device* device, const NgxD3D12Callbacks& ngx, const std::wstring& latewarpDir,
                    const std::wstring& logDir = L"", bool startOwnRawInput = true);
    void shutdown();

    void onRawMouseDelta(int32_t dx, int32_t dy);

    void setConfig(const WarpConfig& cfg);
    WarpConfig config() const;
    WarpStatus status() const;

    // Called from Streamline slSetConstants hook.
    void onStreamlineConstants(const CameraConstants& cam);

    // Called from Streamline slSetTag / slSetTagForFrame hook.
    void onStreamlineResources(ID3D12Resource* depth, uint32_t depthW, uint32_t depthH, ID3D12Resource* hudless,
                               uint32_t hudlessW, uint32_t hudlessH, uint32_t depthState = 0,
                               uint32_t hudlessState = 0);

    // Called right before SwapChain::Present() with backbuffer in PRESENT state.
    // Leaves backbuffer in PRESENT state on return.
    bool onBeforePresent(ID3D12CommandQueue* queue, ID3D12Resource* backbuffer, uint32_t frameId);

    CameraTracker& cameraTracker() { return cameraTracker_; }
    RawMouseInput& rawInput() { return rawInput_; }

  private:
    bool ensureCommandObjects();
    bool ensureTextures(uint32_t width, uint32_t height, uint32_t dxgiFormat);
    bool ensureHudlessCopy(uint32_t width, uint32_t height, uint32_t dxgiFormat);
    bool ensureMatrixBuffer();
    bool ensureHudDiffPipeline();
    void releaseD3D12Resources();

    CameraTracker cameraTracker_;
    FgCadenceTracker fgCadence_;
    RawMouseInput rawInput_;
    LatewarpSession latewarp_;

    mutable std::mutex stateMutex_;
    WarpConfig config_ {};
    WarpStatus status_ {};

    CameraConstants prevCalibCam_ {};
    bool hasPrevCalibCam_ = false;
    uint64_t prevCalibTimestampUs_ = 0;

    ID3D12Resource* taggedDepth_ = nullptr;
    uint32_t taggedDepthW_ = 0;
    uint32_t taggedDepthH_ = 0;
    uint32_t taggedDepthState_ = 0;
    ID3D12Resource* taggedHudless_ = nullptr;
    uint32_t taggedHudlessW_ = 0;
    uint32_t taggedHudlessH_ = 0;
    uint32_t taggedHudlessState_ = 0;

    ID3D12Device* device_ = nullptr;
    ID3D12CommandAllocator* cmdAlloc_ = nullptr;
    ID3D12GraphicsCommandList* cmdList_ = nullptr;
    ID3D12Fence* fence_ = nullptr;
    void* fenceEvent_ = nullptr;
    uint64_t fenceValue_ = 0;

    ID3D12Resource* colourCopy_ = nullptr;
    ID3D12Resource* hudlessCopy_ = nullptr;
    ID3D12Resource* uiColorAlphaTex_ = nullptr;
    ID3D12Resource* outputTex_ = nullptr;
    ID3D12Resource* matrixBuffer_ = nullptr;
    uint8_t* matrixMappedPtr_ = nullptr;

    ID3D12RootSignature* hudDiffRootSig_ = nullptr;
    ID3D12PipelineState* hudDiffPso_ = nullptr;
    ID3D12DescriptorHeap* hudDiffHeap_ = nullptr;
    bool hasValidUiMask_ = false;
    bool uiMaskInSrvState_ = false;

    uint32_t texWidth_ = 0;
    uint32_t texHeight_ = 0;
    uint32_t texFormat_ = 0;
    uint32_t hudlessFormat_ = 0;
    bool initialized_ = false;
};

} // namespace reflex2
