#pragma once

#include "reflex2/types.h"

#include <array>
#include <cstdint>
#include <mutex>

namespace reflex2
{

class CameraTracker
{
  public:
    static constexpr size_t kRingSize = 16;
    static constexpr size_t kSimStartRingSize = 32;

    void reset();

    void recordCamera(const CameraConstants& cam);
    void recordSimulationStart(uint32_t frameId, uint64_t timestampUs);
    bool findSimulationStart(uint32_t frameId, uint64_t& outTimestampUs) const;

    // Clamps mouse integration lookback start timestamp so queued/stalled frames never overshoot.
    static uint64_t clampMouseWindowStartUs(uint64_t frameTimestampUs, uint64_t targetEndUs, float maxWindowMs);

    // Finds the camera matching frameId if present, otherwise returns the latest valid camera.
    bool findCamera(uint32_t frameId, CameraConstants& outCam, bool* outExactMatch = nullptr) const;
    bool latestCamera(CameraConstants& outCam) const;
    bool latestTwoCameras(CameraConstants& outPrev, CameraConstants& outCur) const;

    // Updates sensitivity auto-calibration and menu/still-camera pause detection from two consecutive
    // rendered frames and the raw mouse deltas collected between them.
    void updateCalibration(const CameraConstants& prevCam, const CameraConstants& curCam, int32_t mouseDx,
                           int32_t mouseDy);

    // Produces the target camera by rotating rendered camera by pending raw mouse deltas.
    bool computeTargetCamera(const CameraConstants& rendered, int32_t pendingDx, int32_t pendingDy,
                             const WarpConfig& cfg, CameraConstants& outTarget, float& outYawDeg, float& outPitchDeg,
                             WarpPauseReason& outPauseReason) const;

    bool isPausedDueToStillCamera() const;
    float measuredYawDegPerCount() const;
    float measuredPitchDegPerCount() const;
    bool detectedInvertY() const;

  private:
    struct SimStartEntry
    {
        uint32_t frameId = 0;
        uint64_t timestampUs = 0;
        bool valid = false;
    };

    mutable std::mutex mutex_;
    std::array<CameraConstants, kRingSize> ring_ {};
    size_t writeIndex_ = 0;
    size_t count_ = 0;

    std::array<SimStartEntry, kSimStartRingSize> simStartRing_ {};
    size_t simStartWriteIndex_ = 0;
    size_t simStartCount_ = 0;

    bool hasMeasuredYaw_ = false;
    bool hasMeasuredPitch_ = false;
    float measuredYaw_ = 0.0f;
    float measuredPitch_ = 0.0f;
    bool invertYDetected_ = false;
    uint32_t yawSamples_ = 0;
    uint32_t pitchSamples_ = 0;

    uint32_t stillMouseStreak_ = 0;
    bool cameraStillDuringMouse_ = false;
};

} // namespace reflex2
