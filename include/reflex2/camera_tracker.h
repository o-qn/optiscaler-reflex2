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
    static constexpr size_t kRingSize = 32;
    static constexpr size_t kSimStartRingSize = 64;
    static constexpr size_t kCalibWindowSize = 15;
    static constexpr size_t kPivotWindowSize = 25;
    static constexpr int kTrustOn = 3;
    static constexpr int kTrustMax = 12;
    static constexpr int kTrustCut = 3;

    void reset();

    void recordCamera(const CameraConstants& cam);
    void recordSimulationStart(uint32_t frameId, uint64_t timestampUs, int64_t mouseX = 0, int64_t mouseY = 0,
                               bool hasMouse = false, uint64_t mouseSeq = 0);
    bool findSimulationStart(uint32_t frameId, uint64_t& outTimestampUs, int64_t* outMouseX = nullptr,
                             int64_t* outMouseY = nullptr, bool* outHasMouse = nullptr,
                             uint64_t* outMouseSeq = nullptr) const;

    // Clamps mouse integration lookback start timestamp so queued/stalled frames never overshoot.
    static uint64_t clampMouseWindowStartUs(uint64_t frameTimestampUs, uint64_t targetEndUs, float maxWindowMs);

    // Finds the camera matching frameId if present, otherwise returns the latest valid camera.
    bool findCamera(uint32_t frameId, CameraConstants& outCam, bool* outExactMatch = nullptr) const;
    bool findCameraPair(uint32_t frameId, CameraConstants& outPrev, CameraConstants& outCur) const;
    bool latestCamera(CameraConstants& outCam) const;
    bool latestTwoCameras(CameraConstants& outPrev, CameraConstants& outCur) const;

    // Updates median/trust sensitivity calibration and menu/still-camera pause detection from two
    // consecutive rendered frames and the raw mouse deltas collected between them.
    void updateCalibration(const CameraConstants& prevCam, const CameraConstants& curCam, int32_t mouseDx,
                           int32_t mouseDy);

    // Produces the target camera by rotating rendered camera by pending raw mouse deltas.
    bool computeTargetCamera(const CameraConstants& rendered, int32_t pendingDx, int32_t pendingDy,
                             const WarpConfig& cfg, CameraConstants& outTarget, float& outYawDeg, float& outPitchDeg,
                             WarpPauseReason& outPauseReason) const;

    // Produces the target camera relative to renderedFrom using an anchor frame's cumulative mouse delta
    // (used for interpolated FG subframes so turns stay spaced cleanly relative to the real frame).
    bool computeTargetCameraFromAnchor(const CameraConstants& renderedFrom, const CameraConstants& anchorCam,
                                       int32_t anchorDx, int32_t anchorDy, const WarpConfig& cfg,
                                       CameraConstants& outTarget, float& outYawDeg, float& outPitchDeg,
                                       WarpPauseReason& outPauseReason) const;

    bool isPausedDueToStillCamera() const;
    bool isYawTrusted() const;
    bool isPitchTrusted() const;
    float measuredYawDegPerCount() const;
    float measuredPitchDegPerCount() const;
    bool detectedInvertY() const;
    float estimatedPivotDistance() const;
    uint32_t pivotSampleCount() const;

  private:
    struct AxisCalib
    {
        std::array<float, kCalibWindowSize> window {};
        size_t next = 0;
        size_t count = 0;
        float perCount = 0.0f; // signed degrees per mouse count
        bool known = false;
        int trust = 0;
        float easingResidualDeg = 0.0f;
        int32_t stretchCounts = 0;
        int32_t stretchTravel = 0;
        float stretchAngleDeg = 0.0f;
        uint32_t stretchFrames = 0;
    };

    struct SimStartEntry
    {
        uint32_t frameId = 0;
        uint64_t timestampUs = 0;
        int64_t mouseX = 0;
        int64_t mouseY = 0;
        uint64_t mouseSeq = 0;
        bool hasMouse = false;
        bool valid = false;
    };

    static void updateAxis(AxisCalib& axis, int32_t counts, float angleDeg);
    void updateWorldUpHintLocked(const CameraConstants& cam);
    void resetPivotLocked();
    void updatePivot(const CameraConstants& prevCam, const CameraConstants& curCam);

    mutable std::mutex mutex_;
    std::array<CameraConstants, kRingSize> ring_ {};
    size_t writeIndex_ = 0;
    size_t count_ = 0;

    std::array<SimStartEntry, kSimStartRingSize> simStartRing_ {};
    size_t simStartWriteIndex_ = 0;
    size_t simStartCount_ = 0;

    AxisCalib yawAxis_ {};
    AxisCalib pitchAxis_ {};

    std::array<float, kPivotWindowSize> pivotWindow_ {};
    size_t pivotNext_ = 0;
    size_t pivotCount_ = 0;
    float pivotMeters_ = 0.0f;

    Vec3 worldUpHint_ {};
    bool hasWorldUpHint_ = false;

    uint32_t stillMouseStreak_ = 0;
    bool cameraStillDuringMouse_ = false;
};

} // namespace reflex2
