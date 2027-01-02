#pragma once

#include "reflex2/profile_cache.h"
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
    static constexpr size_t kFovBucketCount = 4;
    static constexpr float kFovBucketTolRad = 0.035f; // ~2.0 deg vFOV match window
    static constexpr size_t kPivotWindowSize = 25;
    static constexpr size_t kInputPhaseWindowSize = 48;
    static constexpr size_t kInputPhaseMinLockSamples = 8;
    static constexpr size_t kInputPhaseMinSwitchSamples = 16;
    static constexpr uint32_t kMaxPhaseCacheMultiplier = 6u;
    static constexpr uint32_t kWorldUpConfirmFrames = 3;
    static constexpr uint32_t kMaxWorldUpVotes = 16;
    static constexpr uint32_t kFovBucketSettleFrames = 2;
    static constexpr int kTrustOn = 3;
    static constexpr int kTrustMax = 12;
    static constexpr int kTrustCut = 3;

    void reset();

    void recordCamera(const CameraConstants& cam);
    void recordSimulationStart(uint32_t frameId, uint64_t timestampUs, int64_t mouseX = 0, int64_t mouseY = 0,
                               bool hasMouse = false, uint64_t mouseSeq = 0, uint64_t travelX = 0,
                               uint64_t travelY = 0);
    bool findSimulationStart(uint32_t frameId, uint64_t& outTimestampUs, int64_t* outMouseX = nullptr,
                             int64_t* outMouseY = nullptr, bool* outHasMouse = nullptr, uint64_t* outMouseSeq = nullptr,
                             uint64_t* outTravelX = nullptr, uint64_t* outTravelY = nullptr) const;
    void recordSimulationEnd(uint32_t frameId, uint64_t timestampUs, int64_t mouseX = 0, int64_t mouseY = 0,
                             bool hasMouse = false, uint64_t mouseSeq = 0, uint64_t travelX = 0, uint64_t travelY = 0);
    bool findSimulationEnd(uint32_t frameId, uint64_t& outTimestampUs, int64_t* outMouseX = nullptr,
                           int64_t* outMouseY = nullptr, bool* outHasMouse = nullptr, uint64_t* outMouseSeq = nullptr,
                           uint64_t* outTravelX = nullptr, uint64_t* outTravelY = nullptr) const;

    // Extracts world-up-aware camera delta angles (degrees) between two valid cameras,
    // rejecting FOV zoom transitions, >100 ms hitches, and extreme camera cuts.
    bool extractCameraDeltaDeg(const CameraConstants& prevCam, const CameraConstants& curCam, float& outYawDeg,
                               float& outPitchDeg) const;

    // Observes a frame's camera delta against SimStart, SimEnd, PrevSimStart, and Prev2SimStart mouse deltas
    // to automatically detect which marker phase corresponds to the game's input consumption.
    void observeInputPhaseSample(float yawDeg, float pitchDeg, int32_t dStartX, int32_t dStartY, bool hasStart,
                                 int32_t dEndX, int32_t dEndY, bool hasEnd, int32_t dPrevStartX, int32_t dPrevStartY,
                                 bool hasPrevStart, int32_t dPrev2StartX = 0, int32_t dPrev2StartY = 0,
                                 bool hasPrev2Start = false);
    InputAnchorPhase detectedInputAnchorPhase() const;
    bool isInputAnchorPhaseLocked() const;
    void inputPhaseCorrelations(float& outStart, float& outEnd, float& outPrevStart) const;
    void inputPhaseCorrelations(float& outStart, float& outEnd, float& outPrevStart, float& outPrevMidStart,
                                float& outPrev2Start) const;

    // Resets only the input anchor phase estimator (e.g. across FG multiplier switches)
    // while preserving locked sensitivity calibration, world-up hint, and pivot state.
    void resetInputAnchorPhase();

    // Switches the input anchor phase estimator to the given FG multiplier (1..kMaxPhaseCacheMultiplier,
    // with 0 treated as 1), caching the last locked phase per multiplier so returning to a previously
    // seen multiplier restores it immediately while restarting background correlation probing.
    void switchInputAnchorPhaseMultiplier(uint32_t multiplier);

    // Compatibility wrapper delegating to switchInputAnchorPhaseMultiplier(fgActive ? 2u : 1u).
    void switchInputAnchorPhaseMode(bool fgActive);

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
                           int32_t mouseDy, int32_t arrivedDx = 0, int32_t arrivedDy = 0);

    // Updates sensitivity calibration and menu pause detection from directly measured
    // camera rotation angles (e.g. estimated from motion vectors without Streamline constants).
    // Optional fovYRad enables per-FOV bucket caching in Universal mode when available.
    void updateCalibrationFromAngles(float yawDeg, float pitchDeg, int32_t mouseDx, int32_t mouseDy,
                                     int32_t arrivedDx = 0, int32_t arrivedDy = 0, uint64_t dtUs = 16667ull,
                                     float fovYRad = 0.0f);

    // Host hook to report OS cursor visibility (e.g. Win32 GetCursorInfo CURSOR_SHOWING)
    // for zero-frame menu pause without breaking portable Linux builds/tests.
    void setExternalCursorVisible(bool visible);
    bool isExternalCursorVisible() const;
    void setPauseOnVisibleCursor(bool enabled);
    bool isPauseOnVisibleCursorEnabled() const;

    // Effective maximum warp angle after optional FOV scaling and reversal travel clamping.
    static float effectiveMaxAngleDeg(const CameraConstants& cam, const WarpConfig& cfg, float reversalScale = 1.0f);

    // Monotonic C1 soft-knee saturation: 1:1 linear up to 0.70 * maxAngleDeg, then smoothly
    // approaches maxAngleDeg via tanh without kinks or negative-slope pull-back.
    static float softCapAngleDeg(float angleDeg, float maxAngleDeg);

    // Produces the target camera by rotating rendered camera by pending raw mouse deltas.
    bool computeTargetCamera(const CameraConstants& rendered, int32_t pendingDx, int32_t pendingDy,
                             const WarpConfig& cfg, CameraConstants& outTarget, float& outYawDeg, float& outPitchDeg,
                             WarpPauseReason& outPauseReason, float reversalScale = 1.0f) const;

    // Produces the target camera relative to renderedFrom using an anchor frame's cumulative mouse delta
    // (used for interpolated FG subframes so turns stay spaced cleanly relative to the real frame).
    bool computeTargetCameraFromAnchor(const CameraConstants& renderedFrom, const CameraConstants& anchorCam,
                                       int32_t anchorDx, int32_t anchorDy, const WarpConfig& cfg,
                                       CameraConstants& outTarget, float& outYawDeg, float& outPitchDeg,
                                       WarpPauseReason& outPauseReason, float reversalScale = 1.0f) const;

    bool isPausedDueToStillCamera() const;
    bool isYawTrusted() const;
    bool isPitchTrusted() const;
    bool isYawTrustedForFov(float fovYRad) const;
    bool isPitchTrustedForFov(float fovYRad) const;
    bool hasUsableYawCalibration(float fovYRad = 0.0f) const;
    bool hasUsablePitchCalibration(float fovYRad = 0.0f) const;
    float measuredYawDegPerCount() const;
    float measuredPitchDegPerCount() const;
    float signedYawDegPerCount() const;
    float signedPitchDegPerCount() const;
    float signedYawDegPerCountForFov(float fovYRad) const;
    float signedPitchDegPerCountForFov(float fovYRad) const;
    bool detectedInvertY() const;
    float estimatedPivotDistance() const;
    float estimatedPivotLateralOffset() const;
    float estimatedPivotVerticalOffset() const;
    uint32_t pivotSampleCount() const;
    Vec3 estimatedLinearVelocity() const;
    bool getWorldUpHint(Vec3& outHint) const;
    bool computeTranslationLeadOffset(float anchorAgeSec, const WarpConfig& cfg, float outOffset[3]) const;
    size_t cachedFovBucketCount() const;

    // Fast calibration / zero-warmup helpers:
    float fovScaleExponent() const;
    bool isMouseAccelDetected() const;
    void exportProfile(CalibrationProfile& outProfile, uint64_t exeHash = 0ull, uint64_t unixSec = 0ull) const;
    bool importProfile(const CalibrationProfile& profile);

    // Pure Huber-IRLS 1-parameter weighted regression step with exponential forgetting.
    static float computeHuberIrlsSlope(const float* samples, const uint32_t* weights, size_t count, float prevEstimate,
                                       float huberDelta);

  private:
    struct AxisCalib
    {
        std::array<float, kCalibWindowSize> window {};
        size_t next = 0;
        size_t count = 0;
        float perCount = 0.0f; // signed degrees per mouse count
        float lastGoodPerCount = 0.0f;
        bool known = false;
        bool hasLastGood = false;
        bool contradicted = false;
        int trust = 0;
        uint32_t gainMismatchStreak = 0;
        uint32_t contradictionStreak = 0;
        float easingResidualDeg = 0.0f;
        int32_t stretchCounts = 0;
        int32_t stretchTravel = 0;
        float stretchAngleDeg = 0.0f;
        uint32_t stretchFrames = 0;
        // Huber-IRLS fast estimator + optional speed-dependent mouse-accel regression.
        float irlsPerCount = 0.0f;
        float irlsWeight = 0.0f;
        bool hasIrls = false;
        float speedSumW = 0.0f;
        float speedSumX = 0.0f;
        float speedSumY = 0.0f;
        float speedSumXX = 0.0f;
        float speedSumXY = 0.0f;
        float speedSumYY = 0.0f;
        float accelK0 = 0.0f;
        float accelK1 = 0.0f;
        bool accelActive = false;
        bool bootstrapSignLocked = false;
        float bootstrapSign = -1.0f;
        bool seededFromProfile = false;
    };

    struct FovBucket
    {
        float fovYRad = 0.0f;
        uint64_t lastUsedTick = 0;
        bool hasFov = false;
        bool used = false;
        AxisCalib yaw {};
        AxisCalib pitch {};
    };

    struct SimStartEntry
    {
        uint32_t frameId = 0;
        uint64_t timestampUs = 0;
        int64_t mouseX = 0;
        int64_t mouseY = 0;
        uint64_t mouseSeq = 0;
        uint64_t travelX = 0;
        uint64_t travelY = 0;
        bool hasMouse = false;
        bool valid = false;
    };

    struct InputPhaseSample
    {
        float yawDeg = 0.0f;
        float pitchDeg = 0.0f;
        int32_t dStartX = 0;
        int32_t dStartY = 0;
        int32_t dEndX = 0;
        int32_t dEndY = 0;
        int32_t dPrevStartX = 0;
        int32_t dPrevStartY = 0;
        int32_t dPrev2StartX = 0;
        int32_t dPrev2StartY = 0;
        bool hasEnd = false;
        bool hasPrevStart = false;
        bool hasPrev2Start = false;
    };

    struct ResolvedAxisValue
    {
        float perCount = 0.0f;
        float confidence = 0.0f;
        bool trusted = false;
        bool usable = false;
    };

    static float axisConfidence(const AxisCalib& axis);
    static float axisEffectivePerCount(const AxisCalib& axis);
    static bool axisUsable(const AxisCalib& axis);
    static void updateAxis(AxisCalib& axis, int32_t counts, float angleDeg, uint64_t dtUs = 16667ull);
    static bool isValidFovYRad(float fovYRad);
    int findFovBucketLocked(float fovYRad) const;
    ResolvedAxisValue resolveAxisCalibLocked(float fovYRad, bool isPitch) const;
    void updateFovScaleExponentLocked();
    size_t selectFovBucketLocked(float fovYRad);
    void updateCalibrationFromAnglesInternal(float yawDeg, float pitchDeg, int32_t mouseDx, int32_t mouseDy,
                                             int32_t arrivedDx, int32_t arrivedDy, uint64_t dtUs, float fovYRad,
                                             bool nearPitchClamp);
    void updateWorldUpHintLocked(const CameraConstants& cam);
    void resetPivotLocked();
    void resetInputAnchorPhaseLocked();
    void decayPivotWindowLocked(float keepFraction);
    void updatePivot(const CameraConstants& prevCam, const CameraConstants& curCam);
    void updateLinearVelocityLocked(const CameraConstants& prevCam, const CameraConstants& curCam);
    void resetLinearVelocityLocked();

    mutable std::mutex mutex_;
    std::array<CameraConstants, kRingSize> ring_ {};
    size_t writeIndex_ = 0;
    size_t count_ = 0;

    std::array<SimStartEntry, kSimStartRingSize> simStartRing_ {};
    size_t simStartWriteIndex_ = 0;
    size_t simStartCount_ = 0;

    std::array<SimStartEntry, kSimStartRingSize> simEndRing_ {};
    size_t simEndWriteIndex_ = 0;
    size_t simEndCount_ = 0;
    bool simEndObserved_ = false;

    std::array<InputPhaseSample, kInputPhaseWindowSize> phaseWindow_ {};
    size_t phaseNext_ = 0;
    size_t phaseCount_ = 0;
    InputAnchorPhase inputAnchorPhase_ = InputAnchorPhase::SimStart;
    bool inputPhaseLocked_ = false;
    size_t samplesSincePhaseChange_ = 0;
    float inputPhaseCorrStart_ = 0.0f;
    float inputPhaseCorrEnd_ = 0.0f;
    float inputPhaseCorrPrevStart_ = 0.0f;
    float inputPhaseCorrPrevMid_ = 0.0f;
    float inputPhaseCorrPrev2_ = 0.0f;
    std::array<bool, kMaxPhaseCacheMultiplier + 1u> hasCachedPhaseByMult_ {};
    std::array<InputAnchorPhase, kMaxPhaseCacheMultiplier + 1u> cachedPhaseByMult_ {};
    uint32_t currentPhaseMult_ = 1u;

    std::array<FovBucket, kFovBucketCount> fovBuckets_ {};
    size_t activeBucket_ = 0;
    uint64_t bucketTick_ = 0;
    float stableFovRefRad_ = 0.0f;
    float prevAngleFovRad_ = 0.0f;
    uint32_t fovStableFrames_ = 0;
    float fovScaleExponent_ = 1.0f; // learned tan(fov/2)^gamma, [0..1]

    std::array<float, kPivotWindowSize> pivotWindow_ {};
    size_t pivotNext_ = 0;
    size_t pivotCount_ = 0;
    float pivotMeters_ = 0.0f;
    std::array<float, kPivotWindowSize> pivotLateralWindow_ {};
    size_t pivotLateralNext_ = 0;
    size_t pivotLateralCount_ = 0;
    float pivotLateralMeters_ = 0.0f;
    std::array<float, kPivotWindowSize> pivotVerticalWindow_ {};
    size_t pivotVerticalNext_ = 0;
    size_t pivotVerticalCount_ = 0;
    float pivotVerticalMeters_ = 0.0f;
    uint32_t pivotStationaryFrames_ = 0;

    Vec3 linearVel_ {};
    float linearVelDamp_ = 1.0f;
    bool hasLinearVel_ = false;
    bool linearVelTeleported_ = false;
    uint32_t lastVelFrameId_ = 0;
    bool hasLastVelFrameId_ = false;

    Vec3 worldUpHint_ {};
    bool hasWorldUpHint_ = false;
    uint32_t worldUpVotesY_ = 0;
    uint32_t worldUpVotesZ_ = 0;
    uint32_t lastWorldUpFrameId_ = 0;
    bool hasLastWorldUpFrameId_ = false;

    uint32_t stillMouseFrames_ = 0;
    float stillMouseAccum_ = 0.0f;
    float stillExpectedDegAccum_ = 0.0f;
    bool cameraStillDuringMouse_ = false;
    bool externalCursorVisible_ = false;
    bool pauseOnVisibleCursor_ = false;
    mutable bool rollDiffActive_ = false;
};

} // namespace reflex2
