#pragma once

#include "reflex2/types.h"

#include <cstdint>

namespace reflex2
{

struct FgPresentPhase
{
    uint32_t multiplier = 1;
    uint32_t subIndex = 0;
    float phaseT = 1.0f;
    bool isGenerated = false;
    bool isSteady = false;
    bool overflow = false;
    int32_t frameOffset = 0;
    uint64_t targetEarlierUs = 0;
};

// Detects 1x..6x Frame Generation cadence from repeated camera frameIds across
// consecutive Present calls and computes normalized interpolation phase t.
class FgCadenceTracker
{
  public:
    static constexpr uint32_t kMaxMultiplier = 6;
    static constexpr uint64_t kGapResetUs = 250000;

    void reset();

    FgPresentPhase observePresent(uint32_t latestCameraFrameId, uint64_t timestampUs,
                                  FgTimingMode timingMode = FgTimingMode::Auto, bool hostFgActive = false);

    uint32_t confirmedMultiplier() const { return confirmedMult_; }
    uint64_t baseFrameIntervalUs() const { return baseFrameUs_; }
    uint64_t cycleSpanUs() const { return cycleSpanUs_; }

  private:
    bool initialized_ = false;
    uint32_t currentFrameId_ = 0;
    uint32_t cycleCount_ = 0;
    uint64_t lastPresentUs_ = 0;
    uint64_t lastFrameStartUs_ = 0;
    uint64_t baseFrameUs_ = 16667;
    uint64_t cycleSpanUs_ = 0;

    uint32_t pendingMult_ = 1;
    uint32_t pendingMatchStreak_ = 0;
    uint32_t confirmedMult_ = 1;
    uint32_t steadyCycles_ = 0;
    uint32_t singleFrameDropStreak_ = 0;
    bool continuousValid_ = false;
    int32_t continuousStep_ = 0;
    uint32_t realignStreak_ = 0;
};

// Interpolates camera pose at phase t in [0, 1] between consecutive rendered frames
// while preserving basis orthogonality and handedness.
CameraConstants interpolateCamera(const CameraConstants& prevCam, const CameraConstants& curCam, float t);

} // namespace reflex2
