#pragma once

#include <cstdint>

namespace reflex2
{

struct MvProbeSample
{
    float mvPxX = 0.0f;
    float mvPxY = 0.0f;
    float depth = 0.0f;
    float valid = 0.0f;
};

struct MvRotationEstimate
{
    float yawDeg = 0.0f;
    float pitchDeg = 0.0f;
    uint32_t usedSamples = 0;
    bool valid = false;
};

struct MvCamera6DofEstimate
{
    bool valid = false;
    float yawDeg = 0.0f;
    float pitchDeg = 0.0f;
    float rollDeg = 0.0f;
    float transX = 0.0f;
    float transY = 0.0f;
    float transZ = 0.0f;
    float inlierRatio = 0.0f;
    float residualPx = 0.0f;
    uint32_t inliers = 0;
};

// Estimates frame-to-frame camera rotation (positive yaw = turned right, positive pitch = pitched up)
// from an 8x8 motion-vector grid sampled over the central 60% of the screen.
// Uses NGX/FSR convention: prevUv = curUv + mvPx / renderSize.
MvRotationEstimate estimateRotationFromMvGrid(const MvProbeSample samples[64], uint32_t mvWidth, uint32_t mvHeight,
                                              float fovYRad, float aspect, bool depthInverted, bool hasDepth);

// Solves the joint 6-DOF (omega, t) camera motion using Cauchy IRLS + Tikhonov regularization.
// Supports both the 8x8 central-60% grid (count == 64) and the 16x12 [0.08, 0.92] grid (count == 192).
// projM10 should be effM10 (wSign * viewToClip.m[10]) for LH/RH depth linearization.
bool estimateCamera6DofFromMvGrid(const MvProbeSample* samples, uint32_t count, float fovYRad, float aspect,
                                  bool depthInverted, float projM10, float projM14, MvCamera6DofEstimate& out,
                                  uint32_t mvWidth = 1920u, uint32_t mvHeight = 1080u);

// Tracks estimated camera pitch in Universal mode by integrating local pitch deltas and gently
// drift-correcting toward atan2(-sign * omega_roll, sign * omega_yaw) during horizontal turns,
// eliminating horizon-roll distortion on pitched turns without Streamline camera constants.
class VirtualPitchEstimator
{
  public:
    void reset(float initialPitchDeg = 0.0f);
    void update(float localYawDeg, float localPitchDeg, float localRollDeg);

    float pitchDeg() const { return pitchDeg_; }
    bool hasLock() const { return observations_ >= 3u; }
    uint32_t observations() const { return observations_; }

    float worldUpYawDeg(float localYawDeg, float localRollDeg) const;
    void applyVirtualPitchCorrection(float localYawDeg, float localPitchDeg, float localRollDeg, float& outWorldYawDeg,
                                     float& outWorldPitchDeg, float& outResidualRollDeg) const;

  private:
    float pitchDeg_ = 0.0f;
    uint32_t observations_ = 0u;
};

} // namespace reflex2
