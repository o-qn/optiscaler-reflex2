#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <thread>

namespace reflex2
{

struct StickSample
{
    float rx = 0.0f; // normalized [-1..1]
    float ry = 0.0f; // normalized [-1..1]
    uint64_t timestampUs = 0;
};

// Lock-free single-producer / multi-snapshot ring buffer of analog stick samples
// with atomic seqlock consumed anchor tracking.
class StickStateRing
{
  public:
    static constexpr size_t kCapacity = 1024;

    void clear()
    {
        writeSeq_.store(0, std::memory_order_release);
        for (auto& slot : slots_)
        {
            slot.seq.store(0, std::memory_order_relaxed);
            slot.rx.store(0.0f, std::memory_order_relaxed);
            slot.ry.store(0.0f, std::memory_order_relaxed);
            slot.timestampUs.store(0, std::memory_order_relaxed);
        }
        std::scoped_lock lock(consumedWriteMutex_);
        beginConsumedWrite();
        consumed_.seq.store(0, std::memory_order_relaxed);
        consumed_.rx.store(0.0f, std::memory_order_relaxed);
        consumed_.ry.store(0.0f, std::memory_order_relaxed);
        consumed_.timestampUs.store(0, std::memory_order_relaxed);
        endConsumedWrite();
    }

    uint64_t push(float rx, float ry, uint64_t timestampUs)
    {
        if (!std::isfinite(rx) || !std::isfinite(ry))
            return writeSeq_.load(std::memory_order_acquire);

        const float crx = std::clamp(rx, -1.0f, 1.0f);
        const float cry = std::clamp(ry, -1.0f, 1.0f);
        const uint64_t seq = writeSeq_.load(std::memory_order_relaxed) + 1u;
        Slot& slot = slots_[seq % kCapacity];
        slot.seq.store(0, std::memory_order_relaxed);
        std::atomic_thread_fence(std::memory_order_release);
        slot.rx.store(crx, std::memory_order_relaxed);
        slot.ry.store(cry, std::memory_order_relaxed);
        slot.timestampUs.store(timestampUs, std::memory_order_relaxed);
        slot.seq.store(seq, std::memory_order_release);
        writeSeq_.store(seq, std::memory_order_release);
        return seq;
    }

    uint64_t currentSeq() const { return writeSeq_.load(std::memory_order_acquire); }

    bool latest(StickSample& out) const
    {
        for (int attempt = 0; attempt < 64; ++attempt)
        {
            const uint64_t seq = writeSeq_.load(std::memory_order_acquire);
            if (seq == 0u)
                return false;
            if (tryReadSlot(seq, out))
                return true;
        }
        return false;
    }

    void markConsumed(uint64_t seq)
    {
        if (seq == 0u)
            return;
        StickSample s {};
        const bool ok = tryReadSlot(seq, s);
        std::scoped_lock lock(consumedWriteMutex_);
        if (seq < consumed_.seq.load(std::memory_order_relaxed))
            return;
        beginConsumedWrite();
        consumed_.seq.store(seq, std::memory_order_relaxed);
        if (ok)
        {
            consumed_.rx.store(s.rx, std::memory_order_relaxed);
            consumed_.ry.store(s.ry, std::memory_order_relaxed);
            consumed_.timestampUs.store(s.timestampUs, std::memory_order_relaxed);
        }
        endConsumedWrite();
    }

    bool consumedSnapshot(uint64_t& outSeq, StickSample& outSample) const
    {
        for (int attempt = 0;; ++attempt)
        {
            const uint64_t g1 = consumed_.gen.load(std::memory_order_acquire);
            if ((g1 & 1u) != 0u)
            {
                if (attempt >= 32)
                    std::this_thread::yield();
                continue;
            }
            const uint64_t seq = consumed_.seq.load(std::memory_order_relaxed);
            StickSample s {};
            s.rx = consumed_.rx.load(std::memory_order_relaxed);
            s.ry = consumed_.ry.load(std::memory_order_relaxed);
            s.timestampUs = consumed_.timestampUs.load(std::memory_order_relaxed);
            std::atomic_thread_fence(std::memory_order_acquire);
            if (consumed_.gen.load(std::memory_order_relaxed) == g1)
            {
                outSeq = seq;
                outSample = s;
                return seq != 0u;
            }
            if (attempt >= 32)
                std::this_thread::yield();
        }
    }

    // Copies up to maxCount samples in oldest-first order for (fromUsExclusive, toUsInclusive].
    size_t samplesInRange(uint64_t fromUsExclusive, uint64_t toUsInclusive, StickSample* outBuf, size_t maxCount) const
    {
        if (!outBuf || maxCount == 0u || toUsInclusive <= fromUsExclusive)
            return 0u;
        const uint64_t latestSeq = writeSeq_.load(std::memory_order_acquire);
        if (latestSeq == 0u)
            return 0u;
        const uint64_t avail = (std::min) (latestSeq, static_cast<uint64_t>(kCapacity));
        const uint64_t firstSeq = latestSeq - avail + 1u;

        size_t written = 0u;
        for (uint64_t seq = latestSeq; seq >= firstSeq && written < maxCount; --seq)
        {
            StickSample s {};
            if (!tryReadSlot(seq, s))
                continue;
            if (s.timestampUs <= fromUsExclusive)
                break;
            if (s.timestampUs <= toUsInclusive)
                outBuf[written++] = s;
            if (seq == firstSeq)
                break;
        }
        // Reverse in place to oldest-first.
        for (size_t i = 0; i < written / 2u; ++i)
            std::swap(outBuf[i], outBuf[written - 1u - i]);
        return written;
    }

  private:
    struct Slot
    {
        std::atomic<uint64_t> seq { 0 };
        std::atomic<float> rx { 0.0f };
        std::atomic<float> ry { 0.0f };
        std::atomic<uint64_t> timestampUs { 0 };
    };

    struct ConsumedState
    {
        std::atomic<uint64_t> gen { 0 };
        std::atomic<uint64_t> seq { 0 };
        std::atomic<float> rx { 0.0f };
        std::atomic<float> ry { 0.0f };
        std::atomic<uint64_t> timestampUs { 0 };
    };

    bool tryReadSlot(uint64_t seq, StickSample& out) const
    {
        if (seq == 0u)
            return false;
        const Slot& slot = slots_[seq % kCapacity];
        if (slot.seq.load(std::memory_order_acquire) != seq)
            return false;
        StickSample s {};
        s.rx = slot.rx.load(std::memory_order_relaxed);
        s.ry = slot.ry.load(std::memory_order_relaxed);
        s.timestampUs = slot.timestampUs.load(std::memory_order_relaxed);
        std::atomic_thread_fence(std::memory_order_acquire);
        if (slot.seq.load(std::memory_order_relaxed) != seq)
            return false;
        out = s;
        return true;
    }

    void beginConsumedWrite()
    {
        const uint64_t g = consumed_.gen.load(std::memory_order_relaxed);
        consumed_.gen.store(g + 1u, std::memory_order_relaxed);
        std::atomic_thread_fence(std::memory_order_release);
    }

    void endConsumedWrite()
    {
        const uint64_t g = consumed_.gen.load(std::memory_order_relaxed);
        consumed_.gen.store(g + 1u, std::memory_order_release);
    }

    std::atomic<uint64_t> writeSeq_ { 0 };
    mutable std::mutex consumedWriteMutex_;
    ConsumedState consumed_ {};
    std::array<Slot, kCapacity> slots_ {};
};

// Fits monotonic analog-stick response curve:
//   omega(s) = k * max(0, |s| - deadzone)^p   [deg/sec]
// independently per axis (yaw/pitch) with turn-acceleration ramp tracking.
class StickCurveCalibrator
{
  public:
    struct AxisParams
    {
        float gainDegPerSec = 0.0f; // signed k (sign matches camera angle / stick)
        float deadzone = 0.12f;     // [0..0.40]
        float exponent = 1.6f;      // [0.8..3.5]
        float rampState = 1.0f;     // [0..1] turn-acceleration ramp tracker
        uint32_t sampleCount = 0;
        bool valid = false;
    };

    void reset()
    {
        yaw_ = AxisParams {};
        pitch_ = AxisParams {};
        yawBufCount_ = 0u;
        yawBufNext_ = 0u;
        pitchBufCount_ = 0u;
        pitchBufNext_ = 0u;
    }

    void update(float stickX, float stickY, float dtSec, float yawDeltaDeg, float pitchDeltaDeg)
    {
        if (!std::isfinite(dtSec) || dtSec <= 1e-4f || dtSec > 0.1f)
            return;
        updateAxis(yaw_, yawBuf_, yawBufNext_, yawBufCount_, stickX, dtSec, yawDeltaDeg);
        updateAxis(pitch_, pitchBuf_, pitchBufNext_, pitchBufCount_, stickY, dtSec, pitchDeltaDeg);
    }

    // Convenience single-axis updater matching StickCurveCalibrator::update(stickVal, dtSec, angleDeg).
    void update(float stickVal, float dtSec, float angleDeg, bool isPitch = false)
    {
        if (!std::isfinite(dtSec) || dtSec <= 1e-4f || dtSec > 0.1f)
            return;
        if (isPitch)
            updateAxis(pitch_, pitchBuf_, pitchBufNext_, pitchBufCount_, stickVal, dtSec, angleDeg);
        else
            updateAxis(yaw_, yawBuf_, yawBufNext_, yawBufCount_, stickVal, dtSec, angleDeg);
    }

    float evalAngularVelDegPerSec(float stickVal, bool isPitch = false) const
    {
        const AxisParams& a = isPitch ? pitch_ : yaw_;
        if (!a.valid || !std::isfinite(stickVal))
            return 0.0f;
        const float mag = std::fabs(stickVal);
        if (mag <= a.deadzone)
            return 0.0f;
        const float span = (std::max) (1e-4f, 1.0f - a.deadzone);
        const float norm = std::clamp((mag - a.deadzone) / span, 0.0f, 1.0f);
        const float sign = (stickVal >= 0.0f) ? 1.0f : -1.0f;
        return sign * a.gainDegPerSec * std::pow(norm, a.exponent) * a.rampState;
    }

    bool predictAngleDelta(const StickStateRing& ring, uint64_t anchorUs, uint64_t nowUs, float& outYawDeg,
                           float& outPitchDeg) const
    {
        outYawDeg = 0.0f;
        outPitchDeg = 0.0f;
        if (nowUs <= anchorUs || (!yaw_.valid && !pitch_.valid))
            return false;

        StickSample samples[128] {};
        const size_t n = ring.samplesInRange(anchorUs, nowUs, samples, 128u);
        uint64_t prevUs = anchorUs;
        double sumYaw = 0.0;
        double sumPitch = 0.0;
        float lastX = 0.0f;
        float lastY = 0.0f;

        if (n == 0u)
        {
            StickSample latest {};
            if (!ring.latest(latest) || latest.timestampUs > nowUs)
                return false;
            const double dt = std::clamp(static_cast<double>(nowUs - anchorUs) * 1e-6, 0.0, 0.1);
            sumYaw = static_cast<double>(evalAngularVelDegPerSec(latest.rx, false)) * dt;
            sumPitch = static_cast<double>(evalAngularVelDegPerSec(latest.ry, true)) * dt;
        }
        else
        {
            for (size_t i = 0; i < n; ++i)
            {
                const double dt = std::clamp(static_cast<double>(samples[i].timestampUs - prevUs) * 1e-6, 0.0, 0.1);
                sumYaw += static_cast<double>(evalAngularVelDegPerSec(samples[i].rx, false)) * dt;
                sumPitch += static_cast<double>(evalAngularVelDegPerSec(samples[i].ry, true)) * dt;
                prevUs = samples[i].timestampUs;
                lastX = samples[i].rx;
                lastY = samples[i].ry;
            }
            if (nowUs > prevUs)
            {
                const double dt = std::clamp(static_cast<double>(nowUs - prevUs) * 1e-6, 0.0, 0.1);
                sumYaw += static_cast<double>(evalAngularVelDegPerSec(lastX, false)) * dt;
                sumPitch += static_cast<double>(evalAngularVelDegPerSec(lastY, true)) * dt;
            }
        }

        outYawDeg = static_cast<float>(sumYaw);
        outPitchDeg = static_cast<float>(sumPitch);
        return std::isfinite(outYawDeg) && std::isfinite(outPitchDeg);
    }

    const AxisParams& yawParams() const { return yaw_; }
    const AxisParams& pitchParams() const { return pitch_; }

  private:
    static constexpr size_t kFitBufSize = 64;
    struct FitSample
    {
        float absStick = 0.0f;
        float rateDegPerSec = 0.0f; // sign-aligned with positive stick
    };

    static void updateAxis(AxisParams& axis, std::array<FitSample, kFitBufSize>& buf, size_t& next, size_t& count,
                           float stickVal, float dtSec, float angleDeg)
    {
        if (!std::isfinite(stickVal) || !std::isfinite(angleDeg))
            return;

        const float absStick = std::fabs(stickVal);
        const float rate = angleDeg / dtSec;
        const float absRate = std::fabs(rate);

        // Inside nominal deadzone with tiny camera motion: track upper deadzone edge slightly.
        if (absStick < 0.05f)
        {
            axis.rampState = (std::max) (0.25f, axis.rampState * 0.85f);
            return;
        }
        if (absRate < 1.0f && absStick <= 0.35f)
        {
            if (absStick > axis.deadzone)
                axis.deadzone = std::clamp(axis.deadzone * 0.7f + absStick * 0.3f, 0.0f, 0.35f);
            axis.rampState = (std::max) (0.25f, axis.rampState * 0.9f);
            return;
        }

        if (absRate < 1.0f)
            return;

        const float signedRate = (stickVal >= 0.0f) ? rate : -rate;
        buf[next] = FitSample { absStick, signedRate };
        next = (next + 1u) % kFitBufSize;
        count = (std::min) (kFitBufSize, count + 1u);
        ++axis.sampleCount;

        // Track turn-acceleration ramp smoothly when deflected strongly.
        if (axis.valid && absStick > axis.deadzone + 0.1f)
        {
            const float span = (std::max) (1e-4f, 1.0f - axis.deadzone);
            const float norm = std::clamp((absStick - axis.deadzone) / span, 0.0f, 1.0f);
            const float steadyRate = std::fabs(axis.gainDegPerSec) * std::pow(norm, axis.exponent);
            if (steadyRate > 1e-2f)
            {
                const float ratio = std::clamp(absRate / steadyRate, 0.25f, 1.0f);
                axis.rampState = std::clamp(axis.rampState * 0.75f + ratio * 0.25f, 0.25f, 1.0f);
            }
        }
        else
        {
            axis.rampState = (std::min) (1.0f, axis.rampState + 0.25f);
        }

        if (count < 4u)
            return;

        // Fit power law log(|rate|) = log(|k|) + p * log(norm) over active samples above deadzone.
        // Determine sign by majority vote of signedRate.
        double signSum = 0.0;
        double sumX = 0.0;
        double sumY = 0.0;
        double sumXX = 0.0;
        double sumXY = 0.0;
        size_t fitN = 0u;
        const float dz = axis.deadzone;
        const float span = (std::max) (1e-4f, 1.0f - dz);
        for (size_t i = 0; i < count; ++i)
        {
            const FitSample& s = buf[i];
            if (s.absStick <= dz + 0.03f || std::fabs(s.rateDegPerSec) < 1.0f)
                continue;
            const float norm = std::clamp((s.absStick - dz) / span, 0.02f, 1.0f);
            const double lx = std::log(static_cast<double>(norm));
            const double ly = std::log(static_cast<double>(std::fabs(s.rateDegPerSec)));
            signSum += static_cast<double>(s.rateDegPerSec);
            sumX += lx;
            sumY += ly;
            sumXX += lx * lx;
            sumXY += lx * ly;
            ++fitN;
        }
        if (fitN < 3u)
            return;

        const double nD = static_cast<double>(fitN);
        const double denom = nD * sumXX - sumX * sumX;
        double p = static_cast<double>(axis.exponent);
        double logK = 0.0;
        if (std::fabs(denom) > 1e-4)
        {
            p = std::clamp((nD * sumXY - sumX * sumY) / denom, 0.8, 3.5);
            logK = (sumY - p * sumX) / nD;
        }
        else
        {
            logK = (sumY - p * sumX) / nD;
        }
        const double kAbs = std::exp(std::clamp(logK, 0.0, 8.0));
        if (!std::isfinite(kAbs) || kAbs < 5.0 || kAbs > 2000.0)
            return;

        const float sign = (signSum >= 0.0) ? 1.0f : -1.0f;
        const float newK = sign * static_cast<float>(kAbs);
        const float newP = static_cast<float>(p);
        if (!axis.valid)
        {
            axis.gainDegPerSec = newK;
            axis.exponent = newP;
            axis.valid = true;
            axis.rampState = 1.0f;
        }
        else
        {
            axis.gainDegPerSec = axis.gainDegPerSec * 0.7f + newK * 0.3f;
            axis.exponent = axis.exponent * 0.7f + newP * 0.3f;
        }
    }

    AxisParams yaw_ {};
    AxisParams pitch_ {};
    std::array<FitSample, kFitBufSize> yawBuf_ {};
    size_t yawBufNext_ = 0u;
    size_t yawBufCount_ = 0u;
    std::array<FitSample, kFitBufSize> pitchBuf_ {};
    size_t pitchBufNext_ = 0u;
    size_t pitchBufCount_ = 0u;
};

} // namespace reflex2
