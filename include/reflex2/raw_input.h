#pragma once

#include "reflex2/types.h"

#include <array>
#include <atomic>
#include <cstdint>

namespace reflex2
{

// Lock-free single-producer / multi-snapshot ring buffer of timestamped raw mouse deltas.
class MouseDeltaRing
{
  public:
    static constexpr size_t kCapacity = 2048;

    void clear()
    {
        writeSeq_.store(0, std::memory_order_release);
        totalX_.store(0, std::memory_order_release);
        totalY_.store(0, std::memory_order_release);
        travelX_.store(0, std::memory_order_release);
        travelY_.store(0, std::memory_order_release);
        consumedSeq_.store(0, std::memory_order_release);
        consumedTotalX_.store(0, std::memory_order_release);
        consumedTotalY_.store(0, std::memory_order_release);
        consumedTravelX_.store(0, std::memory_order_release);
        consumedTravelY_.store(0, std::memory_order_release);
        consumedLeadX_.store(0, std::memory_order_release);
        consumedLeadY_.store(0, std::memory_order_release);
        for (auto& slot : slots_)
        {
            slot.seq.store(0, std::memory_order_relaxed);
            slot.sample = MouseSample {};
        }
    }

    uint64_t push(int32_t dx, int32_t dy, uint64_t timestampUs)
    {
        if (dx == 0 && dy == 0)
            return writeSeq_.load(std::memory_order_acquire);

        const int64_t newTotalX = totalX_.fetch_add(dx, std::memory_order_relaxed) + dx;
        const int64_t newTotalY = totalY_.fetch_add(dy, std::memory_order_relaxed) + dy;
        const uint64_t absDx = static_cast<uint64_t>(dx < 0 ? -static_cast<int64_t>(dx) : static_cast<int64_t>(dx));
        const uint64_t absDy = static_cast<uint64_t>(dy < 0 ? -static_cast<int64_t>(dy) : static_cast<int64_t>(dy));
        const uint64_t newTravelX = travelX_.fetch_add(absDx, std::memory_order_relaxed) + absDx;
        const uint64_t newTravelY = travelY_.fetch_add(absDy, std::memory_order_relaxed) + absDy;
        const uint64_t seq = writeSeq_.load(std::memory_order_relaxed) + 1;
        Slot& slot = slots_[seq % kCapacity];
        slot.seq.store(0, std::memory_order_release); // mark slot in-flight
        slot.sample = MouseSample { dx, dy, timestampUs, newTotalX, newTotalY, newTravelX, newTravelY };
        slot.seq.store(seq, std::memory_order_release);
        writeSeq_.store(seq, std::memory_order_release);
        return seq;
    }

    uint64_t currentSeq() const { return writeSeq_.load(std::memory_order_acquire); }

    void currentTotals(int64_t& outX, int64_t& outY) const
    {
        outX = totalX_.load(std::memory_order_acquire);
        outY = totalY_.load(std::memory_order_acquire);
    }

    void markConsumed(uint64_t seq, int64_t leadTotalX = 0, int64_t leadTotalY = 0)
    {
        consumedLeadX_.store(leadTotalX, std::memory_order_release);
        consumedLeadY_.store(leadTotalY, std::memory_order_release);
        if (seq == 0)
            return;

        uint64_t prev = consumedSeq_.load(std::memory_order_acquire);
        while (seq > prev && !consumedSeq_.compare_exchange_weak(prev, seq, std::memory_order_acq_rel))
        {
        }
        if (seq <= prev)
            return;

        const Slot& slot = slots_[seq % kCapacity];
        if (slot.seq.load(std::memory_order_acquire) == seq)
        {
            const MouseSample sample = slot.sample;
            std::atomic_thread_fence(std::memory_order_acquire);
            if (slot.seq.load(std::memory_order_acquire) == seq)
            {
                consumedTotalX_.store(sample.totalX, std::memory_order_release);
                consumedTotalY_.store(sample.totalY, std::memory_order_release);
                consumedTravelX_.store(sample.travelX, std::memory_order_release);
                consumedTravelY_.store(sample.travelY, std::memory_order_release);
                return;
            }
        }

        consumedTotalX_.store(totalX_.load(std::memory_order_acquire), std::memory_order_release);
        consumedTotalY_.store(totalY_.load(std::memory_order_acquire), std::memory_order_release);
        consumedTravelX_.store(travelX_.load(std::memory_order_acquire), std::memory_order_release);
        consumedTravelY_.store(travelY_.load(std::memory_order_acquire), std::memory_order_release);
    }

    void consumedLead(int64_t& outLeadX, int64_t& outLeadY) const
    {
        outLeadX = consumedLeadX_.load(std::memory_order_acquire);
        outLeadY = consumedLeadY_.load(std::memory_order_acquire);
    }

    void consumedTravelSnapshot(uint64_t& outSeq, int64_t& outX, int64_t& outY, uint64_t& outTravelX,
                                uint64_t& outTravelY) const
    {
        outSeq = consumedSeq_.load(std::memory_order_acquire);
        if (outSeq == 0)
        {
            outX = 0;
            outY = 0;
            outTravelX = 0;
            outTravelY = 0;
            return;
        }

        const Slot& slot = slots_[outSeq % kCapacity];
        if (slot.seq.load(std::memory_order_acquire) == outSeq)
        {
            const MouseSample sample = slot.sample;
            std::atomic_thread_fence(std::memory_order_acquire);
            if (slot.seq.load(std::memory_order_acquire) == outSeq)
            {
                outX = sample.totalX;
                outY = sample.totalY;
                outTravelX = sample.travelX;
                outTravelY = sample.travelY;
                return;
            }
        }

        outX = consumedTotalX_.load(std::memory_order_acquire);
        outY = consumedTotalY_.load(std::memory_order_acquire);
        outTravelX = consumedTravelX_.load(std::memory_order_acquire);
        outTravelY = consumedTravelY_.load(std::memory_order_acquire);
    }

    void currentTotalsAndTravel(int64_t& outX, int64_t& outY, uint64_t& outTravelX, uint64_t& outTravelY) const
    {
        outX = totalX_.load(std::memory_order_acquire);
        outY = totalY_.load(std::memory_order_acquire);
        outTravelX = travelX_.load(std::memory_order_acquire);
        outTravelY = travelY_.load(std::memory_order_acquire);
    }

    // Copies up to maxCount newest-first samples for Draw Ahead velocity/braking estimation.
    size_t latestSamples(MouseSample* outBuf, size_t maxCount) const
    {
        if (!outBuf || maxCount == 0u)
            return 0u;
        const uint64_t latestSeq = writeSeq_.load(std::memory_order_acquire);
        if (latestSeq == 0u)
            return 0u;
        const uint64_t avail = latestSeq < kCapacity ? latestSeq : kCapacity;
        const uint64_t firstSeq = latestSeq - avail + 1u;
        size_t written = 0u;
        for (uint64_t seq = latestSeq; seq >= firstSeq && written < maxCount; --seq)
        {
            const Slot& slot = slots_[seq % kCapacity];
            if (slot.seq.load(std::memory_order_acquire) != seq)
                continue;
            const MouseSample sample = slot.sample;
            std::atomic_thread_fence(std::memory_order_acquire);
            if (slot.seq.load(std::memory_order_acquire) != seq)
                continue;
            outBuf[written++] = sample;
            if (seq == firstSeq)
                break;
        }
        return written;
    }

    void consumedSnapshot(uint64_t& outSeq, int64_t& outX, int64_t& outY) const
    {
        outSeq = consumedSeq_.load(std::memory_order_acquire);
        if (outSeq == 0)
        {
            outX = 0;
            outY = 0;
            return;
        }

        const Slot& slot = slots_[outSeq % kCapacity];
        if (slot.seq.load(std::memory_order_acquire) == outSeq)
        {
            const MouseSample sample = slot.sample;
            std::atomic_thread_fence(std::memory_order_acquire);
            if (slot.seq.load(std::memory_order_acquire) == outSeq)
            {
                outX = sample.totalX;
                outY = sample.totalY;
                return;
            }
        }

        outX = consumedTotalX_.load(std::memory_order_acquire);
        outY = consumedTotalY_.load(std::memory_order_acquire);
    }

    // Returns cumulative mouse totals at or before targetUs, never rewinding before minSeq.
    // When minSeq == 0 and all retained samples are newer than targetUs, reconstructs the total
    // immediately before the oldest sample.
    bool totalsAndTravelAt(uint64_t targetUs, uint64_t minSeq, int64_t& outX, int64_t& outY, uint64_t& outTravelX,
                           uint64_t& outTravelY) const
    {
        outX = 0;
        outY = 0;
        outTravelX = 0;
        outTravelY = 0;
        const uint64_t latestSeq = writeSeq_.load(std::memory_order_acquire);
        if (latestSeq == 0)
            return true;

        const uint64_t count = latestSeq < kCapacity ? latestSeq : kCapacity;
        const uint64_t firstSeq = latestSeq - count + 1;
        const uint64_t stopSeq = (minSeq > firstSeq) ? minSeq : firstSeq;
        if (stopSeq > latestSeq)
        {
            if (minSeq > 0)
            {
                outX = consumedTotalX_.load(std::memory_order_acquire);
                outY = consumedTotalY_.load(std::memory_order_acquire);
                outTravelX = consumedTravelX_.load(std::memory_order_acquire);
                outTravelY = consumedTravelY_.load(std::memory_order_acquire);
                return true;
            }
            return false;
        }

        bool haveOldest = false;
        MouseSample oldest {};

        for (uint64_t seq = latestSeq; seq >= stopSeq; --seq)
        {
            const Slot& slot = slots_[seq % kCapacity];
            if (slot.seq.load(std::memory_order_acquire) != seq)
                continue;
            const MouseSample sample = slot.sample;
            std::atomic_thread_fence(std::memory_order_acquire);
            if (slot.seq.load(std::memory_order_acquire) != seq)
                continue;

            oldest = sample;
            haveOldest = true;
            if (sample.timestampUs <= targetUs)
            {
                outX = sample.totalX;
                outY = sample.totalY;
                outTravelX = sample.travelX;
                outTravelY = sample.travelY;
                return true;
            }
            if (seq == stopSeq)
                break;
        }

        if (minSeq > 0 && haveOldest)
        {
            outX = oldest.totalX;
            outY = oldest.totalY;
            outTravelX = oldest.travelX;
            outTravelY = oldest.travelY;
            return true;
        }
        if (haveOldest)
        {
            const uint64_t absDx = static_cast<uint64_t>(oldest.dx < 0 ? -static_cast<int64_t>(oldest.dx)
                                                                       : static_cast<int64_t>(oldest.dx));
            const uint64_t absDy = static_cast<uint64_t>(oldest.dy < 0 ? -static_cast<int64_t>(oldest.dy)
                                                                       : static_cast<int64_t>(oldest.dy));
            outX = oldest.totalX - oldest.dx;
            outY = oldest.totalY - oldest.dy;
            outTravelX = (oldest.travelX >= absDx) ? (oldest.travelX - absDx) : 0u;
            outTravelY = (oldest.travelY >= absDy) ? (oldest.travelY - absDy) : 0u;
            return true;
        }
        if (minSeq > 0)
        {
            outX = consumedTotalX_.load(std::memory_order_acquire);
            outY = consumedTotalY_.load(std::memory_order_acquire);
            outTravelX = consumedTravelX_.load(std::memory_order_acquire);
            outTravelY = consumedTravelY_.load(std::memory_order_acquire);
            return true;
        }
        return false;
    }

    bool totalsAt(uint64_t targetUs, uint64_t minSeq, int64_t& outX, int64_t& outY) const
    {
        uint64_t tx = 0;
        uint64_t ty = 0;
        return totalsAndTravelAt(targetUs, minSeq, outX, outY, tx, ty);
    }

    bool totalsAt(uint64_t targetUs, int64_t& outX, int64_t& outY) const { return totalsAt(targetUs, 0, outX, outY); }

    void sumSince(uint64_t sinceUs, int32_t& outDx, int32_t& outDy) const
    {
        sumRange(sinceUs, UINT64_MAX, outDx, outDy);
    }

    void sumRange(uint64_t fromUsExclusive, uint64_t toUsInclusive, int32_t& outDx, int32_t& outDy) const
    {
        outDx = 0;
        outDy = 0;
        const uint64_t latestSeq = writeSeq_.load(std::memory_order_acquire);
        if (latestSeq == 0)
            return;

        const uint64_t count = latestSeq < kCapacity ? latestSeq : kCapacity;
        const uint64_t firstSeq = latestSeq - count + 1;

        int64_t sumX = 0;
        int64_t sumY = 0;
        for (uint64_t seq = latestSeq; seq >= firstSeq; --seq)
        {
            const Slot& slot = slots_[seq % kCapacity];
            const uint64_t s1 = slot.seq.load(std::memory_order_acquire);
            if (s1 != seq)
                continue;
            const MouseSample sample = slot.sample;
            std::atomic_thread_fence(std::memory_order_acquire);
            if (slot.seq.load(std::memory_order_acquire) != seq)
                continue;

            if (sample.timestampUs <= fromUsExclusive)
                break;
            if (sample.timestampUs <= toUsInclusive)
            {
                sumX += sample.dx;
                sumY += sample.dy;
            }
            if (seq == firstSeq)
                break;
        }
        outDx = static_cast<int32_t>(sumX);
        outDy = static_cast<int32_t>(sumY);
    }

    uint64_t latestTimestampUs() const
    {
        const uint64_t latestSeq = writeSeq_.load(std::memory_order_acquire);
        if (latestSeq == 0)
            return 0;
        const Slot& slot = slots_[latestSeq % kCapacity];
        if (slot.seq.load(std::memory_order_acquire) != latestSeq)
            return 0;
        return slot.sample.timestampUs;
    }

  private:
    struct Slot
    {
        std::atomic<uint64_t> seq { 0 };
        MouseSample sample {};
    };

    std::atomic<uint64_t> writeSeq_ { 0 };
    std::atomic<int64_t> totalX_ { 0 };
    std::atomic<int64_t> totalY_ { 0 };
    std::atomic<uint64_t> travelX_ { 0 };
    std::atomic<uint64_t> travelY_ { 0 };
    std::atomic<uint64_t> consumedSeq_ { 0 };
    std::atomic<int64_t> consumedTotalX_ { 0 };
    std::atomic<int64_t> consumedTotalY_ { 0 };
    std::atomic<uint64_t> consumedTravelX_ { 0 };
    std::atomic<uint64_t> consumedTravelY_ { 0 };
    std::atomic<int64_t> consumedLeadX_ { 0 };
    std::atomic<int64_t> consumedLeadY_ { 0 };
    std::array<Slot, kCapacity> slots_ {};
};

// Lightweight Win32 Raw Input reader (RIDEV_INPUTSINK on a message-only window).
// On non-Windows platforms, start() cleanly returns false and ring() remains usable in tests.
class RawMouseInput
{
  public:
    RawMouseInput() = default;
    ~RawMouseInput();

    RawMouseInput(const RawMouseInput&) = delete;
    RawMouseInput& operator=(const RawMouseInput&) = delete;

    bool start();
    void stop();
    bool isRunning() const { return running_.load(std::memory_order_acquire); }

    static uint64_t nowUs();
    MouseDeltaRing& ring() { return ring_; }
    const MouseDeltaRing& ring() const { return ring_; }

  private:
    MouseDeltaRing ring_;
    std::atomic<bool> running_ { false };
    std::atomic<bool> stopRequested_ { false };
    void* threadHandle_ = nullptr;
    unsigned long threadId_ = 0;
};

} // namespace reflex2
