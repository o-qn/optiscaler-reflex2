#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>

namespace reflex2
{

struct DlssgPresentMatch
{
    bool matched = false;
    bool isGenerated = false;
    float phaseT = 1.0f;
    uint32_t subIndex = 0u;
    uint32_t multiplier = 1u; // numFramesToGenerate + 1
    uint32_t prevFrameId = 0u;
    uint32_t curFrameId = 0u;
    uint32_t swapChainBackBufferIndex = 0u;
    uint64_t backbufferHint = 0ull;
    uint32_t queueDepth = 0u; // queued evaluate packets (including current packet before pop)
    int64_t ageUs = 0;
};

// Bounded FIFO tracker matching slEvaluateFeature(kFeatureDLSS_G) calls to SwapChain Presents.
// Handles 1x..6x FG, variable queue depth (1-4+ evaluated frames ahead), dynamic mid-flight
// numFramesToGenerate changes (e.g. 2x -> 3x -> 4x -> 1x), duplicate tokens, and overflow/stale
// expiry. External synchronization is required if accessed from multiple threads.
class DlssgQueueTracker
{
  public:
    static constexpr size_t kCapacity = 16u;
    static constexpr uint32_t kMaxGeneratedFrames = 5u; // supports up to 6x FG

    void reset()
    {
        ring_.fill(Packet {});
        head_ = 0u;
        count_ = 0u;
        overflowDrops_ = 0ull;
        duplicateDrops_ = 0ull;
        staleDrops_ = 0ull;
    }

    // Enqueues one DLSS-G evaluate packet producing (numFramesToGenerate) generated frames
    // followed by 1 real frame. Returns false if rejected as a duplicate non-zero frameToken.
    bool onDlssgEvaluate(uint32_t frameToken, uint32_t prevFrameToken, uint32_t numFramesToGenerate, int64_t evalUs,
                         uint64_t backbufferHint = 0ull)
    {
        if (frameToken != 0u)
        {
            for (size_t i = 0u; i < count_; ++i)
            {
                const Packet& existing = ring_[(head_ + i) % kCapacity];
                if (existing.valid && existing.frameToken == frameToken)
                {
                    ++duplicateDrops_;
                    return false;
                }
            }
        }

        if (count_ == kCapacity)
        {
            head_ = (head_ + 1u) % kCapacity;
            --count_;
            ++overflowDrops_;
        }

        const size_t tail = (head_ + count_) % kCapacity;
        Packet pkt {};
        pkt.frameToken = frameToken;
        pkt.prevFrameToken = prevFrameToken;
        pkt.numFramesToGenerate = (std::min) (numFramesToGenerate, kMaxGeneratedFrames);
        pkt.nextSubIndex = 0u;
        pkt.evalUs = evalUs;
        pkt.backbufferHint = backbufferHint;
        pkt.valid = true;
        ring_[tail] = pkt;
        ++count_;
        return true;
    }

    // Drops queued packets older than maxAgeUs relative to nowUs. Returns count dropped.
    size_t clearStale(int64_t nowUs, int64_t maxAgeUs)
    {
        if (maxAgeUs < 0)
            return 0u;
        size_t dropped = 0u;
        while (count_ > 0u)
        {
            const Packet& front = ring_[head_];
            if (nowUs > front.evalUs && (nowUs - front.evalUs) > maxAgeUs)
            {
                ring_[head_] = Packet {};
                head_ = (head_ + 1u) % kCapacity;
                --count_;
                ++staleDrops_;
                ++dropped;
            }
            else
            {
                break;
            }
        }
        return dropped;
    }

    // Pops the next real or generated slot in deterministic FIFO order.
    // Returns false with empty out if no packet is queued.
    bool onPresent(uint32_t swapChainBackBufferIndex, int64_t presentUs, DlssgPresentMatch& out, int64_t maxAgeUs = 0)
    {
        out = DlssgPresentMatch {};
        if (maxAgeUs > 0)
            clearStale(presentUs, maxAgeUs);
        if (count_ == 0u)
            return false;

        Packet& front = ring_[head_];
        const uint32_t mult = front.numFramesToGenerate + 1u;
        const uint32_t sub = front.nextSubIndex;
        const bool isGen = (sub < front.numFramesToGenerate);

        out.matched = true;
        out.isGenerated = isGen;
        out.subIndex = sub;
        out.multiplier = mult;
        out.phaseT = isGen ? (static_cast<float>(sub + 1u) / static_cast<float>(mult)) : 1.0f;
        out.prevFrameId = front.prevFrameToken;
        out.curFrameId = front.frameToken;
        out.swapChainBackBufferIndex = swapChainBackBufferIndex;
        out.backbufferHint = front.backbufferHint;
        out.queueDepth = static_cast<uint32_t>(count_);
        out.ageUs = (presentUs >= front.evalUs) ? (presentUs - front.evalUs) : 0;

        ++front.nextSubIndex;
        if (front.nextSubIndex >= mult)
        {
            ring_[head_] = Packet {};
            head_ = (head_ + 1u) % kCapacity;
            --count_;
        }
        return true;
    }

    size_t queueDepth() const noexcept { return count_; }
    uint64_t overflowDrops() const noexcept { return overflowDrops_; }
    uint64_t duplicateDrops() const noexcept { return duplicateDrops_; }
    uint64_t staleDrops() const noexcept { return staleDrops_; }

    size_t pendingPresentCount() const noexcept
    {
        size_t total = 0u;
        for (size_t i = 0u; i < count_; ++i)
        {
            const Packet& pkt = ring_[(head_ + i) % kCapacity];
            const uint32_t mult = pkt.numFramesToGenerate + 1u;
            if (pkt.nextSubIndex < mult)
                total += static_cast<size_t>(mult - pkt.nextSubIndex);
        }
        return total;
    }

  private:
    struct Packet
    {
        uint32_t frameToken = 0u;
        uint32_t prevFrameToken = 0u;
        uint32_t numFramesToGenerate = 0u;
        uint32_t nextSubIndex = 0u;
        int64_t evalUs = 0;
        uint64_t backbufferHint = 0ull;
        bool valid = false;
    };

    std::array<Packet, kCapacity> ring_ {};
    size_t head_ = 0u;
    size_t count_ = 0u;
    uint64_t overflowDrops_ = 0ull;
    uint64_t duplicateDrops_ = 0ull;
    uint64_t staleDrops_ = 0ull;
};

} // namespace reflex2
