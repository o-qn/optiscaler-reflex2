#include "reflex2/raw_input.h"

#include <atomic>
#include <cstdio>
#include <thread>

using namespace reflex2;

namespace
{

bool testSumSinceAndRange()
{
    MouseDeltaRing ring;
    ring.push(5, -2, 1000);
    ring.push(10, 4, 2000);
    ring.push(-3, 6, 3000);
    ring.push(8, -1, 4000);

    int32_t dx = 0;
    int32_t dy = 0;
    ring.sumSince(1500, dx, dy);
    if (dx != 15 || dy != 9)
    {
        std::fprintf(stderr, "sumSince(1500) failed: got (%d, %d) expected (15, 9)\n", dx, dy);
        return false;
    }

    ring.sumRange(1000, 3000, dx, dy);
    if (dx != 7 || dy != 10)
    {
        std::fprintf(stderr, "sumRange(1000, 3000) failed: got (%d, %d) expected (7, 10)\n", dx, dy);
        return false;
    }

    if (ring.latestTimestampUs() != 4000)
    {
        std::fprintf(stderr, "latestTimestampUs mismatch\n");
        return false;
    }

    int64_t tx = 0;
    int64_t ty = 0;
    ring.currentTotals(tx, ty);
    if (tx != 20 || ty != 7)
    {
        std::fprintf(stderr, "currentTotals failed: got (%lld, %lld) expected (20, 7)\n", static_cast<long long>(tx),
                     static_cast<long long>(ty));
        return false;
    }

    if (!ring.totalsAt(2500, tx, ty) || tx != 15 || ty != 2)
    {
        std::fprintf(stderr, "totalsAt(2500) failed: got (%lld, %lld) expected (15, 2)\n", static_cast<long long>(tx),
                     static_cast<long long>(ty));
        return false;
    }

    if (!ring.totalsAt(500, tx, ty) || tx != 0 || ty != 0)
    {
        std::fprintf(stderr, "totalsAt(500) failed: got (%lld, %lld) expected (0, 0)\n", static_cast<long long>(tx),
                     static_cast<long long>(ty));
        return false;
    }
    return true;
}

bool testWrapAround()
{
    MouseDeltaRing ring;
    constexpr int kTotal = static_cast<int>(MouseDeltaRing::kCapacity) + 44;
    for (int i = 1; i <= kTotal; ++i)
        ring.push(1, -1, static_cast<uint64_t>(i * 100));

    // Only the latest kCapacity samples remain in the ring.
    int32_t dx = 0;
    int32_t dy = 0;
    ring.sumSince(4400, dx, dy);
    if (dx != static_cast<int32_t>(MouseDeltaRing::kCapacity) || dy != -static_cast<int32_t>(MouseDeltaRing::kCapacity))
    {
        std::fprintf(stderr, "wrap-around sumSince failed: got (%d, %d) expected (%zu, -%zu)\n", dx, dy,
                     MouseDeltaRing::kCapacity, MouseDeltaRing::kCapacity);
        return false;
    }

    ring.sumSince(static_cast<uint64_t>((kTotal - 10) * 100), dx, dy);
    if (dx != 10 || dy != -10)
    {
        std::fprintf(stderr, "recent window sumSince failed: got (%d, %d) expected (10, -10)\n", dx, dy);
        return false;
    }

    ring.clear();
    ring.sumSince(0, dx, dy);
    if (dx != 0 || dy != 0)
    {
        std::fprintf(stderr, "clear failed\n");
        return false;
    }
    return true;
}

bool testConsumedSequenceAndFloor()
{
    MouseDeltaRing ring;
    const uint64_t s1 = ring.push(5, -2, 1000);
    const uint64_t s2 = ring.push(10, 4, 2000);
    const uint64_t s0 = ring.push(0, 0, 2500);
    const uint64_t s3 = ring.push(-3, 6, 3000);

    if (s1 != 1 || s2 != 2 || s0 != 2 || s3 != 3 || ring.currentSeq() != 3)
    {
        std::fprintf(stderr, "push sequence mismatch: s1=%llu s2=%llu s0=%llu s3=%llu\n",
                     static_cast<unsigned long long>(s1), static_cast<unsigned long long>(s2),
                     static_cast<unsigned long long>(s0), static_cast<unsigned long long>(s3));
        return false;
    }

    uint64_t cSeq = 99;
    int64_t cx = 99;
    int64_t cy = 99;
    ring.consumedSnapshot(cSeq, cx, cy);
    if (cSeq != 0 || cx != 0 || cy != 0)
    {
        std::fprintf(stderr, "initial consumedSnapshot should be zero\n");
        return false;
    }

    ring.markConsumed(s2);
    ring.markConsumed(s1); // non-monotonic call must be ignored
    ring.consumedSnapshot(cSeq, cx, cy);
    if (cSeq != s2 || cx != 15 || cy != 2)
    {
        std::fprintf(stderr, "consumedSnapshot mismatch: seq=%llu (%lld, %lld) expected 2 (15, 2)\n",
                     static_cast<unsigned long long>(cSeq), static_cast<long long>(cx), static_cast<long long>(cy));
        return false;
    }

    // targetUs=500 is older than all samples, but minSeq=s2 must clamp AT s2 (15, 2), never earlier.
    int64_t tx = 0;
    int64_t ty = 0;
    if (!ring.totalsAt(500, s2, tx, ty) || tx != 15 || ty != 2)
    {
        std::fprintf(stderr, "floored totalsAt(500, s2) failed: got (%lld, %lld) expected (15, 2)\n",
                     static_cast<long long>(tx), static_cast<long long>(ty));
        return false;
    }

    // targetUs=3000 with minSeq=s2 should return s3 (12, 8).
    if (!ring.totalsAt(3000, s2, tx, ty) || tx != 12 || ty != 8)
    {
        std::fprintf(stderr, "floored totalsAt(3000, s2) failed: got (%lld, %lld) expected (12, 8)\n",
                     static_cast<long long>(tx), static_cast<long long>(ty));
        return false;
    }
    return true;
}

bool testTravelLeadAndLatestSamples()
{
    MouseDeltaRing ring;
    const uint64_t s1 = ring.push(10, -4, 1000);
    const uint64_t s2 = ring.push(-6, 4, 2000);
    ring.markConsumed(s2, 5, -2);

    int64_t lx = 0;
    int64_t ly = 0;
    ring.consumedLead(lx, ly);
    if (lx != 5 || ly != -2)
    {
        std::fprintf(stderr, "consumedLead mismatch: got (%lld, %lld)\n", static_cast<long long>(lx),
                     static_cast<long long>(ly));
        return false;
    }

    uint64_t cSeq = 0;
    int64_t cx = 0;
    int64_t cy = 0;
    uint64_t tx = 0;
    uint64_t ty = 0;
    ring.consumedTravelSnapshot(cSeq, cx, cy, tx, ty);
    if (cSeq != s2 || cx != 4 || cy != 0 || tx != 16 || ty != 8)
    {
        std::fprintf(stderr, "consumedTravelSnapshot mismatch: seq=%llu tot=(%lld,%lld) trv=(%llu,%llu)\n",
                     static_cast<unsigned long long>(cSeq), static_cast<long long>(cx), static_cast<long long>(cy),
                     static_cast<unsigned long long>(tx), static_cast<unsigned long long>(ty));
        return false;
    }

    MouseSample latest[4] {};
    const size_t got = ring.latestSamples(latest, 4);
    if (got != 2 || latest[0].dx != -6 || latest[1].dx != 10 || latest[0].travelX != 16)
    {
        std::fprintf(stderr, "latestSamples mismatch: got=%zu\n", got);
        return false;
    }
    (void) s1;
    return true;
}

bool testTicksToUsNoOverflow()
{
    if (RawMouseInput::ticksToUs(0, 10000000LL) != 0u || RawMouseInput::ticksToUs(-50, 10000000LL) != 0u ||
        RawMouseInput::ticksToUs(100, 0) != 0u || RawMouseInput::ticksToUs(100, -10) != 0u)
    {
        std::fprintf(stderr, "ticksToUs should return 0 for non-positive inputs\n");
        return false;
    }

    if (RawMouseInput::ticksToUs(25, 10000000LL) != 2u || RawMouseInput::ticksToUs(10000005LL, 10000000LL) != 1000000u)
    {
        std::fprintf(stderr, "ticksToUs small interval conversion failed\n");
        return false;
    }

    // 30 days at 10 MHz overflows naive (ticks * 1'000'000LL) signed 64-bit multiplication.
    constexpr int64_t kFreq10MHz = 10000000LL;
    constexpr int64_t kDays30 = 86400LL * 30LL;
    const uint64_t got30d = RawMouseInput::ticksToUs(kFreq10MHz * kDays30 + 35, kFreq10MHz);
    const uint64_t exp30d = static_cast<uint64_t>(kDays30) * 1000000ull + 3u;
    if (got30d != exp30d)
    {
        std::fprintf(stderr, "ticksToUs 30d@10MHz failed: got=%llu expected=%llu\n",
                     static_cast<unsigned long long>(got30d), static_cast<unsigned long long>(exp30d));
        return false;
    }

    // 100 days at 1 GHz + fractional microsecond remainder.
    constexpr int64_t kFreq1GHz = 1000000000LL;
    constexpr int64_t kDays100 = 86400LL * 100LL;
    const uint64_t got100d = RawMouseInput::ticksToUs(kFreq1GHz * kDays100 + 7500LL, kFreq1GHz);
    const uint64_t exp100d = static_cast<uint64_t>(kDays100) * 1000000ull + 7u;
    if (got100d != exp100d)
    {
        std::fprintf(stderr, "ticksToUs 100d@1GHz failed: got=%llu expected=%llu\n",
                     static_cast<unsigned long long>(got100d), static_cast<unsigned long long>(exp100d));
        return false;
    }
    return true;
}

bool testConsumedLeadMonotonicityAndEviction()
{
    MouseDeltaRing ring;
    const uint64_t s1 = ring.push(3, -1, 1000);
    const uint64_t s2 = ring.push(7, -5, 2000);
    ring.markConsumed(s2, 12, -8);

    // Out-of-order older sequence must not clobber consumedLead.
    ring.markConsumed(s1, 99, 99);
    int64_t lx = 0;
    int64_t ly = 0;
    ring.consumedLead(lx, ly);
    if (lx != 12 || ly != -8)
    {
        std::fprintf(stderr, "stale markConsumed overwrote consumedLead: got (%lld, %lld)\n",
                     static_cast<long long>(lx), static_cast<long long>(ly));
        return false;
    }

    // Same-sequence call (Draw Ahead settle) must update consumedLead while keeping consumedSnapshot.
    ring.markConsumed(s2, 0, 0);
    ring.consumedLead(lx, ly);
    uint64_t cSeq = 0;
    int64_t cx = 0;
    int64_t cy = 0;
    uint64_t ctx = 0;
    uint64_t cty = 0;
    ring.consumedTravelSnapshot(cSeq, cx, cy, ctx, cty);
    if (lx != 0 || ly != 0 || cSeq != s2 || cx != 10 || cy != -6 || ctx != 10 || cty != 6)
    {
        std::fprintf(stderr,
                     "same-seq markConsumed settle failed: lead=(%lld,%lld) seq=%llu tot=(%lld,%lld) trv=(%llu,%llu)\n",
                     static_cast<long long>(lx), static_cast<long long>(ly), static_cast<unsigned long long>(cSeq),
                     static_cast<long long>(cx), static_cast<long long>(cy), static_cast<unsigned long long>(ctx),
                     static_cast<unsigned long long>(cty));
        return false;
    }

    // Evict s2 from the ring and confirm consumedTravelSnapshot returns its saved fallback values.
    constexpr size_t kExtra = MouseDeltaRing::kCapacity + 64u;
    for (size_t i = 0; i < kExtra; ++i)
        ring.push(1, 1, 3000ull + static_cast<uint64_t>(i) * 100ull);

    ring.consumedTravelSnapshot(cSeq, cx, cy, ctx, cty);
    if (cSeq != s2 || cx != 10 || cy != -6 || ctx != 10 || cty != 6)
    {
        std::fprintf(stderr, "evicted consumedTravelSnapshot failed: seq=%llu tot=(%lld,%lld) trv=(%llu,%llu)\n",
                     static_cast<unsigned long long>(cSeq), static_cast<long long>(cx), static_cast<long long>(cy),
                     static_cast<unsigned long long>(ctx), static_cast<unsigned long long>(cty));
        return false;
    }
    return true;
}

bool testEvictedMarkConsumedDoesNotCacheFutureTotals()
{
    // Case 1: valid fallback exists for s1, then s2 is evicted before markConsumed(s2).
    {
        MouseDeltaRing ring;
        const uint64_t s1 = ring.push(5, -2, 1000);
        const uint64_t s2 = ring.push(9, 4, 2000);
        ring.markConsumed(s1, 3, -1);

        constexpr size_t kExtra = MouseDeltaRing::kCapacity + 128u;
        for (size_t i = 0; i < kExtra; ++i)
            ring.push(1, -2, 3000ull + static_cast<uint64_t>(i) * 100ull);

        ring.markConsumed(s2, 7, -3);

        uint64_t cSeq = 0;
        int64_t cx = 0;
        int64_t cy = 0;
        uint64_t ctx = 0;
        uint64_t cty = 0;
        ring.consumedTravelSnapshot(cSeq, cx, cy, ctx, cty);
        if (cSeq != s1 || cx != 5 || cy != -2 || ctx != 5 || cty != 2)
        {
            std::fprintf(stderr,
                         "evicted markConsumed cached future totals: seq=%llu tot=(%lld,%lld) trv=(%llu,%llu)\n",
                         static_cast<unsigned long long>(cSeq), static_cast<long long>(cx), static_cast<long long>(cy),
                         static_cast<unsigned long long>(ctx), static_cast<unsigned long long>(cty));
            return false;
        }
    }

    // Case 2: no prior fallback exists; markConsumed on an evicted seq must stay zeroed.
    {
        MouseDeltaRing ring;
        const uint64_t s1 = ring.push(4, -8, 1000);
        constexpr size_t kExtra = MouseDeltaRing::kCapacity + 64u;
        for (size_t i = 0; i < kExtra; ++i)
            ring.push(1, -2, 2000ull + static_cast<uint64_t>(i) * 100ull);

        ring.markConsumed(s1, 2, -2);
        uint64_t cSeq = 99;
        int64_t cx = 99;
        int64_t cy = 99;
        uint64_t ctx = 99;
        uint64_t cty = 99;
        ring.consumedTravelSnapshot(cSeq, cx, cy, ctx, cty);
        if (cSeq != 0 || cx != 0 || cy != 0 || ctx != 0 || cty != 0)
        {
            std::fprintf(stderr, "evicted first markConsumed leaked totals: seq=%llu tot=(%lld,%lld)\n",
                         static_cast<unsigned long long>(cSeq), static_cast<long long>(cx), static_cast<long long>(cy));
            return false;
        }
    }
    return true;
}

bool testConcurrentMarkConsumedAndReaders()
{
    MouseDeltaRing ring;
    std::atomic<bool> done { false };
    std::atomic<bool> failed { false };
    constexpr uint64_t kTotalPushes = 30000ull;

    std::thread producer(
        [&]()
        {
            for (uint64_t i = 1ull; i <= kTotalPushes; ++i)
                ring.push(1, -2, i * 100ull);
            done.store(true, std::memory_order_release);
        });

    auto consumerWork = [&](uint64_t stride)
    {
        while (!done.load(std::memory_order_acquire))
        {
            const uint64_t cur = ring.currentSeq();
            if (cur == 0)
                continue;
            const uint64_t target = (cur > stride) ? (cur - stride) : cur;
            const int64_t lead = static_cast<int64_t>(target & 15ull);
            ring.markConsumed(target, lead, -lead);
            if (target > 50u)
                ring.markConsumed(target - 50u, 999, 999);
        }
    };

    auto readerWork = [&]()
    {
        uint64_t prevSeq = 0;
        while (!done.load(std::memory_order_acquire))
        {
            uint64_t cSeq = 0;
            int64_t cx = 0;
            int64_t cy = 0;
            uint64_t ctx = 0;
            uint64_t cty = 0;
            ring.consumedTravelSnapshot(cSeq, cx, cy, ctx, cty);
            if (cSeq < prevSeq || cy != -2 * cx || cx < 0 || ctx != static_cast<uint64_t>(cx) || cty != 2u * ctx)
                failed.store(true, std::memory_order_release);
            if (cSeq > prevSeq)
                prevSeq = cSeq;

            int64_t lx = 0;
            int64_t ly = 0;
            ring.consumedLead(lx, ly);
            if (ly != -lx)
                failed.store(true, std::memory_order_release);
        }
    };

    std::thread consumer1(consumerWork, 0u);
    std::thread consumer2(consumerWork, 4096u);
    std::thread reader1(readerWork);
    std::thread reader2(readerWork);
    producer.join();
    consumer1.join();
    consumer2.join();
    reader1.join();
    reader2.join();

    if (failed.load(std::memory_order_acquire))
    {
        std::fprintf(stderr, "concurrent markConsumed/reader invariant failed\n");
        return false;
    }
    return true;
}

bool testConcurrentProducerReaders()
{
    MouseDeltaRing ring;
    std::atomic<bool> done { false };
    std::atomic<bool> failed { false };
    constexpr uint64_t kTotalPushes = 40000ull;

    std::thread producer(
        [&]()
        {
            for (uint64_t i = 1ull; i <= kTotalPushes; ++i)
            {
                const uint64_t seq = ring.push(1, -2, i * 100ull);
                if ((i & 15ull) == 0ull)
                {
                    const int64_t lead = static_cast<int64_t>(i & 7ull);
                    ring.markConsumed(seq, lead, -lead);
                }
            }
            done.store(true, std::memory_order_release);
        });

    auto readerWork = [&]()
    {
        uint64_t prevTs = 0u;
        MouseSample buf[16] {};
        while (!done.load(std::memory_order_acquire))
        {
            int64_t x = 0;
            int64_t y = 0;
            uint64_t tx = 0;
            uint64_t ty = 0;
            ring.currentTotals(x, y);
            if (y != -2 * x)
                failed.store(true, std::memory_order_release);

            ring.currentTotalsAndTravel(x, y, tx, ty);
            if (y != -2 * x || x < 0 || tx != static_cast<uint64_t>(x) || ty != 2u * tx)
                failed.store(true, std::memory_order_release);

            const uint64_t ts = ring.latestTimestampUs();
            if (ts != 0u && (ts < prevTs || (ts % 100ull) != 0ull))
                failed.store(true, std::memory_order_release);
            if (ts > prevTs)
                prevTs = ts;

            uint64_t cSeq = 0;
            int64_t cx = 0;
            int64_t cy = 0;
            uint64_t ctx = 0;
            uint64_t cty = 0;
            ring.consumedTravelSnapshot(cSeq, cx, cy, ctx, cty);
            if (cy != -2 * cx || cx < 0 || ctx != static_cast<uint64_t>(cx) || cty != 2u * ctx)
                failed.store(true, std::memory_order_release);

            const size_t got = ring.latestSamples(buf, 16u);
            for (size_t i = 0; i < got; ++i)
            {
                if (buf[i].totalY != -2 * buf[i].totalX)
                    failed.store(true, std::memory_order_release);
                if (i > 0 && buf[i].timestampUs >= buf[i - 1].timestampUs)
                    failed.store(true, std::memory_order_release);
            }

            if (ts > 500ull && ring.totalsAndTravelAt(ts - 500ull, 0u, cx, cy, ctx, cty))
            {
                if (cy != -2 * cx || cx < 0 || ctx != static_cast<uint64_t>(cx) || cty != 2u * ctx)
                    failed.store(true, std::memory_order_release);
            }

            int32_t sdx = 0;
            int32_t sdy = 0;
            ring.sumRange(ts > 1000ull ? ts - 1000ull : 0ull, ts, sdx, sdy);
            if (sdy != -2 * sdx)
                failed.store(true, std::memory_order_release);
        }
    };

    std::thread reader1(readerWork);
    std::thread reader2(readerWork);
    producer.join();
    reader1.join();
    reader2.join();

    if (failed.load(std::memory_order_acquire))
    {
        std::fprintf(stderr, "concurrent producer/reader invariant failed\n");
        return false;
    }

    int64_t x = 0;
    int64_t y = 0;
    uint64_t tx = 0;
    uint64_t ty = 0;
    ring.currentTotalsAndTravel(x, y, tx, ty);
    if (x != static_cast<int64_t>(kTotalPushes) || y != -2 * static_cast<int64_t>(kTotalPushes) || tx != kTotalPushes ||
        ty != 2ull * kTotalPushes)
    {
        std::fprintf(stderr, "concurrent final totals mismatch: (%lld,%lld) trv=(%llu,%llu)\n",
                     static_cast<long long>(x), static_cast<long long>(y), static_cast<unsigned long long>(tx),
                     static_cast<unsigned long long>(ty));
        return false;
    }
    return true;
}

bool testConsumedTravelAndLeadSnapshot()
{
    MouseDeltaRing ring;
    uint64_t seq = 99;
    int64_t totX = 99;
    int64_t totY = 99;
    uint64_t trvX = 99;
    uint64_t trvY = 99;
    int64_t leadX = 99;
    int64_t leadY = 99;

    // Initial state must be zeroed across all 7 outputs.
    ring.consumedTravelAndLeadSnapshot(seq, totX, totY, trvX, trvY, leadX, leadY);
    if (seq != 0 || totX != 0 || totY != 0 || trvX != 0 || trvY != 0 || leadX != 0 || leadY != 0)
    {
        std::fprintf(stderr, "initial consumedTravelAndLeadSnapshot should be zero\n");
        return false;
    }

    // markConsumed(0, lead) updates lead while totals/travel stay 0.
    ring.markConsumed(0, 11, -7);
    ring.consumedTravelAndLeadSnapshot(seq, totX, totY, trvX, trvY, leadX, leadY);
    if (seq != 0 || totX != 0 || totY != 0 || trvX != 0 || trvY != 0 || leadX != 11 || leadY != -7)
    {
        std::fprintf(stderr, "seq=0 lead update mismatch in consumedTravelAndLeadSnapshot\n");
        return false;
    }

    const uint64_t s1 = ring.push(10, -4, 1000);
    const uint64_t s2 = ring.push(-6, 4, 2000);
    ring.markConsumed(s2, 5, -2);
    ring.consumedTravelAndLeadSnapshot(seq, totX, totY, trvX, trvY, leadX, leadY);
    if (seq != s2 || totX != 4 || totY != 0 || trvX != 16 || trvY != 8 || leadX != 5 || leadY != -2)
    {
        std::fprintf(stderr, "consumedTravelAndLeadSnapshot active mismatch\n");
        return false;
    }

    // Same-sequence Draw Ahead settle updates lead atomically while keeping totals/travel.
    ring.markConsumed(s2, 0, 0);
    ring.consumedTravelAndLeadSnapshot(seq, totX, totY, trvX, trvY, leadX, leadY);
    if (seq != s2 || totX != 4 || totY != 0 || trvX != 16 || trvY != 8 || leadX != 0 || leadY != 0)
    {
        std::fprintf(stderr, "consumedTravelAndLeadSnapshot settle mismatch\n");
        return false;
    }

    // Evict s2 from the ring and verify fallback totals + travel + lead remain consistent.
    ring.markConsumed(s2, -13, 9);
    constexpr size_t kExtra = MouseDeltaRing::kCapacity + 64u;
    for (size_t i = 0; i < kExtra; ++i)
        ring.push(1, 1, 3000ull + static_cast<uint64_t>(i) * 100ull);

    ring.consumedTravelAndLeadSnapshot(seq, totX, totY, trvX, trvY, leadX, leadY);
    if (seq != s2 || totX != 4 || totY != 0 || trvX != 16 || trvY != 8 || leadX != -13 || leadY != 9)
    {
        std::fprintf(stderr, "consumedTravelAndLeadSnapshot evicted fallback mismatch\n");
        return false;
    }
    (void) s1;
    return true;
}

bool testConcurrentTravelAndLeadAtomicity()
{
    MouseDeltaRing ring;
    std::atomic<bool> done { false };
    std::atomic<bool> failed { false };
    constexpr uint64_t kTotalPushes = 40000ull;
    constexpr int64_t kInvariantBase = 1000000LL;

    // Writer advances physical totalX by +1 / totalY by -2 and shifts leadX / leadY
    // inversely so totalX + leadX == kInvariantBase and totalY + leadY == -kInvariantBase
    // holds at EVERY committed state. Any torn read between totalX and leadX breaks this!
    std::thread writer(
        [&]()
        {
            for (uint64_t i = 1ull; i <= kTotalPushes; ++i)
            {
                const uint64_t seq = ring.push(1, -2, i * 100ull);
                const int64_t totalX = static_cast<int64_t>(seq);
                const int64_t totalY = -2LL * totalX;
                ring.markConsumed(seq, kInvariantBase - totalX, -kInvariantBase - totalY);
            }
            done.store(true, std::memory_order_release);
        });

    auto readerWork = [&]()
    {
        uint64_t prevSeq = 0;
        while (!done.load(std::memory_order_acquire))
        {
            uint64_t seq = 0;
            int64_t totX = 0;
            int64_t totY = 0;
            uint64_t trvX = 0;
            uint64_t trvY = 0;
            int64_t leadX = 0;
            int64_t leadY = 0;
            ring.consumedTravelAndLeadSnapshot(seq, totX, totY, trvX, trvY, leadX, leadY);

            if (seq < prevSeq)
                failed.store(true, std::memory_order_release);
            if (seq == 0)
            {
                if (totX != 0 || totY != 0 || trvX != 0 || trvY != 0 || leadX != 0 || leadY != 0)
                    failed.store(true, std::memory_order_release);
            }
            else
            {
                if (totX != static_cast<int64_t>(seq) || totY != -2LL * totX || trvX != seq || trvY != 2ull * seq ||
                    (totX + leadX) != kInvariantBase || (totY + leadY) != -kInvariantBase)
                {
                    failed.store(true, std::memory_order_release);
                }
            }
            prevSeq = seq;
        }
    };

    std::thread reader1(readerWork);
    std::thread reader2(readerWork);
    std::thread reader3(readerWork);
    writer.join();
    reader1.join();
    reader2.join();
    reader3.join();

    if (failed.load(std::memory_order_acquire))
    {
        std::fprintf(stderr, "concurrent consumedTravelAndLeadSnapshot tore total/lead state\n");
        return false;
    }

    uint64_t finalSeq = 0;
    int64_t finalX = 0;
    int64_t finalY = 0;
    uint64_t finalTx = 0;
    uint64_t finalTy = 0;
    int64_t finalLeadX = 0;
    int64_t finalLeadY = 0;
    ring.consumedTravelAndLeadSnapshot(finalSeq, finalX, finalY, finalTx, finalTy, finalLeadX, finalLeadY);
    if (finalSeq != kTotalPushes || finalX != static_cast<int64_t>(kTotalPushes) ||
        (finalX + finalLeadX) != kInvariantBase || (finalY + finalLeadY) != -kInvariantBase)
    {
        std::fprintf(stderr, "final consumedTravelAndLeadSnapshot mismatch\n");
        return false;
    }
    return true;
}

bool testRawMouseInputLifecycle()
{
    RawMouseInput input;
    const bool started = input.start();
    if (input.isRunning() != started)
    {
        std::fprintf(stderr, "RawMouseInput::isRunning mismatch after start()\n");
        return false;
    }
#ifndef _WIN32
    if (started)
    {
        std::fprintf(stderr, "RawMouseInput::start() should return false on non-Windows\n");
        return false;
    }
#endif
    input.stop();
    if (input.isRunning())
    {
        std::fprintf(stderr, "RawMouseInput::isRunning should be false after stop()\n");
        return false;
    }
    return true;
}

bool testRingCapacityAndEvictedMinSeqTotalsAt()
{
    static_assert(MouseDeltaRing::kCapacity >= 8192, "MouseDeltaRing must retain >= 1s at 8 kHz polling");

    // Case 1: minSeq was evicted AND matches consumed fallback -> returns exact consumed fallback & true.
    {
        MouseDeltaRing ring;
        const uint64_t s1 = ring.push(10, -5, 1000);
        const uint64_t s2 = ring.push(4, -2, 2000);
        ring.markConsumed(s2, 0, 0);

        constexpr size_t kExtra = MouseDeltaRing::kCapacity + 32u;
        for (size_t i = 0; i < kExtra; ++i)
            ring.push(1, -1, 3000ull + static_cast<uint64_t>(i) * 125ull);

        int64_t x = 0;
        int64_t y = 0;
        uint64_t tx = 0;
        uint64_t ty = 0;
        if (!ring.totalsAndTravelAt(1500ull, s2, x, y, tx, ty) || x != 14 || y != -7 || tx != 14 || ty != 7)
        {
            std::fprintf(stderr, "evicted minSeq matching consumed fallback failed: (%lld,%lld) trv=(%llu,%llu)\n",
                         static_cast<long long>(x), static_cast<long long>(y), static_cast<unsigned long long>(tx),
                         static_cast<unsigned long long>(ty));
            return false;
        }

        // Case 2: evicted minSeq (s1) != consumed fallbackSeq (s2) -> returns safe consumed fallback & false
        // (must NOT jump forward to firstSeq's much newer totals!).
        const bool exactOk = ring.totalsAndTravelAt(1500ull, s1, x, y, tx, ty);
        if (exactOk || x != 14 || y != -7)
        {
            std::fprintf(stderr, "evicted non-matching minSeq failed: ok=%d (%lld,%lld)\n", exactOk ? 1 : 0,
                         static_cast<long long>(x), static_cast<long long>(y));
            return false;
        }
    }

    // Case 3: evicted minSeq with NO consumed fallback at all -> returns false and pre-firstSeq total (not firstSeq).
    {
        MouseDeltaRing ring;
        const uint64_t s1 = ring.push(7, -3, 1000);
        constexpr size_t kExtra = MouseDeltaRing::kCapacity + 16u;
        for (size_t i = 0; i < kExtra; ++i)
            ring.push(2, 0, 2000ull + static_cast<uint64_t>(i) * 125ull);

        int64_t x = 0;
        int64_t y = 0;
        uint64_t tx = 0;
        uint64_t ty = 0;
        const bool exactOk = ring.totalsAndTravelAt(1000ull, s1, x, y, tx, ty);
        // firstSeq is 18 (totalX before firstSeq = 7 + 16*2 = 39; totalX at firstSeq = 41).
        if (exactOk || x != 39)
        {
            std::fprintf(stderr, "evicted minSeq without fallback failed: ok=%d x=%lld expected 39\n", exactOk ? 1 : 0,
                         static_cast<long long>(x));
            return false;
        }
    }

    RawMouseInput input;
    if (input.hasLiveMouse())
    {
        std::fprintf(stderr, "RawMouseInput::hasLiveMouse should start false\n");
        return false;
    }
    return true;
}

bool testBurstTimestampInterpolationAndPollingSnap()
{
    // Polling interval snapping across 125 Hz -> 8 kHz.
    if (MouseDeltaRing::snapPollingIntervalUs(120ull) != 125ull ||
        MouseDeltaRing::snapPollingIntervalUs(240ull) != 250ull ||
        MouseDeltaRing::snapPollingIntervalUs(490ull) != 500ull ||
        MouseDeltaRing::snapPollingIntervalUs(980ull) != 1000ull ||
        MouseDeltaRing::snapPollingIntervalUs(2050ull) != 2000ull ||
        MouseDeltaRing::snapPollingIntervalUs(4100ull) != 4000ull ||
        MouseDeltaRing::snapPollingIntervalUs(7900ull) != 8000ull)
    {
        std::fprintf(stderr, "snapPollingIntervalUs failed\n");
        return false;
    }

    // 8 kHz burst of 4 packets ending at t = 100000 us -> [99625, 99750, 99875, 100000].
    uint64_t ts8k[4] {};
    MouseDeltaRing::interpolateBurstTimestamps(100000ull, 4u, 125ull, ts8k);
    if (ts8k[0] != 99625ull || ts8k[1] != 99750ull || ts8k[2] != 99875ull || ts8k[3] != 100000ull)
    {
        std::fprintf(stderr, "8 kHz burst interpolation mismatch\n");
        return false;
    }

    // 4 kHz burst of 3 packets ending at t = 50000 us -> [49500, 49750, 50000].
    uint64_t ts4k[3] {};
    MouseDeltaRing::interpolateBurstTimestamps(50000ull, 3u, 250ull, ts4k);
    if (ts4k[0] != 49500ull || ts4k[1] != 49750ull || ts4k[2] != 50000ull)
    {
        std::fprintf(stderr, "4 kHz burst interpolation mismatch\n");
        return false;
    }

    // 1 kHz burst of 3 packets ending at t = 20000 us -> [18000, 19000, 20000].
    uint64_t ts1k[3] {};
    MouseDeltaRing::interpolateBurstTimestamps(20000ull, 3u, 1000ull, ts1k);
    if (ts1k[0] != 18000ull || ts1k[1] != 19000ull || ts1k[2] != 20000ull)
    {
        std::fprintf(stderr, "1 kHz burst interpolation mismatch\n");
        return false;
    }

    // Underflow safety near t = 0.
    uint64_t tsZero[3] {};
    MouseDeltaRing::interpolateBurstTimestamps(500ull, 3u, 1000ull, tsZero);
    if (tsZero[0] != 0ull || tsZero[1] != 0ull || tsZero[2] != 500ull)
    {
        std::fprintf(stderr, "burst interpolation underflow safety failed\n");
        return false;
    }
    return true;
}

} // namespace

int main()
{
    if (!testSumSinceAndRange())
        return 1;
    if (!testWrapAround())
        return 1;
    if (!testConsumedSequenceAndFloor())
        return 1;
    if (!testTravelLeadAndLatestSamples())
        return 1;
    if (!testTicksToUsNoOverflow())
        return 1;
    if (!testConsumedLeadMonotonicityAndEviction())
        return 1;
    if (!testEvictedMarkConsumedDoesNotCacheFutureTotals())
        return 1;
    if (!testConcurrentMarkConsumedAndReaders())
        return 1;
    if (!testConcurrentProducerReaders())
        return 1;
    if (!testConsumedTravelAndLeadSnapshot())
        return 1;
    if (!testConcurrentTravelAndLeadAtomicity())
        return 1;
    if (!testRawMouseInputLifecycle())
        return 1;
    if (!testRingCapacityAndEvictedMinSeqTotalsAt())
        return 1;
    if (!testBurstTimestampInterpolationAndPollingSnap())
        return 1;
    std::printf("test_raw_input: all tests passed\n");
    return 0;
}
