#include "reflex2/raw_input.h"

#include <cstdio>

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
    std::printf("test_raw_input: all tests passed\n");
    return 0;
}
