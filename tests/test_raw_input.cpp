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
    for (int i = 1; i <= 300; ++i)
        ring.push(1, -1, static_cast<uint64_t>(i * 100));

    // Only the latest 256 samples (45..300) remain in the ring.
    int32_t dx = 0;
    int32_t dy = 0;
    ring.sumSince(4400, dx, dy);
    if (dx != 256 || dy != -256)
    {
        std::fprintf(stderr, "wrap-around sumSince failed: got (%d, %d) expected (256, -256)\n", dx, dy);
        return false;
    }

    ring.sumSince(29000, dx, dy);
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

} // namespace

int main()
{
    if (!testSumSinceAndRange())
        return 1;
    if (!testWrapAround())
        return 1;
    std::printf("test_raw_input: all tests passed\n");
    return 0;
}
