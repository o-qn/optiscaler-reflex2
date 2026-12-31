#include "reflex2/dlssg_queue.h"

#include <cmath>
#include <iostream>

using namespace reflex2;

namespace
{

int gFailures = 0;

void check(bool cond, const char* expr, int line)
{
    if (!cond)
    {
        std::cerr << "FAIL line " << line << ": " << expr << "\n";
        ++gFailures;
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

void testMultiFrame2x3x4x()
{
    DlssgQueueTracker q;
    DlssgPresentMatch m {};

    // Empty queue returns false cleanly.
    CHECK(!q.onPresent(0u, 1000, m));
    CHECK(!m.matched);

    // 2x (numGen = 1): 0.5 (gen), 1.0 (real).
    CHECK(q.onDlssgEvaluate(10u, 9u, 1u, 1000, 0xAAull));
    CHECK(q.queueDepth() == 1u);
    CHECK(q.pendingPresentCount() == 2u);

    CHECK(q.onPresent(0u, 2000, m));
    CHECK(m.matched && m.isGenerated && m.subIndex == 0u && m.multiplier == 2u);
    CHECK(std::fabs(m.phaseT - 0.5f) < 1e-5f);
    CHECK(m.prevFrameId == 9u && m.curFrameId == 10u);
    CHECK(m.swapChainBackBufferIndex == 0u && m.backbufferHint == 0xAAull);
    CHECK(m.queueDepth == 1u && m.ageUs == 1000);

    CHECK(q.onPresent(1u, 2500, m));
    CHECK(m.matched && !m.isGenerated && m.subIndex == 1u && m.multiplier == 2u);
    CHECK(std::fabs(m.phaseT - 1.0f) < 1e-5f);
    CHECK(m.swapChainBackBufferIndex == 1u && m.ageUs == 1500);
    CHECK(q.queueDepth() == 0u && q.pendingPresentCount() == 0u);

    // 3x (numGen = 2): 1/3, 2/3, 1.0.
    CHECK(q.onDlssgEvaluate(11u, 10u, 2u, 3000));
    CHECK(q.onPresent(0u, 3100, m) && m.isGenerated && std::fabs(m.phaseT - (1.0f / 3.0f)) < 1e-5f);
    CHECK(q.onPresent(1u, 3200, m) && m.isGenerated && std::fabs(m.phaseT - (2.0f / 3.0f)) < 1e-5f);
    CHECK(q.onPresent(2u, 3300, m) && !m.isGenerated && std::fabs(m.phaseT - 1.0f) < 1e-5f);
    CHECK(q.queueDepth() == 0u);

    // 4x (numGen = 3): 0.25, 0.5, 0.75, 1.0.
    CHECK(q.onDlssgEvaluate(12u, 11u, 3u, 4000));
    const float expected4x[4] = { 0.25f, 0.50f, 0.75f, 1.0f };
    for (uint32_t i = 0u; i < 4u; ++i)
    {
        CHECK(q.onPresent(i, 4100 + i * 100, m));
        CHECK(m.isGenerated == (i < 3u));
        CHECK(m.multiplier == 4u && m.subIndex == i);
        CHECK(std::fabs(m.phaseT - expected4x[i]) < 1e-5f);
    }
    CHECK(q.queueDepth() == 0u);
}

void testVariableDepthAndDynamicSwitch()
{
    DlssgQueueTracker q;
    DlssgPresentMatch m {};

    // Queue 4 frames ahead with mid-flight switches: 2x -> 4x -> 3x -> 1x.
    CHECK(q.onDlssgEvaluate(100u, 99u, 1u, 10000));
    CHECK(q.onDlssgEvaluate(101u, 100u, 3u, 12000));
    CHECK(q.onDlssgEvaluate(102u, 101u, 2u, 14000));
    CHECK(q.onDlssgEvaluate(103u, 102u, 0u, 16000));
    CHECK(q.queueDepth() == 4u);
    CHECK(q.pendingPresentCount() == 2u + 4u + 3u + 1u);

    // Frame 100 (2x) while queue depth is 4.
    CHECK(q.onPresent(0u, 17000, m) && m.curFrameId == 100u && m.queueDepth == 4u && m.isGenerated &&
          std::fabs(m.phaseT - 0.5f) < 1e-5f);
    CHECK(q.onPresent(1u, 18000, m) && m.curFrameId == 100u && m.queueDepth == 4u && !m.isGenerated);

    // Frame 101 (4x) while queue depth is 3.
    CHECK(q.onPresent(2u, 19000, m) && m.curFrameId == 101u && m.queueDepth == 3u && m.multiplier == 4u &&
          std::fabs(m.phaseT - 0.25f) < 1e-5f);
    CHECK(q.onPresent(0u, 20000, m) && m.curFrameId == 101u && std::fabs(m.phaseT - 0.50f) < 1e-5f);
    CHECK(q.onPresent(1u, 21000, m) && m.curFrameId == 101u && std::fabs(m.phaseT - 0.75f) < 1e-5f);
    CHECK(q.onPresent(2u, 22000, m) && m.curFrameId == 101u && !m.isGenerated);

    // Frame 102 (3x) while queue depth is 2.
    CHECK(q.onPresent(0u, 23000, m) && m.curFrameId == 102u && m.queueDepth == 2u && m.multiplier == 3u &&
          std::fabs(m.phaseT - (1.0f / 3.0f)) < 1e-5f);
    CHECK(q.onPresent(1u, 24000, m) && m.curFrameId == 102u && std::fabs(m.phaseT - (2.0f / 3.0f)) < 1e-5f);
    CHECK(q.onPresent(2u, 25000, m) && m.curFrameId == 102u && !m.isGenerated);

    // Frame 103 (1x) while queue depth is 1.
    CHECK(q.onPresent(0u, 26000, m) && m.curFrameId == 103u && m.queueDepth == 1u && m.multiplier == 1u &&
          !m.isGenerated && std::fabs(m.phaseT - 1.0f) < 1e-5f);
    CHECK(!q.onPresent(1u, 27000, m));
}

void testDuplicateOverflowAndStaleExpiry()
{
    DlssgQueueTracker q;
    DlssgPresentMatch m {};

    // Duplicate non-zero frameToken is rejected.
    CHECK(q.onDlssgEvaluate(50u, 49u, 1u, 1000));
    CHECK(!q.onDlssgEvaluate(50u, 49u, 1u, 1500));
    CHECK(q.duplicateDrops() == 1ull && q.queueDepth() == 1u);

    // Zero frameToken entries are allowed (untagged fallback).
    CHECK(q.onDlssgEvaluate(0u, 0u, 0u, 2000));
    CHECK(q.onDlssgEvaluate(0u, 0u, 0u, 3000));
    CHECK(q.queueDepth() == 3u);

    // Overflow drops oldest entries cleanly.
    q.reset();
    for (uint32_t i = 1u; i <= 20u; ++i)
        CHECK(q.onDlssgEvaluate(i, i - 1u, 0u, static_cast<int64_t>(i) * 1000));
    CHECK(q.queueDepth() == DlssgQueueTracker::kCapacity);
    CHECK(q.overflowDrops() == 4ull);
    CHECK(q.onPresent(0u, 25000, m) && m.curFrameId == 5u);

    // clearStale expires only packets older than maxAgeUs.
    CHECK(q.clearStale(25000, 12000) == 7u); // drops tokens 6..12 (age 19k..13k), keeps 13..20 (age 12k..5k)
    CHECK(q.staleDrops() == 7ull);
    CHECK(q.queueDepth() == 8u);
    CHECK(q.onPresent(0u, 25000, m) && m.curFrameId == 13u);

    // onPresent with optional maxAgeUs trims stale front packet automatically.
    CHECK(q.onPresent(0u, 40000, m, 22000)); // drops 14..17 (age 26k..23k), matches 18 (age 22k)
    CHECK(m.curFrameId == 18u);

    // Extreme numFramesToGenerate clamps safely to kMaxGeneratedFrames.
    q.reset();
    CHECK(q.onDlssgEvaluate(99u, 98u, 99u, 1000));
    CHECK(q.onPresent(0u, 2000, m) && m.multiplier == DlssgQueueTracker::kMaxGeneratedFrames + 1u);

    // Clock rollback produces ageUs == 0 without underflow.
    CHECK(q.onPresent(1u, 500, m) && m.ageUs == 0);
}

} // namespace

int main()
{
    testMultiFrame2x3x4x();
    testVariableDepthAndDynamicSwitch();
    testDuplicateOverflowAndStaleExpiry();

    if (gFailures != 0)
    {
        std::cerr << gFailures << " test(s) failed.\n";
        return 1;
    }
    std::cout << "test_dlssg_queue: all tests passed.\n";
    return 0;
}
