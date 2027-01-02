#include "reflex2/late_latch.h"
#include "reflex2/math.h"
#include "reflex2/raw_input.h"
#include "reflex2/types.h"

#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <deque>
#include <iostream>
#include <limits>
#include <mutex>
#include <thread>
#include <vector>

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

void testSlotStateMachine()
{
    CHECK(isValidLateLatchTransition(LateLatchSlotState::Idle, LateLatchSlotState::PreWarpSubmitted));
    CHECK(!isValidLateLatchTransition(LateLatchSlotState::Idle, LateLatchSlotState::Latched));
    CHECK(!isValidLateLatchTransition(LateLatchSlotState::Idle, LateLatchSlotState::TimedOut));
    CHECK(!isValidLateLatchTransition(LateLatchSlotState::Idle, LateLatchSlotState::Cancelled));
    CHECK(!isValidLateLatchTransition(LateLatchSlotState::Idle, LateLatchSlotState::Idle));

    CHECK(isValidLateLatchTransition(LateLatchSlotState::PreWarpSubmitted, LateLatchSlotState::Latched));
    CHECK(isValidLateLatchTransition(LateLatchSlotState::PreWarpSubmitted, LateLatchSlotState::TimedOut));
    CHECK(isValidLateLatchTransition(LateLatchSlotState::PreWarpSubmitted, LateLatchSlotState::Cancelled));
    CHECK(!isValidLateLatchTransition(LateLatchSlotState::PreWarpSubmitted, LateLatchSlotState::Idle));
    CHECK(!isValidLateLatchTransition(LateLatchSlotState::PreWarpSubmitted, LateLatchSlotState::PreWarpSubmitted));

    CHECK(isValidLateLatchTransition(LateLatchSlotState::Latched, LateLatchSlotState::Idle));
    CHECK(isValidLateLatchTransition(LateLatchSlotState::TimedOut, LateLatchSlotState::Idle));
    CHECK(isValidLateLatchTransition(LateLatchSlotState::Cancelled, LateLatchSlotState::Idle));
    CHECK(!isValidLateLatchTransition(LateLatchSlotState::Latched, LateLatchSlotState::TimedOut));
    CHECK(!isValidLateLatchTransition(LateLatchSlotState::TimedOut, LateLatchSlotState::Latched));
    CHECK(!isValidLateLatchTransition(LateLatchSlotState::Cancelled, LateLatchSlotState::Latched));

    std::atomic<LateLatchSlotState> st { LateLatchSlotState::Idle };
    CHECK(!tryTransitionLateLatchState(st, LateLatchSlotState::Idle, LateLatchSlotState::Latched));
    CHECK(st.load() == LateLatchSlotState::Idle);
    CHECK(tryTransitionLateLatchState(st, LateLatchSlotState::Idle, LateLatchSlotState::PreWarpSubmitted));
    CHECK(!tryTransitionLateLatchState(st, LateLatchSlotState::Idle, LateLatchSlotState::PreWarpSubmitted));
    CHECK(tryTransitionLateLatchState(st, LateLatchSlotState::PreWarpSubmitted, LateLatchSlotState::Latched));
    CHECK(tryTransitionLateLatchState(st, LateLatchSlotState::Latched, LateLatchSlotState::Idle));

    CHECK(tryTransitionLateLatchState(st, LateLatchSlotState::Idle, LateLatchSlotState::PreWarpSubmitted));
    CHECK(tryTransitionLateLatchState(st, LateLatchSlotState::PreWarpSubmitted, LateLatchSlotState::TimedOut));
    resetLateLatchState(st);
    CHECK(st.load() == LateLatchSlotState::Idle);

    CHECK(std::strcmp(lateLatchSlotStateName(LateLatchSlotState::Idle), "Idle") == 0);
    CHECK(std::strcmp(lateLatchSlotStateName(LateLatchSlotState::PreWarpSubmitted), "PreWarpSubmitted") == 0);
    CHECK(std::strcmp(lateLatchSlotStateName(LateLatchSlotState::Latched), "Latched") == 0);
    CHECK(std::strcmp(lateLatchSlotStateName(LateLatchSlotState::TimedOut), "TimedOut") == 0);
    CHECK(std::strcmp(lateLatchSlotStateName(LateLatchSlotState::Cancelled), "Cancelled") == 0);
}

void testBoundedPresentWaitUs()
{
    CHECK(computeBoundedPresentWaitUs(16.0f, 12.0f) == 12000ull);
    CHECK(computeBoundedPresentWaitUs(8.0f, 12.0f) == 6000ull);
    CHECK(computeBoundedPresentWaitUs(33.333f, 12.0f) == 12000ull);
    CHECK(computeBoundedPresentWaitUs(4.0f, 2.0f) == 2000ull);
    CHECK(computeBoundedPresentWaitUs(0.0f, 12.0f) == 0ull);
    CHECK(computeBoundedPresentWaitUs(-5.0f, 12.0f) == 0ull);
    CHECK(computeBoundedPresentWaitUs(16.0f, 0.0f) == 0ull);
    CHECK(computeBoundedPresentWaitUs(16.0f, -1.0f) == 0ull);
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float pinf = std::numeric_limits<float>::infinity();
    CHECK(computeBoundedPresentWaitUs(qnan, 12.0f) == 0ull);
    CHECK(computeBoundedPresentWaitUs(pinf, 12.0f) == 0ull);
    CHECK(computeBoundedPresentWaitUs(16.0f, qnan) == 0ull);
}

void testGpuClockCalibrationToUs()
{
    // Basic 1 GHz GPU clock, 10 MHz QPC CPU clock.
    constexpr uint64_t kGpuFreq = 1000000000ull; // 1 tick = 1 ns
    constexpr uint64_t kCpuFreq = 10000000ull;   // 1 tick = 0.1 us
    const uint64_t cpuCal = 50000000ull;         // 5.0 s = 5,000,000 us
    const uint64_t gpuCal = 10000000000ull;      // 10.0 s

    int64_t us = 0;
    CHECK(tryComputeGpuClockCalibrationToUs(gpuCal, kGpuFreq, gpuCal, cpuCal, kCpuFreq, us));
    CHECK(us == 5000000);

    // +12.345 ms forward in GPU ticks.
    CHECK(tryComputeGpuClockCalibrationToUs(gpuCal + 12345000ull, kGpuFreq, gpuCal, cpuCal, kCpuFreq, us));
    CHECK(us == 5012345);

    // -2.500 ms backward in GPU ticks.
    CHECK(tryComputeGpuClockCalibrationToUs(gpuCal - 2500000ull, kGpuFreq, gpuCal, cpuCal, kCpuFreq, us));
    CHECK(us == 4997500);

    // Large tick counters (~3.5 years uptime @ 1 GHz GPU, 10 MHz CPU) — exact to 1 us with zero FP64 erosion.
    constexpr uint64_t kLargeGpuCal = 110000000000000000ull;
    constexpr uint64_t kLargeCpuCal = 1100000000000000ull; // 110,000,000 s = 110,000,000,000,000 us
    CHECK(tryComputeGpuClockCalibrationToUs(kLargeGpuCal + 8421000ull, kGpuFreq, kLargeGpuCal, kLargeCpuCal, kCpuFreq,
                                            us));
    CHECK(us == 110000000008421);

    // Backward crossing zero returns clean signed negative value without unsigned underflow.
    CHECK(tryComputeGpuClockCalibrationToUs(gpuCal - 7000000000ull, kGpuFreq, gpuCal, cpuCal, kCpuFreq, us));
    CHECK(us == -2000000);

    // Huge frequency (> UINT64_MAX / 1e6) takes the long-double remainder branch cleanly.
    constexpr uint64_t kHugeFreq = 20000000000000ull; // 20 THz
    CHECK(tryComputeGpuClockCalibrationToUs(100000000000ull + 20000000000ull, kHugeFreq, 100000000000ull,
                                            100000000000000ull, kHugeFreq, us));
    CHECK(us == 5001000);

    // Invalid frequencies rejected cleanly.
    CHECK(!tryComputeGpuClockCalibrationToUs(100ull, 0ull, 100ull, 100ull, kCpuFreq, us));
    CHECK(!tryComputeGpuClockCalibrationToUs(100ull, UINT64_MAX, 100ull, 100ull, kCpuFreq, us));
    CHECK(!tryComputeGpuClockCalibrationToUs(100ull, kGpuFreq, 100ull, 100ull, 0ull, us));
    CHECK(!tryComputeGpuClockCalibrationToUs(100ull, kGpuFreq, 100ull, 100ull, UINT64_MAX, us));
    CHECK(computeGpuClockCalibrationToUs(100ull, 0ull, 100ull, 100ull, kCpuFreq) == 0);
}

void testTelemetryAndMetrics()
{
    const LateLatchTelemetry t = computeLateLatchTelemetry(10000ull, 22000ull, 22100ull, 23000ull, 4000ull);
    CHECK(t.renderQueueWaitUs == 12000ull);
    CHECK(t.lateLatchGainUs == 12100ull);
    CHECK(t.totalTurnToGpuUs == 19000ull);

    // Without anchorMouseUs, falls back to submitUs origin.
    const LateLatchTelemetry tNoAnc = computeLateLatchTelemetry(10000ull, 22000ull, 22100ull, 23000ull);
    CHECK(tNoAnc.totalTurnToGpuUs == 13000ull);

    // Out-of-order / backward clocks clamp cleanly to 0.
    const LateLatchTelemetry tClamp = computeLateLatchTelemetry(20000ull, 10000ull, 15000ull, 18000ull, 25000ull);
    CHECK(tClamp.renderQueueWaitUs == 0ull);
    CHECK(tClamp.lateLatchGainUs == 0ull);
    CHECK(tClamp.totalTurnToGpuUs == 0ull);

    // Rolling metrics: 128-sample window evicts old spike when replaced by steady samples.
    LateLatchMetrics m;
    CHECK(m.latchCount() == 0u && m.missedCount() == 0u && m.p95GainMs() == 0.0f);
    for (int i = 1; i <= 100; ++i)
        m.recordLatch(static_cast<double>(i), 10.0);
    CHECK(m.latchCount() == 100u);
    CHECK(std::fabs(m.p95GainMs() - 95.0f) < 1e-4f);
    CHECK(m.avgGainMs() > 50.0f && m.avgPreWarpWaitMs() == 10.0f);

    m.recordWatchdogMiss(2.5);
    CHECK(m.missedCount() == 1u);

    // Overwrite entire 128-entry window with 5.0 ms samples -> p95 converges to exact 5.0 ms.
    for (int i = 0; i < 128; ++i)
        m.recordLatch(5.0, 5.5);
    CHECK(std::fabs(m.p95GainMs() - 5.0f) < 1e-4f);
    CHECK(m.latchCount() == 228u);

    // Non-finite inputs safely clamped to 0.
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    m.recordLatch(qnan, qnan);
    CHECK(std::isfinite(m.avgGainMs()) && std::isfinite(m.p95GainMs()) && std::isfinite(m.avgPreWarpWaitMs()));

    m.reset();
    CHECK(m.latchCount() == 0u && m.missedCount() == 0u && m.avgGainMs() == 0.0f && m.p95GainMs() == 0.0f);
}

void testRecomputeLateLatchMatrix()
{
    MouseDeltaRing ring;
    ring.push(10, 0, 10000ull);  // totalX=10 at 10ms
    ring.push(40, 0, 20000ull);  // totalX=50 at 20ms (arrives while frame N is rendering)
    ring.push(0, -20, 22000ull); // totalX=50, totalY=-20 at 22ms

    const CameraConstants cam =
        math::buildViewSpaceCamera(10u, math::degToRad(60.0f), 16.0f / 9.0f, 0.1f, 1000.0f, true, 10000ull);
    const Mat4 rW2V = math::buildWorldToView({ 0.0f, 0.0f, 0.0f }, cam.right, cam.up, cam.fwd, false);

    LateLatchJob job {};
    job.sourceCam = cam;
    job.anchorCam = cam;
    job.centeredRenderedW2V = rW2V;
    job.renderedProjForWarp = cam.viewToClip;
    job.signedYawDegPerCount = 0.1f;
    job.signedPitchDegPerCount = -0.1f;
    job.latencyReduction = 1.0f;
    job.maxAngleDeg = 20.0f;
    job.hasAnchorMouse = true;
    job.anchorMouseUs = 10000ull;
    job.anchorMouseX = 10;
    job.anchorMouseY = 0;
    job.anchorTravelX = 10ull;
    job.anchorTravelY = 0ull;
    job.floorSeq = 1ull;
    job.floorUs = 10000ull;
    job.valid = true;

    // Submit-time matrix at 10ms has zero pending delta (identity warp).
    float matSubmit[32] {};
    float yawSub = 99.0f;
    float pitchSub = 99.0f;
    CHECK(recomputeLateLatchMatrix(job, ring, 10000ull, matSubmit, nullptr, &yawSub, &pitchSub));
    CHECK(std::fabs(yawSub) < 1e-4f && std::fabs(pitchSub) < 1e-4f);

    // Late-latched matrix at 22ms sees +40 yaw counts (+4.0 deg) and -20 pitch counts (+2.0 deg).
    float matLatch[32] {};
    uint64_t effUsedUs = 0ull;
    float yawLat = 0.0f;
    float pitchLat = 0.0f;
    float rev = 0.0f;
    CHECK(recomputeLateLatchMatrix(job, ring, 22000ull, matLatch, &effUsedUs, &yawLat, &pitchLat, &rev));
    CHECK(std::fabs(yawLat - 4.0f) < 1e-3f);
    CHECK(std::fabs(pitchLat - 2.0f) < 1e-3f);
    CHECK(std::fabs(rev - 1.0f) < 1e-4f);
    CHECK(effUsedUs == 22000ull);

    // Verify matrix M * invM == I.
    Mat4 m {}, invM {};
    std::memcpy(m.m, matLatch, sizeof(m.m));
    std::memcpy(invM.m, matLatch + 16, sizeof(invM.m));
    const Mat4 prod = math::mat4Mul(m, invM);
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c)
            CHECK(std::fabs(prod.m[r * 4 + c] - ((r == c) ? 1.0f : 0.0f)) < 1e-4f);

    // Right-handed projection + mirror pad inverse scaling works identically.
    CameraConstants rhCam = cam;
    rhCam.viewToClip.m[10] = -rhCam.viewToClip.m[10];
    rhCam.viewToClip.m[11] = -1.0f;
    LateLatchJob rhJob = job;
    rhJob.sourceCam = rhCam;
    rhJob.anchorCam = rhCam;
    rhJob.centeredRenderedW2V = math::buildWorldToView({ 0.0f, 0.0f, 0.0f }, rhCam.right, rhCam.up, rhCam.fwd, true);
    rhJob.renderedProjForWarp = rhCam.viewToClip;
    rhJob.mirrorPadActive = true;
    rhJob.padInvScaleX = 0.9f;
    rhJob.padInvScaleY = 0.9f;
    rhJob.renderedProjForWarp.m[0] *= 0.9f;
    rhJob.renderedProjForWarp.m[5] *= 0.9f;
    float rhMat[32] {};
    CHECK(recomputeLateLatchMatrix(rhJob, ring, 22000ull, rhMat));

    // Invalid job rejected cleanly.
    LateLatchJob badJob = job;
    badJob.valid = false;
    CHECK(!recomputeLateLatchMatrix(badJob, ring, 22000ull, rhMat));

    // Anchor-capped FG reversal consistency: all subframes converge to the same capped world target yaw,
    // and saturated forward pans respect maxAngleDeg with strictly increasing world yaw.
    // Reuse `ring` (rather than allocating additional ~450 KB rings on the 1 MB Windows stack).
    ring.clear();
    ring.push(0, 0, 10000ull);
    ring.push(-30, 0, 12000ull); // -3.0 deg reversal relative to anchor
    const CameraConstants ancCam =
        math::buildViewSpaceCamera(2u, math::degToRad(60.0f), 16.0f / 9.0f, 0.1f, 1000.0f, true, 10000ull);
    const float subYaws[4] = { -1.5f, -1.0f, -0.5f, 0.0f };
    float revWorldYaws[4] {};
    for (int i = 0; i < 4; ++i)
    {
        CameraConstants src = ancCam;
        math::rotateCameraBasis(ancCam.right, ancCam.up, ancCam.fwd, math::degToRad(subYaws[i]), 0.0f, src.right,
                                src.up, src.fwd, nullptr);
        src.worldToView = math::buildWorldToView(src.pos, src.right, src.up, src.fwd, false);
        LateLatchJob fgJob {};
        fgJob.sourceCam = src;
        fgJob.anchorCam = ancCam;
        fgJob.centeredRenderedW2V = math::buildWorldToView({ 0.0f, 0.0f, 0.0f }, src.right, src.up, src.fwd, false);
        fgJob.renderedProjForWarp = src.viewToClip;
        fgJob.signedYawDegPerCount = 0.1f;
        fgJob.signedPitchDegPerCount = -0.1f;
        fgJob.latencyReduction = 1.0f;
        fgJob.maxAngleDeg = 2.48f;
        fgJob.hasAnchorMouse = true;
        fgJob.anchorMouseUs = 10000ull;
        fgJob.floorSeq = 1ull;
        fgJob.floorUs = 10000ull;
        fgJob.valid = true;
        float outMat[32] {};
        float yawOut = 0.0f;
        CHECK(recomputeLateLatchMatrix(fgJob, ring, 15000ull, outMat, nullptr, &yawOut));
        revWorldYaws[i] = subYaws[i] + yawOut;
        CHECK(std::fabs(revWorldYaws[i] - revWorldYaws[0]) <= 0.02f);
    }

    ring.clear();
    ring.push(0, 0, 10000ull);
    ring.push(90, 0, 12000ull); // +9.0 deg forward pan relative to anchor
    float fwdWorldYaws[4] {};
    for (int i = 0; i < 4; ++i)
    {
        CameraConstants src = ancCam;
        math::rotateCameraBasis(ancCam.right, ancCam.up, ancCam.fwd, math::degToRad(subYaws[i]), 0.0f, src.right,
                                src.up, src.fwd, nullptr);
        src.worldToView = math::buildWorldToView(src.pos, src.right, src.up, src.fwd, false);
        LateLatchJob fgJob {};
        fgJob.sourceCam = src;
        fgJob.anchorCam = ancCam;
        fgJob.centeredRenderedW2V = math::buildWorldToView({ 0.0f, 0.0f, 0.0f }, src.right, src.up, src.fwd, false);
        fgJob.renderedProjForWarp = src.viewToClip;
        fgJob.signedYawDegPerCount = 0.1f;
        fgJob.signedPitchDegPerCount = -0.1f;
        fgJob.latencyReduction = 1.0f;
        fgJob.maxAngleDeg = 2.48f;
        fgJob.hasAnchorMouse = true;
        fgJob.anchorMouseUs = 10000ull;
        fgJob.floorSeq = 1ull;
        fgJob.floorUs = 10000ull;
        fgJob.valid = true;
        float outMat[32] {};
        float yawOut = 0.0f;
        CHECK(recomputeLateLatchMatrix(fgJob, ring, 15000ull, outMat, nullptr, &yawOut));
        CHECK(std::fabs(yawOut) <= fgJob.maxAngleDeg + 1e-4f);
        fwdWorldYaws[i] = subYaws[i] + yawOut;
        if (i > 0)
            CHECK(fwdWorldYaws[i] > fwdWorldYaws[i - 1]);
    }
}

void testConfigAndStatusDefaults()
{
    WarpConfig cfg {};
    CHECK(cfg.lateLatchMode == LateLatchMode::Off);
    CHECK(std::fabs(cfg.lateLatchWatchdogMs - 2.5f) < 1e-5f);
    CHECK(std::fabs(cfg.lateLatchMaxPresentWaitMs - 12.0f) < 1e-5f);

    WarpStatus st {};
    CHECK(!st.lateLatchActive);
    CHECK(st.lateLatchModeActive == 0u);
    CHECK(st.lateLatchGainMs == 0.0f);
    CHECK(st.lateLatchP95GainMs == 0.0f);
    CHECK(st.preWarpQueueWaitMs == 0.0f);
    CHECK(st.lateLatchCount == 0ull);
    CHECK(st.lateLatchWatchdogMisses == 0ull);
}

void testMultithreadedWorkerWatchdogAndShutdown()
{
    // Simulates the lock-free LateLatchThread across 4 slots with concurrent mouse producer,
    // occasional watchdog timeouts, and clean shutdown cancellation — guaranteeing every
    // enqueued job signals cpuLatchReadyFence exactly once and produces zero races under TSan.
    constexpr uint32_t kSlots = 4u;
    constexpr uint64_t kTotalJobs = 40u;

    MouseDeltaRing ring;
    std::atomic<bool> stopProducer { false };
    std::atomic<uint64_t> preWarpDoneFence { 0ull };
    std::atomic<uint64_t> cpuLatchReadyFence { 0ull };
    std::atomic<LateLatchSlotState> slotStates[kSlots] {};
    std::array<std::array<uint8_t, 128>, kSlots> matrixMaps {};
    for (uint32_t i = 0; i < kSlots; ++i)
        slotStates[i].store(LateLatchSlotState::Idle, std::memory_order_relaxed);

    std::mutex qMtx;
    std::condition_variable qCv;
    std::deque<LateLatchJob> jobs;
    std::atomic<bool> stopWorker { false };
    std::mutex mMtx;
    LateLatchMetrics metrics;

    const CameraConstants cam =
        math::buildViewSpaceCamera(1u, math::degToRad(60.0f), 16.0f / 9.0f, 0.1f, 1000.0f, true, 1000ull);
    const Mat4 rW2V = math::buildWorldToView({ 0.0f, 0.0f, 0.0f }, cam.right, cam.up, cam.fwd, false);

    std::thread producer(
        [&]()
        {
            uint64_t ts = 1000ull;
            while (!stopProducer.load(std::memory_order_acquire))
            {
                ring.push(2, -1, ts);
                ts += 250ull;
                std::this_thread::yield();
            }
        });

    std::thread worker(
        [&]()
        {
            for (;;)
            {
                LateLatchJob job {};
                {
                    std::unique_lock lk(qMtx);
                    qCv.wait(lk, [&]() { return !jobs.empty() || stopWorker.load(std::memory_order_acquire); });
                    if (jobs.empty() && stopWorker.load(std::memory_order_acquire))
                        return;
                    job = jobs.front();
                    jobs.pop_front();
                }

                const bool forceTimeout = (job.latchSeq % 7ull == 0ull);
                const bool cancelling = stopWorker.load(std::memory_order_acquire);
                const bool ready =
                    !cancelling && !forceTimeout && (preWarpDoneFence.load(std::memory_order_acquire) >= job.latchSeq);

                if (ready && job.matrixMap)
                {
                    float mat[32] {};
                    CHECK(recomputeLateLatchMatrix(job, ring, 50000ull, mat));
                    std::memcpy(job.matrixMap, mat, sizeof(mat));
                    std::atomic_thread_fence(std::memory_order_release);
                    CHECK(tryTransitionLateLatchState(slotStates[job.slotIdx], LateLatchSlotState::PreWarpSubmitted,
                                                      LateLatchSlotState::Latched));
                    std::scoped_lock lk(mMtx);
                    metrics.recordLatch(8.5, 8.2);
                }
                else if (cancelling)
                {
                    CHECK(tryTransitionLateLatchState(slotStates[job.slotIdx], LateLatchSlotState::PreWarpSubmitted,
                                                      LateLatchSlotState::Cancelled));
                }
                else
                {
                    CHECK(tryTransitionLateLatchState(slotStates[job.slotIdx], LateLatchSlotState::PreWarpSubmitted,
                                                      LateLatchSlotState::TimedOut));
                    std::scoped_lock lk(mMtx);
                    metrics.recordWatchdogMiss(2.5);
                }

                cpuLatchReadyFence.store(job.latchSeq, std::memory_order_release);
            }
        });

    for (uint64_t seq = 1ull; seq <= kTotalJobs; ++seq)
    {
        const uint32_t s = static_cast<uint32_t>(seq % kSlots);
        while (cpuLatchReadyFence.load(std::memory_order_acquire) + kSlots <= seq)
            std::this_thread::yield();
        resetLateLatchState(slotStates[s]);
        CHECK(
            tryTransitionLateLatchState(slotStates[s], LateLatchSlotState::Idle, LateLatchSlotState::PreWarpSubmitted));

        LateLatchJob job {};
        job.slotIdx = s;
        job.latchSeq = seq;
        job.matrixMap = matrixMaps[s].data();
        job.sourceCam = cam;
        job.anchorCam = cam;
        job.centeredRenderedW2V = rW2V;
        job.renderedProjForWarp = cam.viewToClip;
        job.signedYawDegPerCount = 0.05f;
        job.signedPitchDegPerCount = -0.05f;
        job.latencyReduction = 1.0f;
        job.maxAngleDeg = 20.0f;
        job.valid = true;

        preWarpDoneFence.store(seq, std::memory_order_release);
        {
            std::scoped_lock lk(qMtx);
            jobs.push_back(job);
            qCv.notify_one();
        }
    }

    stopWorker.store(true, std::memory_order_release);
    qCv.notify_all();
    worker.join();
    stopProducer.store(true, std::memory_order_release);
    producer.join();

    // Every single enqueued job MUST have signaled cpuLatchReadyFence up to kTotalJobs.
    CHECK(cpuLatchReadyFence.load() == kTotalJobs);
    {
        std::scoped_lock lk(mMtx);
        CHECK(metrics.missedCount() >= 5u); // seq 7, 14, 21, 28, 35 (more if cancelled during shutdown)
        CHECK(metrics.latchCount() + metrics.missedCount() <= kTotalJobs);
        CHECK(metrics.latchCount() > 0u);
    }
}

} // namespace

int main()
{
    testSlotStateMachine();
    testBoundedPresentWaitUs();
    testGpuClockCalibrationToUs();
    testTelemetryAndMetrics();
    testRecomputeLateLatchMatrix();
    testConfigAndStatusDefaults();
    testMultithreadedWorkerWatchdogAndShutdown();

    if (gFailures != 0)
    {
        std::cerr << gFailures << " test(s) failed.\n";
        return 1;
    }
    std::cout << "test_late_latch: all tests passed.\n";
    return 0;
}
