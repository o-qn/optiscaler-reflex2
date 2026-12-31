#include "reflex2/gamepad_input.h"

#include <atomic>
#include <cmath>
#include <cstdio>
#include <thread>

using namespace reflex2;

namespace
{

bool testStickRingAndConcurrency()
{
    StickStateRing ring;
    StickSample s {};
    if (ring.latest(s))
    {
        std::fprintf(stderr, "empty StickStateRing should return false\n");
        return false;
    }

    const uint64_t q1 = ring.push(0.5f, -0.25f, 1000ull);
    const uint64_t q2 = ring.push(1.5f, -2.0f, 2000ull); // clamped to [1, -1]
    ring.markConsumed(q1);
    ring.markConsumed(q1); // monotonic
    uint64_t cSeq = 0;
    StickSample cs {};
    if (!ring.consumedSnapshot(cSeq, cs) || cSeq != q1 || std::fabs(cs.rx - 0.5f) > 1e-5f)
    {
        std::fprintf(stderr, "consumedSnapshot mismatch\n");
        return false;
    }
    if (!ring.latest(s) || std::fabs(s.rx - 1.0f) > 1e-5f || std::fabs(s.ry - (-1.0f)) > 1e-5f)
    {
        std::fprintf(stderr, "latest clamp mismatch: (%.3f, %.3f)\n", s.rx, s.ry);
        return false;
    }
    (void) q2;

    // Concurrent producer + reader stress test under TSan.
    ring.clear();
    std::atomic<bool> done { false };
    std::atomic<bool> failed { false };
    std::thread writer(
        [&]()
        {
            for (uint64_t i = 1ull; i <= 10000ull; ++i)
            {
                const float v = static_cast<float>(i % 100ull) * 0.01f;
                const uint64_t seq = ring.push(v, -v, i * 1000ull);
                if ((i & 7ull) == 0ull)
                    ring.markConsumed(seq);
            }
            done.store(true, std::memory_order_release);
        });
    std::thread reader(
        [&]()
        {
            StickSample buf[16] {};
            while (!done.load(std::memory_order_acquire))
            {
                StickSample cur {};
                if (ring.latest(cur) && std::fabs(cur.rx + cur.ry) > 1e-4f)
                    failed.store(true, std::memory_order_release);
                uint64_t seq = 0;
                if (ring.consumedSnapshot(seq, cur) && std::fabs(cur.rx + cur.ry) > 1e-4f)
                    failed.store(true, std::memory_order_release);
                const size_t n = ring.samplesInRange(0ull, UINT64_MAX, buf, 16u);
                for (size_t i = 1; i < n; ++i)
                {
                    if (buf[i].timestampUs < buf[i - 1].timestampUs)
                        failed.store(true, std::memory_order_release);
                }
            }
        });
    writer.join();
    reader.join();

    if (failed.load(std::memory_order_acquire))
    {
        std::fprintf(stderr, "concurrent StickStateRing invariant violated\n");
        return false;
    }
    return true;
}

bool testStickCurveRecoveryAndPrediction()
{
    StickCurveCalibrator cal;
    constexpr float kTrueGain = 240.0f; // deg/sec at full deflection
    constexpr float kTrueDz = 0.12f;
    constexpr float kTrueExp = 1.8f;
    constexpr float kDt = 0.016f;

    const auto trueRate = [&](float s) -> float
    {
        const float mag = std::fabs(s);
        if (mag <= kTrueDz)
            return 0.0f;
        const float norm = (mag - kTrueDz) / (1.0f - kTrueDz);
        return ((s >= 0.0f) ? 1.0f : -1.0f) * kTrueGain * std::pow(norm, kTrueExp);
    };

    // Feed varied deflections across both signs.
    const float deflections[] = { 0.30f, 0.50f, 0.70f, 0.90f, 1.00f, -0.40f, -0.65f, -0.85f, -1.00f };
    for (int cycle = 0; cycle < 4; ++cycle)
    {
        for (float s : deflections)
        {
            const float yawDeg = trueRate(s) * kDt;
            const float pitchDeg = -trueRate(s * 0.8f) * 0.6f * kDt;
            cal.update(s, s * 0.8f, kDt, yawDeg, pitchDeg);
        }
    }

    if (!cal.yawParams().valid || !cal.pitchParams().valid)
    {
        std::fprintf(stderr, "StickCurveCalibrator failed to become valid\n");
        return false;
    }
    if (std::fabs(cal.yawParams().gainDegPerSec - kTrueGain) > 25.0f ||
        std::fabs(cal.yawParams().exponent - kTrueExp) > 0.25f)
    {
        std::fprintf(stderr, "yaw curve fit out of range: k=%.1f p=%.2f (expected %.1f, %.2f)\n",
                     cal.yawParams().gainDegPerSec, cal.yawParams().exponent, kTrueGain, kTrueExp);
        return false;
    }
    if (cal.evalAngularVelDegPerSec(0.08f, false) != 0.0f)
    {
        std::fprintf(stderr, "deadzone failed to zero velocity inside deadzone\n");
        return false;
    }

    // Integrate angle prediction over 20 ms at 0.8 deflection.
    StickStateRing ring;
    ring.push(0.8f, 0.0f, 100000ull);
    ring.push(0.8f, 0.0f, 110000ull);
    ring.push(0.8f, 0.0f, 120000ull);
    float predYaw = 0.0f;
    float predPitch = 0.0f;
    if (!cal.predictAngleDelta(ring, 100000ull, 120000ull, predYaw, predPitch))
    {
        std::fprintf(stderr, "predictAngleDelta failed\n");
        return false;
    }
    const float expectedYaw = trueRate(0.8f) * 0.020f;
    if (std::fabs(predYaw - expectedYaw) > 0.45f)
    {
        std::fprintf(stderr, "predictAngleDelta mismatch: got %.3f deg expected %.3f deg\n", predYaw, expectedYaw);
        return false;
    }

    // Turn-acceleration ramp tracking: slow initial turn rate scales rampState down cleanly.
    for (int i = 0; i < 6; ++i)
        cal.update(1.0f, kDt, kTrueGain * 0.45f * kDt, false);
    if (cal.yawParams().rampState >= 0.85f)
    {
        std::fprintf(stderr, "rampState did not track slowed turn acceleration: %.3f\n", cal.yawParams().rampState);
        return false;
    }
    return true;
}

} // namespace

int main()
{
    if (!testStickRingAndConcurrency())
        return 1;
    if (!testStickCurveRecoveryAndPrediction())
        return 1;
    std::printf("test_gamepad_input: all tests passed\n");
    return 0;
}
