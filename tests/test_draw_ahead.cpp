#include "reflex2/draw_ahead.h"

#include <cmath>
#include <cstdio>
#include <vector>

using namespace reflex2;

namespace
{

std::vector<MouseSample> makeSeries(const std::vector<std::pair<uint64_t, int32_t>>& reports)
{
    std::vector<MouseSample> out;
    int64_t totalX = 0;
    uint64_t travelX = 0;
    for (const auto& [ts, dx] : reports)
    {
        totalX += dx;
        travelX += static_cast<uint64_t>(std::abs(dx));
        MouseSample s {};
        s.dx = dx;
        s.timestampUs = ts;
        s.totalX = totalX;
        s.travelX = travelX;
        out.push_back(s);
    }
    // Reverse to newest-first.
    std::vector<MouseSample> rev(out.rbegin(), out.rend());
    return rev;
}

bool testSteadyTurnAndLead()
{
    std::vector<std::pair<uint64_t, int32_t>> reports;
    uint64_t t = 100000;
    for (int i = 0; i < 16; ++i)
    {
        reports.emplace_back(t, 4); // 4 counts/ms = 4000 counts/s
        t += 1000;
    }
    auto rev = makeSeries(reports);
    DrawAheadHand hand {};
    observeDrawAhead(hand, rev.data(), rev.size());
    if (std::fabs(hand.x.speed - 4000.0) > 250.0)
    {
        std::fprintf(stderr, "steady turn speed mismatch: %.1f\n", hand.x.speed);
        return false;
    }
    const double lead = predictDrawAheadAxis(hand.x, 0.0, 0.015, 20.0, 200.0);
    if (lead < 40.0 || lead > 70.0)
    {
        std::fprintf(stderr, "steady turn lead out of range: %.2f\n", lead);
        return false;
    }
    if (drawAheadRests(hand, 0.002) || !drawAheadRests(hand, 0.010))
    {
        std::fprintf(stderr, "drawAheadRests timing check failed\n");
        return false;
    }
    return true;
}

bool testBrakingAndNoReversalOvershoot()
{
    std::vector<std::pair<uint64_t, int32_t>> reports;
    uint64_t t = 200000;
    DrawAheadHand hand {};
    // Build deceleration history across multiple fits so brake is confirmed.
    for (int i = 0; i < 20; ++i)
    {
        const int32_t dx = std::max(0, 10 - i / 2);
        reports.emplace_back(t, dx);
        t += 1000;
        auto rev = makeSeries(reports);
        observeDrawAhead(hand, rev.data(), rev.size());
    }
    // Lead must stay positive/zero (never reverse into negative counts while slowing down).
    const double lead = predictDrawAheadAxis(hand.x, 0.0, 0.025, 0.0, 200.0);
    if (lead < -1e-6)
    {
        std::fprintf(stderr, "decelerating hand overshot past zero: %.2f\n", lead);
        return false;
    }
    if (hand.x.brake <= 0.0)
    {
        std::fprintf(stderr, "expected brake memory to record deceleration, got %.2f\n", hand.x.brake);
        return false;
    }
    // Max lead clamp must hold strictly.
    const double clamped = predictDrawAheadAxis(DrawAheadAxis { 10000.0, 0.0, 0.0 }, 0.0, 0.050, 50.0, 30.0);
    if (std::fabs(clamped - 30.0) > 1e-6)
    {
        std::fprintf(stderr, "maxLeadCounts clamp failed: %.2f\n", clamped);
        return false;
    }
    // Negative speed mirrors cleanly.
    const double neg = predictDrawAheadAxis(DrawAheadAxis { -4000.0, 0.0, 0.0 }, 0.0, 0.015, 20.0, 200.0);
    if (neg >= -40.0)
    {
        std::fprintf(stderr, "negative speed lead mismatch: %.2f\n", neg);
        return false;
    }
    return true;
}

bool testWholeCountNoiseSuppression()
{
    // Slow quantized turn alternating 0 and 1 counts every ms (~500 counts/s).
    std::vector<std::pair<uint64_t, int32_t>> reports;
    uint64_t t = 300000;
    for (int i = 0; i < 16; ++i)
    {
        reports.emplace_back(t, (i % 2 == 0) ? 1 : 0);
        t += 1000;
    }
    auto rev = makeSeries(reports);
    DrawAheadHand hand {};
    observeDrawAhead(hand, rev.data(), rev.size());
    if (std::fabs(hand.x.accel) > 25000.0)
    {
        std::fprintf(stderr, "whole-count quantization caused excessive accel jitter: %.1f\n", hand.x.accel);
        return false;
    }
    if (hand.x.speed < 250.0 || hand.x.speed > 750.0)
    {
        std::fprintf(stderr, "slow quantized speed out of range: %.1f\n", hand.x.speed);
        return false;
    }
    return true;
}

bool testFlickAccelerationDoesNotPoisonBrake()
{
    // 1. Fast positive flick acceleration must NOT record into brake memory or shrink subsequent lead.
    {
        std::vector<std::pair<uint64_t, int32_t>> reports;
        uint64_t t = 400000;
        DrawAheadHand hand {};
        for (int i = 0; i < 16; ++i)
        {
            const int32_t dx = 1 + i; // strong positive accel while moving positively
            reports.emplace_back(t, dx);
            t += 1000;
            auto rev = makeSeries(reports);
            observeDrawAhead(hand, rev.data(), rev.size());
        }
        if (!(hand.x.speed > 0.0) || !(hand.x.accel > 0.0))
        {
            std::fprintf(stderr, "expected positive flick speed/accel, got speed=%.1f accel=%.1f\n", hand.x.speed,
                         hand.x.accel);
            return false;
        }
        if (hand.x.brake != 0.0)
        {
            std::fprintf(stderr, "flick acceleration poisoned brake memory: brake=%.2f\n", hand.x.brake);
            return false;
        }

        // Subsequent steady cruise at the post-flick speed (16000 counts/s, 15 ms horizon, 0 undo):
        // no braking occurred so lead must stay full coast (240 counts) rather than shrinking.
        for (int i = 0; i < 16; ++i)
        {
            reports.emplace_back(t, 16);
            t += 1000;
            auto rev = makeSeries(reports);
            observeDrawAhead(hand, rev.data(), rev.size());
        }
        if (hand.x.brake != 0.0)
        {
            std::fprintf(stderr, "post-flick steady cruise poisoned brake memory: brake=%.2f\n", hand.x.brake);
            return false;
        }
        const double lead = predictDrawAheadAxis(hand.x, 0.0, 0.015, 0.0, 400.0);
        if (lead < 200.0)
        {
            std::fprintf(stderr, "post-flick steady lead was shrunk by accel: %.2f\n", lead);
            return false;
        }
    }

    // 2. Fast negative flick acceleration (speed < 0, accel < 0) must also NOT record brake.
    {
        std::vector<std::pair<uint64_t, int32_t>> reports;
        uint64_t t = 500000;
        DrawAheadHand hand {};
        for (int i = 0; i < 16; ++i)
        {
            const int32_t dx = -(1 + i);
            reports.emplace_back(t, dx);
            t += 1000;
            auto rev = makeSeries(reports);
            observeDrawAhead(hand, rev.data(), rev.size());
        }
        if (!(hand.x.speed < 0.0) || !(hand.x.accel < 0.0) || hand.x.brake != 0.0)
        {
            std::fprintf(stderr, "negative flick poisoned brake: speed=%.1f accel=%.1f brake=%.2f\n", hand.x.speed,
                         hand.x.accel, hand.x.brake);
            return false;
        }
    }

    // 3. Negative-speed deceleration (speed < 0, accel > 0 -> -side * accel > 0) MUST confirm brake after 2 fits.
    {
        std::vector<std::pair<uint64_t, int32_t>> reports;
        uint64_t t = 600000;
        DrawAheadHand hand {};
        for (int i = 0; i < 20; ++i)
        {
            const int32_t dx = -std::max(0, 10 - i / 2);
            reports.emplace_back(t, dx);
            t += 1000;
            auto rev = makeSeries(reports);
            observeDrawAhead(hand, rev.data(), rev.size());
        }
        if (hand.x.brake <= 0.0)
        {
            std::fprintf(stderr, "expected negative-speed deceleration to confirm brake, got %.2f\n", hand.x.brake);
            return false;
        }
        const double lead = predictDrawAheadAxis(hand.x, 0.0, 0.025, 0.0, 200.0);
        if (lead > 1e-6)
        {
            std::fprintf(stderr, "negative decelerating hand overshot past zero: %.2f\n", lead);
            return false;
        }
    }

    // 4. Two-fit confirmation rule: a single delayed/decelerating fit must NOT set brake.
    {
        std::vector<std::pair<uint64_t, int32_t>> reports;
        uint64_t t = 700000;
        DrawAheadHand hand {};
        for (int i = 0; i < 12; ++i)
        {
            reports.emplace_back(t, 8);
            t += 1000;
        }
        auto rev = makeSeries(reports);
        observeDrawAhead(hand, rev.data(), rev.size());
        // Single sudden drop in the latest report.
        reports.emplace_back(t, 0);
        rev = makeSeries(reports);
        observeDrawAhead(hand, rev.data(), rev.size());
        if (!(hand.x.accel < 0.0))
        {
            std::fprintf(stderr, "expected single drop fit to show negative accel, got %.1f\n", hand.x.accel);
            return false;
        }
        if (hand.x.brake != 0.0)
        {
            std::fprintf(stderr, "single decelerating fit bypassed two-fit confirmation: brake=%.2f\n", hand.x.brake);
            return false;
        }
    }
    return true;
}

} // namespace

int main()
{
    if (!testSteadyTurnAndLead())
        return 1;
    if (!testBrakingAndNoReversalOvershoot())
        return 1;
    if (!testWholeCountNoiseSuppression())
        return 1;
    if (!testFlickAccelerationDoesNotPoisonBrake())
        return 1;
    std::printf("test_draw_ahead: ALL PASSED\n");
    return 0;
}
