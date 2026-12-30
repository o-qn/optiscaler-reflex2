#include "reflex2/draw_ahead.h"

#include <cmath>
#include <cstdio>
#include <tuple>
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
        if (hand.x.brake > 1.0)
        {
            std::fprintf(stderr, "flick acceleration poisoned brake memory: brake=%.6f\n", hand.x.brake);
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
        if (hand.x.brake > 1.0)
        {
            std::fprintf(stderr, "post-flick steady cruise poisoned brake memory: brake=%.6f\n", hand.x.brake);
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
        if (!(hand.x.speed < 0.0) || !(hand.x.accel < 0.0) || hand.x.brake > 1.0)
        {
            std::fprintf(stderr, "negative flick poisoned brake: speed=%.1f accel=%.1f brake=%.6f\n", hand.x.speed,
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
        if (hand.x.brake > 1.0)
        {
            std::fprintf(stderr, "single decelerating fit bypassed two-fit confirmation: brake=%.6f\n", hand.x.brake);
            return false;
        }
    }
    return true;
}

std::vector<MouseSample> makeSeriesXY(const std::vector<std::tuple<uint64_t, int32_t, int32_t>>& reports)
{
    std::vector<MouseSample> out;
    int64_t totalX = 0;
    int64_t totalY = 0;
    uint64_t travelX = 0;
    uint64_t travelY = 0;
    for (const auto& [ts, dx, dy] : reports)
    {
        totalX += dx;
        totalY += dy;
        travelX += static_cast<uint64_t>(std::abs(dx));
        travelY += static_cast<uint64_t>(std::abs(dy));
        MouseSample s {};
        s.dx = dx;
        s.dy = dy;
        s.timestampUs = ts;
        s.totalX = totalX;
        s.totalY = totalY;
        s.travelX = travelX;
        s.travelY = travelY;
        out.push_back(s);
    }
    return std::vector<MouseSample>(out.rbegin(), out.rend());
}

bool testVerticalAxisDrawAhead()
{
    // Steady vertical pitch pan (-3 counts/ms = -3000 counts/s) followed by deceleration.
    std::vector<std::tuple<uint64_t, int32_t, int32_t>> reports;
    uint64_t t = 800000;
    DrawAheadHand hand {};
    for (int i = 0; i < 16; ++i)
    {
        reports.emplace_back(t, 0, -3);
        t += 1000;
    }
    auto rev = makeSeriesXY(reports);
    observeDrawAhead(hand, rev.data(), rev.size());
    if (std::fabs(hand.y.speed - (-3000.0)) > 200.0 || std::fabs(hand.x.speed) > 1e-6)
    {
        std::fprintf(stderr, "Y-axis steady speed mismatch: x=%.1f y=%.1f\n", hand.x.speed, hand.y.speed);
        return false;
    }
    const double leadY = predictDrawAheadAxis(hand.y, 0.0, 0.015, 20.0, 200.0);
    if (leadY > -30.0 || leadY < -60.0)
    {
        std::fprintf(stderr, "Y-axis steady lead out of range: %.2f\n", leadY);
        return false;
    }

    // Decelerating vertical motion confirms brake on Y without overshooting zero.
    reports.clear();
    hand = DrawAheadHand {};
    for (int i = 0; i < 20; ++i)
    {
        const int32_t dy = -std::max(0, 10 - i / 2);
        reports.emplace_back(t, 0, dy);
        t += 1000;
        rev = makeSeriesXY(reports);
        observeDrawAhead(hand, rev.data(), rev.size());
    }
    if (hand.y.brake <= 0.0 || predictDrawAheadAxis(hand.y, 0.0, 0.025, 0.0, 200.0) > 1e-6)
    {
        std::fprintf(stderr, "Y-axis braking check failed: brake=%.1f\n", hand.y.brake);
        return false;
    }
    return true;
}

bool testHighPollingRate4kAnd8kHz()
{
    // 8000 Hz (125 us spacing) steady turn: 1 count per packet = 8000 counts/s.
    // All 8 kHz packets must be preserved (not thinned by an overly wide burst filter).
    {
        std::vector<std::pair<uint64_t, int32_t>> reports;
        uint64_t t = 1000000;
        for (int i = 0; i < 100; ++i)
        {
            reports.emplace_back(t, 1);
            t += 125;
        }
        auto rev = makeSeries(reports);
        DrawAheadHand hand {};
        observeDrawAhead(hand, rev.data(), rev.size());
        if (std::fabs(hand.x.speed - 8000.0) > 400.0)
        {
            std::fprintf(stderr, "8 kHz steady speed mismatch: got %.1f expected ~8000\n", hand.x.speed);
            return false;
        }
        if (hand.intervalSec < 0.00010 || hand.intervalSec > 0.00016)
        {
            std::fprintf(stderr, "8 kHz intervalSec distorted (packets dropped?): got %.6f s\n", hand.intervalSec);
            return false;
        }
    }

    // 4000 Hz (250 us spacing) steady turn: 2 counts per packet = 8000 counts/s.
    {
        std::vector<std::pair<uint64_t, int32_t>> reports;
        uint64_t t = 2000000;
        for (int i = 0; i < 60; ++i)
        {
            reports.emplace_back(t, 2);
            t += 250;
        }
        auto rev = makeSeries(reports);
        DrawAheadHand hand {};
        observeDrawAhead(hand, rev.data(), rev.size());
        if (std::fabs(hand.x.speed - 8000.0) > 400.0 || hand.intervalSec < 0.00020 || hand.intervalSec > 0.00030)
        {
            std::fprintf(stderr, "4 kHz speed/interval mismatch: speed=%.1f interval=%.6f\n", hand.x.speed,
                         hand.intervalSec);
            return false;
        }
    }

    // OS burst-stamped packets (< 50 us apart) are still coalesced without dividing by near-zero dt.
    {
        std::vector<std::pair<uint64_t, int32_t>> reports;
        uint64_t t = 3000000;
        for (int i = 0; i < 12; ++i)
        {
            reports.emplace_back(t, 2);
            reports.emplace_back(t + 10, 2); // 10 us burst pair -> 4 counts per ms total
            t += 1000;
        }
        auto rev = makeSeries(reports);
        DrawAheadHand hand {};
        observeDrawAhead(hand, rev.data(), rev.size());
        if (std::fabs(hand.x.speed - 4000.0) > 400.0)
        {
            std::fprintf(stderr, "OS burst-coalescing speed mismatch: got %.1f expected ~4000\n", hand.x.speed);
            return false;
        }
    }
    return true;
}

bool testBoundedSlewSettle()
{
    // Positive lead unwinds smoothly in bounded steps (never dumps all 100 counts in one step).
    int64_t leadPos = 100;
    int64_t totalApplied = 0;
    int steps = 0;
    while (leadPos != 0)
    {
        const int32_t delta = stepDrawAheadSettleAxis(leadPos, 15);
        if (delta >= 0 || std::abs(delta) > 15 || leadPos < 0)
        {
            std::fprintf(stderr, "bounded settle positive step invalid: delta=%d rem=%lld\n", delta,
                         static_cast<long long>(leadPos));
            return false;
        }
        totalApplied += delta;
        ++steps;
        if (steps > 20)
            return false;
    }
    if (totalApplied != -100 || steps != 7)
    {
        std::fprintf(stderr, "bounded settle positive convergence mismatch: applied=%lld steps=%d\n",
                     static_cast<long long>(totalApplied), steps);
        return false;
    }

    // Negative lead mirrors cleanly.
    int64_t leadNeg = -45;
    int64_t totalNeg = 0;
    while (leadNeg != 0)
    {
        const int32_t delta = stepDrawAheadSettleAxis(leadNeg, 20);
        if (delta <= 0 || delta > 20 || leadNeg > 0)
        {
            std::fprintf(stderr, "bounded settle negative step invalid: delta=%d rem=%lld\n", delta,
                         static_cast<long long>(leadNeg));
            return false;
        }
        totalNeg += delta;
    }
    if (totalNeg != 45 || stepDrawAheadSettleAxis(leadNeg, 20) != 0)
    {
        std::fprintf(stderr, "bounded settle negative convergence mismatch: applied=%lld\n",
                     static_cast<long long>(totalNeg));
        return false;
    }

    // Timed settle: 16 ms @ 180 deg/s with 0.06 deg/count -> 48 counts max per frame;
    // 120 counts unwinds in 3 frames (48, 48, 24), never a single 120-count snap.
    int64_t leadTimed = 120;
    const int32_t d1 = stepDrawAheadSettleAxisTimed(leadTimed, 0.016, 180.0, 0.06);
    const int32_t d2 = stepDrawAheadSettleAxisTimed(leadTimed, 0.016, 180.0, 0.06);
    const int32_t d3 = stepDrawAheadSettleAxisTimed(leadTimed, 0.016, 180.0, 0.06);
    if (d1 != -48 || d2 != -48 || d3 != -24 || leadTimed != 0)
    {
        std::fprintf(stderr, "timed settle mismatch: d=(%d,%d,%d) rem=%lld\n", d1, d2, d3,
                     static_cast<long long>(leadTimed));
        return false;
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
    if (!testVerticalAxisDrawAhead())
        return 1;
    if (!testHighPollingRate4kAnd8kHz())
        return 1;
    if (!testBoundedSlewSettle())
        return 1;
    std::printf("test_draw_ahead: ALL PASSED\n");
    return 0;
}
