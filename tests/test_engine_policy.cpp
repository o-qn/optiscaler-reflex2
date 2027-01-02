#include "reflex2/camera_tracker.h"
#include "reflex2/engine_policy.h"
#include "reflex2/fg_cadence.h"
#include "reflex2/math.h"
#include "reflex2/temporal_hud.h"

#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>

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

void testSnapshotFreshnessAndFallback()
{
    constexpr uint64_t t0 = 1000000ull;

    // Exact match: valid within 500ms window, rejected when stale or mismatched frameId.
    CHECK(isSnapshotExactFresh(true, 42u, 42u, t0, t0 + 16000ull));
    CHECK(isSnapshotExactFresh(true, 42u, 42u, t0, t0 + kStreamlineFreshWindowUs));
    CHECK(!isSnapshotExactFresh(true, 42u, 42u, t0, t0 + kStreamlineFreshWindowUs + 1ull));
    CHECK(!isSnapshotExactFresh(true, 41u, 42u, t0, t0 + 1000ull));
    CHECK(!isSnapshotExactFresh(false, 42u, 42u, t0, t0 + 1000ull));
    CHECK(!isSnapshotExactFresh(true, 42u, 42u, 0ull, t0));

    // Fallback: requires frame distance <= 1 AND age <= 100ms.
    CHECK(isSnapshotFallbackFresh(true, 41u, 42u, t0, t0 + 16000ull));
    CHECK(isSnapshotFallbackFresh(true, 42u, 42u, t0, t0 + kSnapshotFallbackMaxAgeUs));
    CHECK(isSnapshotFallbackFresh(true, 43u, 42u, t0, t0 + 50000ull));

    // >1 frame distance rejected even when 1ms old.
    CHECK(!isSnapshotFallbackFresh(true, 40u, 42u, t0, t0 + 1000ull));
    CHECK(!isSnapshotFallbackFresh(true, 44u, 42u, t0, t0 + 1000ull));

    // >100ms old rejected even when same frameId.
    CHECK(!isSnapshotFallbackFresh(true, 42u, 42u, t0, t0 + kSnapshotFallbackMaxAgeUs + 1ull));
    CHECK(!isSnapshotFallbackFresh(true, 41u, 42u, t0, t0 + 250000ull));

    // Clock rollback / invalid / zero timestamp rejected.
    CHECK(!isSnapshotFallbackFresh(true, 42u, 42u, t0 + 100ull, t0));
    CHECK(!isSnapshotFallbackFresh(false, 42u, 42u, t0, t0 + 1000ull));
    CHECK(!isSnapshotFallbackFresh(true, 42u, 42u, 0ull, t0));
}

void testLiveDepthAndHudlessPolicy()
{
    constexpr uint32_t kValidUntilPresent = 1u;
    constexpr uint32_t kOnlyValidNow = 0u;
    constexpr uint32_t kValidUntilEvaluate = 2u;

    // Valid 1x live depth matching frameId.
    CHECK(isLiveDepthEligible(false, 1u, false, true, false, true, 10u, 10u, kValidUntilPresent, kValidUntilPresent,
                              true, true));
    // Valid persistent one-time eValidUntilPresent tag across later frames.
    CHECK(isLiveDepthEligible(false, 1u, false, true, true, true, 1u, 500u, kValidUntilPresent, kValidUntilPresent,
                              true, true));
    // Rejected if non-persistent and frameId mismatches.
    CHECK(!isLiveDepthEligible(false, 1u, false, true, false, true, 9u, 10u, kValidUntilPresent, kValidUntilPresent,
                               true, true));
    // Rejected if lifecycle != eValidUntilPresent.
    CHECK(!isLiveDepthEligible(false, 1u, false, true, false, true, 10u, 10u, kOnlyValidNow, kValidUntilPresent, true,
                               true));
    CHECK(!isLiveDepthEligible(false, 1u, false, true, false, true, 10u, 10u, kValidUntilEvaluate, kValidUntilPresent,
                               true, true));
    // Rejected if state unsafe or format non-SRV-able (e.g. typed D32_FLOAT).
    CHECK(!isLiveDepthEligible(false, 1u, false, true, false, true, 10u, 10u, kValidUntilPresent, kValidUntilPresent,
                               false, true));
    CHECK(!isLiveDepthEligible(false, 1u, false, true, false, true, 10u, 10u, kValidUntilPresent, kValidUntilPresent,
                               true, false));
    // Rejected under FG or Universal mode.
    CHECK(!isLiveDepthEligible(false, 2u, false, true, false, true, 10u, 10u, kValidUntilPresent, kValidUntilPresent,
                               true, true));
    CHECK(!isLiveDepthEligible(false, 1u, true, true, false, true, 10u, 10u, kValidUntilPresent, kValidUntilPresent,
                               true, true));
    CHECK(!isLiveDepthEligible(true, 1u, false, true, false, true, 10u, 10u, kValidUntilPresent, kValidUntilPresent,
                               true, true));

    // Early HUD-less snapshot guard (#83.3): never snapshot eValidUntilPresent early.
    CHECK(!shouldSnapshotHudlessEarly(true, kValidUntilPresent, kValidUntilPresent));
    CHECK(shouldSnapshotHudlessEarly(true, kOnlyValidNow, kValidUntilPresent));
    CHECK(shouldSnapshotHudlessEarly(true, kValidUntilEvaluate, kValidUntilPresent));
    CHECK(!shouldSnapshotHudlessEarly(false, kOnlyValidNow, kValidUntilPresent));

    // HUD-less expiry: per-frame tags expire after >8 frames; persistent eValidUntilPresent never expires.
    CHECK(!shouldExpireTaggedHudless(false, true, 10u, 18u));
    CHECK(shouldExpireTaggedHudless(false, true, 10u, 19u));
    CHECK(!shouldExpireTaggedHudless(true, true, 1u, 10000u));
}

void testLegacyTagResolution()
{
    constexpr uint32_t kValidUntilPresent = 1u;
    constexpr uint32_t kOnlyValidNow = 0u;

    // Explicit frameId always stamps directly, never pending or persistent.
    {
        const LegacyTagResolution r =
            resolveLegacyTagFrame(55u, kValidUntilPresent, kValidUntilPresent, true, 54u, true);
        CHECK(r.stampNow);
        CHECK(r.snapFrameId == 55u);
        CHECK(!r.markPending);
        CHECK(!r.markPersistent);
    }

    // Legacy frameId == 0 before any constants arrived: defer as pending.
    {
        const LegacyTagResolution r = resolveLegacyTagFrame(0u, kOnlyValidNow, kValidUntilPresent, false, 0u, false);
        CHECK(!r.stampNow);
        CHECK(r.markPending);
        CHECK(!r.markPersistent);
    }

    // Legacy frameId == 0 called before slSetConstants(N) while N-1 is ALREADY snapshotted:
    // MUST NOT overwrite N-1; mark pending for next constants frame!
    {
        const LegacyTagResolution r = resolveLegacyTagFrame(0u, kOnlyValidNow, kValidUntilPresent, true, 9u, true);
        CHECK(!r.stampNow);
        CHECK(r.snapFrameId == 0u);
        CHECK(r.markPending);
        CHECK(!r.markPersistent);
    }

    // Legacy frameId == 0 called after slSetConstants(N) when N is NOT yet snapshotted: safe to stamp N.
    {
        const LegacyTagResolution r = resolveLegacyTagFrame(0u, kOnlyValidNow, kValidUntilPresent, true, 10u, false);
        CHECK(r.stampNow);
        CHECK(r.snapFrameId == 10u);
        CHECK(!r.markPending);
        CHECK(!r.markPersistent);
    }

    // One-time legacy slSetTag(frameId == 0, eValidUntilPresent): marked persistent.
    {
        const LegacyTagResolution r = resolveLegacyTagFrame(0u, kValidUntilPresent, kValidUntilPresent, true, 1u, true);
        CHECK(r.markPersistent);
        CHECK(r.markPending);
        CHECK(!r.stampNow);
    }
}

void testUniversalFrameRingAndFgSkip()
{
    UpscalerFrameState ring[4] {};
    constexpr uint64_t t0 = 5000000ull;

    // Empty ring has no fresh frames.
    CHECK(!hasFreshUpscalerFrame(ring, t0));

    // Pipelined DX12: onUpscalerInputs(10) and onUpscalerInputs(11) run before onBeforePresent(10).
    ring[10u % 4u].valid = true;
    ring[10u % 4u].cam = math::buildViewSpaceCamera(10u, 1.0f, 16.0f / 9.0f, 0.1f, 1000.0f, true, t0);
    ring[10u % 4u].anchorMouseX = 100;
    ring[10u % 4u].hasAnchor = true;

    ring[11u % 4u].valid = true;
    ring[11u % 4u].cam = math::buildViewSpaceCamera(11u, 1.0f, 16.0f / 9.0f, 0.1f, 1000.0f, true, t0 + 8000ull);
    ring[11u % 4u].anchorMouseX = 200;
    ring[11u % 4u].hasAnchor = true;

    bool exact = false;
    bool alreadyPresented = false;
    // Present 10 MUST select frame 10, NEVER frame 11.
    const int slot10 = selectUpscalerFrameSlot(ring, 11u % 4u, 10u, t0 + 16000ull, exact, alreadyPresented);
    CHECK(slot10 == static_cast<int>(10u % 4u));
    CHECK(exact);
    CHECK(!alreadyPresented);
    CHECK(ring[slot10].anchorMouseX == 100);
    ring[slot10].presented = true;

    // Present 11 selects frame 11.
    const int slot11 = selectUpscalerFrameSlot(ring, 11u % 4u, 11u, t0 + 24000ull, exact, alreadyPresented);
    CHECK(slot11 == static_cast<int>(11u % 4u));
    CHECK(exact);
    CHECK(!alreadyPresented);
    CHECK(ring[slot11].anchorMouseX == 200);
    ring[slot11].presented = true;

    // Staleness expiry: after >500ms, ring is expired so Auto mode is not hijacked.
    CHECK(!hasFreshUpscalerFrame(ring, t0 + 8000ull + kStreamlineFreshWindowUs + 1ull));
    const int staleSlot = selectUpscalerFrameSlot(ring, 11u % 4u, 11u, t0 + 8000ull + kStreamlineFreshWindowUs + 1ull,
                                                  exact, alreadyPresented);
    CHECK(staleSlot == -1);

    // Disjoint / zero frameId domain: FIFO picks oldest unpresented first (10 then 11).
    ring[10u % 4u].presented = false;
    ring[11u % 4u].presented = false;
    const int fifo1 = selectUpscalerFrameSlot(ring, 11u % 4u, 0u, t0 + 16000ull, exact, alreadyPresented);
    CHECK(fifo1 == static_cast<int>(10u % 4u));
    CHECK(!alreadyPresented);
    ring[fifo1].presented = true;

    const int fifo2 = selectUpscalerFrameSlot(ring, 11u % 4u, 0u, t0 + 24000ull, exact, alreadyPresented);
    CHECK(fifo2 == static_cast<int>(11u % 4u));
    CHECK(!alreadyPresented);
    ring[fifo2].presented = true;

    // Duplicate present when all fresh entries are already presented reports alreadyPresented = true.
    const int dup = selectUpscalerFrameSlot(ring, 11u % 4u, 0u, t0 + 26000ull, exact, alreadyPresented);
    CHECK(dup == static_cast<int>(11u % 4u));
    CHECK(alreadyPresented);

    // Small-offset domain (e.g. DX11 evalCounter=1 vs swapchain _frameCounter=5 after splash screens):
    // MUST NOT return -1; falls through to FIFO and picks unpresented upscaler frame 1.
    UpscalerFrameState offsetRing[4] {};
    offsetRing[1u % 4u].valid = true;
    offsetRing[1u % 4u].cam = math::buildViewSpaceCamera(1u, 1.0f, 16.0f / 9.0f, 0.1f, 1000.0f, true, t0);
    offsetRing[1u % 4u].anchorMouseX = 55;
    offsetRing[1u % 4u].hasAnchor = true;
    const int offsetSlot = selectUpscalerFrameSlot(offsetRing, 1u % 4u, 5u, t0 + 8000ull, exact, alreadyPresented);
    CHECK(offsetSlot == static_cast<int>(1u % 4u));
    CHECK(!exact);
    CHECK(!alreadyPresented);
    CHECK(offsetRing[offsetSlot].anchorMouseX == 55);

    // Universal 2x FG: upscaler submits frame 100; Present 1 (_frameCounter=100) is generated and skipped
    // without marking presented=true; Present 2 (_frameCounter=101, real frame) misses exact 101 and
    // MUST fall through to unpresented slot 100 so cadenceFrameId stays 100 and warps the real frame.
    UpscalerFrameState fgRing[4] {};
    fgRing[100u % 4u].valid = true;
    fgRing[100u % 4u].cam = math::buildViewSpaceCamera(100u, 1.0f, 16.0f / 9.0f, 0.1f, 1000.0f, true, t0);
    fgRing[100u % 4u].hasAnchor = true;
    const int fgGen = selectUpscalerFrameSlot(fgRing, 100u % 4u, 100u, t0 + 4000ull, exact, alreadyPresented);
    CHECK(fgGen == static_cast<int>(100u % 4u));
    CHECK(exact);
    CHECK(!alreadyPresented);
    // Generated frame skipped -> fgRing[fgGen].presented remains false.
    const int fgReal = selectUpscalerFrameSlot(fgRing, 100u % 4u, 101u, t0 + 12000ull, exact, alreadyPresented);
    CHECK(fgReal == static_cast<int>(100u % 4u));
    CHECK(!exact);
    CHECK(!alreadyPresented);
    CHECK(fgRing[fgReal].cam.frameId == 100u);
    fgRing[fgReal].presented = true;

    // Menu/pipelined drift after an exact match: upscaler submits 101 while Present jumps to 103 ->
    // still selects unpresented slot 101 instead of permanently blacking out.
    fgRing[101u % 4u].valid = true;
    fgRing[101u % 4u].cam = math::buildViewSpaceCamera(101u, 1.0f, 16.0f / 9.0f, 0.1f, 1000.0f, true, t0 + 20000ull);
    fgRing[101u % 4u].hasAnchor = true;
    const int drifted = selectUpscalerFrameSlot(fgRing, 101u % 4u, 103u, t0 + 28000ull, exact, alreadyPresented);
    CHECK(drifted == static_cast<int>(101u % 4u));
    CHECK(!alreadyPresented);

    // Universal FG skip policy: never warp generated/duplicate/unconfirmed host-FG frames.
    CHECK(!shouldSkipUniversalFgPresent(false, 1u, false, true, false, false));
    CHECK(shouldSkipUniversalFgPresent(false, 2u, true, true, false, false));  // generated
    CHECK(shouldSkipUniversalFgPresent(true, 1u, false, false, false, false)); // unconfirmed host FG
    CHECK(shouldSkipUniversalFgPresent(true, 2u, false, false, false, false)); // unsteady host FG
    CHECK(shouldSkipUniversalFgPresent(true, 2u, false, true, false, true));   // duplicate present under FG
    CHECK(shouldSkipUniversalFgPresent(false, 1u, false, true, true, false));  // overflow
    CHECK(!shouldSkipUniversalFgPresent(true, 2u, false, true, false, false)); // steady real frame under FG
}

void testShiftedTargetFrameId()
{
    const ShiftedTargetResult zero = resolveShiftedTargetFrameId(100u, 0);
    CHECK(!zero.shouldSkip && zero.targetFrameId == 100u);

    const ShiftedTargetResult plus = resolveShiftedTargetFrameId(100u, +1);
    CHECK(!plus.shouldSkip && plus.targetFrameId == 101u);

    const ShiftedTargetResult minus = resolveShiftedTargetFrameId(100u, -1);
    CHECK(!minus.shouldSkip && minus.targetFrameId == 99u);

    const ShiftedTargetResult underflow = resolveShiftedTargetFrameId(0u, -1);
    CHECK(underflow.shouldSkip);
}

void testDrawAheadReversalAndReachSmoothing()
{
    // Unidirectional right turn with Draw Ahead lead active:
    // anchor physical = 100, lead = +60 -> anchorMouse = 160; target physical = 180 (travel +80).
    // Even though outDx = 180 - 160 = +20 < trv (80), physical net delta is 180 - 100 = +80 == trv (80).
    // Physical reversal scale MUST stay 1.0 (never falsely trip 0.35x!).
    const float uniScale = computePhysicalReversalScale(180, 0, 180u, 0u, 100, 0, 100u, 0u);
    CHECK(std::fabs(uniScale - 1.0f) < 1e-5f);

    // Real physical reversal: moved +50 then -40 -> net +10, travel 90 -> clamped to 0.35.
    const float revScale = computePhysicalReversalScale(110, 0, 190u, 0u, 100, 0, 100u, 0u);
    CHECK(std::fabs(revScale - 0.35f) < 1e-5f);

    // Partial reversal: moved +60 then -20 -> net +40, travel 80 -> 0.50.
    const float halfScale = computePhysicalReversalScale(140, 0, 180u, 0u, 100, 0, 100u, 0u);
    CHECK(std::fabs(halfScale - 0.50f) < 1e-5f);

    // R2: small tremor/wobble (trv <= 24 or trv - net <= 12) returns 1.0f without single-frame 0.35 snap.
    struct ReversalCase
    {
        int64_t targetX;
        uint64_t targetTravelX;
        float expected;
    };
    const ReversalCase wobbleCases[] = {
        { 100, 106u, 1.0f },  // trv=6, net=0
        { 102, 112u, 1.0f },  // trv=12, net=2
        { 104, 124u, 1.0f },  // trv=24, net=4 (at kReversalMinTravelCounts boundary)
        { 113, 125u, 1.0f },  // trv=25, net=13 (trv - net == 12, at kReversalDeadzoneCounts boundary)
        { 110, 130u, 0.35f }, // trv=30 > 24, trv - net = 20 > 12 -> clamped to 0.35f
        { 110, 90u, 1.0f },   // travel underflow guard
    };
    for (const ReversalCase& tc : wobbleCases)
    {
        const float got = computePhysicalReversalScale(tc.targetX, 0, tc.targetTravelX, 0u, 100, 0, 100u, 0u);
        CHECK(std::fabs(got - tc.expected) < 1e-5f);
    }

    // R2: smoothReversalScale damps 1.00 -> 0.35 whip on frame 1 (~0.7725), approaches 0.35 over
    // sustained whips, and recovers gently to 1.0f with boundary/non-finite clamping.
    const float whip1 = smoothReversalScale(1.0f, 0.35f);
    CHECK(std::fabs(whip1 - 0.7725f) < 1e-4f);
    float sustained = 1.0f;
    for (int i = 0; i < 20; ++i)
    {
        const float next = smoothReversalScale(sustained, 0.35f);
        CHECK(next <= sustained && next >= 0.35f);
        sustained = next;
    }
    CHECK(sustained < 0.36f);

    const float rec1 = smoothReversalScale(0.35f, 1.0f);
    CHECK(std::fabs(rec1 - 0.467f) < 1e-3f);
    float recovered = 0.35f;
    for (int i = 0; i < 40; ++i)
        recovered = smoothReversalScale(recovered, 1.0f);
    CHECK(recovered == 1.0f);

    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float pinf = std::numeric_limits<float>::infinity();
    CHECK(smoothReversalScale(qnan, qnan) == 1.0f);
    CHECK(std::fabs(smoothReversalScale(0.10f, 2.0f) - (0.35f * 0.82f + 1.0f * 0.18f)) < 1e-4f);
    CHECK(std::fabs(smoothReversalScale(pinf, 0.35f) - 0.7725f) < 1e-4f);

    // Smooth reachSec: initializes on first sample and damps 30 FPS @ 4x FG sawtooth (50ms..75ms).
    float ema = smoothDrawAheadReachSec(0.0f, 50.0f, true);
    CHECK(std::fabs(ema - 0.050f) < 1e-5f);
    // Feed alternating 50, 58.3, 66.7, 75ms cycles and verify single-step jump is damped well below raw 25ms jump.
    float minVal = 1.0f;
    float maxVal = 0.0f;
    const float cycleMs[4] = { 50.0f, 58.33f, 66.67f, 75.0f };
    for (int i = 0; i < 40; ++i)
    {
        ema = smoothDrawAheadReachSec(ema, cycleMs[i % 4], true);
        if (i >= 20)
        {
            minVal = std::min(minVal, ema);
            maxVal = std::max(maxVal, ema);
        }
    }
    const float rippleMs = (maxVal - minVal) * 1000.0f;
    CHECK(rippleMs < 6.0f); // damped far below 25ms raw sawtooth
    CHECK(ema > 0.055f && ema < 0.070f);
}

void testOrbitPivotPolicy()
{
    WarpConfig cfg {};
    cfg.thirdPersonCharMask = false;
    cfg.thirdPersonPivotMeters = 2.8f;

    // Manual pivot works even without charMaskActive (e.g. under FG) and forwards lateral offset in Streamline mode.
    const OrbitPivotParams manualSl = resolveOrbitPivot(cfg, false, 10u, 3.1f, -0.65f);
    CHECK(std::fabs(manualSl.orbitMeters - 2.8f) < 1e-5f);
    CHECK(std::fabs(manualSl.lateralMeters - (-0.65f)) < 1e-5f);

    // Manual pivot works in Universal mode too, with zero lateral offset.
    const OrbitPivotParams manualUniv = resolveOrbitPivot(cfg, true, 10u, 3.1f, -0.65f);
    CHECK(std::fabs(manualUniv.orbitMeters - 2.8f) < 1e-5f);
    CHECK(std::fabs(manualUniv.lateralMeters) < 1e-6f);

    // Auto pivot off when thirdPersonCharMask is false.
    cfg.thirdPersonPivotMeters = 0.0f;
    const OrbitPivotParams autoOff = resolveOrbitPivot(cfg, false, 10u, 3.1f, -0.65f);
    CHECK(autoOff.orbitMeters == 0.0f && autoOff.lateralMeters == 0.0f);

    // Auto pivot enabled when thirdPersonCharMask is true and >=5 samples in Streamline mode.
    cfg.thirdPersonCharMask = true;
    const OrbitPivotParams autoOn = resolveOrbitPivot(cfg, false, 5u, 3.1f, -0.65f);
    CHECK(std::fabs(autoOn.orbitMeters - 3.1f) < 1e-5f);
    CHECK(std::fabs(autoOn.lateralMeters - (-0.65f)) < 1e-5f);

    // Auto pivot caps extreme estimated distance at kMaxAutoOrbitPivotMeters (5.0m) and lateral at +-1.2m,
    // while explicit manual thirdPersonPivotMeters remains uncapped.
    const OrbitPivotParams autoCapped = resolveOrbitPivot(cfg, false, 10u, 11.95f, 1.8f);
    CHECK(std::fabs(autoCapped.orbitMeters - kMaxAutoOrbitPivotMeters) < 1e-5f);
    CHECK(std::fabs(autoCapped.lateralMeters - kMaxAutoOrbitLateralMeters) < 1e-5f);
    cfg.thirdPersonPivotMeters = 7.5f;
    const OrbitPivotParams manualLarge = resolveOrbitPivot(cfg, false, 10u, 11.95f, -1.8f);
    CHECK(std::fabs(manualLarge.orbitMeters - 7.5f) < 1e-5f);
    CHECK(std::fabs(manualLarge.lateralMeters - (-kMaxAutoOrbitLateralMeters)) < 1e-5f);

    // smoothOrbitPivot initializes immediately on first lock, damps step changes smoothly, and decays cleanly to 0.
    OrbitPivotParams sm = smoothOrbitPivot({}, { 2.4f, 0.5f }, false);
    CHECK(std::fabs(sm.orbitMeters - 2.4f) < 1e-5f && std::fabs(sm.lateralMeters - 0.5f) < 1e-5f);
    const OrbitPivotParams smStep = smoothOrbitPivot(sm, { 5.0f, -0.5f }, false);
    CHECK(smStep.orbitMeters > 2.5f && smStep.orbitMeters < 3.0f);
    CHECK(smStep.lateralMeters < 0.5f && smStep.lateralMeters > 0.2f);
    OrbitPivotParams decaying = sm;
    for (int i = 0; i < 40; ++i)
        decaying = smoothOrbitPivot(decaying, {}, false);
    CHECK(decaying.orbitMeters == 0.0f && decaying.lateralMeters == 0.0f);

    // Verify lateral offset actually shifts orbit eye offset on yaw.
    const Vec3 srcFwd { 0.0f, 0.0f, 1.0f };
    const Vec3 srcRight { 1.0f, 0.0f, 0.0f };
    const Vec3 srcUp { 0.0f, 1.0f, 0.0f };
    Vec3 dstRight {}, dstUp {}, dstFwd {};
    math::rotateCameraBasis(srcRight, srcUp, srcFwd, math::degToRad(10.0f), 0.0f, dstRight, dstUp, dstFwd);
    const Vec3 offNoLat = math::computeOrbitEyeOffset(srcFwd, dstFwd, autoOn.orbitMeters);
    const Vec3 offWithLat =
        math::computeOrbitEyeOffset(srcFwd, dstFwd, autoOn.orbitMeters, srcRight, dstRight, autoOn.lateralMeters);
    CHECK(math::vec3Length(math::vec3Sub(offWithLat, offNoLat)) > 0.10f);
}

void testSnapshotInFlightGuardAndVersion()
{
    CHECK(!isSnapshotSlotInFlight(0ull, 0ull, false));
    CHECK(isSnapshotSlotInFlight(10ull, 9ull, false));
    CHECK(!isSnapshotSlotInFlight(10ull, 10ull, false));
    CHECK(!isSnapshotSlotInFlight(10ull, 15ull, false));
    CHECK(isSnapshotSlotInFlight(10ull, 100ull, true)); // device removed

    CHECK(kVersionMajor == 0u);
    CHECK(kVersionMinor == 7u);
    CHECK(kVersionPatch == 3u);
    CHECK(std::strcmp(kVersionString, "0.7.3") == 0);

    CHECK(std::strcmp(inputAnchorPhaseName(InputAnchorPhase::SimStart), "simStart") == 0);
    CHECK(std::strcmp(inputAnchorPhaseName(InputAnchorPhase::SimEnd), "simEnd") == 0);
    CHECK(std::strcmp(inputAnchorPhaseName(InputAnchorPhase::PrevSimStart), "prevSimStart") == 0);
    CHECK(std::strcmp(inputAnchorPhaseName(InputAnchorPhase::PrevMidSimStart), "prevMidSimStart") == 0);
    CHECK(std::strcmp(inputAnchorPhaseName(InputAnchorPhase::Prev2SimStart), "prev2SimStart") == 0);

    WarpStatus st {};
    CHECK(std::fabs(st.fgWarpScale - 1.0f) < 1e-6f);
    CHECK(std::fabs(st.fgEffectiveMultiplier - 1.0f) < 1e-6f);
    CHECK(st.inputAnchorPhase == InputAnchorPhase::SimStart);
    CHECK(!st.inputAnchorPhaseLocked);
    CHECK(std::fabs(st.inputPhaseCorrStart) < 1e-6f);
    CHECK(std::fabs(st.inputPhaseCorrEnd) < 1e-6f);
    CHECK(std::fabs(st.inputPhaseCorrPrevStart) < 1e-6f);
}

void testTemporalHudRightHandedProjection()
{
    // Build a right-handed view-space projection (w_clip = -z_view, m[11] = -1).
    CameraConstants prev = math::buildViewSpaceCamera(1u, math::degToRad(60.0f), 16.0f / 9.0f, 0.1f, 1000.0f, true);
    prev.viewToClip.m[10] = -prev.viewToClip.m[10];
    prev.viewToClip.m[11] = -1.0f;
    CHECK(math::isRightHandedViewToClip(prev.viewToClip));

    CameraConstants cur = prev;
    cur.frameId = 2u;
    math::rotateCameraBasis(prev.right, prev.up, prev.fwd, math::degToRad(5.0f), 0.0f, cur.right, cur.up, cur.fwd);

    TemporalHudTracker hud;
    float mat32[32] {};
    const TemporalHudStep s1 = hud.prepareFrame(1u, prev, mat32);
    CHECK(s1.reset);
    const TemporalHudStep s2 = hud.prepareFrame(2u, cur, mat32);
    CHECK(!s2.reset && s2.hasTurn);

    // Center world point (0, 0, 10) in prev camera is at NDC (0, 0) in prev; after +5 deg right yaw,
    // cur sees it to the LEFT (negative NDC x). Mat[0..15] maps cur clip -> prev clip, so cur NDC (-tan(5)*f, 0)
    // should map back near prev NDC (0, 0).
    Mat4 toPrev {};
    std::memcpy(toPrev.m, mat32, sizeof(toPrev.m));
    const float fX = cur.viewToClip.m[0];
    const float curNdcX = -std::tan(math::degToRad(5.0f)) * fX;
    const float clipCur[4] = { curNdcX, 0.0f, 0.01f, 1.0f };
    float clipPrev[4] {};
    math::mat4TransformRowVec4(clipCur, toPrev, clipPrev);
    CHECK(std::fabs(clipPrev[3]) > 1e-4f);
    const float prevNdcX = clipPrev[0] / clipPrev[3];
    CHECK(std::fabs(prevNdcX) < 0.02f);
}

void testEffectiveWarpConfigNoDoubleFovScaling()
{
    // TLOU2-like narrow FOV: 73 deg hFOV and 1.274 rad (~73 deg) vFOV.
    CameraConstants cam = math::buildViewSpaceCamera(1u, 1.274f, 1.0f, 0.1f, 1000.0f, true);
    cam.viewToClip.m[0] = 1.0f / std::tan(math::degToRad(73.0f) * 0.5f);
    cam.viewToClip.m[5] = 1.0f / std::tan(1.274f * 0.5f);

    const float tanX = 1.0f / std::fabs(cam.viewToClip.m[0]);
    const float tanY = 1.0f / std::fabs(cam.viewToClip.m[5]);
    const float expectedFgEdgeCap =
        (std::min) (math::edgeBudgetAngleDeg(tanX, 0.06f), math::edgeBudgetAngleDeg(tanY, 0.06f));

    WarpConfig base {};
    base.maxAngleDeg = 20.0f;
    base.fovScaledMaxAngle = true;
    base.latencyReduction = 1.0f;

    // When fgEdgeCapDeg is tighter than userScaledCap (20 * 73/90 = 16.22 deg),
    // buildEffectiveWarpConfig sets fovScaledMaxAngle = false so effectiveMaxAngleDeg does not double-scale.
    const WarpConfig effFg = buildEffectiveWarpConfig(base, cam, true, 0.9f);
    CHECK(!effFg.fovScaledMaxAngle);
    CHECK(std::fabs(effFg.maxAngleDeg - expectedFgEdgeCap) < 1e-4f);
    CHECK(std::fabs(effFg.latencyReduction - 0.9f) < 1e-5f);
    const float ctCap = CameraTracker::effectiveMaxAngleDeg(cam, effFg, 1.0f);
    CHECK(std::fabs(ctCap - expectedFgEdgeCap) < 1e-4f);

    // When userScaledCap is tighter than fgEdgeCapDeg (e.g. maxAngleDeg = 2.0 -> 2.0 * 73/90 = 1.622 deg),
    // userScaledCap remains active and fovScaledMaxAngle stays true.
    WarpConfig tightUser = base;
    tightUser.maxAngleDeg = 2.0f;
    const WarpConfig effTight = buildEffectiveWarpConfig(tightUser, cam, true, 1.0f);
    CHECK(effTight.fovScaledMaxAngle);
    CHECK(std::fabs(effTight.maxAngleDeg - 2.0f) < 1e-4f);
    const float expectedUserScaled = 2.0f * (73.0f / 90.0f);
    CHECK(std::fabs(CameraTracker::effectiveMaxAngleDeg(cam, effTight, 1.0f) - expectedUserScaled) < 0.02f);

    // Non-FG leaves maxAngleDeg and fovScaledMaxAngle unchanged.
    const WarpConfig effNoFg = buildEffectiveWarpConfig(base, cam, false, 1.0f);
    CHECK(effNoFg.fovScaledMaxAngle);
    CHECK(std::fabs(effNoFg.maxAngleDeg - 20.0f) < 1e-5f);
}

void testRoundHalfAndSelectPhaseCalibrationCounts()
{
    constexpr int32_t kI32Max = (std::numeric_limits<int32_t>::max)();
    constexpr int32_t kI32Min = (std::numeric_limits<int32_t>::min)();

    struct RoundCase
    {
        int32_t a;
        int32_t b;
        int32_t expected;
    };
    const RoundCase roundCases[] = {
        { 1, 2, 2 },
        { 2, 3, 3 },
        { 0, 1, 1 },
        { -1, -2, -2 },
        { -2, -3, -3 },
        { 0, -1, -1 },
        { 3, -2, 1 },
        { -3, 2, -1 },
        { 5, -5, 0 },
        { kI32Max, kI32Max, kI32Max },
        { kI32Max, kI32Max - 1, kI32Max },
        { kI32Min, kI32Min, kI32Min },
        { kI32Min, kI32Min + 1, kI32Min },
    };
    for (const RoundCase& tc : roundCases)
        CHECK(roundHalfCountSum(tc.a, tc.b) == tc.expected);

    struct PhaseCase
    {
        InputAnchorPhase phase;
        bool hasStart;
        bool hasEnd;
        bool hasPrevStart;
        bool hasPrev2Start;
        int32_t expectedDx;
        int32_t expectedDy;
    };
    const PhaseCase phaseCases[] = {
        // Direct hits for all 5 phases
        { InputAnchorPhase::SimStart, true, true, true, true, 10, -10 },
        { InputAnchorPhase::SimEnd, true, true, true, true, 20, -20 },
        { InputAnchorPhase::PrevSimStart, true, true, true, true, 30, -30 },
        { InputAnchorPhase::PrevMidSimStart, true, true, true, true, 36,
          -36 }, // roundHalf(30, 41) = 36, (-30, -41) = -36
        { InputAnchorPhase::Prev2SimStart, true, true, true, true, 41, -41 },
        // Missing-marker fallbacks
        { InputAnchorPhase::PrevMidSimStart, true, true, true, false, 30, -30 },
        { InputAnchorPhase::PrevMidSimStart, true, true, false, true, 10, -10 },
        { InputAnchorPhase::PrevMidSimStart, false, true, false, false, 99, -99 },
        { InputAnchorPhase::Prev2SimStart, true, true, true, false, 30, -30 },
        { InputAnchorPhase::Prev2SimStart, true, true, false, false, 10, -10 },
        { InputAnchorPhase::Prev2SimStart, false, true, false, false, 99, -99 },
        { InputAnchorPhase::SimEnd, true, false, true, true, 10, -10 },
        { InputAnchorPhase::SimEnd, false, false, true, true, 99, -99 },
        { InputAnchorPhase::PrevSimStart, true, true, false, true, 10, -10 },
        { InputAnchorPhase::PrevSimStart, false, true, false, false, 99, -99 },
        { InputAnchorPhase::SimStart, false, true, true, true, 99, -99 },
    };
    for (const PhaseCase& tc : phaseCases)
    {
        const CalibrationCountPair got =
            selectPhaseCalibrationCounts(tc.phase, 10, -10, tc.hasStart, 20, -20, tc.hasEnd, 30, -30, tc.hasPrevStart,
                                         41, -41, tc.hasPrev2Start, 99, -99);
        CHECK(got.dx == tc.expectedDx && got.dy == tc.expectedDy);
    }
}

void testResourceStateUnknownVsCommon()
{
    CHECK(kUnknownResourceState == UINT32_MAX);
    CHECK(kD3d12StateCommon == 0u);

    // UpscalerFrameInputs defaults to kUnknownResourceState (never 0 / COMMON).
    UpscalerFrameInputs defIn {};
    CHECK(defIn.depthState == kUnknownResourceState);
    CHECK(defIn.mvState == kUnknownResourceState);

    // COMMON (0u) is a known state and MUST emit explicit COPY_SOURCE transitions on game command lists.
    CHECK(isKnownResourceStatePolicy(kD3d12StateCommon));
    CHECK(!isKnownResourceStatePolicy(kUnknownResourceState));
    CHECK(shouldTransitionToCopySourcePolicy(kD3d12StateCommon));
    CHECK(!shouldTransitionToCopySourcePolicy(kUnknownResourceState));
    CHECK(!shouldTransitionToCopySourcePolicy(kD3d12StateCopySource));
    CHECK(shouldTransitionToCopySourcePolicy(kD3d12StateNonPixelSrv));

    // Safe live copy states: COMMON, COPY_SOURCE, and pure SRV read states are safe;
    // kUnknownResourceState and write states (e.g. DEPTH_WRITE = 0x10, RENDER_TARGET = 0x4, UAV = 0x8) are rejected.
    CHECK(isSafeLiveCopyStatePolicy(kD3d12StateCommon));
    CHECK(isSafeLiveCopyStatePolicy(kD3d12StateCopySource));
    CHECK(isSafeLiveCopyStatePolicy(kD3d12StateNonPixelSrv));
    CHECK(isSafeLiveCopyStatePolicy(kD3d12StatePixelSrv));
    CHECK(isSafeLiveCopyStatePolicy(kD3d12StateNonPixelSrv | kD3d12StatePixelSrv));
    CHECK(!isSafeLiveCopyStatePolicy(kUnknownResourceState));
    CHECK(!isSafeLiveCopyStatePolicy(0x10u)); // DEPTH_WRITE
    CHECK(!isSafeLiveCopyStatePolicy(0x4u));  // RENDER_TARGET
    CHECK(!isSafeLiveCopyStatePolicy(0x8u));  // UNORDERED_ACCESS
    CHECK(!isSafeLiveCopyStatePolicy(kD3d12StateNonPixelSrv | 0x8u));
}

void testDepthMaskProjectionLhAndRh()
{
    constexpr float kGunDist = 0.75f;

    // 1. Left-handed reversed-Z (m[11] = +1).
    {
        const Mat4 proj = math::buildPerspectiveProjection(math::degToRad(60.0f), 16.0f / 9.0f, 0.1f, 1000.0f, true);
        DepthMaskProjectionParams p {};
        CHECK(tryComputeDepthMaskProjectionParams(proj, kGunDist, p));
        CHECK(!p.rightHanded);
        CHECK(std::fabs(p.effM10 - proj.m[10]) < 1e-6f);
        CHECK(std::fabs(p.m14 - proj.m[14]) < 1e-6f);
        // Linear distance recovery: abs(m14 / (nearestDepth - effM10)) == kGunDist.
        const float recovered = std::fabs(p.m14 / (p.nearestDepth - p.effM10));
        CHECK(std::fabs(recovered - kGunDist) < 1e-4f);
    }

    // 2. Right-handed reversed-Z (m[11] = -1, m[10] negated so ndc.z = (-m10) + m14 / dist).
    {
        Mat4 proj = math::buildPerspectiveProjection(math::degToRad(60.0f), 16.0f / 9.0f, 0.1f, 1000.0f, true);
        proj.m[10] = -proj.m[10];
        proj.m[11] = -1.0f;
        DepthMaskProjectionParams p {};
        CHECK(tryComputeDepthMaskProjectionParams(proj, kGunDist, p));
        CHECK(p.rightHanded);
        CHECK(std::fabs(p.effM10 - (-proj.m[10])) < 1e-6f);
        // Verify a view-space point at z_view = -kGunDist projects to exact nearestDepth.
        const float zView = -kGunDist;
        const float clipZ = zView * proj.m[10] + proj.m[14];
        const float clipW = zView * proj.m[11];
        const float ndcZ = clipZ / clipW;
        CHECK(std::fabs(ndcZ - p.nearestDepth) < 1e-5f);
        const float recovered = std::fabs(p.m14 / (ndcZ - p.effM10));
        CHECK(std::fabs(recovered - kGunDist) < 1e-4f);
    }

    // 3. Right-handed standard-Z (non-inverted, m[11] = -1).
    {
        Mat4 proj = math::buildPerspectiveProjection(math::degToRad(70.0f), 16.0f / 9.0f, 0.1f, 500.0f, false);
        proj.m[10] = -proj.m[10];
        proj.m[11] = -1.0f;
        DepthMaskProjectionParams p {};
        CHECK(tryComputeDepthMaskProjectionParams(proj, kGunDist, p));
        CHECK(p.rightHanded);
        const float zView = -kGunDist;
        const float ndcZ = (zView * proj.m[10] + proj.m[14]) / (zView * proj.m[11]);
        CHECK(std::fabs(ndcZ - p.nearestDepth) < 1e-5f);
    }

    // 4. Reject orthographic (m[11] == 0), zero m[14], and NaN matrices.
    {
        Mat4 ortho = math::mat4Identity();
        DepthMaskProjectionParams p {};
        CHECK(!tryComputeDepthMaskProjectionParams(ortho, kGunDist, p));

        Mat4 zeroM14 = math::buildPerspectiveProjection(math::degToRad(60.0f), 16.0f / 9.0f, 0.1f, 1000.0f, true);
        zeroM14.m[14] = 0.0f;
        CHECK(!tryComputeDepthMaskProjectionParams(zeroM14, kGunDist, p));

        Mat4 nanProj = math::buildPerspectiveProjection(math::degToRad(60.0f), 16.0f / 9.0f, 0.1f, 1000.0f, true);
        nanProj.m[10] = std::numeric_limits<float>::quiet_NaN();
        CHECK(!tryComputeDepthMaskProjectionParams(nanProj, kGunDist, p));
    }
}

void testSwapChainColorSpaceAndHudlessFormats()
{
    // 10-bit SDR swapchain with explicit G22_P709 color space MUST classify as SDR (0.0f), not HDR10 PQ!
    CHECK(hudColorModeForSwapChain(kDxgiFmtR10G10B10A2Unorm, kDxgiColorSpaceRgbFullG22P709) == 0.0f);
    CHECK(hudColorModeForSwapChain(kDxgiFmtR10G10B10A2Unorm, kDxgiColorSpaceRgbStudioG22P709) == 0.0f);
    CHECK(hudColorModeForSwapChain(kDxgiFmtR10G10B10A2Unorm, kDxgiColorSpaceRgbFullG2084P2020) == 1.0f);
    CHECK(hudColorModeForSwapChain(kDxgiFmtR16G16B16A16Float, kDxgiColorSpaceRgbFullG10P709) == 2.0f);

    // Fallback when color space is unspecified uses format heuristic.
    CHECK(hudColorModeForSwapChain(kDxgiFmtR8G8B8A8Unorm, kUnspecifiedColorSpace) == 0.0f);
    CHECK(hudColorModeForSwapChain(kDxgiFmtB8G8R8A8Unorm, kUnspecifiedColorSpace) == 0.0f);
    CHECK(hudColorModeForSwapChain(kDxgiFmtR10G10B10A2Unorm, kUnspecifiedColorSpace) == 1.0f);
    CHECK(hudColorModeForSwapChain(kDxgiFmtR16G16B16A16Float, kUnspecifiedColorSpace) == 2.0f);

    // Cross-format HUD-less compatibility: HDR10 swapchain + FP16/R11G11B10 HUD-less allowed;
    // RGBA8 + BGRA8 allowed; sRGB vs linear-float rejected; unsupported formats rejected.
    CHECK(areHudlessFormatsCompatible(kDxgiFmtR10G10B10A2Unorm, kDxgiFmtR16G16B16A16Float));
    CHECK(areHudlessFormatsCompatible(kDxgiFmtR10G10B10A2Unorm, kDxgiFmtR11G11B10Float));
    CHECK(areHudlessFormatsCompatible(kDxgiFmtR16G16B16A16Float, kDxgiFmtR11G11B10Float));
    CHECK(areHudlessFormatsCompatible(kDxgiFmtR8G8B8A8Unorm, kDxgiFmtR8G8B8A8Typeless));
    CHECK(areHudlessFormatsCompatible(kDxgiFmtR8G8B8A8Unorm, kDxgiFmtB8G8R8A8Unorm));
    CHECK(!areHudlessFormatsCompatible(kDxgiFmtR8G8B8A8UnormSrgb, kDxgiFmtR16G16B16A16Float));
    CHECK(!areHudlessFormatsCompatible(kDxgiFmtR16G16B16A16Float, kDxgiFmtB8G8R8A8UnormSrgb));
    CHECK(!areHudlessFormatsCompatible(kDxgiFmtR8G8B8A8UnormSrgb, kDxgiFmtR11G11B10Float));
    CHECK(!areHudlessFormatsCompatible(kDxgiFmtR8G8B8A8Unorm, 0u));
    CHECK(!areHudlessFormatsCompatible(40u, kDxgiFmtR8G8B8A8Unorm)); // D32_FLOAT
}

void testStreamlineTagPresentMetaAndUnifiedFgCap()
{
    // StreamlineResourceTag defaults all states to kUnknownResourceState (never 0 / COMMON).
    StreamlineResourceTag tag {};
    CHECK(tag.frameId == 0u);
    CHECK(tag.depth == nullptr && tag.depthState == kUnknownResourceState);
    CHECK(tag.hudless == nullptr && tag.hudlessState == kUnknownResourceState);
    CHECK(tag.motionVectors == nullptr && tag.mvState == kUnknownResourceState);
    CHECK(std::fabs(tag.mvScaleX - 1.0f) < 1e-6f && std::fabs(tag.mvScaleY - 1.0f) < 1e-6f);
    CHECK(tag.uiColorAlpha == nullptr && tag.uiColorAlphaState == kUnknownResourceState);
    CHECK(tag.uiColorAlphaFormat == 0u && tag.uiColorAlphaWidth == 0u && tag.uiColorAlphaHeight == 0u);
    CHECK(!tag.uiPremultiplied);

    // PresentFrameMeta defaults.
    PresentFrameMeta meta {};
    CHECK(meta.frameId == 0u && !meta.hasExplicitFg);
    CHECK(meta.prevFrameId == 0u && meta.curFrameId == 0u);
    CHECK(std::fabs(meta.phaseT - 1.0f) < 1e-6f);
    CHECK(!meta.isGenerated);
    CHECK(meta.swapChainBackBufferIndex == UINT32_MAX);
    CHECK(!meta.forceDisableUiHud && meta.fgSourceMode == 0u);
    CHECK(meta.fgMultiplier == 0u && meta.fgSubIndex == 0u);
    CHECK(!hasExplicitFgMeta(meta));
    CHECK(std::string(fgSourceModeName(kFgSourceModeAuto)) == "auto");
    CHECK(std::string(fgSourceModeName(kFgSourceModeExplicit)) == "explicit");
    CHECK(std::string(fgSourceModeName(kFgSourceModeDlssgQueue)) == "dlssg");

    // Legacy explicit metadata (fgMultiplier=0) infers 2x/1x cleanly.
    PresentFrameMeta legacyGen {};
    legacyGen.hasExplicitFg = true;
    legacyGen.isGenerated = true;
    legacyGen.phaseT = 0.5f;
    const ExplicitFgParams legacyGenP = resolveExplicitFgParams(legacyGen, true);
    CHECK(legacyGenP.multiplier == 2u && legacyGenP.subIndex == 0u);
    CHECK(legacyGenP.isGenerated && std::fabs(legacyGenP.phaseT - 0.5f) < 1e-6f);
    CHECK(legacyGenP.fgSourceMode == kFgSourceModeExplicit);

    // Explicit 4x metadata preserves exact multiplier and 0-based subIndex (0..2 generated, 3 base).
    for (uint32_t s = 0u; s < 3u; ++s)
    {
        PresentFrameMeta m4 {};
        m4.fgSourceMode = kFgSourceModeExplicit;
        m4.fgMultiplier = 4u;
        m4.fgSubIndex = s;
        m4.phaseT = static_cast<float>(s + 1u) / 4.0f;
        m4.isGenerated = true;
        CHECK(hasExplicitFgMeta(m4));
        const ExplicitFgParams p4 = resolveExplicitFgParams(m4, true);
        CHECK(p4.multiplier == 4u && p4.subIndex == s);
        CHECK(p4.isGenerated && std::fabs(p4.phaseT - m4.phaseT) < 1e-6f);
        CHECK(p4.fgSourceMode == kFgSourceModeExplicit);
        CHECK(!computeIsRenderedFrame(true, true, p4.isGenerated));
    }
    PresentFrameMeta m4Base {};
    m4Base.hasExplicitFg = true;
    m4Base.fgSourceMode = kFgSourceModeExplicit;
    m4Base.fgMultiplier = 4u;
    m4Base.fgSubIndex = 3u;
    m4Base.phaseT = 1.0f;
    m4Base.isGenerated = false;
    const ExplicitFgParams p4Base = resolveExplicitFgParams(m4Base, true);
    CHECK(p4Base.multiplier == 4u && p4Base.subIndex == 3u && !p4Base.isGenerated);
    CHECK(std::fabs(p4Base.phaseT - 1.0f) < 1e-6f);
    CHECK(!computeIsRenderedFrame(true, true, p4Base.isGenerated));

    // Multiplier=1 safely forces real/base semantics even if caller left isGenerated=true.
    PresentFrameMeta m1Clamp {};
    m1Clamp.hasExplicitFg = true;
    m1Clamp.fgMultiplier = 1u;
    m1Clamp.fgSubIndex = 2u;
    m1Clamp.phaseT = 0.25f;
    m1Clamp.isGenerated = true;
    const ExplicitFgParams p1Clamp = resolveExplicitFgParams(m1Clamp, false);
    CHECK(p1Clamp.multiplier == 1u && p1Clamp.subIndex == 0u && !p1Clamp.isGenerated);
    CHECK(std::fabs(p1Clamp.phaseT - 1.0f) < 1e-6f);

    // Out-of-range subIndex/multiplier clamp cleanly.
    PresentFrameMeta mOob {};
    mOob.hasExplicitFg = true;
    mOob.fgSourceMode = 99u;
    mOob.fgMultiplier = 12u;
    mOob.fgSubIndex = 9u;
    const ExplicitFgParams pOob = resolveExplicitFgParams(mOob, true, 6u);
    CHECK(pOob.fgSourceMode == kFgSourceModeExplicit && pOob.multiplier == 6u && pOob.subIndex == 5u);

    // computeUnifiedFgMaxAngleDeg: exact equality between generated (any phaseT) and real frames
    // (zero sawtooth), C0 continuity at anchorDelta == baseMaxDeg, bounded in [0.5, baseMaxDeg],
    // and NaN/Inf safety.
    const float base = 8.0f;
    CHECK(std::fabs(computeUnifiedFgMaxAngleDeg(base, 0.5f, 2.0f, 1.0f, true) - base) < 1e-6f);
    CHECK(std::fabs(computeUnifiedFgMaxAngleDeg(base, 1.0f, 2.0f, 1.0f, false) - base) < 1e-6f);
    CHECK(std::fabs(computeUnifiedFgMaxAngleDeg(base, 0.5f, base, 0.0f, true) - base) < 1e-5f);

    const float phases[] = { 0.25f, 1.0f / 3.0f, 0.5f, 2.0f / 3.0f, 0.75f };
    for (float delta : { 4.0f, 8.0f, 8.05f, 10.0f, 14.0f, 24.0f })
    {
        const float realCap = computeUnifiedFgMaxAngleDeg(base, 1.0f, delta, 0.0f, false);
        CHECK(std::isfinite(realCap) && realCap >= 0.5f && realCap <= base + 1e-6f);
        for (float t : phases)
        {
            const float genCap = computeUnifiedFgMaxAngleDeg(base, t, delta, 0.0f, true);
            CHECK(std::fabs(genCap - realCap) < 1e-6f);
        }
    }
    const float nearAt = computeUnifiedFgMaxAngleDeg(base, 1.0f, base, 0.0f, false);
    const float nearAbove = computeUnifiedFgMaxAngleDeg(base, 1.0f, base + 0.01f, 0.0f, false);
    CHECK(std::fabs(nearAbove - nearAt) < 0.02f);

    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float pinf = std::numeric_limits<float>::infinity();
    CHECK(std::fabs(computeUnifiedFgMaxAngleDeg(qnan, qnan, qnan, qnan, true) - 0.5f) < 1e-6f);
    CHECK(std::fabs(computeUnifiedFgMaxAngleDeg(base, pinf, pinf, 0.0f, true) - base) < 1e-6f);
    CHECK(std::fabs(computeUnifiedFgMaxAngleDeg(100.0f, 0.5f, 0.0f, 0.0f, true) - 45.0f) < 1e-6f);
}

void testIsRenderedFrameLatencyResetAndStillFade()
{
    // 1x (!fgActive) is always a rendered frame; all FG frames (2x-6x, auto or explicit) send 0u.
    CHECK(computeIsRenderedFrame(false, false, false));
    CHECK(computeIsRenderedFrame(false, false, true));
    CHECK(!computeIsRenderedFrame(true, false, false));
    CHECK(!computeIsRenderedFrame(true, false, true));
    CHECK(!computeIsRenderedFrame(true, true, false));
    CHECK(!computeIsRenderedFrame(true, true, true));

    // !enabled native latency rejects fallback (non-exact) cameras and stale markers/constants.
    CHECK(shouldUpdateDisabledNativeLatency(true, true, true, 100000ull, 65000ull));
    CHECK(!shouldUpdateDisabledNativeLatency(false, true, true, 100000ull, 65000ull));
    CHECK(!shouldUpdateDisabledNativeLatency(true, false, true, 100000ull, 65000ull));
    CHECK(!shouldUpdateDisabledNativeLatency(true, true, false, 100000ull, 65000ull));
    CHECK(!shouldUpdateDisabledNativeLatency(true, true, true, 250000ull, 99999ull));
    CHECK(!shouldUpdateDisabledNativeLatency(true, true, true, 65000ull, 65000ull));

    // Latency EMAs reset on enable toggle and FG multiplier changes, not on initial frame or steady state.
    CHECK(!shouldResetLatencyEmas(false, false, true, 0u, 0u));
    CHECK(shouldResetLatencyEmas(true, true, false, 1u, 1u));
    CHECK(shouldResetLatencyEmas(true, false, true, 0u, 0u));
    CHECK(shouldResetLatencyEmas(true, true, true, 4u, 1u));
    CHECK(shouldResetLatencyEmas(true, true, true, 1u, 4u));
    CHECK(!shouldResetLatencyEmas(true, true, true, 1u, 1u));
    CHECK(!shouldResetLatencyEmas(true, true, true, 4u, 4u));
    CHECK(!shouldResetLatencyEmas(true, true, true, 0u, 1u));

    // Input-anchor phase resets on 1x <-> FG and steady FG multiplier switches.
    CHECK(!shouldResetInputAnchorPhaseOnFgChange(0u, 1u, true));
    CHECK(!shouldResetInputAnchorPhaseOnFgChange(1u, 1u, true));
    CHECK(shouldResetInputAnchorPhaseOnFgChange(4u, 1u, true));
    CHECK(shouldResetInputAnchorPhaseOnFgChange(4u, 1u, false));
    CHECK(shouldResetInputAnchorPhaseOnFgChange(1u, 4u, false));
    CHECK(!shouldResetInputAnchorPhaseOnFgChange(2u, 4u, false));
    CHECK(shouldResetInputAnchorPhaseOnFgChange(2u, 4u, true));

    // Bounded CameraStillDuringMouse fade-out decays small 1x exits cleanly and rejects FG / large flicks.
    uint32_t frames = 0u;
    float outYaw = 0.0f;
    float outPitch = 0.0f;
    CHECK(!stepStillFadeOut(true, -0.44f, -0.56f, frames, outYaw, outPitch));
    CHECK(!stepStillFadeOut(false, 12.0f, 0.0f, frames, outYaw, outPitch));
    CHECK(!stepStillFadeOut(false, 0.01f, 0.01f, frames, outYaw, outPitch));

    float yaw = -0.44f;
    float pitch = -0.56f;
    float prevMag = std::hypot(yaw, pitch);
    uint32_t steps = 0u;
    while (stepStillFadeOut(false, yaw, pitch, frames, outYaw, outPitch))
    {
        const float mag = std::hypot(outYaw, outPitch);
        CHECK(mag < prevMag);
        CHECK(mag >= kStillFadeMinDeg);
        yaw = outYaw;
        pitch = outPitch;
        prevMag = mag;
        ++steps;
        CHECK(steps <= kStillFadeMaxFrames);
    }
    CHECK(steps >= 3u && steps <= 7u && frames == 0u);
    CHECK(std::fabs(outYaw) < 1e-6f && std::fabs(outPitch) < 1e-6f);
}

void testExplicitFgTimingTracker()
{
    auto approx = [](double a, double b, double tol) { return std::fabs(a - b) <= tol; };

    // 1. 2x uneven XeFG (6.3 ms / 11.2 ms, 17.5 ms base) under Auto.
    {
        ExplicitFgTimingTracker tr;
        ExplicitFgTimingResult lastGen {};
        ExplicitFgTimingResult lastBase {};
        uint64_t t = 1000000ull;
        for (uint32_t f = 1u; f <= 8u; ++f)
        {
            lastGen = tr.observe(f, 2u, 0u, true, t, FgTimingMode::Auto);
            lastBase = tr.observe(f, 2u, 1u, false, t + 6300ull, FgTimingMode::Auto);
            t += 17500ull;
        }
        CHECK(approx(lastGen.baseMs, 17.5, 0.1));
        CHECK(approx(lastGen.spanMs, 6.3, 0.1));
        CHECK(approx(static_cast<double>(lastGen.targetEarlierUs), 2450.0, 100.0));
        CHECK(lastBase.targetEarlierUs == 0ull);
    }

    // 2. 4x non-linear XeFG burst (0.0, 2.2, 4.4, 13.6 ms, 33.3 ms base) under Auto.
    {
        ExplicitFgTimingTracker tr;
        ExplicitFgTimingResult r[4] {};
        uint64_t t = 1000000ull;
        for (uint32_t f = 1u; f <= 8u; ++f)
        {
            r[0] = tr.observe(f, 4u, 0u, true, t + 0ull, FgTimingMode::Auto);
            r[1] = tr.observe(f, 4u, 1u, true, t + 2200ull, FgTimingMode::Auto);
            r[2] = tr.observe(f, 4u, 2u, true, t + 4400ull, FgTimingMode::Auto);
            r[3] = tr.observe(f, 4u, 3u, false, t + 13600ull, FgTimingMode::Auto);
            t += 33300ull;
        }
        CHECK(approx(r[0].baseMs, 33.3, 0.2));
        CHECK(approx(r[0].spanMs, 13.6, 0.2));
        CHECK(approx(static_cast<double>(r[0].targetEarlierUs), 11375.0, 200.0));
        CHECK(approx(static_cast<double>(r[1].targetEarlierUs), 5250.0, 200.0));
        CHECK(r[2].targetEarlierUs == 0ull); // 9.2 ms >= 8.325 ms ideal -> zero shift
        CHECK(r[3].targetEarlierUs == 0ull);
    }

    // 3. Evenly paced 4x (0.0, 8.33, 16.67, 25.0 ms, 33.33 ms base): zero added latency under Auto.
    {
        ExplicitFgTimingTracker tr;
        ExplicitFgTimingResult r[4] {};
        uint64_t t = 1000000ull;
        for (uint32_t f = 1u; f <= 8u; ++f)
        {
            r[0] = tr.observe(f, 4u, 0u, true, t + 0ull, FgTimingMode::Auto);
            r[1] = tr.observe(f, 4u, 1u, true, t + 8333ull, FgTimingMode::Auto);
            r[2] = tr.observe(f, 4u, 2u, true, t + 16667ull, FgTimingMode::Auto);
            r[3] = tr.observe(f, 4u, 3u, false, t + 25000ull, FgTimingMode::Auto);
            t += 33333ull;
        }
        CHECK(r[0].targetEarlierUs <= 50ull);
        CHECK(r[1].targetEarlierUs <= 50ull);
        CHECK(r[2].targetEarlierUs <= 50ull);
        CHECK(r[3].targetEarlierUs == 0ull);
    }

    // 4. Spaced vs Original modes on 4x.
    {
        ExplicitFgTimingTracker tr;
        uint64_t t = 1000000ull;
        for (uint32_t f = 1u; f <= 4u; ++f)
        {
            tr.observe(f, 4u, 0u, true, t, FgTimingMode::Spaced);
            tr.observe(f, 4u, 3u, false, t + 6000ull, FgTimingMode::Spaced);
            t += 33333ull;
        }
        CHECK(tr.observe(5u, 4u, 0u, true, t, FgTimingMode::Spaced).targetEarlierUs == 0ull);
        CHECK(tr.observe(5u, 4u, 1u, true, t + 2000ull, FgTimingMode::Spaced).targetEarlierUs == 0ull);
        CHECK(tr.observe(5u, 4u, 2u, true, t + 4000ull, FgTimingMode::Spaced).targetEarlierUs == 0ull);
        CHECK(tr.observe(5u, 4u, 3u, false, t + 6000ull, FgTimingMode::Spaced).targetEarlierUs == 0ull);
        t += 33333ull;
        CHECK(approx(static_cast<double>(tr.observe(6u, 4u, 0u, true, t, FgTimingMode::Original).targetEarlierUs),
                     25000.0, 200.0));
        CHECK(approx(
            static_cast<double>(tr.observe(6u, 4u, 1u, true, t + 2000ull, FgTimingMode::Original).targetEarlierUs),
            16667.0, 200.0));
        CHECK(approx(
            static_cast<double>(tr.observe(6u, 4u, 2u, true, t + 4000ull, FgTimingMode::Original).targetEarlierUs),
            8333.0, 200.0));
        CHECK(tr.observe(6u, 4u, 3u, false, t + 6000ull, FgTimingMode::Original).targetEarlierUs == 0ull);
    }

    // 5. Multiplier changes (2x -> 4x -> 6x -> 1x) reset cleanly, and curFrameId == 0 fallback works.
    {
        ExplicitFgTimingTracker tr;
        uint64_t t = 1000000ull;
        for (uint32_t f = 1u; f <= 4u; ++f)
        {
            tr.observe(f, 2u, 0u, true, t, FgTimingMode::Auto);
            tr.observe(f, 2u, 1u, false, t + 5000ull, FgTimingMode::Auto);
            t += 16667ull;
        }
        const ExplicitFgTimingResult switched = tr.observe(5u, 4u, 0u, true, t, FgTimingMode::Auto);
        CHECK(switched.baseMs == 0.0f && switched.spanMs == 0.0f && switched.targetEarlierUs == 0ull);
        const ExplicitFgTimingResult switched6 = tr.observe(6u, 6u, 0u, true, t + 30000ull, FgTimingMode::Auto);
        CHECK(switched6.baseMs == 0.0f && switched6.spanMs == 0.0f && switched6.targetEarlierUs == 0ull);
        const ExplicitFgTimingResult switched1 = tr.observe(7u, 1u, 0u, false, t + 60000ull, FgTimingMode::Auto);
        CHECK(switched1.baseMs == 0.0f && switched1.spanMs == 0.0f && switched1.targetEarlierUs == 0ull);

        ExplicitFgTimingResult zeroGen {};
        for (int i = 0; i < 6; ++i)
        {
            zeroGen = tr.observe(0u, 2u, 0u, true, t, FgTimingMode::Auto);
            tr.observe(0u, 2u, 1u, false, t + 5000ull, FgTimingMode::Auto);
            t += 20000ull;
        }
        CHECK(approx(zeroGen.baseMs, 20.0, 0.2));
        CHECK(approx(zeroGen.spanMs, 5.0, 0.2));
        CHECK(approx(static_cast<double>(zeroGen.targetEarlierUs), 5000.0, 150.0));
    }
}

} // namespace

int main()
{
    testSnapshotFreshnessAndFallback();
    testLiveDepthAndHudlessPolicy();
    testLegacyTagResolution();
    testUniversalFrameRingAndFgSkip();
    testShiftedTargetFrameId();
    testDrawAheadReversalAndReachSmoothing();
    testOrbitPivotPolicy();
    testSnapshotInFlightGuardAndVersion();
    testTemporalHudRightHandedProjection();
    testEffectiveWarpConfigNoDoubleFovScaling();
    testRoundHalfAndSelectPhaseCalibrationCounts();
    testResourceStateUnknownVsCommon();
    testDepthMaskProjectionLhAndRh();
    testSwapChainColorSpaceAndHudlessFormats();
    testStreamlineTagPresentMetaAndUnifiedFgCap();
    testIsRenderedFrameLatencyResetAndStillFade();
    testExplicitFgTimingTracker();

    if (gFailures != 0)
    {
        std::cerr << gFailures << " test(s) failed.\n";
        return 1;
    }
    std::cout << "test_engine_policy: all tests passed.\n";
    return 0;
}
