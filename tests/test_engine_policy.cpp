#include "reflex2/camera_tracker.h"
#include "reflex2/engine_policy.h"
#include "reflex2/fg_cadence.h"
#include "reflex2/math.h"
#include "reflex2/temporal_hud.h"

#include <cmath>
#include <cstring>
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
    CHECK(kVersionPatch == 2u);
    CHECK(std::strcmp(kVersionString, "0.7.2") == 0);

    CHECK(std::strcmp(inputAnchorPhaseName(InputAnchorPhase::SimStart), "simStart") == 0);
    CHECK(std::strcmp(inputAnchorPhaseName(InputAnchorPhase::SimEnd), "simEnd") == 0);
    CHECK(std::strcmp(inputAnchorPhaseName(InputAnchorPhase::PrevSimStart), "prevSimStart") == 0);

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

    if (gFailures != 0)
    {
        std::cerr << gFailures << " test(s) failed.\n";
        return 1;
    }
    std::cout << "test_engine_policy: all tests passed.\n";
    return 0;
}
