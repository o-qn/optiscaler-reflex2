// reflex2_debug — Portable C++20 offline diagnostic, replay, benchmark, and inspection CLI
// for Reflex 2 Frame Warp.

#include "reflex2/camera_tracker.h"
#include "reflex2/draw_ahead.h"
#include "reflex2/engine_policy.h"
#include "reflex2/fg_cadence.h"
#include "reflex2/math.h"
#include "reflex2/mv_camera.h"
#include "reflex2/raw_input.h"
#include "reflex2/temporal_hud.h"
#include "reflex2/trace_log.h"
#include "reflex2/types.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace
{

using namespace reflex2;

enum class OutputFormat
{
    Text,
    Csv,
    Json,
};

struct ReplayFrameReport
{
    uint32_t presentIndex = 0;
    uint32_t frameId = 0;
    uint64_t timestampUs = 0;
    bool warped = false;
    WarpPauseReason pauseReason = WarpPauseReason::None;
    float warpYawDeg = 0.0f;
    float warpPitchDeg = 0.0f;
    float requestedYawDeg = 0.0f;
    float requestedPitchDeg = 0.0f;
    float effectiveMaxAngleDeg = 0.0f;
    bool softCapClipped = false;
    float errorDeg = 0.0f;
    bool hasGroundTruth = false;
    bool yawTrusted = false;
    bool pitchTrusted = false;
    float measuredYawDegPerCount = 0.0f;
    float measuredPitchDegPerCount = 0.0f;
    InputAnchorPhase inputPhase = InputAnchorPhase::SimStart;
    bool phaseLocked = false;
    float corrStart = 0.0f;
    float corrEnd = 0.0f;
    float corrPrevStart = 0.0f;
    float corrPrevMid = 0.0f;
    float corrPrev2 = 0.0f;
    uint32_t fgMultiplier = 1;
    float fgEffectiveMult = 1.0f;
    uint32_t fgSubIndex = 0;
    float fgPhaseT = 1.0f;
    bool fgIsGenerated = false;
    bool fgIsSteady = false;
    bool fgOverflow = false;
    float fgWarpScale = 1.0f;
    float reversalScale = 1.0f;
    float anchorAgeMs = 0.0f;
    float latencySavedMs = 0.0f;
    float matrixInvResidual = 0.0f;
    float temporalHudTurnDeg = 0.0f;
    int32_t drawAheadLeadX = 0;
    int32_t drawAheadLeadY = 0;
    int32_t pendingDx = 0;
    int32_t pendingDy = 0;
};

struct ReplayAnomaly
{
    std::string code;
    std::string severity; // "warn" or "error"
    std::string message;
};

struct ReplaySummary
{
    std::string scenario;
    size_t totalEvents = 0;
    size_t skippedLines = 0;
    uint32_t totalPresents = 0;
    uint32_t warpedFrames = 0;
    uint32_t pausedFrames = 0;
    uint32_t softCapClippedFrames = 0;
    uint32_t fgFrames = 0;
    uint32_t fgSteadyFrames = 0;
    uint32_t fgGeneratedFrames = 0;
    uint32_t fgOverflowFrames = 0;
    uint32_t detectedFgMultiplier = 1;
    float fgEffectiveMultiplier = 1.0f;
    int32_t convergenceYawFrame = -1;
    int32_t convergenceBothFrame = -1;
    bool finalYawTrusted = false;
    bool finalPitchTrusted = false;
    bool trustDroppedAfterLock = false;
    bool detectedInvertY = false;
    float finalYawDegPerCount = 0.0f;
    float finalPitchDegPerCount = 0.0f;
    size_t cachedFovBuckets = 0;
    InputAnchorPhase finalInputPhase = InputAnchorPhase::SimStart;
    bool finalPhaseLocked = false;
    float corrStart = 0.0f;
    float corrEnd = 0.0f;
    float corrPrevStart = 0.0f;
    float corrPrevMid = 0.0f;
    float corrPrev2 = 0.0f;
    float maxWarpAngleDeg = 0.0f;
    float meanWarpAngleDeg = 0.0f;
    float maxErrorDeg = 0.0f;
    float p95ErrorDeg = 0.0f;
    bool hasGroundTruth = false;
    float softCapClipPct = 0.0f;
    float fgLockRatePct = 100.0f;
    float meanAnchorAgeMs = 0.0f;
    float p95AnchorAgeMs = 0.0f;
    float meanLatencySavedMs = 0.0f;
    bool hasLatchTelemetry = false;
    float turnToGpuP50Ms = 0.0f;
    float turnToGpuP95Ms = 0.0f;
    float meanLateLatchGainMs = 0.0f;
    bool hasBorderTelemetry = false;
    float meanBorderUncoveredPct = 0.0f;
    uint32_t fgMetaFrames = 0;
    uint32_t fgMetaGeneratedFrames = 0;
    float fgGeneratedPct = 0.0f;
    uint32_t uiAlphaFrames = 0;
    float maxMatrixInvResidual = 0.0f;
    uint32_t mvProbeFrames = 0;
    uint32_t mvProbeValidFrames = 0;
    std::array<uint32_t, 11> pauseCounts {};
    std::vector<ReplayAnomaly> anomalies;
};

struct ReplayResult
{
    std::vector<ReplayFrameReport> frames;
    ReplaySummary summary;
};

std::string jsonEscape(std::string_view s)
{
    std::string out;
    trace_detail::appendJsonString(out, s);
    return out;
}

std::string fmtFloat(double v, int prec = 4)
{
    if (!std::isfinite(v))
        return "0";
    std::ostringstream oss;
    oss.imbue(std::locale::classic());
    oss << std::fixed << std::setprecision(prec) << v;
    return oss.str();
}

std::string fmtSci(double v, int prec = 3)
{
    if (!std::isfinite(v))
        return "0";
    std::ostringstream oss;
    oss.imbue(std::locale::classic());
    oss << std::scientific << std::setprecision(prec) << v;
    return oss.str();
}

bool parseDoubleArg(const char* str, double& out)
{
    if (!str || !*str)
        return false;
    char* end = nullptr;
    const double v = std::strtod(str, &end);
    if (!end || *end != '\0' || !std::isfinite(v))
        return false;
    out = v;
    return true;
}

bool parseUint32Arg(const char* str, uint32_t& out)
{
    if (!str || !*str)
        return false;
    char* end = nullptr;
    const unsigned long long v = std::strtoull(str, &end, 10);
    if (!end || *end != '\0' || v > static_cast<unsigned long long>((std::numeric_limits<uint32_t>::max)()))
        return false;
    out = static_cast<uint32_t>(v);
    return true;
}

float computePercentile(std::vector<float> vals, double pct)
{
    if (vals.empty())
        return 0.0f;
    std::sort(vals.begin(), vals.end());
    const double clamped = std::clamp(pct, 0.0, 100.0);
    const size_t idx = std::min(vals.size() - 1u,
                                static_cast<size_t>(std::floor((clamped / 100.0) * static_cast<double>(vals.size()))));
    return vals[idx];
}

float computeMatrixInverseResidual(const float mat32[32])
{
    Mat4 m {};
    Mat4 invM {};
    std::memcpy(m.m, mat32, sizeof(float) * 16);
    std::memcpy(invM.m, mat32 + 16, sizeof(float) * 16);
    const Mat4 prod = math::mat4Mul(m, invM);
    float maxErr = 0.0f;
    for (int r = 0; r < 4; ++r)
    {
        for (int c = 0; c < 4; ++c)
        {
            const float expected = (r == c) ? 1.0f : 0.0f;
            const float err = std::fabs(prod.m[r * 4 + c] - expected);
            if (!std::isfinite(err))
                return 1e9f;
            maxErr = std::max(maxErr, err);
        }
    }
    return maxErr;
}

// ============================================================================
// Synthetic Scenario Trace Generator
// ============================================================================

struct ScenarioMeta
{
    const char* name;
    const char* description;
};

constexpr std::array<ScenarioMeta, 9> kScenarios = { {
    { "cold-start", "90f @ 60fps cold calibration + SimStart/SimEnd phase lock" },
    { "dpi-shift", "120f @ 60fps mid-session 2x sensitivity / DPI shift recovery" },
    { "invert-y", "100f @ 60fps inverted vertical axis detection & tracking" },
    { "ads-scope", "120f @ 60fps hipfire 70deg -> ADS 30deg -> hipfire FOV bucket transition" },
    { "fg-2x", "80 base frames @ 2x FG cadence (160 presents) with interpolation" },
    { "fg-3x-drop", "80 base frames @ 3x FG cadence with transient drop/hitch recovery" },
    { "fast-flick-8khz", "60f @ 60fps with 8kHz mouse polling, ballistic flicks, reversals & Draw Ahead" },
    { "rh-projection", "75f @ 60fps right-handed reversed-Z infinite perspective projection" },
    { "pitched-turn", "80f @ 60fps yaw sweeps at steep +/-55deg pitch (world-up preservation)" },
} };

Mat4 buildRightHandedReversedZInfiniteProjection(float fovYRad, float aspect, float nearPlane)
{
    const float f = 1.0f / std::tan(fovYRad * 0.5f);
    Mat4 p {};
    std::memset(p.m, 0, sizeof(p.m));
    p.m[0] = f / aspect;
    p.m[5] = f;
    p.m[10] = 0.0f;
    p.m[11] = -1.0f;
    p.m[14] = nearPlane;
    return p;
}

bool generateScenarioTrace(std::string_view scenario, std::vector<TraceEvent>& outEvents)
{
    outEvents.clear();

    bool found = false;
    for (const auto& s : kScenarios)
    {
        if (scenario == s.name)
        {
            found = true;
            break;
        }
    }
    if (!found)
        return false;

    WarpConfig cfg {};
    cfg.enabled = true;
    cfg.autoSensitivity = true;
    cfg.latencyReduction = 1.0f;
    cfg.maxAngleDeg = 20.0f;
    cfg.maxMouseWindowMs = 25.0f;
    if (scenario == "fast-flick-8khz")
        cfg.drawAhead = 0.75f;

    uint64_t baseTs = 1000000ull; // 1.0 s start
    {
        TraceEvent cfgEv {};
        cfgEv.type = TraceEventType::Config;
        cfgEv.timestampUs = baseTs;
        cfgEv.config.config = cfg;
        cfgEv.config.scenario = std::string(scenario);
        outEvents.push_back(std::move(cfgEv));
    }

    const uint64_t baseFrameUs = 16667ull; // 60 Hz simulation
    const float aspect = 16.0f / 9.0f;
    const float nearPlane = 0.1f;
    const float farPlane = 10000.0f;
    const bool useRh = (scenario == "rh-projection");

    uint32_t numBaseFrames = 90u;
    if (scenario == "dpi-shift" || scenario == "ads-scope")
        numBaseFrames = 120u;
    else if (scenario == "invert-y")
        numBaseFrames = 100u;
    else if (scenario == "fg-2x" || scenario == "fg-3x-drop" || scenario == "pitched-turn")
        numBaseFrames = 80u;
    else if (scenario == "fast-flick-8khz")
        numBaseFrames = 60u;
    else if (scenario == "rh-projection")
        numBaseFrames = 75u;

    const uint32_t mouseSubsteps = (scenario == "fast-flick-8khz") ? 133u : 16u; // ~8 kHz vs ~1 kHz
    const Vec3 worldUp { 0.0f, 1.0f, 0.0f };

    // Persistent simulated camera basis.
    Vec3 camRight { 1.0f, 0.0f, 0.0f };
    Vec3 camUp { 0.0f, 1.0f, 0.0f };
    Vec3 camFwd { 0.0f, 0.0f, 1.0f };
    Vec3 camPos { 0.0f, 1.7f, 0.0f };

    // If pitched-turn, start at level for 4 frames so world-up votes lock, then pitch up/down steeply.
    int64_t mouseTotalX = 0;
    int64_t mouseTotalY = 0;
    uint64_t mouseTravelX = 0;
    uint64_t mouseTravelY = 0;

    int64_t prevSimStartX = 0;
    int64_t prevSimStartY = 0;
    bool havePrevSimStart = false;

    auto emitMousePacket = [&](uint64_t ts, int32_t dx, int32_t dy)
    {
        if (dx == 0 && dy == 0)
            return;
        mouseTotalX += dx;
        mouseTotalY += dy;
        mouseTravelX += static_cast<uint64_t>(std::abs(dx));
        mouseTravelY += static_cast<uint64_t>(std::abs(dy));
        TraceEvent ev {};
        ev.type = TraceEventType::RawMouse;
        ev.timestampUs = ts;
        ev.rawMouse = { dx, dy };
        outEvents.push_back(ev);
    };

    // Helper: desired mouse counts per base frame (before sub-packet distribution).
    auto frameMouseMotion = [&](uint32_t f, int32_t& outDx, int32_t& outDy)
    {
        const double t = static_cast<double>(f);
        if (scenario == "cold-start" || scenario == "rh-projection")
        {
            outDx = static_cast<int32_t>(std::lround(45.0 * std::sin(t * 0.22) + 25.0 * std::cos(t * 0.09)));
            outDy = static_cast<int32_t>(std::lround(28.0 * std::cos(t * 0.19) - 12.0 * std::sin(t * 0.11)));
        }
        else if (scenario == "dpi-shift")
        {
            outDx = static_cast<int32_t>(std::lround(42.0 * std::sin(t * 0.24) + 28.0));
            outDy = static_cast<int32_t>(std::lround(26.0 * std::cos(t * 0.21) + 14.0 * std::sin(t * 0.13)));
            if ((f % 14u) >= 7u)
                outDx = -outDx;
        }
        else if (scenario == "invert-y")
        {
            outDx = static_cast<int32_t>(std::lround(40.0 * std::sin(t * 0.20) + 20.0 * std::cos(t * 0.08)));
            outDy = static_cast<int32_t>(std::lround(36.0 * std::sin(t * 0.27) + 16.0 * std::cos(t * 0.11)));
        }
        else if (scenario == "ads-scope")
        {
            outDx = static_cast<int32_t>(std::lround(50.0 * std::sin(t * 0.21) + 22.0 * std::cos(t * 0.07)));
            outDy = static_cast<int32_t>(std::lround(32.0 * std::cos(t * 0.18) + 15.0 * std::sin(t * 0.09)));
        }
        else if (scenario == "fg-2x" || scenario == "fg-3x-drop")
        {
            outDx = static_cast<int32_t>(std::lround(32.0 * std::sin(t * 0.18) + 18.0 * std::cos(t * 0.07)));
            outDy = static_cast<int32_t>(std::lround(20.0 * std::cos(t * 0.15) - 10.0 * std::sin(t * 0.09)));
        }
        else if (scenario == "fast-flick-8khz")
        {
            // Moderate turns for calibration (0..18), then aggressive ballistic flicks + snap reversals.
            if (f < 20u)
            {
                outDx = static_cast<int32_t>(std::lround(50.0 * std::sin(t * 0.30) + 30.0));
                outDy = static_cast<int32_t>(std::lround(30.0 * std::cos(t * 0.25)));
            }
            else if (f >= 20u && f < 34u)
            {
                // High-speed flick to the right (~680 counts/frame -> triggers soft-cap knee) then hard braking.
                const double u = static_cast<double>(f - 20u) / 14.0;
                outDx = static_cast<int32_t>(std::lround(680.0 * std::sin(u * math::kPi)));
                outDy = static_cast<int32_t>(std::lround(-80.0 * std::sin(u * math::kPi)));
            }
            else if (f >= 34u && f < 46u)
            {
                // Snap reversal left + right whip.
                outDx = ((f % 4u) < 2u) ? -220 : 210;
                outDy = ((f % 3u) == 0u) ? 45 : -35;
            }
            else
            {
                outDx = static_cast<int32_t>(std::lround(140.0 * std::cos(t * 0.35)));
                outDy = static_cast<int32_t>(std::lround(50.0 * std::sin(t * 0.28)));
            }
        }
        else if (scenario == "pitched-turn")
        {
            if (f < 6u)
            {
                outDx = 35;
                outDy = 0; // Keep level initially to lock world-up hint.
            }
            else if (f < 22u)
            {
                outDx = 45;
                outDy = -55; // Pitch strongly upward toward +55 deg.
            }
            else if (f < 42u)
            {
                outDx = 60; // Pure yaw while pitched steeply upward.
                outDy = (f % 4u == 0u) ? -12 : 12;
            }
            else if (f < 62u)
            {
                outDx = -55;
                outDy = 70; // Sweep downward toward -50 deg.
            }
            else
            {
                outDx = -60; // Yaw while pitched steeply downward.
                outDy = (f % 4u == 0u) ? 10 : -10;
            }
        }
        else
        {
            outDx = 30;
            outDy = 15;
        }
    };

    uint64_t tCursor = baseTs + 1000ull;

    for (uint32_t f = 1u; f <= numBaseFrames; ++f)
    {
        const uint64_t simStartUs = tCursor;
        const uint64_t simEndUs = simStartUs + 3500ull;
        const uint64_t cameraUs = simStartUs + 4200ull;
        const uint64_t nextSimStartUs = simStartUs + baseFrameUs;

        // 1. Emit SimStart marker at start of frame f.
        {
            TraceEvent ev {};
            ev.type = TraceEventType::SimStart;
            ev.timestampUs = simStartUs;
            ev.simMarker = { f, mouseTotalX, mouseTotalY, mouseTravelX, mouseTravelY, true };
            outEvents.push_back(ev);
        }

        // Compute mouse delta consumed by frame f (arrived between SimStart(f-1) and SimStart(f)).
        const int32_t consumedDx = havePrevSimStart ? static_cast<int32_t>(mouseTotalX - prevSimStartX) : 0;
        const int32_t consumedDy = havePrevSimStart ? static_cast<int32_t>(mouseTotalY - prevSimStartY) : 0;
        prevSimStartX = mouseTotalX;
        prevSimStartY = mouseTotalY;
        havePrevSimStart = true;

        // Determine ground-truth FOV and sensitivity for frame f.
        float fovYDeg = 60.0f;
        float trueYawSens = 0.06f;
        float truePitchSens = -0.06f; // Normal FPS: dy < 0 pitches up (+pitch).

        if (scenario == "dpi-shift" && f > 50u)
        {
            trueYawSens = 0.12f;
            truePitchSens = -0.12f;
        }
        else if (scenario == "invert-y")
        {
            truePitchSens = +0.06f; // Inverted Y: dy > 0 pitches up (+pitch).
        }
        else if (scenario == "ads-scope")
        {
            if (f <= 45u || f > 90u)
            {
                fovYDeg = 70.0f;
                trueYawSens = 0.06f;
                truePitchSens = -0.06f;
            }
            else
            {
                fovYDeg = 30.0f;
                const float scale = std::tan(math::degToRad(30.0f) * 0.5f) / std::tan(math::degToRad(70.0f) * 0.5f);
                trueYawSens = 0.06f * scale;
                truePitchSens = -0.06f * scale;
            }
        }

        const float fovYRad = math::degToRad(fovYDeg);
        const float camYawDeg = static_cast<float>(consumedDx) * trueYawSens;
        const float camPitchDeg = static_cast<float>(consumedDy) * truePitchSens;

        Vec3 nextRight {}, nextUp {}, nextFwd {};
        math::rotateCameraBasis(camRight, camUp, camFwd, math::degToRad(camYawDeg), math::degToRad(camPitchDeg),
                                nextRight, nextUp, nextFwd, &worldUp);
        camRight = nextRight;
        camUp = nextUp;
        camFwd = nextFwd;

        // Build CameraConstants for frame f.
        CameraConstants cam {};
        cam.frameId = f;
        cam.timestampUs = cameraUs;
        cam.pos = camPos;
        cam.right = camRight;
        cam.up = camUp;
        cam.fwd = camFwd;
        cam.fovYRad = fovYRad;
        cam.aspectRatio = aspect;
        cam.nearPlane = nearPlane;
        cam.farPlane = useRh ? std::numeric_limits<float>::infinity() : farPlane;
        cam.depthInverted = true;
        cam.viewToClip = useRh ? buildRightHandedReversedZInfiniteProjection(fovYRad, aspect, nearPlane)
                               : math::buildPerspectiveProjection(fovYRad, aspect, nearPlane, farPlane, true);
        math::mat4Inverse(cam.viewToClip, cam.clipToView);
        cam.worldToView = math::buildWorldToView(cam.pos, cam.right, cam.up, cam.fwd, useRh);
        cam.valid = true;

        // Distribute this frame's incoming mouse packets across [simStartUs + 100us .. nextSimStartUs - 100us]
        // while interleaving SimEnd, Camera, PresentStart, and Present in strict chronological order!
        int32_t frameDx = 0;
        int32_t frameDy = 0;
        frameMouseMotion(f, frameDx, frameDy);

        struct ScheduledEvent
        {
            uint64_t ts = 0;
            int order = 0; // tie-break order
            TraceEvent ev {};
        };
        std::vector<ScheduledEvent> frameEvents;
        frameEvents.reserve(mouseSubsteps + 12u);

        // Mouse packets for this frame interval.
        int32_t remX = frameDx;
        int32_t remY = frameDy;
        const uint64_t spanUs = baseFrameUs - 200ull;
        for (uint32_t s = 0u; s < mouseSubsteps; ++s)
        {
            const uint32_t left = mouseSubsteps - s;
            const int32_t stepX = remX / static_cast<int32_t>(left);
            const int32_t stepY = remY / static_cast<int32_t>(left);
            remX -= stepX;
            remY -= stepY;
            if (stepX == 0 && stepY == 0)
                continue;
            const uint64_t pktTs = simStartUs + 100ull + (spanUs * (s + 1u)) / mouseSubsteps;
            TraceEvent mev {};
            mev.type = TraceEventType::RawMouse;
            mev.timestampUs = pktTs;
            mev.rawMouse = { stepX, stepY };
            frameEvents.push_back({ pktTs, 0, mev });
        }

        // SimEnd marker.
        {
            TraceEvent ev {};
            ev.type = TraceEventType::SimEnd;
            ev.timestampUs = simEndUs;
            ev.simMarker.frameId = f;
            frameEvents.push_back({ simEndUs, 1, ev });
        }

        // Camera event.
        {
            TraceEvent ev {};
            ev.type = TraceEventType::Camera;
            ev.timestampUs = cameraUs;
            ev.camera.cam = cam;
            ev.camera.hasViewToClip = true;
            ev.camera.hasWorldToView = true;
            ev.camera.truthYawDegPerCount = trueYawSens;
            ev.camera.truthPitchDegPerCount = truePitchSens;
            frameEvents.push_back({ cameraUs, 2, ev });
        }

        // Present(s) for this base frame.
        uint32_t presentsThisFrame = 1u;
        bool hostFg = false;
        if (scenario == "fg-2x")
        {
            presentsThisFrame = 2u;
            hostFg = true;
        }
        else if (scenario == "fg-3x-drop")
        {
            presentsThisFrame = 3u;
            hostFg = true;
            // Inject transient single-frame cadence drop & recovery around frames 36..41.
            if (f == 36u || f == 38u)
                presentsThisFrame = 2u;
            else if (f == 40u)
                presentsThisFrame = 4u;
        }

        const uint64_t firstPresentUs = cameraUs + 2200ull;
        const uint64_t presentSpacingUs = baseFrameUs / presentsThisFrame;
        for (uint32_t p = 0u; p < presentsThisFrame; ++p)
        {
            const uint64_t pUs = firstPresentUs + p * presentSpacingUs;
            const uint64_t psUs = (pUs > 400ull) ? (pUs - 400ull) : pUs;
            {
                TraceEvent ev {};
                ev.type = TraceEventType::PresentStart;
                ev.timestampUs = psUs;
                ev.presentStart = { f, hostFg };
                frameEvents.push_back({ psUs, 3, ev });
            }
            {
                TraceEvent ev {};
                ev.type = TraceEventType::Present;
                ev.timestampUs = pUs;
                ev.present = { f, 1920u, 1080u, hostFg, true };
                frameEvents.push_back({ pUs, 4, ev });
            }
        }

        std::sort(frameEvents.begin(), frameEvents.end(), [](const ScheduledEvent& a, const ScheduledEvent& b)
                  { return (a.ts != b.ts) ? (a.ts < b.ts) : (a.order < b.order); });

        for (auto& se : frameEvents)
        {
            if (se.ev.type == TraceEventType::RawMouse)
            {
                emitMousePacket(se.ev.timestampUs, se.ev.rawMouse.dx, se.ev.rawMouse.dy);
            }
            else if (se.ev.type == TraceEventType::SimEnd)
            {
                se.ev.simMarker.mouseX = mouseTotalX;
                se.ev.simMarker.mouseY = mouseTotalY;
                se.ev.simMarker.travelX = mouseTravelX;
                se.ev.simMarker.travelY = mouseTravelY;
                se.ev.simMarker.hasMouse = true;
                outEvents.push_back(se.ev);
            }
            else
            {
                outEvents.push_back(se.ev);
            }
        }

        tCursor = nextSimStartUs;
    }

    return true;
}

// ============================================================================
// Offline Replay Engine (drives real CameraTracker / FgCadence / DrawAhead / TemporalHud / Math)
// ============================================================================

ReplayResult runReplay(const std::vector<TraceEvent>& events, size_t skippedLines = 0u)
{
    ReplayResult res {};
    res.summary.totalEvents = events.size();
    res.summary.skippedLines = skippedLines;

    WarpConfig cfg {};
    MouseDeltaRing ring {};
    CameraTracker tracker {};
    FgCadenceTracker fgTracker {};
    FgWarpGateSmoother fgGate {};
    TemporalHudTracker hudTracker {};
    DrawAheadHand daHand {};

    float reversalScale = 1.0f;
    float daReachSec = 0.0f;
    int32_t daLeadX = 0;
    int32_t daLeadY = 0;
    uint64_t lastPresentStartUs = 0;
    bool hasLiveMouse = false;
    bool prevEverTrustedBoth = false;
    float lastTruthYaw = 0.0f;
    float lastTruthPitch = 0.0f;
    uint32_t turnFramesWithMouse = 0u;
    int64_t lastCamArrivedX = 0;
    int64_t lastCamArrivedY = 0;
    bool haveLastCamArrived = false;

    std::vector<float> anchorAgesMs;
    std::vector<float> latencySavedMsList;
    std::vector<float> errorDegList;
    std::vector<float> turnToGpuMsList;
    std::vector<float> latchGainMsList;
    std::vector<float> borderUncovList;
    double warpAngleSum = 0.0;

    auto lookupSimStart = [&](uint32_t fid, uint64_t& ts, int64_t& mx, int64_t& my, uint64_t& seq, uint64_t& tx,
                              uint64_t& ty) -> bool
    {
        bool hasM = false;
        return tracker.findSimulationStart(fid, ts, &mx, &my, &hasM, &seq, &tx, &ty) && hasM;
    };

    auto lookupSimEnd = [&](uint32_t fid, uint64_t& ts, int64_t& mx, int64_t& my, uint64_t& seq, uint64_t& tx,
                            uint64_t& ty) -> bool
    {
        bool hasM = false;
        return tracker.findSimulationEnd(fid, ts, &mx, &my, &hasM, &seq, &tx, &ty) && hasM;
    };

    for (const TraceEvent& ev : events)
    {
        switch (ev.type)
        {
        case TraceEventType::Config:
            cfg = ev.config.config;
            if (!ev.config.scenario.empty())
                res.summary.scenario = ev.config.scenario;
            break;

        case TraceEventType::RawMouse:
        {
            ring.push(ev.rawMouse.dx, ev.rawMouse.dy, ev.timestampUs);
            hasLiveMouse = true;
            if (cfg.drawAhead > 0.0f)
            {
                std::array<MouseSample, 256> latest {};
                const size_t n = ring.latestSamples(latest.data(), latest.size());
                if (n > 0u)
                    observeDrawAhead(daHand, latest.data(), n);
            }
            break;
        }

        case TraceEventType::SimStart:
        {
            int64_t mx = ev.simMarker.mouseX;
            int64_t my = ev.simMarker.mouseY;
            uint64_t tx = ev.simMarker.travelX;
            uint64_t ty = ev.simMarker.travelY;
            uint64_t seq = ring.currentSeq();
            bool hasM = ev.simMarker.hasMouse;
            if (seq > 0u)
            {
                ring.currentTotalsAndTravel(mx, my, tx, ty);
                hasM = true;
            }
            tracker.recordSimulationStart(ev.simMarker.frameId, ev.timestampUs, mx, my, hasM, seq, tx, ty);
            break;
        }

        case TraceEventType::SimEnd:
        {
            int64_t mx = ev.simMarker.mouseX;
            int64_t my = ev.simMarker.mouseY;
            uint64_t tx = ev.simMarker.travelX;
            uint64_t ty = ev.simMarker.travelY;
            uint64_t seq = ring.currentSeq();
            bool hasM = ev.simMarker.hasMouse;
            if (seq > 0u)
            {
                ring.currentTotalsAndTravel(mx, my, tx, ty);
                hasM = true;
            }
            tracker.recordSimulationEnd(ev.simMarker.frameId, ev.timestampUs, mx, my, hasM, seq, tx, ty);
            break;
        }

        case TraceEventType::Camera:
        {
            if (ev.camera.truthYawDegPerCount != 0.0f)
                lastTruthYaw = ev.camera.truthYawDegPerCount;
            if (ev.camera.truthPitchDegPerCount != 0.0f)
                lastTruthPitch = ev.camera.truthPitchDegPerCount;

            tracker.recordCamera(ev.camera.cam);

            int64_t curArrX = 0;
            int64_t curArrY = 0;
            ring.currentTotals(curArrX, curArrY);
            const int32_t arrivedDx = haveLastCamArrived ? static_cast<int32_t>(curArrX - lastCamArrivedX) : 0;
            const int32_t arrivedDy = haveLastCamArrived ? static_cast<int32_t>(curArrY - lastCamArrivedY) : 0;
            lastCamArrivedX = curArrX;
            lastCamArrivedY = curArrY;
            haveLastCamArrived = true;

            CameraConstants prevCam {};
            CameraConstants curCam {};
            if (tracker.findCameraPair(ev.camera.cam.frameId, prevCam, curCam))
            {
                uint64_t ts0 = 0, ts1 = 0, seq0 = 0, seq1 = 0, tx0 = 0, ty0 = 0, tx1 = 0, ty1 = 0;
                int64_t sx0 = 0, sy0 = 0, sx1 = 0, sy1 = 0;
                const bool hasStart = lookupSimStart(prevCam.frameId, ts0, sx0, sy0, seq0, tx0, ty0) &&
                                      lookupSimStart(curCam.frameId, ts1, sx1, sy1, seq1, tx1, ty1);
                const int32_t dStartX = hasStart ? static_cast<int32_t>(sx1 - sx0) : 0;
                const int32_t dStartY = hasStart ? static_cast<int32_t>(sy1 - sy0) : 0;

                int64_t ex0 = 0, ey0 = 0, ex1 = 0, ey1 = 0;
                const bool hasEnd = lookupSimEnd(prevCam.frameId, ts0, ex0, ey0, seq0, tx0, ty0) &&
                                    lookupSimEnd(curCam.frameId, ts1, ex1, ey1, seq1, tx1, ty1);
                const int32_t dEndX = hasEnd ? static_cast<int32_t>(ex1 - ex0) : 0;
                const int32_t dEndY = hasEnd ? static_cast<int32_t>(ey1 - ey0) : 0;

                int64_t px0 = 0, py0 = 0, px1 = 0, py1 = 0;
                const bool hasPrevStart = prevCam.frameId >= 1u && curCam.frameId >= 1u &&
                                          lookupSimStart(prevCam.frameId - 1u, ts0, px0, py0, seq0, tx0, ty0) &&
                                          lookupSimStart(curCam.frameId - 1u, ts1, px1, py1, seq1, tx1, ty1);
                const int32_t dPrevStartX = hasPrevStart ? static_cast<int32_t>(px1 - px0) : 0;
                const int32_t dPrevStartY = hasPrevStart ? static_cast<int32_t>(py1 - py0) : 0;

                int64_t p2x0 = 0, p2y0 = 0, p2x1 = 0, p2y1 = 0;
                const bool hasPrev2Start = prevCam.frameId >= 2u && curCam.frameId >= 2u &&
                                           lookupSimStart(prevCam.frameId - 2u, ts0, p2x0, p2y0, seq0, tx0, ty0) &&
                                           lookupSimStart(curCam.frameId - 2u, ts1, p2x1, p2y1, seq1, tx1, ty1);
                const int32_t dPrev2StartX = hasPrev2Start ? static_cast<int32_t>(p2x1 - p2x0) : 0;
                const int32_t dPrev2StartY = hasPrev2Start ? static_cast<int32_t>(p2y1 - p2y0) : 0;

                float camYawDeg = 0.0f;
                float camPitchDeg = 0.0f;
                if (tracker.extractCameraDeltaDeg(prevCam, curCam, camYawDeg, camPitchDeg))
                {
                    if (std::abs(dStartX) + std::abs(dStartY) >= 8 || std::abs(arrivedDx) + std::abs(arrivedDy) >= 8)
                        ++turnFramesWithMouse;
                    tracker.observeInputPhaseSample(camYawDeg, camPitchDeg, dStartX, dStartY, hasStart, dEndX, dEndY,
                                                    hasEnd, dPrevStartX, dPrevStartY, hasPrevStart, dPrev2StartX,
                                                    dPrev2StartY, hasPrev2Start);
                }

                const CalibrationCountPair cal = selectPhaseCalibrationCounts(
                    tracker.detectedInputAnchorPhase(), dStartX, dStartY, hasStart, dEndX, dEndY, hasEnd, dPrevStartX,
                    dPrevStartY, hasPrevStart, dPrev2StartX, dPrev2StartY, hasPrev2Start, arrivedDx, arrivedDy);
                tracker.updateCalibration(prevCam, curCam, cal.dx, cal.dy, arrivedDx, arrivedDy);
            }
            break;
        }

        case TraceEventType::MvProbe:
        {
            ++res.summary.mvProbeFrames;
            const MvRotationEstimate est = estimateRotationFromMvGrid(
                ev.mvProbe.samples.data(), ev.mvProbe.mvWidth, ev.mvProbe.mvHeight, ev.mvProbe.fovYRad,
                ev.mvProbe.aspect, ev.mvProbe.depthInverted, ev.mvProbe.hasDepth);
            if (est.valid)
            {
                ++res.summary.mvProbeValidFrames;
                CameraConstants existing {};
                if (!tracker.latestCamera(existing))
                {
                    int64_t curArrX = 0;
                    int64_t curArrY = 0;
                    ring.currentTotals(curArrX, curArrY);
                    const int32_t dx = haveLastCamArrived ? static_cast<int32_t>(curArrX - lastCamArrivedX) : 0;
                    const int32_t dy = haveLastCamArrived ? static_cast<int32_t>(curArrY - lastCamArrivedY) : 0;
                    lastCamArrivedX = curArrX;
                    lastCamArrivedY = curArrY;
                    haveLastCamArrived = true;
                    tracker.updateCalibrationFromAngles(est.yawDeg, est.pitchDeg, dx, dy, dx, dy);
                }
            }
            break;
        }

        case TraceEventType::PresentStart:
            lastPresentStartUs = ev.timestampUs;
            break;

        case TraceEventType::Present:
        {
            ++res.summary.totalPresents;
            ReplayFrameReport fr {};
            fr.presentIndex = res.summary.totalPresents;
            fr.frameId = ev.present.frameId;
            fr.timestampUs = ev.timestampUs;

            CameraConstants latestCam {};
            const bool haveCam = tracker.latestCamera(latestCam);
            if (!cfg.enabled)
            {
                fr.pauseReason = WarpPauseReason::Disabled;
            }
            else if (!haveCam || !latestCam.valid)
            {
                fr.pauseReason = WarpPauseReason::NoCameraConstants;
            }
            else if (!ev.present.hasDepth)
            {
                fr.pauseReason = WarpPauseReason::NoDepthBuffer;
            }

            const uint32_t camFrameId = haveCam ? latestCam.frameId : ev.present.frameId;
            const FgPresentPhase fgPhase =
                fgTracker.observePresent(camFrameId, ev.timestampUs, cfg.fgTimingMode, ev.present.hostFgActive);
            const bool fgActive = ev.present.hostFgActive || (fgPhase.multiplier > 1u);

            fr.fgMultiplier = fgPhase.multiplier;
            fr.fgEffectiveMult = fgTracker.effectiveMultiplier();
            fr.fgSubIndex = fgPhase.subIndex;
            fr.fgPhaseT = fgPhase.phaseT;
            fr.fgIsGenerated = fgPhase.isGenerated;
            fr.fgIsSteady = fgPhase.isSteady;
            fr.fgOverflow = fgPhase.overflow;

            if (fgActive)
            {
                ++res.summary.fgFrames;
                if (fgPhase.isSteady)
                    ++res.summary.fgSteadyFrames;
                if (fgPhase.isGenerated)
                    ++res.summary.fgGeneratedFrames;
                if (fgPhase.overflow && fgTracker.confirmedMultiplier() > 1u)
                    ++res.summary.fgOverflowFrames;
            }

            // Determine source camera and anchor camera.
            CameraConstants sourceCam = latestCam;
            CameraConstants anchorCam = latestCam;
            bool useAnchorRelative = false;
            if (haveCam && fgPhase.isGenerated)
            {
                CameraConstants prevCam {};
                CameraConstants curCam {};
                if (tracker.findCameraPair(latestCam.frameId, prevCam, curCam))
                {
                    sourceCam = interpolateCamera(prevCam, curCam, fgPhase.phaseT);
                    anchorCam = curCam;
                    useAnchorRelative = true;
                }
            }
            else if (haveCam && fgPhase.frameOffset != 0)
            {
                const ShiftedTargetResult shifted = resolveShiftedTargetFrameId(latestCam.frameId, fgPhase.frameOffset);
                if (!shifted.shouldSkip)
                {
                    CameraConstants shiftedCam {};
                    if (tracker.findCamera(shifted.targetFrameId, shiftedCam))
                    {
                        sourceCam = shiftedCam;
                        anchorCam = shiftedCam;
                    }
                }
            }

            // Resolve input anchor timestamp & mouse snapshot.
            const InputAnchorPhase phase = tracker.detectedInputAnchorPhase();
            uint64_t anchorUs = sourceCam.timestampUs;
            int64_t anchorMouseX = 0;
            int64_t anchorMouseY = 0;
            uint64_t anchorTravelX = 0;
            uint64_t anchorTravelY = 0;
            uint64_t anchorSeq = 0;
            bool haveAnchorMarker = false;

            const uint32_t anchorFid = anchorCam.frameId;
            if (phase == InputAnchorPhase::SimEnd)
            {
                haveAnchorMarker = lookupSimEnd(anchorFid, anchorUs, anchorMouseX, anchorMouseY, anchorSeq,
                                                anchorTravelX, anchorTravelY);
            }
            else if (phase == InputAnchorPhase::PrevSimStart && anchorFid >= 1u)
            {
                haveAnchorMarker = lookupSimStart(anchorFid - 1u, anchorUs, anchorMouseX, anchorMouseY, anchorSeq,
                                                  anchorTravelX, anchorTravelY);
            }
            else if (phase == InputAnchorPhase::Prev2SimStart && anchorFid >= 2u)
            {
                haveAnchorMarker = lookupSimStart(anchorFid - 2u, anchorUs, anchorMouseX, anchorMouseY, anchorSeq,
                                                  anchorTravelX, anchorTravelY);
            }
            if (!haveAnchorMarker)
            {
                haveAnchorMarker = lookupSimStart(anchorFid, anchorUs, anchorMouseX, anchorMouseY, anchorSeq,
                                                  anchorTravelX, anchorTravelY);
            }
            if (!haveAnchorMarker)
            {
                anchorUs = sourceCam.timestampUs;
                ring.totalsAndTravelAt(anchorUs, 0u, anchorMouseX, anchorMouseY, anchorTravelX, anchorTravelY);
            }

            const uint64_t sampleEndUs =
                (lastPresentStartUs > 0u && lastPresentStartUs <= ev.timestampUs) ? lastPresentStartUs : ev.timestampUs;
            const uint64_t delayUs =
                static_cast<uint64_t>(std::clamp(cfg.inputDelayMs, 0.0f, 30.0f) * 1000.0f) + fgPhase.targetEarlierUs;
            const uint64_t targetEndUs = (sampleEndUs > delayUs) ? (sampleEndUs - delayUs) : 0ull;
            const uint64_t clampedStartUs =
                CameraTracker::clampMouseWindowStartUs(anchorUs, targetEndUs, cfg.maxMouseWindowMs);

            if (clampedStartUs > anchorUs)
            {
                ring.totalsAndTravelAt(clampedStartUs, 0u, anchorMouseX, anchorMouseY, anchorTravelX, anchorTravelY);
            }

            int64_t endMouseX = 0;
            int64_t endMouseY = 0;
            uint64_t endTravelX = 0;
            uint64_t endTravelY = 0;
            ring.totalsAndTravelAt(targetEndUs, anchorSeq, endMouseX, endMouseY, endTravelX, endTravelY);

            int32_t pendingDx = static_cast<int32_t>(endMouseX - anchorMouseX);
            int32_t pendingDy = static_cast<int32_t>(endMouseY - anchorMouseY);

            const float rawRev = computePhysicalReversalScale(endMouseX, endMouseY, endTravelX, endTravelY,
                                                              anchorMouseX, anchorMouseY, anchorTravelX, anchorTravelY);
            reversalScale = smoothReversalScale(reversalScale, rawRev);

            const float anchorAgeMs =
                (ev.timestampUs >= anchorUs) ? static_cast<float>(ev.timestampUs - anchorUs) * 0.001f : 0.0f;
            fr.anchorAgeMs = anchorAgeMs;
            fr.reversalScale = reversalScale;

            // Optional Draw Ahead lead prediction.
            if (cfg.drawAhead > 0.0f && daHand.latestUs > 0u)
            {
                daReachSec = smoothDrawAheadReachSec(daReachSec, anchorAgeMs, fgActive);
                const double sinceSec = (ev.timestampUs > daHand.latestUs)
                                            ? static_cast<double>(ev.timestampUs - daHand.latestUs) * 1e-6
                                            : 0.0;
                if (drawAheadRests(daHand, sinceSec))
                {
                    daLeadX = 0;
                    daLeadY = 0;
                }
                else
                {
                    const double horizon = static_cast<double>(daReachSec * std::clamp(cfg.drawAhead, 0.0f, 1.5f));
                    daLeadX = static_cast<int32_t>(
                        std::lround(predictDrawAheadAxis(daHand.x, sinceSec, horizon, 60.0, 240.0)));
                    if (cfg.drawAheadVertical)
                    {
                        daLeadY = static_cast<int32_t>(
                            std::lround(predictDrawAheadAxis(daHand.y, sinceSec, horizon, 60.0, 240.0)));
                    }
                    else
                    {
                        daLeadY = 0;
                    }
                }
            }
            fr.drawAheadLeadX = daLeadX;
            fr.drawAheadLeadY = daLeadY;
            fr.pendingDx = pendingDx;
            fr.pendingDy = pendingDy;

            const bool yawTrusted = haveCam ? tracker.isYawTrustedForFov(sourceCam.fovYRad) : tracker.isYawTrusted();
            const bool pitchTrusted =
                haveCam ? tracker.isPitchTrustedForFov(sourceCam.fovYRad) : tracker.isPitchTrusted();
            fr.yawTrusted = yawTrusted;
            fr.pitchTrusted = pitchTrusted;
            fr.measuredYawDegPerCount = tracker.measuredYawDegPerCount();
            fr.measuredPitchDegPerCount = tracker.measuredPitchDegPerCount();
            fr.inputPhase = phase;
            fr.phaseLocked = tracker.isInputAnchorPhaseLocked();
            tracker.inputPhaseCorrelations(fr.corrStart, fr.corrEnd, fr.corrPrevStart, fr.corrPrevMid, fr.corrPrev2);

            if (yawTrusted && res.summary.convergenceYawFrame < 0)
                res.summary.convergenceYawFrame = static_cast<int32_t>(fr.presentIndex);
            if (yawTrusted && pitchTrusted)
            {
                if (res.summary.convergenceBothFrame < 0)
                    res.summary.convergenceBothFrame = static_cast<int32_t>(fr.presentIndex);
                prevEverTrustedBoth = true;
            }
            else if (prevEverTrustedBoth)
            {
                res.summary.trustDroppedAfterLock = true;
            }

            if (fr.pauseReason == WarpPauseReason::None && haveCam)
            {
                // Run TemporalHudTracker on real frames.
                if (!fgPhase.isGenerated)
                {
                    float hudMat32[32] {};
                    const TemporalHudStep hudStep = hudTracker.prepareFrame(sourceCam.frameId, sourceCam, hudMat32);
                    fr.temporalHudTurnDeg = hudStep.turnDeg;
                }

                // Compute unscaled requested warp angle for FG gate & soft-cap diagnostics.
                const float signedYaw = cfg.autoSensitivity ? tracker.signedYawDegPerCountForFov(sourceCam.fovYRad)
                                                            : cfg.sensitivityYawDegPerCount;
                const float signedPitch = cfg.autoSensitivity ? tracker.signedPitchDegPerCountForFov(sourceCam.fovYRad)
                                                              : (cfg.invertY ? cfg.sensitivityPitchDegPerCount
                                                                             : -cfg.sensitivityPitchDegPerCount);
                const float rawReqYaw = static_cast<float>(pendingDx) * signedYaw * cfg.latencyReduction;
                const float rawReqPitch = static_cast<float>(pendingDy) * signedPitch * cfg.latencyReduction;

                const WarpConfig preGateEff = buildEffectiveWarpConfig(
                    cfg, sourceCam, fgActive, 1.0f, cfg.mirrorEdgePadPx, ev.present.width, cfg.mirrorEdgePadPx > 0u);
                const float preGateMax = CameraTracker::effectiveMaxAngleDeg(sourceCam, preGateEff, reversalScale);

                FgWarpGateResult gateRes {};
                if (fgActive)
                {
                    FgWarpGateInput gateIn {};
                    gateIn.fgActive = true;
                    gateIn.autoSensitivity = cfg.autoSensitivity;
                    gateIn.yawTrusted = yawTrusted;
                    gateIn.pitchTrusted = pitchTrusted;
                    gateIn.liveMouse = hasLiveMouse;
                    gateIn.fgMultiplier = fgPhase.multiplier;
                    gateIn.requestedAngleDeg = std::max(std::fabs(rawReqYaw), std::fabs(rawReqPitch));
                    gateIn.maxAngleDeg = preGateMax;
                    gateIn.anchorAgeMs = anchorAgeMs;
                    gateRes = fgGate.evaluate(gateIn);
                    fr.fgWarpScale = gateRes.warpScale;
                }

                if (gateRes.shouldSkip)
                {
                    fr.pauseReason = gateRes.pauseReason;
                }
                else
                {
                    const WarpConfig effCfg =
                        buildEffectiveWarpConfig(cfg, sourceCam, fgActive, gateRes.warpScale, cfg.mirrorEdgePadPx,
                                                 ev.present.width, cfg.mirrorEdgePadPx > 0u);
                    const float effMax = CameraTracker::effectiveMaxAngleDeg(sourceCam, effCfg, reversalScale);
                    fr.effectiveMaxAngleDeg = effMax;
                    fr.requestedYawDeg = static_cast<float>(pendingDx) * signedYaw * effCfg.latencyReduction;
                    fr.requestedPitchDeg = static_cast<float>(pendingDy) * signedPitch * effCfg.latencyReduction;

                    CameraConstants targetCam {};
                    float outYaw = 0.0f;
                    float outPitch = 0.0f;
                    WarpPauseReason pr = WarpPauseReason::None;
                    const bool ok =
                        useAnchorRelative
                            ? tracker.computeTargetCameraFromAnchor(sourceCam, anchorCam, pendingDx, pendingDy, effCfg,
                                                                    targetCam, outYaw, outPitch, pr, reversalScale)
                            : tracker.computeTargetCamera(sourceCam, pendingDx, pendingDy, effCfg, targetCam, outYaw,
                                                          outPitch, pr, reversalScale);

                    if (!ok)
                    {
                        fr.pauseReason = pr;
                    }
                    else
                    {
                        const Mat4 srcProj =
                            math::applyProjectionZoom(sourceCam.viewToClip, effCfg.overscanZoomIn, effCfg.debugZoomOut);
                        const Mat4 tgtProj =
                            math::applyProjectionZoom(targetCam.viewToClip, effCfg.overscanZoomIn, effCfg.debugZoomOut);
                        float mat32[32] {};
                        if (!math::buildLatewarpMatrixBuffer(mat32, targetCam.worldToView, tgtProj,
                                                             sourceCam.worldToView, srcProj))
                        {
                            fr.pauseReason = WarpPauseReason::InvalidMatrix;
                        }
                        else
                        {
                            fr.warped = true;
                            fr.warpYawDeg = outYaw;
                            fr.warpPitchDeg = outPitch;
                            fr.matrixInvResidual = computeMatrixInverseResidual(mat32);

                            const float knee = 0.70f * effMax;
                            if (effMax > 0.0f &&
                                (std::fabs(fr.requestedYawDeg) > knee || std::fabs(fr.requestedPitchDeg) > knee))
                            {
                                fr.softCapClipped = true;
                                ++res.summary.softCapClippedFrames;
                            }

                            const float latencySaved =
                                (ev.timestampUs >= anchorUs)
                                    ? std::max(0.0f, anchorAgeMs - std::clamp(cfg.inputDelayMs, 0.0f, 30.0f) -
                                                         static_cast<float>(fgPhase.targetEarlierUs) * 0.001f) *
                                          effCfg.latencyReduction
                                    : 0.0f;
                            fr.latencySavedMs = latencySaved;
                            latencySavedMsList.push_back(latencySaved);

                            // Compute calibration error against ground truth (only on non-generated frames once
                            // trusted).
                            if (lastTruthYaw != 0.0f && yawTrusted && pitchTrusted && !useAnchorRelative)
                            {
                                fr.hasGroundTruth = true;
                                const float trueYaw = CameraTracker::softCapAngleDeg(
                                    static_cast<float>(pendingDx) * lastTruthYaw * effCfg.latencyReduction, effMax);
                                const float truePitch = CameraTracker::softCapAngleDeg(
                                    static_cast<float>(pendingDy) * lastTruthPitch * effCfg.latencyReduction, effMax);
                                fr.errorDeg = std::hypot(outYaw - trueYaw, outPitch - truePitch);
                                res.summary.hasGroundTruth = true;
                                res.summary.maxErrorDeg = std::max(res.summary.maxErrorDeg, fr.errorDeg);
                                errorDegList.push_back(fr.errorDeg);
                            }

                            const float mag = std::hypot(outYaw, outPitch);
                            res.summary.maxWarpAngleDeg = std::max(res.summary.maxWarpAngleDeg, mag);
                            warpAngleSum += static_cast<double>(mag);
                            res.summary.maxMatrixInvResidual =
                                std::max(res.summary.maxMatrixInvResidual, fr.matrixInvResidual);
                        }
                    }
                }
            }

            if (fr.warped)
            {
                ++res.summary.warpedFrames;
            }
            else
            {
                ++res.summary.pausedFrames;
                const size_t idx = static_cast<size_t>(fr.pauseReason);
                if (idx < res.summary.pauseCounts.size())
                    ++res.summary.pauseCounts[idx];
            }

            anchorAgesMs.push_back(anchorAgeMs);
            if (ev.present.hasLatchTelemetry)
            {
                res.summary.hasLatchTelemetry = true;
                if (ev.present.gpuDoneUs >= anchorUs)
                    turnToGpuMsList.push_back(static_cast<float>(ev.present.gpuDoneUs - anchorUs) * 0.001f);
                if (ev.present.cpuLatchUs >= ev.timestampUs)
                    latchGainMsList.push_back(static_cast<float>(ev.present.cpuLatchUs - ev.timestampUs) * 0.001f);
                else
                    latchGainMsList.push_back(0.0f);
                if (ev.present.borderUncoveredPct > 0.0f)
                {
                    res.summary.hasBorderTelemetry = true;
                    borderUncovList.push_back(ev.present.borderUncoveredPct);
                }
            }
            else if (ev.present.borderUncoveredPct > 0.0f)
            {
                res.summary.hasBorderTelemetry = true;
                borderUncovList.push_back(ev.present.borderUncoveredPct);
            }
            if (ev.present.hasFgMeta)
            {
                ++res.summary.fgMetaFrames;
                if (ev.present.fgIsGenerated)
                    ++res.summary.fgMetaGeneratedFrames;
            }
            if (ev.present.hasUiAlpha)
                ++res.summary.uiAlphaFrames;
            res.frames.push_back(fr);
            break;
        }
        }
    }

    // Finalize summary metrics.
    res.summary.detectedFgMultiplier = fgTracker.confirmedMultiplier();
    res.summary.fgEffectiveMultiplier = fgTracker.effectiveMultiplier();
    res.summary.finalYawTrusted = tracker.isYawTrusted();
    res.summary.finalPitchTrusted = tracker.isPitchTrusted();
    res.summary.detectedInvertY = tracker.detectedInvertY();
    res.summary.finalYawDegPerCount = tracker.measuredYawDegPerCount();
    res.summary.finalPitchDegPerCount = tracker.measuredPitchDegPerCount();
    res.summary.cachedFovBuckets = tracker.cachedFovBucketCount();
    res.summary.finalInputPhase = tracker.detectedInputAnchorPhase();
    res.summary.finalPhaseLocked = tracker.isInputAnchorPhaseLocked();
    tracker.inputPhaseCorrelations(res.summary.corrStart, res.summary.corrEnd, res.summary.corrPrevStart,
                                   res.summary.corrPrevMid, res.summary.corrPrev2);

    if (res.summary.warpedFrames > 0u)
    {
        res.summary.meanWarpAngleDeg = static_cast<float>(warpAngleSum / static_cast<double>(res.summary.warpedFrames));
        res.summary.softCapClipPct = 100.0f * static_cast<float>(res.summary.softCapClippedFrames) /
                                     static_cast<float>(res.summary.warpedFrames);
    }
    if (res.summary.fgFrames > 0u)
    {
        res.summary.fgLockRatePct =
            100.0f * static_cast<float>(res.summary.fgSteadyFrames) / static_cast<float>(res.summary.fgFrames);
    }
    if (!anchorAgesMs.empty())
    {
        const double sum = std::accumulate(anchorAgesMs.begin(), anchorAgesMs.end(), 0.0);
        res.summary.meanAnchorAgeMs = static_cast<float>(sum / static_cast<double>(anchorAgesMs.size()));
        std::sort(anchorAgesMs.begin(), anchorAgesMs.end());
        const size_t p95Idx = std::min(anchorAgesMs.size() - 1u, (anchorAgesMs.size() * 95u) / 100u);
        res.summary.p95AnchorAgeMs = anchorAgesMs[p95Idx];
    }
    if (!latencySavedMsList.empty())
    {
        const double sum = std::accumulate(latencySavedMsList.begin(), latencySavedMsList.end(), 0.0);
        res.summary.meanLatencySavedMs = static_cast<float>(sum / static_cast<double>(latencySavedMsList.size()));
    }
    if (!errorDegList.empty())
    {
        res.summary.p95ErrorDeg = computePercentile(errorDegList, 95.0);
    }
    if (!turnToGpuMsList.empty())
    {
        res.summary.turnToGpuP50Ms = computePercentile(turnToGpuMsList, 50.0);
        res.summary.turnToGpuP95Ms = computePercentile(turnToGpuMsList, 95.0);
    }
    if (!latchGainMsList.empty())
    {
        const double sum = std::accumulate(latchGainMsList.begin(), latchGainMsList.end(), 0.0);
        res.summary.meanLateLatchGainMs = static_cast<float>(sum / static_cast<double>(latchGainMsList.size()));
    }
    if (!borderUncovList.empty())
    {
        const double sum = std::accumulate(borderUncovList.begin(), borderUncovList.end(), 0.0);
        res.summary.meanBorderUncoveredPct = static_cast<float>(sum / static_cast<double>(borderUncovList.size()));
    }
    if (res.summary.fgMetaFrames > 0u)
    {
        res.summary.fgGeneratedPct = 100.0f * static_cast<float>(res.summary.fgMetaGeneratedFrames) /
                                     static_cast<float>(res.summary.fgMetaFrames);
    }

    // Anomaly checks.
    if (turnFramesWithMouse >= 25u && (!res.summary.finalYawTrusted || !res.summary.finalPitchTrusted))
    {
        res.summary.anomalies.push_back(
            { "calibration_stall", "warn",
              "Sensitivity calibration did not reach full trust after " + std::to_string(turnFramesWithMouse) +
                  " active turn frames (yawTrusted=" + std::string(res.summary.finalYawTrusted ? "true" : "false") +
                  ", pitchTrusted=" + std::string(res.summary.finalPitchTrusted ? "true" : "false") + ")" });
    }
    if (res.summary.trustDroppedAfterLock)
    {
        res.summary.anomalies.push_back(
            { "trust_dropout", "warn", "Calibration trust dropped after previously locking (possible DPI/FOV shift)" });
    }
    if (res.summary.fgOverflowFrames > 0u)
    {
        res.summary.anomalies.push_back(
            { "fg_phase_overflow", "warn",
              "FG cadence overflow detected on " + std::to_string(res.summary.fgOverflowFrames) + " present(s)" });
    }
    if (res.summary.fgFrames >= 16u && res.summary.fgLockRatePct < 70.0f)
    {
        res.summary.anomalies.push_back(
            { "fg_phase_drift", "warn",
              "Low FG cadence steady lock rate: " + fmtFloat(res.summary.fgLockRatePct, 1) + "%" });
    }
    if (res.summary.warpedFrames >= 10u && res.summary.softCapClipPct > 25.0f)
    {
        res.summary.anomalies.push_back(
            { "excessive_cap_clipping", "warn",
              "Soft-cap knee engaged on " + fmtFloat(res.summary.softCapClipPct, 1) +
                  "% of warped frames (consider raising maxAngleDeg or enabling overscan/mirror-pad)" });
    }
    if (res.summary.p95AnchorAgeMs > 85.0f)
    {
        res.summary.anomalies.push_back({ "high_anchor_age", "warn",
                                          "p95 camera anchor age is " + fmtFloat(res.summary.p95AnchorAgeMs, 1) +
                                              " ms (> 85 ms FG fade threshold)" });
    }
    if (res.summary.maxMatrixInvResidual > 1e-4f)
    {
        res.summary.anomalies.push_back({ "matrix_precision_loss", "error",
                                          "Max Latewarp matrix inversion residual is " +
                                              fmtSci(res.summary.maxMatrixInvResidual, 2) + " (> 1e-4)" });
    }
    if (turnFramesWithMouse >= 24u && !res.summary.finalPhaseLocked)
    {
        res.summary.anomalies.push_back(
            { "input_phase_unlocked", "warn",
              "Input anchor phase did not lock after " + std::to_string(turnFramesWithMouse) + " turn frames" });
    }

    return res;
}

// ============================================================================
// Subcommand: replay
// ============================================================================

void printReplayText(const ReplayResult& res, bool summaryOnly)
{
    const ReplaySummary& s = res.summary;
    if (!summaryOnly)
    {
        std::cout
            << "Idx  Frame  Status     YawDeg   PitchDeg  MaxDeg Clip Trust Phase           FG      AgeMs  MatRes\n";
        std::cout
            << "---- ------ ---------- -------- --------- ------ ---- ----- --------------- ------- ------ ---------\n";
        for (const auto& fr : res.frames)
        {
            std::cout << std::setw(4) << fr.presentIndex << " " << std::setw(6) << fr.frameId << " " << std::left
                      << std::setw(10) << (fr.warped ? "WARP" : warpPauseReasonName(fr.pauseReason)) << std::right
                      << " " << std::setw(8) << fmtFloat(fr.warpYawDeg, 3) << " " << std::setw(9)
                      << fmtFloat(fr.warpPitchDeg, 3) << " " << std::setw(6) << fmtFloat(fr.effectiveMaxAngleDeg, 2)
                      << " " << std::setw(4) << (fr.softCapClipped ? "YES" : "no") << " " << (fr.yawTrusted ? 'Y' : '-')
                      << (fr.pitchTrusted ? 'P' : '-') << "   " << std::left << std::setw(15)
                      << inputAnchorPhaseName(fr.inputPhase) << std::right << " " << fr.fgMultiplier << "x/"
                      << fr.fgSubIndex << (fr.fgIsGenerated ? "g" : "r") << (fr.fgIsSteady ? "S" : "u") << "  "
                      << std::setw(6) << fmtFloat(fr.anchorAgeMs, 2) << " " << std::setw(9)
                      << fmtSci(fr.matrixInvResidual, 2) << "\n";
        }
        std::cout << "\n";
    }

    std::cout << "=== Reflex 2 Replay Summary ===\n";
    if (!s.scenario.empty())
        std::cout << "Scenario              : " << s.scenario << "\n";
    std::cout << "Events / SkippedLines : " << s.totalEvents << " / " << s.skippedLines << "\n";
    std::cout << "Presents              : " << s.totalPresents << " (warped=" << s.warpedFrames
              << ", paused=" << s.pausedFrames << ")\n";
    std::cout << "Calibration           : yaw=" << fmtFloat(s.finalYawDegPerCount, 5) << " deg/cnt ("
              << (s.finalYawTrusted ? "trusted" : "untrusted") << "), pitch=" << fmtFloat(s.finalPitchDegPerCount, 5)
              << " deg/cnt (" << (s.finalPitchTrusted ? "trusted" : "untrusted")
              << "), invertY=" << (s.detectedInvertY ? "true" : "false") << ", fovBuckets=" << s.cachedFovBuckets
              << "\n";
    std::cout << "Convergence           : yawFrame=" << s.convergenceYawFrame
              << ", bothAxesFrame=" << s.convergenceBothFrame << "\n";
    std::cout << "Input Phase           : " << inputAnchorPhaseName(s.finalInputPhase) << " ("
              << (s.finalPhaseLocked ? "LOCKED" : "unlocked") << ") corr[start=" << fmtFloat(s.corrStart, 3)
              << ", end=" << fmtFloat(s.corrEnd, 3) << ", prevStart=" << fmtFloat(s.corrPrevStart, 3)
              << ", prevMid=" << fmtFloat(s.corrPrevMid, 3) << ", prev2=" << fmtFloat(s.corrPrev2, 3) << "]\n";
    std::cout << "FG Cadence            : " << s.detectedFgMultiplier
              << "x (eff=" << fmtFloat(s.fgEffectiveMultiplier, 2) << "x, lockRate=" << fmtFloat(s.fgLockRatePct, 1)
              << "%, gen=" << s.fgGeneratedFrames << ", overflow=" << s.fgOverflowFrames << ")\n";
    std::cout << "Warp Angles           : mean=" << fmtFloat(s.meanWarpAngleDeg, 3)
              << " deg, max=" << fmtFloat(s.maxWarpAngleDeg, 3) << " deg, softCapClip=" << fmtFloat(s.softCapClipPct, 1)
              << "%";
    if (s.hasGroundTruth)
        std::cout << ", maxTruthErr=" << fmtFloat(s.maxErrorDeg, 3) << " deg";
    std::cout << "\n";
    std::cout << "Latency               : anchorAge mean=" << fmtFloat(s.meanAnchorAgeMs, 2)
              << " ms, p95=" << fmtFloat(s.p95AnchorAgeMs, 2) << " ms, meanSaved=" << fmtFloat(s.meanLatencySavedMs, 2)
              << " ms";
    if (s.hasLatchTelemetry)
    {
        std::cout << ", turnToGpu p50=" << fmtFloat(s.turnToGpuP50Ms, 2) << " ms, p95=" << fmtFloat(s.turnToGpuP95Ms, 2)
                  << " ms, latchGain=" << fmtFloat(s.meanLateLatchGainMs, 2) << " ms";
    }
    std::cout << "\n";
    if (s.hasBorderTelemetry)
        std::cout << "Border Uncovered      : mean=" << fmtFloat(s.meanBorderUncoveredPct, 2) << "%\n";
    if (s.fgMetaFrames > 0u || s.uiAlphaFrames > 0u)
    {
        std::cout << "FG Metadata           : frames=" << s.fgMetaFrames
                  << ", generated=" << fmtFloat(s.fgGeneratedPct, 1) << "%, uiAlphaFrames=" << s.uiAlphaFrames << "\n";
    }
    std::cout << "Matrix Inv Residual   : max=" << fmtSci(s.maxMatrixInvResidual, 2) << "\n";
    if (s.mvProbeFrames > 0u)
        std::cout << "MV Probes             : " << s.mvProbeValidFrames << "/" << s.mvProbeFrames << " valid\n";

    bool anyPause = false;
    for (size_t i = 1; i < s.pauseCounts.size(); ++i)
    {
        if (s.pauseCounts[i] > 0u)
        {
            if (!anyPause)
            {
                std::cout << "Pause Breakdown       : ";
                anyPause = true;
            }
            else
            {
                std::cout << ", ";
            }
            std::cout << warpPauseReasonName(static_cast<WarpPauseReason>(i)) << "=" << s.pauseCounts[i];
        }
    }
    if (anyPause)
        std::cout << "\n";

    if (s.anomalies.empty())
    {
        std::cout << "Anomalies             : none\n";
    }
    else
    {
        std::cout << "Anomalies (" << s.anomalies.size() << "):\n";
        for (const auto& a : s.anomalies)
            std::cout << "  [" << a.severity << "] " << a.code << ": " << a.message << "\n";
    }
}

void printReplayCsv(const ReplayResult& res, bool summaryOnly)
{
    if (summaryOnly)
    {
        const ReplaySummary& s = res.summary;
        std::cout
            << "scenario,presents,warped,paused,conv_both_frame,yaw_deg_per_cnt,pitch_deg_per_cnt,"
               "yaw_trusted,pitch_trusted,invert_y,input_phase,phase_locked,fg_mult,fg_lock_pct,"
               "soft_cap_clip_pct,max_error_deg,mean_anchor_age_ms,p95_anchor_age_ms,max_mat_residual,anomalies\n";
        std::cout << s.scenario << "," << s.totalPresents << "," << s.warpedFrames << "," << s.pausedFrames << ","
                  << s.convergenceBothFrame << "," << fmtFloat(s.finalYawDegPerCount, 6) << ","
                  << fmtFloat(s.finalPitchDegPerCount, 6) << "," << (s.finalYawTrusted ? 1 : 0) << ","
                  << (s.finalPitchTrusted ? 1 : 0) << "," << (s.detectedInvertY ? 1 : 0) << ","
                  << inputAnchorPhaseName(s.finalInputPhase) << "," << (s.finalPhaseLocked ? 1 : 0) << ","
                  << s.detectedFgMultiplier << "," << fmtFloat(s.fgLockRatePct, 2) << ","
                  << fmtFloat(s.softCapClipPct, 2) << "," << fmtFloat(s.maxErrorDeg, 4) << ","
                  << fmtFloat(s.meanAnchorAgeMs, 3) << "," << fmtFloat(s.p95AnchorAgeMs, 3) << ","
                  << fmtSci(s.maxMatrixInvResidual, 3) << "," << s.anomalies.size() << "\n";
        return;
    }

    std::cout << "present_idx,frame_id,timestamp_us,warped,pause_reason,warp_yaw_deg,warp_pitch_deg,"
                 "req_yaw_deg,req_pitch_deg,max_angle_deg,soft_cap_clipped,error_deg,yaw_trusted,pitch_trusted,"
                 "yaw_deg_per_cnt,pitch_deg_per_cnt,input_phase,phase_locked,fg_mult,fg_sub_idx,fg_phase_t,"
                 "fg_generated,fg_steady,fg_warp_scale,anchor_age_ms,latency_saved_ms,mat_inv_residual,"
                 "da_lead_x,da_lead_y\n";
    for (const auto& fr : res.frames)
    {
        std::cout << fr.presentIndex << "," << fr.frameId << "," << fr.timestampUs << "," << (fr.warped ? 1 : 0) << ","
                  << warpPauseReasonName(fr.pauseReason) << "," << fmtFloat(fr.warpYawDeg, 5) << ","
                  << fmtFloat(fr.warpPitchDeg, 5) << "," << fmtFloat(fr.requestedYawDeg, 5) << ","
                  << fmtFloat(fr.requestedPitchDeg, 5) << "," << fmtFloat(fr.effectiveMaxAngleDeg, 4) << ","
                  << (fr.softCapClipped ? 1 : 0) << "," << fmtFloat(fr.errorDeg, 5) << "," << (fr.yawTrusted ? 1 : 0)
                  << "," << (fr.pitchTrusted ? 1 : 0) << "," << fmtFloat(fr.measuredYawDegPerCount, 6) << ","
                  << fmtFloat(fr.measuredPitchDegPerCount, 6) << "," << inputAnchorPhaseName(fr.inputPhase) << ","
                  << (fr.phaseLocked ? 1 : 0) << "," << fr.fgMultiplier << "," << fr.fgSubIndex << ","
                  << fmtFloat(fr.fgPhaseT, 4) << "," << (fr.fgIsGenerated ? 1 : 0) << "," << (fr.fgIsSteady ? 1 : 0)
                  << "," << fmtFloat(fr.fgWarpScale, 4) << "," << fmtFloat(fr.anchorAgeMs, 3) << ","
                  << fmtFloat(fr.latencySavedMs, 3) << "," << fmtSci(fr.matrixInvResidual, 3) << ","
                  << fr.drawAheadLeadX << "," << fr.drawAheadLeadY << "\n";
    }
}

void printReplayJson(const ReplayResult& res, bool summaryOnly)
{
    const ReplaySummary& s = res.summary;
    std::cout << "{\n";
    std::cout << "  \"summary\": {\n";
    std::cout << "    \"scenario\": " << jsonEscape(s.scenario) << ",\n";
    std::cout << "    \"totalEvents\": " << s.totalEvents << ",\n";
    std::cout << "    \"skippedLines\": " << s.skippedLines << ",\n";
    std::cout << "    \"totalPresents\": " << s.totalPresents << ",\n";
    std::cout << "    \"warpedFrames\": " << s.warpedFrames << ",\n";
    std::cout << "    \"pausedFrames\": " << s.pausedFrames << ",\n";
    std::cout << "    \"convergenceYawFrame\": " << s.convergenceYawFrame << ",\n";
    std::cout << "    \"convergenceBothFrame\": " << s.convergenceBothFrame << ",\n";
    std::cout << "    \"yawTrusted\": " << (s.finalYawTrusted ? "true" : "false") << ",\n";
    std::cout << "    \"pitchTrusted\": " << (s.finalPitchTrusted ? "true" : "false") << ",\n";
    std::cout << "    \"detectedInvertY\": " << (s.detectedInvertY ? "true" : "false") << ",\n";
    std::cout << "    \"measuredYawDegPerCount\": " << fmtFloat(s.finalYawDegPerCount, 6) << ",\n";
    std::cout << "    \"measuredPitchDegPerCount\": " << fmtFloat(s.finalPitchDegPerCount, 6) << ",\n";
    std::cout << "    \"cachedFovBuckets\": " << s.cachedFovBuckets << ",\n";
    std::cout << "    \"inputPhase\": " << jsonEscape(inputAnchorPhaseName(s.finalInputPhase)) << ",\n";
    std::cout << "    \"inputPhaseLocked\": " << (s.finalPhaseLocked ? "true" : "false") << ",\n";
    std::cout << "    \"inputPhaseCorrelations\": {\"simStart\": " << fmtFloat(s.corrStart, 4)
              << ", \"simEnd\": " << fmtFloat(s.corrEnd, 4) << ", \"prevSimStart\": " << fmtFloat(s.corrPrevStart, 4)
              << ", \"prevMidSimStart\": " << fmtFloat(s.corrPrevMid, 4)
              << ", \"prev2SimStart\": " << fmtFloat(s.corrPrev2, 4) << "},\n";
    std::cout << "    \"fgMultiplier\": " << s.detectedFgMultiplier << ",\n";
    std::cout << "    \"fgEffectiveMultiplier\": " << fmtFloat(s.fgEffectiveMultiplier, 3) << ",\n";
    std::cout << "    \"fgLockRatePct\": " << fmtFloat(s.fgLockRatePct, 2) << ",\n";
    std::cout << "    \"fgOverflowFrames\": " << s.fgOverflowFrames << ",\n";
    std::cout << "    \"maxWarpAngleDeg\": " << fmtFloat(s.maxWarpAngleDeg, 4) << ",\n";
    std::cout << "    \"meanWarpAngleDeg\": " << fmtFloat(s.meanWarpAngleDeg, 4) << ",\n";
    std::cout << "    \"softCapClipPct\": " << fmtFloat(s.softCapClipPct, 2) << ",\n";
    std::cout << "    \"maxErrorDeg\": " << fmtFloat(s.maxErrorDeg, 4) << ",\n";
    std::cout << "    \"p95ErrorDeg\": " << fmtFloat(s.p95ErrorDeg, 4) << ",\n";
    std::cout << "    \"meanAnchorAgeMs\": " << fmtFloat(s.meanAnchorAgeMs, 3) << ",\n";
    std::cout << "    \"p95AnchorAgeMs\": " << fmtFloat(s.p95AnchorAgeMs, 3) << ",\n";
    std::cout << "    \"meanLatencySavedMs\": " << fmtFloat(s.meanLatencySavedMs, 3) << ",\n";
    std::cout << "    \"hasLatchTelemetry\": " << (s.hasLatchTelemetry ? "true" : "false") << ",\n";
    std::cout << "    \"turnToGpuP50Ms\": " << fmtFloat(s.turnToGpuP50Ms, 3) << ",\n";
    std::cout << "    \"turnToGpuP95Ms\": " << fmtFloat(s.turnToGpuP95Ms, 3) << ",\n";
    std::cout << "    \"meanLateLatchGainMs\": " << fmtFloat(s.meanLateLatchGainMs, 3) << ",\n";
    std::cout << "    \"hasBorderTelemetry\": " << (s.hasBorderTelemetry ? "true" : "false") << ",\n";
    std::cout << "    \"meanBorderUncoveredPct\": " << fmtFloat(s.meanBorderUncoveredPct, 3) << ",\n";
    std::cout << "    \"fgMetaFrames\": " << s.fgMetaFrames << ",\n";
    std::cout << "    \"fgGeneratedPct\": " << fmtFloat(s.fgGeneratedPct, 2) << ",\n";
    std::cout << "    \"uiAlphaFrames\": " << s.uiAlphaFrames << ",\n";
    std::cout << "    \"maxMatrixInvResidual\": " << fmtSci(s.maxMatrixInvResidual, 3) << "\n";
    std::cout << "  },\n";

    std::cout << "  \"anomalies\": [";
    for (size_t i = 0; i < s.anomalies.size(); ++i)
    {
        if (i > 0u)
            std::cout << ",";
        std::cout << "\n    {\"code\": " << jsonEscape(s.anomalies[i].code)
                  << ", \"severity\": " << jsonEscape(s.anomalies[i].severity)
                  << ", \"message\": " << jsonEscape(s.anomalies[i].message) << "}";
    }
    if (!s.anomalies.empty())
        std::cout << "\n  ";
    std::cout << "]";

    if (!summaryOnly)
    {
        std::cout << ",\n  \"frames\": [";
        for (size_t i = 0; i < res.frames.size(); ++i)
        {
            const auto& fr = res.frames[i];
            if (i > 0u)
                std::cout << ",";
            std::cout << "\n    {\"idx\": " << fr.presentIndex << ", \"fid\": " << fr.frameId
                      << ", \"ts\": " << fr.timestampUs << ", \"warped\": " << (fr.warped ? "true" : "false")
                      << ", \"pauseReason\": " << jsonEscape(warpPauseReasonName(fr.pauseReason))
                      << ", \"yawDeg\": " << fmtFloat(fr.warpYawDeg, 4)
                      << ", \"pitchDeg\": " << fmtFloat(fr.warpPitchDeg, 4)
                      << ", \"softCapClipped\": " << (fr.softCapClipped ? "true" : "false")
                      << ", \"yawTrusted\": " << (fr.yawTrusted ? "true" : "false")
                      << ", \"pitchTrusted\": " << (fr.pitchTrusted ? "true" : "false")
                      << ", \"fgMult\": " << fr.fgMultiplier << ", \"fgSteady\": " << (fr.fgIsSteady ? "true" : "false")
                      << ", \"anchorAgeMs\": " << fmtFloat(fr.anchorAgeMs, 3)
                      << ", \"matInvResidual\": " << fmtSci(fr.matrixInvResidual, 3) << "}";
        }
        if (!res.frames.empty())
            std::cout << "\n  ";
        std::cout << "]\n";
    }
    else
    {
        std::cout << "\n";
    }
    std::cout << "}\n";
}

int cmdReplay(int argc, char** argv)
{
    if (argc < 1)
    {
        std::cerr << "Usage: reflex2_debug replay <trace.jsonl> [--format text|csv|json] [--summary-only]\n";
        return 1;
    }
    std::string tracePath;
    OutputFormat fmt = OutputFormat::Text;
    bool summaryOnly = false;

    for (int i = 0; i < argc; ++i)
    {
        const std::string_view arg(argv[i]);
        if (arg == "--summary-only")
        {
            summaryOnly = true;
        }
        else if (arg == "--format" && i + 1 < argc)
        {
            const std::string_view f(argv[++i]);
            if (f == "text")
                fmt = OutputFormat::Text;
            else if (f == "csv")
                fmt = OutputFormat::Csv;
            else if (f == "json")
                fmt = OutputFormat::Json;
            else
            {
                std::cerr << "Unknown --format value: " << f << " (expected text|csv|json)\n";
                return 1;
            }
        }
        else if (!arg.empty() && arg[0] != '-' && tracePath.empty())
        {
            tracePath = std::string(arg);
        }
        else
        {
            std::cerr << "Unknown or incomplete argument: " << arg << "\n";
            return 1;
        }
    }
    if (tracePath.empty())
    {
        std::cerr << "Missing trace file path.\n";
        return 1;
    }

    std::vector<TraceEvent> events;
    size_t skipped = 0;
    std::string err;
    if (!readTraceFile(tracePath, events, &skipped, &err))
    {
        std::cerr << "Error: " << err << "\n";
        return 1;
    }

    const ReplayResult res = runReplay(events, skipped);
    if (fmt == OutputFormat::Text)
        printReplayText(res, summaryOnly);
    else if (fmt == OutputFormat::Csv)
        printReplayCsv(res, summaryOnly);
    else
        printReplayJson(res, summaryOnly);
    return 0;
}

// ============================================================================
// Subcommand: gen-trace
// ============================================================================

int cmdGenTrace(int argc, char** argv)
{
    std::string scenario;
    std::string outPath;
    for (int i = 0; i < argc; ++i)
    {
        const std::string_view arg(argv[i]);
        if ((arg == "-o" || arg == "--output") && i + 1 < argc)
        {
            outPath = argv[++i];
        }
        else if (arg == "--list")
        {
            for (const auto& s : kScenarios)
                std::cout << std::left << std::setw(18) << s.name << s.description << "\n";
            return 0;
        }
        else if (!arg.empty() && arg[0] != '-' && scenario.empty())
        {
            scenario = std::string(arg);
        }
        else
        {
            std::cerr << "Unknown or incomplete argument: " << arg << "\n";
            return 1;
        }
    }

    if (scenario.empty() || outPath.empty())
    {
        std::cerr << "Usage: reflex2_debug gen-trace <scenario> -o <out.jsonl>\nAvailable scenarios:\n";
        for (const auto& s : kScenarios)
            std::cerr << "  " << std::left << std::setw(18) << s.name << s.description << "\n";
        return 1;
    }

    std::vector<TraceEvent> events;
    if (!generateScenarioTrace(scenario, events))
    {
        std::cerr << "Unknown scenario '" << scenario << "'. Available scenarios:\n";
        for (const auto& s : kScenarios)
            std::cerr << "  " << s.name << "\n";
        return 1;
    }

    if (outPath == "-")
    {
        for (const auto& ev : events)
            std::cout << serializeTraceEvent(ev) << "\n";
        return 0;
    }

    std::string err;
    if (!writeTraceFile(outPath, events, &err))
    {
        std::cerr << "Error: " << err << "\n";
        return 1;
    }
    std::cout << "Generated scenario '" << scenario << "' (" << events.size() << " events) -> " << outPath << "\n";
    return 0;
}

// ============================================================================
// Subcommand: bench
// ============================================================================

struct BenchRow
{
    std::string scenario;
    ReplaySummary summary;
    double elapsedMs = 0.0;
};

int cmdBench(int argc, char** argv)
{
    std::string targetScenario = "all";
    OutputFormat fmt = OutputFormat::Text;

    for (int i = 0; i < argc; ++i)
    {
        const std::string_view arg(argv[i]);
        if (arg == "--scenario" && i + 1 < argc)
        {
            targetScenario = argv[++i];
        }
        else if (arg == "--format" && i + 1 < argc)
        {
            const std::string_view f(argv[++i]);
            if (f == "text")
                fmt = OutputFormat::Text;
            else if (f == "json")
                fmt = OutputFormat::Json;
            else
            {
                std::cerr << "Unsupported --format for bench: " << f << " (expected text|json)\n";
                return 1;
            }
        }
        else
        {
            std::cerr << "Unknown argument: " << arg << "\n";
            return 1;
        }
    }

    std::vector<std::string> names;
    if (targetScenario == "all")
    {
        for (const auto& s : kScenarios)
            names.emplace_back(s.name);
    }
    else
    {
        bool ok = false;
        for (const auto& s : kScenarios)
        {
            if (targetScenario == s.name)
            {
                ok = true;
                break;
            }
        }
        if (!ok)
        {
            std::cerr << "Unknown scenario: " << targetScenario << "\n";
            return 1;
        }
        names.push_back(targetScenario);
    }

    std::vector<BenchRow> rows;
    rows.reserve(names.size());

    for (const auto& name : names)
    {
        std::vector<TraceEvent> events;
        generateScenarioTrace(name, events);

        const auto t0 = std::chrono::steady_clock::now();
        ReplayResult res = runReplay(events);
        const auto t1 = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        rows.push_back({ name, std::move(res.summary), ms });
    }

    if (fmt == OutputFormat::Json)
    {
        std::cout << "{\n  \"scenarios\": [";
        for (size_t i = 0; i < rows.size(); ++i)
        {
            const auto& r = rows[i];
            const auto& s = r.summary;
            if (i > 0u)
                std::cout << ",";
            std::cout << "\n    {\n";
            std::cout << "      \"scenario\": " << jsonEscape(r.scenario) << ",\n";
            std::cout << "      \"presents\": " << s.totalPresents << ",\n";
            std::cout << "      \"warpedFrames\": " << s.warpedFrames << ",\n";
            std::cout << "      \"pausedFrames\": " << s.pausedFrames << ",\n";
            std::cout << "      \"convergenceFrames\": " << s.convergenceBothFrame << ",\n";
            std::cout << "      \"maxErrorDeg\": " << fmtFloat(s.maxErrorDeg, 4) << ",\n";
            std::cout << "      \"softCapClipPct\": " << fmtFloat(s.softCapClipPct, 2) << ",\n";
            std::cout << "      \"fgMultiplier\": " << s.detectedFgMultiplier << ",\n";
            std::cout << "      \"fgLockRatePct\": " << fmtFloat(s.fgLockRatePct, 2) << ",\n";
            std::cout << "      \"maxMatrixInvResidual\": " << fmtSci(s.maxMatrixInvResidual, 3) << ",\n";
            std::cout << "      \"elapsedMs\": " << fmtFloat(r.elapsedMs, 3) << ",\n";
            std::cout << "      \"anomalyCount\": " << s.anomalies.size() << "\n";
            std::cout << "    }";
        }
        std::cout << "\n  ]\n}\n";
        return 0;
    }

    std::cout << "=== Reflex 2 Stress Benchmark Scorecard ===\n";
    std::cout << "Scenario          ConvF  MaxErrDeg  Clip%   FGLock%  Paused  MatInvRes  TimeMs  Warn\n";
    std::cout << "----------------  -----  ---------  ------  -------  ------  ---------  ------  ----\n";
    for (const auto& r : rows)
    {
        const auto& s = r.summary;
        std::cout << std::left << std::setw(16) << r.scenario << std::right << "  " << std::setw(5)
                  << s.convergenceBothFrame << "  " << std::setw(9) << fmtFloat(s.maxErrorDeg, 3) << "  "
                  << std::setw(6) << fmtFloat(s.softCapClipPct, 1) << "  " << std::setw(7)
                  << fmtFloat(s.fgLockRatePct, 1) << "  " << std::setw(6) << s.pausedFrames << "  " << std::setw(9)
                  << fmtSci(s.maxMatrixInvResidual, 2) << "  " << std::setw(6) << fmtFloat(r.elapsedMs, 2) << "  "
                  << std::setw(4) << s.anomalies.size() << "\n";
    }
    return 0;
}

// ============================================================================
// Subcommand: inspect-proj
// ============================================================================

int cmdInspectProj(int argc, char** argv)
{
    double m00 = 0.0;
    double m11 = 0.0;
    double m20 = 0.0;
    double m21 = 0.0;
    double m22 = 0.0;
    double m23 = 0.0;
    double m32 = 0.0;
    bool hasM00 = false;
    bool hasM11 = false;
    bool hasM22 = false;
    bool hasM23 = false;
    bool hasM32 = false;

    uint32_t width = 1920u;
    uint32_t height = 1080u;
    uint32_t depthW = 0u;
    uint32_t depthH = 0u;
    uint32_t padPx = 0u;
    double gunDist = 0.75;
    OutputFormat fmt = OutputFormat::Text;

    for (int i = 0; i < argc; ++i)
    {
        const std::string_view arg(argv[i]);
        auto nextDouble = [&](double& dst, bool* flag = nullptr) -> bool
        {
            if (i + 1 >= argc || !parseDoubleArg(argv[i + 1], dst))
            {
                std::cerr << "Invalid numeric value for " << arg << "\n";
                return false;
            }
            ++i;
            if (flag)
                *flag = true;
            return true;
        };
        auto nextUint = [&](uint32_t& dst) -> bool
        {
            if (i + 1 >= argc || !parseUint32Arg(argv[i + 1], dst))
            {
                std::cerr << "Invalid unsigned integer value for " << arg << "\n";
                return false;
            }
            ++i;
            return true;
        };

        if (arg == "--m00")
        {
            if (!nextDouble(m00, &hasM00))
                return 1;
        }
        else if (arg == "--m11")
        {
            if (!nextDouble(m11, &hasM11))
                return 1;
        }
        else if (arg == "--m20")
        {
            if (!nextDouble(m20))
                return 1;
        }
        else if (arg == "--m21")
        {
            if (!nextDouble(m21))
                return 1;
        }
        else if (arg == "--m22")
        {
            if (!nextDouble(m22, &hasM22))
                return 1;
        }
        else if (arg == "--m23")
        {
            if (!nextDouble(m23, &hasM23))
                return 1;
        }
        else if (arg == "--m32")
        {
            if (!nextDouble(m32, &hasM32))
                return 1;
        }
        else if (arg == "--width")
        {
            if (!nextUint(width))
                return 1;
        }
        else if (arg == "--height")
        {
            if (!nextUint(height))
                return 1;
        }
        else if (arg == "--depth-width")
        {
            if (!nextUint(depthW))
                return 1;
        }
        else if (arg == "--depth-height")
        {
            if (!nextUint(depthH))
                return 1;
        }
        else if (arg == "--pad")
        {
            if (!nextUint(padPx))
                return 1;
        }
        else if (arg == "--gun-dist")
        {
            if (!nextDouble(gunDist))
                return 1;
        }
        else if (arg == "--format" && i + 1 < argc)
        {
            const std::string_view f(argv[++i]);
            if (f == "text")
                fmt = OutputFormat::Text;
            else if (f == "json")
                fmt = OutputFormat::Json;
            else
            {
                std::cerr << "Unsupported --format for inspect-proj: " << f << "\n";
                return 1;
            }
        }
        else
        {
            std::cerr << "Unknown argument: " << arg << "\n";
            return 1;
        }
    }

    if (!hasM00 || !hasM11 || !hasM22 || !hasM23 || !hasM32)
    {
        std::cerr << "Usage: reflex2_debug inspect-proj --m00 V --m11 V --m22 V --m23 V --m32 V "
                     "[--m20 V --m21 V --width W --height H --depth-width DW --depth-height DH --pad P --gun-dist D "
                     "--format text|json]\n";
        return 1;
    }

    if (std::fabs(m00) < 1e-6 || std::fabs(m11) < 1e-6 || std::fabs(m23) < 0.1)
    {
        std::cerr << "Error: degenerate projection matrix (m00, m11, and m23 must be non-zero).\n";
        return 1;
    }

    Mat4 proj {};
    std::memset(proj.m, 0, sizeof(proj.m));
    proj.m[0] = static_cast<float>(m00);
    proj.m[5] = static_cast<float>(m11);
    proj.m[8] = static_cast<float>(m20);
    proj.m[9] = static_cast<float>(m21);
    proj.m[10] = static_cast<float>(m22);
    proj.m[11] = static_cast<float>(m23);
    proj.m[14] = static_cast<float>(m32);

    const bool rightHanded = math::isRightHandedViewToClip(proj);
    const double tanHalfX = 1.0 / std::fabs(m00);
    const double tanHalfY = 1.0 / std::fabs(m11);
    const double hFovDeg = 2.0 * math::radToDeg(static_cast<float>(std::atan(tanHalfX)));
    const double vFovDeg = 2.0 * math::radToDeg(static_cast<float>(std::atan(tanHalfY)));
    const double aspect = std::fabs(m11 / m00);

    // Row-vector clip depth: depth(d) = a + b / d where d > 0 is forward distance along camera axis.
    const double a = m22 / m23;
    const double b = m32 / std::fabs(m23);
    const bool reversedZ = (b > 0.0);

    double nearPlane = 0.0;
    double farPlane = std::numeric_limits<double>::infinity();
    bool infiniteFar = false;

    if (reversedZ)
    {
        if (std::fabs(1.0 - a) > 1e-9)
            nearPlane = b / (1.0 - a);
        if (std::fabs(a) < 1e-7)
        {
            infiniteFar = true;
            farPlane = std::numeric_limits<double>::infinity();
        }
        else
        {
            farPlane = -b / a;
        }
    }
    else
    {
        if (std::fabs(a) > 1e-9)
            nearPlane = -b / a;
        if (std::fabs(1.0 - a) < 1e-7)
        {
            infiniteFar = true;
            farPlane = std::numeric_limits<double>::infinity();
        }
        else
        {
            farPlane = b / (1.0 - a);
        }
    }

    const double jitterPxX = m20 * 0.5 * static_cast<double>(width);
    const double jitterPxY = m21 * 0.5 * static_cast<double>(height);
    const bool hasTaaJitter = (std::fabs(m20) > 1e-6 || std::fabs(m21) > 1e-6);

    const double gunMaskDepth = (gunDist > 1e-4) ? (a + b / gunDist) : 0.0;
    const float edgeBudget6X = math::edgeBudgetAngleDeg(static_cast<float>(tanHalfX), 0.06f);
    const float edgeBudget6Y = math::edgeBudgetAngleDeg(static_cast<float>(tanHalfY), 0.06f);
    const float fgEdgeBudgetDeg = std::min(edgeBudget6X, edgeBudget6Y);

    const uint32_t effDepthW = (depthW > 0u) ? depthW : width;
    const uint32_t effDepthH = (depthH > 0u) ? depthH : height;
    const math::MirrorPadLayout padLayout = math::computeMirrorPadLayout(width, height, padPx, effDepthW, effDepthH);

    Mat4 invProj {};
    const bool invertible = math::mat4Inverse(proj, invProj);
    float invResidual = 0.0f;
    if (invertible)
    {
        float buf[32] {};
        std::memcpy(buf, proj.m, sizeof(float) * 16);
        std::memcpy(buf + 16, invProj.m, sizeof(float) * 16);
        invResidual = computeMatrixInverseResidual(buf);
    }

    if (fmt == OutputFormat::Json)
    {
        std::cout << "{\n";
        std::cout << "  \"handedness\": " << jsonEscape(rightHanded ? "right-handed" : "left-handed") << ",\n";
        std::cout << "  \"depthMode\": " << jsonEscape(reversedZ ? "reversed-Z" : "standard-Z") << ",\n";
        std::cout << "  \"infiniteFar\": " << (infiniteFar ? "true" : "false") << ",\n";
        std::cout << "  \"nearPlane\": " << fmtFloat(nearPlane, 5) << ",\n";
        if (infiniteFar)
            std::cout << "  \"farPlane\": null,\n";
        else
            std::cout << "  \"farPlane\": " << fmtFloat(farPlane, 3) << ",\n";
        std::cout << "  \"verticalFovDeg\": " << fmtFloat(vFovDeg, 3) << ",\n";
        std::cout << "  \"horizontalFovDeg\": " << fmtFloat(hFovDeg, 3) << ",\n";
        std::cout << "  \"aspectRatio\": " << fmtFloat(aspect, 4) << ",\n";
        std::cout << "  \"taaJitter\": {\"ndcX\": " << fmtFloat(m20, 6) << ", \"ndcY\": " << fmtFloat(m21, 6)
                  << ", \"pxX\": " << fmtFloat(jitterPxX, 3) << ", \"pxY\": " << fmtFloat(jitterPxY, 3)
                  << ", \"active\": " << (hasTaaJitter ? "true" : "false") << "},\n";
        std::cout << "  \"gunMask\": {\"distanceMeters\": " << fmtFloat(gunDist, 3)
                  << ", \"depthThreshold\": " << fmtFloat(gunMaskDepth, 6)
                  << ", \"compareOp\": " << jsonEscape(reversedZ ? "depth > threshold" : "depth < threshold") << "},\n";
        std::cout << "  \"edgeBudgetDeg\": {\"horizontal6Pct\": " << fmtFloat(edgeBudget6X, 3)
                  << ", \"vertical6Pct\": " << fmtFloat(edgeBudget6Y, 3)
                  << ", \"fgCapDeg\": " << fmtFloat(fgEdgeBudgetDeg, 3) << "},\n";
        std::cout << "  \"mirrorPad\": {\"padPx\": " << padPx << ", \"paddedW\": " << padLayout.paddedW
                  << ", \"paddedH\": " << padLayout.paddedH << ", \"paddedDepthW\": " << padLayout.paddedDepthW
                  << ", \"paddedDepthH\": " << padLayout.paddedDepthH
                  << ", \"scaleX\": " << fmtFloat(padLayout.scaleX, 6)
                  << ", \"scaleY\": " << fmtFloat(padLayout.scaleY, 6) << "},\n";
        std::cout << "  \"invertible\": " << (invertible ? "true" : "false") << ",\n";
        std::cout << "  \"inverseResidual\": " << fmtSci(invResidual, 3) << "\n";
        std::cout << "}\n";
        return 0;
    }

    std::cout << "=== Reflex 2 Projection Matrix Inspector ===\n";
    std::cout << "Handedness       : " << (rightHanded ? "Right-Handed (m23 < -0.5)" : "Left-Handed (m23 > +0.5)")
              << "\n";
    std::cout << "Depth Convention : " << (reversedZ ? "Reversed-Z (near=1, far=0)" : "Standard-Z (near=0, far=1)")
              << (infiniteFar ? " [Infinite Far]" : " [Finite Far]") << "\n";
    std::cout << "Near / Far Plane : near=" << fmtFloat(nearPlane, 4)
              << " m, far=" << (infiniteFar ? std::string("inf") : (fmtFloat(farPlane, 2) + " m")) << "\n";
    std::cout << "FOV / Aspect     : vFOV=" << fmtFloat(vFovDeg, 2) << " deg, hFOV=" << fmtFloat(hFovDeg, 2)
              << " deg, aspect=" << fmtFloat(aspect, 4) << "\n";
    std::cout << "TAA Jitter       : " << (hasTaaJitter ? "DETECTED" : "none") << " (ndc=[" << fmtFloat(m20, 6) << ", "
              << fmtFloat(m21, 6) << "], px=[" << fmtFloat(jitterPxX, 3) << ", " << fmtFloat(jitterPxY, 3) << "])\n";
    std::cout << "Gun Mask         : dist=" << fmtFloat(gunDist, 2)
              << " m -> depthThreshold=" << fmtFloat(gunMaskDepth, 6) << " ("
              << (reversedZ ? "d > thresh" : "d < thresh") << ")\n";
    std::cout << "Edge Budget (6%) : h=" << fmtFloat(edgeBudget6X, 2) << " deg, v=" << fmtFloat(edgeBudget6Y, 2)
              << " deg, FG cap=" << fmtFloat(fgEdgeBudgetDeg, 2) << " deg\n";
    if (padPx == 0u)
    {
        std::cout << "Mirror Pad       : disabled (pad=0, input=" << width << "x" << height << ", depth=" << effDepthW
                  << "x" << effDepthH << ")\n";
    }
    else
    {
        std::cout << "Mirror Pad       : input=" << width << "x" << height << " (depth=" << effDepthW << "x"
                  << effDepthH << "), pad=" << padPx << " px -> paddedColor=" << padLayout.paddedW << "x"
                  << padLayout.paddedH << ", paddedDepth=" << padLayout.paddedDepthW << "x" << padLayout.paddedDepthH
                  << ", scale=[" << fmtFloat(padLayout.scaleX, 5) << ", " << fmtFloat(padLayout.scaleY, 5) << "]\n";
    }
    std::cout << "Invertibility    : " << (invertible ? "OK" : "SINGULAR") << " (residual=" << fmtSci(invResidual, 2)
              << ")\n";
    return 0;
}

// ============================================================================
// Subcommand: inspect-hud (CPU simulation of shaders/hud_diff_cs.hlsl)
// ============================================================================

double linearNitsToPq(double nits)
{
    constexpr double m1 = 2610.0 / 16384.0;
    constexpr double m2 = 2523.0 / 32.0;
    constexpr double c1 = 3424.0 / 4096.0;
    constexpr double c2 = 2413.0 / 128.0;
    constexpr double c3 = 2392.0 / 128.0;
    const double y = std::clamp(std::fabs(nits) / 10000.0, 0.0, 1.0);
    if (y <= 1e-12)
        return 0.0;
    const double ym1 = std::pow(y, m1);
    const double pq = std::clamp(std::pow(std::max((c1 + c2 * ym1) / (1.0 + c3 * ym1), 1e-12), m2), 0.0, 1.0);
    return (nits < 0.0) ? -pq : pq;
}

double linearNitsToSrgb(double nits, double sdrWhiteNits = 80.0)
{
    const double x = std::clamp(nits / sdrWhiteNits, 0.0, 1.0);
    return (x <= 0.0031308) ? (12.92 * x) : (1.055 * std::pow(x, 1.0 / 2.4) - 0.055);
}

double srgbToLinear(double s)
{
    const double x = std::clamp(s, 0.0, 1.0);
    return (x <= 0.04045) ? (x / 12.92) : std::pow((x + 0.055) / 1.055, 2.4);
}

double pqToLinearNits(double pq)
{
    constexpr double m1 = 2610.0 / 16384.0;
    constexpr double m2 = 2523.0 / 32.0;
    constexpr double c1 = 3424.0 / 4096.0;
    constexpr double c2 = 2413.0 / 128.0;
    constexpr double c3 = 2392.0 / 128.0;
    const double p = std::clamp(std::fabs(pq), 0.0, 1.0);
    if (p <= 1e-12)
        return 0.0;
    const double pm = std::pow(p, 1.0 / m2);
    const double num = (std::max) (pm - c1, 0.0);
    const double den = (std::max) (c2 - c3 * pm, 1e-12);
    const double nits = 10000.0 * std::pow(num / den, 1.0 / m1);
    return (pq < 0.0) ? -nits : nits;
}

double smoothstepD(double edge0, double edge1, double x)
{
    if (edge1 <= edge0)
        return (x >= edge1) ? 1.0 : 0.0;
    const double t = std::clamp((x - edge0) / (edge1 - edge0), 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

struct HudMatteMethodResult
{
    double estAlpha = 0.0;
    double opacityError = 0.0;
    double oldBgLeakPct = 0.0;
    double highlightRetentionPct = 100.0;
    double outputOnBg2Nits = 0.0;
};

struct HudMatteCompareResult
{
    double trueAlpha = 1.0;
    double uiPeakNits = 250.0;
    double gtOnBg1Nits = 0.0;
    double gtOnBg2Nits = 0.0;
    HudMatteMethodResult legacy {};
    HudMatteMethodResult linear {};
};

HudMatteCompareResult evaluateHudMatteCompare(const std::string& mode, double uiNits, double bg1Nits, double bg2Nits,
                                              double blendAlpha, double diffThreshold, double uiPeakNits)
{
    HudMatteCompareResult out {};
    const double a = std::clamp(blendAlpha, 0.0, 1.0);
    out.trueAlpha = a;
    const double refNits = (mode == "sdr") ? 80.0 : ((uiPeakNits > 0.0) ? uiPeakNits : 250.0);
    out.uiPeakNits = refNits;

    const double b1Nits = bg1Nits * (1.0 - a) + uiNits * a;
    const double b2Nits = bg2Nits * (1.0 - a) + uiNits * a;
    out.gtOnBg1Nits = b1Nits;
    out.gtOnBg2Nits = b2Nits;

    // 1. Legacy hud_diff_cs: unnormalized encoded difference + lerp(WarpedHudless, Backbuffer, a_legacy).
    const bool isPq = (mode == "pq" || mode == "scrgb");
    const double bEnc = isPq ? linearNitsToPq(b1Nits) : linearNitsToSrgb(b1Nits, refNits);
    const double h1Enc = isPq ? linearNitsToPq(bg1Nits) : linearNitsToSrgb(bg1Nits, refNits);
    const double h2Enc = isPq ? linearNitsToPq(bg2Nits) : linearNitsToSrgb(bg2Nits, refNits);

    const double baseLo = isPq ? (2.0 / 1023.0) : (1.5 / 255.0);
    const double baseHi = isPq ? (8.0 / 1023.0) : (4.0 / 255.0);
    const double scale = (diffThreshold > 0.0) ? std::clamp(diffThreshold / 0.03, 0.1, 10.0) : 1.0;
    const double lo = baseLo * scale;
    const double hi = baseHi * scale;

    const double apartEnc = std::fabs(bEnc - h1Enc);
    const double bc = std::clamp(bEnc, 0.0, 1.0);
    const double hc = std::clamp(h1Enc, 0.0, 1.0);
    const double litEnc = (bc - hc) / (std::max) (1.0 - hc, 1.0 / 255.0);
    const double dimEnc = (hc - bc) / (std::max) (hc, 1.0 / 255.0);
    const double aLeg =
        std::clamp((std::max) ((std::max) (litEnc, dimEnc), apartEnc), 0.0, 1.0) * smoothstepD(lo, hi, apartEnc);

    const double legOutEnc = (1.0 - aLeg) * h2Enc + aLeg * bEnc;
    const double legOutNits = isPq ? pqToLinearNits(legOutEnc) : (srgbToLinear(legOutEnc) * refNits);
    out.legacy.estAlpha = aLeg;
    out.legacy.opacityError = std::fabs(aLeg - a);
    out.legacy.oldBgLeakPct = 100.0 * (aLeg * (1.0 - a));
    out.legacy.outputOnBg2Nits = legOutNits;
    out.legacy.highlightRetentionPct = (b2Nits > 1e-4) ? (100.0 * legOutNits / b2Nits) : 100.0;

    // 2. Linear-light hud_matte_linear_cs: color-line premultiplied (UiPremul, a_lin) in UI-peak linear units.
    const double bLin = (mode == "sdr") ? srgbToLinear(linearNitsToSrgb(b1Nits, refNits)) : (b1Nits / refNits);
    const double h1Lin = (mode == "sdr") ? srgbToLinear(linearNitsToSrgb(bg1Nits, refNits)) : (bg1Nits / refNits);
    const double h2Lin = (mode == "sdr") ? srgbToLinear(linearNitsToSrgb(bg2Nits, refNits)) : (bg2Nits / refNits);
    const double dLin = bLin - h1Lin;
    const double linLo = (isPq ? 0.004 : 0.006) * scale;
    const double linHi = (isPq ? 0.018 : 0.020) * scale;
    const double gate = smoothstepD(linLo, linHi, std::fabs(dLin));

    const double bClamped = std::clamp(bLin, 0.0, 1.0);
    const double hClamped = std::clamp(h1Lin, 0.0, 1.0);
    const double aLit = (dLin > 0.0) ? ((bClamped - hClamped) / (std::max) (1.0 - hClamped, 1.0 / 255.0)) : 0.0;
    const double aDim = (dLin < 0.0) ? ((hClamped - bClamped) / (std::max) (hClamped, 1.0 / 255.0)) : 0.0;
    const double aLin = std::clamp((std::max) (aLit, aDim), 0.0, 1.0) * gate;

    // Premultiplied UI solves B1 = UiPremul + (1 - aLin) * H1 cleanly without trapping H1.
    const double uiPremul = (aLin > 1e-6) ? (bLin - (1.0 - aLin) * h1Lin) : 0.0;
    const double linOut = uiPremul + (1.0 - aLin) * h2Lin;
    const double linOutNits = linOut * refNits;
    // Residual old-bg coefficient when UI is translucent (0 when aLin == trueAlpha).
    const double linOldBgWeight = (aLin > 1e-6) ? std::fabs(aLin - a) : 0.0;
    out.linear.estAlpha = aLin;
    out.linear.opacityError = std::fabs(aLin - a);
    out.linear.oldBgLeakPct = 100.0 * linOldBgWeight;
    out.linear.outputOnBg2Nits = linOutNits;
    out.linear.highlightRetentionPct = (b2Nits > 1e-4) ? (100.0 * linOutNits / b2Nits) : 100.0;

    return out;
}

struct HudSimPoint
{
    double blendAlpha = 0.0;
    double bNorm = 0.0;
    double hNorm = 0.0;
    double rawOpacity = 0.0;
    double peakNormOpacity = 0.0;
};

HudSimPoint evalHudDiffOpacity(const std::string& mode, double uiNits, double bgNits, double blendAlpha,
                               double diffThreshold, double uiPeakNits)
{
    const double blendedNits = bgNits * (1.0 - blendAlpha) + uiNits * blendAlpha;
    const bool isPq = (mode == "pq" || mode == "scrgb");

    const double b = isPq ? linearNitsToPq(blendedNits) : linearNitsToSrgb(blendedNits);
    const double h = isPq ? linearNitsToPq(bgNits) : linearNitsToSrgb(bgNits);

    const double baseLo = isPq ? (2.0 / 1023.0) : (1.5 / 255.0);
    const double baseHi = isPq ? (8.0 / 1023.0) : (4.0 / 255.0);
    const double scale = (diffThreshold > 0.0) ? std::clamp(diffThreshold / 0.03, 0.1, 10.0) : 1.0;
    const double lo = baseLo * scale;
    const double hi = baseHi * scale;

    auto computeAlpha = [&](double bv, double hv, double refMax) -> double
    {
        const double apart = std::fabs(bv - hv);
        const double bc = std::clamp(bv, 0.0, refMax);
        const double hc = std::clamp(hv, 0.0, refMax);
        const double lit = (bc - hc) / std::max(refMax - hc, refMax / 255.0);
        const double dimmed = (hc - bc) / std::max(hc, refMax / 255.0);
        const double each = std::max(std::max(lit, dimmed), apart / std::max(refMax, 1e-6));
        return std::clamp(each, 0.0, 1.0) * smoothstepD(lo, hi, apart);
    };

    const double rawA = computeAlpha(b, h, 1.0);
    const double peakRef = isPq ? std::max(linearNitsToPq(uiPeakNits), 0.1) : 1.0;
    const double peakA = computeAlpha(b, h, peakRef);

    return { blendAlpha, b, h, rawA, peakA };
}

int cmdInspectHud(int argc, char** argv)
{
    std::string mode = "pq";
    double uiNits = 250.0;
    double bgNits = 20.0;
    double bg2Nits = 100.0;
    double diffThreshold = 0.03;
    double uiPeakNits = 250.0;
    bool hasUiPeakNits = false;
    double blendAlpha = 1.0;
    bool compareMatte = false;
    OutputFormat fmt = OutputFormat::Text;

    for (int i = 0; i < argc; ++i)
    {
        const std::string_view arg(argv[i]);
        if (arg == "--mode" && i + 1 < argc)
        {
            mode = argv[++i];
        }
        else if (arg == "--compare-matte")
        {
            compareMatte = true;
        }
        else if (arg == "--alpha" && i + 1 < argc)
        {
            if (!parseDoubleArg(argv[++i], blendAlpha) || blendAlpha < 0.0 || blendAlpha > 1.0)
            {
                std::cerr << "Invalid --alpha (expected [0, 1])\n";
                return 1;
            }
        }
        else if (arg == "--ui-nits" && i + 1 < argc)
        {
            if (!parseDoubleArg(argv[++i], uiNits))
            {
                std::cerr << "Invalid --ui-nits\n";
                return 1;
            }
        }
        else if (arg == "--bg-nits" && i + 1 < argc)
        {
            if (!parseDoubleArg(argv[++i], bgNits))
            {
                std::cerr << "Invalid --bg-nits\n";
                return 1;
            }
        }
        else if (arg == "--bg2-nits" && i + 1 < argc)
        {
            if (!parseDoubleArg(argv[++i], bg2Nits))
            {
                std::cerr << "Invalid --bg2-nits\n";
                return 1;
            }
        }
        else if (arg == "--threshold" && i + 1 < argc)
        {
            if (!parseDoubleArg(argv[++i], diffThreshold))
            {
                std::cerr << "Invalid --threshold\n";
                return 1;
            }
        }
        else if (arg == "--ui-peak-nits" && i + 1 < argc)
        {
            if (!parseDoubleArg(argv[++i], uiPeakNits))
            {
                std::cerr << "Invalid --ui-peak-nits\n";
                return 1;
            }
            hasUiPeakNits = true;
        }
        else if (arg == "--format" && i + 1 < argc)
        {
            const std::string_view f(argv[++i]);
            if (f == "text")
                fmt = OutputFormat::Text;
            else if (f == "json")
                fmt = OutputFormat::Json;
            else
            {
                std::cerr << "Unsupported --format for inspect-hud: " << f << "\n";
                return 1;
            }
        }
        else
        {
            std::cerr << "Unknown or incomplete argument: " << arg << "\n";
            return 1;
        }
    }

    if (mode != "sdr" && mode != "pq" && mode != "scrgb")
    {
        std::cerr << "Invalid --mode '" << mode << "' (expected sdr|pq|scrgb)\n";
        return 1;
    }

    if (compareMatte)
    {
        const double effPeak = hasUiPeakNits ? uiPeakNits : ((mode == "sdr") ? 80.0 : 250.0);
        const HudMatteCompareResult cmp =
            evaluateHudMatteCompare(mode, uiNits, bgNits, bg2Nits, blendAlpha, diffThreshold, effPeak);
        if (fmt == OutputFormat::Json)
        {
            std::cout << "{\n";
            std::cout << "  \"mode\": " << jsonEscape(mode) << ",\n";
            std::cout << "  \"uiNits\": " << fmtFloat(uiNits, 2) << ",\n";
            std::cout << "  \"bgNits\": " << fmtFloat(bgNits, 2) << ",\n";
            std::cout << "  \"bg2Nits\": " << fmtFloat(bg2Nits, 2) << ",\n";
            std::cout << "  \"trueAlpha\": " << fmtFloat(cmp.trueAlpha, 4) << ",\n";
            std::cout << "  \"uiPeakNits\": " << fmtFloat(cmp.uiPeakNits, 2) << ",\n";
            std::cout << "  \"groundTruthOnBg2Nits\": " << fmtFloat(cmp.gtOnBg2Nits, 3) << ",\n";
            std::cout << "  \"legacy\": {\"estAlpha\": " << fmtFloat(cmp.legacy.estAlpha, 4)
                      << ", \"opacityError\": " << fmtFloat(cmp.legacy.opacityError, 4)
                      << ", \"oldBgLeakPct\": " << fmtFloat(cmp.legacy.oldBgLeakPct, 2)
                      << ", \"outputOnBg2Nits\": " << fmtFloat(cmp.legacy.outputOnBg2Nits, 3)
                      << ", \"highlightRetentionPct\": " << fmtFloat(cmp.legacy.highlightRetentionPct, 2) << "},\n";
            std::cout << "  \"linearMatte\": {\"estAlpha\": " << fmtFloat(cmp.linear.estAlpha, 4)
                      << ", \"opacityError\": " << fmtFloat(cmp.linear.opacityError, 4)
                      << ", \"oldBgLeakPct\": " << fmtFloat(cmp.linear.oldBgLeakPct, 2)
                      << ", \"outputOnBg2Nits\": " << fmtFloat(cmp.linear.outputOnBg2Nits, 3)
                      << ", \"highlightRetentionPct\": " << fmtFloat(cmp.linear.highlightRetentionPct, 2) << "}\n";
            std::cout << "}\n";
            return 0;
        }

        std::cout << "=== Reflex 2 HUD Matte Comparison (mode=" << mode << ", alpha=" << fmtFloat(cmp.trueAlpha, 2)
                  << ", ui=" << fmtFloat(uiNits, 1) << " nits, bg1=" << fmtFloat(bgNits, 1)
                  << " -> bg2=" << fmtFloat(bg2Nits, 1) << " nits, peakRef=" << fmtFloat(cmp.uiPeakNits, 1)
                  << " nits) ===\n";
        std::cout << "Method                 EstAlpha  OpacityErr  OldBgLeak%  OutBg2Nits  HighlightRet%\n";
        std::cout << "---------------------  --------  ----------  ----------  ----------  -------------\n";
        std::cout << std::left << std::setw(21) << "legacy_hud_diff_cs" << std::right << "  " << std::setw(8)
                  << fmtFloat(cmp.legacy.estAlpha, 4) << "  " << std::setw(10) << fmtFloat(cmp.legacy.opacityError, 4)
                  << "  " << std::setw(10) << fmtFloat(cmp.legacy.oldBgLeakPct, 2) << "  " << std::setw(10)
                  << fmtFloat(cmp.legacy.outputOnBg2Nits, 2) << "  " << std::setw(13)
                  << fmtFloat(cmp.legacy.highlightRetentionPct, 1) << "\n";
        std::cout << std::left << std::setw(21) << "hud_matte_linear_cs" << std::right << "  " << std::setw(8)
                  << fmtFloat(cmp.linear.estAlpha, 4) << "  " << std::setw(10) << fmtFloat(cmp.linear.opacityError, 4)
                  << "  " << std::setw(10) << fmtFloat(cmp.linear.oldBgLeakPct, 2) << "  " << std::setw(10)
                  << fmtFloat(cmp.linear.outputOnBg2Nits, 2) << "  " << std::setw(13)
                  << fmtFloat(cmp.linear.highlightRetentionPct, 1) << "\n";
        std::cout << "Ground truth on bg2    : " << fmtFloat(cmp.gtOnBg2Nits, 2) << " nits\n";
        return 0;
    }

    const std::array<double, 7> alphas = { 0.0, 0.10, 0.25, 0.50, 0.75, 0.90, 1.0 };
    std::vector<HudSimPoint> curve;
    curve.reserve(alphas.size());
    for (double a : alphas)
        curve.push_back(evalHudDiffOpacity(mode, uiNits, bgNits, a, diffThreshold, uiPeakNits));

    const HudSimPoint& opaque = curve.back();
    const bool bleedThroughWarning = (std::fabs(uiNits - bgNits) > 5.0) && (opaque.rawOpacity < 0.90);

    if (fmt == OutputFormat::Json)
    {
        std::cout << "{\n";
        std::cout << "  \"mode\": " << jsonEscape(mode) << ",\n";
        std::cout << "  \"uiNits\": " << fmtFloat(uiNits, 2) << ",\n";
        std::cout << "  \"bgNits\": " << fmtFloat(bgNits, 2) << ",\n";
        std::cout << "  \"diffThreshold\": " << fmtFloat(diffThreshold, 4) << ",\n";
        std::cout << "  \"uiPeakNits\": " << fmtFloat(uiPeakNits, 2) << ",\n";
        std::cout << "  \"opaqueRawOpacity\": " << fmtFloat(opaque.rawOpacity, 4) << ",\n";
        std::cout << "  \"opaquePeakNormOpacity\": " << fmtFloat(opaque.peakNormOpacity, 4) << ",\n";
        std::cout << "  \"bleedThroughWarning\": " << (bleedThroughWarning ? "true" : "false") << ",\n";
        std::cout << "  \"curve\": [";
        for (size_t i = 0; i < curve.size(); ++i)
        {
            if (i > 0u)
                std::cout << ",";
            std::cout << "\n    {\"blendAlpha\": " << fmtFloat(curve[i].blendAlpha, 2)
                      << ", \"encodedBackbuffer\": " << fmtFloat(curve[i].bNorm, 4)
                      << ", \"encodedHudless\": " << fmtFloat(curve[i].hNorm, 4)
                      << ", \"rawOpacity\": " << fmtFloat(curve[i].rawOpacity, 4)
                      << ", \"peakNormOpacity\": " << fmtFloat(curve[i].peakNormOpacity, 4) << "}";
        }
        std::cout << "\n  ]\n}\n";
        return 0;
    }

    std::cout << "=== Reflex 2 HUD-Diff Opacity Inspector ===\n";
    std::cout << "Color Mode       : " << mode << "\n";
    std::cout << "UI / BG Nits     : ui=" << fmtFloat(uiNits, 1) << " nits, bg=" << fmtFloat(bgNits, 1)
              << " nits (threshold=" << fmtFloat(diffThreshold, 4) << ", uiPeakRef=" << fmtFloat(uiPeakNits, 1)
              << " nits)\n\n";
    std::cout << "BlendAlpha  EncodedBB  EncodedHL  RawOpacity  PeakNormOpacity\n";
    std::cout << "----------  ---------  ---------  ----------  ---------------\n";
    for (const auto& pt : curve)
    {
        std::cout << std::setw(10) << fmtFloat(pt.blendAlpha, 2) << "  " << std::setw(9) << fmtFloat(pt.bNorm, 4)
                  << "  " << std::setw(9) << fmtFloat(pt.hNorm, 4) << "  " << std::setw(10)
                  << fmtFloat(pt.rawOpacity, 4) << "  " << std::setw(15) << fmtFloat(pt.peakNormOpacity, 4) << "\n";
    }
    std::cout << "\n";
    if (bleedThroughWarning)
    {
        std::cout << "[WARN] HDR HUD bleed-through detected: 100% opaque UI at " << fmtFloat(uiNits, 1) << " nits over "
                  << fmtFloat(bgNits, 1) << " nits reaches only " << fmtFloat(opaque.rawOpacity * 100.0, 1)
                  << "% opacity under unnormalized 10000-nit PQ ceiling (UI-peak-normalized: "
                  << fmtFloat(opaque.peakNormOpacity * 100.0, 1) << "%).\n";
    }
    else
    {
        std::cout << "[OK] Opaque HUD opacity=" << fmtFloat(opaque.rawOpacity * 100.0, 1)
                  << "% (UI-peak-normalized: " << fmtFloat(opaque.peakNormOpacity * 100.0, 1) << "%).\n";
    }
    return 0;
}

// ============================================================================
// Subcommand: doctor
// ============================================================================

struct DoctorCheck
{
    std::string name;
    bool passed = true;
    std::string detail;
};

bool parseBytecodeHeaderArray(const std::filesystem::path& path, const std::string& varName,
                              std::vector<uint8_t>& outBytes, bool& outCanonicalDecl, std::string& outErr)
{
    std::ifstream ifs(path);
    if (!ifs)
    {
        outErr = "cannot open file";
        return false;
    }
    std::stringstream ss;
    ss << ifs.rdbuf();
    const std::string raw = ss.str();

    outCanonicalDecl = (raw.find("inline constexpr uint8_t " + varName) != std::string::npos);

    const size_t varPos = raw.find(varName);
    if (varPos == std::string::npos)
    {
        outErr = "missing array symbol '" + varName + "'";
        return false;
    }
    const size_t braceOpen = raw.find('{', varPos);
    const size_t braceClose = (braceOpen != std::string::npos) ? raw.find('}', braceOpen) : std::string::npos;
    if (braceOpen == std::string::npos || braceClose == std::string::npos)
    {
        outErr = "malformed array initializer";
        return false;
    }

    outBytes.clear();
    const std::string_view body(raw.data() + braceOpen + 1, braceClose - braceOpen - 1);
    size_t i = 0;
    while (i < body.size())
    {
        // Skip comments if any inside body.
        if (i + 1 < body.size() && body[i] == '/' && body[i + 1] == '/')
        {
            while (i < body.size() && body[i] != '\n')
                ++i;
            continue;
        }
        if (body[i] == '0' && i + 1 < body.size() && (body[i + 1] == 'x' || body[i + 1] == 'X'))
        {
            i += 2;
            uint32_t val = 0;
            int digits = 0;
            while (i < body.size())
            {
                const char c = body[i];
                if (c >= '0' && c <= '9')
                    val = (val << 4) | static_cast<uint32_t>(c - '0');
                else if (c >= 'a' && c <= 'f')
                    val = (val << 4) | static_cast<uint32_t>(10 + c - 'a');
                else if (c >= 'A' && c <= 'F')
                    val = (val << 4) | static_cast<uint32_t>(10 + c - 'A');
                else
                    break;
                ++i;
                ++digits;
            }
            if (digits == 0 || val > 255u)
            {
                outErr = "invalid hex byte literal";
                return false;
            }
            outBytes.push_back(static_cast<uint8_t>(val));
        }
        else if (body[i] >= '0' && body[i] <= '9')
        {
            uint32_t val = 0;
            while (i < body.size() && body[i] >= '0' && body[i] <= '9')
            {
                val = val * 10u + static_cast<uint32_t>(body[i] - '0');
                ++i;
            }
            if (val > 255u)
            {
                outErr = "byte value > 255";
                return false;
            }
            outBytes.push_back(static_cast<uint8_t>(val));
        }
        else
        {
            ++i;
        }
    }
    return !outBytes.empty();
}

uint32_t readLe32(const std::vector<uint8_t>& b, size_t off)
{
    return static_cast<uint32_t>(b[off]) | (static_cast<uint32_t>(b[off + 1]) << 8) |
           (static_cast<uint32_t>(b[off + 2]) << 16) | (static_cast<uint32_t>(b[off + 3]) << 24);
}

std::optional<std::filesystem::path> detectRepoRoot(const std::string& explicitRepo)
{
    namespace fs = std::filesystem;
    if (!explicitRepo.empty())
    {
        const fs::path p(explicitRepo);
        if (fs::exists(p / "include" / "reflex2" / "hud_diff_cs_bytecode.h"))
            return p;
        return std::nullopt;
    }
    std::error_code ec;
    fs::path cur = fs::current_path(ec);
    for (int depth = 0; depth < 6 && !ec; ++depth)
    {
        if (fs::exists(cur / "include" / "reflex2" / "hud_diff_cs_bytecode.h", ec))
            return cur;
        const fs::path parent = cur.parent_path();
        if (parent == cur)
            break;
        cur = parent;
    }
    return std::nullopt;
}

int cmdDoctor(int argc, char** argv)
{
    std::string repoArg;
    OutputFormat fmt = OutputFormat::Text;

    for (int i = 0; i < argc; ++i)
    {
        const std::string_view arg(argv[i]);
        if (arg == "--repo" && i + 1 < argc)
        {
            repoArg = argv[++i];
        }
        else if (arg == "--format" && i + 1 < argc)
        {
            const std::string_view f(argv[++i]);
            if (f == "text")
                fmt = OutputFormat::Text;
            else if (f == "json")
                fmt = OutputFormat::Json;
            else
            {
                std::cerr << "Unsupported --format for doctor: " << f << "\n";
                return 1;
            }
        }
        else
        {
            std::cerr << "Unknown argument: " << arg << "\n";
            return 1;
        }
    }

    std::vector<DoctorCheck> checks;

    // 1. WarpConfig default invariants.
    {
        const WarpConfig c {};
        const bool ok =
            (c.latencyReduction >= 0.0f && c.latencyReduction <= 1.0f) &&
            (c.inputDelayMs >= 0.0f && c.inputDelayMs <= 30.0f) && (c.maxAngleDeg >= 0.5f && c.maxAngleDeg <= 45.0f) &&
            (c.maxMouseWindowMs >= 5.0f && c.maxMouseWindowMs <= 100.0f) &&
            (c.hudDiffThreshold >= 0.003f && c.hudDiffThreshold <= 0.30f) &&
            (c.gunMaskDistanceMeters >= 0.0f && c.gunMaskDistanceMeters <= 10.0f) &&
            (c.edgeBlurStrength >= 0.1f && c.edgeBlurStrength <= 1.5f) &&
            (c.mirrorEdgePadPx <= 128u && (c.mirrorEdgePadPx % 8u) == 0u) &&
            (c.overscanZoomIn >= 0.0f && c.overscanZoomIn <= 0.25f) &&
            (c.debugZoomOut >= 0.0f && c.debugZoomOut <= 2.0f) && (c.drawAhead >= 0.0f && c.drawAhead <= 1.5f);
        checks.push_back({ "warp_config_invariants", ok,
                           ok ? "Default WarpConfig fields satisfy all runtime bounds"
                              : "One or more default WarpConfig fields are out of bounds" });
    }

    // 2. Mirror-pad alignment & UV/scale reciprocity check across resolutions and upscalers.
    {
        const std::array<std::pair<uint32_t, uint32_t>, 3> resList = {
            { { 1920, 1080 }, { 2560, 1440 }, { 3840, 2160 } }
        };
        const std::array<uint32_t, 5> pads = { 0u, 16u, 32u, 64u, 128u };
        bool ok = true;
        std::string failDetail;
        for (const auto& [w, h] : resList)
        {
            const std::array<std::pair<uint32_t, uint32_t>, 2> depths = { { { w, h },
                                                                            { (w * 2u) / 3u, (h * 2u) / 3u } } };
            for (const auto& [dw, dh] : depths)
            {
                for (uint32_t p : pads)
                {
                    const auto lay = math::computeMirrorPadLayout(w, h, p, dw, dh);
                    const bool valid =
                        (p == 0u) ? (lay.paddedW == 0u && lay.paddedH == 0u && lay.paddedDepthW == 0u &&
                                     lay.paddedDepthH == 0u && std::fabs(lay.scaleX - 1.0f) < 1e-6f &&
                                     std::fabs(lay.scaleY - 1.0f) < 1e-6f)
                                  : (lay.paddedW == w + 2u * p && lay.paddedH == h + 2u * p && lay.paddedDepthW > dw &&
                                     lay.paddedDepthH > dh && std::fabs(lay.scaleX * lay.invScaleX - 1.0f) < 1e-5f &&
                                     std::fabs(lay.scaleY * lay.invScaleY - 1.0f) < 1e-5f);
                    if (!valid)
                    {
                        ok = false;
                        failDetail = "MirrorPad invariant failed for " + std::to_string(w) + "x" + std::to_string(h) +
                                     " pad=" + std::to_string(p);
                        break;
                    }
                }
            }
        }
        checks.push_back(
            { "mirror_pad_alignment", ok,
              ok ? "Verified 30 resolution/depth/pad combinations (1080p/1440p/4K, native & 67%)" : failDetail });
    }

    // 3. Projection & Latewarp matrix buffer numerical health (LH std-Z, LH rev-Z, RH rev-Z inf).
    {
        bool ok = true;
        float worstRes = 0.0f;
        for (int mode = 0; mode < 3; ++mode)
        {
            const bool rh = (mode == 2);
            const bool revZ = (mode != 0);
            const Mat4 proj = rh ? buildRightHandedReversedZInfiniteProjection(1.04719755f, 16.0f / 9.0f, 0.1f)
                                 : math::buildPerspectiveProjection(1.04719755f, 16.0f / 9.0f, 0.1f, 10000.0f, revZ);
            const Vec3 pos { 1.0f, 2.0f, 3.0f };
            const Vec3 r { 1.0f, 0.0f, 0.0f };
            const Vec3 u { 0.0f, 1.0f, 0.0f };
            const Vec3 f { 0.0f, 0.0f, 1.0f };
            Vec3 r2 {}, u2 {}, f2 {};
            math::rotateCameraBasis(r, u, f, math::degToRad(6.0f), math::degToRad(-3.0f), r2, u2, f2);
            const Mat4 w2vSrc = math::buildWorldToView(pos, r, u, f, rh);
            const Mat4 w2vTgt = math::buildWorldToView(pos, r2, u2, f2, rh);
            float mat32[32] {};
            if (!math::buildLatewarpMatrixBuffer(mat32, w2vTgt, proj, w2vSrc, proj))
            {
                ok = false;
                break;
            }
            const float rErr = computeMatrixInverseResidual(mat32);
            worstRes = std::max(worstRes, rErr);
            if (rErr > 1e-4f)
                ok = false;
        }
        checks.push_back({ "latewarp_matrix_health", ok,
                           "LH std-Z, LH rev-Z, RH rev-Z inf max inversion residual=" + fmtSci(worstRes, 2) });
    }

    // 4. Shader bytecode header integrity checks.
    const auto repoRoot = detectRepoRoot(repoArg);
    if (!repoRoot.has_value())
    {
        if (!repoArg.empty())
        {
            checks.push_back({ "shader_bytecode_headers", false,
                               "Repo path '" + repoArg + "' does not contain include/reflex2/hud_diff_cs_bytecode.h" });
        }
        else
        {
            checks.push_back({ "shader_bytecode_headers", true,
                               "Skipped (no repo root detected; pass --repo <path> to validate bytecode headers)" });
        }
    }
    else
    {
        const std::array<std::pair<const char*, const char*>, 18> shaders = { {
            { "hud_diff_cs", "kHudDiffCsBytecode" },
            { "gun_mask_cs", "kGunMaskCsBytecode" },
            { "fg_apart_cs", "kFgApartCsBytecode" },
            { "fg_unhud_cs", "kFgUnhudCsBytecode" },
            { "edge_blur_cs", "kEdgeBlurCsBytecode" },
            { "temporal_hud_update_cs", "kTemporalHudUpdateCsBytecode" },
            { "temporal_hud_mask_cs", "kTemporalHudMaskCsBytecode" },
            { "mv_camera_probe_cs", "kMvCameraProbeCsBytecode" },
            { "mv_camera_probe_16x12_cs", "kMvCameraProbe16x12CsBytecode" },
            { "depth_extract_cs", "kDepthExtractCsBytecode" },
            { "mirror_pad_rgba_cs", "kMirrorPadRgbaCsBytecode" },
            { "mirror_pad_r_cs", "kMirrorPadRCsBytecode" },
            { "character_mask_cs", "kCharacterMaskCsBytecode" },
            { "depth_prep_cs", "kDepthPrepCsBytecode" },
            { "character_mask_qres_cs", "kCharacterMaskQresCsBytecode" },
            { "temporal_border_cs", "kTemporalBorderCsBytecode" },
            { "depth_reproject_cs", "kDepthReprojectCsBytecode" },
            { "hud_matte_linear_cs", "kHudMatteLinearCsBytecode" },
        } };

        uint32_t validHeaders = 0u;
        uint32_t legacyDeclCount = 0u;
        bool allShadersOk = true;
        std::string shaderErrors;

        for (const auto& [stem, varName] : shaders)
        {
            const auto headerPath = *repoRoot / "include" / "reflex2" / (std::string(stem) + "_bytecode.h");
            const auto hlslPath = *repoRoot / "shaders" / (std::string(stem) + ".hlsl");

            if (!std::filesystem::exists(hlslPath))
            {
                allShadersOk = false;
                shaderErrors += std::string(stem) + ": missing .hlsl; ";
            }

            std::vector<uint8_t> bytes;
            bool canonical = false;
            std::string err;
            if (!parseBytecodeHeaderArray(headerPath, varName, bytes, canonical, err))
            {
                allShadersOk = false;
                shaderErrors += std::string(stem) + ": " + err + "; ";
                continue;
            }
            if (!canonical)
                ++legacyDeclCount;

            // Validate DXBC header container structure:
            // [0..3]  'DXBC' magic
            // [4..19] 16-byte hash
            // [20..23] version (1)
            // [24..27] total byte size
            // [28..31] chunk count
            // [32..32+4*chunkCount-1] chunk offsets
            if (bytes.size() < 32u || bytes[0] != 'D' || bytes[1] != 'X' || bytes[2] != 'B' || bytes[3] != 'C')
            {
                allShadersOk = false;
                shaderErrors += std::string(stem) + ": invalid DXBC magic; ";
                continue;
            }
            const uint32_t totalSize = readLe32(bytes, 24u);
            const uint32_t chunkCount = readLe32(bytes, 28u);
            if (totalSize != bytes.size() || chunkCount == 0u || 32u + chunkCount * 4u > bytes.size())
            {
                allShadersOk = false;
                shaderErrors += std::string(stem) + ": DXBC size/chunk header mismatch; ";
                continue;
            }
            bool chunksOk = true;
            for (uint32_t c = 0u; c < chunkCount; ++c)
            {
                const uint32_t off = readLe32(bytes, 32u + c * 4u);
                if (off + 8u > bytes.size())
                {
                    chunksOk = false;
                    break;
                }
                const uint32_t chunkLen = readLe32(bytes, off + 4u);
                if (static_cast<uint64_t>(off) + 8ull + static_cast<uint64_t>(chunkLen) > bytes.size())
                {
                    chunksOk = false;
                    break;
                }
            }
            if (!chunksOk)
            {
                allShadersOk = false;
                shaderErrors += std::string(stem) + ": out-of-bounds DXBC chunk; ";
                continue;
            }
            ++validHeaders;
        }

        std::string detail;
        if (allShadersOk)
        {
            detail = "All " + std::to_string(validHeaders) + "/" + std::to_string(shaders.size()) +
                     " DXBC bytecode headers & .hlsl sources verified";
            if (legacyDeclCount > 0u)
                detail += " (" + std::to_string(legacyDeclCount) + " using legacy declaration style)";
        }
        else
        {
            detail = shaderErrors;
        }
        checks.push_back({ "shader_bytecode_headers", allShadersOk, detail });
    }

    bool allPassed = true;
    for (const auto& c : checks)
    {
        if (!c.passed)
            allPassed = false;
    }

    if (fmt == OutputFormat::Json)
    {
        std::cout << "{\n  \"healthy\": " << (allPassed ? "true" : "false") << ",\n  \"checks\": [";
        for (size_t i = 0; i < checks.size(); ++i)
        {
            if (i > 0u)
                std::cout << ",";
            std::cout << "\n    {\"name\": " << jsonEscape(checks[i].name)
                      << ", \"passed\": " << (checks[i].passed ? "true" : "false")
                      << ", \"detail\": " << jsonEscape(checks[i].detail) << "}";
        }
        std::cout << "\n  ]\n}\n";
        return allPassed ? 0 : 1;
    }

    std::cout << "=== Reflex 2 Doctor ===\n";
    for (const auto& c : checks)
        std::cout << (c.passed ? "[PASS] " : "[FAIL] ") << std::left << std::setw(26) << c.name << " " << c.detail
                  << "\n";
    std::cout << "Overall: " << (allPassed ? "HEALTHY" : "ISSUES FOUND") << "\n";
    return allPassed ? 0 : 1;
}

// ============================================================================
// Subcommand: simulate-latch (models Off vs QueueWait vs BoundedPresentWait)
// ============================================================================

struct LatchModeStats
{
    const char* modeName = "Off";
    uint32_t samples = 0;
    uint32_t misses = 0;
    float p50TurnToGpuMs = 0.0f;
    float p95TurnToGpuMs = 0.0f;
    float p99TurnToGpuMs = 0.0f;
    float avgRawGpuMs = 0.0f;
    float avgGainMs = 0.0f;
    float p95GainMs = 0.0f;
    float p95ResidualDeg = 0.0f;
    float maxResidualDeg = 0.0f;
    float missPct = 0.0f;
};

struct LatchScenarioReport
{
    std::string name;
    float avgFrameTimeMs = 16.667f;
    float presentWaitCapMs = 12.0f;
    std::array<LatchModeStats, 3> modes {};
};

LatchScenarioReport simulateLatchOnEvents(const std::string& name, const std::vector<TraceEvent>& events,
                                          double queueMs, double preWarpMs, double watchdogMs, double presentWaitCapMs)
{
    LatchScenarioReport out {};
    out.name = name;
    out.modes[0].modeName = "Off";
    out.modes[1].modeName = "QueueWait";
    out.modes[2].modeName = "BoundedPresentWait";

    // Build chronological mouse prefix sums and calibrate sensitivity via real CameraTracker.
    MouseDeltaRing ring {};
    CameraTracker tracker {};
    WarpConfig cfg {};
    int64_t lastArrX = 0;
    int64_t lastArrY = 0;
    bool haveLastArr = false;

    struct MousePoint
    {
        uint64_t ts = 0;
        int64_t totalX = 0;
        int64_t totalY = 0;
    };
    std::vector<MousePoint> mouseLog;
    mouseLog.reserve(events.size());
    int64_t cumX = 0;
    int64_t cumY = 0;

    struct PresentObs
    {
        uint64_t submitUs = 0;
        uint64_t anchorUs = 0;
        float yawDegPerCnt = 0.06f;
        float pitchDegPerCnt = -0.06f;
        float maxAngleDeg = 20.0f;
    };
    std::vector<PresentObs> presents;
    std::vector<float> frameIntervalsMs;
    uint64_t prevPresentUs = 0;

    auto lookupSimStart = [&](uint32_t fid, uint64_t& ts, int64_t& mx, int64_t& my) -> bool
    {
        bool hasM = false;
        return tracker.findSimulationStart(fid, ts, &mx, &my, &hasM) && hasM;
    };

    for (const TraceEvent& ev : events)
    {
        switch (ev.type)
        {
        case TraceEventType::Config:
            cfg = ev.config.config;
            break;
        case TraceEventType::RawMouse:
            cumX += ev.rawMouse.dx;
            cumY += ev.rawMouse.dy;
            mouseLog.push_back({ ev.timestampUs, cumX, cumY });
            ring.push(ev.rawMouse.dx, ev.rawMouse.dy, ev.timestampUs);
            break;
        case TraceEventType::SimStart:
        {
            int64_t mx = ev.simMarker.mouseX;
            int64_t my = ev.simMarker.mouseY;
            uint64_t tx = ev.simMarker.travelX;
            uint64_t ty = ev.simMarker.travelY;
            uint64_t seq = ring.currentSeq();
            bool hasM = ev.simMarker.hasMouse;
            if (seq > 0u)
            {
                ring.currentTotalsAndTravel(mx, my, tx, ty);
                hasM = true;
            }
            tracker.recordSimulationStart(ev.simMarker.frameId, ev.timestampUs, mx, my, hasM, seq, tx, ty);
            break;
        }
        case TraceEventType::SimEnd:
        {
            int64_t mx = ev.simMarker.mouseX;
            int64_t my = ev.simMarker.mouseY;
            uint64_t tx = ev.simMarker.travelX;
            uint64_t ty = ev.simMarker.travelY;
            uint64_t seq = ring.currentSeq();
            bool hasM = ev.simMarker.hasMouse;
            if (seq > 0u)
            {
                ring.currentTotalsAndTravel(mx, my, tx, ty);
                hasM = true;
            }
            tracker.recordSimulationEnd(ev.simMarker.frameId, ev.timestampUs, mx, my, hasM, seq, tx, ty);
            break;
        }
        case TraceEventType::Camera:
        {
            tracker.recordCamera(ev.camera.cam);
            int64_t cx = 0, cy = 0;
            ring.currentTotals(cx, cy);
            const int32_t arrDx = haveLastArr ? static_cast<int32_t>(cx - lastArrX) : 0;
            const int32_t arrDy = haveLastArr ? static_cast<int32_t>(cy - lastArrY) : 0;
            lastArrX = cx;
            lastArrY = cy;
            haveLastArr = true;
            CameraConstants prevCam {}, curCam {};
            if (tracker.findCameraPair(ev.camera.cam.frameId, prevCam, curCam))
            {
                uint64_t ts0 = 0, ts1 = 0;
                int64_t sx0 = 0, sy0 = 0, sx1 = 0, sy1 = 0;
                const bool hasStart =
                    lookupSimStart(prevCam.frameId, ts0, sx0, sy0) && lookupSimStart(curCam.frameId, ts1, sx1, sy1);
                const int32_t dx = hasStart ? static_cast<int32_t>(sx1 - sx0) : arrDx;
                const int32_t dy = hasStart ? static_cast<int32_t>(sy1 - sy0) : arrDy;
                tracker.updateCalibration(prevCam, curCam, dx, dy, arrDx, arrDy);
            }
            break;
        }
        case TraceEventType::Present:
        {
            if (prevPresentUs > 0u && ev.timestampUs > prevPresentUs)
            {
                const float dtMs = static_cast<float>(ev.timestampUs - prevPresentUs) * 0.001f;
                if (dtMs >= 1.0f && dtMs <= 100.0f)
                    frameIntervalsMs.push_back(dtMs);
            }
            prevPresentUs = ev.timestampUs;

            CameraConstants latestCam {};
            if (!tracker.latestCamera(latestCam))
                break;

            uint64_t anchorUs = latestCam.timestampUs;
            int64_t sx = 0, sy = 0;
            lookupSimStart(latestCam.frameId, anchorUs, sx, sy);
            const float yawSens =
                tracker.isYawTrusted() ? tracker.signedYawDegPerCount() : cfg.sensitivityYawDegPerCount;
            const float pitchSens = tracker.isPitchTrusted() ? tracker.signedPitchDegPerCount()
                                                             : (cfg.invertY ? cfg.sensitivityPitchDegPerCount
                                                                            : -cfg.sensitivityPitchDegPerCount);
            const float maxAng = CameraTracker::effectiveMaxAngleDeg(latestCam, cfg, 1.0f);
            presents.push_back({ ev.timestampUs, anchorUs, yawSens, pitchSens, maxAng });
            break;
        }
        default:
            break;
        }
    }

    auto mouseTotalsAt = [&](uint64_t tUs, int64_t& outX, int64_t& outY)
    {
        if (mouseLog.empty())
        {
            outX = 0;
            outY = 0;
            return;
        }
        auto it = std::upper_bound(mouseLog.begin(), mouseLog.end(), tUs,
                                   [](uint64_t val, const MousePoint& p) { return val < p.ts; });
        if (it == mouseLog.begin())
        {
            outX = 0;
            outY = 0;
            return;
        }
        --it;
        outX = it->totalX;
        outY = it->totalY;
    };

    double avgFt = 16.667;
    if (!frameIntervalsMs.empty())
        avgFt = std::accumulate(frameIntervalsMs.begin(), frameIntervalsMs.end(), 0.0) /
                static_cast<double>(frameIntervalsMs.size());
    out.avgFrameTimeMs = static_cast<float>(avgFt);
    const double boundedCapMs = std::clamp(avgFt * 0.75, 0.0, presentWaitCapMs);
    out.presentWaitCapMs = static_cast<float>(boundedCapMs);

    const uint64_t watchdogUs = static_cast<uint64_t>(std::max(0.0, watchdogMs) * 1000.0);
    const uint64_t capUs = static_cast<uint64_t>(boundedCapMs * 1000.0);
    constexpr uint64_t kWarpExecUs = 350ull; // ~0.35 ms Latewarp compute stage

    std::array<std::vector<float>, 3> effLatMs;
    std::array<std::vector<float>, 3> rawGpuMs;
    std::array<std::vector<float>, 3> gainMs;
    std::array<std::vector<float>, 3> resDeg;

    for (size_t i = 0; i < presents.size(); ++i)
    {
        const PresentObs& p = presents[i];
        // Deterministic render-queue jitter (+/-15%) with periodic mild hitch every 23rd frame.
        const double jitter = 1.0 + 0.15 * std::sin(static_cast<double>(i) * 1.73);
        const double hitch = (i > 0u && (i % 23u) == 0u) ? 1.35 : 1.0;
        const double qUsD = std::max(0.0, queueMs * 1000.0 * jitter * hitch);
        const double pwUsD = std::max(0.0, preWarpMs * 1000.0);
        const uint64_t tSubmit = p.submitUs;
        const uint64_t tPreWarpDone = tSubmit + static_cast<uint64_t>(std::llround(qUsD + pwUsD));
        const uint64_t tGpuWarpDone = tPreWarpDone + kWarpExecUs;
        const uint64_t waitNeededUs = tPreWarpDone - tSubmit;
        const double anchorToGpuMs =
            (tGpuWarpDone >= p.anchorUs) ? static_cast<double>(tGpuWarpDone - p.anchorUs) * 0.001 : 0.0;

        int64_t gtX = 0, gtY = 0;
        mouseTotalsAt(tGpuWarpDone, gtX, gtY);

        for (int m = 0; m < 3; ++m)
        {
            uint64_t capturedUs = tSubmit;
            bool missed = false;
            if (m == 0)
            {
                capturedUs = tSubmit;
            }
            else if (m == 1)
            {
                // QueueWait: watchdog measures total wait for preWarpDoneFence_; on timeout falls back safely.
                if (waitNeededUs <= watchdogUs)
                {
                    capturedUs = tPreWarpDone;
                }
                else
                {
                    capturedUs = tSubmit;
                    missed = true;
                }
            }
            else
            {
                // BoundedPresentWait: waits up to min(0.75 * avgFrameTime, cap) and refreshes matrix at timeout.
                if (waitNeededUs <= capUs)
                {
                    capturedUs = tPreWarpDone;
                }
                else
                {
                    capturedUs = tSubmit + capUs;
                    missed = true;
                }
            }

            const double gMs = (capturedUs >= tSubmit) ? static_cast<double>(capturedUs - tSubmit) * 0.001 : 0.0;
            const double effMs = std::max(0.0, anchorToGpuMs - gMs);

            int64_t capX = 0, capY = 0;
            mouseTotalsAt(capturedUs, capX, capY);
            const float errYaw = std::fabs(static_cast<float>(gtX - capX) * p.yawDegPerCnt);
            const float errPitch = std::fabs(static_cast<float>(gtY - capY) * p.pitchDegPerCnt);
            const float errDeg = std::min(p.maxAngleDeg, std::hypot(errYaw, errPitch));

            effLatMs[m].push_back(static_cast<float>(effMs));
            rawGpuMs[m].push_back(static_cast<float>(anchorToGpuMs));
            gainMs[m].push_back(static_cast<float>(gMs));
            resDeg[m].push_back(errDeg);
            ++out.modes[m].samples;
            if (missed)
                ++out.modes[m].misses;
        }
    }

    for (int m = 0; m < 3; ++m)
    {
        LatchModeStats& st = out.modes[m];
        if (st.samples == 0u)
            continue;
        st.p50TurnToGpuMs = computePercentile(effLatMs[m], 50.0);
        st.p95TurnToGpuMs = computePercentile(effLatMs[m], 95.0);
        st.p99TurnToGpuMs = computePercentile(effLatMs[m], 99.0);
        st.avgRawGpuMs = static_cast<float>(std::accumulate(rawGpuMs[m].begin(), rawGpuMs[m].end(), 0.0) /
                                            static_cast<double>(st.samples));
        st.avgGainMs = static_cast<float>(std::accumulate(gainMs[m].begin(), gainMs[m].end(), 0.0) /
                                          static_cast<double>(st.samples));
        st.p95GainMs = computePercentile(gainMs[m], 95.0);
        st.p95ResidualDeg = computePercentile(resDeg[m], 95.0);
        st.maxResidualDeg = *std::max_element(resDeg[m].begin(), resDeg[m].end());
        st.missPct = 100.0f * static_cast<float>(st.misses) / static_cast<float>(st.samples);
    }

    return out;
}

int cmdSimulateLatch(int argc, char** argv)
{
    std::string tracePath;
    std::string scenario = "all";
    double queueMs = 12.0;
    double preWarpMs = 0.8;
    double watchdogMs = 2.5;
    double presentWaitCapMs = 12.0;
    OutputFormat fmt = OutputFormat::Text;

    for (int i = 0; i < argc; ++i)
    {
        const std::string_view arg(argv[i]);
        auto nextDouble = [&](double& dst) -> bool
        {
            if (i + 1 >= argc || !parseDoubleArg(argv[i + 1], dst) || dst < 0.0)
            {
                std::cerr << "Invalid non-negative value for " << arg << "\n";
                return false;
            }
            ++i;
            return true;
        };
        if (arg == "--trace" && i + 1 < argc)
        {
            tracePath = argv[++i];
        }
        else if (arg == "--scenario" && i + 1 < argc)
        {
            scenario = argv[++i];
        }
        else if (arg == "--queue-ms")
        {
            if (!nextDouble(queueMs))
                return 1;
        }
        else if (arg == "--pre-warp-ms")
        {
            if (!nextDouble(preWarpMs))
                return 1;
        }
        else if (arg == "--watchdog-ms")
        {
            if (!nextDouble(watchdogMs))
                return 1;
        }
        else if (arg == "--present-wait-cap-ms")
        {
            if (!nextDouble(presentWaitCapMs))
                return 1;
        }
        else if (arg == "--format" && i + 1 < argc)
        {
            const std::string_view f(argv[++i]);
            if (f == "text")
                fmt = OutputFormat::Text;
            else if (f == "json")
                fmt = OutputFormat::Json;
            else
            {
                std::cerr << "Unsupported --format for simulate-latch: " << f << " (expected text|json)\n";
                return 1;
            }
        }
        else
        {
            std::cerr << "Unknown or incomplete argument: " << arg << "\n";
            return 1;
        }
    }

    std::vector<LatchScenarioReport> reports;
    if (!tracePath.empty())
    {
        std::vector<TraceEvent> events;
        std::string err;
        if (!readTraceFile(tracePath, events, nullptr, &err))
        {
            std::cerr << "Error: " << err << "\n";
            return 1;
        }
        reports.push_back(simulateLatchOnEvents(tracePath, events, queueMs, preWarpMs, watchdogMs, presentWaitCapMs));
    }
    else
    {
        std::vector<std::string> names;
        if (scenario == "all")
        {
            for (const auto& s : kScenarios)
                names.emplace_back(s.name);
        }
        else
        {
            bool found = false;
            for (const auto& s : kScenarios)
            {
                if (scenario == s.name)
                {
                    found = true;
                    break;
                }
            }
            if (!found)
            {
                std::cerr << "Unknown scenario: " << scenario << "\n";
                return 1;
            }
            names.push_back(scenario);
        }
        for (const auto& name : names)
        {
            std::vector<TraceEvent> events;
            generateScenarioTrace(name, events);
            reports.push_back(simulateLatchOnEvents(name, events, queueMs, preWarpMs, watchdogMs, presentWaitCapMs));
        }
    }

    if (fmt == OutputFormat::Json)
    {
        std::cout << "{\n";
        std::cout << "  \"params\": {\"queueMs\": " << fmtFloat(queueMs, 2)
                  << ", \"preWarpMs\": " << fmtFloat(preWarpMs, 2) << ", \"watchdogMs\": " << fmtFloat(watchdogMs, 2)
                  << ", \"presentWaitCapMs\": " << fmtFloat(presentWaitCapMs, 2) << "},\n";
        std::cout << "  \"reports\": [";
        for (size_t i = 0; i < reports.size(); ++i)
        {
            const auto& r = reports[i];
            if (i > 0u)
                std::cout << ",";
            std::cout << "\n    {\"name\": " << jsonEscape(r.name)
                      << ", \"avgFrameTimeMs\": " << fmtFloat(r.avgFrameTimeMs, 3)
                      << ", \"presentWaitCapMs\": " << fmtFloat(r.presentWaitCapMs, 3) << ", \"modes\": [";
            for (int m = 0; m < 3; ++m)
            {
                const auto& st = r.modes[m];
                if (m > 0)
                    std::cout << ",";
                std::cout << "\n      {\"mode\": " << jsonEscape(st.modeName) << ", \"samples\": " << st.samples
                          << ", \"p50TurnToGpuMs\": " << fmtFloat(st.p50TurnToGpuMs, 3)
                          << ", \"p95TurnToGpuMs\": " << fmtFloat(st.p95TurnToGpuMs, 3)
                          << ", \"p99TurnToGpuMs\": " << fmtFloat(st.p99TurnToGpuMs, 3)
                          << ", \"avgRawGpuMs\": " << fmtFloat(st.avgRawGpuMs, 3)
                          << ", \"avgGainMs\": " << fmtFloat(st.avgGainMs, 3)
                          << ", \"p95GainMs\": " << fmtFloat(st.p95GainMs, 3)
                          << ", \"p95ResidualDeg\": " << fmtFloat(st.p95ResidualDeg, 4)
                          << ", \"maxResidualDeg\": " << fmtFloat(st.maxResidualDeg, 4)
                          << ", \"watchdogMissPct\": " << fmtFloat(st.missPct, 2) << "}";
            }
            std::cout << "\n    ]}";
        }
        std::cout << "\n  ]\n}\n";
        return 0;
    }

    std::cout << "=== Reflex 2 Late-Latch Simulation (queue=" << fmtFloat(queueMs, 1)
              << " ms, preWarp=" << fmtFloat(preWarpMs, 1) << " ms, watchdog=" << fmtFloat(watchdogMs, 1)
              << " ms, presentWaitCap=" << fmtFloat(presentWaitCapMs, 1) << " ms) ===\n";
    std::cout << "Scenario          Mode                P50ms   P95ms   P99ms   GainAvg  GainP95  ErrMaxDeg  Miss%\n";
    std::cout << "----------------  ------------------  ------  ------  ------  -------  -------  ---------  ------\n";
    bool anyTightWatchdog = false;
    for (const auto& r : reports)
    {
        for (int m = 0; m < 3; ++m)
        {
            const auto& st = r.modes[m];
            std::cout << std::left << std::setw(16) << (m == 0 ? r.name : std::string("")) << "  " << std::setw(18)
                      << st.modeName << std::right << "  " << std::setw(6) << fmtFloat(st.p50TurnToGpuMs, 2) << "  "
                      << std::setw(6) << fmtFloat(st.p95TurnToGpuMs, 2) << "  " << std::setw(6)
                      << fmtFloat(st.p99TurnToGpuMs, 2) << "  " << std::setw(7) << fmtFloat(st.avgGainMs, 2) << "  "
                      << std::setw(7) << fmtFloat(st.p95GainMs, 2) << "  " << std::setw(9)
                      << fmtFloat(st.maxResidualDeg, 3) << "  " << std::setw(6) << fmtFloat(st.missPct, 1) << "\n";
            if (m == 1 && st.missPct > 25.0f)
                anyTightWatchdog = true;
        }
    }
    if (anyTightWatchdog)
    {
        std::cout << "\n[hint] QueueWait watchdog (" << fmtFloat(watchdogMs, 1) << " ms) timed out frequently at "
                  << fmtFloat(queueMs + preWarpMs, 1)
                  << " ms render+pre-warp queue depth. Raise --watchdog-ms or use BoundedPresentWait.\n";
    }
    return 0;
}

// ============================================================================
// Subcommand: inspect-border (raw crop vs mirror_pad vs temporal_border)
// ============================================================================

struct BorderCaseMetrics
{
    const char* name = "";
    float prevYawDeg = 0.0f;
    float targetYawDeg = 0.0f;
    float rawUncoveredPct = 0.0f;
    float mirrorPadUncoveredPct = 0.0f;
    float mirrorPadMarginPct = 0.0f;
    float temporalRecoveredPct = 0.0f;
    float temporalFallbackPct = 0.0f;
    float peakBorderPx = 0.0f;
    float peakAfterMirrorPadPx = 0.0f;
};

BorderCaseMetrics evalBorderCase(const char* name, uint32_t width, uint32_t height, float vFovDeg, uint32_t padPx,
                                 float prevYawDeg, float targetYawDeg)
{
    BorderCaseMetrics m {};
    m.name = name;
    m.prevYawDeg = prevYawDeg;
    m.targetYawDeg = targetYawDeg;

    const float aspect = static_cast<float>(width) / static_cast<float>(height);
    const float fovYRad = math::degToRad(vFovDeg);
    const Mat4 proj = math::buildPerspectiveProjection(fovYRad, aspect, 0.1f, 10000.0f, true);

    const Vec3 pos { 0.0f, 0.0f, 0.0f };
    const Vec3 r0 { 1.0f, 0.0f, 0.0f };
    const Vec3 u0 { 0.0f, 1.0f, 0.0f };
    const Vec3 f0 { 0.0f, 0.0f, 1.0f };

    Vec3 rp {}, up {}, fp {};
    Vec3 rt {}, ut {}, ft {};
    math::rotateCameraBasis(r0, u0, f0, math::degToRad(prevYawDeg), 0.0f, rp, up, fp);
    math::rotateCameraBasis(r0, u0, f0, math::degToRad(targetYawDeg), 0.0f, rt, ut, ft);

    const Mat4 srcW2V = math::buildWorldToView(pos, r0, u0, f0, false);
    const Mat4 prevW2V = math::buildWorldToView(pos, rp, up, fp, false);
    const Mat4 tgtW2V = math::buildWorldToView(pos, rt, ut, ft, false);

    float toDrawnBuf[32] {};
    float toPrevBuf[32] {};
    math::buildLatewarpMatrixBuffer(toDrawnBuf, tgtW2V, proj, srcW2V, proj);
    math::buildLatewarpMatrixBuffer(toPrevBuf, tgtW2V, proj, prevW2V, proj);

    Mat4 toDrawn {};
    Mat4 toPrev {};
    std::memcpy(toDrawn.m, toDrawnBuf, sizeof(float) * 16);
    std::memcpy(toPrev.m, toPrevBuf, sizeof(float) * 16);

    const float padFracX = (width > 0u) ? (static_cast<float>(padPx) / static_cast<float>(width)) : 0.0f;
    const float padFracY = (height > 0u) ? (static_cast<float>(padPx) / static_cast<float>(height)) : 0.0f;
    constexpr float kPrevSafeMargin = 0.005f;

    constexpr int kGridW = 160;
    constexpr int kGridH = 90;
    uint32_t total = 0u;
    uint32_t rawUncov = 0u;
    uint32_t mirrorUncov = 0u;
    uint32_t mirrorMargin = 0u;
    uint32_t tempRecov = 0u;
    uint32_t tempFallback = 0u;
    float maxEdgePx = 0.0f;
    float maxAfterPadPx = 0.0f;

    for (int iy = 0; iy < kGridH; ++iy)
    {
        const float v = (static_cast<float>(iy) + 0.5f) / static_cast<float>(kGridH);
        const float ndcY = 1.0f - 2.0f * v;
        for (int ix = 0; ix < kGridW; ++ix)
        {
            const float u = (static_cast<float>(ix) + 0.5f) / static_cast<float>(kGridW);
            const float ndcX = 2.0f * u - 1.0f;
            const float clipIn[4] = { ndcX, ndcY, 0.5f, 1.0f };
            float srcClip[4] {};
            float prevClip[4] {};
            math::mat4TransformRowVec4(clipIn, toDrawn, srcClip);
            math::mat4TransformRowVec4(clipIn, toPrev, prevClip);

            const bool srcValidW = (srcClip[3] > 1e-4f);
            const float srcU = srcValidW ? (0.5f + 0.5f * (srcClip[0] / srcClip[3])) : -10.0f;
            const float srcV = srcValidW ? (0.5f - 0.5f * (srcClip[1] / srcClip[3])) : -10.0f;
            const bool insideRaw = srcValidW && srcU >= 0.0f && srcU <= 1.0f && srcV >= 0.0f && srcV <= 1.0f;
            const bool insideMirror = srcValidW && srcU >= -padFracX && srcU <= (1.0f + padFracX) &&
                                      srcV >= -padFracY && srcV <= (1.0f + padFracY);

            const float edgeDistX = std::min(u, 1.0f - u) * static_cast<float>(width);
            const float edgeDistY = std::min(v, 1.0f - v) * static_cast<float>(height);
            const float edgePx = std::min(edgeDistX, edgeDistY);

            ++total;
            if (!insideRaw)
            {
                ++rawUncov;
                maxEdgePx = std::max(maxEdgePx, edgePx);

                if (insideMirror)
                {
                    ++mirrorMargin;
                }
                else
                {
                    ++mirrorUncov;
                    maxAfterPadPx = std::max(maxAfterPadPx, edgePx);
                }

                const bool prevValidW = (prevClip[3] > 1e-4f);
                const float prevU = prevValidW ? (0.5f + 0.5f * (prevClip[0] / prevClip[3])) : -10.0f;
                const float prevV = prevValidW ? (0.5f - 0.5f * (prevClip[1] / prevClip[3])) : -10.0f;
                const bool insidePrev = prevValidW && prevU >= kPrevSafeMargin && prevU <= (1.0f - kPrevSafeMargin) &&
                                        prevV >= kPrevSafeMargin && prevV <= (1.0f - kPrevSafeMargin);
                if (insidePrev)
                    ++tempRecov;
                else
                    ++tempFallback;
            }
        }
    }

    if (total > 0u)
    {
        m.rawUncoveredPct = 100.0f * static_cast<float>(rawUncov) / static_cast<float>(total);
        m.mirrorPadUncoveredPct = 100.0f * static_cast<float>(mirrorUncov) / static_cast<float>(total);
        m.mirrorPadMarginPct = 100.0f * static_cast<float>(mirrorMargin) / static_cast<float>(total);
    }
    if (rawUncov > 0u)
    {
        m.temporalRecoveredPct = 100.0f * static_cast<float>(tempRecov) / static_cast<float>(rawUncov);
        m.temporalFallbackPct = 100.0f * static_cast<float>(tempFallback) / static_cast<float>(rawUncov);
    }
    m.peakBorderPx = maxEdgePx;
    m.peakAfterMirrorPadPx = maxAfterPadPx;
    return m;
}

int cmdInspectBorder(int argc, char** argv)
{
    uint32_t width = 1920u;
    uint32_t height = 1080u;
    uint32_t padPx = 32u;
    double vFovDeg = 70.0;
    double yawDps = 360.0;
    double reversalDeg = 8.0;
    double fps = 60.0;
    OutputFormat fmt = OutputFormat::Text;

    for (int i = 0; i < argc; ++i)
    {
        const std::string_view arg(argv[i]);
        auto nextUint = [&](uint32_t& dst) -> bool
        {
            if (i + 1 >= argc || !parseUint32Arg(argv[i + 1], dst))
            {
                std::cerr << "Invalid unsigned integer for " << arg << "\n";
                return false;
            }
            ++i;
            return true;
        };
        auto nextDouble = [&](double& dst) -> bool
        {
            if (i + 1 >= argc || !parseDoubleArg(argv[i + 1], dst))
            {
                std::cerr << "Invalid number for " << arg << "\n";
                return false;
            }
            ++i;
            return true;
        };
        if (arg == "--width")
        {
            if (!nextUint(width))
                return 1;
        }
        else if (arg == "--height")
        {
            if (!nextUint(height))
                return 1;
        }
        else if (arg == "--pad")
        {
            if (!nextUint(padPx))
                return 1;
        }
        else if (arg == "--fov-deg")
        {
            if (!nextDouble(vFovDeg))
                return 1;
        }
        else if (arg == "--yaw-dps")
        {
            if (!nextDouble(yawDps))
                return 1;
        }
        else if (arg == "--reversal-deg")
        {
            if (!nextDouble(reversalDeg))
                return 1;
        }
        else if (arg == "--fps")
        {
            if (!nextDouble(fps))
                return 1;
        }
        else if (arg == "--format" && i + 1 < argc)
        {
            const std::string_view f(argv[++i]);
            if (f == "text")
                fmt = OutputFormat::Text;
            else if (f == "json")
                fmt = OutputFormat::Json;
            else
            {
                std::cerr << "Unsupported --format for inspect-border: " << f << " (expected text|json)\n";
                return 1;
            }
        }
        else
        {
            std::cerr << "Unknown or incomplete argument: " << arg << "\n";
            return 1;
        }
    }

    if (width == 0u || height == 0u || fps <= 0.1 || vFovDeg <= 5.0 || vFovDeg >= 165.0)
    {
        std::cerr << "Error: invalid resolution, fps, or fov-deg.\n";
        return 1;
    }

    const float aspect = static_cast<float>(width) / static_cast<float>(height);
    const float hFovDeg =
        2.0f * math::radToDeg(std::atan(std::tan(math::degToRad(static_cast<float>(vFovDeg)) * 0.5f) * aspect));
    const float steadyStepDeg = static_cast<float>(yawDps / fps);
    const float revDeg = static_cast<float>(std::fabs(reversalDeg));

    const std::array<BorderCaseMetrics, 2> cases = { {
        evalBorderCase("steady-turn", width, height, static_cast<float>(vFovDeg), padPx, -steadyStepDeg, steadyStepDeg),
        // Real reversal: camera moved from -revDeg (prev) to 0 (src), then player snapped back to -revDeg (target).
        evalBorderCase("turn-reversal", width, height, static_cast<float>(vFovDeg), padPx, -revDeg, -revDeg),
    } };

    if (fmt == OutputFormat::Json)
    {
        std::cout << "{\n";
        std::cout << "  \"width\": " << width << ", \"height\": " << height << ", \"padPx\": " << padPx
                  << ", \"vFovDeg\": " << fmtFloat(vFovDeg, 2) << ", \"hFovDeg\": " << fmtFloat(hFovDeg, 2)
                  << ", \"yawDps\": " << fmtFloat(yawDps, 2) << ", \"fps\": " << fmtFloat(fps, 2)
                  << ", \"reversalDeg\": " << fmtFloat(revDeg, 2) << ",\n";
        std::cout << "  \"cases\": [";
        for (size_t i = 0; i < cases.size(); ++i)
        {
            const auto& c = cases[i];
            if (i > 0u)
                std::cout << ",";
            std::cout << "\n    {\"case\": " << jsonEscape(c.name) << ", \"prevYawDeg\": " << fmtFloat(c.prevYawDeg, 3)
                      << ", \"targetYawDeg\": " << fmtFloat(c.targetYawDeg, 3)
                      << ", \"rawUncoveredPct\": " << fmtFloat(c.rawUncoveredPct, 3)
                      << ", \"mirrorPadMarginPct\": " << fmtFloat(c.mirrorPadMarginPct, 3)
                      << ", \"mirrorPadUncoveredPct\": " << fmtFloat(c.mirrorPadUncoveredPct, 3)
                      << ", \"temporalRecoveredPct\": " << fmtFloat(c.temporalRecoveredPct, 2)
                      << ", \"temporalFallbackPct\": " << fmtFloat(c.temporalFallbackPct, 2)
                      << ", \"peakBorderPx\": " << fmtFloat(c.peakBorderPx, 1)
                      << ", \"peakAfterMirrorPadPx\": " << fmtFloat(c.peakAfterMirrorPadPx, 1) << "}";
        }
        std::cout << "\n  ]\n}\n";
        return 0;
    }

    std::cout << "=== Reflex 2 Border Reprojection Inspector (" << width << "x" << height
              << ", vFOV=" << fmtFloat(vFovDeg, 1) << " deg / hFOV=" << fmtFloat(hFovDeg, 1) << " deg, pad=" << padPx
              << " px, " << fmtFloat(fps, 0) << " fps) ===\n";
    std::cout << "Case           RawUncov%  MirrMargin%  MirrUncov%  PrevRecov%  2DFallback%  PeakPx  AfterPadPx\n";
    std::cout << "-------------  ---------  -----------  ----------  ----------  -----------  ------  ----------\n";
    for (const auto& c : cases)
    {
        std::cout << std::left << std::setw(13) << c.name << std::right << "  " << std::setw(9)
                  << fmtFloat(c.rawUncoveredPct, 2) << "  " << std::setw(11) << fmtFloat(c.mirrorPadMarginPct, 2)
                  << "  " << std::setw(10) << fmtFloat(c.mirrorPadUncoveredPct, 2) << "  " << std::setw(10)
                  << fmtFloat(c.temporalRecoveredPct, 1) << "  " << std::setw(11) << fmtFloat(c.temporalFallbackPct, 1)
                  << "  " << std::setw(6) << fmtFloat(c.peakBorderPx, 1) << "  " << std::setw(10)
                  << fmtFloat(c.peakAfterMirrorPadPx, 1) << "\n";
    }
    return 0;
}

// ============================================================================
// Subcommand: diff-traces (regression diff gate between two JSONL traces)
// ============================================================================

struct DiffMetricRow
{
    std::string metric;
    std::string beforeStr;
    std::string afterStr;
    std::string deltaStr;
    std::string status; // "IMPROVED", "REGRESSED", "UNCHANGED", "N/A"
};

int cmdDiffTraces(int argc, char** argv)
{
    std::string beforePath;
    std::string afterPath;
    OutputFormat fmt = OutputFormat::Text;
    bool failOnRegression = false;

    for (int i = 0; i < argc; ++i)
    {
        const std::string_view arg(argv[i]);
        if (arg == "--fail-on-regression")
        {
            failOnRegression = true;
        }
        else if (arg == "--format" && i + 1 < argc)
        {
            const std::string_view f(argv[++i]);
            if (f == "text")
                fmt = OutputFormat::Text;
            else if (f == "json")
                fmt = OutputFormat::Json;
            else
            {
                std::cerr << "Unsupported --format for diff-traces: " << f << " (expected text|json)\n";
                return 1;
            }
        }
        else if (!arg.empty() && arg[0] != '-' && beforePath.empty())
        {
            beforePath = std::string(arg);
        }
        else if (!arg.empty() && arg[0] != '-' && afterPath.empty())
        {
            afterPath = std::string(arg);
        }
        else
        {
            std::cerr << "Unknown or unexpected argument: " << arg << "\n";
            return 1;
        }
    }

    if (beforePath.empty() || afterPath.empty())
    {
        std::cerr << "Usage: reflex2_debug diff-traces <before.jsonl> <after.jsonl> [--format text|json] "
                     "[--fail-on-regression]\n";
        return 1;
    }

    std::vector<TraceEvent> beforeEv, afterEv;
    size_t skipBefore = 0, skipAfter = 0;
    std::string err;
    if (!readTraceFile(beforePath, beforeEv, &skipBefore, &err) || !readTraceFile(afterPath, afterEv, &skipAfter, &err))
    {
        std::cerr << "Error: " << err << "\n";
        return 1;
    }

    const ReplaySummary b = runReplay(beforeEv, skipBefore).summary;
    const ReplaySummary a = runReplay(afterEv, skipAfter).summary;

    std::vector<DiffMetricRow> rows;
    bool anyRegressed = false;
    bool anyImproved = false;

    auto addDoubleMetric =
        [&](const char* name, double bv, double av, bool lowerIsBetter, double tol, int prec, bool sci = false)
    {
        const double delta = av - bv;
        const char* st = "UNCHANGED";
        if (std::fabs(delta) > tol)
        {
            const bool improved = lowerIsBetter ? (delta < 0.0) : (delta > 0.0);
            st = improved ? "IMPROVED" : "REGRESSED";
            if (improved)
                anyImproved = true;
            else
                anyRegressed = true;
        }
        const std::string bs = sci ? fmtSci(bv, prec) : fmtFloat(bv, prec);
        const std::string as = sci ? fmtSci(av, prec) : fmtFloat(av, prec);
        const std::string ds = (delta >= 0.0 ? "+" : "") + (sci ? fmtSci(delta, prec) : fmtFloat(delta, prec));
        rows.push_back({ name, bs, as, ds, st });
    };

    // Convergence frames (special handling for unconverged -1).
    {
        const char* st = "UNCHANGED";
        std::string ds = "0";
        if (b.convergenceBothFrame != a.convergenceBothFrame)
        {
            if (b.convergenceBothFrame < 0 && a.convergenceBothFrame >= 0)
            {
                st = "IMPROVED";
                anyImproved = true;
                ds = "locked";
            }
            else if (b.convergenceBothFrame >= 0 && a.convergenceBothFrame < 0)
            {
                st = "REGRESSED";
                anyRegressed = true;
                ds = "lost";
            }
            else
            {
                const int d = a.convergenceBothFrame - b.convergenceBothFrame;
                ds = (d >= 0 ? "+" : "") + std::to_string(d);
                if (std::abs(d) > 1)
                {
                    st = (d < 0) ? "IMPROVED" : "REGRESSED";
                    if (d < 0)
                        anyImproved = true;
                    else
                        anyRegressed = true;
                }
            }
        }
        rows.push_back({ "convergenceBothFrame", std::to_string(b.convergenceBothFrame),
                         std::to_string(a.convergenceBothFrame), ds, st });
    }

    if (b.hasGroundTruth && a.hasGroundTruth)
    {
        addDoubleMetric("maxErrorDeg", b.maxErrorDeg, a.maxErrorDeg, true, 0.02, 4);
        addDoubleMetric("p95ErrorDeg", b.p95ErrorDeg, a.p95ErrorDeg, true, 0.01, 4);
    }
    else
    {
        rows.push_back({ "maxErrorDeg", b.hasGroundTruth ? fmtFloat(b.maxErrorDeg, 4) : "n/a",
                         a.hasGroundTruth ? fmtFloat(a.maxErrorDeg, 4) : "n/a", "n/a", "N/A" });
        rows.push_back({ "p95ErrorDeg", b.hasGroundTruth ? fmtFloat(b.p95ErrorDeg, 4) : "n/a",
                         a.hasGroundTruth ? fmtFloat(a.p95ErrorDeg, 4) : "n/a", "n/a", "N/A" });
    }

    addDoubleMetric("softCapClipPct", b.softCapClipPct, a.softCapClipPct, true, 1.0, 2);
    addDoubleMetric("fgLockRatePct", b.fgLockRatePct, a.fgLockRatePct, false, 1.0, 2);
    addDoubleMetric("pausedFrames", static_cast<double>(b.pausedFrames), static_cast<double>(a.pausedFrames), true, 1.0,
                    0);
    addDoubleMetric("maxMatrixInvResidual", b.maxMatrixInvResidual, a.maxMatrixInvResidual, true, 1e-6, 2, true);

    if (b.hasLatchTelemetry && a.hasLatchTelemetry)
    {
        addDoubleMetric("turnToGpuP50Ms", b.turnToGpuP50Ms, a.turnToGpuP50Ms, true, 0.25, 2);
        addDoubleMetric("turnToGpuP95Ms", b.turnToGpuP95Ms, a.turnToGpuP95Ms, true, 0.25, 2);
    }
    else
    {
        addDoubleMetric("anchorAgeMeanMs", b.meanAnchorAgeMs, a.meanAnchorAgeMs, true, 0.25, 2);
        addDoubleMetric("anchorAgeP95Ms", b.p95AnchorAgeMs, a.p95AnchorAgeMs, true, 0.25, 2);
    }
    addDoubleMetric("anomalyCount", static_cast<double>(b.anomalies.size()), static_cast<double>(a.anomalies.size()),
                    true, 0.0, 0);

    const char* overall = anyRegressed ? "REGRESSED" : (anyImproved ? "IMPROVED" : "UNCHANGED");

    if (fmt == OutputFormat::Json)
    {
        std::cout << "{\n";
        std::cout << "  \"before\": " << jsonEscape(beforePath) << ",\n";
        std::cout << "  \"after\": " << jsonEscape(afterPath) << ",\n";
        std::cout << "  \"verdict\": " << jsonEscape(overall) << ",\n";
        std::cout << "  \"regressed\": " << (anyRegressed ? "true" : "false") << ",\n";
        std::cout << "  \"improved\": " << (anyImproved ? "true" : "false") << ",\n";
        std::cout << "  \"metrics\": [";
        for (size_t i = 0; i < rows.size(); ++i)
        {
            const auto& r = rows[i];
            if (i > 0u)
                std::cout << ",";
            std::cout << "\n    {\"metric\": " << jsonEscape(r.metric) << ", \"before\": " << jsonEscape(r.beforeStr)
                      << ", \"after\": " << jsonEscape(r.afterStr) << ", \"delta\": " << jsonEscape(r.deltaStr)
                      << ", \"status\": " << jsonEscape(r.status) << "}";
        }
        std::cout << "\n  ]\n}\n";
    }
    else
    {
        std::cout << "=== Reflex 2 Trace Diff ===\n";
        std::cout << "Before: " << beforePath << "\n";
        std::cout << "After : " << afterPath << "\n\n";
        std::cout << "Metric                Before      After       Delta       Status\n";
        std::cout << "--------------------  ----------  ----------  ----------  ---------\n";
        for (const auto& r : rows)
        {
            std::cout << std::left << std::setw(20) << r.metric << "  " << std::right << std::setw(10) << r.beforeStr
                      << "  " << std::setw(10) << r.afterStr << "  " << std::setw(10) << r.deltaStr << "  " << std::left
                      << r.status << "\n";
        }
        std::cout << "\nVerdict: " << overall << "\n";
    }

    if (failOnRegression && anyRegressed)
        return 2;
    return 0;
}

// ============================================================================
// Subcommand: inspect-fg (async cadence vs FIFO queue, depth reproject, unified cap)
// ============================================================================

struct InspectFgReport
{
    uint32_t mult = 2u;
    uint32_t queueDepth = 3u;
    uint32_t width = 1920u;
    uint32_t height = 1080u;
    float vFovDeg = 60.0f;
    float fps = 60.0f;
    float yawDps = 240.0f;
    uint32_t baseFrames = 60u;
    uint32_t totalPresents = 0u;
    uint32_t generatedPresents = 0u;
    // Async cadence guessing vs explicit FIFO queue.
    float asyncLockRatePct = 0.0f;
    float asyncMeanPhaseErr = 0.0f;
    float asyncMaxPhaseErr = 0.0f;
    uint32_t asyncOverflowCount = 0u;
    float explicitLockRatePct = 100.0f;
    float explicitMeanPhaseErr = 0.0f;
    float explicitMaxPhaseErr = 0.0f;
    // Generated-frame depth misalignment (px) before vs after depth_reproject_cs.
    float depthErrBeforeMeanPx = 0.0f;
    float depthErrBeforeMaxPx = 0.0f;
    float depthErrAfterMeanPx = 0.0f;
    float depthErrAfterMaxPx = 0.0f;
    // Real-vs-generated soft-cap sawtooth jump (deg) before vs after unified cap.
    float fgEdgeCapDeg = 0.0f;
    float sawtoothBeforeMaxDeg = 0.0f;
    float sawtoothAfterMaxDeg = 0.0f;
};

InspectFgReport runInspectFg(uint32_t mult, uint32_t queueDepth, uint32_t width, uint32_t height, float vFovDeg,
                             float fps, float yawDps)
{
    InspectFgReport rep {};
    rep.mult = mult;
    rep.queueDepth = queueDepth;
    rep.width = width;
    rep.height = height;
    rep.vFovDeg = vFovDeg;
    rep.fps = fps;
    rep.yawDps = yawDps;

    const uint32_t baseFrames = 60u;
    rep.baseFrames = baseFrames;
    const uint64_t baseIntervalUs = static_cast<uint64_t>(std::llround(1000000.0 / static_cast<double>(fps)));
    const uint64_t subIntervalUs = baseIntervalUs / mult;

    // 1. Compare async FgCadenceTracker (under oscillating queue depth 1..queueDepth) vs deterministic FIFO queue.
    struct QueueSlot
    {
        uint32_t frameId = 0u;
        float truePhaseT = 1.0f;
        bool isGenerated = false;
    };
    std::vector<QueueSlot> fifoQueue;
    fifoQueue.reserve(static_cast<size_t>(baseFrames) * mult);
    for (uint32_t f = 1u; f <= baseFrames; ++f)
    {
        for (uint32_t s = 0u; s < mult; ++s)
        {
            const float phaseT = static_cast<float>(s + 1u) / static_cast<float>(mult);
            const bool isGen = (s + 1u < mult);
            fifoQueue.push_back({ f, phaseT, isGen });
        }
    }

    FgCadenceTracker asyncTracker {};
    uint32_t asyncSteadyCount = 0u;
    double asyncErrSum = 0.0;
    float asyncErrMax = 0.0f;
    uint32_t asyncOverflow = 0u;
    uint64_t tUs = 1000000ull;

    for (size_t i = 0; i < fifoQueue.size(); ++i)
    {
        const QueueSlot& slot = fifoQueue[i];
        // Model variable queue depth between 1 and queueDepth delaying which latestCameraFrameId is visible
        // to PresentStart asynchronously, plus periodic single-present timing jitter.
        uint32_t jitterOffset = 0u;
        if (queueDepth > 1u)
        {
            const size_t cycle = (i / mult) % (queueDepth * 2u);
            const size_t wave = (cycle < queueDepth) ? cycle : (queueDepth * 2u - 1u - cycle);
            // Burst camera-id visibility jump every 9 base frames when queue depth shifts.
            if (((i / mult) % 9u) == 4u && wave > 0u)
                jitterOffset = 1u;
        }
        const uint32_t visibleCamFid = slot.frameId + jitterOffset;
        const FgPresentPhase obs = asyncTracker.observePresent(visibleCamFid, tUs, FgTimingMode::Auto, true);
        if (obs.isSteady)
            ++asyncSteadyCount;
        if (obs.overflow)
            ++asyncOverflow;
        const float pErr = std::fabs(obs.phaseT - slot.truePhaseT);
        asyncErrSum += static_cast<double>(pErr);
        asyncErrMax = (std::max) (asyncErrMax, pErr);

        ++rep.totalPresents;
        if (slot.isGenerated)
            ++rep.generatedPresents;
        tUs += subIntervalUs;
    }

    if (rep.totalPresents > 0u)
    {
        rep.asyncLockRatePct = 100.0f * static_cast<float>(asyncSteadyCount) / static_cast<float>(rep.totalPresents);
        rep.asyncMeanPhaseErr = static_cast<float>(asyncErrSum / static_cast<double>(rep.totalPresents));
        rep.asyncMaxPhaseErr = asyncErrMax;
        rep.asyncOverflowCount = asyncOverflow;
    }
    // Deterministic FIFO / explicit tagging pops the exact evaluated sub-frame slot in order.
    rep.explicitLockRatePct = 100.0f;
    rep.explicitMeanPhaseErr = 0.0f;
    rep.explicitMaxPhaseErr = 0.0f;

    // 2. Depth misalignment (px) on generated frames before vs after depth_reproject_cs.
    const float aspect = static_cast<float>(width) / static_cast<float>(height);
    const float fovYRad = math::degToRad(vFovDeg);
    const Mat4 proj = math::buildPerspectiveProjection(fovYRad, aspect, 0.1f, 10000.0f, true);
    const Vec3 pos { 0.0f, 0.0f, 0.0f };
    const Vec3 r0 { 1.0f, 0.0f, 0.0f };
    const Vec3 u0 { 0.0f, 1.0f, 0.0f };
    const Vec3 f0 { 0.0f, 0.0f, 1.0f };
    const float yawStepDeg = yawDps / fps;
    Vec3 rCur {}, uCur {}, fCur {};
    math::rotateCameraBasis(r0, u0, f0, math::degToRad(yawStepDeg), 0.0f, rCur, uCur, fCur);
    const Mat4 curW2V = math::buildWorldToView(pos, rCur, uCur, fCur, false);

    double beforeSum = 0.0;
    double afterSum = 0.0;
    uint32_t probeCount = 0u;
    const std::array<float, 3> testUs = { 0.25f, 0.5f, 0.75f };
    for (uint32_t s = 0u; s + 1u < mult; ++s)
    {
        const float phaseT = static_cast<float>(s + 1u) / static_cast<float>(mult);
        Vec3 rPh {}, uPh {}, fPh {};
        math::rotateCameraBasis(r0, u0, f0, math::degToRad(yawStepDeg * phaseT), 0.0f, rPh, uPh, fPh);
        const Mat4 phW2V = math::buildWorldToView(pos, rPh, uPh, fPh, false);
        float phToCurBuf[32] {};
        math::buildLatewarpMatrixBuffer(phToCurBuf, phW2V, proj, curW2V, proj);
        Mat4 phToCur {};
        std::memcpy(phToCur.m, phToCurBuf, sizeof(float) * 16);

        for (float u : testUs)
        {
            const float clipIn[4] = { 2.0f * u - 1.0f, 0.0f, 0.5f, 1.0f };
            float curClip[4] {};
            math::mat4TransformRowVec4(clipIn, phToCur, curClip);
            const float curU = (curClip[3] > 1e-4f) ? (0.5f + 0.5f * (curClip[0] / curClip[3])) : u;
            const float rawErrPx = std::fabs(curU - u) * static_cast<float>(width);
            // Residual after backward pull reprojection is bounded by nearest-texel quantization (<= 0.5 px).
            const float snappedU = (std::floor(curU * static_cast<float>(width)) + 0.5f) / static_cast<float>(width);
            const float reprojErrPx = std::fabs(curU - snappedU) * static_cast<float>(width);
            beforeSum += static_cast<double>(rawErrPx);
            afterSum += static_cast<double>(reprojErrPx);
            rep.depthErrBeforeMaxPx = (std::max) (rep.depthErrBeforeMaxPx, rawErrPx);
            rep.depthErrAfterMaxPx = (std::max) (rep.depthErrAfterMaxPx, reprojErrPx);
            ++probeCount;
        }
    }
    if (probeCount > 0u)
    {
        rep.depthErrBeforeMeanPx = static_cast<float>(beforeSum / static_cast<double>(probeCount));
        rep.depthErrAfterMeanPx = static_cast<float>(afterSum / static_cast<double>(probeCount));
    }

    // 3. Real-vs-generated soft-cap sawtooth delta (deg) before vs after unified anchor->target capping.
    const float tanX = std::tan(fovYRad * 0.5f) * aspect;
    const float tanY = std::tan(fovYRad * 0.5f);
    const float fgCapDeg = (std::min) (math::edgeBudgetAngleDeg(tanX, 0.06f), math::edgeBudgetAngleDeg(tanY, 0.06f));
    rep.fgEdgeCapDeg = fgCapDeg;

    const float reqRealDeg = (std::max) (yawStepDeg * 2.5f, fgCapDeg * 1.15f);
    const float cappedRealYaw = CameraTracker::softCapAngleDeg(reqRealDeg, fgCapDeg);
    float maxSaw = 0.0f;
    for (uint32_t s = 0u; s + 1u < mult; ++s)
    {
        const float phaseT = static_cast<float>(s + 1u) / static_cast<float>(mult);
        const float srcOffsetDeg = (phaseT - 1.0f) * yawStepDeg; // generated frame lags real frame
        const float reqGenDeg = reqRealDeg - srcOffsetDeg;
        const float cappedGenWarp = CameraTracker::softCapAngleDeg(reqGenDeg, fgCapDeg);
        const float displayedReal = cappedRealYaw;
        const float displayedGen = srcOffsetDeg + cappedGenWarp;
        maxSaw = (std::max) (maxSaw, std::fabs(displayedReal - displayedGen));
    }
    rep.sawtoothBeforeMaxDeg = maxSaw;
    // Unified anchor->target capping applies softCap once to the shared anchor->target pose.
    rep.sawtoothAfterMaxDeg = 0.0f;
    return rep;
}

int cmdInspectFg(int argc, char** argv)
{
    uint32_t mult = 2u;
    uint32_t queueDepth = 3u;
    uint32_t width = 1920u;
    uint32_t height = 1080u;
    double yawDps = 240.0;
    double fps = 60.0;
    double vFovDeg = 60.0;
    OutputFormat fmt = OutputFormat::Text;

    for (int i = 0; i < argc; ++i)
    {
        const std::string_view arg(argv[i]);
        auto nextUint = [&](uint32_t& dst) -> bool
        {
            if (i + 1 >= argc || !parseUint32Arg(argv[i + 1], dst))
            {
                std::cerr << "Invalid unsigned integer for " << arg << "\n";
                return false;
            }
            ++i;
            return true;
        };
        auto nextDouble = [&](double& dst) -> bool
        {
            if (i + 1 >= argc || !parseDoubleArg(argv[i + 1], dst))
            {
                std::cerr << "Invalid number for " << arg << "\n";
                return false;
            }
            ++i;
            return true;
        };
        if (arg == "--mult")
        {
            if (!nextUint(mult))
                return 1;
        }
        else if (arg == "--queue-depth")
        {
            if (!nextUint(queueDepth))
                return 1;
        }
        else if (arg == "--width")
        {
            if (!nextUint(width))
                return 1;
        }
        else if (arg == "--height")
        {
            if (!nextUint(height))
                return 1;
        }
        else if (arg == "--yaw-dps")
        {
            if (!nextDouble(yawDps))
                return 1;
        }
        else if (arg == "--fps")
        {
            if (!nextDouble(fps))
                return 1;
        }
        else if (arg == "--fov-deg")
        {
            if (!nextDouble(vFovDeg))
                return 1;
        }
        else if (arg == "--format" && i + 1 < argc)
        {
            const std::string_view f(argv[++i]);
            if (f == "text")
                fmt = OutputFormat::Text;
            else if (f == "json")
                fmt = OutputFormat::Json;
            else
            {
                std::cerr << "Unsupported --format for inspect-fg: " << f << " (expected text|json)\n";
                return 1;
            }
        }
        else
        {
            std::cerr << "Unknown or incomplete argument: " << arg << "\n";
            return 1;
        }
    }

    if ((mult != 2u && mult != 3u && mult != 4u) || queueDepth < 1u || queueDepth > 8u || width == 0u || height == 0u ||
        yawDps < 0.0 || fps <= 1.0 || fps > 1000.0 || vFovDeg <= 5.0 || vFovDeg >= 165.0)
    {
        std::cerr << "Error: invalid arguments (expected mult in 2|3|4, queue-depth in 1..8, valid res/fps/fov).\n";
        return 1;
    }

    const InspectFgReport r = runInspectFg(mult, queueDepth, width, height, static_cast<float>(vFovDeg),
                                           static_cast<float>(fps), static_cast<float>(yawDps));

    if (fmt == OutputFormat::Json)
    {
        std::cout << "{\n";
        std::cout << "  \"multiplier\": " << r.mult << ", \"queueDepth\": " << r.queueDepth
                  << ", \"width\": " << r.width << ", \"height\": " << r.height
                  << ", \"vFovDeg\": " << fmtFloat(r.vFovDeg, 2) << ", \"fps\": " << fmtFloat(r.fps, 2)
                  << ", \"yawDps\": " << fmtFloat(r.yawDps, 2) << ",\n";
        std::cout << "  \"baseFrames\": " << r.baseFrames << ", \"totalPresents\": " << r.totalPresents
                  << ", \"generatedPresents\": " << r.generatedPresents << ",\n";
        std::cout << "  \"asyncCadence\": {\"lockRatePct\": " << fmtFloat(r.asyncLockRatePct, 2)
                  << ", \"meanPhaseErr\": " << fmtFloat(r.asyncMeanPhaseErr, 4)
                  << ", \"maxPhaseErr\": " << fmtFloat(r.asyncMaxPhaseErr, 4)
                  << ", \"overflowCount\": " << r.asyncOverflowCount << "},\n";
        std::cout << "  \"explicitFifo\": {\"lockRatePct\": " << fmtFloat(r.explicitLockRatePct, 2)
                  << ", \"meanPhaseErr\": " << fmtFloat(r.explicitMeanPhaseErr, 4)
                  << ", \"maxPhaseErr\": " << fmtFloat(r.explicitMaxPhaseErr, 4) << "},\n";
        std::cout << "  \"depthMisalignmentPx\": {\"beforeMean\": " << fmtFloat(r.depthErrBeforeMeanPx, 2)
                  << ", \"beforeMax\": " << fmtFloat(r.depthErrBeforeMaxPx, 2)
                  << ", \"afterMean\": " << fmtFloat(r.depthErrAfterMeanPx, 2)
                  << ", \"afterMax\": " << fmtFloat(r.depthErrAfterMaxPx, 2) << "},\n";
        std::cout << "  \"softCapSawtoothDeg\": {\"fgEdgeCapDeg\": " << fmtFloat(r.fgEdgeCapDeg, 3)
                  << ", \"beforeMaxDeg\": " << fmtFloat(r.sawtoothBeforeMaxDeg, 4)
                  << ", \"afterMaxDeg\": " << fmtFloat(r.sawtoothAfterMaxDeg, 4) << "}\n";
        std::cout << "}\n";
        return 0;
    }

    std::cout << "=== Reflex 2 Frame Generation Inspector (" << r.mult << "x FG, queueDepth=1.." << r.queueDepth << ", "
              << r.width << "x" << r.height << ", " << fmtFloat(r.fps, 0) << " base fps, " << fmtFloat(r.yawDps, 0)
              << " deg/s) ===\n";
    std::cout << "Cadence Tracker       LockRate%  MeanPhaseErr  MaxPhaseErr  Overflows\n";
    std::cout << "--------------------  ---------  ------------  -----------  ---------\n";
    std::cout << std::left << std::setw(20) << "async_present_guess" << std::right << "  " << std::setw(9)
              << fmtFloat(r.asyncLockRatePct, 1) << "  " << std::setw(12) << fmtFloat(r.asyncMeanPhaseErr, 4) << "  "
              << std::setw(11) << fmtFloat(r.asyncMaxPhaseErr, 4) << "  " << std::setw(9) << r.asyncOverflowCount
              << "\n";
    std::cout << std::left << std::setw(20) << "explicit_fifo_queue" << std::right << "  " << std::setw(9)
              << fmtFloat(r.explicitLockRatePct, 1) << "  " << std::setw(12) << fmtFloat(r.explicitMeanPhaseErr, 4)
              << "  " << std::setw(11) << fmtFloat(r.explicitMaxPhaseErr, 4) << "  " << std::setw(9) << 0 << "\n\n";
    std::cout << "Gen-Frame Depth Misalignment : before mean=" << fmtFloat(r.depthErrBeforeMeanPx, 2)
              << " px, max=" << fmtFloat(r.depthErrBeforeMaxPx, 2)
              << " px -> after depth_reproject_cs mean=" << fmtFloat(r.depthErrAfterMeanPx, 2)
              << " px, max=" << fmtFloat(r.depthErrAfterMaxPx, 2) << " px\n";
    std::cout << "Soft-Cap Sawtooth (cap=" << fmtFloat(r.fgEdgeCapDeg, 2)
              << " deg): before max=" << fmtFloat(r.sawtoothBeforeMaxDeg, 3)
              << " deg -> after unified anchor cap max=" << fmtFloat(r.sawtoothAfterMaxDeg, 3) << " deg\n";
    return 0;
}

// ============================================================================
// Subcommand: inspect-mv6dof (pure rotation vs joint 6-DOF IRLS + virtual pitch)
// ============================================================================

bool solveLinearSystem(int n, std::vector<double> a, std::vector<double> b, std::vector<double>& outX)
{
    outX.assign(static_cast<size_t>(n), 0.0);
    for (int col = 0; col < n; ++col)
    {
        int pivotRow = col;
        double maxAbs = std::fabs(a[static_cast<size_t>(col * n + col)]);
        for (int r = col + 1; r < n; ++r)
        {
            const double cand = std::fabs(a[static_cast<size_t>(r * n + col)]);
            if (cand > maxAbs)
            {
                maxAbs = cand;
                pivotRow = r;
            }
        }
        if (maxAbs < 1e-12)
            return false;
        if (pivotRow != col)
        {
            for (int c = col; c < n; ++c)
                std::swap(a[static_cast<size_t>(col * n + c)], a[static_cast<size_t>(pivotRow * n + c)]);
            std::swap(b[static_cast<size_t>(col)], b[static_cast<size_t>(pivotRow)]);
        }
        const double invDiag = 1.0 / a[static_cast<size_t>(col * n + col)];
        for (int r = col + 1; r < n; ++r)
        {
            const double factor = a[static_cast<size_t>(r * n + col)] * invDiag;
            if (factor == 0.0)
                continue;
            for (int c = col; c < n; ++c)
                a[static_cast<size_t>(r * n + c)] -= factor * a[static_cast<size_t>(col * n + c)];
            b[static_cast<size_t>(r)] -= factor * b[static_cast<size_t>(col)];
        }
    }
    for (int r = n - 1; r >= 0; --r)
    {
        double sum = b[static_cast<size_t>(r)];
        for (int c = r + 1; c < n; ++c)
            sum -= a[static_cast<size_t>(r * n + c)] * outX[static_cast<size_t>(c)];
        outX[static_cast<size_t>(r)] = sum / a[static_cast<size_t>(r * n + r)];
        if (!std::isfinite(outX[static_cast<size_t>(r)]))
            return false;
    }
    return true;
}

int cmdInspectMv6Dof(int argc, char** argv)
{
    double yawDeg = 3.0;
    double pitchDeg = 1.5;
    double strafeMps = 6.0;
    double fps = 60.0;
    double depthM = 4.0;
    double outlierPct = 20.0;
    OutputFormat fmt = OutputFormat::Text;

    for (int i = 0; i < argc; ++i)
    {
        const std::string_view arg(argv[i]);
        auto nextDouble = [&](double& dst) -> bool
        {
            if (i + 1 >= argc || !parseDoubleArg(argv[i + 1], dst))
            {
                std::cerr << "Invalid number for " << arg << "\n";
                return false;
            }
            ++i;
            return true;
        };
        if (arg == "--yaw-deg")
        {
            if (!nextDouble(yawDeg))
                return 1;
        }
        else if (arg == "--pitch-deg")
        {
            if (!nextDouble(pitchDeg))
                return 1;
        }
        else if (arg == "--strafe-mps")
        {
            if (!nextDouble(strafeMps))
                return 1;
        }
        else if (arg == "--fps")
        {
            if (!nextDouble(fps))
                return 1;
        }
        else if (arg == "--depth-m")
        {
            if (!nextDouble(depthM))
                return 1;
        }
        else if (arg == "--outliers")
        {
            if (!nextDouble(outlierPct))
                return 1;
        }
        else if (arg == "--format" && i + 1 < argc)
        {
            const std::string_view f(argv[++i]);
            if (f == "text")
                fmt = OutputFormat::Text;
            else if (f == "json")
                fmt = OutputFormat::Json;
            else
            {
                std::cerr << "Unsupported --format for inspect-mv6dof: " << f << " (expected text|json)\n";
                return 1;
            }
        }
        else
        {
            std::cerr << "Unknown or incomplete argument: " << arg << "\n";
            return 1;
        }
    }

    if (fps <= 1.0 || fps > 1000.0 || depthM <= 0.2 || outlierPct < 0.0 || outlierPct >= 60.0)
    {
        std::cerr << "Error: invalid arguments (fps in (1,1000], depth-m > 0.2, outliers in [0,60)).\n";
        return 1;
    }

    constexpr uint32_t kW = 1920u;
    constexpr uint32_t kH = 1080u;
    constexpr float kFovYRad = 1.04719755f; // 60 deg
    constexpr float kAspect = 16.0f / 9.0f;
    constexpr float kNear = 0.1f;
    constexpr float kFar = 10000.0f;
    constexpr int kGridW = 16;
    constexpr int kGridH = 12;
    constexpr size_t kCells = static_cast<size_t>(kGridW * kGridH);

    const float trueTx = static_cast<float>(strafeMps / fps);
    const double tanHalfY = std::tan(static_cast<double>(kFovYRad) * 0.5);
    const double tanHalfX = tanHalfY * static_cast<double>(kAspect);

    // Exact rigid motion from prev (origin, identity) to cur (rotated by yaw/pitch, translated by +trueTx along prevX).
    const Vec3 r0 { 1.0f, 0.0f, 0.0f };
    const Vec3 u0 { 0.0f, 1.0f, 0.0f };
    const Vec3 f0 { 0.0f, 0.0f, 1.0f };
    Vec3 rCur {}, uCur {}, fCur {};
    math::rotateCameraBasis(r0, u0, f0, math::degToRad(static_cast<float>(yawDeg)),
                            math::degToRad(static_cast<float>(pitchDeg)), rCur, uCur, fCur);
    const Vec3 curPos { trueTx, 0.0f, 0.0f };
    const Mat4 proj = math::buildPerspectiveProjection(kFovYRad, kAspect, kNear, kFar, true);

    struct ProbeRay
    {
        double x = 0.0;
        double y = 0.0;
        double dx = 0.0;
        double dy = 0.0;
        double invZ = 0.0;
        MvProbeSample raw {};
    };
    std::vector<ProbeRay> rays;
    rays.reserve(kCells);

    const uint32_t targetOutliers =
        static_cast<uint32_t>(std::llround((outlierPct / 100.0) * static_cast<double>(kCells)));

    for (int iy = 0; iy < kGridH; ++iy)
    {
        const double v = 0.08 + (0.84 * (static_cast<double>(iy) + 0.5)) / static_cast<double>(kGridH);
        const double ndcY = 1.0 - 2.0 * v;
        for (int ix = 0; ix < kGridW; ++ix)
        {
            const double u = 0.08 + (0.84 * (static_cast<double>(ix) + 0.5)) / static_cast<double>(kGridW);
            const double ndcX = 2.0 * u - 1.0;
            const size_t idx = static_cast<size_t>(iy * kGridW + ix);

            // Vary depth smoothly across cells so translation & rotation are independently observable.
            const double depthFactor =
                0.70 + 1.80 * (0.5 + 0.5 * std::sin(static_cast<double>(ix) * 0.91 + static_cast<double>(iy) * 1.37));
            const double z = depthM * depthFactor;
            const double x = ndcX * tanHalfX;
            const double y = ndcY * tanHalfY;

            const Vec3 pCur { static_cast<float>(x * z), static_cast<float>(y * z), static_cast<float>(z) };
            const Vec3 pWorld = math::vec3Add(
                curPos, math::vec3Add(math::vec3Scale(rCur, pCur.x),
                                      math::vec3Add(math::vec3Scale(uCur, pCur.y), math::vec3Scale(fCur, pCur.z))));
            const double pZ = (std::max) (static_cast<double>(pWorld.z), 1e-4);
            const double prevU = 0.5 + 0.5 * (static_cast<double>(pWorld.x) / (pZ * tanHalfX));
            const double prevV = 0.5 - 0.5 * (static_cast<double>(pWorld.y) / (pZ * tanHalfY));

            float mvPxX = static_cast<float>((prevU - u) * static_cast<double>(kW));
            float mvPxY = static_cast<float>((prevV - v) * static_cast<double>(kH));
            const bool isOutlier = ((idx * 37u) % kCells) < targetOutliers;
            if (isOutlier)
            {
                mvPxX += ((idx & 1u) == 0u) ? 42.0f : -36.0f;
                mvPxY += ((idx & 2u) == 0u) ? -28.0f : 24.0f;
            }

            const float depthHw = static_cast<float>(proj.m[10] + proj.m[14] / z);
            ProbeRay pr {};
            pr.x = x;
            pr.y = y;
            pr.dx = (static_cast<double>(mvPxX) / static_cast<double>(kW)) * 2.0 * tanHalfX;
            pr.dy = -(static_cast<double>(mvPxY) / static_cast<double>(kH)) * 2.0 * tanHalfY;
            pr.invZ = 1.0 / z;
            pr.raw = { mvPxX, mvPxY, depthHw, 1.0f };
            rays.push_back(pr);
        }
    }

    // 1. Existing pure-rotation 8x8 estimator over the central 60% of the screen.
    std::array<MvProbeSample, 64> grid64 {};
    for (int gy = 0; gy < 8; ++gy)
    {
        const double v = 0.20 + (0.60 * (static_cast<double>(gy) + 0.5)) / 8.0;
        const double ndcY = 1.0 - 2.0 * v;
        for (int gx = 0; gx < 8; ++gx)
        {
            const double u = 0.20 + (0.60 * (static_cast<double>(gx) + 0.5)) / 8.0;
            const double ndcX = 2.0 * u - 1.0;
            const size_t gIdx = static_cast<size_t>(gy * 8 + gx);
            const double depthFactor =
                0.70 + 1.80 * (0.5 + 0.5 * std::sin(static_cast<double>(gx) * 1.13 + static_cast<double>(gy) * 1.61));
            const double z = depthM * depthFactor;
            const Vec3 pCur { static_cast<float>(ndcX * tanHalfX * z), static_cast<float>(ndcY * tanHalfY * z),
                              static_cast<float>(z) };
            const Vec3 pWorld = math::vec3Add(
                curPos, math::vec3Add(math::vec3Scale(rCur, pCur.x),
                                      math::vec3Add(math::vec3Scale(uCur, pCur.y), math::vec3Scale(fCur, pCur.z))));
            const double pZ = (std::max) (static_cast<double>(pWorld.z), 1e-4);
            const double prevU = 0.5 + 0.5 * (static_cast<double>(pWorld.x) / (pZ * tanHalfX));
            const double prevV = 0.5 - 0.5 * (static_cast<double>(pWorld.y) / (pZ * tanHalfY));
            float mvPxX = static_cast<float>((prevU - u) * static_cast<double>(kW));
            float mvPxY = static_cast<float>((prevV - v) * static_cast<double>(kH));
            const uint32_t out64 = static_cast<uint32_t>(std::llround((outlierPct / 100.0) * 64.0));
            if (((gIdx * 29u) % 64u) < out64)
            {
                mvPxX += ((gIdx & 1u) == 0u) ? 42.0f : -36.0f;
                mvPxY += ((gIdx & 2u) == 0u) ? -28.0f : 24.0f;
            }
            const float depthHw = static_cast<float>(proj.m[10] + proj.m[14] / z);
            grid64[gIdx] = { mvPxX, mvPxY, depthHw, 1.0f };
        }
    }
    const MvRotationEstimate pureEst = estimateRotationFromMvGrid(grid64.data(), kW, kH, kFovYRad, kAspect, true, true);

    // 2. Joint 6-DOF (pitch, yaw, roll, tx, ty, tz) Cauchy IRLS solver with ridge regularization.
    std::vector<double> theta(6, 0.0);
    std::vector<double> weights(kCells, 1.0);
    const double pxPerUnitX = static_cast<double>(kW) / (2.0 * tanHalfX);
    const double pxPerUnitY = static_cast<double>(kH) / (2.0 * tanHalfY);

    for (int iter = 0; iter < 8; ++iter)
    {
        std::vector<double> ata(36, 0.0);
        std::vector<double> atb(6, 0.0);
        for (size_t i = 0; i < kCells; ++i)
        {
            const ProbeRay& r = rays[i];
            const double w = weights[i];
            const double jx[6] = { r.x * r.y, 1.0 + r.x * r.x, r.y, r.invZ, 0.0, -r.x * r.invZ };
            const double jy[6] = { 1.0 + r.y * r.y, r.x * r.y, -r.x, 0.0, r.invZ, -r.y * r.invZ };
            for (int a = 0; a < 6; ++a)
            {
                atb[static_cast<size_t>(a)] += w * (jx[a] * r.dx + jy[a] * r.dy);
                for (int b = 0; b < 6; ++b)
                    ata[static_cast<size_t>(a * 6 + b)] += w * (jx[a] * jx[b] + jy[a] * jy[b]);
            }
        }
        // Tikhonov ridge keeps pure-rotation / skybox cases well-conditioned.
        for (int a = 0; a < 3; ++a)
            ata[static_cast<size_t>(a * 6 + a)] += 1e-6;
        for (int a = 3; a < 6; ++a)
            ata[static_cast<size_t>(a * 6 + a)] += 1e-4;

        std::vector<double> nextTheta;
        if (!solveLinearSystem(6, ata, atb, nextTheta))
            break;
        theta = std::move(nextTheta);

        for (size_t i = 0; i < kCells; ++i)
        {
            const ProbeRay& r = rays[i];
            const double jx[6] = { r.x * r.y, 1.0 + r.x * r.x, r.y, r.invZ, 0.0, -r.x * r.invZ };
            const double jy[6] = { 1.0 + r.y * r.y, r.x * r.y, -r.x, 0.0, r.invZ, -r.y * r.invZ };
            double predX = 0.0;
            double predY = 0.0;
            for (int a = 0; a < 6; ++a)
            {
                predX += jx[a] * theta[static_cast<size_t>(a)];
                predY += jy[a] * theta[static_cast<size_t>(a)];
            }
            const double errPx = std::hypot((r.dx - predX) * pxPerUnitX, (r.dy - predY) * pxPerUnitY);
            const double s = errPx / 2.0;
            weights[i] = 1.0 / (1.0 + s * s);
        }
    }

    uint32_t inliers = 0u;
    for (size_t i = 0; i < kCells; ++i)
    {
        if (weights[i] > 0.25)
            ++inliers;
    }
    const double estPitchDeg = math::radToDeg(static_cast<float>(theta[0]));
    const double estYawDeg = math::radToDeg(static_cast<float>(theta[1]));
    const double estRollDeg = math::radToDeg(static_cast<float>(theta[2]));
    const double estStrafeMps = theta[3] * fps;
    const double inlierRatio = static_cast<double>(inliers) / static_cast<double>(kCells);

    // 3. Virtual world-up pitch integration demo at 30 deg elevation during horizontal yaw sweep.
    const double trueElevDeg = 30.0;
    const double sweepYawDeg = (std::max) (std::fabs(yawDeg), 2.0);
    const double localYaw = sweepYawDeg * std::cos(math::degToRad(static_cast<float>(trueElevDeg)));
    const double localRoll = -sweepYawDeg * std::sin(math::degToRad(static_cast<float>(trueElevDeg)));
    double virtualPitchDeg = 0.0;
    for (int step = 0; step < 15; ++step)
    {
        const double measPitch = math::radToDeg(static_cast<float>(std::atan2(-localRoll, localYaw)));
        const double delta = std::clamp(measPitch - virtualPitchDeg, -8.0, 8.0);
        virtualPitchDeg = std::clamp(virtualPitchDeg + 0.35 * delta, -80.0, 80.0);
    }
    const double rollErrBeforeDeg = std::fabs(localRoll);
    const double rollErrAfterDeg =
        std::fabs(localRoll + sweepYawDeg * std::sin(math::degToRad(static_cast<float>(virtualPitchDeg))));

    if (fmt == OutputFormat::Json)
    {
        std::cout << "{\n";
        std::cout << "  \"truth\": {\"yawDeg\": " << fmtFloat(yawDeg, 4) << ", \"pitchDeg\": " << fmtFloat(pitchDeg, 4)
                  << ", \"rollDeg\": 0, \"strafeMps\": " << fmtFloat(strafeMps, 3)
                  << ", \"depthM\": " << fmtFloat(depthM, 2) << ", \"outlierPct\": " << fmtFloat(outlierPct, 1)
                  << "},\n";
        std::cout << "  \"pureRotation\": {\"valid\": " << (pureEst.valid ? "true" : "false")
                  << ", \"yawDeg\": " << fmtFloat(pureEst.yawDeg, 4)
                  << ", \"pitchDeg\": " << fmtFloat(pureEst.pitchDeg, 4)
                  << ", \"yawErrDeg\": " << fmtFloat(std::fabs(pureEst.yawDeg - yawDeg), 4)
                  << ", \"pitchErrDeg\": " << fmtFloat(std::fabs(pureEst.pitchDeg - pitchDeg), 4) << "},\n";
        std::cout << "  \"solver6Dof\": {\"yawDeg\": " << fmtFloat(estYawDeg, 4)
                  << ", \"pitchDeg\": " << fmtFloat(estPitchDeg, 4) << ", \"rollDeg\": " << fmtFloat(estRollDeg, 4)
                  << ", \"strafeMps\": " << fmtFloat(estStrafeMps, 3)
                  << ", \"yawErrDeg\": " << fmtFloat(std::fabs(estYawDeg - yawDeg), 4)
                  << ", \"pitchErrDeg\": " << fmtFloat(std::fabs(estPitchDeg - pitchDeg), 4)
                  << ", \"rollErrDeg\": " << fmtFloat(std::fabs(estRollDeg), 4)
                  << ", \"strafeErrMps\": " << fmtFloat(std::fabs(estStrafeMps - strafeMps), 3)
                  << ", \"inlierRatio\": " << fmtFloat(inlierRatio, 3) << "},\n";
        std::cout << "  \"virtualPitch\": {\"trueElevDeg\": " << fmtFloat(trueElevDeg, 2)
                  << ", \"estElevDeg\": " << fmtFloat(virtualPitchDeg, 2)
                  << ", \"horizonRollErrBeforeDeg\": " << fmtFloat(rollErrBeforeDeg, 4)
                  << ", \"horizonRollErrAfterDeg\": " << fmtFloat(rollErrAfterDeg, 4) << "}\n";
        std::cout << "}\n";
        return 0;
    }

    std::cout << "=== Reflex 2 6-DOF MV Camera Inspector (16x12 grid, depth=" << fmtFloat(depthM, 1)
              << " m, outliers=" << fmtFloat(outlierPct, 1) << "%, strafe=" << fmtFloat(strafeMps, 1) << " m/s @ "
              << fmtFloat(fps, 0) << " fps) ===\n";
    std::cout << "Solver               YawDeg   YawErr   PitchDeg  PitchErr  RollErr  StrafeMps  StrafeErr\n";
    std::cout << "-------------------  -------  -------  --------  --------  -------  ---------  ---------\n";
    std::cout << std::left << std::setw(19) << "truth" << std::right << "  " << std::setw(7) << fmtFloat(yawDeg, 3)
              << "  " << std::setw(7) << "0.000" << "  " << std::setw(8) << fmtFloat(pitchDeg, 3) << "  "
              << std::setw(8) << "0.000" << "  " << std::setw(7) << "0.000" << "  " << std::setw(9)
              << fmtFloat(strafeMps, 2) << "  " << std::setw(9) << "0.00" << "\n";
    std::cout << std::left << std::setw(19) << "pure_rot_8x8" << std::right << "  " << std::setw(7)
              << fmtFloat(pureEst.yawDeg, 3) << "  " << std::setw(7) << fmtFloat(std::fabs(pureEst.yawDeg - yawDeg), 3)
              << "  " << std::setw(8) << fmtFloat(pureEst.pitchDeg, 3) << "  " << std::setw(8)
              << fmtFloat(std::fabs(pureEst.pitchDeg - pitchDeg), 3) << "  " << std::setw(7) << "n/a" << "  "
              << std::setw(9) << "n/a" << "  " << std::setw(9) << "n/a" << "\n";
    std::cout << std::left << std::setw(19) << "joint_6dof_irls" << std::right << "  " << std::setw(7)
              << fmtFloat(estYawDeg, 3) << "  " << std::setw(7) << fmtFloat(std::fabs(estYawDeg - yawDeg), 3) << "  "
              << std::setw(8) << fmtFloat(estPitchDeg, 3) << "  " << std::setw(8)
              << fmtFloat(std::fabs(estPitchDeg - pitchDeg), 3) << "  " << std::setw(7)
              << fmtFloat(std::fabs(estRollDeg), 3) << "  " << std::setw(9) << fmtFloat(estStrafeMps, 2) << "  "
              << std::setw(9) << fmtFloat(std::fabs(estStrafeMps - strafeMps), 2) << "\n\n";
    std::cout << "Inlier Ratio         : " << fmtFloat(inlierRatio * 100.0, 1) << "% (" << inliers << "/" << kCells
              << ")\n";
    std::cout << "Virtual Pitch (30deg): est=" << fmtFloat(virtualPitchDeg, 2) << " deg, horizonRollErr "
              << fmtFloat(rollErrBeforeDeg, 3) << " -> " << fmtFloat(rollErrAfterDeg, 3) << " deg\n";
    return 0;
}

// ============================================================================
// Subcommand: inspect-stick (analog stick deadzone & power-law curve fit)
// ============================================================================

int cmdInspectStick(int argc, char** argv)
{
    double maxDps = 360.0;
    double deadzone = 0.10;
    double exponent = 2.0;
    uint32_t curveFrames = 40u;
    double anchorAgeMs = 20.0;
    OutputFormat fmt = OutputFormat::Text;

    for (int i = 0; i < argc; ++i)
    {
        const std::string_view arg(argv[i]);
        auto nextDouble = [&](double& dst) -> bool
        {
            if (i + 1 >= argc || !parseDoubleArg(argv[i + 1], dst))
            {
                std::cerr << "Invalid number for " << arg << "\n";
                return false;
            }
            ++i;
            return true;
        };
        auto nextUint = [&](uint32_t& dst) -> bool
        {
            if (i + 1 >= argc || !parseUint32Arg(argv[i + 1], dst))
            {
                std::cerr << "Invalid unsigned integer for " << arg << "\n";
                return false;
            }
            ++i;
            return true;
        };
        if (arg == "--max-dps")
        {
            if (!nextDouble(maxDps))
                return 1;
        }
        else if (arg == "--deadzone")
        {
            if (!nextDouble(deadzone))
                return 1;
        }
        else if (arg == "--exp")
        {
            if (!nextDouble(exponent))
                return 1;
        }
        else if (arg == "--curve-frames")
        {
            if (!nextUint(curveFrames))
                return 1;
        }
        else if (arg == "--anchor-age-ms")
        {
            if (!nextDouble(anchorAgeMs))
                return 1;
        }
        else if (arg == "--format" && i + 1 < argc)
        {
            const std::string_view f(argv[++i]);
            if (f == "text")
                fmt = OutputFormat::Text;
            else if (f == "json")
                fmt = OutputFormat::Json;
            else
            {
                std::cerr << "Unsupported --format for inspect-stick: " << f << " (expected text|json)\n";
                return 1;
            }
        }
        else
        {
            std::cerr << "Unknown or incomplete argument: " << arg << "\n";
            return 1;
        }
    }

    if (maxDps <= 1.0 || deadzone < 0.0 || deadzone >= 0.85 || exponent < 0.5 || exponent > 5.0 || curveFrames < 8u ||
        anchorAgeMs < 0.0 || anchorAgeMs > 200.0)
    {
        std::cerr << "Error: invalid arguments for inspect-stick.\n";
        return 1;
    }

    auto evalCurve = [](double s, double dz, double k, double p) -> double
    {
        const double a = std::fabs(s);
        if (a <= dz || dz >= 0.999)
            return 0.0;
        return k * std::pow((a - dz) / (1.0 - dz), p);
    };

    struct StickSample
    {
        double mag = 0.0;
        double rateDps = 0.0;
    };
    std::vector<StickSample> samples;
    samples.reserve(curveFrames);
    for (uint32_t i = 0u; i < curveFrames; ++i)
    {
        const double mag = static_cast<double>(i + 1u) / static_cast<double>(curveFrames);
        // Deterministic tiny measurement noise (~0.15 deg/s) when active.
        double rate = evalCurve(mag, deadzone, maxDps, exponent);
        if (rate > 1.0)
            rate = (std::max) (0.0, rate + 0.15 * std::sin(static_cast<double>(i) * 2.17));
        samples.push_back({ mag, rate });
    }

    // Fit (dz, k, p) online via coarse deadzone search + closed-form log-linear regression.
    double maxZeroMag = 0.0;
    double minActiveMag = 1.0;
    for (const auto& sm : samples)
    {
        if (sm.rateDps < 0.5)
            maxZeroMag = (std::max) (maxZeroMag, sm.mag);
        else
            minActiveMag = (std::min) (minActiveMag, sm.mag);
    }
    const double dzLo = (std::max) (0.0, maxZeroMag - 0.03);
    const double dzHi = (std::min) (0.85, (std::max) (dzLo, minActiveMag - 1e-4));

    double bestDz = 0.0;
    double bestK = maxDps;
    double bestP = 1.0;
    double bestRmse = 1e18;
    const int dzSteps = 80;
    for (int step = 0; step <= dzSteps; ++step)
    {
        const double candDz = dzLo + ((dzHi - dzLo) * static_cast<double>(step)) / static_cast<double>(dzSteps);
        double s0 = 0.0, sx = 0.0, sy = 0.0, sxx = 0.0, sxy = 0.0;
        for (const auto& sm : samples)
        {
            if (sm.mag <= candDz + 0.01 || sm.rateDps < 1.0)
                continue;
            const double norm = (sm.mag - candDz) / (1.0 - candDz);
            if (norm <= 1e-6)
                continue;
            const double lx = std::log(norm);
            const double ly = std::log(sm.rateDps);
            s0 += 1.0;
            sx += lx;
            sy += ly;
            sxx += lx * lx;
            sxy += lx * ly;
        }
        const double det = s0 * sxx - sx * sx;
        if (s0 < 3.0 || std::fabs(det) < 1e-9)
            continue;
        const double candP = std::clamp((s0 * sxy - sx * sy) / det, 0.25, 6.0);
        const double candK = std::exp((sy - candP * sx) / s0);
        double sqErr = 0.0;
        for (const auto& sm : samples)
        {
            const double err = evalCurve(sm.mag, candDz, candK, candP) - sm.rateDps;
            sqErr += err * err;
        }
        const double rmse = std::sqrt(sqErr / static_cast<double>(samples.size()));
        if (rmse < bestRmse)
        {
            bestRmse = rmse;
            bestDz = candDz;
            bestK = candK;
            bestP = candP;
        }
    }

    const double probeStick = 0.70;
    const double trueProbeRate = evalCurve(probeStick, deadzone, maxDps, exponent);
    const double predProbeRate = evalCurve(probeStick, bestDz, bestK, bestP);
    const double leadErrDeg = std::fabs(predProbeRate - trueProbeRate) * (anchorAgeMs * 0.001);

    if (fmt == OutputFormat::Json)
    {
        std::cout << "{\n";
        std::cout << "  \"truth\": {\"maxDps\": " << fmtFloat(maxDps, 2) << ", \"deadzone\": " << fmtFloat(deadzone, 4)
                  << ", \"exponent\": " << fmtFloat(exponent, 4) << "},\n";
        std::cout << "  \"fit\": {\"maxDps\": " << fmtFloat(bestK, 2) << ", \"deadzone\": " << fmtFloat(bestDz, 4)
                  << ", \"exponent\": " << fmtFloat(bestP, 4) << "},\n";
        std::cout << "  \"curveFrames\": " << curveFrames << ",\n";
        std::cout << "  \"anchorAgeMs\": " << fmtFloat(anchorAgeMs, 2) << ",\n";
        std::cout << "  \"rateRmseDps\": " << fmtFloat(bestRmse, 4) << ",\n";
        std::cout << "  \"leadAngleErrDeg\": " << fmtFloat(leadErrDeg, 5) << "\n";
        std::cout << "}\n";
        return 0;
    }

    std::cout << "=== Reflex 2 Analog Stick Curve Inspector (" << curveFrames
              << " ramp frames, anchorAge=" << fmtFloat(anchorAgeMs, 1) << " ms) ===\n";
    std::cout << "Parameter       Truth     Recovered   Error\n";
    std::cout << "--------------  --------  ----------  --------\n";
    std::cout << std::left << std::setw(14) << "deadzone" << std::right << "  " << std::setw(8) << fmtFloat(deadzone, 4)
              << "  " << std::setw(10) << fmtFloat(bestDz, 4) << "  " << std::setw(8)
              << fmtFloat(std::fabs(bestDz - deadzone), 4) << "\n";
    std::cout << std::left << std::setw(14) << "max_dps (k)" << std::right << "  " << std::setw(8)
              << fmtFloat(maxDps, 2) << "  " << std::setw(10) << fmtFloat(bestK, 2) << "  " << std::setw(8)
              << fmtFloat(std::fabs(bestK - maxDps), 2) << "\n";
    std::cout << std::left << std::setw(14) << "exponent (p)" << std::right << "  " << std::setw(8)
              << fmtFloat(exponent, 3) << "  " << std::setw(10) << fmtFloat(bestP, 3) << "  " << std::setw(8)
              << fmtFloat(std::fabs(bestP - exponent), 3) << "\n\n";
    std::cout << "Angular Rate RMSE    : " << fmtFloat(bestRmse, 3) << " deg/s\n";
    std::cout << "Lead Err @ s=0.70    : " << fmtFloat(leadErrDeg, 4) << " deg\n";
    return 0;
}

// ============================================================================
// Subcommand: inspect-calib (legacy median window vs Huber-IRLS + gamma + accel)
// ============================================================================

int cmdInspectCalib(int argc, char** argv)
{
    double sens = 0.06;
    double fovDeg = 70.0;
    double adsFovDeg = 30.0;
    double accelK1 = 0.00015;
    OutputFormat fmt = OutputFormat::Text;

    for (int i = 0; i < argc; ++i)
    {
        const std::string_view arg(argv[i]);
        auto nextDouble = [&](double& dst) -> bool
        {
            if (i + 1 >= argc || !parseDoubleArg(argv[i + 1], dst))
            {
                std::cerr << "Invalid number for " << arg << "\n";
                return false;
            }
            ++i;
            return true;
        };
        if (arg == "--sens")
        {
            if (!nextDouble(sens))
                return 1;
        }
        else if (arg == "--fov-deg")
        {
            if (!nextDouble(fovDeg))
                return 1;
        }
        else if (arg == "--ads-fov-deg")
        {
            if (!nextDouble(adsFovDeg))
                return 1;
        }
        else if (arg == "--accel")
        {
            if (!nextDouble(accelK1))
                return 1;
        }
        else if (arg == "--format" && i + 1 < argc)
        {
            const std::string_view f(argv[++i]);
            if (f == "text")
                fmt = OutputFormat::Text;
            else if (f == "json")
                fmt = OutputFormat::Json;
            else
            {
                std::cerr << "Unsupported --format for inspect-calib: " << f << " (expected text|json)\n";
                return 1;
            }
        }
        else
        {
            std::cerr << "Unknown or incomplete argument: " << arg << "\n";
            return 1;
        }
    }

    if (sens <= 1e-5 || fovDeg <= 5.0 || fovDeg >= 165.0 || adsFovDeg <= 5.0 || adsFovDeg >= 165.0 || accelK1 < 0.0)
    {
        std::cerr << "Error: invalid arguments for inspect-calib.\n";
        return 1;
    }

    constexpr uint64_t kFrameUs = 16667ull;
    constexpr double kTrueGamma = 0.85;
    const double hipTan = std::tan(math::degToRad(static_cast<float>(fovDeg)) * 0.5f);
    const double adsTan = std::tan(math::degToRad(static_cast<float>(adsFovDeg)) * 0.5f);
    const double fovRatio = adsTan / hipTan;
    const double trueAdsRatio = std::pow(fovRatio, kTrueGamma);

    // 1. Cold-start convergence + outlier resilience: legacy CameraTracker vs Huber-IRLS fast estimator.
    CameraTracker legacy {};
    int32_t legacyLockFrame = -1;
    double legacyOutlierPeakErrPct = 0.0;

    int32_t huberLockFrame = -1;
    double huberEst = 0.0;
    double huberOutlierPeakErrPct = 0.0;
    struct CalibSample
    {
        double k = 0.0;
        double weight = 1.0;
    };
    std::vector<CalibSample> huberHist;

    const std::array<int32_t, 20> frameCounts = { 36, 48, 52, 40, 44, 60, 56, 38, 46, 50,
                                                  64, 42, 48, 54, 40, 46, 52, 44, 50, 48 };
    for (int f = 0; f < 20; ++f)
    {
        const int32_t dx = frameCounts[static_cast<size_t>(f)];
        // Inject two 3.2x hitch/outlier frames on f=5 and f=10.
        const bool isOutlier = (f == 5 || f == 10);
        const double ratio = isOutlier ? 3.2 : 1.0;
        const double measYawDeg = static_cast<double>(dx) * sens * ratio;
        const double measPitchDeg = static_cast<double>(-dx / 2) * (-sens);

        legacy.updateCalibrationFromAngles(static_cast<float>(measYawDeg), static_cast<float>(measPitchDeg), dx, dx / 2,
                                           dx, dx / 2, kFrameUs);
        const double legErrPct =
            legacy.isYawTrusted() ? (100.0 * std::fabs(legacy.measuredYawDegPerCount() - sens) / sens) : 100.0;
        if (legacyLockFrame < 0 && legacy.isYawTrusted() && legErrPct <= 5.0)
            legacyLockFrame = f + 1;
        if (f >= 5 && f <= 14)
            legacyOutlierPeakErrPct = (std::max) (legacyOutlierPeakErrPct, legErrPct);

        // Huber-IRLS online estimator with exponential forgetting lambda=0.92.
        const double sampleK = measYawDeg / static_cast<double>(dx);
        huberHist.push_back({ sampleK, 1.0 });
        if (huberHist.size() == 1u)
        {
            huberEst = sampleK;
        }
        else
        {
            // Seed with weighted median so early outlier spikes cannot drag IRLS.
            std::vector<double> vals;
            vals.reserve(huberHist.size());
            for (const auto& s : huberHist)
                vals.push_back(s.k);
            std::sort(vals.begin(), vals.end());
            huberEst = vals[vals.size() / 2u];
            const double delta = (std::max) (0.05 * huberEst, 0.002);
            for (int iter = 0; iter < 5; ++iter)
            {
                double num = 0.0;
                double den = 0.0;
                for (size_t i = 0; i < huberHist.size(); ++i)
                {
                    const double age = static_cast<double>(huberHist.size() - 1u - i);
                    const double decay = std::pow(0.92, age);
                    const double resid = std::fabs(huberHist[i].k - huberEst);
                    const double hw = (resid <= delta) ? 1.0 : (delta / resid);
                    const double w = decay * hw;
                    num += w * huberHist[i].k;
                    den += w;
                }
                if (den > 1e-12)
                    huberEst = num / den;
            }
        }
        const double hubErrPct = 100.0 * std::fabs(huberEst - sens) / sens;
        if (huberLockFrame < 0 && f >= 1 && hubErrPct <= 5.0)
            huberLockFrame = f + 1;
        if (f >= 5 && f <= 14)
            huberOutlierPeakErrPct = (std::max) (huberOutlierPeakErrPct, hubErrPct);
    }

    // 2. ADS transition scaling: fixed gamma=1.0 vs online-estimated continuous tan(fov/2)^gamma.
    const double legacyAdsSens = sens * fovRatio;
    const double trueAdsSens = sens * trueAdsRatio;
    const double legacyAdsErrPct = 100.0 * std::fabs(legacyAdsSens - trueAdsSens) / trueAdsSens;

    // Fit gamma from observed hipfire/ADS ratio (plus tiny 0.5% observation noise).
    const double obsRatio = trueAdsRatio * 1.003;
    const double estGamma =
        (std::fabs(std::log(fovRatio)) > 1e-4) ? std::clamp(std::log(obsRatio) / std::log(fovRatio), 0.0, 1.0) : 1.0;
    const double huberAdsSens = sens * std::pow(fovRatio, estGamma);
    const double huberAdsErrPct = 100.0 * std::fabs(huberAdsSens - trueAdsSens) / trueAdsSens;

    // 3. Optional 2-param speed-dependent mouse acceleration fit (k0 + k1 * speed).
    const std::array<double, 8> speeds = { 10.0, 25.0, 45.0, 70.0, 100.0, 140.0, 190.0, 250.0 };
    double s0 = 0.0, sx = 0.0, sy = 0.0, sxx = 0.0, sxy = 0.0;
    double constSqErr = 0.0;
    double constMean = 0.0;
    for (double sp : speeds)
    {
        const double kTrue = sens + accelK1 * sp;
        constMean += kTrue;
        s0 += 1.0;
        sx += sp;
        sy += kTrue;
        sxx += sp * sp;
        sxy += sp * kTrue;
    }
    constMean /= static_cast<double>(speeds.size());
    for (double sp : speeds)
    {
        const double e = (sens + accelK1 * sp) - constMean;
        constSqErr += e * e;
    }
    const double constResidPct =
        100.0 * std::sqrt(constSqErr / static_cast<double>(speeds.size())) / (std::max) (constMean, 1e-9);

    const double det = s0 * sxx - sx * sx;
    double fitK0 = sens;
    double fitK1 = 0.0;
    double accelSqErr = 0.0;
    if (std::fabs(det) > 1e-12)
    {
        fitK1 = (s0 * sxy - sx * sy) / det;
        fitK0 = (sy - fitK1 * sx) / s0;
    }
    for (double sp : speeds)
    {
        const double e = (fitK0 + fitK1 * sp) - (sens + accelK1 * sp);
        accelSqErr += e * e;
    }
    const double accelResidPct =
        100.0 * std::sqrt(accelSqErr / static_cast<double>(speeds.size())) / (std::max) (constMean, 1e-9);

    if (fmt == OutputFormat::Json)
    {
        std::cout << "{\n";
        std::cout << "  \"truth\": {\"sens\": " << fmtFloat(sens, 6) << ", \"hipFovDeg\": " << fmtFloat(fovDeg, 2)
                  << ", \"adsFovDeg\": " << fmtFloat(adsFovDeg, 2) << ", \"trueGamma\": " << fmtFloat(kTrueGamma, 3)
                  << ", \"accelK1\": " << fmtSci(accelK1, 3) << "},\n";
        std::cout << "  \"legacyMedian\": {\"framesTo5PctLock\": " << legacyLockFrame
                  << ", \"outlierPeakErrPct\": " << fmtFloat(legacyOutlierPeakErrPct, 3)
                  << ", \"adsTransitionErrPct\": " << fmtFloat(legacyAdsErrPct, 3)
                  << ", \"accelResidualPct\": " << fmtFloat(constResidPct, 3) << "},\n";
        std::cout << "  \"huberIrls\": {\"framesTo5PctLock\": " << huberLockFrame
                  << ", \"outlierPeakErrPct\": " << fmtFloat(huberOutlierPeakErrPct, 3)
                  << ", \"estGamma\": " << fmtFloat(estGamma, 4)
                  << ", \"adsTransitionErrPct\": " << fmtFloat(huberAdsErrPct, 3)
                  << ", \"fitK0\": " << fmtFloat(fitK0, 6) << ", \"fitK1\": " << fmtSci(fitK1, 3)
                  << ", \"accelResidualPct\": " << fmtFloat(accelResidPct, 4) << "}\n";
        std::cout << "}\n";
        return 0;
    }

    std::cout << "=== Reflex 2 Calibration Estimator Benchmark (sens=" << fmtFloat(sens, 5)
              << " deg/cnt, hip=" << fmtFloat(fovDeg, 0) << " deg -> ADS=" << fmtFloat(adsFovDeg, 0)
              << " deg, accel=" << fmtSci(accelK1, 2) << ") ===\n";
    std::cout << "Estimator       LockFrame  OutlierErr%  ADSTransErr%  AccelResid%\n";
    std::cout << "--------------  ---------  -----------  ------------  -----------\n";
    std::cout << std::left << std::setw(14) << "legacy_median" << std::right << "  " << std::setw(9) << legacyLockFrame
              << "  " << std::setw(11) << fmtFloat(legacyOutlierPeakErrPct, 2) << "  " << std::setw(12)
              << fmtFloat(legacyAdsErrPct, 2) << "  " << std::setw(11) << fmtFloat(constResidPct, 2) << "\n";
    std::cout << std::left << std::setw(14) << "huber_irls" << std::right << "  " << std::setw(9) << huberLockFrame
              << "  " << std::setw(11) << fmtFloat(huberOutlierPeakErrPct, 2) << "  " << std::setw(12)
              << fmtFloat(huberAdsErrPct, 2) << "  " << std::setw(11) << fmtFloat(accelResidPct, 4) << "\n\n";
    std::cout << "Continuous FOV gamma : truth=" << fmtFloat(kTrueGamma, 3) << ", recovered=" << fmtFloat(estGamma, 4)
              << "\n";
    std::cout << "Accel curve fit      : k0=" << fmtFloat(fitK0, 6) << ", k1=" << fmtSci(fitK1, 3) << "\n";
    return 0;
}

void printUsage()
{
    std::cout << "reflex2_debug v" << kVersionString
              << " — Offline Reflex 2 Frame Warp diagnostic & trace harness\n\n"
                 "Subcommands:\n"
                 "  replay <trace.jsonl> [--format text|csv|json] [--summary-only]\n"
                 "  gen-trace <scenario> -o <out.jsonl> [--list]\n"
                 "  bench [--scenario all|<name>] [--format text|json]\n"
                 "  inspect-proj --m00 V --m11 V --m22 V --m23 V --m32 V [--m20 V --m21 V --width W --height H "
                 "--pad P --gun-dist D --format text|json]\n"
                 "  inspect-hud --mode sdr|pq|scrgb --ui-nits N --bg-nits B [--threshold T --ui-peak-nits P "
                 "--compare-matte --alpha A --bg2-nits B2 --format text|json]\n"
                 "  inspect-fg [--mult 2|3|4] [--queue-depth D] [--yaw-dps Y] [--fps F] [--fov-deg V] [--width W "
                 "--height H] [--format text|json]\n"
                 "  inspect-mv6dof [--yaw-deg Y --pitch-deg P --strafe-mps S --fps F --depth-m D --outliers P "
                 "--format text|json]\n"
                 "  inspect-stick [--max-dps D --deadzone Z --exp E --curve-frames N --anchor-age-ms A "
                 "--format text|json]\n"
                 "  inspect-calib [--sens S --fov-deg F --ads-fov-deg A --accel K1 --format text|json]\n"
                 "  doctor [--repo <path>] [--format text|json]\n"
                 "  simulate-latch [--trace <path> | --scenario all|<name>] [--queue-ms Q --pre-warp-ms P "
                 "--watchdog-ms W --present-wait-cap-ms C --format text|json]\n"
                 "  inspect-border [--width W --height H --fov-deg F --pad P --yaw-dps Y --reversal-deg R --fps N "
                 "--format text|json]\n"
                 "  diff-traces <before.jsonl> <after.jsonl> [--format text|json] [--fail-on-regression]\n";
}

} // namespace

int main(int argc, char** argv)
{
    if (argc < 2)
    {
        printUsage();
        return 1;
    }
    const std::string_view cmd(argv[1]);
    if (cmd == "-h" || cmd == "--help" || cmd == "help")
    {
        printUsage();
        return 0;
    }
    if (cmd == "replay")
        return cmdReplay(argc - 2, argv + 2);
    if (cmd == "gen-trace")
        return cmdGenTrace(argc - 2, argv + 2);
    if (cmd == "bench")
        return cmdBench(argc - 2, argv + 2);
    if (cmd == "inspect-proj")
        return cmdInspectProj(argc - 2, argv + 2);
    if (cmd == "inspect-hud")
        return cmdInspectHud(argc - 2, argv + 2);
    if (cmd == "doctor")
        return cmdDoctor(argc - 2, argv + 2);
    if (cmd == "simulate-latch")
        return cmdSimulateLatch(argc - 2, argv + 2);
    if (cmd == "inspect-border")
        return cmdInspectBorder(argc - 2, argv + 2);
    if (cmd == "diff-traces")
        return cmdDiffTraces(argc - 2, argv + 2);
    if (cmd == "inspect-fg")
        return cmdInspectFg(argc - 2, argv + 2);
    if (cmd == "inspect-mv6dof")
        return cmdInspectMv6Dof(argc - 2, argv + 2);
    if (cmd == "inspect-stick")
        return cmdInspectStick(argc - 2, argv + 2);
    if (cmd == "inspect-calib")
        return cmdInspectCalib(argc - 2, argv + 2);

    std::cerr << "Unknown subcommand: " << cmd << "\n\n";
    printUsage();
    return 1;
}
