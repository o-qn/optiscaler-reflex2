#include "reflex2/latewarp_ngx.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>

using namespace reflex2;

namespace
{

constexpr uint32_t kNgxSuccess = 0x1u;
constexpr uint32_t kNgxFailNotSupported = 0xBAD00001u;
constexpr uint32_t kNgxFailOutOfMemory = 0xBAD0000Du;

ID3D12Device* kDummyDevice = reinterpret_cast<ID3D12Device*>(uintptr_t { 0x1000u });
ID3D12GraphicsCommandList* kDummyCmdList = reinterpret_cast<ID3D12GraphicsCommandList*>(uintptr_t { 0x2000u });
ID3D12Resource* kDummyColour = reinterpret_cast<ID3D12Resource*>(uintptr_t { 0x3000u });
ID3D12Resource* kDummyDepth = reinterpret_cast<ID3D12Resource*>(uintptr_t { 0x3100u });
ID3D12Resource* kDummyOutput = reinterpret_cast<ID3D12Resource*>(uintptr_t { 0x3200u });
ID3D12Resource* kDummyBackbuffer = reinterpret_cast<ID3D12Resource*>(uintptr_t { 0x3300u });
ID3D12Resource* kDummyUi = reinterpret_cast<ID3D12Resource*>(uintptr_t { 0x3400u });
ID3D12Resource* kDummyMask = reinterpret_cast<ID3D12Resource*>(uintptr_t { 0x3500u });
ID3D12Resource* kDummyMv = reinterpret_cast<ID3D12Resource*>(uintptr_t { 0x3580u });
ID3D12Resource* kDummyMatBuf = reinterpret_cast<ID3D12Resource*>(uintptr_t { 0x3600u });
LatewarpParams* kDummyParams = reinterpret_cast<LatewarpParams*>(uintptr_t { 0x4000u });
LatewarpHandle* kDummyHandle = reinterpret_cast<LatewarpHandle*>(uintptr_t { 0x5000u });

struct TempDirGuard
{
    std::filesystem::path dir;
    explicit TempDirGuard(const char* name) : dir(std::filesystem::temp_directory_path() / name)
    {
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
        std::filesystem::create_directories(dir, ec);
    }
    ~TempDirGuard()
    {
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }
};

struct MockNgx
{
    uint32_t initResult = kNgxSuccess;
    uint32_t allocResult = kNgxSuccess;
    uint32_t createResult = kNgxSuccess;
    uint32_t evalResult = kNgxSuccess;
    bool createReturnsNull = false;

    int initCalls = 0;
    int allocCalls = 0;
    int destroyCalls = 0;
    int createCalls = 0;
    int evalCalls = 0;
    int releaseCalls = 0;
    uint32_t lastFeatureId = 0;
    uint32_t lastCreatedW = 0;
    uint32_t lastCreatedH = 0;
    bool createSawStalePointers = false;

    std::map<std::string, uint32_t> uints;
    std::map<std::string, float> floats;
    std::map<std::string, void*> voidPtrs;
    std::map<std::string, ID3D12Resource*> resources;

    NgxD3D12Callbacks callbacks()
    {
        NgxD3D12Callbacks cb {};
        cb.userContext = this;
        cb.init = [](void* ctx, ID3D12Device*, const wchar_t*, const wchar_t*) -> uint32_t
        {
            auto* m = static_cast<MockNgx*>(ctx);
            ++m->initCalls;
            return m->initResult;
        };
        cb.allocateParams = [](void* ctx, LatewarpParams** outParams) -> uint32_t
        {
            auto* m = static_cast<MockNgx*>(ctx);
            ++m->allocCalls;
            if (m->allocResult == kNgxSuccess)
                *outParams = kDummyParams;
            return m->allocResult;
        };
        cb.destroyParams = [](void* ctx, LatewarpParams*) -> uint32_t
        {
            auto* m = static_cast<MockNgx*>(ctx);
            ++m->destroyCalls;
            return kNgxSuccess;
        };
        cb.createFeature = [](void* ctx, ID3D12GraphicsCommandList*, uint32_t featureId, LatewarpParams*,
                              LatewarpHandle** outHandle) -> uint32_t
        {
            auto* m = static_cast<MockNgx*>(ctx);
            ++m->createCalls;
            m->lastFeatureId = featureId;
            m->lastCreatedW = m->uints["Latewarp.Output.Width"];
            m->lastCreatedH = m->uints["Latewarp.Output.Height"];
            m->createSawStalePointers = false;
            for (const auto& [k, v] : m->resources)
            {
                if (v != nullptr)
                    m->createSawStalePointers = true;
            }
            for (const auto& [k, v] : m->voidPtrs)
            {
                if (v != nullptr)
                    m->createSawStalePointers = true;
            }
            if (m->createResult == kNgxSuccess && !m->createReturnsNull)
                *outHandle = kDummyHandle;
            else
                *outHandle = nullptr;
            return m->createResult;
        };
        cb.evaluateFeature = [](void* ctx, ID3D12GraphicsCommandList*, LatewarpHandle*, LatewarpParams*) -> uint32_t
        {
            auto* m = static_cast<MockNgx*>(ctx);
            ++m->evalCalls;
            return m->evalResult;
        };
        cb.releaseFeature = [](void* ctx, LatewarpHandle*) -> uint32_t
        {
            auto* m = static_cast<MockNgx*>(ctx);
            ++m->releaseCalls;
            return kNgxSuccess;
        };
        cb.setUInt = [](void* ctx, LatewarpParams*, const char* key, uint32_t value)
        { static_cast<MockNgx*>(ctx)->uints[key] = value; };
        cb.setFloat = [](void* ctx, LatewarpParams*, const char* key, float value)
        { static_cast<MockNgx*>(ctx)->floats[key] = value; };
        cb.setVoidPtr = [](void* ctx, LatewarpParams*, const char* key, void* value)
        { static_cast<MockNgx*>(ctx)->voidPtrs[key] = value; };
        cb.setResource = [](void* ctx, LatewarpParams*, const char* key, ID3D12Resource* value)
        { static_cast<MockNgx*>(ctx)->resources[key] = value; };
        return cb;
    }
};

LatewarpInputs makeInputs(uint32_t w, uint32_t h, const float mat[4][16], bool withHud = false,
                          uint32_t dxgiFormat = 28u)
{
    LatewarpInputs in {};
    in.colour = kDummyColour;
    in.depth = kDummyDepth;
    in.output = kDummyOutput;
    if (withHud)
    {
        in.backbuffer = kDummyBackbuffer;
        in.uiColorAlpha = kDummyUi;
    }
    in.noWarpMask = kDummyMask;
    in.width = w;
    in.height = h;
    in.dxgiFormat = dxgiFormat;
    in.depthWidth = w / 2u;
    in.depthHeight = h / 2u;
    in.maskWidth = w / 2u;
    in.maskHeight = h / 2u;
    in.depthInverted = true;
    in.renderedWorldToView = mat[0];
    in.renderedViewToClip = mat[1];
    in.targetWorldToView = mat[2];
    in.targetViewToClip = mat[3];
    in.matrixBuffer = kDummyMatBuf;
    return in;
}

bool testInitValidationAndFileCheck()
{
    // Null device and incomplete callbacks fail cleanly.
    {
        MockNgx mock;
        LatewarpSession s;
        if (s.init(nullptr, mock.callbacks(), L"", L"") || s.isReady())
        {
            std::fprintf(stderr, "init should fail with null device\n");
            return false;
        }
        s.shutdown();

        NgxD3D12Callbacks incomplete = mock.callbacks();
        incomplete.evaluateFeature = nullptr;
        if (s.init(kDummyDevice, incomplete, L"", L"") || s.isReady())
        {
            std::fprintf(stderr, "init should fail with incomplete callbacks\n");
            return false;
        }
    }

    // Missing nvngx_latewarp.dll in featureDir.
    TempDirGuard tmp("reflex2_latewarp_test_init");
    {
        MockNgx mock;
        LatewarpSession s;
        if (s.init(kDummyDevice, mock.callbacks(), tmp.dir.wstring(), L"") ||
            s.status().find("nvngx_latewarp.dll not found") == std::string::npos)
        {
            std::fprintf(stderr, "expected missing nvngx_latewarp.dll error, got '%s'\n", s.status().c_str());
            return false;
        }
    }

    // Present dummy DLL, failing callbacks.init.
    {
        std::ofstream(tmp.dir / "nvngx_latewarp.dll").put('\0');
        MockNgx mock;
        mock.initResult = kNgxFailNotSupported;
        LatewarpSession s;
        if (s.init(kDummyDevice, mock.callbacks(), tmp.dir.wstring(), L"") || s.lastResult() != kNgxFailNotSupported ||
            s.isReady())
        {
            std::fprintf(stderr, "expected init failure code 0x%08X, got 0x%08X\n", kNgxFailNotSupported,
                         s.lastResult());
            return false;
        }
    }

    // Failing allocateParams.
    {
        MockNgx mock;
        mock.allocResult = kNgxFailOutOfMemory;
        LatewarpSession s;
        if (s.init(kDummyDevice, mock.callbacks(), tmp.dir.wstring(), L"") || s.lastResult() != kNgxFailOutOfMemory ||
            s.isReady())
        {
            std::fprintf(stderr, "expected allocateParams failure\n");
            return false;
        }
    }
    return true;
}

bool testEvaluateParametersHudAndResize()
{
    MockNgx mock;
    LatewarpSession s;
    if (!s.init(kDummyDevice, mock.callbacks(), L"", L"") || !s.isReady())
    {
        std::fprintf(stderr, "init failed unexpectedly\n");
        return false;
    }

    float mats[4][16] {};
    for (int m = 0; m < 4; ++m)
        mats[m][0] = static_cast<float>(m + 1);

    const LatewarpInputs hudIn = makeInputs(1920u, 1080u, mats, true);
    if (!s.evaluate(kDummyCmdList, hudIn))
    {
        std::fprintf(stderr, "first evaluate failed: %s\n", s.status().c_str());
        return false;
    }

    if (mock.createCalls != 1 || mock.lastFeatureId != kNgxFeatureLatewarp || mock.lastCreatedW != 1920u ||
        mock.lastCreatedH != 1080u || mock.evalCalls != 1 || !s.hasFeature() || s.outputWidth() != 1920u ||
        s.outputHeight() != 1080u)
    {
        std::fprintf(stderr, "unexpected create/eval state after first evaluate\n");
        return false;
    }

    if (mock.resources["Latewarp.Backbuffer"] != kDummyBackbuffer ||
        mock.resources["Latewarp.HudlessColor"] != kDummyColour ||
        mock.resources["Latewarp.UIColorAlpha"] != kDummyUi || mock.resources["Depth"] != kDummyDepth ||
        mock.resources["MotionVectors"] != nullptr || mock.resources["Latewarp.NoWarpMask"] != kDummyMask ||
        mock.resources["Output"] != kDummyOutput)
    {
        std::fprintf(stderr, "resource bindings mismatch\n");
        return false;
    }

    if (mock.uints["Latewarp.Depth.Subrect.Width"] != 960u || mock.uints["Latewarp.Depth.Subrect.Height"] != 540u ||
        mock.uints["Latewarp.Backbuffer.Subrect.Width"] != 1920u ||
        mock.uints["Latewarp.NoWarpMask.Subrect.Width"] != 960u || mock.uints["Latewarp.DepthInverted"] != 1u ||
        mock.uints["Latewarp.FrameID"] != 1u || mock.voidPtrs["Latewarp.MatrixBuffer"] != kDummyMatBuf)
    {
        std::fprintf(stderr, "subrect/param mismatch on first evaluate\n");
        return false;
    }

    const auto* w2v = static_cast<const float*>(mock.voidPtrs["Latewarp.WorldToViewMatrix"]);
    const auto* v2c = static_cast<const float*>(mock.voidPtrs["Latewarp.ViewToClipMatrix"]);
    const auto* prevW2v = static_cast<const float*>(mock.voidPtrs["Latewarp.PrevRenderedWorldToViewMatrix"]);
    const auto* prevV2c = static_cast<const float*>(mock.voidPtrs["Latewarp.PrevRenderedViewToClipMatrix"]);
    if (!w2v || !v2c || !prevW2v || !prevV2c || std::fabs(w2v[0] - 3.0f) > 1e-6f || std::fabs(v2c[0] - 4.0f) > 1e-6f ||
        std::fabs(prevW2v[0] - 1.0f) > 1e-6f || std::fabs(prevV2c[0] - 2.0f) > 1e-6f)
    {
        std::fprintf(stderr, "matrix pointer payload mismatch\n");
        return false;
    }

    // Second evaluate without HUD pair clears Backbuffer/UIColorAlpha without recreating feature.
    const LatewarpInputs noHudIn = makeInputs(1920u, 1080u, mats, false);
    if (!s.evaluate(kDummyCmdList, noHudIn) || mock.createCalls != 1 || mock.evalCalls != 2 ||
        mock.resources["Latewarp.Backbuffer"] != nullptr || mock.resources["Latewarp.UIColorAlpha"] != nullptr ||
        mock.uints["Latewarp.Backbuffer.Subrect.Width"] != 0u ||
        mock.uints["Latewarp.UIColorAlpha.Subrect.Height"] != 0u || mock.uints["Latewarp.FrameID"] != 2u)
    {
        std::fprintf(stderr, "no-HUD evaluate mismatch\n");
        return false;
    }

    // Resize releases previous handle, clears stale pointers, and recreates at new dimensions.
    const LatewarpInputs resizedIn = makeInputs(2560u, 1440u, mats, false);
    if (!s.evaluate(kDummyCmdList, resizedIn) || mock.releaseCalls != 1 || mock.createCalls != 2 ||
        mock.createSawStalePointers || mock.lastCreatedW != 2560u || mock.lastCreatedH != 1440u ||
        s.outputWidth() != 2560u || s.outputHeight() != 1440u || s.outputFormat() != 28u)
    {
        std::fprintf(stderr, "resize recreate mismatch\n");
        return false;
    }

    // Format change (e.g. SDR RGBA8 -> HDR RGBA16F) at identical dimensions recreates and clears stale pointers.
    const LatewarpInputs hdrIn = makeInputs(2560u, 1440u, mats, false, 10u);
    if (!s.evaluate(kDummyCmdList, hdrIn) || mock.releaseCalls != 2 || mock.createCalls != 3 ||
        mock.createSawStalePointers || s.outputFormat() != 10u)
    {
        std::fprintf(stderr, "format-change recreate mismatch\n");
        return false;
    }

    // Missing required input fails without disabling session.
    LatewarpInputs badIn = resizedIn;
    badIn.depth = nullptr;
    if (s.evaluate(kDummyCmdList, badIn) || !s.isReady())
    {
        std::fprintf(stderr, "missing depth should fail safely while keeping isReady()==true\n");
        return false;
    }
    return true;
}

bool testTransientCreateFailureRecoveryAndBackoff()
{
    MockNgx mock;
    LatewarpSession s;
    if (!s.init(kDummyDevice, mock.callbacks(), L"", L""))
        return false;

    float mats[4][16] {};
    if (!s.evaluate(kDummyCmdList, makeInputs(1920u, 1080u, mats)))
        return false;

    // Transient failure during resize must NOT permanently disable LatewarpSession.
    mock.createResult = kNgxFailOutOfMemory;
    if (s.evaluate(kDummyCmdList, makeInputs(2048u, 1208u, mats)) || !s.isReady() || s.hasFeature())
    {
        std::fprintf(stderr, "transient resize failure should keep isReady()==true and clear feature\n");
        return false;
    }
    const int callsAfterFail = mock.createCalls;

    // Next frame at same failing resolution is skipped by 1-frame backoff.
    if (s.evaluate(kDummyCmdList, makeInputs(2048u, 1208u, mats)) || mock.createCalls != callsAfterFail)
    {
        std::fprintf(stderr, "expected 1-frame backoff skip at same failing dimensions\n");
        return false;
    }

    // Following frame retries and succeeds once mock recovers.
    mock.createResult = kNgxSuccess;
    if (!s.evaluate(kDummyCmdList, makeInputs(2048u, 1208u, mats)) || mock.createCalls != callsAfterFail + 1 ||
        !s.hasFeature() || s.outputWidth() != 2048u || s.outputHeight() != 1208u)
    {
        std::fprintf(stderr, "expected retry to recover after backoff\n");
        return false;
    }

    // Dimension change bypasses backoff immediately.
    mock.createResult = kNgxFailOutOfMemory;
    if (s.evaluate(kDummyCmdList, makeInputs(3840u, 2160u, mats)))
        return false;
    const int callsBeforeResize = mock.createCalls;
    mock.createResult = kNgxSuccess;
    if (!s.evaluate(kDummyCmdList, makeInputs(1920u, 1080u, mats)) || mock.createCalls != callsBeforeResize + 1)
    {
        std::fprintf(stderr, "dimension change should retry immediately without waiting for backoff\n");
        return false;
    }

    // createFeature returning success with null handle fails cleanly while keeping isReady()==true.
    mock.createReturnsNull = true;
    if (s.evaluate(kDummyCmdList, makeInputs(2560u, 1440u, mats)) || !s.isReady() || s.hasFeature() ||
        s.status().find("null handle") == std::string::npos)
    {
        std::fprintf(stderr, "null handle on success should fail cleanly with descriptive status\n");
        return false;
    }

    // Format change at same failing dimensions bypasses backoff immediately.
    mock.createReturnsNull = false;
    mock.createResult = kNgxFailOutOfMemory;
    if (s.evaluate(kDummyCmdList, makeInputs(1920u, 1080u, mats, false, 28u)))
        return false;
    const int callsBeforeFmtChange = mock.createCalls;
    mock.createResult = kNgxSuccess;
    if (!s.evaluate(kDummyCmdList, makeInputs(1920u, 1080u, mats, false, 24u)) ||
        mock.createCalls != callsBeforeFmtChange + 1 || s.outputFormat() != 24u)
    {
        std::fprintf(stderr, "format change should retry immediately without waiting for backoff\n");
        return false;
    }
    return true;
}

bool testEvaluateFailureRecovery()
{
    MockNgx mock;
    LatewarpSession s;
    if (!s.init(kDummyDevice, mock.callbacks(), L"", L""))
        return false;

    float mats[4][16] {};
    if (!s.evaluate(kDummyCmdList, makeInputs(1920u, 1080u, mats, false, 28u)))
        return false;

    // Permanent evaluate errors must NOT trigger the 3-failure recreate loop.
    mock.evalResult = kNgxFailNotSupported;
    for (int i = 0; i < 4; ++i)
    {
        if (s.evaluate(kDummyCmdList, makeInputs(1920u, 1080u, mats, false, 28u)))
            return false;
    }
    if (!s.hasFeature() || mock.releaseCalls != 0 || mock.createCalls != 1)
    {
        std::fprintf(stderr, "permanent evaluate failure should not release/recreate feature\n");
        return false;
    }

    // 3 consecutive non-permanent evaluate failures release the feature and enter 1-frame backoff.
    mock.evalResult = kNgxFailOutOfMemory;
    if (s.evaluate(kDummyCmdList, makeInputs(1920u, 1080u, mats, false, 28u)) || !s.hasFeature())
        return false;
    if (s.evaluate(kDummyCmdList, makeInputs(1920u, 1080u, mats, false, 28u)) || !s.hasFeature())
        return false;
    if (s.evaluate(kDummyCmdList, makeInputs(1920u, 1080u, mats, false, 28u)) || s.hasFeature() ||
        mock.releaseCalls != 1 || !s.isReady())
    {
        std::fprintf(stderr, "expected 3 consecutive eval failures to release feature and stay ready\n");
        return false;
    }

    const int createBeforeBackoff = mock.createCalls;
    // Frame 4 is skipped due to 1-frame backoff.
    if (s.evaluate(kDummyCmdList, makeInputs(1920u, 1080u, mats, false, 28u)) ||
        mock.createCalls != createBeforeBackoff)
    {
        std::fprintf(stderr, "expected 1-frame backoff skip after eval-triggered release\n");
        return false;
    }

    // Frame 5 recreates and clears stale pointers, then fails eval again (1/3 of second cycle).
    if (s.evaluate(kDummyCmdList, makeInputs(1920u, 1080u, mats, false, 28u)) ||
        mock.createCalls != createBeforeBackoff + 1 || mock.createSawStalePointers || !s.hasFeature())
    {
        std::fprintf(stderr, "expected recreate after 1-frame backoff with cleared pointers\n");
        return false;
    }

    // Second cycle fails 2 more times -> releases with escalated 2-frame backoff.
    if (s.evaluate(kDummyCmdList, makeInputs(1920u, 1080u, mats, false, 28u)) || !s.hasFeature())
        return false;
    if (s.evaluate(kDummyCmdList, makeInputs(1920u, 1080u, mats, false, 28u)) || s.hasFeature() ||
        mock.releaseCalls != 2)
    {
        std::fprintf(stderr, "expected second eval failure cycle to release feature\n");
        return false;
    }

    const int createBeforeBackoff2 = mock.createCalls;
    if (s.evaluate(kDummyCmdList, makeInputs(1920u, 1080u, mats, false, 28u)) ||
        s.evaluate(kDummyCmdList, makeInputs(1920u, 1080u, mats, false, 28u)) ||
        mock.createCalls != createBeforeBackoff2)
    {
        std::fprintf(stderr, "expected 2-frame backoff after second eval-triggered release\n");
        return false;
    }

    // Recovery resets failure counters so subsequent eval works cleanly.
    mock.evalResult = kNgxSuccess;
    if (!s.evaluate(kDummyCmdList, makeInputs(1920u, 1080u, mats, false, 28u)) ||
        mock.createCalls != createBeforeBackoff2 + 1 || !s.hasFeature())
    {
        std::fprintf(stderr, "expected evaluate recovery after 2-frame backoff\n");
        return false;
    }

    // After recovery, 2 isolated failures followed by 1 success must NOT release the feature.
    mock.evalResult = kNgxFailOutOfMemory;
    if (s.evaluate(kDummyCmdList, makeInputs(1920u, 1080u, mats, false, 28u)) ||
        s.evaluate(kDummyCmdList, makeInputs(1920u, 1080u, mats, false, 28u)))
        return false;
    mock.evalResult = kNgxSuccess;
    if (!s.evaluate(kDummyCmdList, makeInputs(1920u, 1080u, mats, false, 28u)) || mock.releaseCalls != 2)
    {
        std::fprintf(stderr, "expected counter reset on successful eval\n");
        return false;
    }
    return true;
}

bool testPermanentCapabilityFailureAndShutdown()
{
    MockNgx mock;
    LatewarpSession s;
    if (!s.init(kDummyDevice, mock.callbacks(), L"", L""))
        return false;

    float mats[4][16] {};
    mock.createResult = kNgxFailNotSupported;
    if (s.evaluate(kDummyCmdList, makeInputs(1920u, 1080u, mats)) || s.isReady())
    {
        std::fprintf(stderr, "permanent capability failure on first create should disable session\n");
        return false;
    }
    const int callsAfterPerm = mock.createCalls;
    if (s.evaluate(kDummyCmdList, makeInputs(1920u, 1080u, mats)) || mock.createCalls != callsAfterPerm)
    {
        std::fprintf(stderr, "disabled session must not keep calling createFeature\n");
        return false;
    }

    s.shutdown();
    if (mock.destroyCalls != 1 || s.isReady() || s.hasFeature())
    {
        std::fprintf(stderr, "shutdown did not clean up session state\n");
        return false;
    }

    // Re-init after shutdown succeeds cleanly.
    mock.createResult = kNgxSuccess;
    if (!s.init(kDummyDevice, mock.callbacks(), L"", L"") ||
        !s.evaluate(kDummyCmdList, makeInputs(1920u, 1080u, mats)) || !s.hasFeature())
    {
        std::fprintf(stderr, "re-init after shutdown failed\n");
        return false;
    }
    s.shutdown();
    if (mock.releaseCalls != 1 || mock.destroyCalls != 2)
    {
        std::fprintf(stderr, "expected shutdown to release feature and destroy params\n");
        return false;
    }
    return true;
}

bool testIsRenderedFrameInitRetryAndSplashFormatRecovery()
{
    // 1. init() retries cleanly after transient failure without requiring shutdown().
    {
        MockNgx mock;
        mock.allocResult = kNgxFailOutOfMemory;
        LatewarpSession s;
        if (s.init(kDummyDevice, mock.callbacks(), L"", L"") || s.isReady())
        {
            std::fprintf(stderr, "expected first init to fail on OOM\n");
            return false;
        }
        mock.allocResult = kNgxSuccess;
        if (!s.init(kDummyDevice, mock.callbacks(), L"", L"") || !s.isReady())
        {
            std::fprintf(stderr, "expected second init to succeed after transient failure\n");
            return false;
        }
    }

    // 2. Latewarp.IsRenderedFrame reflects LatewarpInputs::isRenderedFrame (1u real, 0u generated).
    {
        MockNgx mock;
        LatewarpSession s;
        if (!s.init(kDummyDevice, mock.callbacks(), L"", L""))
            return false;

        float mats[4][16] {};
        LatewarpInputs realIn = makeInputs(1920u, 1080u, mats, false, 28u);
        realIn.isRenderedFrame = true;
        if (!s.evaluate(kDummyCmdList, realIn) || mock.uints["Latewarp.IsRenderedFrame"] != 1u)
        {
            std::fprintf(stderr, "expected Latewarp.IsRenderedFrame==1u for rendered frame\n");
            return false;
        }
        if (s.willRecreateFor(1920u, 1080u, 28u) || !s.willRecreateFor(2560u, 1440u, 28u) ||
            !s.willRecreateFor(1920u, 1080u, 24u))
        {
            std::fprintf(stderr, "willRecreateFor mismatch\n");
            return false;
        }

        LatewarpInputs genIn = makeInputs(1920u, 1080u, mats, false, 28u);
        genIn.isRenderedFrame = false;
        if (!s.evaluate(kDummyCmdList, genIn) || mock.uints["Latewarp.IsRenderedFrame"] != 0u)
        {
            std::fprintf(stderr, "expected Latewarp.IsRenderedFrame==0u for generated FG frame\n");
            return false;
        }
    }

    // 3. Splash-screen permanent capability failure on unsupported format (e.g. BGRA8=87) stays disabled
    //    for format 87, then automatically recovers when the game switches to a supported format (e.g. HDR10=24).
    {
        MockNgx mock;
        LatewarpSession s;
        if (!s.init(kDummyDevice, mock.callbacks(), L"", L""))
            return false;

        float mats[4][16] {};
        mock.createResult = kNgxFailNotSupported;
        if (s.evaluate(kDummyCmdList, makeInputs(1920u, 1080u, mats, false, 87u)) || s.isReady())
        {
            std::fprintf(stderr, "expected splash-format permanent error to disable for format 87\n");
            return false;
        }
        const int callsAfterSplash = mock.createCalls;
        // Repeated calls with same failing format 87 do not retry.
        if (s.evaluate(kDummyCmdList, makeInputs(1920u, 1080u, mats, false, 87u)) ||
            mock.createCalls != callsAfterSplash)
        {
            std::fprintf(stderr, "expected no retry on same permanently failed format 87\n");
            return false;
        }

        // Switching to format 24 recovers and creates feature cleanly.
        mock.createResult = kNgxSuccess;
        if (!s.evaluate(kDummyCmdList, makeInputs(1920u, 1080u, mats, false, 24u)) || !s.isReady() || !s.hasFeature() ||
            s.outputFormat() != 24u || mock.createCalls != callsAfterSplash + 1)
        {
            std::fprintf(stderr, "expected automatic recovery when swapchain switches away from splash format\n");
            return false;
        }
    }
    return true;
}

bool testMotionVectorsPremulUiEvalFlagsAndExplicitFrameId()
{
    MockNgx mock;
    LatewarpSession s;
    if (!s.init(kDummyDevice, mock.callbacks(), L"", L""))
        return false;

    float mats[4][16] {};

    // Fresh session that has never bound MVs must NOT write MV.Scale.X/Y.
    LatewarpInputs initialNullIn = makeInputs(1920u, 1080u, mats, false, 28u);
    initialNullIn.motionVectors = nullptr;
    if (!s.evaluate(kDummyCmdList, initialNullIn) || !mock.floats.empty())
    {
        std::fprintf(stderr, "fresh null-MV session unexpectedly wrote MV.Scale floats\n");
        return false;
    }

    LatewarpInputs in = makeInputs(1920u, 1080u, mats, false, 28u);
    in.motionVectors = kDummyMv;
    in.mvWidth = 1280u;
    in.mvHeight = 720u;
    in.mvScaleX = -1.5f;
    in.mvScaleY = 2.25f;
    in.backbuffer = nullptr;
    in.uiColorAlpha = kDummyUi;
    in.usePremultiplyUiAlpha = true;
    in.evalFlags = 0x5u;
    in.explicitFrameId = 4242u;

    if (!s.evaluate(kDummyCmdList, in))
    {
        std::fprintf(stderr, "MV/premul evaluate failed: %s\n", s.status().c_str());
        return false;
    }

    if (mock.resources["MotionVectors"] != kDummyMv || mock.uints["Latewarp.MotionVectors.Subrect.Width"] != 1280u ||
        mock.uints["Latewarp.MotionVectors.Subrect.Height"] != 720u ||
        std::fabs(mock.floats["MV.Scale.X"] - (-1.5f)) > 1e-6f ||
        std::fabs(mock.floats["MV.Scale.Y"] - 2.25f) > 1e-6f || mock.resources["Latewarp.Backbuffer"] != nullptr ||
        mock.resources["Latewarp.UIColorAlpha"] != kDummyUi ||
        mock.uints["Latewarp.UIColorAlpha.Subrect.Width"] != 1920u ||
        mock.uints["Latewarp.UIColorAlpha.Subrect.Height"] != 1080u ||
        mock.uints["Latewarp.UsePremultiplyUIAlpha"] != 1u || mock.uints["Latewarp.EvalFlags"] != 5u ||
        mock.uints["Latewarp.FrameID"] != 4242u)
    {
        std::fprintf(stderr, "MV / standalone premul UI / evalFlags / explicitFrameId mismatch\n");
        return false;
    }

    // Transitioning mv != nullptr -> mv == nullptr must reset MV.Scale.X/Y to 0.0f once
    // so stale values never persist on params_.
    mock.floats.clear();
    LatewarpInputs legacyIn = makeInputs(1920u, 1080u, mats, false, 28u);
    legacyIn.backbuffer = nullptr;
    legacyIn.uiColorAlpha = kDummyUi;
    legacyIn.usePremultiplyUiAlpha = false;
    if (!s.evaluate(kDummyCmdList, legacyIn) || mock.resources["MotionVectors"] != nullptr ||
        mock.uints["Latewarp.MotionVectors.Subrect.Width"] != 0u || mock.floats.size() != 2u ||
        mock.floats["MV.Scale.X"] != 0.0f || mock.floats["MV.Scale.Y"] != 0.0f ||
        mock.resources["Latewarp.UIColorAlpha"] != nullptr || mock.uints["Latewarp.UIColorAlpha.Subrect.Width"] != 0u ||
        mock.uints["Latewarp.UsePremultiplyUIAlpha"] != 0u || mock.uints["Latewarp.EvalFlags"] != 0u ||
        mock.uints["Latewarp.FrameID"] != 2u)
    {
        std::fprintf(stderr, "MV.Scale reset transition / legacy non-premul behavior mismatch\n");
        return false;
    }

    // Second consecutive null-MV frame must not emit redundant MV.Scale writes.
    mock.floats.clear();
    if (!s.evaluate(kDummyCmdList, legacyIn) || !mock.floats.empty())
    {
        std::fprintf(stderr, "second null-MV frame unexpectedly rewrote MV.Scale floats\n");
        return false;
    }

    // Bind MVs again, then releaseFeature() must reset mvScaleWritten_ so a subsequent null-MV
    // evaluation emits no MV.Scale writes.
    mock.floats.clear();
    if (!s.evaluate(kDummyCmdList, in) || mock.floats.size() != 2u)
        return false;
    s.releaseFeature();
    mock.floats.clear();
    if (!s.evaluate(kDummyCmdList, legacyIn) || !mock.floats.empty())
    {
        std::fprintf(stderr, "releaseFeature() failed to reset mvScaleWritten_\n");
        return false;
    }

    // Optional setFloat callback omitted stays compatible (isComplete()==true).
    NgxD3D12Callbacks noFloatCb = mock.callbacks();
    noFloatCb.setFloat = nullptr;
    if (!noFloatCb.isComplete())
    {
        std::fprintf(stderr, "setFloat must remain optional in NgxD3D12Callbacks::isComplete()\n");
        return false;
    }
    s.shutdown();
    if (!s.init(kDummyDevice, noFloatCb, L"", L"") || !s.evaluate(kDummyCmdList, in))
    {
        std::fprintf(stderr, "evaluate without optional setFloat failed\n");
        return false;
    }
    return true;
}

bool testMatrixBufferRingSafety()
{
    MockNgx mock;
    LatewarpSession s;
    if (!s.init(kDummyDevice, mock.callbacks(), L"", L""))
        return false;

    const float* w2vPtrs[LatewarpSession::kMatrixRingSlots] {};
    const float* v2cPtrs[LatewarpSession::kMatrixRingSlots] {};
    const float* prevW2vPtrs[LatewarpSession::kMatrixRingSlots] {};
    const float* prevV2cPtrs[LatewarpSession::kMatrixRingSlots] {};

    // Explicit slotIndex 0..3: all four in-flight frames keep distinct, uncorrupted CPU matrix pointers.
    for (uint32_t slot = 0; slot < LatewarpSession::kMatrixRingSlots; ++slot)
    {
        float mats[4][16] {};
        for (int m = 0; m < 4; ++m)
            mats[m][0] = static_cast<float>(slot * 10u + static_cast<uint32_t>(m) + 1u);
        LatewarpInputs in = makeInputs(1920u, 1080u, mats, false, 28u);
        in.slotIndex = slot;
        if (!s.evaluate(kDummyCmdList, in))
            return false;
        w2vPtrs[slot] = static_cast<const float*>(mock.voidPtrs["Latewarp.WorldToViewMatrix"]);
        v2cPtrs[slot] = static_cast<const float*>(mock.voidPtrs["Latewarp.ViewToClipMatrix"]);
        prevW2vPtrs[slot] = static_cast<const float*>(mock.voidPtrs["Latewarp.PrevRenderedWorldToViewMatrix"]);
        prevV2cPtrs[slot] = static_cast<const float*>(mock.voidPtrs["Latewarp.PrevRenderedViewToClipMatrix"]);
    }

    for (uint32_t slot = 0; slot < LatewarpSession::kMatrixRingSlots; ++slot)
    {
        if (!w2vPtrs[slot] || !v2cPtrs[slot] || !prevW2vPtrs[slot] || !prevV2cPtrs[slot])
            return false;
        if (std::fabs(w2vPtrs[slot][0] - static_cast<float>(slot * 10u + 3u)) > 1e-6f ||
            std::fabs(v2cPtrs[slot][0] - static_cast<float>(slot * 10u + 4u)) > 1e-6f ||
            std::fabs(prevW2vPtrs[slot][0] - static_cast<float>(slot * 10u + 1u)) > 1e-6f ||
            std::fabs(prevV2cPtrs[slot][0] - static_cast<float>(slot * 10u + 2u)) > 1e-6f)
        {
            std::fprintf(stderr, "explicit slotIndex %u matrix payload overwritten by later frame\n", slot);
            return false;
        }
        for (uint32_t other = slot + 1; other < LatewarpSession::kMatrixRingSlots; ++other)
        {
            if (w2vPtrs[slot] == w2vPtrs[other])
            {
                std::fprintf(stderr, "explicit slotIndex %u and %u aliased same matrix pointer\n", slot, other);
                return false;
            }
        }
    }

    // Slot wraps cleanly after kMatrixRingSlots frames.
    float wrapMats[4][16] {};
    for (int m = 0; m < 4; ++m)
        wrapMats[m][0] = static_cast<float>(100 + m);
    LatewarpInputs wrapIn = makeInputs(1920u, 1080u, wrapMats, false, 28u);
    wrapIn.slotIndex = LatewarpSession::kMatrixRingSlots;
    if (!s.evaluate(kDummyCmdList, wrapIn) ||
        mock.voidPtrs["Latewarp.WorldToViewMatrix"] != static_cast<const void*>(w2vPtrs[0]) ||
        std::fabs(w2vPtrs[0][0] - 102.0f) > 1e-6f || std::fabs(w2vPtrs[1][0] - 13.0f) > 1e-6f)
    {
        std::fprintf(stderr, "matrix ring wrap check failed\n");
        return false;
    }

    // Auto-rotation (default slotIndex == UINT32_MAX) keeps 4 consecutive frames on distinct pointers.
    const float* autoPtrs[LatewarpSession::kMatrixRingSlots] {};
    for (uint32_t i = 0; i < LatewarpSession::kMatrixRingSlots; ++i)
    {
        float mats[4][16] {};
        mats[2][0] = static_cast<float>(200u + i);
        if (!s.evaluate(kDummyCmdList, makeInputs(1920u, 1080u, mats, false, 28u)))
            return false;
        autoPtrs[i] = static_cast<const float*>(mock.voidPtrs["Latewarp.WorldToViewMatrix"]);
    }
    for (uint32_t i = 0; i < LatewarpSession::kMatrixRingSlots; ++i)
    {
        if (!autoPtrs[i] || std::fabs(autoPtrs[i][0] - static_cast<float>(200u + i)) > 1e-6f)
            return false;
        for (uint32_t j = i + 1; j < LatewarpSession::kMatrixRingSlots; ++j)
        {
            if (autoPtrs[i] == autoPtrs[j])
                return false;
        }
    }
    return true;
}

} // namespace

int main()
{
    if (!testInitValidationAndFileCheck())
        return 1;
    if (!testEvaluateParametersHudAndResize())
        return 1;
    if (!testTransientCreateFailureRecoveryAndBackoff())
        return 1;
    if (!testEvaluateFailureRecovery())
        return 1;
    if (!testPermanentCapabilityFailureAndShutdown())
        return 1;
    if (!testIsRenderedFrameInitRetryAndSplashFormatRecovery())
        return 1;
    if (!testMotionVectorsPremulUiEvalFlagsAndExplicitFrameId())
        return 1;
    if (!testMatrixBufferRingSafety())
        return 1;
    std::printf("test_latewarp_ngx: all tests passed\n");
    return 0;
}
