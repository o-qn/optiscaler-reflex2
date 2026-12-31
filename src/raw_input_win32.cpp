#include "reflex2/raw_input.h"

#ifdef _WIN32

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

#include <vector>

namespace reflex2
{

namespace
{

constexpr wchar_t kRawInputWindowClass[] = L"OptiScalerReflex2RawInputWnd";
constexpr USHORT kUsagePageGeneric = 0x01;
constexpr USHORT kUsageGenericMouse = 0x02;

uint64_t queryQpcUs()
{
    static LARGE_INTEGER freq = []()
    {
        LARGE_INTEGER f {};
        QueryPerformanceFrequency(&f);
        return f;
    }();
    LARGE_INTEGER now {};
    QueryPerformanceCounter(&now);
    return RawMouseInput::ticksToUs(now.QuadPart, freq.QuadPart);
}

bool findRegisteredMouseDevice(RAWINPUTDEVICE& outRid)
{
    outRid = {};
    UINT count = 0;
    for (int attempt = 0; attempt < 3; ++attempt)
    {
        if (GetRegisteredRawInputDevices(nullptr, &count, sizeof(RAWINPUTDEVICE)) == static_cast<UINT>(-1))
            return false;
        if (count == 0)
            return false;

        std::vector<RAWINPUTDEVICE> devices(count);
        const UINT got = GetRegisteredRawInputDevices(devices.data(), &count, sizeof(RAWINPUTDEVICE));
        if (got == static_cast<UINT>(-1))
        {
            if (GetLastError() == ERROR_INSUFFICIENT_BUFFER)
                continue;
            return false;
        }
        for (UINT i = 0; i < got; ++i)
        {
            if (devices[i].usUsagePage == kUsagePageGeneric && devices[i].usUsage == kUsageGenericMouse)
            {
                outRid = devices[i];
                return true;
            }
        }
        return false;
    }
    return false;
}

void restoreOrRemoveMouseDevice(HWND hwnd, bool hadPrevRid, const RAWINPUTDEVICE& prevRid)
{
    RAWINPUTDEVICE currentRid {};
    if (!findRegisteredMouseDevice(currentRid) || currentRid.hwndTarget != hwnd)
        return;

    if (hadPrevRid && (prevRid.dwFlags & RIDEV_REMOVE) == 0 &&
        (prevRid.hwndTarget == nullptr || IsWindow(prevRid.hwndTarget)))
    {
        if (RegisterRawInputDevices(&prevRid, 1, sizeof(prevRid)) == TRUE)
            return;
    }

    RAWINPUTDEVICE removeRid {};
    removeRid.usUsagePage = kUsagePageGeneric;
    removeRid.usUsage = kUsageGenericMouse;
    removeRid.dwFlags = RIDEV_REMOVE;
    removeRid.hwndTarget = nullptr;
    RegisterRawInputDevices(&removeRid, 1, sizeof(removeRid));
}

struct ThreadContext
{
    std::shared_ptr<MouseDeltaRing> ring;
    std::shared_ptr<std::atomic<bool>> liveMouseActive;
    RawMouseInput::LiveMouseCallback liveMouseCallback = nullptr;
    void* liveMouseUserContext = nullptr;
    std::atomic<bool> stopRequested { false };
    HANDLE readyEvent = nullptr;
    std::atomic<bool> registered { false };
    std::atomic<uint32_t> refs { 2 };
    // Auto-detected USB mouse polling interval tracking (raw-input thread only).
    uint64_t lastEventUs = 0;
    uint64_t intervalSamples[8] {};
    size_t intervalCount = 0;
    size_t intervalNext = 0;
    uint64_t pollingIntervalUs = 1000ull;
    struct PendingDelta
    {
        int32_t dx;
        int32_t dy;
    };
    std::vector<uint8_t> rawBuf;
    std::vector<PendingDelta> pendingBatch;
    std::vector<uint64_t> pendingTimestamps;
};

void updatePollingInterval(ThreadContext* ctx, uint64_t nowUs)
{
    if (!ctx || nowUs == 0ull)
        return;
    if (ctx->lastEventUs > 0ull && nowUs > ctx->lastEventUs)
    {
        const uint64_t dt = nowUs - ctx->lastEventUs;
        if (dt >= 80ull && dt <= 10000ull)
        {
            ctx->intervalSamples[ctx->intervalNext] = dt;
            ctx->intervalNext = (ctx->intervalNext + 1u) % 8u;
            if (ctx->intervalCount < 8u)
                ++ctx->intervalCount;
            if (ctx->intervalCount >= 4u)
            {
                uint64_t sorted[8] {};
                for (size_t i = 0; i < ctx->intervalCount; ++i)
                    sorted[i] = ctx->intervalSamples[i];
                for (size_t i = 1; i < ctx->intervalCount; ++i)
                {
                    const uint64_t key = sorted[i];
                    size_t j = i;
                    while (j > 0 && sorted[j - 1] > key)
                    {
                        sorted[j] = sorted[j - 1];
                        --j;
                    }
                    sorted[j] = key;
                }
                ctx->pollingIntervalUs = MouseDeltaRing::snapPollingIntervalUs(sorted[ctx->intervalCount / 2u]);
            }
        }
    }
    ctx->lastEventUs = nowUs;
}

void pushMouseDelta(ThreadContext* ctx, int32_t dx, int32_t dy, uint64_t tsUs)
{
    if (!ctx || !ctx->ring || (dx == 0 && dy == 0))
        return;
    ctx->ring->push(dx, dy, tsUs);
    if (ctx->liveMouseActive)
        ctx->liveMouseActive->store(true, std::memory_order_release);
    if (ctx->liveMouseCallback)
        ctx->liveMouseCallback(ctx->liveMouseUserContext);
}

void drainRawInputBatch(ThreadContext* ctx, bool hasInitial, int32_t initDx, int32_t initDy, uint64_t nowUs)
{
    if (!ctx)
        return;

    ctx->pendingBatch.clear();
    if (hasInitial && (initDx != 0 || initDy != 0))
        ctx->pendingBatch.push_back(ThreadContext::PendingDelta { initDx, initDy });

    for (int pass = 0; pass < 8; ++pass)
    {
        UINT cbSize = 0;
        if (GetRawInputBuffer(nullptr, &cbSize, sizeof(RAWINPUTHEADER)) != 0 || cbSize == 0)
            break;
        const UINT allocSize = (std::max) (cbSize * 8u, static_cast<UINT>(sizeof(RAWINPUT) * 16u));
        if (ctx->rawBuf.size() < allocSize)
            ctx->rawBuf.resize(allocSize);
        UINT bufBytes = static_cast<UINT>(ctx->rawBuf.size());
        const UINT count =
            GetRawInputBuffer(reinterpret_cast<PRAWINPUT>(ctx->rawBuf.data()), &bufBytes, sizeof(RAWINPUTHEADER));
        if (count == 0 || count == static_cast<UINT>(-1))
            break;

        const uintptr_t bufStart = reinterpret_cast<uintptr_t>(ctx->rawBuf.data());
        const uintptr_t bufEnd = bufStart + bufBytes;
        uintptr_t curAddr = bufStart;
        for (UINT i = 0; i < count; ++i)
        {
            if (bufEnd <= curAddr || (bufEnd - curAddr) < sizeof(RAWINPUTHEADER))
                break;
            PRAWINPUT cur = reinterpret_cast<PRAWINPUT>(curAddr);
            const uintptr_t step = static_cast<uintptr_t>(cur->header.dwSize);
            if (step < sizeof(RAWINPUTHEADER) || step > (bufEnd - curAddr))
                break;
            if (cur->header.dwType == RIM_TYPEMOUSE && step >= sizeof(RAWINPUTHEADER) + sizeof(RAWMOUSE) &&
                (cur->data.mouse.usFlags & MOUSE_MOVE_ABSOLUTE) == 0 &&
                (cur->data.mouse.lLastX != 0 || cur->data.mouse.lLastY != 0))
            {
                ctx->pendingBatch.push_back(
                    ThreadContext::PendingDelta { cur->data.mouse.lLastX, cur->data.mouse.lLastY });
            }
            constexpr uintptr_t kAlign = sizeof(void*);
            const uintptr_t nextAddr = (curAddr + step + (kAlign - 1u)) & ~(kAlign - 1u);
            if (nextAddr <= curAddr || nextAddr >= bufEnd)
                break;
            curAddr = nextAddr;
        }
    }

    const size_t totalCount = ctx->pendingBatch.size();
    if (totalCount == 0u)
        return;

    if (ctx->pendingTimestamps.size() < totalCount)
        ctx->pendingTimestamps.resize(totalCount);
    MouseDeltaRing::interpolateBurstTimestamps(nowUs, totalCount, ctx->pollingIntervalUs,
                                               ctx->pendingTimestamps.data());
    for (size_t i = 0; i < totalCount; ++i)
        pushMouseDelta(ctx, ctx->pendingBatch[i].dx, ctx->pendingBatch[i].dy, ctx->pendingTimestamps[i]);
}

void releaseThreadContext(ThreadContext* ctx)
{
    if (ctx && ctx->refs.fetch_sub(1, std::memory_order_acq_rel) == 1u)
    {
        if (ctx->readyEvent)
            CloseHandle(ctx->readyEvent);
        delete ctx;
    }
}

LRESULT CALLBACK rawInputWndProc(HWND hwnd, UINT msg, WPARAM wParam, LPARAM lParam)
{
    auto* ctx = reinterpret_cast<ThreadContext*>(GetWindowLongPtrW(hwnd, GWLP_USERDATA));
    if (msg == WM_INPUT && ctx && ctx->ring && !ctx->stopRequested.load(std::memory_order_acquire))
    {
        const uint64_t nowUs = queryQpcUs();
        updatePollingInterval(ctx, nowUs);

        // Read the triggering message packet (oldest in queue) and combine it with any queued
        // GetRawInputBuffer packets into one oldest->newest batch before interpolating timestamps.
        bool hasInitial = false;
        int32_t initDx = 0;
        int32_t initDy = 0;
        RAWINPUT raw {};
        UINT size = sizeof(raw);
        const UINT bytesRead =
            GetRawInputData(reinterpret_cast<HRAWINPUT>(lParam), RID_INPUT, &raw, &size, sizeof(RAWINPUTHEADER));
        if (bytesRead != static_cast<UINT>(-1) && bytesRead >= sizeof(RAWINPUTHEADER) + sizeof(RAWMOUSE) &&
            raw.header.dwType == RIM_TYPEMOUSE)
        {
            if ((raw.data.mouse.usFlags & MOUSE_MOVE_ABSOLUTE) == 0 &&
                (raw.data.mouse.lLastX != 0 || raw.data.mouse.lLastY != 0))
            {
                hasInitial = true;
                initDx = raw.data.mouse.lLastX;
                initDy = raw.data.mouse.lLastY;
            }
        }
        drainRawInputBatch(ctx, hasInitial, initDx, initDy, nowUs);
        return 0;
    }
    if (msg == WM_CLOSE)
    {
        DestroyWindow(hwnd);
        return 0;
    }
    return DefWindowProcW(hwnd, msg, wParam, lParam);
}

DWORD WINAPI rawInputThreadProc(LPVOID param)
{
    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
    auto* ctx = static_cast<ThreadContext*>(param);
    const HINSTANCE hInst = GetModuleHandleW(nullptr);

    WNDCLASSEXW wc {};
    wc.cbSize = sizeof(wc);
    wc.lpfnWndProc = rawInputWndProc;
    wc.hInstance = hInst;
    wc.lpszClassName = kRawInputWindowClass;
    RegisterClassExW(&wc);

    bool regOk = false;
    bool hadPrevRid = false;
    RAWINPUTDEVICE prevRid {};
    HWND hwnd = CreateWindowExW(0, kRawInputWindowClass, L"", 0, 0, 0, 0, 0, HWND_MESSAGE, nullptr, hInst, nullptr);
    if (hwnd && !ctx->stopRequested.load(std::memory_order_acquire))
    {
        SetWindowLongPtrW(hwnd, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(ctx));
        hadPrevRid = findRegisteredMouseDevice(prevRid);
        if (hadPrevRid && prevRid.hwndTarget == hwnd)
            hadPrevRid = false;

        // Win32 Raw Input allows only one target HWND per (UsagePage, Usage) per process.
        // Never hijack a game window's existing mouse registration; only register RIDEV_INPUTSINK
        // when no other live window currently owns raw mouse input.
        const bool ownedByOtherWindow = hadPrevRid && (prevRid.dwFlags & RIDEV_REMOVE) == 0 &&
                                        prevRid.hwndTarget != nullptr && IsWindow(prevRid.hwndTarget);
        if (!ownedByOtherWindow)
        {
            RAWINPUTDEVICE rid {};
            rid.usUsagePage = kUsagePageGeneric;
            rid.usUsage = kUsageGenericMouse;
            rid.dwFlags = RIDEV_INPUTSINK;
            rid.hwndTarget = hwnd;
            regOk = RegisterRawInputDevices(&rid, 1, sizeof(rid)) == TRUE;
        }
    }

    ctx->registered.store(regOk, std::memory_order_release);
    if (ctx->readyEvent)
        SetEvent(ctx->readyEvent);

    if (hwnd && regOk)
    {
        MSG msg {};
        while (!ctx->stopRequested.load(std::memory_order_acquire) && GetMessageW(&msg, nullptr, 0, 0) > 0)
        {
            TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }
        restoreOrRemoveMouseDevice(hwnd, hadPrevRid, prevRid);
        SetWindowLongPtrW(hwnd, GWLP_USERDATA, 0);
        DestroyWindow(hwnd);
    }
    else if (hwnd)
    {
        SetWindowLongPtrW(hwnd, GWLP_USERDATA, 0);
        DestroyWindow(hwnd);
    }

    releaseThreadContext(ctx);
    return 0;
}

} // namespace

RawMouseInput::~RawMouseInput() { stop(); }

uint64_t RawMouseInput::nowUs() { return queryQpcUs(); }

bool RawMouseInput::start()
{
    if (running_.load(std::memory_order_acquire))
        return true;

    ring_->clear();
    liveMouseActive_->store(false, std::memory_order_release);

    auto* ctx = new ThreadContext {};
    ctx->ring = ring_;
    ctx->liveMouseActive = liveMouseActive_;
    ctx->liveMouseCallback = liveMouseCallback_;
    ctx->liveMouseUserContext = liveMouseUserContext_;
    ctx->readyEvent = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    if (!ctx->readyEvent)
    {
        delete ctx;
        return false;
    }

    DWORD tid = 0;
    HANDLE hThread = CreateThread(nullptr, 0, rawInputThreadProc, ctx, 0, &tid);
    if (!hThread)
    {
        CloseHandle(ctx->readyEvent);
        delete ctx;
        return false;
    }

    threadHandle_ = hThread;
    threadId_ = tid;
    threadCtx_ = ctx;

    const DWORD waitRes = WaitForSingleObject(ctx->readyEvent, 2000);
    const bool ok = (waitRes == WAIT_OBJECT_0) && ctx->registered.load(std::memory_order_acquire);
    if (!ok)
    {
        stop();
        return false;
    }

    running_.store(true, std::memory_order_release);
    return true;
}

void RawMouseInput::stop()
{
    auto* ctx = static_cast<ThreadContext*>(threadCtx_);
    threadCtx_ = nullptr;
    if (ctx)
        ctx->stopRequested.store(true, std::memory_order_release);
    if (threadId_ != 0)
        PostThreadMessageW(threadId_, WM_QUIT, 0, 0);
    if (threadHandle_)
    {
        WaitForSingleObject(static_cast<HANDLE>(threadHandle_), 2000);
        CloseHandle(static_cast<HANDLE>(threadHandle_));
        threadHandle_ = nullptr;
    }
    if (ctx)
        releaseThreadContext(ctx);
    threadId_ = 0;
    liveMouseActive_->store(false, std::memory_order_release);
    running_.store(false, std::memory_order_release);
}

} // namespace reflex2

#else

#include <chrono>

namespace reflex2
{

RawMouseInput::~RawMouseInput() { stop(); }

uint64_t RawMouseInput::nowUs()
{
    using namespace std::chrono;
    return static_cast<uint64_t>(duration_cast<microseconds>(steady_clock::now().time_since_epoch()).count());
}

bool RawMouseInput::start() { return false; }

void RawMouseInput::stop()
{
    liveMouseActive_->store(false, std::memory_order_release);
    running_.store(false, std::memory_order_release);
}

} // namespace reflex2

#endif
