#include "reflex2/raw_input.h"

#ifdef _WIN32

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

namespace reflex2
{

namespace
{

constexpr wchar_t kRawInputWindowClass[] = L"OptiScalerReflex2RawInputWnd";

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

struct ThreadContext
{
    MouseDeltaRing* ring = nullptr;
    std::atomic<bool>* stopRequested = nullptr;
    HANDLE readyEvent = nullptr;
    std::atomic<bool> registered { false };
    std::atomic<uint32_t> refs { 2 };
};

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
    auto* ring = reinterpret_cast<MouseDeltaRing*>(GetWindowLongPtrW(hwnd, GWLP_USERDATA));
    if (msg == WM_INPUT && ring)
    {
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
                ring->push(raw.data.mouse.lLastX, raw.data.mouse.lLastY, queryQpcUs());
            }
        }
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
    auto* ctx = static_cast<ThreadContext*>(param);
    MouseDeltaRing* ring = ctx->ring;
    std::atomic<bool>* stopRequested = ctx->stopRequested;
    const HINSTANCE hInst = GetModuleHandleW(nullptr);

    WNDCLASSEXW wc {};
    wc.cbSize = sizeof(wc);
    wc.lpfnWndProc = rawInputWndProc;
    wc.hInstance = hInst;
    wc.lpszClassName = kRawInputWindowClass;
    RegisterClassExW(&wc);

    bool regOk = false;
    HWND hwnd = CreateWindowExW(0, kRawInputWindowClass, L"", 0, 0, 0, 0, 0, HWND_MESSAGE, nullptr, hInst, nullptr);
    if (hwnd)
    {
        SetWindowLongPtrW(hwnd, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(ring));
        RAWINPUTDEVICE rid {};
        rid.usUsagePage = 0x01; // HID_USAGE_PAGE_GENERIC
        rid.usUsage = 0x02;     // HID_USAGE_GENERIC_MOUSE
        rid.dwFlags = RIDEV_INPUTSINK;
        rid.hwndTarget = hwnd;
        regOk = RegisterRawInputDevices(&rid, 1, sizeof(rid)) == TRUE;
    }

    ctx->registered.store(regOk, std::memory_order_release);
    if (ctx->readyEvent)
        SetEvent(ctx->readyEvent);

    if (hwnd && regOk)
    {
        MSG msg {};
        while (!stopRequested->load(std::memory_order_acquire) && GetMessageW(&msg, nullptr, 0, 0) > 0)
        {
            TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }
        RAWINPUTDEVICE removeRid {};
        removeRid.usUsagePage = 0x01;
        removeRid.usUsage = 0x02;
        removeRid.dwFlags = RIDEV_REMOVE;
        RegisterRawInputDevices(&removeRid, 1, sizeof(removeRid));
        DestroyWindow(hwnd);
    }
    else if (hwnd)
    {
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

    stopRequested_.store(false, std::memory_order_release);
    ring_.clear();

    auto* ctx = new ThreadContext {};
    ctx->ring = &ring_;
    ctx->stopRequested = &stopRequested_;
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

    const DWORD waitRes = WaitForSingleObject(ctx->readyEvent, 2000);
    const bool ok = (waitRes == WAIT_OBJECT_0) && ctx->registered.load(std::memory_order_acquire);
    releaseThreadContext(ctx);

    threadHandle_ = hThread;
    threadId_ = tid;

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
    stopRequested_.store(true, std::memory_order_release);
    if (threadId_ != 0)
        PostThreadMessageW(threadId_, WM_QUIT, 0, 0);
    if (threadHandle_)
    {
        WaitForSingleObject(static_cast<HANDLE>(threadHandle_), 2000);
        CloseHandle(static_cast<HANDLE>(threadHandle_));
        threadHandle_ = nullptr;
    }
    threadId_ = 0;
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

void RawMouseInput::stop() { running_.store(false, std::memory_order_release); }

} // namespace reflex2

#endif
