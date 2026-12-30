#include "reflex2/math.h"
#include "reflex2/trace_log.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <sys/wait.h>
#endif

using namespace reflex2;

namespace
{

namespace fs = std::filesystem;

struct TempDirGuard
{
    fs::path dir;
    TempDirGuard()
    {
        std::error_code ec;
        const fs::path base = fs::temp_directory_path(ec);
        for (int attempt = 0; attempt < 64; ++attempt)
        {
            const fs::path cand = base / ("reflex2_test_debug_" + std::to_string(attempt) + "_" +
                                          std::to_string(reinterpret_cast<uintptr_t>(this) & 0xFFFFu));
            if (fs::create_directories(cand, ec) && !ec)
            {
                dir = cand;
                return;
            }
        }
        dir = base / "reflex2_test_debug_fallback";
        fs::create_directories(dir, ec);
    }
    ~TempDirGuard()
    {
        std::error_code ec;
        if (!dir.empty())
            fs::remove_all(dir, ec);
    }
};

std::string readFileString(const fs::path& p)
{
    std::ifstream ifs(p, std::ios::binary);
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

#ifdef _WIN32
std::string quoteWindowsArg(const std::string& arg)
{
    if (!arg.empty() && arg.find_first_of(" \t\n\v\"") == std::string::npos)
        return arg;

    std::string out;
    out.reserve(arg.size() + 2u);
    out.push_back('"');
    size_t backslashes = 0u;
    for (char c : arg)
    {
        if (c == '\\')
        {
            ++backslashes;
        }
        else if (c == '"')
        {
            out.append(backslashes * 2u + 1u, '\\');
            out.push_back('"');
            backslashes = 0u;
        }
        else
        {
            out.append(backslashes, '\\');
            out.push_back(c);
            backslashes = 0u;
        }
    }
    out.append(backslashes * 2u, '\\');
    out.push_back('"');
    return out;
}

int runCli(const std::string& exePath, const std::vector<std::string>& args, const fs::path& outFile,
           const fs::path& errFile)
{
    SECURITY_ATTRIBUTES sa {};
    sa.nLength = sizeof(sa);
    sa.lpSecurityDescriptor = nullptr;
    sa.bInheritHandle = TRUE;

    const std::string outPathStr = outFile.string();
    const std::string errPathStr = errFile.string();
    HANDLE hOut = CreateFileA(outPathStr.c_str(), GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE, &sa, CREATE_ALWAYS,
                              FILE_ATTRIBUTE_NORMAL, nullptr);
    if (hOut == INVALID_HANDLE_VALUE)
    {
        std::fprintf(stderr, "CreateFileA(stdout) failed for '%s': %lu\n", outPathStr.c_str(),
                     static_cast<unsigned long>(GetLastError()));
        return -1;
    }

    HANDLE hErr = CreateFileA(errPathStr.c_str(), GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE, &sa, CREATE_ALWAYS,
                              FILE_ATTRIBUTE_NORMAL, nullptr);
    if (hErr == INVALID_HANDLE_VALUE)
    {
        std::fprintf(stderr, "CreateFileA(stderr) failed for '%s': %lu\n", errPathStr.c_str(),
                     static_cast<unsigned long>(GetLastError()));
        CloseHandle(hOut);
        return -1;
    }

    HANDLE hIn = CreateFileA("NUL", GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, &sa, OPEN_EXISTING,
                             FILE_ATTRIBUTE_NORMAL, nullptr);

    std::string cmdLine = quoteWindowsArg(exePath);
    for (const auto& arg : args)
    {
        cmdLine.push_back(' ');
        cmdLine.append(quoteWindowsArg(arg));
    }
    std::vector<char> mutableCmd(cmdLine.begin(), cmdLine.end());
    mutableCmd.push_back('\0');

    STARTUPINFOA si {};
    si.cb = sizeof(si);
    si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdInput = (hIn != INVALID_HANDLE_VALUE) ? hIn : GetStdHandle(STD_INPUT_HANDLE);
    si.hStdOutput = hOut;
    si.hStdError = hErr;

    PROCESS_INFORMATION pi {};
    const BOOL created =
        CreateProcessA(exePath.c_str(), mutableCmd.data(), nullptr, nullptr, TRUE, 0, nullptr, nullptr, &si, &pi);
    const DWORD createErr = created ? 0ul : GetLastError();

    if (hIn != INVALID_HANDLE_VALUE)
        CloseHandle(hIn);
    CloseHandle(hOut);
    CloseHandle(hErr);

    if (!created)
    {
        std::fprintf(stderr, "CreateProcessA failed for '%s': %lu\n", exePath.c_str(),
                     static_cast<unsigned long>(createErr));
        return -1;
    }

    const DWORD waitRes = WaitForSingleObject(pi.hProcess, INFINITE);
    DWORD exitCode = 1ul;
    const BOOL gotExit = (waitRes == WAIT_OBJECT_0) ? GetExitCodeProcess(pi.hProcess, &exitCode) : FALSE;
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);

    if (!gotExit)
        return -1;
    return static_cast<int>(exitCode);
}
#else
std::string quotePosixArg(const std::string& arg)
{
    std::string out;
    out.reserve(arg.size() + 2u);
    out.push_back('\'');
    for (char c : arg)
    {
        if (c == '\'')
            out.append("'\\''");
        else
            out.push_back(c);
    }
    out.push_back('\'');
    return out;
}

int runCli(const std::string& exePath, const std::vector<std::string>& args, const fs::path& outFile,
           const fs::path& errFile)
{
    std::string cmd = quotePosixArg(exePath);
    for (const auto& arg : args)
    {
        cmd.push_back(' ');
        cmd.append(quotePosixArg(arg));
    }
    cmd.append(" > ");
    cmd.append(quotePosixArg(outFile.string()));
    cmd.append(" 2> ");
    cmd.append(quotePosixArg(errFile.string()));
    const int rc = std::system(cmd.c_str());
    if (rc == -1)
        return -1;
    return WIFEXITED(rc) ? WEXITSTATUS(rc) : -1;
}
#endif

bool nearFloat(float a, float b, float tol = 1e-4f) { return std::fabs(a - b) <= tol; }

bool testTraceEventRoundtripAllTypes()
{
    std::vector<TraceEvent> events;

    // 1. Config
    {
        TraceEvent ev {};
        ev.type = TraceEventType::Config;
        ev.timestampUs = 1000ull;
        ev.config.scenario = "unit-roundtrip";
        ev.config.config.enabled = true;
        ev.config.config.latencyReduction = 0.85f;
        ev.config.config.inputDelayMs = 2.5f;
        ev.config.config.maxAngleDeg = 18.0f;
        ev.config.config.maxMouseWindowMs = 22.0f;
        ev.config.config.autoSensitivity = true;
        ev.config.config.sensitivityYawDegPerCount = 0.045f;
        ev.config.config.sensitivityPitchDegPerCount = 0.055f;
        ev.config.config.invertY = true;
        ev.config.config.mirrorEdgePadPx = 32u;
        ev.config.config.drawAhead = 0.6f;
        ev.config.config.drawAheadVertical = true;
        ev.config.config.fgTimingMode = FgTimingMode::Spaced;
        ev.config.config.cameraSource = CameraSourceMode::Streamline;
        ev.config.config.depthInvertedOverride = DepthInversionOverride::ForceInverted;
        events.push_back(ev);
    }

    // 2. RawMouse
    {
        TraceEvent ev {};
        ev.type = TraceEventType::RawMouse;
        ev.timestampUs = 2000ull;
        ev.rawMouse = { -17, 23 };
        events.push_back(ev);
    }

    // 3. SimStart
    {
        TraceEvent ev {};
        ev.type = TraceEventType::SimStart;
        ev.timestampUs = 3000ull;
        ev.simMarker = { 42u, -17, 23, 17u, 23u, true };
        events.push_back(ev);
    }

    // 4. SimEnd
    {
        TraceEvent ev {};
        ev.type = TraceEventType::SimEnd;
        ev.timestampUs = 6000ull;
        ev.simMarker = { 42u, -10, 30, 24u, 30u, true };
        events.push_back(ev);
    }

    // 5. Camera (including right-handed projection and explicit worldToView)
    {
        TraceEvent ev {};
        ev.type = TraceEventType::Camera;
        ev.timestampUs = 7000ull;
        CameraConstants c {};
        c.frameId = 42u;
        c.timestampUs = 7000ull;
        c.pos = { 1.5f, 2.25f, -3.75f };
        c.right = { 1.0f, 0.0f, 0.0f };
        c.up = { 0.0f, 1.0f, 0.0f };
        c.fwd = { 0.0f, 0.0f, 1.0f };
        c.nearPlane = 0.05f;
        c.farPlane = 5000.0f;
        c.fovYRad = 1.22173f;
        c.aspectRatio = 16.0f / 9.0f;
        c.depthInverted = true;
        c.viewToClip = math::buildPerspectiveProjection(c.fovYRad, c.aspectRatio, c.nearPlane, c.farPlane, true);
        c.viewToClip.m[8] = 0.00125f;  // TAA jitter X
        c.viewToClip.m[9] = -0.00075f; // TAA jitter Y
        c.worldToView = math::buildWorldToView(c.pos, c.right, c.up, c.fwd, false);
        c.valid = true;
        ev.camera.cam = c;
        ev.camera.hasViewToClip = true;
        ev.camera.hasWorldToView = true;
        ev.camera.truthYawDegPerCount = 0.06f;
        ev.camera.truthPitchDegPerCount = -0.06f;
        events.push_back(ev);
    }

    // 6. PresentStart
    {
        TraceEvent ev {};
        ev.type = TraceEventType::PresentStart;
        ev.timestampUs = 14000ull;
        ev.presentStart = { 42u, true };
        events.push_back(ev);
    }

    // 7. Present
    {
        TraceEvent ev {};
        ev.type = TraceEventType::Present;
        ev.timestampUs = 15000ull;
        ev.present = { 42u, 2560u, 1440u, true, true };
        events.push_back(ev);
    }

    // 8. MvProbe
    {
        TraceEvent ev {};
        ev.type = TraceEventType::MvProbe;
        ev.timestampUs = 15500ull;
        ev.mvProbe.frameId = 42u;
        ev.mvProbe.mvWidth = 1920u;
        ev.mvProbe.mvHeight = 1080u;
        ev.mvProbe.fovYRad = 1.04719755f;
        ev.mvProbe.aspect = 16.0f / 9.0f;
        ev.mvProbe.depthInverted = true;
        ev.mvProbe.hasDepth = true;
        for (size_t i = 0; i < 64u; ++i)
        {
            ev.mvProbe.samples[i] = { static_cast<float>(i) * 0.25f, -static_cast<float>(i) * 0.1f, 0.01f, 1.0f };
        }
        events.push_back(ev);
    }

    for (size_t i = 0; i < events.size(); ++i)
    {
        const std::string line = serializeTraceEvent(events[i]);
        TraceEvent parsed {};
        std::string err;
        if (!parseTraceEvent(line, parsed, &err))
        {
            std::fprintf(stderr, "roundtrip parse failed for event %zu: %s\nline: %s\n", i, err.c_str(), line.c_str());
            return false;
        }
        if (parsed.type != events[i].type || parsed.timestampUs != events[i].timestampUs)
        {
            std::fprintf(stderr, "type/ts mismatch on event %zu\n", i);
            return false;
        }
        if (parsed.type == TraceEventType::Config)
        {
            if (parsed.config.scenario != "unit-roundtrip" ||
                !nearFloat(parsed.config.config.latencyReduction, 0.85f) ||
                parsed.config.config.mirrorEdgePadPx != 32u || !parsed.config.config.invertY ||
                parsed.config.config.fgTimingMode != FgTimingMode::Spaced)
            {
                std::fprintf(stderr, "config field mismatch\n");
                return false;
            }
        }
        else if (parsed.type == TraceEventType::RawMouse)
        {
            if (parsed.rawMouse.dx != -17 || parsed.rawMouse.dy != 23)
            {
                std::fprintf(stderr, "rawMouse mismatch\n");
                return false;
            }
        }
        else if (parsed.type == TraceEventType::Camera)
        {
            if (parsed.camera.cam.frameId != 42u || !nearFloat(parsed.camera.cam.pos.z, -3.75f) ||
                !nearFloat(parsed.camera.cam.viewToClip.m[8], 0.00125f, 1e-5f) ||
                !nearFloat(parsed.camera.cam.viewToClip.m[9], -0.00075f, 1e-5f) ||
                !nearFloat(parsed.camera.truthPitchDegPerCount, -0.06f))
            {
                std::fprintf(stderr, "camera roundtrip mismatch\n");
                return false;
            }
        }
        else if (parsed.type == TraceEventType::MvProbe)
        {
            if (parsed.mvProbe.frameId != 42u || !nearFloat(parsed.mvProbe.samples[63].mvPxX, 63.0f * 0.25f) ||
                !nearFloat(parsed.mvProbe.samples[10].mvPxY, -1.0f))
            {
                std::fprintf(stderr, "mvProbe roundtrip mismatch\n");
                return false;
            }
        }
    }
    return true;
}

bool testMalformedInputResilience()
{
    const std::vector<std::string> badLines = {
        "",
        "   ",
        "not json at all",
        "[]",
        "123",
        "{}",
        "{\"t\":123}",
        "{\"t\":\"unknown_event\",\"ts\":1}",
        "{\"t\":\"raw_mouse\",\"ts\":-5,\"dx\":1}",
        "{\"t\":\"raw_mouse\",\"ts\":1,\"dx\":\"abc\"}",
        "{\"t\":\"raw_mouse\",\"ts\":1,\"dx\":1} trailing",
        "{\"t\":\"raw_mouse\",\"ts\":1,\"dx\":01}",
        "{\"t\":\"raw_mouse\",\"ts\":1,\"dx\":1e99999}",
        "{\"t\":\"camera\",\"ts\":1,\"pos\":[1,2]}",
        "{\"t\":\"camera\",\"ts\":1,\"v2c\":[1,2,3]}",
        "{\"t\":\"mv_probe\",\"ts\":1,\"s\":[[0,0,0,0]]}",
        "{\"t\":\"config\",\"scenario\":\"unterminated",
        "{\"t\":\"config\",\"x\":[[[[[[[[[[[[[[[[[[[[1]]]]]]]]]]]]]]]]]]]]}",
    };

    for (const auto& line : badLines)
    {
        TraceEvent ev {};
        std::string err;
        if (parseTraceEvent(line, ev, &err))
        {
            std::fprintf(stderr, "malformed line unexpectedly parsed: %s\n", line.c_str());
            return false;
        }
        if (err.empty())
        {
            std::fprintf(stderr, "malformed line produced empty error message: %s\n", line.c_str());
            return false;
        }
    }

    // Forward-compatibility: unknown extra fields must be ignored cleanly.
    {
        TraceEvent ev {};
        std::string err;
        const std::string line =
            "{\"t\":\"raw_mouse\",\"ts\":999,\"dx\":5,\"dy\":-3,\"futureField\":{\"nested\":[1,2]}}";
        if (!parseTraceEvent(line, ev, &err) || ev.rawMouse.dx != 5 || ev.rawMouse.dy != -3)
        {
            std::fprintf(stderr, "forward-compatible line failed: %s\n", err.c_str());
            return false;
        }
    }

    // Partial/corrupted file resilience: readTraceFile skips malformed lines & comments.
    TempDirGuard tmp;
    const fs::path mixedPath = tmp.dir / "mixed.jsonl";
    {
        std::ofstream ofs(mixedPath, std::ios::binary);
        ofs << "# comment line\n\n";
        ofs << "{\"t\":\"raw_mouse\",\"ts\":100,\"dx\":4,\"dy\":-2}\n";
        ofs << "{\"t\":\"raw_mouse\",\"ts\":200,\"dx\":TRUNCATED\n";
        ofs << "{\"t\":\"present\",\"ts\":300,\"fid\":1,\"w\":1920,\"h\":1080}\n";
    }
    std::vector<TraceEvent> loaded;
    size_t skipped = 0;
    if (!readTraceFile(mixedPath.string(), loaded, &skipped))
    {
        std::fprintf(stderr, "readTraceFile failed on mixed file\n");
        return false;
    }
    if (loaded.size() != 2u || skipped != 1u)
    {
        std::fprintf(stderr, "expected 2 valid + 1 skipped, got %zu valid + %zu skipped\n", loaded.size(), skipped);
        return false;
    }
    return true;
}

bool testTraceRecorderDisabledAndEnabled()
{
    TempDirGuard tmp;
    TraceRecorder rec;
    if (rec.isEnabled() || rec.eventCount() != 0u)
    {
        std::fprintf(stderr, "fresh TraceRecorder should be disabled\n");
        return false;
    }

    // Disabled fast path must do nothing.
    rec.recordRawMouse(1000ull, 10, -5);
    rec.recordSimStart(2000ull, 1u);
    rec.recordPresent(3000ull, 1u, 1920u, 1080u);
    if (rec.eventCount() != 0u)
    {
        std::fprintf(stderr, "disabled TraceRecorder incremented eventCount\n");
        return false;
    }

    // Open with maxEvents cap = 2.
    const fs::path tracePath = tmp.dir / "rec.jsonl";
    if (!rec.open(tracePath.string(), 2u) || !rec.isEnabled())
    {
        std::fprintf(stderr, "TraceRecorder::open failed\n");
        return false;
    }
    rec.recordRawMouse(1000ull, 10, -5);
    rec.recordPresent(2000ull, 1u, 1920u, 1080u);
    rec.recordRawMouse(3000ull, 99, 99); // exceeds cap -> ignored and auto-disables
    rec.close();

    if (rec.isEnabled() || rec.eventCount() != 2u)
    {
        std::fprintf(stderr, "TraceRecorder maxEvents cap failed (count=%llu)\n",
                     static_cast<unsigned long long>(rec.eventCount()));
        return false;
    }

    std::vector<TraceEvent> readBack;
    if (!readTraceFile(tracePath.string(), readBack) || readBack.size() != 2u || readBack[0].rawMouse.dx != 10 ||
        readBack[1].present.frameId != 1u)
    {
        std::fprintf(stderr, "TraceRecorder file readback mismatch\n");
        return false;
    }
    return true;
}

bool testCliEndToEnd(const std::string& exePath, const std::string& repoDir)
{
    TempDirGuard tmp;
    const fs::path outPath = tmp.dir / "stdout.txt";
    const fs::path errPath = tmp.dir / "stderr.txt";

    // 1. gen-trace + replay (text, csv, json, summary-only) across key scenarios.
    const std::vector<std::string> scenarios = { "cold-start", "invert-y", "fg-2x", "rh-projection" };
    for (const auto& sc : scenarios)
    {
        const fs::path tracePath = tmp.dir / (sc + ".jsonl");
        if (runCli(exePath, { "gen-trace", sc, "-o", tracePath.string() }, outPath, errPath) != 0)
        {
            std::fprintf(stderr, "gen-trace %s failed: %s\n", sc.c_str(), readFileString(errPath).c_str());
            return false;
        }
        if (!fs::exists(tracePath) || fs::file_size(tracePath) < 100u)
        {
            std::fprintf(stderr, "gen-trace %s produced empty trace\n", sc.c_str());
            return false;
        }

        // Replay JSON summary.
        if (runCli(exePath, { "replay", tracePath.string(), "--format", "json", "--summary-only" }, outPath, errPath) !=
            0)
        {
            std::fprintf(stderr, "replay json %s failed: %s\n", sc.c_str(), readFileString(errPath).c_str());
            return false;
        }
        const std::string jsonOut = readFileString(outPath);
        trace_detail::JsonParser jp(jsonOut);
        trace_detail::JsonValue root {};
        std::string jErr;
        if (!jp.parse(root, jErr))
        {
            std::fprintf(stderr, "replay JSON invalid for %s: %s\n%s\n", sc.c_str(), jErr.c_str(), jsonOut.c_str());
            return false;
        }
        const auto* summary = root.find("summary");
        if (!summary)
        {
            std::fprintf(stderr, "replay JSON missing summary for %s\n", sc.c_str());
            return false;
        }
        uint64_t warped = 0;
        if (!summary->find("warpedFrames") || !summary->find("warpedFrames")->asUint64(warped) || warped < 20u)
        {
            std::fprintf(stderr, "scenario %s warped too few frames: %llu\n", sc.c_str(),
                         static_cast<unsigned long long>(warped));
            return false;
        }
        if (sc == "invert-y")
        {
            bool invY = false;
            if (!summary->find("detectedInvertY") || !summary->find("detectedInvertY")->asBool(invY) || !invY)
            {
                std::fprintf(stderr, "invert-y scenario failed to detect inverted Y\n");
                return false;
            }
        }
        if (sc == "fg-2x")
        {
            uint64_t fgMult = 0;
            if (!summary->find("fgMultiplier") || !summary->find("fgMultiplier")->asUint64(fgMult) || fgMult != 2u)
            {
                std::fprintf(stderr, "fg-2x scenario failed to detect 2x FG (got %llu)\n",
                             static_cast<unsigned long long>(fgMult));
                return false;
            }
        }
    }

    // Paths containing spaces must work cleanly on both Windows and POSIX.
    {
        std::error_code ec;
        const fs::path spacedDir = tmp.dir / "path with spaces";
        fs::create_directories(spacedDir, ec);
        const fs::path spacedTrace = spacedDir / "cold start.jsonl";
        const fs::path spacedOut = spacedDir / "out file.txt";
        const fs::path spacedErr = spacedDir / "err file.txt";
        if (runCli(exePath, { "gen-trace", "cold-start", "-o", spacedTrace.string() }, spacedOut, spacedErr) != 0)
        {
            std::fprintf(stderr, "gen-trace with spaces failed: %s\n", readFileString(spacedErr).c_str());
            return false;
        }
        if (runCli(exePath, { "replay", spacedTrace.string(), "--format", "json", "--summary-only" }, spacedOut,
                   spacedErr) != 0)
        {
            std::fprintf(stderr, "replay with spaces failed: %s\n", readFileString(spacedErr).c_str());
            return false;
        }
    }

    // Replay CSV and text modes on cold-start.
    const fs::path coldPath = tmp.dir / "cold-start.jsonl";
    if (runCli(exePath, { "replay", coldPath.string(), "--format", "csv" }, outPath, errPath) != 0)
    {
        std::fprintf(stderr, "replay csv failed\n");
        return false;
    }
    if (readFileString(outPath).find("present_idx,frame_id,timestamp_us") == std::string::npos)
    {
        std::fprintf(stderr, "replay csv missing header\n");
        return false;
    }
    if (runCli(exePath, { "replay", coldPath.string(), "--format", "text", "--summary-only" }, outPath, errPath) != 0)
    {
        std::fprintf(stderr, "replay text failed\n");
        return false;
    }
    if (readFileString(outPath).find("Reflex 2 Replay Summary") == std::string::npos)
    {
        std::fprintf(stderr, "replay text missing summary header\n");
        return false;
    }

    // 2. bench (--scenario all --format json and text).
    if (runCli(exePath, { "bench", "--scenario", "all", "--format", "json" }, outPath, errPath) != 0)
    {
        std::fprintf(stderr, "bench --format json failed: %s\n", readFileString(errPath).c_str());
        return false;
    }
    {
        const std::string benchJson = readFileString(outPath);
        trace_detail::JsonParser jp(benchJson);
        trace_detail::JsonValue root {};
        std::string jErr;
        if (!jp.parse(root, jErr))
        {
            std::fprintf(stderr, "bench JSON parse failed: %s\n", jErr.c_str());
            return false;
        }
        const auto* arr = root.find("scenarios");
        if (!arr || arr->kind != trace_detail::JsonValue::Kind::Array || arr->arrVal.size() != 9u)
        {
            std::fprintf(stderr, "bench JSON expected 9 scenarios\n");
            return false;
        }
    }
    if (runCli(exePath, { "bench", "--scenario", "cold-start", "--format", "text" }, outPath, errPath) != 0)
    {
        std::fprintf(stderr, "bench text failed\n");
        return false;
    }

    // 3. inspect-proj (RH reversed-Z infinite + TAA jitter + mirror pad).
    if (runCli(exePath, { "inspect-proj", "--m00",    "0.97427858", "--m11",    "1.7320508", "--m20", "0.00052",
                          "--m21",        "-0.00092", "--m22",      "0",        "--m23",     "-1",    "--m32",
                          "0.1",          "--width",  "1920",       "--height", "1080",      "--pad", "32",
                          "--gun-dist",   "0.75",     "--format",   "json" },
               outPath, errPath) != 0)
    {
        std::fprintf(stderr, "inspect-proj failed: %s\n", readFileString(errPath).c_str());
        return false;
    }
    {
        const std::string projJson = readFileString(outPath);
        trace_detail::JsonParser jp(projJson);
        trace_detail::JsonValue root {};
        std::string jErr;
        if (!jp.parse(root, jErr))
        {
            std::fprintf(stderr, "inspect-proj JSON parse failed: %s\n", jErr.c_str());
            return false;
        }
        if (!root.find("handedness") || root.find("handedness")->strVal != "right-handed" || !root.find("depthMode") ||
            root.find("depthMode")->strVal != "reversed-Z")
        {
            std::fprintf(stderr, "inspect-proj handedness/depthMode mismatch\n");
            return false;
        }
        bool infFar = false;
        if (!root.find("infiniteFar") || !root.find("infiniteFar")->asBool(infFar) || !infFar)
        {
            std::fprintf(stderr, "inspect-proj expected infiniteFar=true\n");
            return false;
        }
        double vfov = 0.0;
        if (!root.find("verticalFovDeg") || !root.find("verticalFovDeg")->asDouble(vfov) ||
            std::fabs(vfov - 60.0) > 0.2)
        {
            std::fprintf(stderr, "inspect-proj expected vFOV~60, got %.3f\n", vfov);
            return false;
        }
    }

    // 4. inspect-hud (PQ bleed-through detection + SDR healthy check).
    if (runCli(exePath, { "inspect-hud", "--mode", "pq", "--ui-nits", "250", "--bg-nits", "20", "--format", "json" },
               outPath, errPath) != 0)
    {
        std::fprintf(stderr, "inspect-hud pq failed\n");
        return false;
    }
    {
        const std::string hudJson = readFileString(outPath);
        trace_detail::JsonParser jp(hudJson);
        trace_detail::JsonValue root {};
        std::string jErr;
        if (!jp.parse(root, jErr))
        {
            std::fprintf(stderr, "inspect-hud JSON parse failed: %s\n", jErr.c_str());
            return false;
        }
        bool bleed = false;
        double rawOp = 0.0;
        double peakOp = 0.0;
        if (!root.find("bleedThroughWarning") || !root.find("bleedThroughWarning")->asBool(bleed) || !bleed ||
            !root.find("opaqueRawOpacity") || !root.find("opaqueRawOpacity")->asDouble(rawOp) || rawOp >= 0.75 ||
            !root.find("opaquePeakNormOpacity") || !root.find("opaquePeakNormOpacity")->asDouble(peakOp) ||
            peakOp < 0.99)
        {
            std::fprintf(stderr, "inspect-hud PQ bleed-through check mismatch (raw=%.3f, peak=%.3f)\n", rawOp, peakOp);
            return false;
        }
    }
    if (runCli(exePath, { "inspect-hud", "--mode", "sdr", "--ui-nits", "80", "--bg-nits", "10", "--format", "text" },
               outPath, errPath) != 0)
    {
        std::fprintf(stderr, "inspect-hud sdr failed\n");
        return false;
    }
    if (runCli(exePath, { "inspect-hud", "--mode", "scrgb", "--ui-nits", "250", "--bg-nits", "20", "--format", "text" },
               outPath, errPath) != 0)
    {
        std::fprintf(stderr, "inspect-hud scrgb failed\n");
        return false;
    }

    // 5. doctor (validating WarpConfig, MirrorPad, matrix health, and all 12 DXBC bytecode headers).
    if (runCli(exePath, { "doctor", "--repo", repoDir, "--format", "json" }, outPath, errPath) != 0)
    {
        std::fprintf(stderr, "doctor failed:\n%s\n%s\n", readFileString(outPath).c_str(),
                     readFileString(errPath).c_str());
        return false;
    }
    {
        const std::string docJson = readFileString(outPath);
        trace_detail::JsonParser jp(docJson);
        trace_detail::JsonValue root {};
        std::string jErr;
        if (!jp.parse(root, jErr))
        {
            std::fprintf(stderr, "doctor JSON parse failed: %s\n", jErr.c_str());
            return false;
        }
        bool healthy = false;
        if (!root.find("healthy") || !root.find("healthy")->asBool(healthy) || !healthy)
        {
            std::fprintf(stderr, "doctor reported unhealthy\n%s\n", docJson.c_str());
            return false;
        }
    }

    // 6. Error exit codes on invalid subcommands / arguments.
    if (runCli(exePath, { "nonexistent-cmd" }, outPath, errPath) == 0)
    {
        std::fprintf(stderr, "unknown subcommand unexpectedly returned 0\n");
        return false;
    }
    if (runCli(exePath, { "gen-trace", "does-not-exist", "-o", (tmp.dir / "x.jsonl").string() }, outPath, errPath) == 0)
    {
        std::fprintf(stderr, "unknown scenario unexpectedly returned 0\n");
        return false;
    }

    return true;
}

} // namespace

int main(int argc, char** argv)
{
    int failed = 0;

    if (!testTraceEventRoundtripAllTypes())
    {
        std::fprintf(stderr, "FAIL: testTraceEventRoundtripAllTypes\n");
        ++failed;
    }
    if (!testMalformedInputResilience())
    {
        std::fprintf(stderr, "FAIL: testMalformedInputResilience\n");
        ++failed;
    }
    if (!testTraceRecorderDisabledAndEnabled())
    {
        std::fprintf(stderr, "FAIL: testTraceRecorderDisabledAndEnabled\n");
        ++failed;
    }

    std::string exePath;
    std::string repoDir;
#ifdef REFLEX2_DEBUG_EXE_PATH
    exePath = REFLEX2_DEBUG_EXE_PATH;
#endif
#ifdef REFLEX2_REPO_ROOT_PATH
    repoDir = REFLEX2_REPO_ROOT_PATH;
#endif
    if (argc >= 2 && argv[1][0] != '\0')
        exePath = argv[1];
    if (argc >= 3 && argv[2][0] != '\0')
        repoDir = argv[2];

    if (exePath.empty() || !fs::exists(exePath))
    {
        std::fprintf(stderr, "FAIL: reflex2_debug binary not found at '%s'\n", exePath.c_str());
        ++failed;
    }
    else if (!testCliEndToEnd(exePath, repoDir))
    {
        std::fprintf(stderr, "FAIL: testCliEndToEnd\n");
        ++failed;
    }

    if (failed == 0)
    {
        std::printf("test_debug_tool: all tests passed\n");
        return 0;
    }
    std::fprintf(stderr, "test_debug_tool: %d test(s) failed\n", failed);
    return 1;
}
