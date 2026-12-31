#pragma once
// Portable header-only JSONL trace logger & parser for Reflex 2 Frame Warp.
// Zero external dependencies; zero-overhead fast path when recording is disabled.

#include "reflex2/math.h"
#include "reflex2/mv_camera.h"
#include "reflex2/types.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <limits>
#include <locale>
#include <map>
#include <mutex>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace reflex2
{

inline constexpr uint32_t kTraceFormatVersion = 1u;

enum class TraceEventType : uint8_t
{
    Config = 0,
    RawMouse = 1,
    SimStart = 2,
    SimEnd = 3,
    Camera = 4,
    PresentStart = 5,
    Present = 6,
    MvProbe = 7,
};

inline const char* traceEventTypeName(TraceEventType type)
{
    switch (type)
    {
    case TraceEventType::Config:
        return "config";
    case TraceEventType::RawMouse:
        return "raw_mouse";
    case TraceEventType::SimStart:
        return "sim_start";
    case TraceEventType::SimEnd:
        return "sim_end";
    case TraceEventType::Camera:
        return "camera";
    case TraceEventType::PresentStart:
        return "present_start";
    case TraceEventType::Present:
        return "present";
    case TraceEventType::MvProbe:
        return "mv_probe";
    }
    return "unknown";
}

inline bool parseTraceEventTypeName(std::string_view name, TraceEventType& outType)
{
    if (name == "config" || name == "Config")
    {
        outType = TraceEventType::Config;
        return true;
    }
    if (name == "raw_mouse" || name == "RawMouse")
    {
        outType = TraceEventType::RawMouse;
        return true;
    }
    if (name == "sim_start" || name == "SimStart")
    {
        outType = TraceEventType::SimStart;
        return true;
    }
    if (name == "sim_end" || name == "SimEnd")
    {
        outType = TraceEventType::SimEnd;
        return true;
    }
    if (name == "camera" || name == "Camera")
    {
        outType = TraceEventType::Camera;
        return true;
    }
    if (name == "present_start" || name == "PresentStart")
    {
        outType = TraceEventType::PresentStart;
        return true;
    }
    if (name == "present" || name == "Present")
    {
        outType = TraceEventType::Present;
        return true;
    }
    if (name == "mv_probe" || name == "MvProbe")
    {
        outType = TraceEventType::MvProbe;
        return true;
    }
    return false;
}

struct TraceRawMouseEvent
{
    int32_t dx = 0;
    int32_t dy = 0;
};

struct TraceSimMarkerEvent
{
    uint32_t frameId = 0;
    int64_t mouseX = 0;
    int64_t mouseY = 0;
    uint64_t travelX = 0;
    uint64_t travelY = 0;
    bool hasMouse = false;
};

struct TraceCameraEvent
{
    CameraConstants cam {};
    bool hasViewToClip = false;
    bool hasWorldToView = false;
    // Optional ground-truth metadata for synthetic traces (0 = unset).
    float truthYawDegPerCount = 0.0f;
    float truthPitchDegPerCount = 0.0f;
};

struct TracePresentStartEvent
{
    uint32_t frameId = 0;
    bool hostFgActive = false;
};

struct TracePresentEvent
{
    uint32_t frameId = 0;
    uint32_t width = 1920;
    uint32_t height = 1080;
    bool hostFgActive = false;
    bool hasDepth = true;

    // Optional Phase 2 telemetry (omitted when unset; Phase 1 JSONL traces stay 100% compatible).
    bool hasLatchTelemetry = false;
    uint32_t lateLatchMode = 0; // 0 = Off, 1 = QueueWait, 2 = BoundedPresentWait
    uint64_t preWarpDoneUs = 0;
    uint64_t cpuLatchUs = 0;
    uint64_t gpuDoneUs = 0;
    float translationLeadMeters = 0.0f;
    float borderUncoveredPct = 0.0f;

    // Optional Phase 3 FG metadata (omitted when unset; Phase 1 & 2 traces stay 100% compatible).
    bool hasFgMeta = false;
    float fgPhaseT = 1.0f;
    bool fgIsGenerated = false;
    uint32_t fgSourceMode = 0; // 0 = auto cadence, 1 = explicit/OptiFG, 2 = dlssg-queue
    uint32_t fgQueueDepth = 0;
    bool hasUiAlpha = false;
};

struct TraceMvProbeEvent
{
    uint32_t frameId = 0;
    uint32_t mvWidth = 1920;
    uint32_t mvHeight = 1080;
    float fovYRad = 1.04719755f;
    float aspect = 16.0f / 9.0f;
    bool depthInverted = true;
    bool hasDepth = true;
    std::array<MvProbeSample, 64> samples {};
};

struct TraceConfigEvent
{
    WarpConfig config {};
    std::string scenario;
};

struct TraceEvent
{
    TraceEventType type = TraceEventType::RawMouse;
    uint64_t timestampUs = 0;
    TraceConfigEvent config {};
    TraceRawMouseEvent rawMouse {};
    TraceSimMarkerEvent simMarker {};
    TraceCameraEvent camera {};
    TracePresentStartEvent presentStart {};
    TracePresentEvent present {};
    TraceMvProbeEvent mvProbe {};
};

namespace trace_detail
{

inline void appendJsonString(std::string& out, std::string_view s)
{
    out.push_back('"');
    for (unsigned char c : s)
    {
        switch (c)
        {
        case '"':
            out.append("\\\"");
            break;
        case '\\':
            out.append("\\\\");
            break;
        case '\b':
            out.append("\\b");
            break;
        case '\f':
            out.append("\\f");
            break;
        case '\n':
            out.append("\\n");
            break;
        case '\r':
            out.append("\\r");
            break;
        case '\t':
            out.append("\\t");
            break;
        default:
            if (c < 0x20u)
            {
                char buf[8];
                std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                out.append(buf);
            }
            else
            {
                out.push_back(static_cast<char>(c));
            }
            break;
        }
    }
    out.push_back('"');
}

inline void appendFloat(std::string& out, float v)
{
    if (!std::isfinite(v))
    {
        out.append("0");
        return;
    }
    if (v == 0.0f)
    {
        out.append("0");
        return;
    }
    char buf[48];
#if (defined(__GLIBCXX__) && __GLIBCXX__ >= 20210427) || defined(_MSC_VER)
    auto [ptr, ec] = std::to_chars(buf, buf + sizeof(buf), v, std::chars_format::general, 9);
    if (ec == std::errc())
    {
        out.append(buf, static_cast<size_t>(ptr - buf));
        return;
    }
#endif
    const int n = std::snprintf(buf, sizeof(buf), "%.9g", static_cast<double>(v));
    if (n > 0)
    {
        // Guard against non-C locale decimal comma.
        for (int i = 0; i < n; ++i)
        {
            if (buf[i] == ',')
                buf[i] = '.';
        }
        out.append(buf, static_cast<size_t>(n));
    }
    else
    {
        out.append("0");
    }
}

inline void appendVec3(std::string& out, const Vec3& v)
{
    out.push_back('[');
    appendFloat(out, v.x);
    out.push_back(',');
    appendFloat(out, v.y);
    out.push_back(',');
    appendFloat(out, v.z);
    out.push_back(']');
}

inline void appendMat4(std::string& out, const Mat4& m)
{
    out.push_back('[');
    for (int i = 0; i < 16; ++i)
    {
        if (i > 0)
            out.push_back(',');
        appendFloat(out, m.m[i]);
    }
    out.push_back(']');
}

inline bool parseDoublePortable(std::string_view sv, double& outVal)
{
    if (sv.empty())
        return false;
#if (defined(__GLIBCXX__) && __GLIBCXX__ >= 20210427) || defined(_MSC_VER)
    const char* begin = sv.data();
    const char* end = sv.data() + sv.size();
    double v = 0.0;
    auto [ptr, ec] = std::from_chars(begin, end, v);
    if (ec != std::errc() || ptr != end || !std::isfinite(v))
        return false;
    outVal = v;
    return true;
#else
    std::istringstream iss(std::string(sv));
    iss.imbue(std::locale::classic());
    double v = 0.0;
    iss >> v;
    if (iss.fail() || !iss.eof() || !std::isfinite(v))
        return false;
    outVal = v;
    return true;
#endif
}

struct JsonValue
{
    enum class Kind : uint8_t
    {
        Null,
        Bool,
        Int,
        Uint,
        Double,
        String,
        Array,
        Object,
    };

    Kind kind = Kind::Null;
    bool boolVal = false;
    int64_t intVal = 0;
    uint64_t uintVal = 0;
    double doubleVal = 0.0;
    std::string strVal;
    std::vector<JsonValue> arrVal;
    std::map<std::string, JsonValue, std::less<>> objVal;

    const JsonValue* find(std::string_view key) const
    {
        if (kind != Kind::Object)
            return nullptr;
        auto it = objVal.find(key);
        return (it != objVal.end()) ? &it->second : nullptr;
    }

    bool asBool(bool& out) const
    {
        if (kind == Kind::Bool)
        {
            out = boolVal;
            return true;
        }
        return false;
    }

    bool asInt64(int64_t& out) const
    {
        if (kind == Kind::Int)
        {
            out = intVal;
            return true;
        }
        if (kind == Kind::Uint && uintVal <= static_cast<uint64_t>((std::numeric_limits<int64_t>::max)()))
        {
            out = static_cast<int64_t>(uintVal);
            return true;
        }
        return false;
    }

    bool asUint64(uint64_t& out) const
    {
        if (kind == Kind::Uint)
        {
            out = uintVal;
            return true;
        }
        if (kind == Kind::Int && intVal >= 0)
        {
            out = static_cast<uint64_t>(intVal);
            return true;
        }
        return false;
    }

    bool asDouble(double& out) const
    {
        if (kind == Kind::Double)
        {
            out = doubleVal;
            return std::isfinite(out);
        }
        if (kind == Kind::Int)
        {
            out = static_cast<double>(intVal);
            return true;
        }
        if (kind == Kind::Uint)
        {
            out = static_cast<double>(uintVal);
            return true;
        }
        return false;
    }

    bool asFloat(float& out) const
    {
        double d = 0.0;
        if (!asDouble(d))
            return false;
        const float f = static_cast<float>(d);
        if (!std::isfinite(f))
            return false;
        out = f;
        return true;
    }
};

class JsonParser
{
  public:
    static constexpr int kMaxDepth = 16;

    explicit JsonParser(std::string_view input) : input_(input) {}

    bool parse(JsonValue& out, std::string& outErr)
    {
        skipWs();
        if (!parseValue(out, 0, outErr))
            return false;
        skipWs();
        if (pos_ != input_.size())
        {
            outErr = "trailing characters after JSON value";
            return false;
        }
        return true;
    }

  private:
    void skipWs()
    {
        while (pos_ < input_.size())
        {
            const char c = input_[pos_];
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n')
                ++pos_;
            else
                break;
        }
    }

    bool parseValue(JsonValue& out, int depth, std::string& outErr)
    {
        if (depth > kMaxDepth)
        {
            outErr = "JSON nesting depth exceeded";
            return false;
        }
        skipWs();
        if (pos_ >= input_.size())
        {
            outErr = "unexpected end of JSON input";
            return false;
        }
        const char c = input_[pos_];
        if (c == '{')
            return parseObject(out, depth + 1, outErr);
        if (c == '[')
            return parseArray(out, depth + 1, outErr);
        if (c == '"')
        {
            out = JsonValue {};
            out.kind = JsonValue::Kind::String;
            return parseString(out.strVal, outErr);
        }
        if (c == 't')
        {
            if (input_.substr(pos_, 4) == "true")
            {
                pos_ += 4;
                out = JsonValue {};
                out.kind = JsonValue::Kind::Bool;
                out.boolVal = true;
                return true;
            }
            outErr = "invalid literal";
            return false;
        }
        if (c == 'f')
        {
            if (input_.substr(pos_, 5) == "false")
            {
                pos_ += 5;
                out = JsonValue {};
                out.kind = JsonValue::Kind::Bool;
                out.boolVal = false;
                return true;
            }
            outErr = "invalid literal";
            return false;
        }
        if (c == 'n')
        {
            if (input_.substr(pos_, 4) == "null")
            {
                pos_ += 4;
                out = JsonValue {};
                out.kind = JsonValue::Kind::Null;
                return true;
            }
            outErr = "invalid literal";
            return false;
        }
        if (c == '-' || (c >= '0' && c <= '9'))
            return parseNumber(out, outErr);

        outErr = "unexpected token in JSON";
        return false;
    }

    bool parseString(std::string& outStr, std::string& outErr)
    {
        if (pos_ >= input_.size() || input_[pos_] != '"')
        {
            outErr = "expected '\"'";
            return false;
        }
        ++pos_;
        outStr.clear();
        while (pos_ < input_.size())
        {
            const unsigned char c = static_cast<unsigned char>(input_[pos_++]);
            if (c == '"')
                return true;
            if (c < 0x20u)
            {
                outErr = "unescaped control character in JSON string";
                return false;
            }
            if (c == '\\')
            {
                if (pos_ >= input_.size())
                {
                    outErr = "unterminated escape in JSON string";
                    return false;
                }
                const char esc = input_[pos_++];
                switch (esc)
                {
                case '"':
                    outStr.push_back('"');
                    break;
                case '\\':
                    outStr.push_back('\\');
                    break;
                case '/':
                    outStr.push_back('/');
                    break;
                case 'b':
                    outStr.push_back('\b');
                    break;
                case 'f':
                    outStr.push_back('\f');
                    break;
                case 'n':
                    outStr.push_back('\n');
                    break;
                case 'r':
                    outStr.push_back('\r');
                    break;
                case 't':
                    outStr.push_back('\t');
                    break;
                case 'u':
                {
                    if (pos_ + 4 > input_.size())
                    {
                        outErr = "truncated \\u escape in JSON string";
                        return false;
                    }
                    uint32_t cp = 0;
                    for (int i = 0; i < 4; ++i)
                    {
                        const char h = input_[pos_++];
                        cp <<= 4;
                        if (h >= '0' && h <= '9')
                            cp |= static_cast<uint32_t>(h - '0');
                        else if (h >= 'a' && h <= 'f')
                            cp |= static_cast<uint32_t>(10 + (h - 'a'));
                        else if (h >= 'A' && h <= 'F')
                            cp |= static_cast<uint32_t>(10 + (h - 'A'));
                        else
                        {
                            outErr = "invalid hex digit in \\u escape";
                            return false;
                        }
                    }
                    if (cp < 0x80u)
                    {
                        outStr.push_back(static_cast<char>(cp));
                    }
                    else if (cp < 0x800u)
                    {
                        outStr.push_back(static_cast<char>(0xC0u | (cp >> 6)));
                        outStr.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
                    }
                    else
                    {
                        outStr.push_back(static_cast<char>(0xE0u | (cp >> 12)));
                        outStr.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
                        outStr.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
                    }
                    break;
                }
                default:
                    outErr = "invalid escape sequence in JSON string";
                    return false;
                }
            }
            else
            {
                outStr.push_back(static_cast<char>(c));
            }
        }
        outErr = "unterminated JSON string";
        return false;
    }

    bool parseNumber(JsonValue& out, std::string& outErr)
    {
        const size_t start = pos_;
        bool isNeg = false;
        if (pos_ < input_.size() && input_[pos_] == '-')
        {
            isNeg = true;
            ++pos_;
        }
        if (pos_ >= input_.size() || input_[pos_] < '0' || input_[pos_] > '9')
        {
            outErr = "invalid JSON number";
            return false;
        }
        if (input_[pos_] == '0')
        {
            ++pos_;
            if (pos_ < input_.size() && input_[pos_] >= '0' && input_[pos_] <= '9')
            {
                outErr = "leading zero in JSON number";
                return false;
            }
        }
        else
        {
            while (pos_ < input_.size() && input_[pos_] >= '0' && input_[pos_] <= '9')
                ++pos_;
        }

        bool isFloat = false;
        if (pos_ < input_.size() && input_[pos_] == '.')
        {
            isFloat = true;
            ++pos_;
            if (pos_ >= input_.size() || input_[pos_] < '0' || input_[pos_] > '9')
            {
                outErr = "missing fractional digits in JSON number";
                return false;
            }
            while (pos_ < input_.size() && input_[pos_] >= '0' && input_[pos_] <= '9')
                ++pos_;
        }
        if (pos_ < input_.size() && (input_[pos_] == 'e' || input_[pos_] == 'E'))
        {
            isFloat = true;
            ++pos_;
            if (pos_ < input_.size() && (input_[pos_] == '+' || input_[pos_] == '-'))
                ++pos_;
            if (pos_ >= input_.size() || input_[pos_] < '0' || input_[pos_] > '9')
            {
                outErr = "missing exponent digits in JSON number";
                return false;
            }
            while (pos_ < input_.size() && input_[pos_] >= '0' && input_[pos_] <= '9')
                ++pos_;
        }

        const std::string_view token = input_.substr(start, pos_ - start);
        out = JsonValue {};
        if (!isFloat)
        {
            if (isNeg)
            {
                int64_t v = 0;
                auto [ptr, ec] = std::from_chars(token.data(), token.data() + token.size(), v);
                if (ec == std::errc() && ptr == token.data() + token.size())
                {
                    out.kind = JsonValue::Kind::Int;
                    out.intVal = v;
                    return true;
                }
            }
            else
            {
                uint64_t v = 0;
                auto [ptr, ec] = std::from_chars(token.data(), token.data() + token.size(), v);
                if (ec == std::errc() && ptr == token.data() + token.size())
                {
                    out.kind = JsonValue::Kind::Uint;
                    out.uintVal = v;
                    return true;
                }
            }
        }

        double d = 0.0;
        if (!parseDoublePortable(token, d))
        {
            outErr = "numeric overflow or invalid float in JSON";
            return false;
        }
        out.kind = JsonValue::Kind::Double;
        out.doubleVal = d;
        return true;
    }

    bool parseArray(JsonValue& out, int depth, std::string& outErr)
    {
        ++pos_; // skip '['
        out = JsonValue {};
        out.kind = JsonValue::Kind::Array;
        skipWs();
        if (pos_ < input_.size() && input_[pos_] == ']')
        {
            ++pos_;
            return true;
        }
        while (true)
        {
            JsonValue elem {};
            if (!parseValue(elem, depth, outErr))
                return false;
            out.arrVal.push_back(std::move(elem));
            skipWs();
            if (pos_ >= input_.size())
            {
                outErr = "unterminated JSON array";
                return false;
            }
            if (input_[pos_] == ']')
            {
                ++pos_;
                return true;
            }
            if (input_[pos_] != ',')
            {
                outErr = "expected ',' or ']' in JSON array";
                return false;
            }
            ++pos_;
        }
    }

    bool parseObject(JsonValue& out, int depth, std::string& outErr)
    {
        ++pos_; // skip '{'
        out = JsonValue {};
        out.kind = JsonValue::Kind::Object;
        skipWs();
        if (pos_ < input_.size() && input_[pos_] == '}')
        {
            ++pos_;
            return true;
        }
        while (true)
        {
            skipWs();
            std::string key;
            if (!parseString(key, outErr))
                return false;
            skipWs();
            if (pos_ >= input_.size() || input_[pos_] != ':')
            {
                outErr = "expected ':' after object key";
                return false;
            }
            ++pos_;
            JsonValue val {};
            if (!parseValue(val, depth, outErr))
                return false;
            out.objVal[std::move(key)] = std::move(val);
            skipWs();
            if (pos_ >= input_.size())
            {
                outErr = "unterminated JSON object";
                return false;
            }
            if (input_[pos_] == '}')
            {
                ++pos_;
                return true;
            }
            if (input_[pos_] != ',')
            {
                outErr = "expected ',' or '}' in JSON object";
                return false;
            }
            ++pos_;
        }
    }

    std::string_view input_;
    size_t pos_ = 0;
};

inline bool readVec3(const JsonValue& obj, std::string_view key, Vec3& out)
{
    const JsonValue* v = obj.find(key);
    if (!v)
        return false;
    if (v->kind != JsonValue::Kind::Array || v->arrVal.size() != 3u)
        return false;
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
    if (!v->arrVal[0].asFloat(x) || !v->arrVal[1].asFloat(y) || !v->arrVal[2].asFloat(z))
        return false;
    out = { x, y, z };
    return true;
}

inline bool readMat4(const JsonValue& obj, std::string_view key, Mat4& out)
{
    const JsonValue* v = obj.find(key);
    if (!v)
        return false;
    if (v->kind != JsonValue::Kind::Array || v->arrVal.size() != 16u)
        return false;
    Mat4 tmp {};
    for (size_t i = 0; i < 16u; ++i)
    {
        if (!v->arrVal[i].asFloat(tmp.m[i]))
            return false;
    }
    out = tmp;
    return true;
}

inline bool readOptBool(const JsonValue& obj, std::string_view key, bool& dst)
{
    const JsonValue* v = obj.find(key);
    if (!v)
        return true;
    return v->asBool(dst);
}

inline bool readOptFloat(const JsonValue& obj, std::string_view key, float& dst)
{
    const JsonValue* v = obj.find(key);
    if (!v)
        return true;
    return v->asFloat(dst);
}

inline bool readOptUint32(const JsonValue& obj, std::string_view key, uint32_t& dst)
{
    const JsonValue* v = obj.find(key);
    if (!v)
        return true;
    uint64_t u = 0;
    if (!v->asUint64(u) || u > static_cast<uint64_t>((std::numeric_limits<uint32_t>::max)()))
        return false;
    dst = static_cast<uint32_t>(u);
    return true;
}

inline bool readOptInt32(const JsonValue& obj, std::string_view key, int32_t& dst)
{
    const JsonValue* v = obj.find(key);
    if (!v)
        return true;
    int64_t i = 0;
    if (!v->asInt64(i) || i < static_cast<int64_t>((std::numeric_limits<int32_t>::min)()) ||
        i > static_cast<int64_t>((std::numeric_limits<int32_t>::max)()))
        return false;
    dst = static_cast<int32_t>(i);
    return true;
}

inline bool readOptInt64(const JsonValue& obj, std::string_view key, int64_t& dst)
{
    const JsonValue* v = obj.find(key);
    if (!v)
        return true;
    return v->asInt64(dst);
}

inline bool readOptUint64(const JsonValue& obj, std::string_view key, uint64_t& dst)
{
    const JsonValue* v = obj.find(key);
    if (!v)
        return true;
    return v->asUint64(dst);
}

} // namespace trace_detail

// Serializes a single TraceEvent into a compact single-line JSONL record (no trailing newline).
inline std::string serializeTraceEvent(const TraceEvent& ev)
{
    std::string out;
    out.reserve(256);
    out.append("{\"t\":");
    trace_detail::appendJsonString(out, traceEventTypeName(ev.type));
    out.append(",\"ts\":");
    out.append(std::to_string(ev.timestampUs));

    switch (ev.type)
    {
    case TraceEventType::Config:
    {
        const WarpConfig& c = ev.config.config;
        out.append(",\"ver\":");
        out.append(std::to_string(kTraceFormatVersion));
        if (!ev.config.scenario.empty())
        {
            out.append(",\"scenario\":");
            trace_detail::appendJsonString(out, ev.config.scenario);
        }
        out.append(",\"enabled\":");
        out.append(c.enabled ? "true" : "false");
        out.append(",\"latencyReduction\":");
        trace_detail::appendFloat(out, c.latencyReduction);
        out.append(",\"inputDelayMs\":");
        trace_detail::appendFloat(out, c.inputDelayMs);
        out.append(",\"maxAngleDeg\":");
        trace_detail::appendFloat(out, c.maxAngleDeg);
        out.append(",\"maxMouseWindowMs\":");
        trace_detail::appendFloat(out, c.maxMouseWindowMs);
        out.append(",\"autoSensitivity\":");
        out.append(c.autoSensitivity ? "true" : "false");
        out.append(",\"sensYaw\":");
        trace_detail::appendFloat(out, c.sensitivityYawDegPerCount);
        out.append(",\"sensPitch\":");
        trace_detail::appendFloat(out, c.sensitivityPitchDegPerCount);
        out.append(",\"invertY\":");
        out.append(c.invertY ? "true" : "false");
        out.append(",\"useHudless\":");
        out.append(c.useHudless ? "true" : "false");
        out.append(",\"autoStaticHud\":");
        out.append(c.autoStaticHud ? "true" : "false");
        out.append(",\"thirdPersonCharMask\":");
        out.append(c.thirdPersonCharMask ? "true" : "false");
        out.append(",\"thirdPersonPivotMeters\":");
        trace_detail::appendFloat(out, c.thirdPersonPivotMeters);
        out.append(",\"hudDiffThreshold\":");
        trace_detail::appendFloat(out, c.hudDiffThreshold);
        out.append(",\"gunMaskDistanceMeters\":");
        trace_detail::appendFloat(out, c.gunMaskDistanceMeters);
        out.append(",\"edgeBlur\":");
        out.append(c.edgeBlur ? "true" : "false");
        out.append(",\"edgeBlurStrength\":");
        trace_detail::appendFloat(out, c.edgeBlurStrength);
        out.append(",\"mirrorEdgePadPx\":");
        out.append(std::to_string(c.mirrorEdgePadPx));
        out.append(",\"overscanZoomIn\":");
        trace_detail::appendFloat(out, c.overscanZoomIn);
        out.append(",\"debugZoomOut\":");
        trace_detail::appendFloat(out, c.debugZoomOut);
        out.append(",\"drawAhead\":");
        trace_detail::appendFloat(out, c.drawAhead);
        out.append(",\"drawAheadVertical\":");
        out.append(c.drawAheadVertical ? "true" : "false");
        out.append(",\"fovScaledMaxAngle\":");
        out.append(c.fovScaledMaxAngle ? "true" : "false");
        out.append(",\"fgTimingMode\":");
        out.append(std::to_string(static_cast<uint32_t>(c.fgTimingMode)));
        out.append(",\"cameraSource\":");
        out.append(std::to_string(static_cast<uint32_t>(c.cameraSource)));
        out.append(",\"manualFovDeg\":");
        trace_detail::appendFloat(out, c.manualFovDeg);
        out.append(",\"skipWhenCameraStill\":");
        out.append(c.skipWhenCameraStill ? "true" : "false");
        out.append(",\"depthInvertedOverride\":");
        out.append(std::to_string(static_cast<uint32_t>(c.depthInvertedOverride)));
        break;
    }
    case TraceEventType::RawMouse:
        out.append(",\"dx\":");
        out.append(std::to_string(ev.rawMouse.dx));
        out.append(",\"dy\":");
        out.append(std::to_string(ev.rawMouse.dy));
        break;
    case TraceEventType::SimStart:
    case TraceEventType::SimEnd:
        out.append(",\"fid\":");
        out.append(std::to_string(ev.simMarker.frameId));
        if (ev.simMarker.hasMouse)
        {
            out.append(",\"mx\":");
            out.append(std::to_string(ev.simMarker.mouseX));
            out.append(",\"my\":");
            out.append(std::to_string(ev.simMarker.mouseY));
            out.append(",\"tx\":");
            out.append(std::to_string(ev.simMarker.travelX));
            out.append(",\"ty\":");
            out.append(std::to_string(ev.simMarker.travelY));
        }
        break;
    case TraceEventType::Camera:
    {
        const CameraConstants& c = ev.camera.cam;
        out.append(",\"fid\":");
        out.append(std::to_string(c.frameId));
        out.append(",\"pos\":");
        trace_detail::appendVec3(out, c.pos);
        out.append(",\"right\":");
        trace_detail::appendVec3(out, c.right);
        out.append(",\"up\":");
        trace_detail::appendVec3(out, c.up);
        out.append(",\"fwd\":");
        trace_detail::appendVec3(out, c.fwd);
        out.append(",\"near\":");
        trace_detail::appendFloat(out, c.nearPlane);
        out.append(",\"far\":");
        trace_detail::appendFloat(out, c.farPlane);
        out.append(",\"fovY\":");
        trace_detail::appendFloat(out, c.fovYRad);
        out.append(",\"aspect\":");
        trace_detail::appendFloat(out, c.aspectRatio);
        out.append(",\"depthInv\":");
        out.append(c.depthInverted ? "true" : "false");
        out.append(",\"v2c\":");
        trace_detail::appendMat4(out, c.viewToClip);
        if (ev.camera.hasWorldToView)
        {
            out.append(",\"w2v\":");
            trace_detail::appendMat4(out, c.worldToView);
        }
        if (ev.camera.truthYawDegPerCount != 0.0f)
        {
            out.append(",\"truthYaw\":");
            trace_detail::appendFloat(out, ev.camera.truthYawDegPerCount);
        }
        if (ev.camera.truthPitchDegPerCount != 0.0f)
        {
            out.append(",\"truthPitch\":");
            trace_detail::appendFloat(out, ev.camera.truthPitchDegPerCount);
        }
        break;
    }
    case TraceEventType::PresentStart:
        out.append(",\"fid\":");
        out.append(std::to_string(ev.presentStart.frameId));
        if (ev.presentStart.hostFgActive)
            out.append(",\"fg\":true");
        break;
    case TraceEventType::Present:
        out.append(",\"fid\":");
        out.append(std::to_string(ev.present.frameId));
        out.append(",\"w\":");
        out.append(std::to_string(ev.present.width));
        out.append(",\"h\":");
        out.append(std::to_string(ev.present.height));
        out.append(",\"fg\":");
        out.append(ev.present.hostFgActive ? "true" : "false");
        out.append(",\"depth\":");
        out.append(ev.present.hasDepth ? "true" : "false");
        if (ev.present.hasLatchTelemetry)
        {
            out.append(",\"latchMode\":");
            out.append(std::to_string(ev.present.lateLatchMode));
            out.append(",\"preWarpDoneUs\":");
            out.append(std::to_string(ev.present.preWarpDoneUs));
            out.append(",\"cpuLatchUs\":");
            out.append(std::to_string(ev.present.cpuLatchUs));
            out.append(",\"gpuDoneUs\":");
            out.append(std::to_string(ev.present.gpuDoneUs));
        }
        if (ev.present.translationLeadMeters != 0.0f)
        {
            out.append(",\"transLeadM\":");
            trace_detail::appendFloat(out, ev.present.translationLeadMeters);
        }
        if (ev.present.borderUncoveredPct != 0.0f)
        {
            out.append(",\"borderUncovPct\":");
            trace_detail::appendFloat(out, ev.present.borderUncoveredPct);
        }
        if (ev.present.hasFgMeta)
        {
            out.append(",\"fgPhaseT\":");
            trace_detail::appendFloat(out, ev.present.fgPhaseT);
            out.append(",\"fgGen\":");
            out.append(ev.present.fgIsGenerated ? "true" : "false");
            out.append(",\"fgSrc\":");
            out.append(std::to_string(ev.present.fgSourceMode));
            out.append(",\"fgQ\":");
            out.append(std::to_string(ev.present.fgQueueDepth));
        }
        if (ev.present.hasUiAlpha)
        {
            out.append(",\"uiAlpha\":true");
        }
        break;
    case TraceEventType::MvProbe:
    {
        const TraceMvProbeEvent& p = ev.mvProbe;
        out.append(",\"fid\":");
        out.append(std::to_string(p.frameId));
        out.append(",\"w\":");
        out.append(std::to_string(p.mvWidth));
        out.append(",\"h\":");
        out.append(std::to_string(p.mvHeight));
        out.append(",\"fovY\":");
        trace_detail::appendFloat(out, p.fovYRad);
        out.append(",\"aspect\":");
        trace_detail::appendFloat(out, p.aspect);
        out.append(",\"depthInv\":");
        out.append(p.depthInverted ? "true" : "false");
        out.append(",\"hasDepth\":");
        out.append(p.hasDepth ? "true" : "false");
        out.append(",\"s\":[");
        for (size_t i = 0; i < 64u; ++i)
        {
            if (i > 0u)
                out.push_back(',');
            out.push_back('[');
            trace_detail::appendFloat(out, p.samples[i].mvPxX);
            out.push_back(',');
            trace_detail::appendFloat(out, p.samples[i].mvPxY);
            out.push_back(',');
            trace_detail::appendFloat(out, p.samples[i].depth);
            out.push_back(',');
            trace_detail::appendFloat(out, p.samples[i].valid);
            out.push_back(']');
        }
        out.push_back(']');
        break;
    }
    }

    out.push_back('}');
    return out;
}

// Parses a single JSONL line into TraceEvent. Returns false on syntax or schema error.
inline bool parseTraceEvent(std::string_view line, TraceEvent& out, std::string* outError = nullptr)
{
    auto setErr = [&](const std::string& msg) -> bool
    {
        if (outError)
            *outError = msg;
        return false;
    };

    trace_detail::JsonParser parser(line);
    trace_detail::JsonValue root {};
    std::string parseErr;
    if (!parser.parse(root, parseErr))
        return setErr(parseErr);

    if (root.kind != trace_detail::JsonValue::Kind::Object)
        return setErr("trace line must be a JSON object");

    const trace_detail::JsonValue* typeVal = root.find("t");
    if (!typeVal || typeVal->kind != trace_detail::JsonValue::Kind::String)
        return setErr("missing or non-string event type field 't'");

    TraceEvent ev {};
    if (!parseTraceEventTypeName(typeVal->strVal, ev.type))
        return setErr("unknown event type '" + typeVal->strVal + "'");

    if (!trace_detail::readOptUint64(root, "ts", ev.timestampUs))
        return setErr("invalid 'ts' timestamp field");

    switch (ev.type)
    {
    case TraceEventType::Config:
    {
        WarpConfig& c = ev.config.config;
        if (const auto* sc = root.find("scenario"))
        {
            if (sc->kind != trace_detail::JsonValue::Kind::String)
                return setErr("invalid 'scenario' field");
            ev.config.scenario = sc->strVal;
        }
        uint32_t fgMode = static_cast<uint32_t>(c.fgTimingMode);
        uint32_t camSrc = static_cast<uint32_t>(c.cameraSource);
        uint32_t depthOvr = static_cast<uint32_t>(c.depthInvertedOverride);
        if (!trace_detail::readOptBool(root, "enabled", c.enabled) ||
            !trace_detail::readOptFloat(root, "latencyReduction", c.latencyReduction) ||
            !trace_detail::readOptFloat(root, "inputDelayMs", c.inputDelayMs) ||
            !trace_detail::readOptFloat(root, "maxAngleDeg", c.maxAngleDeg) ||
            !trace_detail::readOptFloat(root, "maxMouseWindowMs", c.maxMouseWindowMs) ||
            !trace_detail::readOptBool(root, "autoSensitivity", c.autoSensitivity) ||
            !trace_detail::readOptFloat(root, "sensYaw", c.sensitivityYawDegPerCount) ||
            !trace_detail::readOptFloat(root, "sensPitch", c.sensitivityPitchDegPerCount) ||
            !trace_detail::readOptBool(root, "invertY", c.invertY) ||
            !trace_detail::readOptBool(root, "useHudless", c.useHudless) ||
            !trace_detail::readOptBool(root, "autoStaticHud", c.autoStaticHud) ||
            !trace_detail::readOptBool(root, "thirdPersonCharMask", c.thirdPersonCharMask) ||
            !trace_detail::readOptFloat(root, "thirdPersonPivotMeters", c.thirdPersonPivotMeters) ||
            !trace_detail::readOptFloat(root, "hudDiffThreshold", c.hudDiffThreshold) ||
            !trace_detail::readOptFloat(root, "gunMaskDistanceMeters", c.gunMaskDistanceMeters) ||
            !trace_detail::readOptBool(root, "edgeBlur", c.edgeBlur) ||
            !trace_detail::readOptFloat(root, "edgeBlurStrength", c.edgeBlurStrength) ||
            !trace_detail::readOptUint32(root, "mirrorEdgePadPx", c.mirrorEdgePadPx) ||
            !trace_detail::readOptFloat(root, "overscanZoomIn", c.overscanZoomIn) ||
            !trace_detail::readOptFloat(root, "debugZoomOut", c.debugZoomOut) ||
            !trace_detail::readOptFloat(root, "drawAhead", c.drawAhead) ||
            !trace_detail::readOptBool(root, "drawAheadVertical", c.drawAheadVertical) ||
            !trace_detail::readOptBool(root, "fovScaledMaxAngle", c.fovScaledMaxAngle) ||
            !trace_detail::readOptUint32(root, "fgTimingMode", fgMode) ||
            !trace_detail::readOptUint32(root, "cameraSource", camSrc) ||
            !trace_detail::readOptFloat(root, "manualFovDeg", c.manualFovDeg) ||
            !trace_detail::readOptBool(root, "skipWhenCameraStill", c.skipWhenCameraStill) ||
            !trace_detail::readOptUint32(root, "depthInvertedOverride", depthOvr))
        {
            return setErr("invalid field in config event");
        }
        if (fgMode <= static_cast<uint32_t>(FgTimingMode::Spaced))
            c.fgTimingMode = static_cast<FgTimingMode>(fgMode);
        if (camSrc <= static_cast<uint32_t>(CameraSourceMode::Universal))
            c.cameraSource = static_cast<CameraSourceMode>(camSrc);
        if (depthOvr <= static_cast<uint32_t>(DepthInversionOverride::ForceInverted))
            c.depthInvertedOverride = static_cast<DepthInversionOverride>(depthOvr);
        break;
    }
    case TraceEventType::RawMouse:
        if (!trace_detail::readOptInt32(root, "dx", ev.rawMouse.dx) ||
            !trace_detail::readOptInt32(root, "dy", ev.rawMouse.dy))
        {
            return setErr("invalid dx/dy in raw_mouse event");
        }
        break;
    case TraceEventType::SimStart:
    case TraceEventType::SimEnd:
        if (!trace_detail::readOptUint32(root, "fid", ev.simMarker.frameId))
            return setErr("invalid 'fid' in sim marker event");
        if (root.find("mx") != nullptr || root.find("my") != nullptr)
        {
            ev.simMarker.hasMouse = true;
            if (!trace_detail::readOptInt64(root, "mx", ev.simMarker.mouseX) ||
                !trace_detail::readOptInt64(root, "my", ev.simMarker.mouseY) ||
                !trace_detail::readOptUint64(root, "tx", ev.simMarker.travelX) ||
                !trace_detail::readOptUint64(root, "ty", ev.simMarker.travelY))
            {
                return setErr("invalid mouse snapshot fields in sim marker event");
            }
        }
        break;
    case TraceEventType::Camera:
    {
        CameraConstants& c = ev.camera.cam;
        c.timestampUs = ev.timestampUs;
        if (!trace_detail::readOptUint32(root, "fid", c.frameId) ||
            !trace_detail::readOptFloat(root, "near", c.nearPlane) ||
            !trace_detail::readOptFloat(root, "far", c.farPlane) ||
            !trace_detail::readOptFloat(root, "fovY", c.fovYRad) ||
            !trace_detail::readOptFloat(root, "aspect", c.aspectRatio) ||
            !trace_detail::readOptBool(root, "depthInv", c.depthInverted) ||
            !trace_detail::readOptFloat(root, "truthYaw", ev.camera.truthYawDegPerCount) ||
            !trace_detail::readOptFloat(root, "truthPitch", ev.camera.truthPitchDegPerCount))
        {
            return setErr("invalid scalar field in camera event");
        }
        if (root.find("pos") != nullptr && !trace_detail::readVec3(root, "pos", c.pos))
            return setErr("invalid 'pos' vector in camera event");
        if (root.find("right") != nullptr && !trace_detail::readVec3(root, "right", c.right))
            return setErr("invalid 'right' vector in camera event");
        if (root.find("up") != nullptr && !trace_detail::readVec3(root, "up", c.up))
            return setErr("invalid 'up' vector in camera event");
        if (root.find("fwd") != nullptr && !trace_detail::readVec3(root, "fwd", c.fwd))
            return setErr("invalid 'fwd' vector in camera event");

        if (root.find("v2c") != nullptr)
        {
            if (!trace_detail::readMat4(root, "v2c", c.viewToClip))
                return setErr("invalid 'v2c' matrix in camera event");
            ev.camera.hasViewToClip = true;
        }
        else
        {
            c.viewToClip =
                math::buildPerspectiveProjection(c.fovYRad, c.aspectRatio, c.nearPlane, c.farPlane, c.depthInverted);
        }
        math::mat4Inverse(c.viewToClip, c.clipToView);

        if (root.find("w2v") != nullptr)
        {
            if (!trace_detail::readMat4(root, "w2v", c.worldToView))
                return setErr("invalid 'w2v' matrix in camera event");
            ev.camera.hasWorldToView = true;
        }
        else
        {
            const bool rh = math::isRightHandedViewToClip(c.viewToClip);
            c.worldToView = math::buildWorldToView(c.pos, c.right, c.up, c.fwd, rh);
        }
        c.valid = true;
        break;
    }
    case TraceEventType::PresentStart:
        if (!trace_detail::readOptUint32(root, "fid", ev.presentStart.frameId) ||
            !trace_detail::readOptBool(root, "fg", ev.presentStart.hostFgActive))
        {
            return setErr("invalid field in present_start event");
        }
        break;
    case TraceEventType::Present:
        if (!trace_detail::readOptUint32(root, "fid", ev.present.frameId) ||
            !trace_detail::readOptUint32(root, "w", ev.present.width) ||
            !trace_detail::readOptUint32(root, "h", ev.present.height) ||
            !trace_detail::readOptBool(root, "fg", ev.present.hostFgActive) ||
            !trace_detail::readOptBool(root, "depth", ev.present.hasDepth) ||
            !trace_detail::readOptUint32(root, "latchMode", ev.present.lateLatchMode) ||
            !trace_detail::readOptUint64(root, "preWarpDoneUs", ev.present.preWarpDoneUs) ||
            !trace_detail::readOptUint64(root, "cpuLatchUs", ev.present.cpuLatchUs) ||
            !trace_detail::readOptUint64(root, "gpuDoneUs", ev.present.gpuDoneUs) ||
            !trace_detail::readOptFloat(root, "transLeadM", ev.present.translationLeadMeters) ||
            !trace_detail::readOptFloat(root, "borderUncovPct", ev.present.borderUncoveredPct) ||
            !trace_detail::readOptFloat(root, "fgPhaseT", ev.present.fgPhaseT) ||
            !trace_detail::readOptBool(root, "fgGen", ev.present.fgIsGenerated) ||
            !trace_detail::readOptUint32(root, "fgSrc", ev.present.fgSourceMode) ||
            !trace_detail::readOptUint32(root, "fgQ", ev.present.fgQueueDepth) ||
            !trace_detail::readOptBool(root, "uiAlpha", ev.present.hasUiAlpha))
        {
            return setErr("invalid field in present event");
        }
        if (ev.present.lateLatchMode > 2u)
            return setErr("invalid 'latchMode' in present event (expected 0, 1, or 2)");
        if (!std::isfinite(ev.present.fgPhaseT) || ev.present.fgPhaseT < 0.0f || ev.present.fgPhaseT > 1.0f)
            return setErr("invalid 'fgPhaseT' in present event (expected finite value in [0, 1])");
        if (ev.present.fgSourceMode > 2u)
            return setErr("invalid 'fgSrc' in present event (expected 0, 1, or 2)");
        if (root.find("latchMode") != nullptr || root.find("preWarpDoneUs") != nullptr ||
            root.find("cpuLatchUs") != nullptr || root.find("gpuDoneUs") != nullptr)
        {
            ev.present.hasLatchTelemetry = true;
        }
        if (root.find("fgPhaseT") != nullptr || root.find("fgGen") != nullptr || root.find("fgSrc") != nullptr ||
            root.find("fgQ") != nullptr)
        {
            ev.present.hasFgMeta = true;
        }
        break;
    case TraceEventType::MvProbe:
    {
        TraceMvProbeEvent& p = ev.mvProbe;
        if (!trace_detail::readOptUint32(root, "fid", p.frameId) ||
            !trace_detail::readOptUint32(root, "w", p.mvWidth) || !trace_detail::readOptUint32(root, "h", p.mvHeight) ||
            !trace_detail::readOptFloat(root, "fovY", p.fovYRad) ||
            !trace_detail::readOptFloat(root, "aspect", p.aspect) ||
            !trace_detail::readOptBool(root, "depthInv", p.depthInverted) ||
            !trace_detail::readOptBool(root, "hasDepth", p.hasDepth))
        {
            return setErr("invalid field in mv_probe event");
        }
        if (const auto* sArr = root.find("s"))
        {
            if (sArr->kind != trace_detail::JsonValue::Kind::Array || sArr->arrVal.size() != 64u)
                return setErr("'s' in mv_probe must be an array of 64 4-element arrays");
            for (size_t i = 0; i < 64u; ++i)
            {
                const auto& item = sArr->arrVal[i];
                if (item.kind != trace_detail::JsonValue::Kind::Array || item.arrVal.size() != 4u)
                    return setErr("invalid sample entry in mv_probe 's'");
                if (!item.arrVal[0].asFloat(p.samples[i].mvPxX) || !item.arrVal[1].asFloat(p.samples[i].mvPxY) ||
                    !item.arrVal[2].asFloat(p.samples[i].depth) || !item.arrVal[3].asFloat(p.samples[i].valid))
                {
                    return setErr("non-numeric sample entry in mv_probe 's'");
                }
            }
        }
        break;
    }
    }

    out = std::move(ev);
    return true;
}

inline bool writeTraceFile(const std::string& path, const std::vector<TraceEvent>& events,
                           std::string* outError = nullptr)
{
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs)
    {
        if (outError)
            *outError = "failed to open trace file for writing: " + path;
        return false;
    }
    for (const TraceEvent& ev : events)
    {
        const std::string line = serializeTraceEvent(ev);
        ofs.write(line.data(), static_cast<std::streamsize>(line.size()));
        ofs.put('\n');
    }
    if (!ofs.good())
    {
        if (outError)
            *outError = "I/O error while writing trace file: " + path;
        return false;
    }
    return true;
}

// Reads a JSONL trace file. Blank lines and '#' comment lines are ignored.
// Malformed lines are skipped and counted in outSkippedLines (if non-null) so partial/truncated
// captures from live game crashes remain replayable.
inline bool readTraceFile(const std::string& path, std::vector<TraceEvent>& outEvents,
                          size_t* outSkippedLines = nullptr, std::string* outError = nullptr)
{
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs)
    {
        if (outError)
            *outError = "failed to open trace file for reading: " + path;
        return false;
    }

    outEvents.clear();
    size_t skipped = 0;
    std::string line;
    while (std::getline(ifs, line))
    {
        if (!line.empty() && line.back() == '\r')
            line.pop_back();
        const size_t firstNonWs = line.find_first_not_of(" \t");
        if (firstNonWs == std::string::npos || line[firstNonWs] == '#')
            continue;

        TraceEvent ev {};
        if (parseTraceEvent(std::string_view(line).substr(firstNonWs), ev))
            outEvents.push_back(std::move(ev));
        else
            ++skipped;
    }
    if (outSkippedLines)
        *outSkippedLines = skipped;
    return true;
}

// Thread-safe trace recorder with a single relaxed atomic check when disabled (zero allocation,
// zero lock acquisition, zero formatting on the hot path when inactive).
class TraceRecorder
{
  public:
    TraceRecorder() = default;
    ~TraceRecorder() { close(); }

    TraceRecorder(const TraceRecorder&) = delete;
    TraceRecorder& operator=(const TraceRecorder&) = delete;

    bool isEnabled() const noexcept { return enabled_.load(std::memory_order_relaxed); }

    bool open(const std::string& path, size_t maxEvents = 0u)
    {
        std::scoped_lock lock(mutex_);
        if (ofs_.is_open())
            ofs_.close();
        ofs_.open(path, std::ios::binary | std::ios::trunc);
        if (!ofs_.is_open())
        {
            enabled_.store(false, std::memory_order_release);
            return false;
        }
        maxEvents_ = maxEvents;
        eventCount_.store(0u, std::memory_order_relaxed);
        enabled_.store(true, std::memory_order_release);
        return true;
    }

    void close()
    {
        enabled_.store(false, std::memory_order_release);
        std::scoped_lock lock(mutex_);
        if (ofs_.is_open())
        {
            ofs_.flush();
            ofs_.close();
        }
    }

    void flush()
    {
        if (!isEnabled())
            return;
        std::scoped_lock lock(mutex_);
        if (ofs_.is_open())
            ofs_.flush();
    }

    uint64_t eventCount() const noexcept { return eventCount_.load(std::memory_order_relaxed); }

    void recordEvent(const TraceEvent& ev)
    {
        if (!isEnabled())
            return;
        writeLocked(ev);
    }

    void recordConfig(uint64_t timestampUs, const WarpConfig& cfg, std::string_view scenario = {})
    {
        if (!isEnabled())
            return;
        TraceEvent ev {};
        ev.type = TraceEventType::Config;
        ev.timestampUs = timestampUs;
        ev.config.config = cfg;
        ev.config.scenario = std::string(scenario);
        writeLocked(ev);
    }

    void recordRawMouse(uint64_t timestampUs, int32_t dx, int32_t dy)
    {
        if (!isEnabled())
            return;
        TraceEvent ev {};
        ev.type = TraceEventType::RawMouse;
        ev.timestampUs = timestampUs;
        ev.rawMouse.dx = dx;
        ev.rawMouse.dy = dy;
        writeLocked(ev);
    }

    void recordSimStart(uint64_t timestampUs, uint32_t frameId, int64_t mouseX = 0, int64_t mouseY = 0,
                        bool hasMouse = false, uint64_t travelX = 0, uint64_t travelY = 0)
    {
        if (!isEnabled())
            return;
        TraceEvent ev {};
        ev.type = TraceEventType::SimStart;
        ev.timestampUs = timestampUs;
        ev.simMarker = { frameId, mouseX, mouseY, travelX, travelY, hasMouse };
        writeLocked(ev);
    }

    void recordSimEnd(uint64_t timestampUs, uint32_t frameId, int64_t mouseX = 0, int64_t mouseY = 0,
                      bool hasMouse = false, uint64_t travelX = 0, uint64_t travelY = 0)
    {
        if (!isEnabled())
            return;
        TraceEvent ev {};
        ev.type = TraceEventType::SimEnd;
        ev.timestampUs = timestampUs;
        ev.simMarker = { frameId, mouseX, mouseY, travelX, travelY, hasMouse };
        writeLocked(ev);
    }

    void recordCamera(uint64_t timestampUs, const CameraConstants& cam, bool includeWorldToView = false)
    {
        if (!isEnabled())
            return;
        TraceEvent ev {};
        ev.type = TraceEventType::Camera;
        ev.timestampUs = timestampUs;
        ev.camera.cam = cam;
        ev.camera.hasViewToClip = true;
        ev.camera.hasWorldToView = includeWorldToView;
        writeLocked(ev);
    }

    void recordPresentStart(uint64_t timestampUs, uint32_t frameId, bool hostFgActive = false)
    {
        if (!isEnabled())
            return;
        TraceEvent ev {};
        ev.type = TraceEventType::PresentStart;
        ev.timestampUs = timestampUs;
        ev.presentStart = { frameId, hostFgActive };
        writeLocked(ev);
    }

    void recordPresent(uint64_t timestampUs, uint32_t frameId, uint32_t width, uint32_t height,
                       bool hostFgActive = false, bool hasDepth = true)
    {
        if (!isEnabled())
            return;
        TraceEvent ev {};
        ev.type = TraceEventType::Present;
        ev.timestampUs = timestampUs;
        ev.present = { frameId, width, height, hostFgActive, hasDepth };
        writeLocked(ev);
    }

    void recordPresentWithTelemetry(uint64_t timestampUs, const TracePresentEvent& present)
    {
        if (!isEnabled())
            return;
        TraceEvent ev {};
        ev.type = TraceEventType::Present;
        ev.timestampUs = timestampUs;
        ev.present = present;
        writeLocked(ev);
    }

    void recordPresentEx(uint64_t timestampUs, uint32_t frameId, uint32_t width, uint32_t height, bool hostFgActive,
                         bool hasDepth, float fgPhaseT, bool fgIsGenerated, uint32_t fgSourceMode = 0u,
                         uint32_t fgQueueDepth = 0u, bool hasUiAlpha = false)
    {
        if (!isEnabled())
            return;
        TraceEvent ev {};
        ev.type = TraceEventType::Present;
        ev.timestampUs = timestampUs;
        ev.present.frameId = frameId;
        ev.present.width = width;
        ev.present.height = height;
        ev.present.hostFgActive = hostFgActive;
        ev.present.hasDepth = hasDepth;
        ev.present.hasFgMeta = true;
        ev.present.fgPhaseT = fgPhaseT;
        ev.present.fgIsGenerated = fgIsGenerated;
        ev.present.fgSourceMode = fgSourceMode;
        ev.present.fgQueueDepth = fgQueueDepth;
        ev.present.hasUiAlpha = hasUiAlpha;
        writeLocked(ev);
    }

    void recordMvProbe(uint64_t timestampUs, uint32_t frameId, const MvProbeSample samples[64], uint32_t mvWidth,
                       uint32_t mvHeight, float fovYRad, float aspect, bool depthInverted, bool hasDepth)
    {
        if (!isEnabled() || !samples)
            return;
        TraceEvent ev {};
        ev.type = TraceEventType::MvProbe;
        ev.timestampUs = timestampUs;
        ev.mvProbe.frameId = frameId;
        ev.mvProbe.mvWidth = mvWidth;
        ev.mvProbe.mvHeight = mvHeight;
        ev.mvProbe.fovYRad = fovYRad;
        ev.mvProbe.aspect = aspect;
        ev.mvProbe.depthInverted = depthInverted;
        ev.mvProbe.hasDepth = hasDepth;
        for (size_t i = 0; i < 64u; ++i)
            ev.mvProbe.samples[i] = samples[i];
        writeLocked(ev);
    }

  private:
    void writeLocked(const TraceEvent& ev)
    {
        std::scoped_lock lock(mutex_);
        if (!ofs_.is_open())
            return;
        const uint64_t cur = eventCount_.load(std::memory_order_relaxed);
        if (maxEvents_ > 0u && cur >= maxEvents_)
        {
            enabled_.store(false, std::memory_order_release);
            ofs_.flush();
            return;
        }
        const std::string line = serializeTraceEvent(ev);
        ofs_.write(line.data(), static_cast<std::streamsize>(line.size()));
        ofs_.put('\n');
        eventCount_.store(cur + 1u, std::memory_order_relaxed);
    }

    std::atomic<bool> enabled_ { false };
    std::atomic<uint64_t> eventCount_ { 0u };
    size_t maxEvents_ = 0u;
    std::mutex mutex_;
    std::ofstream ofs_;
};

} // namespace reflex2
