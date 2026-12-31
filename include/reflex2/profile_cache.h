#pragma once

#include "reflex2/types.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace reflex2
{

inline constexpr uint32_t kCalibrationProfileSchemaVersion = 1u;

struct CalibrationProfile
{
    uint32_t schemaVersion = kCalibrationProfileSchemaVersion;
    uint64_t exeHash = 0ull;
    Vec3 worldUp { 0.0f, 1.0f, 0.0f };
    bool hasWorldUp = false;
    InputAnchorPhase inputAnchorPhase = InputAnchorPhase::SimStart;
    float hipfireYawPerCount = 0.0f;   // signed degrees per count
    float hipfirePitchPerCount = 0.0f; // signed degrees per count
    float fovScaleExponent = 1.0f;     // [0..1] for tan(fov/2)^gamma
    bool invertY = false;
    uint64_t lastUpdatedUnixSec = 0ull;
};

inline bool isValidCalibrationProfile(const CalibrationProfile& p)
{
    if (p.schemaVersion != kCalibrationProfileSchemaVersion)
        return false;
    if (!std::isfinite(p.fovScaleExponent) || p.fovScaleExponent < 0.0f || p.fovScaleExponent > 1.0f)
        return false;
    if (!std::isfinite(p.hipfireYawPerCount) || std::fabs(p.hipfireYawPerCount) < 0.0005f ||
        std::fabs(p.hipfireYawPerCount) > 5.0f)
        return false;
    if (!std::isfinite(p.hipfirePitchPerCount) || std::fabs(p.hipfirePitchPerCount) < 0.0005f ||
        std::fabs(p.hipfirePitchPerCount) > 5.0f)
        return false;
    const uint8_t phaseVal = static_cast<uint8_t>(p.inputAnchorPhase);
    if (phaseVal > static_cast<uint8_t>(InputAnchorPhase::Prev2SimStart))
        return false;
    if (p.hasWorldUp)
    {
        if (!std::isfinite(p.worldUp.x) || !std::isfinite(p.worldUp.y) || !std::isfinite(p.worldUp.z))
            return false;
        const float len2 = p.worldUp.x * p.worldUp.x + p.worldUp.y * p.worldUp.y + p.worldUp.z * p.worldUp.z;
        if (std::fabs(len2 - 1.0f) > 0.05f)
            return false;
    }
    return true;
}

inline std::string serializeProfile(const CalibrationProfile& p)
{
    std::ostringstream oss;
    char buf[128] {};
    oss << "schemaVersion=" << p.schemaVersion << "\n";
    std::snprintf(buf, sizeof(buf), "0x%016llx", static_cast<unsigned long long>(p.exeHash));
    oss << "exeHash=" << buf << "\n";
    oss << "hasWorldUp=" << (p.hasWorldUp ? 1 : 0) << "\n";
    std::snprintf(buf, sizeof(buf), "%.7g,%.7g,%.7g", p.worldUp.x, p.worldUp.y, p.worldUp.z);
    oss << "worldUp=" << buf << "\n";
    oss << "inputAnchorPhase=" << static_cast<uint32_t>(p.inputAnchorPhase) << "\n";
    std::snprintf(buf, sizeof(buf), "%.9g", p.hipfireYawPerCount);
    oss << "hipfireYawPerCount=" << buf << "\n";
    std::snprintf(buf, sizeof(buf), "%.9g", p.hipfirePitchPerCount);
    oss << "hipfirePitchPerCount=" << buf << "\n";
    std::snprintf(buf, sizeof(buf), "%.7g", p.fovScaleExponent);
    oss << "fovScaleExponent=" << buf << "\n";
    oss << "invertY=" << (p.invertY ? 1 : 0) << "\n";
    oss << "lastUpdatedUnixSec=" << p.lastUpdatedUnixSec << "\n";
    return oss.str();
}

namespace profile_detail
{

inline bool parseUint64Strict(const std::string& s, uint64_t& out)
{
    if (s.empty())
        return false;
    char* end = nullptr;
    const int base = (s.size() > 2 && s[0] == '0' && (s[1] == 'x' || s[1] == 'X')) ? 16 : 10;
    if (s[0] == '-')
        return false;
    const unsigned long long v = std::strtoull(s.c_str(), &end, base);
    if (!end || *end != '\0')
        return false;
    out = static_cast<uint64_t>(v);
    return true;
}

inline bool parseFloatStrict(const std::string& s, float& out)
{
    if (s.empty())
        return false;
    char* end = nullptr;
    const float v = std::strtof(s.c_str(), &end);
    if (!end || *end != '\0' || !std::isfinite(v))
        return false;
    out = v;
    return true;
}

inline std::string trimLine(const std::string& s)
{
    size_t b = 0;
    while (b < s.size() && (s[b] == ' ' || s[b] == '\t' || s[b] == '\r' || s[b] == '\n'))
        ++b;
    size_t e = s.size();
    while (e > b && (s[e - 1] == ' ' || s[e - 1] == '\t' || s[e - 1] == '\r' || s[e - 1] == '\n'))
        --e;
    return s.substr(b, e - b);
}

} // namespace profile_detail

inline bool parseProfile(const std::string& text, CalibrationProfile& out)
{
    CalibrationProfile p {};
    bool sawSchema = false;
    bool sawYaw = false;
    bool sawPitch = false;

    std::istringstream iss(text);
    std::string line;
    while (std::getline(iss, line))
    {
        line = profile_detail::trimLine(line);
        if (line.empty() || line[0] == '#')
            continue;

        const size_t eq = line.find('=');
        if (eq == std::string::npos)
            return false;
        const std::string key = profile_detail::trimLine(line.substr(0, eq));
        const std::string val = profile_detail::trimLine(line.substr(eq + 1));

        if (key == "schemaVersion")
        {
            uint64_t v = 0;
            if (!profile_detail::parseUint64Strict(val, v) || v > 0xFFFFFFFFull)
                return false;
            p.schemaVersion = static_cast<uint32_t>(v);
            sawSchema = true;
        }
        else if (key == "exeHash")
        {
            uint64_t v = 0;
            if (!profile_detail::parseUint64Strict(val, v))
                return false;
            p.exeHash = v;
        }
        else if (key == "hasWorldUp")
        {
            if (val != "0" && val != "1")
                return false;
            p.hasWorldUp = (val == "1");
        }
        else if (key == "worldUp")
        {
            const size_t c1 = val.find(',');
            const size_t c2 = (c1 != std::string::npos) ? val.find(',', c1 + 1) : std::string::npos;
            if (c1 == std::string::npos || c2 == std::string::npos || val.find(',', c2 + 1) != std::string::npos)
                return false;
            if (!profile_detail::parseFloatStrict(profile_detail::trimLine(val.substr(0, c1)), p.worldUp.x) ||
                !profile_detail::parseFloatStrict(profile_detail::trimLine(val.substr(c1 + 1, c2 - c1 - 1)),
                                                  p.worldUp.y) ||
                !profile_detail::parseFloatStrict(profile_detail::trimLine(val.substr(c2 + 1)), p.worldUp.z))
            {
                return false;
            }
        }
        else if (key == "inputAnchorPhase")
        {
            uint64_t v = 0;
            if (!profile_detail::parseUint64Strict(val, v) ||
                v > static_cast<uint64_t>(InputAnchorPhase::Prev2SimStart))
            {
                return false;
            }
            p.inputAnchorPhase = static_cast<InputAnchorPhase>(v);
        }
        else if (key == "hipfireYawPerCount")
        {
            if (!profile_detail::parseFloatStrict(val, p.hipfireYawPerCount))
                return false;
            sawYaw = true;
        }
        else if (key == "hipfirePitchPerCount")
        {
            if (!profile_detail::parseFloatStrict(val, p.hipfirePitchPerCount))
                return false;
            sawPitch = true;
        }
        else if (key == "fovScaleExponent")
        {
            if (!profile_detail::parseFloatStrict(val, p.fovScaleExponent))
                return false;
        }
        else if (key == "invertY")
        {
            if (val != "0" && val != "1")
                return false;
            p.invertY = (val == "1");
        }
        else if (key == "lastUpdatedUnixSec")
        {
            uint64_t v = 0;
            if (!profile_detail::parseUint64Strict(val, v))
                return false;
            p.lastUpdatedUnixSec = v;
        }
        else
        {
            return false;
        }
    }

    if (!sawSchema || !sawYaw || !sawPitch)
        return false;
    if (!isValidCalibrationProfile(p))
        return false;

    out = p;
    return true;
}

inline bool loadProfileFromFile(const std::string& path, CalibrationProfile& out)
{
    if (path.empty())
        return false;
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.is_open())
        return false;
    std::ostringstream oss;
    oss << ifs.rdbuf();
    if (!ifs.good() && !ifs.eof())
        return false;
    return parseProfile(oss.str(), out);
}

inline bool saveProfileToFile(const std::string& path, const CalibrationProfile& profile)
{
    if (path.empty() || !isValidCalibrationProfile(profile))
        return false;

    const std::string data = serializeProfile(profile);
    const std::string tmpPath = path + ".tmp";

    {
        std::ofstream ofs(tmpPath, std::ios::binary | std::ios::trunc);
        if (!ofs.is_open())
            return false;
        ofs.write(data.data(), static_cast<std::streamsize>(data.size()));
        ofs.flush();
        if (!ofs.good())
        {
            std::remove(tmpPath.c_str());
            return false;
        }
    }

#ifdef _WIN32
    if (MoveFileExA(tmpPath.c_str(), path.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH) == FALSE)
    {
        DeleteFileA(tmpPath.c_str());
        return false;
    }
    return true;
#else
    if (std::rename(tmpPath.c_str(), path.c_str()) != 0)
    {
        std::remove(tmpPath.c_str());
        return false;
    }
    return true;
#endif
}

} // namespace reflex2
