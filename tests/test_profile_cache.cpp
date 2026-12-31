#include "reflex2/profile_cache.h"

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <string>

using namespace reflex2;

namespace
{

bool approx(float a, float b, float eps = 1e-5f) { return std::fabs(a - b) <= eps; }

bool testSerializeParseRoundtrip()
{
    CalibrationProfile in {};
    in.schemaVersion = kCalibrationProfileSchemaVersion;
    in.exeHash = 0x123456789ABCDEF0ull;
    in.hasWorldUp = true;
    in.worldUp = { 0.0f, 0.0f, 1.0f };
    in.inputAnchorPhase = InputAnchorPhase::PrevMidSimStart;
    in.hipfireYawPerCount = 0.0825f;
    in.hipfirePitchPerCount = -0.075f;
    in.fovScaleExponent = 0.85f;
    in.invertY = false;
    in.lastUpdatedUnixSec = 1798765432ull;

    const std::string text = serializeProfile(in);
    CalibrationProfile out {};
    if (!parseProfile(text, out))
    {
        std::fprintf(stderr, "parseProfile failed on valid serialized profile:\n%s\n", text.c_str());
        return false;
    }

    if (out.schemaVersion != in.schemaVersion || out.exeHash != in.exeHash || out.hasWorldUp != in.hasWorldUp ||
        !approx(out.worldUp.z, 1.0f) || out.inputAnchorPhase != in.inputAnchorPhase ||
        !approx(out.hipfireYawPerCount, in.hipfireYawPerCount) ||
        !approx(out.hipfirePitchPerCount, in.hipfirePitchPerCount) ||
        !approx(out.fovScaleExponent, in.fovScaleExponent) || out.invertY != in.invertY ||
        out.lastUpdatedUnixSec != in.lastUpdatedUnixSec)
    {
        std::fprintf(stderr, "roundtrip profile field mismatch\n");
        return false;
    }
    return true;
}

bool testRejectMalformedAndOutOfBounds()
{
    CalibrationProfile out {};

    // Wrong schema version.
    const std::string badSchema = "schemaVersion=99\n"
                                  "hipfireYawPerCount=0.06\n"
                                  "hipfirePitchPerCount=-0.06\n";
    if (parseProfile(badSchema, out))
    {
        std::fprintf(stderr, "should reject mismatched schemaVersion\n");
        return false;
    }

    // Out-of-bounds fovScaleExponent.
    const std::string badGamma = "schemaVersion=1\n"
                                 "hipfireYawPerCount=0.06\n"
                                 "hipfirePitchPerCount=-0.06\n"
                                 "fovScaleExponent=1.5\n";
    if (parseProfile(badGamma, out))
    {
        std::fprintf(stderr, "should reject fovScaleExponent > 1.0\n");
        return false;
    }

    // Non-unit worldUp vector when hasWorldUp=1.
    const std::string badUp = "schemaVersion=1\n"
                              "hasWorldUp=1\n"
                              "worldUp=0,5,0\n"
                              "hipfireYawPerCount=0.06\n"
                              "hipfirePitchPerCount=-0.06\n";
    if (parseProfile(badUp, out))
    {
        std::fprintf(stderr, "should reject non-unit worldUp\n");
        return false;
    }

    // Zero sensitivity.
    const std::string badSens = "schemaVersion=1\n"
                                "hipfireYawPerCount=0.0\n"
                                "hipfirePitchPerCount=-0.06\n";
    if (parseProfile(badSens, out))
    {
        std::fprintf(stderr, "should reject zero hipfireYawPerCount\n");
        return false;
    }

    // Invalid phase index.
    const std::string badPhase = "schemaVersion=1\n"
                                 "inputAnchorPhase=99\n"
                                 "hipfireYawPerCount=0.06\n"
                                 "hipfirePitchPerCount=-0.06\n";
    if (parseProfile(badPhase, out))
    {
        std::fprintf(stderr, "should reject out-of-range inputAnchorPhase\n");
        return false;
    }

    // Unknown key / garbage line.
    const std::string badKey = "schemaVersion=1\n"
                               "unknownField=123\n"
                               "hipfireYawPerCount=0.06\n"
                               "hipfirePitchPerCount=-0.06\n";
    if (parseProfile(badKey, out))
    {
        std::fprintf(stderr, "should reject unknown key\n");
        return false;
    }
    return true;
}

bool testAtomicSaveAndLoad()
{
    const std::filesystem::path dir = std::filesystem::temp_directory_path() / "reflex2_profile_cache_test";
    std::filesystem::create_directories(dir);
    const std::string path = (dir / "game.profile").string();

    CalibrationProfile p {};
    p.exeHash = 0xDEADBEEFCAFEBABEull;
    p.hasWorldUp = true;
    p.worldUp = { 0.0f, 1.0f, 0.0f };
    p.inputAnchorPhase = InputAnchorPhase::SimEnd;
    p.hipfireYawPerCount = 0.11f;
    p.hipfirePitchPerCount = 0.09f; // inverted Y
    p.fovScaleExponent = 0.5f;
    p.invertY = true;
    p.lastUpdatedUnixSec = 1790000000ull;

    if (!saveProfileToFile(path, p))
    {
        std::fprintf(stderr, "saveProfileToFile failed\n");
        return false;
    }
    if (std::filesystem::exists(path + ".tmp"))
    {
        std::fprintf(stderr, "temp file lingered after atomic save\n");
        return false;
    }

    CalibrationProfile loaded {};
    if (!loadProfileFromFile(path, loaded))
    {
        std::fprintf(stderr, "loadProfileFromFile failed\n");
        return false;
    }
    if (loaded.exeHash != p.exeHash || loaded.inputAnchorPhase != p.inputAnchorPhase || !loaded.invertY ||
        !approx(loaded.hipfireYawPerCount, p.hipfireYawPerCount) ||
        !approx(loaded.hipfirePitchPerCount, p.hipfirePitchPerCount) ||
        !approx(loaded.fovScaleExponent, p.fovScaleExponent))
    {
        std::fprintf(stderr, "loaded profile did not match saved profile\n");
        return false;
    }

    // Saving an invalid profile must fail cleanly.
    CalibrationProfile invalid = p;
    invalid.hipfireYawPerCount = 0.0f;
    if (saveProfileToFile(path, invalid))
    {
        std::fprintf(stderr, "saveProfileToFile should reject invalid profile\n");
        return false;
    }

    std::filesystem::remove_all(dir);
    return true;
}

} // namespace

int main()
{
    if (!testSerializeParseRoundtrip())
        return 1;
    if (!testRejectMalformedAndOutOfBounds())
        return 1;
    if (!testAtomicSaveAndLoad())
        return 1;
    std::printf("test_profile_cache: all tests passed\n");
    return 0;
}
