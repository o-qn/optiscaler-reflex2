#include "reflex2/math.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

using namespace reflex2;

namespace
{

bool approx(float a, float b, float eps = 1e-4f) { return std::fabs(a - b) <= eps; }

bool expectMatApprox(const Mat4& a, const Mat4& b, float eps = 1e-4f)
{
    for (int i = 0; i < 16; ++i)
    {
        if (!approx(a.m[i], b.m[i], eps))
            return false;
    }
    return true;
}

// Left-handed D3D row-vector perspective matrix (reversed-Z).
Mat4 makePerspectiveLH(float fovYRad, float aspect, float nearZ, float farZ)
{
    const float h = 1.0f / std::tan(fovYRad * 0.5f);
    const float w = h / aspect;
    const float q = nearZ / (nearZ - farZ);
    Mat4 m {};
    std::memset(m.m, 0, sizeof(m.m));
    m.m[0] = w;
    m.m[5] = h;
    m.m[10] = -farZ / (nearZ - farZ);
    m.m[11] = 1.0f;
    m.m[14] = q * farZ;
    return m;
}

// Right-handed D3D/Vulkan row-vector perspective matrix (w_clip = -z_view, reversed-Z).
Mat4 makePerspectiveRH(float fovYRad, float aspect, float nearZ, float farZ)
{
    const float h = 1.0f / std::tan(fovYRad * 0.5f);
    const float w = h / aspect;
    Mat4 m {};
    std::memset(m.m, 0, sizeof(m.m));
    m.m[0] = w;
    m.m[5] = h;
    m.m[10] = nearZ / (farZ - nearZ);
    m.m[11] = -1.0f;
    m.m[14] = (farZ * nearZ) / (farZ - nearZ);
    return m;
}

bool testInverseAndIdentity()
{
    const Mat4 proj = makePerspectiveLH(math::degToRad(60.0f), 16.0f / 9.0f, 0.1f, 1000.0f);
    const Mat4 view = math::buildWorldToView({ 10.0f, 2.0f, -5.0f }, { 1.0f, 0.0f, 0.0f }, { 0.0f, 1.0f, 0.0f },
                                             { 0.0f, 0.0f, 1.0f });
    const Mat4 vp = math::mat4Mul(view, proj);

    Mat4 invVp {};
    if (!math::mat4Inverse(vp, invVp))
    {
        std::fprintf(stderr, "mat4Inverse failed on invertible VP\n");
        return false;
    }

    const Mat4 prod = math::mat4Mul(vp, invVp);
    if (!expectMatApprox(prod, math::mat4Identity(), 1e-3f))
    {
        std::fprintf(stderr, "vp * inv(vp) did not yield identity\n");
        return false;
    }

    Mat4 singular {};
    std::memset(singular.m, 0, sizeof(singular.m));
    Mat4 unused {};
    if (math::mat4Inverse(singular, unused))
    {
        std::fprintf(stderr, "mat4Inverse should fail on singular matrix\n");
        return false;
    }
    return true;
}

bool testRotateCameraBasis()
{
    Vec3 r { 1.0f, 0.0f, 0.0f };
    Vec3 u { 0.0f, 1.0f, 0.0f };
    Vec3 f { 0.0f, 0.0f, 1.0f };

    Vec3 rOut {}, uOut {}, fOut {};
    math::rotateCameraBasis(r, u, f, math::degToRad(90.0f), 0.0f, rOut, uOut, fOut);

    if (!approx(fOut.x, 1.0f) || !approx(fOut.y, 0.0f) || !approx(fOut.z, 0.0f))
    {
        std::fprintf(stderr, "90 deg yaw failed: fOut=(%.3f, %.3f, %.3f)\n", fOut.x, fOut.y, fOut.z);
        return false;
    }
    if (!approx(rOut.x, 0.0f) || !approx(rOut.y, 0.0f) || !approx(rOut.z, -1.0f))
    {
        std::fprintf(stderr, "90 deg yaw right vector failed\n");
        return false;
    }
    if (!approx(math::vec3Dot(rOut, fOut), 0.0f) || !approx(math::vec3Dot(rOut, uOut), 0.0f) ||
        !approx(math::vec3Dot(uOut, fOut), 0.0f))
    {
        std::fprintf(stderr, "rotated basis is not orthogonal\n");
        return false;
    }

    // Z-up right-handed camera pitched up 30 degrees (like Cyberpunk 2077):
    // yawing should stay level with zero roll (rOut.z == 0) and tilt forward toward right.
    const float pitch30 = math::degToRad(30.0f);
    const float cp = std::cos(pitch30);
    const float sp = std::sin(pitch30);
    const Vec3 rZ { 0.0f, -1.0f, 0.0f };
    const Vec3 fZ { cp, 0.0f, sp };
    const Vec3 uZ { -sp, 0.0f, cp };
    Vec3 rZOut {}, uZOut {}, fZOut {};
    math::rotateCameraBasis(rZ, uZ, fZ, math::degToRad(20.0f), 0.0f, rZOut, uZOut, fZOut);

    if (std::fabs(rZOut.z) > 1e-4f)
    {
        std::fprintf(stderr, "Z-up pitched yaw introduced roll: rZOut.z=%.5f\n", rZOut.z);
        return false;
    }
    if (math::vec3Dot(fZOut, rZ) <= 0.0f)
    {
        std::fprintf(stderr, "Z-up positive yaw did not tilt forward toward right\n");
        return false;
    }
    if (!approx(fZOut.z, sp, 1e-4f))
    {
        std::fprintf(stderr, "Z-up yaw changed pitch elevation: got %.5f expected %.5f\n", fZOut.z, sp);
        return false;
    }

    // Y-up left-handed camera pitched up 30 degrees: positive yaw tilts forward toward right with zero roll.
    const Vec3 rY { 1.0f, 0.0f, 0.0f };
    const Vec3 fY { 0.0f, sp, cp };
    const Vec3 uY { 0.0f, cp, -sp };
    Vec3 rYOut {}, uYOut {}, fYOut {};
    math::rotateCameraBasis(rY, uY, fY, math::degToRad(20.0f), 0.0f, rYOut, uYOut, fYOut);
    if (std::fabs(rYOut.y) > 1e-4f || math::vec3Dot(fYOut, rY) <= 0.0f || !approx(fYOut.y, sp, 1e-4f))
    {
        std::fprintf(stderr, "Y-up pitched yaw failed: rYOut.y=%.5f fYOut.y=%.5f\n", rYOut.y, fYOut.y);
        return false;
    }
    return true;
}

bool testLatewarpMatrixBuffer()
{
    const Mat4 proj = makePerspectiveLH(math::degToRad(90.0f), 1.0f, 0.1f, 1000.0f);
    const Vec3 pos { 0.0f, 0.0f, 0.0f };
    const Vec3 r0 { 1.0f, 0.0f, 0.0f };
    const Vec3 u0 { 0.0f, 1.0f, 0.0f };
    const Vec3 f0 { 0.0f, 0.0f, 1.0f };
    const Mat4 viewRendered = math::buildWorldToView(pos, r0, u0, f0);

    float buf[32] {};
    if (!math::buildLatewarpMatrixBuffer(buf, viewRendered, proj, viewRendered, proj))
    {
        std::fprintf(stderr, "buildLatewarpMatrixBuffer failed on identical views\n");
        return false;
    }
    Mat4 mIdent {}, invIdent {};
    std::memcpy(mIdent.m, buf, sizeof(float) * 16);
    std::memcpy(invIdent.m, buf + 16, sizeof(float) * 16);
    if (!expectMatApprox(mIdent, math::mat4Identity(), 1e-4f) ||
        !expectMatApprox(invIdent, math::mat4Identity(), 1e-4f))
    {
        std::fprintf(stderr, "identical cameras should produce identity in MatrixBuffer\n");
        return false;
    }

    // Rotate camera 5 degrees right: a point dead center in target view (NDC x=0)
    // should map to positive X in the older rendered view (since camera hadn't turned right yet).
    Vec3 rT {}, uT {}, fT {};
    math::rotateCameraBasis(r0, u0, f0, math::degToRad(5.0f), 0.0f, rT, uT, fT);
    const Mat4 viewTarget = math::buildWorldToView(pos, rT, uT, fT);

    if (!math::buildLatewarpMatrixBuffer(buf, viewTarget, proj, viewRendered, proj))
    {
        std::fprintf(stderr, "buildLatewarpMatrixBuffer failed on rotated views\n");
        return false;
    }

    Mat4 m {}, invM {};
    std::memcpy(m.m, buf, sizeof(float) * 16);
    std::memcpy(invM.m, buf + 16, sizeof(float) * 16);
    if (!expectMatApprox(math::mat4Mul(m, invM), math::mat4Identity(), 1e-3f))
    {
        std::fprintf(stderr, "M * invM != I\n");
        return false;
    }

    // Target clip center at depth=0.5 (x=0, y=0, z=0.5, w=1.0)
    const float targetClip[4] = { 0.0f, 0.0f, 0.5f, 1.0f };
    float renderedClip[4] {};
    math::mat4TransformRowVec4(targetClip, m, renderedClip);
    const float renderedNdcX = renderedClip[0] / renderedClip[3];
    const float expectedTan5 = std::tan(math::degToRad(5.0f));
    if (!approx(renderedNdcX, expectedTan5, 1e-3f))
    {
        std::fprintf(stderr, "unexpected warped NDC X: got %.5f expected %.5f\n", renderedNdcX, expectedTan5);
        return false;
    }
    return true;
}

bool testApplyZoomOutToProjection()
{
    const Mat4 proj = makePerspectiveLH(math::degToRad(90.0f), 16.0f / 9.0f, 0.1f, 1000.0f);
    const Mat4 identityZero = math::applyZoomOutToProjection(proj, 0.0f);
    const Mat4 identityNeg = math::applyZoomOutToProjection(proj, -0.5f);
    if (!expectMatApprox(identityZero, proj, 1e-6f) || !expectMatApprox(identityNeg, proj, 1e-6f))
    {
        std::fprintf(stderr, "applyZoomOutToProjection should return proj unchanged for zoomOut <= 0\n");
        return false;
    }

    const Mat4 zoomed = math::applyZoomOutToProjection(proj, 1.0f);
    for (int i = 0; i < 16; ++i)
    {
        const float expected = (i == 0 || i == 5) ? (proj.m[i] * 0.5f) : proj.m[i];
        if (!approx(zoomed.m[i], expected, 1e-6f))
        {
            std::fprintf(stderr, "zoomed proj mismatch at [%d]: got %.5f expected %.5f\n", i, zoomed.m[i], expected);
            return false;
        }
    }

    const Mat4 view =
        math::buildWorldToView({ 0.0f, 0.0f, 0.0f }, { 1.0f, 0.0f, 0.0f }, { 0.0f, 1.0f, 0.0f }, { 0.0f, 0.0f, 1.0f });
    float buf[32] {};
    if (!math::buildLatewarpMatrixBuffer(buf, view, zoomed, view, proj))
    {
        std::fprintf(stderr, "buildLatewarpMatrixBuffer failed with zoomed-out target projection\n");
        return false;
    }
    Mat4 m {}, invM {};
    std::memcpy(m.m, buf, sizeof(float) * 16);
    std::memcpy(invM.m, buf + 16, sizeof(float) * 16);
    if (!expectMatApprox(math::mat4Mul(m, invM), math::mat4Identity(), 1e-3f))
    {
        std::fprintf(stderr, "zoomed M * invM != I\n");
        return false;
    }
    return true;
}

bool testApplyProjectionZoom()
{
    const Mat4 proj = makePerspectiveLH(math::degToRad(90.0f), 16.0f / 9.0f, 0.1f, 1000.0f);
    const Mat4 zoomedIn = math::applyProjectionZoom(proj, 0.10f, 0.0f);
    for (int i = 0; i < 16; ++i)
    {
        const float expected = (i == 0 || i == 5) ? (proj.m[i] * 1.10f) : proj.m[i];
        if (!approx(zoomedIn.m[i], expected, 1e-5f))
        {
            std::fprintf(stderr, "overscan proj mismatch at [%d]: got %.5f expected %.5f\n", i, zoomedIn.m[i],
                         expected);
            return false;
        }
    }

    const Mat4 cancelled = math::applyProjectionZoom(proj, 0.10f, 0.10f);
    if (!expectMatApprox(cancelled, proj, 1e-6f))
    {
        std::fprintf(stderr, "matching overscanZoomIn and debugZoomOut should cancel to proj\n");
        return false;
    }

    const Mat4 clamped = math::applyProjectionZoom(proj, 1.0f, 0.0f);
    if (!approx(clamped.m[0], proj.m[0] * 1.25f, 1e-5f) || !approx(clamped.m[5], proj.m[5] * 1.25f, 1e-5f))
    {
        std::fprintf(stderr, "overscanZoomIn upper clamp should cap scale at 1.25\n");
        return false;
    }

    const Mat4 view =
        math::buildWorldToView({ 0.0f, 0.0f, 0.0f }, { 1.0f, 0.0f, 0.0f }, { 0.0f, 1.0f, 0.0f }, { 0.0f, 0.0f, 1.0f });
    float buf[32] {};
    if (!math::buildLatewarpMatrixBuffer(buf, view, zoomedIn, view, proj))
    {
        std::fprintf(stderr, "buildLatewarpMatrixBuffer failed with overscan target projection\n");
        return false;
    }
    Mat4 m {}, invM {};
    std::memcpy(m.m, buf, sizeof(float) * 16);
    std::memcpy(invM.m, buf + 16, sizeof(float) * 16);
    if (!expectMatApprox(math::mat4Mul(m, invM), math::mat4Identity(), 1e-3f))
    {
        std::fprintf(stderr, "overscan M * invM != I\n");
        return false;
    }
    return true;
}

bool testViewSpaceProjection()
{
    // Reversed-Z finite far plane.
    const Mat4 revProj = math::buildPerspectiveProjection(math::degToRad(60.0f), 16.0f / 9.0f, 0.1f, 1000.0f, true);
    const float nearPt[4] = { 0.0f, 0.0f, 0.1f, 1.0f };
    const float farPt[4] = { 0.0f, 0.0f, 1000.0f, 1.0f };
    float clipNear[4] {}, clipFar[4] {};
    math::mat4TransformRowVec4(nearPt, revProj, clipNear);
    math::mat4TransformRowVec4(farPt, revProj, clipFar);
    if (!approx(clipNear[2] / clipNear[3], 1.0f, 1e-4f) || !approx(clipFar[2] / clipFar[3], 0.0f, 1e-4f))
    {
        std::fprintf(stderr, "reversed-Z near/far depth mapping failed\n");
        return false;
    }

    // Standard-Z finite far plane.
    const Mat4 stdProj = math::buildPerspectiveProjection(math::degToRad(60.0f), 16.0f / 9.0f, 0.1f, 1000.0f, false);
    math::mat4TransformRowVec4(nearPt, stdProj, clipNear);
    math::mat4TransformRowVec4(farPt, stdProj, clipFar);
    if (!approx(clipNear[2] / clipNear[3], 0.0f, 1e-4f) || !approx(clipFar[2] / clipFar[3], 1.0f, 1e-4f))
    {
        std::fprintf(stderr, "standard-Z near/far depth mapping failed\n");
        return false;
    }

    // View-space camera + Latewarp matrix buffer roundtrip.
    const CameraConstants cam =
        math::buildViewSpaceCamera(1u, math::degToRad(70.0f), 16.0f / 9.0f, 0.1f, 5000.0f, true);
    Vec3 r {}, u {}, f {};
    math::rotateCameraBasis(cam.right, cam.up, cam.fwd, math::degToRad(3.0f), math::degToRad(-1.0f), r, u, f);
    const Mat4 targetW2V = math::buildWorldToView({ 0.0f, 0.0f, 0.0f }, r, u, f);
    float buf[32] {};
    if (!math::buildLatewarpMatrixBuffer(buf, targetW2V, cam.viewToClip, cam.worldToView, cam.viewToClip))
    {
        std::fprintf(stderr, "buildLatewarpMatrixBuffer failed on view-space camera\n");
        return false;
    }
    Mat4 m {}, invM {};
    std::memcpy(m.m, buf, sizeof(float) * 16);
    std::memcpy(invM.m, buf + 16, sizeof(float) * 16);
    if (!expectMatApprox(math::mat4Mul(m, invM), math::mat4Identity(), 1e-3f))
    {
        std::fprintf(stderr, "view-space M * invM != I\n");
        return false;
    }
    return true;
}

bool testSteepPitchWorldUpAndZenithClamp()
{
    // 1. Y-up pitched +80 deg at yaw 30 deg and yaw 0 deg: +15 deg yaw must stay level and preserve elevation.
    const float p80 = math::degToRad(80.0f);
    for (float baseYawDeg : { 0.0f, 30.0f })
    {
        Vec3 r0 {}, u0 {}, f0 {};
        math::rotateCameraBasis({ 1.0f, 0.0f, 0.0f }, { 0.0f, 1.0f, 0.0f }, { 0.0f, 0.0f, 1.0f },
                                math::degToRad(baseYawDeg), p80, r0, u0, f0);
        Vec3 r1 {}, u1 {}, f1 {};
        math::rotateCameraBasis(r0, u0, f0, math::degToRad(15.0f), 0.0f, r1, u1, f1);
        if (std::fabs(r1.y) > 1e-4f || !approx(f1.y, std::sin(p80), 1e-4f))
        {
            std::fprintf(stderr, "Y-up +80 deg yaw failed (baseYaw=%.1f): r1.y=%.5f f1.y=%.5f expected %.5f\n",
                         baseYawDeg, r1.y, f1.y, std::sin(p80));
            return false;
        }
        float dYaw = 0.0f;
        float dPitch = 0.0f;
        math::extractCameraDeltaAngles(r0, u0, f0, r1, u1, f1, dYaw, dPitch);
        if (!approx(math::radToDeg(dYaw), 15.0f, 0.05f) || !approx(math::radToDeg(dPitch), 0.0f, 0.05f))
        {
            std::fprintf(stderr, "Y-up +80 deg extract failed (baseYaw=%.1f): yaw=%.4f pitch=%.4f\n", baseYawDeg,
                         math::radToDeg(dYaw), math::radToDeg(dPitch));
            return false;
        }
    }

    // 2. Z-up RH pitched +80 deg at yaw 30 deg: +15 deg yaw must stay level and preserve elevation.
    {
        Vec3 r0 {}, u0 {}, f0 {};
        math::rotateCameraBasis({ 0.0f, -1.0f, 0.0f }, { 0.0f, 0.0f, 1.0f }, { 1.0f, 0.0f, 0.0f },
                                math::degToRad(30.0f), p80, r0, u0, f0);
        Vec3 r1 {}, u1 {}, f1 {};
        math::rotateCameraBasis(r0, u0, f0, math::degToRad(15.0f), 0.0f, r1, u1, f1);
        if (std::fabs(r1.z) > 1e-4f || !approx(f1.z, std::sin(p80), 1e-4f))
        {
            std::fprintf(stderr, "Z-up +80 deg yaw failed: r1.z=%.5f f1.z=%.5f expected %.5f\n", r1.z, f1.z,
                         std::sin(p80));
            return false;
        }
        float dYaw = 0.0f;
        float dPitch = 0.0f;
        math::extractCameraDeltaAngles(r0, u0, f0, r1, u1, f1, dYaw, dPitch);
        if (!approx(math::radToDeg(dYaw), 15.0f, 0.05f) || !approx(math::radToDeg(dPitch), 0.0f, 0.05f))
        {
            std::fprintf(stderr, "Z-up +80 deg extract failed: yaw=%.4f pitch=%.4f\n", math::radToDeg(dYaw),
                         math::radToDeg(dPitch));
            return false;
        }
    }

    // 3. Zenith clamp: +85 deg camera pitched +10 deg clamps near +88 deg, -10 deg reaches +75 deg;
    //    already-steep +89.2 deg camera with 0 deg pitch stays at +89.2 deg.
    {
        const float p85 = math::degToRad(85.0f);
        const Vec3 r { 1.0f, 0.0f, 0.0f };
        const Vec3 f { 0.0f, std::sin(p85), std::cos(p85) };
        const Vec3 u { 0.0f, std::cos(p85), -std::sin(p85) };
        Vec3 rOut {}, uOut {}, fOut {};
        math::rotateCameraBasis(r, u, f, 0.0f, math::degToRad(10.0f), rOut, uOut, fOut);
        const float clampedDeg = math::radToDeg(std::asin(std::clamp(fOut.y, -1.0f, 1.0f)));
        if (uOut.y <= 0.02f || !approx(clampedDeg, 88.0f, 0.1f))
        {
            std::fprintf(stderr, "zenith clamp +85+10 failed: elev=%.3f uOut.y=%.5f\n", clampedDeg, uOut.y);
            return false;
        }

        math::rotateCameraBasis(r, u, f, 0.0f, math::degToRad(-10.0f), rOut, uOut, fOut);
        const float downDeg = math::radToDeg(std::asin(std::clamp(fOut.y, -1.0f, 1.0f)));
        if (!approx(downDeg, 75.0f, 0.1f))
        {
            std::fprintf(stderr, "zenith pitch down +85-10 failed: elev=%.3f expected 75.0\n", downDeg);
            return false;
        }

        const Vec3 yHint { 0.0f, 1.0f, 0.0f };
        const float p892 = math::degToRad(89.2f);
        const Vec3 fSteep { 0.0f, std::sin(p892), std::cos(p892) };
        const Vec3 uSteep { 0.0f, std::cos(p892), -std::sin(p892) };
        math::rotateCameraBasis(r, uSteep, fSteep, 0.0f, 0.0f, rOut, uOut, fOut, &yHint);
        const float stayDeg = math::radToDeg(std::asin(std::clamp(fOut.y, -1.0f, 1.0f)));
        if (!approx(stayDeg, 89.2f, 0.05f))
        {
            std::fprintf(stderr, "steep +89.2 deg zero-pitch changed elevation: got %.3f\n", stayDeg);
            return false;
        }
    }

    // 4. Simultaneous yaw + pitch roundtrip at +60 deg (Y-up LH, Z-up RH) and -60 deg (Y-up LH with hint).
    {
        Vec3 r0 {}, u0 {}, f0 {}, r1 {}, u1 {}, f1 {};
        float dYaw = 0.0f;
        float dPitch = 0.0f;
        math::rotateCameraBasis({ 1.0f, 0.0f, 0.0f }, { 0.0f, 1.0f, 0.0f }, { 0.0f, 0.0f, 1.0f }, 0.0f,
                                math::degToRad(60.0f), r0, u0, f0);
        math::rotateCameraBasis(r0, u0, f0, math::degToRad(8.0f), math::degToRad(5.0f), r1, u1, f1);
        math::extractCameraDeltaAngles(r0, u0, f0, r1, u1, f1, dYaw, dPitch);
        if (!approx(math::radToDeg(dYaw), 8.0f, 0.05f) || !approx(math::radToDeg(dPitch), 5.0f, 0.05f))
        {
            std::fprintf(stderr, "Y-up +60 deg roundtrip failed: (%.4f, %.4f)\n", math::radToDeg(dYaw),
                         math::radToDeg(dPitch));
            return false;
        }

        math::rotateCameraBasis({ 0.0f, -1.0f, 0.0f }, { 0.0f, 0.0f, 1.0f }, { 1.0f, 0.0f, 0.0f }, 0.0f,
                                math::degToRad(60.0f), r0, u0, f0);
        math::rotateCameraBasis(r0, u0, f0, math::degToRad(8.0f), math::degToRad(5.0f), r1, u1, f1);
        math::extractCameraDeltaAngles(r0, u0, f0, r1, u1, f1, dYaw, dPitch);
        if (!approx(math::radToDeg(dYaw), 8.0f, 0.05f) || !approx(math::radToDeg(dPitch), 5.0f, 0.05f))
        {
            std::fprintf(stderr, "Z-up +60 deg roundtrip failed: (%.4f, %.4f)\n", math::radToDeg(dYaw),
                         math::radToDeg(dPitch));
            return false;
        }

        const Vec3 yHint { 0.0f, 1.0f, 0.0f };
        math::rotateCameraBasis({ 1.0f, 0.0f, 0.0f }, { 0.0f, 1.0f, 0.0f }, { 0.0f, 0.0f, 1.0f }, 0.0f,
                                math::degToRad(-60.0f), r0, u0, f0, &yHint);
        math::rotateCameraBasis(r0, u0, f0, math::degToRad(8.0f), math::degToRad(5.0f), r1, u1, f1, &yHint);
        math::extractCameraDeltaAngles(r0, u0, f0, r1, u1, f1, dYaw, dPitch, &yHint);
        if (!approx(math::radToDeg(dYaw), 8.0f, 0.05f) || !approx(math::radToDeg(dPitch), 5.0f, 0.05f))
        {
            std::fprintf(stderr, "Y-up -60 deg roundtrip failed: (%.4f, %.4f)\n", math::radToDeg(dYaw),
                         math::radToDeg(dPitch));
            return false;
        }
    }
    return true;
}

bool testComputeMirrorPadLayout()
{
    const math::MirrorPadLayout perf4k = math::computeMirrorPadLayout(3840u, 2160u, 8u, 1920u, 1080u);
    if (perf4k.paddedW != 3856u || perf4k.paddedH != 2176u || perf4k.paddedDepthW != 1928u ||
        perf4k.paddedDepthH != 1088u || !approx(perf4k.scaleX, 3856.0f / 3840.0f, 1e-6f) ||
        !approx(perf4k.scaleX * perf4k.invScaleX, 1.0f, 1e-5f) ||
        !approx(perf4k.scaleY * perf4k.invScaleY, 1.0f, 1e-5f))
    {
        std::fprintf(stderr, "4K DLSS-P mirror pad layout mismatch: color=(%u,%u) depth=(%u,%u) scale=(%.6f,%.6f)\n",
                     perf4k.paddedW, perf4k.paddedH, perf4k.paddedDepthW, perf4k.paddedDepthH, perf4k.scaleX,
                     perf4k.scaleY);
        return false;
    }

    const math::MirrorPadLayout qual1440 = math::computeMirrorPadLayout(2560u, 1440u, 8u, 1707u, 960u);
    if (qual1440.paddedW != 2576u || qual1440.paddedH != 1456u || qual1440.paddedDepthW <= 1707u ||
        qual1440.paddedDepthH <= 960u || !approx(qual1440.scaleX, 2576.0f / 2560.0f, 1e-6f) ||
        !approx(qual1440.scaleY, 1456.0f / 1440.0f, 1e-6f))
    {
        std::fprintf(stderr, "1440p DLSS-Q mirror pad layout mismatch: color=(%u,%u) depth=(%u,%u)\n", qual1440.paddedW,
                     qual1440.paddedH, qual1440.paddedDepthW, qual1440.paddedDepthH);
        return false;
    }

    const math::MirrorPadLayout zero = math::computeMirrorPadLayout(0u, 1080u, 8u, 1920u, 1080u);
    if (zero.paddedW != 0u || zero.paddedH != 0u || zero.paddedDepthW != 0u || zero.paddedDepthH != 0u ||
        !approx(zero.scaleX, 1.0f, 1e-6f) || !approx(zero.invScaleY, 1.0f, 1e-6f))
    {
        std::fprintf(stderr, "zero mirror pad layout mismatch\n");
        return false;
    }
    return true;
}

bool testOrbitEyeOffsetKeepsPivotFixed()
{
    const Vec3 zero { 0.0f, 0.0f, 0.0f };
    const Vec3 r0 { 1.0f, 0.0f, 0.0f };
    const Vec3 u0 { 0.0f, 1.0f, 0.0f };
    const Vec3 f0 { 0.0f, 0.0f, 1.0f };

    const Vec3 zeroOff = math::computeOrbitEyeOffset(f0, { 0.5f, 0.0f, 0.866f }, 0.0f);
    const Vec3 negOff = math::computeOrbitEyeOffset(f0, { 0.5f, 0.0f, 0.866f }, -2.0f);
    if (!approx(zeroOff.x, 0.0f, 1e-6f) || !approx(zeroOff.y, 0.0f, 1e-6f) || !approx(zeroOff.z, 0.0f, 1e-6f) ||
        !approx(negOff.x, 0.0f, 1e-6f) || !approx(negOff.y, 0.0f, 1e-6f) || !approx(negOff.z, 0.0f, 1e-6f))
    {
        std::fprintf(stderr, "computeOrbitEyeOffset should return zero for non-positive orbitMeters\n");
        return false;
    }

    constexpr float kOrbitDist = 3.0f;
    Vec3 r1 {}, u1 {}, f1 {};
    math::rotateCameraBasis(r0, u0, f0, math::degToRad(14.0f), math::degToRad(-7.0f), r1, u1, f1);
    const Vec3 targetPos = math::computeOrbitEyeOffset(f0, f1, kOrbitDist);
    const Mat4 renderedW2V = math::buildWorldToView(zero, r0, u0, f0);
    const Mat4 targetW2V = math::buildWorldToView(targetPos, r1, u1, f1);

    const Vec3 f0Unit = math::vec3Normalize(f0);
    const float pivotWorld[4] = { f0Unit.x * kOrbitDist, f0Unit.y * kOrbitDist, f0Unit.z * kOrbitDist, 1.0f };
    float pRendered[4] {};
    float pTarget[4] {};
    math::mat4TransformRowVec4(pivotWorld, renderedW2V, pRendered);
    math::mat4TransformRowVec4(pivotWorld, targetW2V, pTarget);

    if (!approx(pRendered[0], 0.0f, 1e-4f) || !approx(pRendered[1], 0.0f, 1e-4f) ||
        !approx(pRendered[2], kOrbitDist, 1e-4f) || !approx(pTarget[0], 0.0f, 1e-4f) ||
        !approx(pTarget[1], 0.0f, 1e-4f) || !approx(pTarget[2], kOrbitDist, 1e-4f))
    {
        std::fprintf(stderr, "orbit pivot moved in view space: rendered=(%.4f,%.4f,%.4f) target=(%.4f,%.4f,%.4f)\n",
                     pRendered[0], pRendered[1], pRendered[2], pTarget[0], pTarget[1], pTarget[2]);
        return false;
    }
    return true;
}

bool testEdgeBudgetAngleDeg()
{
    const float nanVal = std::nanf("");
    const float infVal = INFINITY;
    if (math::edgeBudgetAngleDeg(0.0f, 0.06f) != 0.0f || math::edgeBudgetAngleDeg(-1.0f, 0.06f) != 0.0f ||
        math::edgeBudgetAngleDeg(1.0f, 0.0f) != 0.0f || math::edgeBudgetAngleDeg(1.0f, -0.1f) != 0.0f ||
        math::edgeBudgetAngleDeg(nanVal, 0.06f) != 0.0f || math::edgeBudgetAngleDeg(infVal, 0.06f) != 0.0f ||
        math::edgeBudgetAngleDeg(1.0f, nanVal) != 0.0f)
    {
        std::fprintf(stderr, "edgeBudgetAngleDeg should return 0 for invalid or non-positive inputs\n");
        return false;
    }

    const float tanY = std::tan(math::degToRad(70.0f) * 0.5f);
    const float tanX = tanY * (16.0f / 9.0f);
    const float budget06 = (std::min) (math::edgeBudgetAngleDeg(tanX, 0.06f), math::edgeBudgetAngleDeg(tanY, 0.06f));
    if (budget06 < 3.0f || budget06 > 3.8f)
    {
        std::fprintf(stderr, "70 deg vFOV 16:9 edge budget at 0.06 out of [3.0, 3.8]: got %.4f\n", budget06);
        return false;
    }

    // Exact geometric invariant: rotating by edgeBudgetAngleDeg(t, e) moves the edge ray atan(t)
    // inward to atan(t * (1 - 2*e)).
    const float exactY06 = math::radToDeg(std::atan(tanY) - std::atan(tanY * (1.0f - 2.0f * 0.06f)));
    if (!approx(math::edgeBudgetAngleDeg(tanY, 0.06f), exactY06, 1e-4f))
    {
        std::fprintf(stderr, "edgeBudgetAngleDeg exact atan mismatch: got %.5f expected %.5f\n",
                     math::edgeBudgetAngleDeg(tanY, 0.06f), exactY06);
        return false;
    }

    // At e = 0.5 (half the viewport exposed), the exact angle equals half the FOV.
    if (!approx(math::edgeBudgetAngleDeg(tanY, 0.5f), 35.0f, 1e-4f))
    {
        std::fprintf(stderr, "edgeBudgetAngleDeg(tan(35 deg), 0.5) should equal 35 deg, got %.5f\n",
                     math::edgeBudgetAngleDeg(tanY, 0.5f));
        return false;
    }

    // Perspective convexity: doubling edgeFraction from 0.06 to 0.12 yields slightly more than 2x angle.
    const float budget12 = (std::min) (math::edgeBudgetAngleDeg(tanX, 0.12f), math::edgeBudgetAngleDeg(tanY, 0.12f));
    const float exactY12 = math::radToDeg(std::atan(tanY) - std::atan(tanY * (1.0f - 2.0f * 0.12f)));
    if (!approx(budget12, exactY12, 1e-4f) || !(budget12 > budget06 * 2.0f))
    {
        std::fprintf(stderr, "edgeBudgetAngleDeg 0.12 mismatch: 0.06=%.4f 0.12=%.4f expected=%.4f\n", budget06,
                     budget12, exactY12);
        return false;
    }
    return true;
}

bool testSteepPitchInferWorldUpAmbiguity()
{
    // Y-up pitched -60 deg down facing +Z: r=(1,0,0), u=(0,0.5,0.866) must NOT be misclassified as Z-up.
    const float pNeg60 = math::degToRad(-60.0f);
    const Vec3 rY { 1.0f, 0.0f, 0.0f };
    const Vec3 uY { 0.0f, std::cos(pNeg60), -std::sin(pNeg60) };
    Vec3 wu {};
    if (math::inferWorldUp(rY, uY, wu, nullptr))
    {
        std::fprintf(stderr, "Y-up -60 deg without hint should fall back to local frame, got (%.2f,%.2f,%.2f)\n", wu.x,
                     wu.y, wu.z);
        return false;
    }
    const Vec3 yHint { 0.0f, 1.0f, 0.0f };
    if (!math::inferWorldUp(rY, uY, wu, &yHint) || !approx(wu.y, 1.0f, 1e-4f))
    {
        std::fprintf(stderr, "Y-up -60 deg with Y-up hint should return (0,1,0)\n");
        return false;
    }

    // Z-up pitched -60 deg down facing +Y: r=(1,0,0), u=(0,0.866,0.5) must NOT be misclassified as Y-up.
    const Vec3 rZ { 1.0f, 0.0f, 0.0f };
    const Vec3 uZ { 0.0f, -std::sin(pNeg60), std::cos(pNeg60) };
    if (math::inferWorldUp(rZ, uZ, wu, nullptr))
    {
        std::fprintf(stderr, "Z-up -60 deg without hint should fall back to local frame, got (%.2f,%.2f,%.2f)\n", wu.x,
                     wu.y, wu.z);
        return false;
    }
    const Vec3 zHint { 0.0f, 0.0f, 1.0f };
    if (!math::inferWorldUp(rZ, uZ, wu, &zHint) || !approx(wu.z, 1.0f, 1e-4f))
    {
        std::fprintf(stderr, "Z-up -60 deg with Z-up hint should return (0,0,1)\n");
        return false;
    }

    // Moderate -10 deg look-down in Y-up still resolves unambiguously to Y-up without a hint.
    const float pNeg10 = math::degToRad(-10.0f);
    const Vec3 uMod { 0.0f, std::cos(pNeg10), -std::sin(pNeg10) };
    if (!math::inferWorldUp(rY, uMod, wu, nullptr) || !approx(wu.y, 1.0f, 1e-4f))
    {
        std::fprintf(stderr, "Y-up -10 deg without hint should still infer (0,1,0)\n");
        return false;
    }
    return true;
}

bool testOffAxisOrbitEyeOffset()
{
    const Vec3 zero { 0.0f, 0.0f, 0.0f };
    const Vec3 r0 { 1.0f, 0.0f, 0.0f };
    const Vec3 u0 { 0.0f, 1.0f, 0.0f };
    const Vec3 f0 { 0.0f, 0.0f, 1.0f };

    constexpr float kOrbitDist = 2.8f;
    for (float kLateral : { 0.65f, -0.55f })
    {
        Vec3 r1 {}, u1 {}, f1 {};
        math::rotateCameraBasis(r0, u0, f0, math::degToRad(14.0f), math::degToRad(-7.0f), r1, u1, f1);
        const Vec3 targetPos = math::computeOrbitEyeOffset(f0, f1, kOrbitDist, r0, r1, kLateral);
        const Mat4 renderedW2V = math::buildWorldToView(zero, r0, u0, f0);
        const Mat4 targetW2V = math::buildWorldToView(targetPos, r1, u1, f1);

        const float pivotWorld[4] = {
            f0.x * kOrbitDist + r0.x * kLateral,
            f0.y * kOrbitDist + r0.y * kLateral,
            f0.z * kOrbitDist + r0.z * kLateral,
            1.0f,
        };
        float pRendered[4] {};
        float pTarget[4] {};
        math::mat4TransformRowVec4(pivotWorld, renderedW2V, pRendered);
        math::mat4TransformRowVec4(pivotWorld, targetW2V, pTarget);

        if (!approx(pRendered[0], kLateral, 1e-4f) || !approx(pRendered[1], 0.0f, 1e-4f) ||
            !approx(pRendered[2], kOrbitDist, 1e-4f) || !approx(pTarget[0], kLateral, 1e-4f) ||
            !approx(pTarget[1], 0.0f, 1e-4f) || !approx(pTarget[2], kOrbitDist, 1e-4f))
        {
            std::fprintf(stderr,
                         "off-axis orbit pivot moved (lat=%.2f): rendered=(%.4f,%.4f,%.4f) target=(%.4f,%.4f,%.4f)\n",
                         kLateral, pRendered[0], pRendered[1], pRendered[2], pTarget[0], pTarget[1], pTarget[2]);
            return false;
        }
    }

    // 3-arg call site matches 6-arg call with lateralMeters=0 and zero right vectors safely ignore lateralMeters.
    Vec3 r1 {}, u1 {}, f1 {};
    math::rotateCameraBasis(r0, u0, f0, math::degToRad(10.0f), 0.0f, r1, u1, f1);
    const Vec3 a3 = math::computeOrbitEyeOffset(f0, f1, kOrbitDist);
    const Vec3 a6Zero = math::computeOrbitEyeOffset(f0, f1, kOrbitDist, r0, r1, 0.0f);
    const Vec3 a6NoRight = math::computeOrbitEyeOffset(f0, f1, kOrbitDist, zero, zero, 0.65f);
    if (!approx(a3.x, a6Zero.x, 1e-6f) || !approx(a3.y, a6Zero.y, 1e-6f) || !approx(a3.z, a6Zero.z, 1e-6f) ||
        !approx(a3.x, a6NoRight.x, 1e-6f) || !approx(a3.y, a6NoRight.y, 1e-6f) || !approx(a3.z, a6NoRight.z, 1e-6f))
    {
        std::fprintf(stderr, "computeOrbitEyeOffset 3-arg / zero-right compatibility mismatch\n");
        return false;
    }
    return true;
}

bool testRightHandedViewSpaceProjection()
{
    const Mat4 projLH = makePerspectiveLH(math::degToRad(90.0f), 1.0f, 0.1f, 1000.0f);
    const Mat4 projRH = makePerspectiveRH(math::degToRad(90.0f), 1.0f, 0.1f, 1000.0f);
    Mat4 nanProj = projRH;
    nanProj.m[11] = std::nanf("");
    if (math::isRightHandedViewToClip(projLH) || !math::isRightHandedViewToClip(projRH) ||
        math::isRightHandedViewToClip(math::mat4Identity()) || math::isRightHandedViewToClip(nanProj))
    {
        std::fprintf(stderr, "isRightHandedViewToClip classification failed\n");
        return false;
    }

    const Vec3 pos { 2.0f, 1.0f, -3.0f };
    const Vec3 r0 { 1.0f, 0.0f, 0.0f };
    const Vec3 u0 { 0.0f, 1.0f, 0.0f };
    const Vec3 f0 { 0.0f, 0.0f, 1.0f };

    // Rotate camera +10 deg yaw right and +10 deg pitch up.
    Vec3 rT {}, uT {}, fT {};
    math::rotateCameraBasis(r0, u0, f0, math::degToRad(10.0f), math::degToRad(10.0f), rT, uT, fT);

    const Mat4 viewRenderedLH = math::buildWorldToView(pos, r0, u0, f0, false);
    const Mat4 viewTargetLH = math::buildWorldToView(pos, rT, uT, fT, false);
    const Mat4 viewRenderedRH = math::buildWorldToView(pos, r0, u0, f0, true);
    const Mat4 viewTargetRH = math::buildWorldToView(pos, rT, uT, fT, true);

    // Point 10m in front of camera must project to NDC (0,0) with positive w_clip in rendered RH view,
    // and shift to negative NDC X & Y in target RH view (matching LH sign and magnitude!).
    const float worldPt[4] = { pos.x + 10.0f * f0.x, pos.y + 10.0f * f0.y, pos.z + 10.0f * f0.z, 1.0f };
    float clipLH[4] {}, clipRH[4] {};
    math::mat4TransformRowVec4(worldPt, math::mat4Mul(viewTargetLH, projLH), clipLH);
    math::mat4TransformRowVec4(worldPt, math::mat4Mul(viewTargetRH, projRH), clipRH);
    if (clipRH[3] <= 0.0f || !approx(clipRH[0] / clipRH[3], clipLH[0] / clipLH[3], 1e-4f) ||
        !approx(clipRH[1] / clipRH[3], clipLH[1] / clipLH[3], 1e-4f))
    {
        std::fprintf(stderr, "RH projection inverted or mismatched LH: RH=(%.4f,%.4f,w=%.3f) LH=(%.4f,%.4f)\n",
                     clipRH[0] / clipRH[3], clipRH[1] / clipRH[3], clipRH[3], clipLH[0] / clipLH[3],
                     clipLH[1] / clipLH[3]);
        return false;
    }

    // Latewarp matrix buffer for RH must warp target center to the exact same rendered NDC as LH.
    float bufLH[32] {}, bufRH[32] {};
    if (!math::buildLatewarpMatrixBuffer(bufLH, viewTargetLH, projLH, viewRenderedLH, projLH) ||
        !math::buildLatewarpMatrixBuffer(bufRH, viewTargetRH, projRH, viewRenderedRH, projRH))
    {
        std::fprintf(stderr, "buildLatewarpMatrixBuffer failed on RH projection\n");
        return false;
    }
    Mat4 mLH {}, mRH {};
    std::memcpy(mLH.m, bufLH, sizeof(float) * 16);
    std::memcpy(mRH.m, bufRH, sizeof(float) * 16);
    const float targetCenter[4] = { 0.0f, 0.0f, 0.5f, 1.0f };
    float warpedLH[4] {}, warpedRH[4] {};
    math::mat4TransformRowVec4(targetCenter, mLH, warpedLH);
    math::mat4TransformRowVec4(targetCenter, mRH, warpedRH);
    if (!approx(warpedRH[0] / warpedRH[3], warpedLH[0] / warpedLH[3], 1e-4f) ||
        !approx(warpedRH[1] / warpedRH[3], warpedLH[1] / warpedLH[3], 1e-4f))
    {
        std::fprintf(stderr, "RH Latewarp matrix warped opposite/wrong NDC: RH=(%.4f,%.4f) LH=(%.4f,%.4f)\n",
                     warpedRH[0] / warpedRH[3], warpedRH[1] / warpedRH[3], warpedLH[0] / warpedLH[3],
                     warpedLH[1] / warpedLH[3]);
        return false;
    }

    // Orbit eye offset keeps 3rd-person pivot fixed in NDC under RH view space too.
    constexpr float kOrbit = 3.0f;
    constexpr float kLat = -0.7f;
    const Vec3 orbitOff = math::computeOrbitEyeOffset(f0, fT, kOrbit, r0, rT, kLat);
    const Mat4 orbitTargetRH = math::buildWorldToView(math::vec3Add(pos, orbitOff), rT, uT, fT, true);
    const float pivotWorld[4] = {
        pos.x + kOrbit * f0.x + kLat * r0.x,
        pos.y + kOrbit * f0.y + kLat * r0.y,
        pos.z + kOrbit * f0.z + kLat * r0.z,
        1.0f,
    };
    float pivRend[4] {}, pivTarg[4] {};
    math::mat4TransformRowVec4(pivotWorld, math::mat4Mul(viewRenderedRH, projRH), pivRend);
    math::mat4TransformRowVec4(pivotWorld, math::mat4Mul(orbitTargetRH, projRH), pivTarg);
    if (!approx(pivRend[0] / pivRend[3], pivTarg[0] / pivTarg[3], 1e-4f) ||
        !approx(pivRend[1] / pivRend[3], pivTarg[1] / pivTarg[3], 1e-4f))
    {
        std::fprintf(stderr, "RH orbit pivot moved in NDC: rend=(%.4f,%.4f) targ=(%.4f,%.4f)\n",
                     pivRend[0] / pivRend[3], pivRend[1] / pivRend[3], pivTarg[0] / pivTarg[3],
                     pivTarg[1] / pivTarg[3]);
        return false;
    }
    return true;
}

bool testApplyProjectionZoomOffAxisAndJitter()
{
    for (bool rh : { false, true })
    {
        Mat4 proj = rh ? makePerspectiveRH(math::degToRad(80.0f), 16.0f / 9.0f, 0.1f, 1000.0f)
                       : makePerspectiveLH(math::degToRad(80.0f), 16.0f / 9.0f, 0.1f, 1000.0f);
        proj.m[8] = 0.04f;
        proj.m[9] = -0.03f;

        const Mat4 zoomed = math::applyProjectionZoom(proj, 0.15f, 0.0f);
        if (!approx(zoomed.m[0], proj.m[0] * 1.15f, 1e-5f) || !approx(zoomed.m[5], proj.m[5] * 1.15f, 1e-5f) ||
            !approx(zoomed.m[8], proj.m[8] * 1.15f, 1e-5f) || !approx(zoomed.m[9], proj.m[9] * 1.15f, 1e-5f))
        {
            std::fprintf(stderr, "applyProjectionZoom did not scale m[8]/m[9] (rh=%d)\n", rh ? 1 : 0);
            return false;
        }

        // Target NDC (0,0) must map to rendered NDC (0,0) with zero off-axis drift.
        const Mat4 view = math::buildWorldToView({ 0.0f, 0.0f, 0.0f }, { 1.0f, 0.0f, 0.0f }, { 0.0f, 1.0f, 0.0f },
                                                 { 0.0f, 0.0f, 1.0f }, rh);
        float buf[32] {};
        if (!math::buildLatewarpMatrixBuffer(buf, view, zoomed, view, proj))
        {
            std::fprintf(stderr, "buildLatewarpMatrixBuffer failed on off-axis zoomed proj (rh=%d)\n", rh ? 1 : 0);
            return false;
        }
        Mat4 m {};
        std::memcpy(m.m, buf, sizeof(float) * 16);
        const float center[4] = { 0.0f, 0.0f, 0.5f, 1.0f };
        float out[4] {};
        math::mat4TransformRowVec4(center, m, out);
        if (!approx(out[0] / out[3], 0.0f, 1e-4f) || !approx(out[1] / out[3], 0.0f, 1e-4f))
        {
            std::fprintf(stderr, "off-axis zoomed proj shifted center NDC to (%.5f, %.5f) (rh=%d)\n", out[0] / out[3],
                         out[1] / out[3], rh ? 1 : 0);
            return false;
        }
    }
    return true;
}

bool testLatewarpMatrixBufferFp64InfiniteReversedZ()
{
    const Vec3 pos { 0.0f, 0.0f, 0.0f };
    const Vec3 r0 { 1.0f, 0.0f, 0.0f };
    const Vec3 u0 { 0.0f, 1.0f, 0.0f };
    const Vec3 f0 { 0.0f, 0.0f, 1.0f };
    Vec3 rT {}, uT {}, fT {};
    math::rotateCameraBasis(r0, u0, f0, math::degToRad(12.0f), math::degToRad(-6.0f), rT, uT, fT);

    // Infinite reversed-Z (near = 0.01, far = inf) and extreme finite reversed-Z (0.01 -> 1e6).
    const Mat4 infRevLH = math::buildPerspectiveProjection(math::degToRad(90.0f), 16.0f / 9.0f, 0.01f, INFINITY, true);
    Mat4 infRevRH = infRevLH;
    infRevRH.m[11] = -1.0f;

    const Mat4 extremeFinLH = makePerspectiveLH(math::degToRad(90.0f), 16.0f / 9.0f, 0.01f, 1e6f);

    struct Case
    {
        const char* name;
        Mat4 proj;
        bool rh;
    };
    const Case cases[] = {
        { "infRevLH", infRevLH, false },
        { "infRevRH", infRevRH, true },
        { "extremeFinLH", extremeFinLH, false },
    };

    for (const Case& c : cases)
    {
        const Mat4 w2vR = math::buildWorldToView(pos, r0, u0, f0, c.rh);
        const Mat4 w2vT = math::buildWorldToView(pos, rT, uT, fT, c.rh);
        float buf[32] {};
        if (!math::buildLatewarpMatrixBuffer(buf, w2vT, c.proj, w2vR, c.proj))
        {
            std::fprintf(stderr, "FP64 buildLatewarpMatrixBuffer failed for %s\n", c.name);
            return false;
        }
        Mat4 m {}, invM {};
        std::memcpy(m.m, buf, sizeof(float) * 16);
        std::memcpy(invM.m, buf + 16, sizeof(float) * 16);
        if (!expectMatApprox(math::mat4Mul(m, invM), math::mat4Identity(), 2e-5f) ||
            !expectMatApprox(math::mat4Mul(invM, m), math::mat4Identity(), 2e-5f))
        {
            std::fprintf(stderr, "FP64 M * invM accuracy regression on %s\n", c.name);
            return false;
        }
        // Reproject a very far reversed-Z point (ndcZ = 1e-5, ~1 km with near=0.01) round-trip.
        const float pt[4] = { 0.25f, -0.15f, 1e-5f, 1.0f };
        float fwd[4] {}, back[4] {};
        math::mat4TransformRowVec4(pt, m, fwd);
        math::mat4TransformRowVec4(fwd, invM, back);
        if (!approx(back[0] / back[3], pt[0], 1e-5f) || !approx(back[1] / back[3], pt[1], 1e-5f) ||
            !approx(back[2] / back[3], pt[2], 1e-5f))
        {
            std::fprintf(stderr, "FP64 far reversed-Z roundtrip drifted on %s\n", c.name);
            return false;
        }
    }
    return true;
}

bool testSo3LogExpRoundtripAndSingularities()
{
    const auto testAxisAngle = [](const Vec3& axisRaw, float angleRad, const char* label, float tol) -> bool
    {
        const Vec3 axis = math::vec3Normalize(axisRaw);
        const float omegaIn[3] = { axis.x * angleRad, axis.y * angleRad, axis.z * angleRad };
        float R[9] {};
        math::so3Exp(omegaIn, R);

        // Verify R is orthonormal with det == +1.
        for (int r = 0; r < 3; ++r)
        {
            const float len2 = R[r * 3 + 0] * R[r * 3 + 0] + R[r * 3 + 1] * R[r * 3 + 1] + R[r * 3 + 2] * R[r * 3 + 2];
            if (!approx(len2, 1.0f, 1e-5f))
            {
                std::fprintf(stderr, "so3Exp non-unit row %d for %s (len2=%.7f)\n", r, label, len2);
                return false;
            }
        }
        const float det = R[0] * (R[4] * R[8] - R[5] * R[7]) - R[1] * (R[3] * R[8] - R[5] * R[6]) +
                          R[2] * (R[3] * R[7] - R[4] * R[6]);
        if (!approx(det, 1.0f, 1e-5f))
        {
            std::fprintf(stderr, "so3Exp det != 1 for %s (det=%.7f)\n", label, det);
            return false;
        }

        // Verify exp(log(R)) == R (sign-invariant for theta == pi).
        float omegaOut[3] {};
        math::so3Log(R, omegaOut);
        float Rback[9] {};
        math::so3Exp(omegaOut, Rback);
        for (int i = 0; i < 9; ++i)
        {
            if (!approx(Rback[i], R[i], tol))
            {
                std::fprintf(stderr, "so3 exp(log(R)) mismatch for %s at [%d]: %.6f vs %.6f\n", label, i, Rback[i],
                             R[i]);
                return false;
            }
        }

        const float gotAngle =
            std::sqrt(omegaOut[0] * omegaOut[0] + omegaOut[1] * omegaOut[1] + omegaOut[2] * omegaOut[2]);
        if (!approx(gotAngle, angleRad, tol))
        {
            std::fprintf(stderr, "so3Log angle mismatch for %s: got %.6f expected %.6f\n", label, gotAngle, angleRad);
            return false;
        }
        return true;
    };

    if (!testAxisAngle({ 1.0f, 0.0f, 0.0f }, 0.0f, "0 rad", 1e-6f))
        return false;
    if (!testAxisAngle({ 0.3f, -0.7f, 0.6f }, 1e-6f, "1e-6 rad", 1e-5f))
        return false;
    if (!testAxisAngle({ 0.2f, 0.9f, -0.4f }, math::degToRad(15.0f), "15 deg", 1e-5f))
        return false;
    if (!testAxisAngle({ -0.5f, 0.5f, 0.7071f }, math::degToRad(90.0f), "90 deg", 1e-5f))
        return false;
    if (!testAxisAngle({ 0.1f, -0.95f, 0.3f }, math::degToRad(179.9f), "179.9 deg", 1e-4f))
        return false;
    if (!testAxisAngle({ 1.0f, 0.0f, 0.0f }, math::kPi, "180 deg X", 1e-4f))
        return false;
    if (!testAxisAngle({ 0.0f, 1.0f, 0.0f }, math::kPi, "180 deg Y", 1e-4f))
        return false;
    if (!testAxisAngle({ 0.0f, 0.0f, 1.0f }, math::kPi, "180 deg Z", 1e-4f))
        return false;
    if (!testAxisAngle({ 0.577f, -0.577f, 0.577f }, math::kPi, "180 deg diag", 1e-4f))
        return false;
    return true;
}

bool testRolledCameraExtractDeltaAndComposeSO3()
{
    // 1. Rolled camera pitch extraction: bank camera 30 deg around fwd so inferWorldUp falls back to local frame.
    //    Apply a pure diagonal turn of yaw=20 deg, pitch=20 deg (constructed via pitch-then-yaw in local frame
    //    so dot(cf, pu) == sin(20 deg) exactly).
    const float bankRad = math::degToRad(30.0f);
    const Vec3 pr { std::cos(bankRad), std::sin(bankRad), 0.0f };
    const Vec3 pu { -std::sin(bankRad), std::cos(bankRad), 0.0f };
    const Vec3 pf { 0.0f, 0.0f, 1.0f };

    const float pRad = math::degToRad(20.0f);
    const float yRad = math::degToRad(20.0f);
    const Vec3 cf = math::vec3Normalize(math::vec3Add(
        math::vec3Add(math::vec3Scale(pr, std::sin(yRad) * std::cos(pRad)), math::vec3Scale(pu, std::sin(pRad))),
        math::vec3Scale(pf, std::cos(yRad) * std::cos(pRad))));
    const Vec3 cr =
        math::vec3Normalize(math::vec3Sub(math::vec3Scale(pr, std::cos(yRad)), math::vec3Scale(pf, std::sin(yRad))));
    const Vec3 cu = math::vec3Normalize(math::vec3Cross(cf, cr));

    float outYaw = 0.0f;
    float outPitch = 0.0f;
    math::extractCameraDeltaAngles(pr, pu, pf, cr, cu, cf, outYaw, outPitch);
    if (!approx(math::radToDeg(outPitch), 20.0f, 0.05f))
    {
        std::fprintf(stderr, "rolled extractCameraDeltaAngles pitch distorted: got %.4f deg expected 20.0 deg\n",
                     math::radToDeg(outPitch));
        return false;
    }

    // 2. composeScaledRotationSO3 preserves exact 3-DOF roll across LH and RH view spaces,
    //    keeps translation row intact, and respects maxAngleDeg geodesic cap.
    for (bool rh : { false, true })
    {
        const Vec3 pos { 5.0f, -2.0f, 8.0f };
        const Mat4 w2v0 =
            math::buildWorldToView(pos, { 1.0f, 0.0f, 0.0f }, { 0.0f, 1.0f, 0.0f }, { 0.0f, 0.0f, 1.0f }, rh);
        // Lean camera 24 deg roll + 10 deg yaw.
        const float r24 = math::degToRad(24.0f);
        const float y10 = math::degToRad(10.0f);
        Vec3 r1 { std::cos(r24), std::sin(r24), 0.0f };
        Vec3 u1 { -std::sin(r24), std::cos(r24), 0.0f };
        Vec3 f1 { 0.0f, 0.0f, 1.0f };
        Vec3 rT {}, uT {}, fT {};
        math::rotateCameraBasis(r1, u1, f1, y10, 0.0f, rT, uT, fT);
        const Mat4 w2v1 = math::buildWorldToView(pos, rT, uT, fT, rh);

        Mat4 halfW2V {};
        if (!math::composeScaledRotationSO3(w2v0, w2v1, 0.5f, 45.0f, halfW2V))
        {
            std::fprintf(stderr, "composeScaledRotationSO3 failed (rh=%d)\n", rh ? 1 : 0);
            return false;
        }
        // Translation row must stay identical to w2v0.
        if (!approx(halfW2V.m[12], w2v0.m[12], 1e-5f) || !approx(halfW2V.m[13], w2v0.m[13], 1e-5f) ||
            !approx(halfW2V.m[14], w2v0.m[14], 1e-5f))
        {
            std::fprintf(stderr, "composeScaledRotationSO3 altered translation row (rh=%d)\n", rh ? 1 : 0);
            return false;
        }
        // Halfway roll should be ~12 deg (r.y ~= sin(12 deg) ~= 0.208).
        const float halfRollDeg = math::radToDeg(std::asin(std::clamp(halfW2V.m[4], -1.0f, 1.0f)));
        if (std::fabs(halfRollDeg) < 10.0f || std::fabs(halfRollDeg) > 14.0f)
        {
            std::fprintf(stderr, "composeScaledRotationSO3 failed to preserve half roll (rh=%d): %.3f deg\n",
                         rh ? 1 : 0, halfRollDeg);
            return false;
        }

        // Geodesic cap at 6 deg.
        Mat4 cappedW2V {};
        if (!math::composeScaledRotationSO3(w2v0, w2v1, 1.0f, 6.0f, cappedW2V))
            return false;
        const float zSign = rh ? -1.0f : 1.0f;
        const float R0[9] = { w2v0.m[0],         w2v0.m[1], w2v0.m[2] * zSign, w2v0.m[4],         w2v0.m[5],
                              w2v0.m[6] * zSign, w2v0.m[8], w2v0.m[9],         w2v0.m[10] * zSign };
        const float Rc[9] = { cappedW2V.m[0], cappedW2V.m[1], cappedW2V.m[2] * zSign,
                              cappedW2V.m[4], cappedW2V.m[5], cappedW2V.m[6] * zSign,
                              cappedW2V.m[8], cappedW2V.m[9], cappedW2V.m[10] * zSign };
        float Rrel[9] {};
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c)
                Rrel[r * 3 + c] =
                    R0[0 * 3 + r] * Rc[0 * 3 + c] + R0[1 * 3 + r] * Rc[1 * 3 + c] + R0[2 * 3 + r] * Rc[2 * 3 + c];
        float omega[3] {};
        math::so3Log(Rrel, omega);
        const float gotDeg = math::radToDeg(std::sqrt(omega[0] * omega[0] + omega[1] * omega[1] + omega[2] * omega[2]));
        if (!approx(gotDeg, 6.0f, 0.05f))
        {
            std::fprintf(stderr, "composeScaledRotationSO3 geodesic cap failed (rh=%d): got %.3f deg expected 6.0\n",
                         rh ? 1 : 0, gotDeg);
            return false;
        }
    }

    // 3. applyTranslationLeadToWorldToView & vertical computeOrbitEyeOffset.
    {
        const Vec3 pos { 1.0f, 2.0f, 3.0f };
        const Vec3 r { 1.0f, 0.0f, 0.0f };
        const Vec3 u { 0.0f, 1.0f, 0.0f };
        const Vec3 f { 0.0f, 0.0f, 1.0f };
        Mat4 w2v = math::buildWorldToView(pos, r, u, f, false);
        const float off[3] = { 0.1f, -0.05f, 0.2f };
        math::applyTranslationLeadToWorldToView(w2v, off);
        const Mat4 expected = math::buildWorldToView(math::vec3Add(pos, { 0.1f, -0.05f, 0.2f }), r, u, f, false);
        if (!expectMatApprox(w2v, expected, 1e-5f))
        {
            std::fprintf(stderr, "applyTranslationLeadToWorldToView mismatch\n");
            return false;
        }

        Vec3 r1 {}, u1 {}, f1 {};
        math::rotateCameraBasis(r, u, f, math::degToRad(10.0f), math::degToRad(12.0f), r1, u1, f1);
        constexpr float kDist = 3.0f;
        constexpr float kLat = 0.5f;
        constexpr float kVert = 0.4f;
        const Vec3 eyeOff = math::computeOrbitEyeOffset(f, f1, kDist, r, r1, kLat, u, u1, kVert);
        const float pivotWorld[4] = { kDist * f.x + kLat * r.x + kVert * u.x, kDist * f.y + kLat * r.y + kVert * u.y,
                                      kDist * f.z + kLat * r.z + kVert * u.z, 1.0f };
        float p0[4] {}, p1[4] {};
        math::mat4TransformRowVec4(pivotWorld, math::buildWorldToView({ 0, 0, 0 }, r, u, f), p0);
        math::mat4TransformRowVec4(pivotWorld, math::buildWorldToView(eyeOff, r1, u1, f1), p1);
        if (!approx(p0[0], p1[0], 1e-4f) || !approx(p0[1], p1[1], 1e-4f) || !approx(p0[2], p1[2], 1e-4f))
        {
            std::fprintf(stderr, "vertical orbit offset failed to hold pivot fixed\n");
            return false;
        }
    }
    return true;
}

} // namespace

int main()
{
    if (!testInverseAndIdentity())
        return 1;
    if (!testRotateCameraBasis())
        return 1;
    if (!testLatewarpMatrixBuffer())
        return 1;
    if (!testApplyZoomOutToProjection())
        return 1;
    if (!testApplyProjectionZoom())
        return 1;
    if (!testViewSpaceProjection())
        return 1;
    if (!testSteepPitchWorldUpAndZenithClamp())
        return 1;
    if (!testComputeMirrorPadLayout())
        return 1;
    if (!testOrbitEyeOffsetKeepsPivotFixed())
        return 1;
    if (!testEdgeBudgetAngleDeg())
        return 1;
    if (!testSteepPitchInferWorldUpAmbiguity())
        return 1;
    if (!testOffAxisOrbitEyeOffset())
        return 1;
    if (!testRightHandedViewSpaceProjection())
        return 1;
    if (!testApplyProjectionZoomOffAxisAndJitter())
        return 1;
    if (!testLatewarpMatrixBufferFp64InfiniteReversedZ())
        return 1;
    if (!testSo3LogExpRoundtripAndSingularities())
        return 1;
    if (!testRolledCameraExtractDeltaAndComposeSO3())
        return 1;
    std::printf("test_math: all tests passed\n");
    return 0;
}
