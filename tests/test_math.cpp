#include "reflex2/math.h"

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

    const float budget12 = (std::min) (math::edgeBudgetAngleDeg(tanX, 0.12f), math::edgeBudgetAngleDeg(tanY, 0.12f));
    if (!approx(budget12, budget06 * 2.0f, 1e-4f))
    {
        std::fprintf(stderr, "edgeBudgetAngleDeg should scale linearly with edgeFraction: 0.06=%.4f 0.12=%.4f\n",
                     budget06, budget12);
        return false;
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
    if (!testOrbitEyeOffsetKeepsPivotFixed())
        return 1;
    if (!testEdgeBudgetAngleDeg())
        return 1;
    std::printf("test_math: all tests passed\n");
    return 0;
}
