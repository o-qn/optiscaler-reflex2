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

} // namespace

int main()
{
    if (!testInverseAndIdentity())
        return 1;
    if (!testRotateCameraBasis())
        return 1;
    if (!testLatewarpMatrixBuffer())
        return 1;
    std::printf("test_math: all tests passed\n");
    return 0;
}
