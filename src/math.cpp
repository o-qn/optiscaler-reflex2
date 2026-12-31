#include "reflex2/math.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace reflex2::math
{

float vec3Dot(const Vec3& a, const Vec3& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }

Vec3 vec3Cross(const Vec3& a, const Vec3& b)
{
    return { a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x };
}

Vec3 vec3Add(const Vec3& a, const Vec3& b) { return { a.x + b.x, a.y + b.y, a.z + b.z }; }

Vec3 vec3Sub(const Vec3& a, const Vec3& b) { return { a.x - b.x, a.y - b.y, a.z - b.z }; }

Vec3 vec3Scale(const Vec3& v, float s) { return { v.x * s, v.y * s, v.z * s }; }

float vec3Length(const Vec3& v) { return std::sqrt(vec3Dot(v, v)); }

Vec3 vec3Normalize(const Vec3& v)
{
    const float len = vec3Length(v);
    if (len <= 1e-8f)
        return { 0.0f, 0.0f, 0.0f };
    const float inv = 1.0f / len;
    return { v.x * inv, v.y * inv, v.z * inv };
}

Mat4 mat4Identity() { return Mat4 {}; }

Mat4 mat4Mul(const Mat4& a, const Mat4& b)
{
    Mat4 r {};
    for (int row = 0; row < 4; ++row)
    {
        for (int col = 0; col < 4; ++col)
        {
            float sum = 0.0f;
            for (int k = 0; k < 4; ++k)
                sum += a.m[row * 4 + k] * b.m[k * 4 + col];
            r.m[row * 4 + col] = sum;
        }
    }
    return r;
}

Mat4 mat4Transpose(const Mat4& m)
{
    Mat4 r {};
    for (int row = 0; row < 4; ++row)
        for (int col = 0; col < 4; ++col)
            r.m[row * 4 + col] = m.m[col * 4 + row];
    return r;
}

bool mat4Inverse(const Mat4& m, Mat4& out)
{
    double aug[4][8] {};
    for (int r = 0; r < 4; ++r)
    {
        for (int c = 0; c < 4; ++c)
        {
            const double val = static_cast<double>(m.m[r * 4 + c]);
            if (!std::isfinite(val))
                return false;
            aug[r][c] = val;
            aug[r][c + 4] = (r == c) ? 1.0 : 0.0;
        }
    }

    for (int col = 0; col < 4; ++col)
    {
        int pivotRow = col;
        double maxAbs = std::fabs(aug[col][col]);
        for (int r = col + 1; r < 4; ++r)
        {
            const double candidate = std::fabs(aug[r][col]);
            if (candidate > maxAbs)
            {
                maxAbs = candidate;
                pivotRow = r;
            }
        }
        if (maxAbs < 1e-12)
            return false;

        if (pivotRow != col)
        {
            for (int c = 0; c < 8; ++c)
                std::swap(aug[col][c], aug[pivotRow][c]);
        }

        const double invPivot = 1.0 / aug[col][col];
        for (int c = 0; c < 8; ++c)
            aug[col][c] *= invPivot;

        for (int r = 0; r < 4; ++r)
        {
            if (r == col)
                continue;
            const double factor = aug[r][col];
            if (factor == 0.0)
                continue;
            for (int c = 0; c < 8; ++c)
                aug[r][c] -= factor * aug[col][c];
        }
    }

    for (int r = 0; r < 4; ++r)
    {
        for (int c = 0; c < 4; ++c)
        {
            const double v = aug[r][c + 4];
            if (!std::isfinite(v))
                return false;
            out.m[r * 4 + c] = static_cast<float>(v);
        }
    }
    return true;
}

void mat4TransformRowVec4(const float v[4], const Mat4& m, float out[4])
{
    float tmp[4] {};
    for (int col = 0; col < 4; ++col)
    {
        tmp[col] =
            v[0] * m.m[0 * 4 + col] + v[1] * m.m[1 * 4 + col] + v[2] * m.m[2 * 4 + col] + v[3] * m.m[3 * 4 + col];
    }
    std::memcpy(out, tmp, sizeof(tmp));
}

bool isRightHandedViewToClip(const Mat4& viewToClip)
{
    return std::isfinite(viewToClip.m[11]) && viewToClip.m[11] < -0.5f;
}

Mat4 buildWorldToView(const Vec3& pos, const Vec3& right, const Vec3& up, const Vec3& fwd, bool rightHandedView)
{
    const float zSign = rightHandedView ? -1.0f : 1.0f;
    Mat4 r {};
    r.m[0] = right.x;
    r.m[1] = up.x;
    r.m[2] = fwd.x * zSign;
    r.m[3] = 0.0f;

    r.m[4] = right.y;
    r.m[5] = up.y;
    r.m[6] = fwd.y * zSign;
    r.m[7] = 0.0f;

    r.m[8] = right.z;
    r.m[9] = up.z;
    r.m[10] = fwd.z * zSign;
    r.m[11] = 0.0f;

    r.m[12] = -vec3Dot(pos, right);
    r.m[13] = -vec3Dot(pos, up);
    r.m[14] = -vec3Dot(pos, fwd) * zSign;
    r.m[15] = 1.0f;
    return r;
}

Vec3 computeOrbitEyeOffset(const Vec3& sourceFwd, const Vec3& targetFwd, float orbitMeters, const Vec3& sourceRight,
                           const Vec3& targetRight, float lateralMeters, const Vec3& sourceUp, const Vec3& targetUp,
                           float verticalMeters)
{
    Vec3 offset { 0.0f, 0.0f, 0.0f };
    if (std::isfinite(orbitMeters) && orbitMeters > 0.0f)
        offset = vec3Scale(vec3Sub(vec3Normalize(sourceFwd), vec3Normalize(targetFwd)), orbitMeters);
    if (std::isfinite(lateralMeters) && std::fabs(lateralMeters) > 1e-6f)
    {
        const Vec3 sr = vec3Normalize(sourceRight);
        const Vec3 tr = vec3Normalize(targetRight);
        if (vec3Length(sr) > 0.5f && vec3Length(tr) > 0.5f)
            offset = vec3Add(offset, vec3Scale(vec3Sub(sr, tr), lateralMeters));
    }
    if (std::isfinite(verticalMeters) && std::fabs(verticalMeters) > 1e-6f)
    {
        const Vec3 su = vec3Normalize(sourceUp);
        const Vec3 tu = vec3Normalize(targetUp);
        if (vec3Length(su) > 0.5f && vec3Length(tu) > 0.5f)
            offset = vec3Add(offset, vec3Scale(vec3Sub(su, tu), verticalMeters));
    }
    return offset;
}

void applyTranslationLeadToWorldToView(Mat4& w2v, const float offset[3])
{
    if (!offset)
        return;
    const double ox = static_cast<double>(offset[0]);
    const double oy = static_cast<double>(offset[1]);
    const double oz = static_cast<double>(offset[2]);
    if (!std::isfinite(ox) || !std::isfinite(oy) || !std::isfinite(oz))
        return;
    for (int col = 0; col < 3; ++col)
    {
        const double dot = ox * static_cast<double>(w2v.m[0 * 4 + col]) + oy * static_cast<double>(w2v.m[1 * 4 + col]) +
                           oz * static_cast<double>(w2v.m[2 * 4 + col]);
        w2v.m[3 * 4 + col] = static_cast<float>(static_cast<double>(w2v.m[3 * 4 + col]) - dot);
    }
}

namespace
{

void so3LogDouble(const double R[9], double outOmega[3])
{
    // Project slightly drifted matrices toward trace in [-1, 3].
    const double trace = R[0] + R[4] + R[8];
    const double cosTheta = std::clamp(0.5 * (trace - 1.0), -1.0, 1.0);
    // Skew-symmetric vector: v = [R21 - R12, R02 - R20, R10 - R01] = 2 * sin(theta) * axis.
    const double vx = R[7] - R[5];
    const double vy = R[2] - R[6];
    const double vz = R[3] - R[1];
    const double sinLen = 0.5 * std::sqrt(vx * vx + vy * vy + vz * vz);
    const double theta = std::atan2(sinLen, cosTheta);

    if (theta < 1e-4)
    {
        // Taylor expansion: theta / (2 * sin(theta)) = 0.5 + theta^2 / 12 + 7 * theta^4 / 720.
        const double t2 = theta * theta;
        const double scale = 0.5 + t2 / 12.0 + (7.0 * t2 * t2) / 720.0;
        outOmega[0] = scale * vx;
        outOmega[1] = scale * vy;
        outOmega[2] = scale * vz;
        return;
    }

    if (theta > 3.14159265358979323846 - 1e-3)
    {
        // Near theta = pi, sin(theta) -> 0 so extract axis from symmetric part (R + I) / 2 = u * u^T.
        const double s0 = std::max(0.0, 0.5 * (R[0] + 1.0));
        const double s1 = std::max(0.0, 0.5 * (R[4] + 1.0));
        const double s2 = std::max(0.0, 0.5 * (R[8] + 1.0));
        double ax = 0.0;
        double ay = 0.0;
        double az = 0.0;
        if (s0 >= s1 && s0 >= s2)
        {
            ax = std::sqrt(s0);
            const double inv = (ax > 1e-12) ? (0.5 / ax) : 0.0;
            ay = 0.5 * (R[1] + R[3]) * inv;
            az = 0.5 * (R[2] + R[6]) * inv;
        }
        else if (s1 >= s0 && s1 >= s2)
        {
            ay = std::sqrt(s1);
            const double inv = (ay > 1e-12) ? (0.5 / ay) : 0.0;
            ax = 0.5 * (R[1] + R[3]) * inv;
            az = 0.5 * (R[5] + R[7]) * inv;
        }
        else
        {
            az = std::sqrt(s2);
            const double inv = (az > 1e-12) ? (0.5 / az) : 0.0;
            ax = 0.5 * (R[2] + R[6]) * inv;
            ay = 0.5 * (R[5] + R[7]) * inv;
        }
        const double len = std::sqrt(ax * ax + ay * ay + az * az);
        if (len > 1e-12)
        {
            ax /= len;
            ay /= len;
            az /= len;
        }
        else
        {
            ax = 1.0;
            ay = 0.0;
            az = 0.0;
        }
        // Align axis sign with skew vector when sin(theta) is non-zero so pi - eps stays continuous.
        if (sinLen > 1e-12 && (ax * vx + ay * vy + az * vz) < 0.0)
        {
            ax = -ax;
            ay = -ay;
            az = -az;
        }
        outOmega[0] = ax * theta;
        outOmega[1] = ay * theta;
        outOmega[2] = az * theta;
        return;
    }

    const double scale = theta / (2.0 * sinLen);
    outOmega[0] = scale * vx;
    outOmega[1] = scale * vy;
    outOmega[2] = scale * vz;
}

void so3ExpDouble(const double omega[3], double outR[9])
{
    const double ox = omega[0];
    const double oy = omega[1];
    const double oz = omega[2];
    const double theta2 = ox * ox + oy * oy + oz * oz;

    double a = 0.0; // sin(theta) / theta
    double b = 0.0; // (1 - cos(theta)) / theta^2
    if (theta2 < 1e-8)
    {
        a = 1.0 - theta2 / 6.0 + (theta2 * theta2) / 120.0;
        b = 0.5 - theta2 / 24.0 + (theta2 * theta2) / 720.0;
    }
    else
    {
        const double theta = std::sqrt(theta2);
        a = std::sin(theta) / theta;
        b = (1.0 - std::cos(theta)) / theta2;
    }

    // Skew-symmetric matrix K for row-major left-multiplicative exp([omega]_x) = I + a*K + b*K^2.
    const double xx = ox * ox;
    const double yy = oy * oy;
    const double zz = oz * oz;
    const double xy = ox * oy;
    const double xz = ox * oz;
    const double yz = oy * oz;

    outR[0] = 1.0 - b * (yy + zz);
    outR[1] = b * xy - a * oz;
    outR[2] = b * xz + a * oy;

    outR[3] = b * xy + a * oz;
    outR[4] = 1.0 - b * (xx + zz);
    outR[5] = b * yz - a * ox;

    outR[6] = b * xz - a * oy;
    outR[7] = b * yz + a * ox;
    outR[8] = 1.0 - b * (xx + yy);
}

void mat3dMul(const double a[9], const double b[9], double out[9])
{
    for (int r = 0; r < 3; ++r)
    {
        for (int c = 0; c < 3; ++c)
            out[r * 3 + c] = a[r * 3 + 0] * b[0 * 3 + c] + a[r * 3 + 1] * b[1 * 3 + c] + a[r * 3 + 2] * b[2 * 3 + c];
    }
}

void mat3dOrthonormalizeRows(double R[9])
{
    double r0x = R[0], r0y = R[1], r0z = R[2];
    const double l0 = std::sqrt(r0x * r0x + r0y * r0y + r0z * r0z);
    if (l0 > 1e-12)
    {
        r0x /= l0;
        r0y /= l0;
        r0z /= l0;
    }

    double r1x = R[3], r1y = R[4], r1z = R[5];
    const double d01 = r0x * r1x + r0y * r1y + r0z * r1z;
    r1x -= d01 * r0x;
    r1y -= d01 * r0y;
    r1z -= d01 * r0z;
    const double l1 = std::sqrt(r1x * r1x + r1y * r1y + r1z * r1z);
    if (l1 > 1e-12)
    {
        r1x /= l1;
        r1y /= l1;
        r1z /= l1;
    }

    const double r2x = r0y * r1z - r0z * r1y;
    const double r2y = r0z * r1x - r0x * r1z;
    const double r2z = r0x * r1y - r0y * r1x;

    // Preserve determinant sign (for LH/RH reflected matrices).
    const double origDet =
        R[0] * (R[4] * R[8] - R[5] * R[7]) - R[1] * (R[3] * R[8] - R[5] * R[6]) + R[2] * (R[3] * R[7] - R[4] * R[6]);
    const double sign = (origDet < 0.0) ? -1.0 : 1.0;

    R[0] = r0x;
    R[1] = r0y;
    R[2] = r0z;
    R[3] = r1x;
    R[4] = r1y;
    R[5] = r1z;
    R[6] = r2x * sign;
    R[7] = r2y * sign;
    R[8] = r2z * sign;
}

void extractMat3dFromW2V(const Mat4& w2v, double outR[9])
{
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c)
            outR[r * 3 + c] = static_cast<double>(w2v.m[r * 4 + c]);
}

double mat3dDet(const double R[9])
{
    return R[0] * (R[4] * R[8] - R[5] * R[7]) - R[1] * (R[3] * R[8] - R[5] * R[6]) + R[2] * (R[3] * R[7] - R[4] * R[6]);
}

} // namespace

void so3Log(const float R[9], float outOmega[3])
{
    if (!R || !outOmega)
        return;
    double rd[9] {};
    for (int i = 0; i < 9; ++i)
    {
        if (!std::isfinite(R[i]))
        {
            outOmega[0] = outOmega[1] = outOmega[2] = 0.0f;
            return;
        }
        rd[i] = static_cast<double>(R[i]);
    }
    double omega[3] {};
    so3LogDouble(rd, omega);
    outOmega[0] = static_cast<float>(omega[0]);
    outOmega[1] = static_cast<float>(omega[1]);
    outOmega[2] = static_cast<float>(omega[2]);
}

void so3Exp(const float omega[3], float outR[9])
{
    if (!omega || !outR)
        return;
    if (!std::isfinite(omega[0]) || !std::isfinite(omega[1]) || !std::isfinite(omega[2]))
    {
        outR[0] = outR[4] = outR[8] = 1.0f;
        outR[1] = outR[2] = outR[3] = outR[5] = outR[6] = outR[7] = 0.0f;
        return;
    }
    const double od[3] = { static_cast<double>(omega[0]), static_cast<double>(omega[1]),
                           static_cast<double>(omega[2]) };
    double rd[9] {};
    so3ExpDouble(od, rd);
    for (int i = 0; i < 9; ++i)
        outR[i] = static_cast<float>(rd[i]);
}

bool composeScaledRotationSO3(const Mat4& fromW2V, const Mat4& toW2V, float scale, float maxAngleDeg, Mat4& outW2V)
{
    if (!std::isfinite(scale))
        return false;

    double Rfrom[9] {};
    double Rto[9] {};
    extractMat3dFromW2V(fromW2V, Rfrom);
    extractMat3dFromW2V(toW2V, Rto);
    for (int i = 0; i < 9; ++i)
    {
        if (!std::isfinite(Rfrom[i]) || !std::isfinite(Rto[i]))
            return false;
    }

    // Normalize both 3x3 blocks to proper rotations in SO(3) (handling RH/reflected z-column).
    const double detFrom = mat3dDet(Rfrom);
    const double detTo = mat3dDet(Rto);
    if (std::fabs(detFrom) < 0.25 || std::fabs(detTo) < 0.25)
        return false;
    if ((detFrom < 0.0) != (detTo < 0.0))
        return false;

    const bool reflected = (detFrom < 0.0);
    if (reflected)
    {
        for (int r = 0; r < 3; ++r)
        {
            Rfrom[r * 3 + 2] = -Rfrom[r * 3 + 2];
            Rto[r * 3 + 2] = -Rto[r * 3 + 2];
        }
    }
    mat3dOrthonormalizeRows(Rfrom);
    mat3dOrthonormalizeRows(Rto);

    // Rrel = Rfrom^T * Rto  =>  Rnew = Rfrom * exp(clamp(scale * log(Rrel), maxAngleRad))
    const double RfromT[9] = {
        Rfrom[0], Rfrom[3], Rfrom[6], Rfrom[1], Rfrom[4], Rfrom[7], Rfrom[2], Rfrom[5], Rfrom[8]
    };
    double Rrel[9] {};
    mat3dMul(RfromT, Rto, Rrel);

    double omega[3] {};
    so3LogDouble(Rrel, omega);
    omega[0] *= static_cast<double>(scale);
    omega[1] *= static_cast<double>(scale);
    omega[2] *= static_cast<double>(scale);

    const double angle = std::sqrt(omega[0] * omega[0] + omega[1] * omega[1] + omega[2] * omega[2]);
    if (std::isfinite(maxAngleDeg) && maxAngleDeg > 0.0f)
    {
        const double maxRad = static_cast<double>(degToRad(maxAngleDeg));
        if (angle > maxRad && angle > 1e-12)
        {
            const double clampScale = maxRad / angle;
            omega[0] *= clampScale;
            omega[1] *= clampScale;
            omega[2] *= clampScale;
        }
    }

    double Rstep[9] {};
    so3ExpDouble(omega, Rstep);
    double Rnew[9] {};
    mat3dMul(Rfrom, Rstep, Rnew);
    mat3dOrthonormalizeRows(Rnew);

    if (reflected)
    {
        for (int r = 0; r < 3; ++r)
            Rnew[r * 3 + 2] = -Rnew[r * 3 + 2];
    }

    outW2V = fromW2V;
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c)
            outW2V.m[r * 4 + c] = static_cast<float>(Rnew[r * 3 + c]);
    return true;
}

float edgeBudgetAngleDeg(float halfFovTangent, float edgeFraction)
{
    if (!std::isfinite(halfFovTangent) || !std::isfinite(edgeFraction) || halfFovTangent <= 1e-4f ||
        edgeFraction <= 0.0f)
        return 0.0f;

    const double t = static_cast<double>(halfFovTangent);
    const double e = std::min(1.0, static_cast<double>(edgeFraction));
    const double angleRad = std::atan(t) - std::atan(t * (1.0 - 2.0 * e));
    return radToDeg(static_cast<float>(angleRad));
}

namespace
{

Vec3 rotateAroundUnitAxis(const Vec3& v, const Vec3& axis, float cosA, float sinA)
{
    const Vec3 crossAv = vec3Cross(axis, v);
    const float dotAv = vec3Dot(axis, v);
    return vec3Add(vec3Add(vec3Scale(v, cosA), vec3Scale(crossAv, sinA)), vec3Scale(axis, dotAv * (1.0f - cosA)));
}

Vec3 horizontalForward(const Vec3& fwd, const Vec3& up, const Vec3& worldUp)
{
    const Vec3 hCand = vec3Sub(fwd, vec3Scale(worldUp, vec3Dot(fwd, worldUp)));
    if (vec3Length(hCand) > 1e-3f)
        return vec3Normalize(hCand);

    const float poleSign = (vec3Dot(fwd, worldUp) >= 0.0f) ? 1.0f : -1.0f;
    return vec3Normalize(vec3Scale(vec3Sub(up, vec3Scale(worldUp, vec3Dot(up, worldUp))), -poleSign));
}

} // namespace

MirrorPadLayout computeMirrorPadLayout(uint32_t width, uint32_t height, uint32_t padPx, uint32_t depthSubW,
                                       uint32_t depthSubH)
{
    MirrorPadLayout layout {};
    if (width == 0u || height == 0u || padPx == 0u || depthSubW == 0u || depthSubH == 0u)
        return layout;

    layout.paddedW = width + 2u * padPx;
    layout.paddedH = height + 2u * padPx;
    // Use ceiling rounding so paddedDepthW / depthSubW >= paddedW / width holds at every
    // DLSS/FSR upscaling ratio, keeping interior depth sampling step <= 1.0 (zero skipped columns/rows).
    const uint32_t rawDepthPadX =
        static_cast<uint32_t>((static_cast<uint64_t>(padPx) * static_cast<uint64_t>(depthSubW) + width - 1ull) / width);
    const uint32_t rawDepthPadY = static_cast<uint32_t>(
        (static_cast<uint64_t>(padPx) * static_cast<uint64_t>(depthSubH) + height - 1ull) / height);
    const uint32_t depthPadX = (std::max) (1u, rawDepthPadX);
    const uint32_t depthPadY = (std::max) (1u, rawDepthPadY);
    layout.paddedDepthW = depthSubW + 2u * depthPadX;
    layout.paddedDepthH = depthSubH + 2u * depthPadY;
    layout.scaleX = static_cast<float>(layout.paddedW) / static_cast<float>(width);
    layout.scaleY = static_cast<float>(layout.paddedH) / static_cast<float>(height);
    layout.invScaleX = static_cast<float>(width) / static_cast<float>(layout.paddedW);
    layout.invScaleY = static_cast<float>(height) / static_cast<float>(layout.paddedH);
    return layout;
}

bool inferWorldUp(const Vec3& right, const Vec3& up, Vec3& outWorldUp, const Vec3* worldUpHint)
{
    const Vec3 r0 = vec3Normalize(right);
    const Vec3 u0 = vec3Normalize(up);

    if (worldUpHint)
    {
        const Vec3 h = vec3Normalize(*worldUpHint);
        if (vec3Length(h) > 0.5f && vec3Dot(u0, h) > 0.02f && std::fabs(vec3Dot(r0, h)) < 0.15f)
        {
            outWorldUp = h;
            return true;
        }
    }

    const bool zCand = (u0.z > 0.02f && std::fabs(r0.z) < 0.15f);
    const bool yCand = (u0.y > 0.02f && std::fabs(r0.y) < 0.15f);
    if (zCand && !yCand)
    {
        outWorldUp = { 0.0f, 0.0f, 1.0f }; // Z-up (e.g. Cyberpunk 2077)
        return true;
    }
    if (yCand && !zCand)
    {
        outWorldUp = { 0.0f, 1.0f, 0.0f }; // Y-up
        return true;
    }
    if (zCand && yCand)
    {
        // A single steep-pitched frame cannot distinguish Y-up from Z-up (e.g. Y-up pitched -60 deg
        // facing +Z vs Z-up pitched +30 deg facing -Y). Keep local-frame fallback until a hint is confirmed.
        if (std::min(u0.y, u0.z) > 0.25f)
        {
            outWorldUp = u0;
            return false;
        }
        outWorldUp = (u0.z > u0.y) ? Vec3 { 0.0f, 0.0f, 1.0f } : Vec3 { 0.0f, 1.0f, 0.0f };
        return true;
    }

    outWorldUp = u0;
    return false;
}

void rotateCameraBasis(const Vec3& right, const Vec3& up, const Vec3& fwd, float yawRad, float pitchRad, Vec3& outRight,
                       Vec3& outUp, Vec3& outFwd, const Vec3* worldUpHint)
{
    const Vec3 r0 = vec3Normalize(right);
    const Vec3 u0 = vec3Normalize(up);
    const Vec3 f0 = vec3Normalize(fwd);

    // 1. Infer world-up axis so yawing a pitched camera does not introduce roll.
    Vec3 worldUp {};
    const bool hasWorldUp = inferWorldUp(r0, u0, worldUp, worldUpHint);

    // Choose yaw axis sign so positive yawRad always tilts forward toward right
    // regardless of coordinate-system handedness or steep pitch near the poles.
    const Vec3 yawRef = hasWorldUp ? horizontalForward(f0, u0, worldUp) : f0;
    const Vec3 yawAxis = (vec3Dot(vec3Cross(worldUp, yawRef), r0) >= 0.0f) ? worldUp : vec3Scale(worldUp, -1.0f);
    const float cy = std::cos(yawRad);
    const float sy = std::sin(yawRad);
    const Vec3 f1 = rotateAroundUnitAxis(f0, yawAxis, cy, sy);
    const Vec3 r1 = rotateAroundUnitAxis(r0, yawAxis, cy, sy);
    const Vec3 u1 = rotateAroundUnitAxis(u0, yawAxis, cy, sy);

    // 2. Pitch around yawed right axis (positive pitch tilts forward toward up),
    //    clamping both delta pitch and total elevation so warps never flip over the pole.
    float clampedPitch = std::clamp(pitchRad, -1.48f, 1.48f);
    if (hasWorldUp)
    {
        constexpr float kMaxElevRad = 1.5358897f; // ~88 deg
        const float curElev = std::asin(std::clamp(vec3Dot(f1, worldUp), -1.0f, 1.0f));
        const float maxElev = (std::max) (kMaxElevRad, std::fabs(curElev));
        const float targetElev = std::clamp(curElev + clampedPitch, -maxElev, maxElev);
        clampedPitch = targetElev - curElev;
    }
    const float cp = std::cos(clampedPitch);
    const float sp = std::sin(clampedPitch);
    Vec3 f2 = vec3Add(vec3Scale(f1, cp), vec3Scale(u1, sp));
    Vec3 u2 = vec3Sub(vec3Scale(u1, cp), vec3Scale(f1, sp));
    Vec3 r2 = r1;

    // Re-orthonormalize via Gram-Schmidt without altering original basis handedness.
    f2 = vec3Normalize(f2);
    r2 = vec3Normalize(vec3Sub(r2, vec3Scale(f2, vec3Dot(r2, f2))));
    u2 = vec3Normalize(vec3Sub(vec3Sub(u2, vec3Scale(f2, vec3Dot(u2, f2))), vec3Scale(r2, vec3Dot(u2, r2))));

    outRight = r2;
    outUp = u2;
    outFwd = f2;
}

void extractCameraDeltaAngles(const Vec3& prevRight, const Vec3& prevUp, const Vec3& prevFwd, const Vec3& curRight,
                              const Vec3& curUp, const Vec3& curFwd, float& outYawRad, float& outPitchRad,
                              const Vec3* worldUpHint)
{
    const Vec3 pr = vec3Normalize(prevRight);
    const Vec3 pu = vec3Normalize(prevUp);
    const Vec3 pf = vec3Normalize(prevFwd);
    const Vec3 cr = vec3Normalize(curRight);
    const Vec3 cu = vec3Normalize(curUp);
    const Vec3 cf = vec3Normalize(curFwd);

    Vec3 worldUp {};
    const bool hasWorldUp = inferWorldUp(pr, pu, worldUp, worldUpHint);
    if (hasWorldUp && vec3Dot(cu, worldUp) > 0.02f && std::fabs(vec3Dot(cr, worldUp)) < 0.15f)
    {
        const Vec3 prH = vec3Normalize(vec3Sub(pr, vec3Scale(worldUp, vec3Dot(pr, worldUp))));
        const Vec3 crH = vec3Normalize(vec3Sub(cr, vec3Scale(worldUp, vec3Dot(cr, worldUp))));
        Vec3 prevH = horizontalForward(pf, pu, worldUp);
        prevH = vec3Normalize(vec3Sub(prevH, vec3Scale(prH, vec3Dot(prevH, prH))));
        if (vec3Length(prH) > 0.5f && vec3Length(crH) > 0.5f && vec3Length(prevH) > 0.5f)
        {
            outYawRad = std::atan2(-vec3Dot(crH, prevH), vec3Dot(crH, prH));
            outPitchRad = std::asin(std::clamp(vec3Dot(cf, worldUp), -1.0f, 1.0f)) -
                          std::asin(std::clamp(vec3Dot(pf, worldUp), -1.0f, 1.0f));
            return;
        }
    }

    const float fwdProj = (std::max) (0.01f, vec3Dot(cf, pf));
    outYawRad = std::atan2(vec3Dot(cf, pr), fwdProj);
    outPitchRad = std::asin(std::clamp(vec3Dot(cf, pu), -1.0f, 1.0f));
}

Mat4 applyProjectionZoom(const Mat4& proj, float overscanZoomIn, float debugZoomOut)
{
    const float zoomIn = std::clamp(overscanZoomIn, 0.0f, 0.25f);
    const float zoomOut = std::clamp(debugZoomOut, 0.0f, 2.0f);
    const float scale = (1.0f + zoomIn) / (1.0f + zoomOut);
    if (std::fabs(scale - 1.0f) < 1e-6f)
        return proj;

    Mat4 out = proj;
    out.m[0] *= scale;
    out.m[5] *= scale;
    out.m[8] *= scale;
    out.m[9] *= scale;
    return out;
}

Mat4 applyZoomOutToProjection(const Mat4& proj, float zoomOut) { return applyProjectionZoom(proj, 0.0f, zoomOut); }

Mat4 buildPerspectiveProjection(float fovYRad, float aspect, float nearPlane, float farPlane, bool depthInverted)
{
    const float clampedFov = std::clamp(fovYRad, 0.25f, 2.6f);
    const float safeAspect = (std::isfinite(aspect) && aspect > 0.1f && aspect < 10.0f) ? aspect : (16.0f / 9.0f);
    const float safeNear = (std::isfinite(nearPlane) && nearPlane > 1e-4f && nearPlane < 100.0f) ? nearPlane : 0.1f;
    const float f = 1.0f / std::tan(clampedFov * 0.5f);

    Mat4 p {};
    std::memset(p.m, 0, sizeof(p.m));
    p.m[0] = f / safeAspect;
    p.m[5] = f;
    p.m[11] = 1.0f;

    if (depthInverted)
    {
        if (std::isfinite(farPlane) && farPlane > safeNear + 1e-3f && farPlane < 1e6f)
        {
            p.m[10] = -safeNear / (farPlane - safeNear);
            p.m[14] = (farPlane * safeNear) / (farPlane - safeNear);
        }
        else
        {
            // Infinite reversed-Z far plane.
            p.m[10] = 0.0f;
            p.m[14] = safeNear;
        }
    }
    else
    {
        const float safeFar =
            (std::isfinite(farPlane) && farPlane > safeNear + 1.0f) ? std::min(farPlane, 1e6f) : (safeNear + 10000.0f);
        p.m[10] = safeFar / (safeFar - safeNear);
        p.m[14] = -(safeFar * safeNear) / (safeFar - safeNear);
    }
    return p;
}

CameraConstants buildViewSpaceCamera(uint32_t frameId, float fovYRad, float aspect, float nearPlane, float farPlane,
                                     bool depthInverted, uint64_t timestampUs)
{
    CameraConstants cam {};
    cam.right = { 1.0f, 0.0f, 0.0f };
    cam.up = { 0.0f, 1.0f, 0.0f };
    cam.fwd = { 0.0f, 0.0f, 1.0f };
    cam.pos = { 0.0f, 0.0f, 0.0f };
    cam.worldToView = mat4Identity();
    cam.fovYRad = std::clamp(fovYRad, 0.25f, 2.6f);
    cam.aspectRatio = (std::isfinite(aspect) && aspect > 0.1f && aspect < 10.0f) ? aspect : (16.0f / 9.0f);
    cam.nearPlane = (std::isfinite(nearPlane) && nearPlane > 1e-4f && nearPlane < 100.0f) ? nearPlane : 0.1f;
    cam.farPlane = (std::isfinite(farPlane) && farPlane > cam.nearPlane + 1e-3f) ? farPlane : 10000.0f;
    cam.depthInverted = depthInverted;
    cam.viewToClip =
        buildPerspectiveProjection(cam.fovYRad, cam.aspectRatio, cam.nearPlane, cam.farPlane, depthInverted);
    mat4Inverse(cam.viewToClip, cam.clipToView);
    cam.frameId = frameId;
    cam.timestampUs = timestampUs;
    cam.valid = true;
    return cam;
}

namespace
{

struct Mat4d
{
    double m[16] {};
};

Mat4d toMat4d(const Mat4& src)
{
    Mat4d dst {};
    for (int i = 0; i < 16; ++i)
        dst.m[i] = static_cast<double>(src.m[i]);
    return dst;
}

Mat4d mat4dMul(const Mat4d& a, const Mat4d& b)
{
    Mat4d r {};
    for (int row = 0; row < 4; ++row)
    {
        for (int col = 0; col < 4; ++col)
        {
            double sum = 0.0;
            for (int k = 0; k < 4; ++k)
                sum += a.m[row * 4 + k] * b.m[k * 4 + col];
            r.m[row * 4 + col] = sum;
        }
    }
    return r;
}

bool mat4dInverse(const Mat4d& m, Mat4d& out)
{
    double aug[4][8] {};
    for (int r = 0; r < 4; ++r)
    {
        for (int c = 0; c < 4; ++c)
        {
            const double val = m.m[r * 4 + c];
            if (!std::isfinite(val))
                return false;
            aug[r][c] = val;
            aug[r][c + 4] = (r == c) ? 1.0 : 0.0;
        }
    }

    for (int col = 0; col < 4; ++col)
    {
        int pivotRow = col;
        double maxAbs = std::fabs(aug[col][col]);
        for (int r = col + 1; r < 4; ++r)
        {
            const double candidate = std::fabs(aug[r][col]);
            if (candidate > maxAbs)
            {
                maxAbs = candidate;
                pivotRow = r;
            }
        }
        if (maxAbs < 1e-12)
            return false;

        if (pivotRow != col)
        {
            for (int c = 0; c < 8; ++c)
                std::swap(aug[col][c], aug[pivotRow][c]);
        }

        const double invPivot = 1.0 / aug[col][col];
        for (int c = 0; c < 8; ++c)
            aug[col][c] *= invPivot;

        for (int r = 0; r < 4; ++r)
        {
            if (r == col)
                continue;
            const double factor = aug[r][col];
            if (factor == 0.0)
                continue;
            for (int c = 0; c < 8; ++c)
                aug[r][c] -= factor * aug[col][c];
        }
    }

    for (int r = 0; r < 4; ++r)
    {
        for (int c = 0; c < 4; ++c)
        {
            const double v = aug[r][c + 4];
            if (!std::isfinite(v))
                return false;
            out.m[r * 4 + c] = v;
        }
    }
    return true;
}

} // namespace

bool buildLatewarpMatrixBuffer(float out32[32], const Mat4& targetWorldToView, const Mat4& targetViewToClip,
                               const Mat4& renderedWorldToView, const Mat4& renderedViewToClip)
{
    if (!out32)
        return false;

    const Mat4d vpTarget = mat4dMul(toMat4d(targetWorldToView), toMat4d(targetViewToClip));
    const Mat4d vpRendered = mat4dMul(toMat4d(renderedWorldToView), toMat4d(renderedViewToClip));

    Mat4d invVpTarget {};
    Mat4d invVpRendered {};
    if (!mat4dInverse(vpTarget, invVpTarget) || !mat4dInverse(vpRendered, invVpRendered))
        return false;

    const Mat4d m = mat4dMul(invVpTarget, vpRendered);
    const Mat4d invM = mat4dMul(invVpRendered, vpTarget);

    for (int i = 0; i < 16; ++i)
    {
        if (!std::isfinite(m.m[i]) || !std::isfinite(invM.m[i]))
            return false;
        out32[i] = static_cast<float>(m.m[i]);
        out32[16 + i] = static_cast<float>(invM.m[i]);
    }
    return true;
}

} // namespace reflex2::math
