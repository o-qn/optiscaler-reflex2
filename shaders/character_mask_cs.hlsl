// SM5.0 third-person character protection mask (precompiled via fxc /T cs_5_0 /E main).
// Adapted from JeanueOW/reflex2warp (MIT).
// Protects a foreground character near the orbiting camera pivot by combining:
//   1. Depth-based raised silhouette probing (ignores flat floors/walls at pivot depth).
//   2. Sign-agnostic motion-vector residual comparison against camera-predicted motion.
// Optional ExistingMaskTex is unioned into the output so static HUD / gun masks remain locked.

Texture2D<float> DepthTex : register(t0);
Texture2D<float4> MvTex : register(t1);
Texture2D<float> ExistingMaskTex : register(t2);
RWTexture2D<float> OutMaskTex : register(u0);

cbuffer CharMaskCam : register(b0)
{
    row_major float4x4 ToPrevClip;
};

cbuffer CharMaskParams : register(b1)
{
    uint OutW;
    uint OutH;
    uint DepthW;
    uint DepthH;
    uint MvW;
    uint MvH;
    uint ExistingMaskW;
    uint ExistingMaskH;
    float ProjM10;
    float ProjM14;
    float PivotDist;
    float MvScaleX;
    float MvScaleY;
    float HasMv;
    float HasExistingMask;
    float DilationRadius;
};

float depthAt(int2 dp)
{
    const int2 maxD = int2(int(DepthW) - 1, int(DepthH) - 1);
    return DepthTex.Load(int3(clamp(dp, int2(0, 0), maxD), 0));
}

float linearDist(float d) { return abs(ProjM14 / max(abs(d - ProjM10), 1e-6f)); }

float distanceAt(int2 dp) { return linearDist(depthAt(dp)); }

float2 mvAtDepthUv(float2 uv)
{
    const int2 maxM = int2(int(MvW) - 1, int(MvH) - 1);
    const int2 mp = clamp(int2(saturate(uv) * float2(float(MvW), float(MvH))), int2(0, 0), maxM);
    const float2 raw = MvTex.Load(int3(mp, 0)).xy;
    const float2 scaled = float2(raw.x * MvScaleX, raw.y * MvScaleY);
    return scaled * (float2(float(DepthW), float(DepthH)) / max(float2(float(MvW), float(MvH)), float2(1.0f, 1.0f)));
}

bool isForeground(int2 dp, float d, float z)
{
    const int dx = max(1, int(float(DepthH) * 0.08f));
    float left = max(distanceAt(dp - int2(dx, 0)), distanceAt(dp - int2(3 * dx, 0)));
    float right = max(distanceAt(dp + int2(dx, 0)), distanceAt(dp + int2(3 * dx, 0)));
    left = max(left, distanceAt(dp - int2(6 * dx, 0)));
    right = max(right, distanceAt(dp + int2(6 * dx, 0)));
    bool silhouette = min(left, right) > z * 1.09f;

    [branch] if (HasMv > 0.5f && MvW > 0u && MvH > 0u)
    {
        const float2 dSize = float2(float(DepthW), float(DepthH));
        const float2 uv = (float2(dp) + 0.5f) / dSize;
        const float2 ndc = float2(uv.x * 2.0f - 1.0f, 1.0f - uv.y * 2.0f);
        const float4 prev = mul(float4(ndc, d, 1.0f), ToPrevClip);
        const float2 actual = mvAtDepthUv(uv);
        const bool mvFinite = isfinite(actual.x) && isfinite(actual.y) && abs(actual.x) <= float(DepthW) &&
                              abs(actual.y) <= float(DepthH);
        if (prev.w > 1e-5f && mvFinite)
        {
            const float2 prevUv = prev.xy / prev.w * float2(0.5f, -0.5f) + 0.5f;
            const float2 expected = (prevUv - uv) * dSize;
            const float speed = length(expected);
            const float res = min(length(actual - expected), length(actual + expected));
            const float noise = max(2.5f, float(DepthH) * 0.0025f);
            if (speed > noise && res < max(noise * 0.6f, speed * 0.12f))
            {
                silhouette = false;
            }
            else if (!silhouette && res > max(noise, speed * 0.24f))
            {
                const float2 stepUv = float2(float(3 * dx) / dSize.x, 0.0f);
                const float2 mvL = mvAtDepthUv(uv - stepUv);
                const float2 mvR = mvAtDepthUv(uv + stepUv);
                const bool neighboursDiffer = (length(mvL - actual) > noise) || (length(mvR - actual) > noise);
                silhouette = neighboursDiffer && (length(actual) < speed * 0.8f || max(left, right) > z * 1.05f);
            }
        }
    }
    return silhouette;
}

uint classify(int2 p)
{
    const float2 outSize = float2(float(OutW), float(OutH));
    const float2 offset = (float2(p) + 0.5f - 0.5f * outSize) / max(float(OutH), 1.0f);
    if (abs(offset.x) > 0.67f || offset.y < -0.42f)
        return 0u;

    const float2 uv = (float2(p) + 0.5f) / outSize;
    const int2 maxD = int2(int(DepthW) - 1, int(DepthH) - 1);
    const int2 dp = clamp(int2(uv * float2(float(DepthW), float(DepthH))), int2(0, 0), maxD);
    const float d = depthAt(dp);
    const float z = linearDist(d);
    if (z < PivotDist * 0.25f || z > PivotDist * 1.40f || z >= 500.0f)
        return 0u;

    return isForeground(dp, d, z) ? 1u : 0u;
}

groupshared uint s_tile[20][20];

[numthreads(16, 16, 1)]
void main(uint3 dtid : SV_DispatchThreadID, uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID,
          uint gi : SV_GroupIndex)
{
    if (OutW == 0u || OutH == 0u || DepthW == 0u || DepthH == 0u)
        return;

    const int2 maxO = int2(int(OutW) - 1, int(OutH) - 1);
    for (uint i = gi; i < 400u; i += 256u)
    {
        const int2 k = int2(int(i % 20u), int(i / 20u));
        const int2 p = clamp(int2(gid.xy * 16u) + k - 2, int2(0, 0), maxO);
        s_tile[k.y][k.x] = classify(p);
    }
    GroupMemoryBarrierWithGroupSync();

    if (dtid.x >= OutW || dtid.y >= OutH)
        return;

    const int rad = int(min(uint(DilationRadius + 0.5f), 2u));
    uint keep = 0u;
    for (int oy = -rad; oy <= rad; ++oy)
    {
        for (int ox = -rad; ox <= rad; ++ox)
            keep |= s_tile[int(tid.y) + 2 + oy][int(tid.x) + 2 + ox];
    }

    if (keep == 0u && HasExistingMask > 0.5f && ExistingMaskW > 0u && ExistingMaskH > 0u)
    {
        const float2 uv = (float2(dtid.xy) + 0.5f) / float2(float(OutW), float(OutH));
        const int2 maxE = int2(int(ExistingMaskW) - 1, int(ExistingMaskH) - 1);
        const int2 ep = clamp(int2(uv * float2(float(ExistingMaskW), float(ExistingMaskH))), int2(0, 0), maxE);
        if (ExistingMaskTex.Load(int3(ep, 0)) > 0.5f)
            keep = 1u;
    }

    OutMaskTex[dtid.xy] = (keep != 0u) ? 1.0f : 0.0f;
}
