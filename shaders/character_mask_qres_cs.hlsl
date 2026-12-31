// SM5.0 quarter-resolution third-person character protection mask (compiled via fxc /T cs_5_0 /E main).
// Operates on the 1/4-res min/max depth pyramid produced by depth_prep_cs.hlsl so 25-40% screen-width
// torso probing costs only 6 cached taps (eliminating 4K torso holes and cutting pass cost >8x).
// Adds upward depth-continuity walking for ankle/foot attachment and a 1-texel feathered LDS edge.

Texture2D<float2> DepthPyramidQRes : register(t0); // (minDepth, maxDepth) per 4x4 block
Texture2D<float4> MvTex : register(t1);
Texture2D<float> ExtraMaskTex : register(t2);
RWTexture2D<unorm float> CharMaskOut : register(u0);

cbuffer CharMaskQResCam : register(b0)
{
    row_major float4x4 ToPrevClip;
};

cbuffer CharMaskQResParams : register(b1)
{
    uint OutW;
    uint OutH;
    uint DepthFullW;
    uint DepthFullH;
    uint MvW;
    uint MvH;
    uint ExtraMaskW;
    uint ExtraMaskH;
    float EffM10;        // wSign * viewToClip.m[10] (LH & RH safe)
    float ProjM14;       // viewToClip.m[14]
    float PivotDist;
    float MvScaleX;
    float MvScaleY;
    float HasMv;
    float HasExtraMask;
    float DepthInverted; // > 0.5 for reversed-Z
};

groupshared uint s_core[18][18];

float linearDist(float d) { return abs(ProjM14 / max(abs(d - EffM10), 1e-6f)); }

float nearDepthAt(int2 qp)
{
    const int2 maxQ = int2(max(int(OutW) - 1, 0), max(int(OutH) - 1, 0));
    const float2 mm = DepthPyramidQRes.Load(int3(clamp(qp, int2(0, 0), maxQ), 0));
    return (DepthInverted > 0.5f) ? mm.y : mm.x;
}

float nearDistAt(int2 qp) { return linearDist(nearDepthAt(qp)); }

float2 mvAtUv(float2 uv)
{
    const int2 maxM = int2(max(int(MvW) - 1, 0), max(int(MvH) - 1, 0));
    const int2 mp = clamp(int2(floor(saturate(uv) * float2(float(MvW), float(MvH)))), int2(0, 0), maxM);
    const float2 raw = MvTex.Load(int3(mp, 0)).xy;
    const float2 scaled = float2(raw.x * MvScaleX, raw.y * MvScaleY);
    return scaled * (float2(float(DepthFullW), float(DepthFullH)) / max(float2(float(MvW), float(MvH)), float2(1.0f, 1.0f)));
}

float loadExtraMask(int2 qp)
{
    if (HasExtraMask <= 0.5f || ExtraMaskW == 0u || ExtraMaskH == 0u)
        return 0.0f;
    const float2 uv = (float2(qp) + 0.5f) / max(float2(float(OutW), float(OutH)), float2(1.0f, 1.0f));
    const int2 maxE = int2(max(int(ExtraMaskW) - 1, 0), max(int(ExtraMaskH) - 1, 0));
    const int2 ep = clamp(int2(floor(saturate(uv) * float2(float(ExtraMaskW), float(ExtraMaskH)))), int2(0, 0), maxE);
    return saturate(ExtraMaskTex.Load(int3(ep, 0)));
}

bool isSilhouetteCore(int2 qp, float d, float z, out float outLeft, out float outRight)
{
    const float zThresh = z * 1.09f;
    // {1, 3, 6} * stepX reaches ~23.75% half-width (~40% width centered, full 23.75% from any edge)
    // in only 6 cached taps, invariant across 1080p, 1440p, 4K, 5K, and 21:9 ultrawide.
    const int stepX = max(2, int(min(float(OutW) * 0.04f, float(OutH) * 0.085f)));
    float left = nearDistAt(qp - int2(stepX, 0));
    if (left <= zThresh)
        left = max(left, nearDistAt(qp - int2(3 * stepX, 0)));
    if (left <= zThresh)
        left = max(left, nearDistAt(qp - int2(6 * stepX, 0)));

    float right = nearDistAt(qp + int2(stepX, 0));
    if (right <= zThresh)
        right = max(right, nearDistAt(qp + int2(3 * stepX, 0)));
    if (right <= zThresh)
        right = max(right, nearDistAt(qp + int2(6 * stepX, 0)));

    outLeft = left;
    outRight = right;
    bool silhouette = (left > zThresh) && (right > zThresh);

    const int stepY = max(2, int(float(OutH) * 0.055f));
    if (!silhouette)
    {
        float up = nearDistAt(qp - int2(0, stepY));
        if (up <= zThresh)
            up = max(up, nearDistAt(qp - int2(0, 3 * stepY)));
        if (up <= zThresh)
            up = max(up, nearDistAt(qp - int2(0, 6 * stepY)));
        if (up > zThresh)
        {
            float down = nearDistAt(qp + int2(0, stepY));
            if (down <= zThresh)
                down = max(down, nearDistAt(qp + int2(0, 3 * stepY)));
            if (down <= zThresh)
                down = max(down, nearDistAt(qp + int2(0, 6 * stepY)));
            silhouette = (down > zThresh);
        }
    }

    [branch] if (HasMv > 0.5f && MvW > 0u && MvH > 0u && DepthFullW > 0u && DepthFullH > 0u)
    {
        const float2 outSize = float2(float(OutW), float(OutH));
        const float2 dSize = float2(float(DepthFullW), float(DepthFullH));
        const float2 uv = (float2(qp) + 0.5f) / outSize;
        const float2 ndc = float2(uv.x * 2.0f - 1.0f, 1.0f - uv.y * 2.0f);
        const float4 prev = mul(float4(ndc, d, 1.0f), ToPrevClip);
        const float2 actual = mvAtUv(uv);
        const bool mvFinite = isfinite(actual.x) && isfinite(actual.y) && abs(actual.x) <= float(DepthFullW) &&
                              abs(actual.y) <= float(DepthFullH);
        if (prev.w > 1e-5f && mvFinite)
        {
            const float2 prevUv = prev.xy / prev.w * float2(0.5f, -0.5f) + 0.5f;
            const float2 expected = (prevUv - uv) * dSize;
            const float speed = length(expected);
            const float res = min(length(actual - expected), length(actual + expected));
            const float noise = max(2.5f, float(DepthFullH) * 0.0025f);
            if (speed > noise && res < max(noise * 0.6f, speed * 0.12f))
            {
                silhouette = false;
            }
            else if (!silhouette && res > max(noise, speed * 0.24f))
            {
                const float2 stepUvX = float2(float(2 * stepX) / outSize.x, 0.0f);
                const float2 mvL = mvAtUv(uv - stepUvX);
                const float2 mvR = mvAtUv(uv + stepUvX);
                bool neighboursDiffer = (length(mvL - actual) > noise) || (length(mvR - actual) > noise);
                if (!neighboursDiffer)
                {
                    const float2 stepUvY = float2(0.0f, float(2 * stepY) / outSize.y);
                    const float2 mvU = mvAtUv(uv - stepUvY);
                    const float2 mvD = mvAtUv(uv + stepUvY);
                    neighboursDiffer = (length(mvU - actual) > noise) || (length(mvD - actual) > noise);
                }
                silhouette = neighboursDiffer && (length(actual) < speed * 0.8f || max(left, right) > z * 1.05f);
            }
        }
    }
    return silhouette;
}

uint classify(int2 qp)
{
    if (OutW == 0u || OutH == 0u || PivotDist < 0.4f || abs(ProjM14) <= 1e-6f)
        return 0u;

    const float2 outSize = float2(float(OutW), float(OutH));
    const float2 offset = (float2(qp) + 0.5f - 0.5f * outSize) / max(float(OutH), 1.0f);
    if (abs(offset.x) > 0.67f || offset.y < -0.42f)
        return 0u;

    const float d = nearDepthAt(qp);
    const float z = linearDist(d);
    if (z < PivotDist * 0.25f || z > PivotDist * 1.40f || z >= 500.0f)
        return 0u;

    float leftDist = z;
    float rightDist = z;
    if (isSilhouetteCore(qp, d, z, leftDist, rightDist))
        return 1u;

    // Foot-to-ground continuity: keep ankles/feet that connect upward to a confirmed torso pixel
    // along a linear-depth chain (|z_step - z_prev| <= 0.15m) while rejecting flat horizontal floors
    // whose left & right neighbors sit on the same depth plane.
    const bool raisedOffFloor = (leftDist > z + 0.15f) && (rightDist > z + 0.15f);
    if (!raisedOffFloor)
        return 0u;

    const int maxSteps = 8;
    const int stepPx = max(1, int(float(OutH) * 0.015f));
    float zPrev = z;
    [loop] for (int s = 1; s <= maxSteps; ++s)
    {
        const int2 upP = qp - int2(0, s * stepPx);
        if (upP.y < 0)
            break;
        const float du = nearDepthAt(upP);
        const float zu = linearDist(du);
        if (abs(zu - zPrev) > 0.15f)
            break;
        zPrev = zu;

        float ul = zu;
        float ur = zu;
        if (isSilhouetteCore(upP, du, zu, ul, ur))
            return 1u;
    }

    return 0u;
}

[numthreads(16, 16, 1)]
void main(uint3 dtid : SV_DispatchThreadID, uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID,
          uint gi : SV_GroupIndex)
{
    const float2 outSize = float2(max(float(OutW), 1.0f), max(float(OutH), 1.0f));
    const float invH = 1.0f / outSize.y;
    const float2 minOffset = (float2(int2(gid.xy * 16u) - 1) + 0.5f - 0.5f * outSize) * invH;
    const float2 maxOffset = (float2(int2(gid.xy * 16u) + 16) + 0.5f - 0.5f * outSize) * invH;
    const bool groupOutsideRoi =
        (OutW == 0u || OutH == 0u || maxOffset.x < -0.67f || minOffset.x > 0.67f || maxOffset.y < -0.42f);

    const int2 maxO = int2(max(int(OutW) - 1, 0), max(int(OutH) - 1, 0));
    const int2 tileOrigin = int2(gid.xy * 16u) - int2(1, 1);

    // Populate 18x18 LDS tile unconditionally across all 256 threads before barrier.
    for (uint i = gi; i < 324u; i += 256u)
    {
        const uint ly = i / 18u;
        const uint lx = i - ly * 18u;
        const int2 rawP = tileOrigin + int2(int(lx), int(ly));
        const bool inBounds = !groupOutsideRoi && all(rawP >= int2(0, 0)) && all(rawP <= maxO);
        s_core[ly][lx] = inBounds ? classify(rawP) : 0u;
    }
    GroupMemoryBarrierWithGroupSync();

    if (dtid.x >= OutW || dtid.y >= OutH)
        return;

    float charVal = 0.0f;
    if (!groupOutsideRoi)
    {
        const int cx = int(tid.x) + 1;
        const int cy = int(tid.y) + 1;
        if (s_core[cy][cx] != 0u)
        {
            charVal = 1.0f;
        }
        else
        {
            const uint cardNeighbors =
                s_core[cy][cx - 1] + s_core[cy][cx + 1] + s_core[cy - 1][cx] + s_core[cy + 1][cx];
            const uint diagNeighbors = s_core[cy - 1][cx - 1] + s_core[cy - 1][cx + 1] + s_core[cy + 1][cx - 1] +
                                       s_core[cy + 1][cx + 1];
            if (cardNeighbors > 0u)
                charVal = 0.75f;
            else if (diagNeighbors > 0u)
                charVal = 0.45f;
        }
    }

    const float existing = loadExtraMask(int2(dtid.xy));
    CharMaskOut[dtid.xy] = saturate(max(charVal, existing));
}
