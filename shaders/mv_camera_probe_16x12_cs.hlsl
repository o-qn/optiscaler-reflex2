// SM5.0 16x12 depth-edge-filtered motion-vector camera probe shader (compiled via fxc /T cs_5_0 /E main).
// Samples a 16x12 (192-cell) full-frustum grid over [0.08, 0.92] into R32G32B32A32_FLOAT:
//   (mvPx.x, mvPx.y, depth, valid)
// Wider baseline significantly improves 6-DOF roll and translation conditioning versus the legacy 8x8 probe.
// Per cell: rejects depth-edge discontinuity neighborhoods and selects the L1 MV medoid among finite taps
// so weapons, characters, foliage, and reticles do not contaminate background rays.
// Plain SM5.0 Texture2D/RWTexture2D ops only (fxc and vkd3d-proton safe; zero InterlockedAdd).
//
// Resource & CB Layout (for future wiring):
//   t0: MvTex    (Texture2D<float4>, render-res motion vectors)
//   t1: DepthTex (Texture2D<float>, depth buffer)
//   u0: ProbeOut (RWTexture2D<float4>, 16x12 R32G32B32A32_FLOAT)
//   b0: MvProbe16x12Params (48B / 12 dwords root constants):
//         @0  uint MvWidth, @4 MvHeight, @8 DepthWidth, @12 DepthHeight,
//         @16 float MvScaleX, @20 MvScaleY, @24 HasDepth, @28 EdgeRelTol (<=0 uses 0.08),
//         @32 float MarginX (<=0 uses 0.08), @36 MarginY (<=0 uses 0.08), @40 Pad0, @44 Pad1

Texture2D<float4> MvTex : register(t0);
Texture2D<float> DepthTex : register(t1);
RWTexture2D<float4> ProbeOut : register(u0);

cbuffer MvProbe16x12Params : register(b0)
{
    uint MvWidth;
    uint MvHeight;
    uint DepthWidth;
    uint DepthHeight;
    float MvScaleX;
    float MvScaleY;
    float HasDepth;
    float EdgeRelTol;
    float MarginX;
    float MarginY;
    float Pad0;
    float Pad1;
};

float median9(float vals[9])
{
    // Insertion sort on 9 scalar registers; zero dynamic loop bounds for clean fxc codegen.
    [unroll] for (int i = 1; i < 9; ++i)
    {
        const float key = vals[i];
        int j = i - 1;
        [unroll] for (int k = 0; k < 8; ++k)
        {
            if (j >= 0 && vals[j] > key)
            {
                vals[j + 1] = vals[j];
                --j;
            }
        }
        vals[j + 1] = key;
    }
    return vals[4];
}

[numthreads(16, 12, 1)]
void main(uint3 dtid : SV_DispatchThreadID)
{
    if (dtid.x >= 16u || dtid.y >= 12u)
        return;

    const int2 outCoord = int2(dtid.xy);
    if (MvWidth == 0u || MvHeight == 0u)
    {
        ProbeOut[outCoord] = float4(0.0f, 0.0f, 0.5f, 0.0f);
        return;
    }

    const float mx = (MarginX > 0.0f && MarginX < 0.45f) ? MarginX : 0.08f;
    const float my = (MarginY > 0.0f && MarginY < 0.45f) ? MarginY : 0.08f;
    const float edgeTol = (EdgeRelTol > 0.0f) ? EdgeRelTol : 0.08f;
    const float u = mx + (float(dtid.x) + 0.5f) * ((1.0f - 2.0f * mx) / 16.0f);
    const float v = my + (float(dtid.y) + 0.5f) * ((1.0f - 2.0f * my) / 12.0f);

    const int2 maxMv = int2(int(MvWidth) - 1, int(MvHeight) - 1);
    const int2 mvCenter = clamp(int2(floor(float2(u, v) * float2(float(MvWidth), float(MvHeight)))), int2(0, 0), maxMv);
    const bool sampleDepth = (HasDepth > 0.5f && DepthWidth > 0u && DepthHeight > 0u);
    const int2 maxDepth = sampleDepth ? int2(int(DepthWidth) - 1, int(DepthHeight) - 1) : int2(0, 0);

    float2 mvSamples[9];
    float depthSamples[9];
    float depthSort[9];
    uint validCount = 0u;
    float minD = 3.402823466e+38f;
    float maxD = -3.402823466e+38f;

    [unroll] for (int oy = -1; oy <= 1; ++oy)
    {
        [unroll] for (int ox = -1; ox <= 1; ++ox)
        {
            const int2 mvCoord = clamp(mvCenter + int2(ox, oy), int2(0, 0), maxMv);
            const float2 mvRaw = MvTex.Load(int3(mvCoord, 0)).xy;
            const float2 mvPx = float2(mvRaw.x * MvScaleX, mvRaw.y * MvScaleY);

            float depth = 0.5f;
            if (sampleDepth)
            {
                const float2 tapUv = (float2(mvCoord) + 0.5f) / float2(float(MvWidth), float(MvHeight));
                const int2 depthCoord =
                    clamp(int2(floor(tapUv * float2(float(DepthWidth), float(DepthHeight)))), int2(0, 0), maxDepth);
                depth = DepthTex.Load(int3(depthCoord, 0));
            }

            const uint flatIdx = uint((oy + 1) * 3 + (ox + 1));
            depthSort[flatIdx] = isfinite(depth) ? depth : 0.0f;
            if (isfinite(mvPx.x) && isfinite(mvPx.y) && isfinite(depth))
            {
                mvSamples[validCount] = mvPx;
                depthSamples[validCount] = depth;
                minD = min(minD, depth);
                maxD = max(maxD, depth);
                ++validCount;
            }
        }
    }

    if (validCount == 0u)
    {
        ProbeOut[outCoord] = float4(0.0f, 0.0f, 0.5f, 0.0f);
        return;
    }

    // Reject depth-edge discontinuity cells so silhouette borders do not pollute background rays.
    if (sampleDepth)
    {
        const float medD = median9(depthSort);
        const float relSpan = (maxD - minD) / max(abs(medD), 1e-4f);
        if (!isfinite(relSpan) || relSpan > edgeTol)
        {
            ProbeOut[outCoord] = float4(0.0f, 0.0f, medD, 0.0f);
            return;
        }
    }

    uint bestIdx = 0u;
    float bestScore = 3.402823466e+38f;
    for (uint i = 0u; i < validCount; ++i)
    {
        float score = 0.0f;
        for (uint j = 0u; j < validCount; ++j)
        {
            const float2 diff = abs(mvSamples[i] - mvSamples[j]);
            score += diff.x + diff.y;
        }
        if (score < bestScore)
        {
            bestScore = score;
            bestIdx = i;
        }
    }

    ProbeOut[outCoord] = float4(mvSamples[bestIdx].x, mvSamples[bestIdx].y, depthSamples[bestIdx], 1.0f);
}
