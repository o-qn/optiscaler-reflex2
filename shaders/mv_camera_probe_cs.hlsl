// SM5.0 motion-vector camera probe shader (precompiled via fxc /T cs_5_0 /E main).
// Samples an 8x8 grid over the central 60% of the screen into an R32G32B32A32_FLOAT texture:
//   (mvPx.x, mvPx.y, depth, valid)
// Used to estimate frame-to-frame camera rotation for auto-sensitivity without Streamline constants.

Texture2D<float4> MvTex : register(t0);
Texture2D<float> DepthTex : register(t1);
RWTexture2D<float4> ProbeOut : register(u0);

cbuffer MvProbeParams : register(b0)
{
    uint MvWidth;
    uint MvHeight;
    uint DepthWidth;
    uint DepthHeight;
    float MvScaleX;
    float MvScaleY;
    float HasDepth;
    float Pad0;
};

[numthreads(8, 8, 1)]
void main(uint3 dtid : SV_DispatchThreadID)
{
    if (dtid.x >= 8u || dtid.y >= 8u)
        return;

    const int2 outCoord = int2(dtid.xy);
    if (MvWidth == 0u || MvHeight == 0u)
    {
        ProbeOut[outCoord] = float4(0.0f, 0.0f, 0.5f, 0.0f);
        return;
    }

    const float u = 0.20f + (float(dtid.x) + 0.5f) * (0.60f / 8.0f);
    const float v = 0.20f + (float(dtid.y) + 0.5f) * (0.60f / 8.0f);

    const int2 maxMv = int2(int(MvWidth) - 1, int(MvHeight) - 1);
    const int2 mvCenter = clamp(int2(floor(float2(u, v) * float2(float(MvWidth), float(MvHeight)))), int2(0, 0), maxMv);
    const bool sampleDepth = (HasDepth > 0.5f && DepthWidth > 0u && DepthHeight > 0u);
    const int2 maxDepth = sampleDepth ? int2(int(DepthWidth) - 1, int(DepthHeight) - 1) : int2(0, 0);

    // Sample a 3x3 neighborhood per grid cell and select the L1 MV medoid among finite taps
    // so single-pixel foliage, particles, depth discontinuities, or reticles do not corrupt calibration.
    float2 mvSamples[9];
    float depthSamples[9];
    uint validCount = 0u;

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

            if (isfinite(mvPx.x) && isfinite(mvPx.y) && isfinite(depth))
            {
                mvSamples[validCount] = mvPx;
                depthSamples[validCount] = depth;
                ++validCount;
            }
        }
    }

    if (validCount == 0u)
    {
        ProbeOut[outCoord] = float4(0.0f, 0.0f, 0.5f, 0.0f);
        return;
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
