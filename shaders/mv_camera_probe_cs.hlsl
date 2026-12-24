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
    const int2 mvCoord = clamp(int2(u * float(MvWidth), v * float(MvHeight)), int2(0, 0), maxMv);
    const float2 mvRaw = MvTex.Load(int3(mvCoord, 0)).xy;
    const float2 mvPx = float2(mvRaw.x * MvScaleX, mvRaw.y * MvScaleY);

    float depth = 0.5f;
    if (HasDepth > 0.5f && DepthWidth > 0u && DepthHeight > 0u)
    {
        const int2 maxDepth = int2(int(DepthWidth) - 1, int(DepthHeight) - 1);
        const int2 depthCoord = clamp(int2(u * float(DepthWidth), v * float(DepthHeight)), int2(0, 0), maxDepth);
        depth = DepthTex.Load(int3(depthCoord, 0));
    }

    const bool finiteOk = isfinite(mvPx.x) && isfinite(mvPx.y) && isfinite(depth);
    ProbeOut[outCoord] = finiteOk ? float4(mvPx.x, mvPx.y, depth, 1.0f) : float4(0.0f, 0.0f, 0.5f, 0.0f);
}
