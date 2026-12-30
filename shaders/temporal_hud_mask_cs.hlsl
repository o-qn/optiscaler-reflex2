// SM5.0 temporal static-HUD mask + optional gun depth union shader (precompiled via fxc /T cs_5_0 /E main).
// Produces full-resolution Latewarp.NoWarpMask combining 3x3 filtered static-HUD confidence with gun depth mask.

Texture2D<float> HudConfTex : register(t0);
Texture2D<float> DepthTex : register(t1);
RWTexture2D<float> MaskOut : register(u0);

cbuffer TemporalMaskParams : register(b0)
{
    uint Width;
    uint Height;
    uint DepthWidth;
    uint DepthHeight;
    float NearestDepth;
    float DepthInverted;
    float UseGunMask;
    float Threshold;
};

groupshared float s_conf[10][10];

[numthreads(8, 8, 1)]
void main(uint3 dtid : SV_DispatchThreadID, uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID,
          uint gi : SV_GroupIndex)
{
    if (Width == 0u || Height == 0u)
        return;

    const int2 maxCoord = int2(int(Width) - 1, int(Height) - 1);
    const int2 tileOrigin = int2(gid.xy * 8u) - int2(1, 1);

    // Cooperatively load the 10x10 neighborhood tile into LDS (100 loads vs 576 global loads per 8x8 group).
    for (uint i = gi; i < 100u; i += 64u)
    {
        const uint ly = i / 10u;
        const uint lx = i - ly * 10u;
        const int2 srcCoord = clamp(tileOrigin + int2(int(lx), int(ly)), int2(0, 0), maxCoord);
        s_conf[ly][lx] = HudConfTex.Load(int3(srcCoord, 0));
    }
    GroupMemoryBarrierWithGroupSync();

    if (dtid.x >= Width || dtid.y >= Height)
        return;

    const int2 coord = int2(dtid.xy);
    const int cx = int(tid.x) + 1;
    const int cy = int(tid.y) + 1;
    const float center = s_conf[cy][cx];
    int strongNeighbors = 0;
    float maxNeighbor = 0.0f;

    [unroll]
    for (int dy = -1; dy <= 1; ++dy)
    {
        [unroll]
        for (int dx = -1; dx <= 1; ++dx)
        {
            if (dx == 0 && dy == 0)
                continue;
            const float v = s_conf[cy + dy][cx + dx];
            if (v >= Threshold)
                ++strongNeighbors;
            maxNeighbor = max(maxNeighbor, v);
        }
    }

    // Interior-preserving morphological closing: bridge low-confidence holes enclosed on opposing
    // sides by confirmed static-HUD pixels without dilating outward into the 3D scene.
    const bool horizBridge = (s_conf[cy][cx - 1] >= Threshold) && (s_conf[cy][cx + 1] >= Threshold);
    const bool vertBridge = (s_conf[cy - 1][cx] >= Threshold) && (s_conf[cy + 1][cx] >= Threshold);
    const bool enclosedInterior = (horizBridge && vertBridge) || (strongNeighbors >= 5);

    const bool isHud = (center >= Threshold && (strongNeighbors >= 1 || center >= 0.85f)) ||
                       (center >= Threshold * 0.56f && maxNeighbor >= 0.75f && strongNeighbors >= 2) ||
                       enclosedInterior;

    bool held = false;
    if (UseGunMask > 0.5f && DepthWidth > 0u && DepthHeight > 0u)
    {
        const float2 uv = (float2(dtid.xy) + 0.5f) / max(float2(float(Width), float(Height)), float2(1.0f, 1.0f));
        const int2 depthSize = int2(int(DepthWidth), int(DepthHeight));
        const int2 dp =
            clamp(int2(uv * float2(float(DepthWidth), float(DepthHeight))), int2(0, 0), depthSize - int2(1, 1));
        const float d = DepthTex.Load(int3(dp, 0));
        held = (DepthInverted > 0.5f) ? (d > NearestDepth) : (d < NearestDepth);
    }

    MaskOut[coord] = (isHud || held) ? 1.0f : 0.0f;
}
