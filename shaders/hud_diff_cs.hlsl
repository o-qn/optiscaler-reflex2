// SM5.0 HUD coverage compute shader (precompiled via fxc /T cs_5_0 /E main).
// Produces Latewarp.UIColorAlpha alpha matching chasmlol's COVER_SOURCE.

Texture2D<float4> BackbufferTex : register(t0);
Texture2D<float4> HudlessTex : register(t1);
RWTexture2D<float4> UiColorAlphaOut : register(u0);

cbuffer HudDiffParams : register(b0)
{
    uint Width;
    uint Height;
    float Reserved0;
    float Reserved1;
};

[numthreads(8, 8, 1)]
void main(uint3 dtid : SV_DispatchThreadID)
{
    if (dtid.x >= Width || dtid.y >= Height)
        return;

    const int2 coord = int2(dtid.xy);
    const float3 b = saturate(BackbufferTex.Load(int3(coord, 0)).rgb);
    const float3 h = saturate(HudlessTex.Load(int3(coord, 0)).rgb);

    const float3 lit = (b - h) / max(1.0f - h, 1.0f / 255.0f);
    const float3 dimmed = (h - b) / max(h, 1.0f / 255.0f);
    const float3 each = max(lit, dimmed);

    const float3 apart = abs(b - h);
    const float gap = max(apart.r, max(apart.g, apart.b));
    const float a = saturate(max(each.r, max(each.g, each.b))) * smoothstep(1.5f / 255.0f, 4.0f / 255.0f, gap);

    UiColorAlphaOut[coord] = float4(0.0f, 0.0f, 0.0f, a);
}
