// SM5.0 HUD difference mask compute shader (precompilable via fxc /T cs_5_0 /E main).
// Produces Latewarp.UIColorAlpha: RGB = final backbuffer UI color, A = HUD coverage [0..1].

Texture2D<float4> BackbufferTex : register(t0);
Texture2D<float4> HudlessTex : register(t1);
RWTexture2D<float4> UiColorAlphaOut : register(u0);

cbuffer HudDiffParams : register(b0)
{
    uint Width;
    uint Height;
    float Threshold;
    float Reserved;
};

[numthreads(8, 8, 1)]
void main(uint3 dtid : SV_DispatchThreadID)
{
    if (dtid.x >= Width || dtid.y >= Height)
        return;

    const int2 coord = int2(dtid.xy);
    const float3 bb = BackbufferTex.Load(int3(coord, 0)).rgb;
    const float3 hl = HudlessTex.Load(int3(coord, 0)).rgb;

    const float3 diff = abs(bb - hl);
    const float maxDiff = max(diff.r, max(diff.g, diff.b));

    const float softness = max(Threshold, 0.005f);
    const float alpha = saturate((maxDiff - Threshold * 0.5f) / softness);

    UiColorAlphaOut[coord] = float4(bb, alpha);
}
