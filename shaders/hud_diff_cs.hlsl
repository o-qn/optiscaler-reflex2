// SM5.0 HUD coverage compute shader (precompiled via fxc /T cs_5_0 /E main).
// Produces Latewarp.UIColorAlpha alpha matching chasmlol's COVER_SOURCE.

Texture2D<float4> BackbufferTex : register(t0);
Texture2D<float4> HudlessTex : register(t1);
RWTexture2D<float4> UiColorAlphaOut : register(u0);

cbuffer HudDiffParams : register(b0)
{
    uint Width;
    uint Height;
    float ColorMode; // 0 = 8-bit SDR UNORM, 1 = 10-bit HDR10 PQ UNORM, 2 = FP16 linear scRGB
    float DiffThreshold; // <= 0 uses default 0.03; scales smoothstep band proportionally around 0.03
};

float3 normalizeColor(float3 c, float mode)
{
    if (mode > 1.5f)
    {
        // FP16 linear scRGB: monotonic Reinhard compression so highlights > 1.0 never clip.
        const float3 pos = max(c, 0.0f);
        return pos / (1.0f + pos);
    }
    return saturate(c);
}

[numthreads(8, 8, 1)]
void main(uint3 dtid : SV_DispatchThreadID)
{
    if (dtid.x >= Width || dtid.y >= Height)
        return;

    const int2 coord = int2(dtid.xy);
    const float3 b = normalizeColor(BackbufferTex.Load(int3(coord, 0)).rgb, ColorMode);
    const float3 h = normalizeColor(HudlessTex.Load(int3(coord, 0)).rgb, ColorMode);

    const float3 lit = (b - h) / max(1.0f - h, 1.0f / 255.0f);
    const float3 dimmed = (h - b) / max(h, 1.0f / 255.0f);
    const float3 each = max(lit, dimmed);

    const float3 apart = abs(b - h);
    const float gap = max(apart.r, max(apart.g, apart.b));
    const bool isPq10 = (ColorMode > 0.5f && ColorMode < 1.5f);
    const float baseLo = isPq10 ? (2.0f / 1023.0f) : (1.5f / 255.0f);
    const float baseHi = isPq10 ? (8.0f / 1023.0f) : (4.0f / 255.0f);
    const float scale = (DiffThreshold > 0.0f) ? clamp(DiffThreshold / 0.03f, 0.1f, 10.0f) : 1.0f;
    const float lo = baseLo * scale;
    const float hi = baseHi * scale;
    const float a = saturate(max(each.r, max(each.g, each.b))) * smoothstep(lo, hi, gap);

    UiColorAlphaOut[coord] = float4(0.0f, 0.0f, 0.0f, a);
}
