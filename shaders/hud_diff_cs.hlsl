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

float3 linearScrgbToPq(float3 c)
{
    // ST.2084 (PQ) perceptual encoding: scRGB 1.0 = 80 nits, normalized to 10000 nits.
    // Encode magnitude and restore sign so out-of-gamut negative scRGB never triggers pow NaN
    // and preserves signed perceptual deltas.
    const float m1 = 2610.0f / 16384.0f;
    const float m2 = 2523.0f / 32.0f;
    const float c1 = 3424.0f / 4096.0f;
    const float c2 = 2413.0f / 128.0f;
    const float c3 = 2392.0f / 128.0f;
    const float3 y = saturate(abs(c) * (80.0f / 10000.0f));
    const float3 ym1 = pow(max(y, 1e-12f), m1);
    const float3 pq = saturate(pow(max((c1 + c2 * ym1) / (1.0f + c3 * ym1), 1e-12f), m2));
    return sign(c) * pq * step(1e-12f, y);
}

float3 normalizeColor(float3 c, float mode)
{
    if (mode > 1.5f)
        return linearScrgbToPq(c);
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

    const float3 apart = abs(b - h);
    const float3 bClamped = saturate(b);
    const float3 hClamped = saturate(h);
    const bool isPq = (ColorMode > 0.5f);
    // In ST.2084 PQ (HDR10 / PQ-encoded scRGB), 1.0 is 10,000 nits whereas real game HUDs target
    // ~250-300 nits (PQ(250/10000) ~= 0.6020). Dividing by (1.0 - h) caps opaque 250-nit HDR HUDs
    // at ~0.43-0.60 alpha. Use a smooth UI peak ceiling that transitions from 250-nit PQ to 1.0
    // only when the underlying scene itself approaches or exceeds UI white.
    const float kHdrUiPeakPq = 0.6020f;
    const float3 litCeiling = isPq
                                  ? lerp(float3(kHdrUiPeakPq, kHdrUiPeakPq, kHdrUiPeakPq), float3(1.0f, 1.0f, 1.0f),
                                         smoothstep(kHdrUiPeakPq * 0.75f, 1.0f, hClamped))
                                  : float3(1.0f, 1.0f, 1.0f);
    const float3 lit = (bClamped - hClamped) / max(litCeiling - hClamped, 1.0f / 255.0f);
    const float3 dimmed = (hClamped - bClamped) / max(hClamped, 1.0f / 255.0f);
    // Preserve signed out-of-gamut scRGB deltas without dividing by negative/tiny h;
    // for in-gamut [0, 1] values max(lit, dimmed) is already >= abs(b - h).
    const float3 each = max(max(lit, dimmed), apart);

    const float gap = max(apart.r, max(apart.g, apart.b));
    const float baseLo = isPq ? (2.0f / 1023.0f) : (1.5f / 255.0f);
    const float baseHi = isPq ? (8.0f / 1023.0f) : (4.0f / 255.0f);
    const float scale = (DiffThreshold > 0.0f) ? clamp(DiffThreshold / 0.03f, 0.1f, 10.0f) : 1.0f;
    const float lo = baseLo * scale;
    const float hi = baseHi * scale;
    const float a = saturate(max(each.r, max(each.g, each.b))) * smoothstep(lo, hi, gap);

    UiColorAlphaOut[coord] = float4(0.0f, 0.0f, 0.0f, a);
}
