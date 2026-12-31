// SM5.0 linear-light color-line premultiplied HUD matting shader (compiled via fxc /T cs_5_0 /E main).
// Solves B = alpha * U + (1 - alpha) * H in linear UI-peak units (1.0 == UiPeakNits):
//   - Recovers alpha = 1.0 on opaque 250-nit HDR10 PQ / FP16 scRGB HUDs (zero bleed-through).
//   - Recovers opaque dark HUDs over bright skies without washing out.
//   - Extracts clean premultiplied UI (UiPremul, alpha) via 3x3 color-line regression on moving
//     backgrounds behind semi-transparent UI so unwarped H never ghosts behind translucent HUDs.
//   - Suppresses isolated 1-px film grain/dither and closes solid mid-gray opaque UI interiors.
// Plain SM5.0 Texture2D/RWTexture2D ops only (fxc and vkd3d-proton safe).
//
// Resource & CB Layout (for Phase 3 engine wiring):
//   t0: BackbufferTex   (Texture2D<float4>, composited frame with HUD)
//   t1: HudlessTex      (Texture2D<float4>, clean HUD-less frame)
//   u0: UiColorAlphaOut (RWTexture2D<float4>, premultiplied UI + alpha)
//   b0: HudMatteParams (32B / 8 dwords root constants):
//         @0  uint Width, @4 Height,
//         @8  float ColorMode       (0 = SDR sRGB, 1 = HDR10 PQ, 2 = FP16 linear scRGB),
//         @12 float OutputMode      (0 = premul-encoded, 1 = premul-linear UI units, 2 = alpha-only),
//         @16 float DiffThreshold   (<= 0 uses default 0.03),
//         @20 float UiPeakNits      (<= 0 uses default 250.0 nits for HDR modes),
//         @24 float GrainSuppress   ([0..1], isolated 1-px noise rejection strength),
//         @28 float ClosureStrength ([0..1], solid mid-gray interior closure strength)

Texture2D<float4> BackbufferTex : register(t0);
Texture2D<float4> HudlessTex : register(t1);
RWTexture2D<float4> UiColorAlphaOut : register(u0);

cbuffer HudMatteParams : register(b0)
{
    uint Width;
    uint Height;
    float ColorMode;
    float OutputMode;
    float DiffThreshold;
    float UiPeakNits;
    float GrainSuppress;
    float ClosureStrength;
};

float3 sanitizeRgb(float3 c)
{
    return float3(isfinite(c.r) ? c.r : 0.0f, isfinite(c.g) ? c.g : 0.0f, isfinite(c.b) ? c.b : 0.0f);
}

float3 srgbToLinear(float3 c)
{
    const float3 x = saturate(c);
    const float3 lo = x / 12.92f;
    const float3 hi = pow(max((x + 0.055f) / 1.055f, 1e-12f), 2.4f);
    return lerp(lo, hi, step(0.04045f, x));
}

float3 linearToSrgb(float3 c)
{
    const float3 x = saturate(c);
    const float3 lo = x * 12.92f;
    const float3 hi = 1.055f * pow(max(x, 1e-12f), 1.0f / 2.4f) - 0.055f;
    return lerp(lo, hi, step(0.0031308f, x));
}

float3 pqToLinearNits(float3 p)
{
    const float m1 = 2610.0f / 16384.0f;
    const float m2 = 2523.0f / 32.0f;
    const float c1 = 3424.0f / 4096.0f;
    const float c2 = 2413.0f / 128.0f;
    const float c3 = 2392.0f / 128.0f;
    const float3 x = saturate(p);
    const float3 xp = pow(max(x, 1e-12f), 1.0f / m2);
    const float3 num = max(xp - c1, 0.0f);
    const float3 den = max(c2 - c3 * xp, 1e-6f);
    const float3 y = pow(max(num / den, 1e-12f), 1.0f / m1);
    return 10000.0f * y * step(1e-12f, num);
}

float3 linearNitsToPq(float3 nits)
{
    const float m1 = 2610.0f / 16384.0f;
    const float m2 = 2523.0f / 32.0f;
    const float c1 = 3424.0f / 4096.0f;
    const float c2 = 2413.0f / 128.0f;
    const float c3 = 2392.0f / 128.0f;
    const float3 y = saturate(max(nits, 0.0f) / 10000.0f);
    const float3 ym1 = pow(max(y, 1e-12f), m1);
    const float3 pq = saturate(pow(max((c1 + c2 * ym1) / (1.0f + c3 * ym1), 1e-12f), m2));
    return pq * step(1e-12f, y);
}

float3 decodeToLinearUi(float3 raw, float mode, float peakNits)
{
    const float3 c = sanitizeRgb(raw);
    if (mode > 1.5f)
        return c * (80.0f / peakNits); // FP16 linear scRGB (1.0 = 80 nits)
    if (mode > 0.5f)
        return pqToLinearNits(c) / peakNits; // HDR10 PQ
    return srgbToLinear(c);
}

float3 encodeFromLinearUi(float3 linUi, float mode, float peakNits)
{
    const float3 c = sanitizeRgb(linUi);
    if (mode > 1.5f)
        return c * (peakNits / 80.0f);
    if (mode > 0.5f)
        return linearNitsToPq(c * peakNits);
    return linearToSrgb(c);
}

float3 perceptualForGap(float3 raw, float mode)
{
    const float3 c = sanitizeRgb(raw);
    if (mode > 1.5f)
    {
        const float3 y = saturate(abs(c) * (80.0f / 10000.0f));
        const float3 s = sign(c);
        return s * linearNitsToPq(y * 10000.0f);
    }
    return saturate(c);
}

float singlePixelTightBound(float3 bLin, float3 hLin)
{
    const float3 bP = max(bLin, 0.0f);
    const float3 hP = max(hLin, 0.0f);
    // For hP >= 1.0 (above UI peak white), (bP - hP) / (1 - hP) is invalid for brightening;
    // rely on color-line regression (dB = (1 - a) * dH) instead of saturating to 1.0.
    const float3 litDen = max(1.0f - hP, 1.0f / 255.0f);
    const float3 lit = (bP - hP) / litDen * step(hP, 1.0f - 1.0f / 255.0f);
    const float3 dim = (hP - bP) / max(hP, 1.0f / 255.0f);
    const float3 each = max(lit, dim);
    return saturate(max(each.r, max(each.g, each.b)));
}

float singlePixelFlatBound(float3 bLin, float3 hLin)
{
    const float3 bP = max(bLin, 0.0f);
    const float3 hP = max(hLin, 0.0f);
    const float3 lit = (bP - hP) / max(1.0f - hP, 1.0f / 255.0f);
    const float3 dim = (hP - bP) / max(hP, 1.0f / 255.0f);
    const float3 apart = abs(bLin - hLin);
    const float3 each = max(max(lit, dim), apart);
    return saturate(max(each.r, max(each.g, each.b)));
}

float maxRgb(float3 v) { return max(v.r, max(v.g, v.b)); }

[numthreads(8, 8, 1)]
void main(uint3 dtid : SV_DispatchThreadID)
{
    if (dtid.x >= Width || dtid.y >= Height)
        return;

    const int2 coord = int2(dtid.xy);
    const int2 maxC = int2(int(Width) - 1, int(Height) - 1);
    const float peakNits = (UiPeakNits > 1.0f) ? UiPeakNits : 250.0f;
    const bool isPq = (ColorMode > 0.5f);
    const float baseLo = isPq ? (2.0f / 1023.0f) : (1.5f / 255.0f);
    const float baseHi = isPq ? (8.0f / 1023.0f) : (4.0f / 255.0f);
    const float scale = (DiffThreshold > 0.0f) ? clamp(DiffThreshold / 0.03f, 0.1f, 10.0f) : 1.0f;
    const float lo = baseLo * scale;
    const float hi = baseHi * scale;

    const float3 rawBc = BackbufferTex.Load(int3(coord, 0)).rgb;
    const float3 rawHc = HudlessTex.Load(int3(coord, 0)).rgb;
    const float3 bCenter = decodeToLinearUi(rawBc, ColorMode, peakNits);
    const float3 hCenter = decodeToLinearUi(rawHc, ColorMode, peakNits);
    const float gapCenter = maxRgb(abs(perceptualForGap(rawBc, ColorMode) - perceptualForGap(rawHc, ColorMode)));

    const float tightBound = singlePixelTightBound(bCenter, hCenter);
    const float flatBound = singlePixelFlatBound(bCenter, hCenter);
    const float gateCenter = smoothstep(lo, hi, gapCenter);

    // Accumulate 3x3 neighborhood stats for:
    //   1. Color-line regression: dB ~= (1 - alpha) * dH
    //   2. Isolated 1-px grain/dither rejection
    //   3. Solid mid-gray opaque interior closure
    float sumBH = 0.0f;
    float sumHH = 0.0f;
    float sumBB = 0.0f;
    int activeNeighbors = 0;
    int strongNeighbors = 0;

    [unroll] for (int oy = -1; oy <= 1; ++oy)
    {
        [unroll] for (int ox = -1; ox <= 1; ++ox)
        {
            if (ox == 0 && oy == 0)
                continue;
            const int2 nc = clamp(coord + int2(ox, oy), int2(0, 0), maxC);
            const float3 rawBn = BackbufferTex.Load(int3(nc, 0)).rgb;
            const float3 rawHn = HudlessTex.Load(int3(nc, 0)).rgb;
            const float3 bn = decodeToLinearUi(rawBn, ColorMode, peakNits);
            const float3 hn = decodeToLinearUi(rawHn, ColorMode, peakNits);

            const float gapN = maxRgb(abs(perceptualForGap(rawBn, ColorMode) - perceptualForGap(rawHn, ColorMode)));
            if (gapN > lo)
            {
                ++activeNeighbors;
                const float an = singlePixelFlatBound(bn, hn) * smoothstep(lo, hi, gapN);
                if (an >= 0.70f)
                    ++strongNeighbors;
            }

            const float3 dB = bn - bCenter;
            const float3 dH = hn - hCenter;
            sumBH += dot(dB, dH);
            sumHH += dot(dH, dH);
            sumBB += dot(dB, dB);
        }
    }

    float alpha = flatBound * gateCenter;

    // Color-line matting refinement when background H varies cleanly across the 3x3 patch.
    // Uses tightBound (without raw |B - H| apart) so translucent UI over >UiPeakNits HDR highlights
    // recovers true alpha instead of saturating to 1.0 and trapping the bright background.
    if (sumHH > 0.002f && gapCenter > lo)
    {
        const float oneMinusA = clamp(sumBH / sumHH, 0.0f, 1.0f);
        const float residualSq = max(sumBB - 2.0f * oneMinusA * sumBH + oneMinusA * oneMinusA * sumHH, 0.0f);
        const float fitQuality = 1.0f - saturate(residualSq / max(sumHH * 0.25f, 1e-4f));
        const float aLine = 1.0f - oneMinusA;
        if (fitQuality > 0.5f)
            alpha = lerp(alpha, max(aLine, tightBound) * gateCenter, fitQuality);
    }

    // Isolated 1-px grain/dither suppression (preserve bright high-contrast 1-px crosshair dots).
    if (GrainSuppress > 0.01f && activeNeighbors == 0 && gapCenter < hi * 4.0f)
        alpha *= (1.0f - saturate(GrainSuppress));

    // Solid mid-gray opaque UI interior closure when surrounded by high-alpha border pixels.
    if (ClosureStrength > 0.01f && alpha < 0.5f && strongNeighbors >= 5)
        alpha = lerp(alpha, 1.0f, saturate(ClosureStrength));

    alpha = saturate(alpha);

    if (OutputMode > 1.5f)
    {
        UiColorAlphaOut[coord] = float4(0.0f, 0.0f, 0.0f, alpha);
        return;
    }

    float3 uiPremul = bCenter - (1.0f - alpha) * hCenter;
    if (ColorMode < 1.5f)
        uiPremul = max(uiPremul, 0.0f);
    uiPremul = sanitizeRgb(uiPremul);

    const float3 outRgb = (OutputMode > 0.5f) ? uiPremul : encodeFromLinearUi(uiPremul, ColorMode, peakNits);
    UiColorAlphaOut[coord] = float4(sanitizeRgb(outRgb), alpha);
}
