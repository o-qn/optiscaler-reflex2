// SM5.0 temporal static-HUD confidence update shader (precompiled via fxc /T cs_5_0 /E main).
// Compares consecutive unwarped backbuffers using the camera turn matrix ToPrev to promote
// screen-static HUD pixels while rejecting flat sky and moving world geometry.

Texture2D<float4> CurBackbuffer : register(t0);
Texture2D<float4> PrevBackbuffer : register(t1);
Texture2D<float> PrevConf : register(t2);
RWTexture2D<float> OutConf : register(u0);
SamplerState LinearClamp : register(s0);

cbuffer TemporalCameras : register(b0)
{
    row_major float4x4 ToPrev;
    row_major float4x4 FromPrev;
};

cbuffer TemporalParams : register(b1)
{
    uint Width;
    uint Height;
    float FarZ;
    float ColorMode; // 0 = 8-bit SDR UNORM, 1 = 10-bit HDR10 PQ UNORM, 2 = FP16 linear scRGB
    float ResetMask;
    float HasTurn;
    float StillTol;
    float BgMoveMin;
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

float maxRgb(float3 v) { return max(v.r, max(v.g, v.b)); }

[numthreads(8, 8, 1)]
void main(uint3 dtid : SV_DispatchThreadID)
{
    if (dtid.x >= Width || dtid.y >= Height)
        return;

    const int2 coord = int2(dtid.xy);
    if (ResetMask > 0.5f)
    {
        OutConf[coord] = 0.0f;
        return;
    }

    float conf = PrevConf.Load(int3(coord, 0));
    const float3 cNow = normalizeColor(CurBackbuffer.Load(int3(coord, 0)).rgb, ColorMode);
    const float3 cPrev = normalizeColor(PrevBackbuffer.Load(int3(coord, 0)).rgb, ColorMode);
    const float stillErr = maxRgb(abs(cNow - cPrev));

    const float2 size = float2(float(Width), float(Height));
    const float2 at = float2(dtid.xy) + 0.5f;
    const float2 ndc = float2(at.x / size.x * 2.0f - 1.0f, 1.0f - at.y / size.y * 2.0f);
    const float4 prevClip = mul(float4(ndc, FarZ, 1.0f), ToPrev);
    const bool validW = (prevClip.w > 1e-6f);
    const float2 prevNdc = validW ? (prevClip.xy / prevClip.w) : float2(10.0f, 10.0f);
    const float2 moved = float2(prevNdc.x - ndc.x, ndc.y - prevNdc.y) * size * 0.5f;
    const float shift = length(moved);
    const bool inBounds = validW && abs(prevNdc.x) <= 0.995f && abs(prevNdc.y) <= 0.995f;

    if (HasTurn > 0.5f && inBounds && shift >= 2.25f)
    {
        const float2 prevUv = saturate((at + moved) / size);
        const float3 cPrevQ = normalizeColor(PrevBackbuffer.SampleLevel(LinearClamp, prevUv, 0.0f).rgb, ColorMode);
        const float bgChange = maxRgb(abs(cPrevQ - cPrev));
        const float reprojErr = maxRgb(abs(cNow - cPrevQ));
        const bool tracksWorld = (reprojErr < stillErr * 0.85f && reprojErr < StillTol * 1.6f);
        const bool largeUnexplainedShift = (stillErr > max(StillTol * 2.5f, bgChange * 0.72f));

        if (tracksWorld || largeUnexplainedShift)
        {
            // Pixel tracks the reprojected world or changed abruptly without matching a static overlay: fast decay.
            conf = max(0.0f, conf * 0.25f - 0.20f);
        }
        else if (stillErr <= StillTol && bgChange >= BgMoveMin &&
                 reprojErr >= max(BgMoveMin * 0.85f, stillErr * 2.0f + 0.02f))
        {
            // Strong opaque static HUD evidence: world texture scrolled past while pixel stayed frozen.
            conf = min(1.0f, conf + 0.34f);
        }
        else if (bgChange >= BgMoveMin * 1.4f && stillErr <= min(bgChange * 0.58f, StillTol * 4.0f) &&
                 reprojErr >= stillErr * 1.65f + StillTol)
        {
            // Semi-transparent static HUD evidence: background scrolled behind a translucent overlay so
            // stillErr scales with (1 - alpha) * bgChange while remaining well below both bgChange and reprojErr.
            conf = min(1.0f, conf + 0.14f);
        }
        else if (stillErr > StillTol * 1.8f && stillErr < bgChange * 0.72f && reprojErr > stillErr)
        {
            // High-contrast background behind a translucent overlay: hold gently instead of wiping confidence.
            conf *= 0.92f;
        }
        else
        {
            // Ambiguous / flat sky: gentle decay, never falsely promote.
            conf *= 0.992f;
        }
    }
    else
    {
        // Still or out-of-bounds frame: drop rapidly if pixel changes, else hold steady.
        if (stillErr > StillTol * 2.2f)
            conf = max(0.0f, conf * 0.45f - 0.10f);
        else
            conf *= 0.999f;
    }

    OutConf[coord] = saturate(conf);
}
