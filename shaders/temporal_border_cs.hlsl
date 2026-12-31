// SM5.0 temporal previous-frame border reprojection + 2D edge-guided inpaint fallback (fxc cs_5_0).
// Separate SRV -> UAV so no TypedUAVLoadAdditionalFormats support is required on SDR/HDR10/scRGB/BGRA.
//   Interior valid pixels: pure pass-through copy.
//   Uncovered border pixels:
//     1. Primary: reproject via ToPrevDrawn into PrevBackbufferTex (rejecting masked regions & margins).
//     2. Fallback: depth- & perceptual-luma-weighted 2D reflected edge blur with smooth 5-px seam ramp.

Texture2D<float4> PictureTex : register(t0);
Texture2D<float4> PrevBackbufferTex : register(t1);
Texture2D<float> NoWarpMaskTex : register(t2);
Texture2D<float> DepthTex : register(t3);
Texture2D<float> PrevNoWarpMaskTex : register(t4);
RWTexture2D<float4> OutputTex : register(u0);
SamplerState LinearClamp : register(s0);

cbuffer TemporalBorderCameras : register(b0)
{
    row_major float4x4 ToDrawn;     // target clip -> current rendered clip
    row_major float4x4 FromDrawn;   // current rendered clip -> target clip
    row_major float4x4 ToPrevDrawn; // target clip -> previous rendered clip
};

cbuffer TemporalBorderParams : register(b1)
{
    uint Width;
    uint Height;
    float FarZ;
    float Strength;
    float HasPrevFrame;
    float HasMask;
    float HasPrevMask;
    float PadMarginUv;
    float MaskWidth;
    float MaskHeight;
    float HasDepth;
    float PrevMaskWidth;
    float PrevMaskHeight;
    float Pad0;
    float Pad1;
    float Pad2;
};

float maskAt(int2 p, float2 size)
{
    if (HasMask <= 0.5f || MaskWidth <= 0.5f || MaskHeight <= 0.5f)
        return 0.0f;
    const float2 uv = (float2(p) + 0.5f) / size;
    const int2 maxM = int2(max(int(MaskWidth) - 1, 0), max(int(MaskHeight) - 1, 0));
    const int2 mp = clamp(int2(floor(saturate(uv) * float2(MaskWidth, MaskHeight))), int2(0, 0), maxM);
    return NoWarpMaskTex.Load(int3(mp, 0));
}

float maskSample(float2 uv, float enabled)
{
    if (enabled <= 0.5f || MaskWidth <= 0.5f || MaskHeight <= 0.5f)
        return 0.0f;
    uint texW = 0u;
    uint texH = 0u;
    NoWarpMaskTex.GetDimensions(texW, texH);
    if (texW == 0u || texH == 0u)
        return 0.0f;
    const float2 texSize = float2(float(texW), float(texH));
    const float2 maskSize = float2(MaskWidth, MaskHeight);
    const float2 minUv = float2(0.5f, 0.5f) / texSize;
    const float2 maxUv = max(minUv, (maskSize - 0.5f) / texSize);
    const float2 scaledUv = clamp(saturate(uv) * (maskSize / texSize), minUv, maxUv);
    return NoWarpMaskTex.SampleLevel(LinearClamp, scaledUv, 0.0f);
}

float prevMaskSample(float2 uv, float enabled)
{
    if (enabled <= 0.5f || PrevMaskWidth <= 0.5f || PrevMaskHeight <= 0.5f)
        return 0.0f;
    uint texW = 0u;
    uint texH = 0u;
    PrevNoWarpMaskTex.GetDimensions(texW, texH);
    if (texW == 0u || texH == 0u)
        return 0.0f;
    const float2 texSize = float2(float(texW), float(texH));
    const float2 maskSize = float2(PrevMaskWidth, PrevMaskHeight);
    const float2 minUv = float2(0.5f, 0.5f) / texSize;
    const float2 maxUv = max(minUv, (maskSize - 0.5f) / texSize);
    const float2 scaledUv = clamp(saturate(uv) * (maskSize / texSize), minUv, maxUv);
    return PrevNoWarpMaskTex.SampleLevel(LinearClamp, scaledUv, 0.0f);
}

float perceptualLuma(float3 rgb)
{
    // Matches PR 3 edge_blur_cs.hlsl: keeps [0, 1] SDR/PQ linear without double-compression,
    // and compresses FP16 linear scRGB highlights (>1.0) logarithmically.
    const float y = max(0.0f, dot(rgb, float3(0.2126f, 0.7152f, 0.0722f)));
    return (y <= 1.0f) ? y : (1.0f + 0.25f * log2(y));
}

float3 fallbackInpaint(float2 at, float2 size, float4 from, float3 fallbackRgb)
{
    if (Strength <= 0.01f)
        return fallbackRgb;

    const float2 limit = (1.0f - 1.0f / size) * from.w;
    const float2 reflected = 2.0f * clamp(from.xy, -limit, limit) - from.xy;
    const float4 back = mul(float4(reflected, from.zw), FromDrawn);
    if (back.w <= 1e-6f)
        return fallbackRgb;

    const float2 centre = clamp((back.xy / back.w * float2(0.5f, -0.5f) + 0.5f) * size, float2(0.5f, 0.5f), size - 0.5f);
    const float2 centreUv = centre / size;
    const bool hasRef = (maskSample(centreUv, HasMask) < 0.05f);
    const float refLuma = hasRef ? perceptualLuma(PictureTex.SampleLevel(LinearClamp, centreUv, 0.0f).rgb) : 0.0f;
    const bool useDepth = (HasDepth > 0.5f && hasRef);
    const float refDepth = useDepth ? DepthTex.SampleLevel(LinearClamp, centreUv, 0.0f) : 0.0f;

    const float2 delta = centre - at;
    const float dLen = max(length(delta), 1.0f);
    const float2 dir = delta / dLen;
    const float2 perp = float2(-dir.y, dir.x) * min(dLen * 0.08f * Strength, 3.0f);
    const float2 span = delta * min(0.2f * Strength, 32.0f / dLen);

    float3 sum = float3(0.0f, 0.0f, 0.0f);
    float weight = 0.0f;
    [unroll] for (int i = 0; i < 8; ++i)
    {
        const float side = ((i & 1) != 0) ? 0.5f : -0.5f;
        const float2 q = centre + span * ((float(i) + 0.5f) * 0.25f - 1.0f) + perp * side;
        const bool inBounds = all(q >= float2(0.0f, 0.0f)) && all(q < size);
        const float2 uv = saturate(q / size);
        const bool validTap = inBounds && (maskSample(uv, HasMask) < 0.05f);
        const float3 tapCol = PictureTex.SampleLevel(LinearClamp, uv, 0.0f).rgb;
        if (validTap && isfinite(tapCol.r) && isfinite(tapCol.g) && isfinite(tapCol.b))
        {
            const float dl = perceptualLuma(tapCol) - refLuma;
            float w = hasRef ? max(exp(-16.0f * dl * dl), 1e-4f) : 1.0f;
            if (useDepth)
            {
                const float dz = DepthTex.SampleLevel(LinearClamp, uv, 0.0f) - refDepth;
                w *= max(exp(-12.0f * dz * dz), 1e-3f);
            }
            sum += tapCol * w;
            weight += w;
        }
    }

    if (weight <= 1e-5f)
    {
        const float2 qFallback = clamp(centre + 2.0f * dir, float2(0.5f, 0.5f), size - 0.5f);
        const float2 uvFallback = qFallback / size;
        if (maskSample(uvFallback, HasMask) < 0.05f)
        {
            const float3 col = PictureTex.SampleLevel(LinearClamp, uvFallback, 0.0f).rgb;
            if (isfinite(col.r) && isfinite(col.g) && isfinite(col.b))
                return col;
        }
        return fallbackRgb;
    }

    return sum / weight;
}

[numthreads(8, 8, 1)]
void main(uint3 dtid : SV_DispatchThreadID)
{
    if (dtid.x >= Width || dtid.y >= Height)
        return;

    const int2 coord = int2(dtid.xy);
    const float4 here = PictureTex.Load(int3(coord, 0));
    const float2 size = float2(float(Width), float(Height));
    const float2 at = float2(dtid.xy) + 0.5f;
    const float2 ndc = at / size * float2(2.0f, -2.0f) + float2(-1.0f, 1.0f);
    const float4 from = mul(float4(ndc, FarZ, 1.0f), ToDrawn);

    // Interior valid pixels pass straight through without extra texture fetches.
    if (from.w <= 1e-6f || all(abs(from.xy) <= from.w) || maskAt(coord, size) >= 0.5f)
    {
        OutputTex[coord] = here;
        return;
    }

    const float2 overPx = max(abs(from.xy) / from.w - 1.0f, 0.0f) * (0.5f * size);
    const float borderDistPx = max(overPx.x, overPx.y);
    const float seamRamp = smoothstep(0.0f, 5.0f, borderDistPx);

    // Stage 1: Temporal previous-frame reprojection into PrevBackbufferTex.
    float prevConf = 0.0f;
    float3 prevCol = here.rgb;
    [branch] if (HasPrevFrame > 0.5f)
    {
        const float4 prevClip = mul(float4(ndc, FarZ, 1.0f), ToPrevDrawn);
        if (prevClip.w > 1e-6f)
        {
            const float2 prevUv = (prevClip.xy / prevClip.w) * float2(0.5f, -0.5f) + 0.5f;
            const float margin = clamp(PadMarginUv, 0.0f, 0.25f);
            const float edgeDist = min(min(prevUv.x - margin, (1.0f - margin) - prevUv.x),
                                       min(prevUv.y - margin, (1.0f - margin) - prevUv.y));
            if (edgeDist >= 0.0f && prevMaskSample(prevUv, HasPrevMask) < 0.05f)
            {
                const float3 sampled = PrevBackbufferTex.SampleLevel(LinearClamp, saturate(prevUv), 0.0f).rgb;
                if (isfinite(sampled.r) && isfinite(sampled.g) && isfinite(sampled.b))
                {
                    prevCol = sampled;
                    prevConf = smoothstep(0.0f, max(margin, 0.005f), edgeDist);
                }
            }
        }
    }

    if (prevConf >= 0.999f)
    {
        OutputTex[coord] = float4(lerp(here.rgb, prevCol, seamRamp), here.a);
        return;
    }

    // Stage 2: Mask- & depth-aware 2D reflected edge blur for double-uncovered border pixels.
    const float3 inpaintCol = fallbackInpaint(at, size, from, here.rgb);
    const float3 fillCol = lerp(inpaintCol, prevCol, prevConf);
    OutputTex[coord] = float4(lerp(here.rgb, fillCol, seamRamp), here.a);
}
