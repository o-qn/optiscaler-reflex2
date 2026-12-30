// SM5.0 narrow-strip post-warp edge reflection shader (precompiled via fxc /T cs_5_0 /E main).
// Adapted from JeanueOW/reflex2warp (MIT).
// Reflects uncovered border pixels across the original image edge and filters a narrow strip
// while excluding HUD (CoverTex) and protected foreground/character masks (MaskTex).

Texture2D<float4> PictureTex : register(t0);
Texture2D<float4> CoverTex : register(t1);
Texture2D<float> MaskTex : register(t2);
RWTexture2D<float4> OutputTex : register(u0);
SamplerState LinearClamp : register(s0);

cbuffer Cameras : register(b0)
{
    row_major float4x4 ToDrawn;
    row_major float4x4 FromDrawn;
};

cbuffer EdgeBlurParams : register(b1)
{
    uint Width;
    uint Height;
    float FarZ;
    float Strength;
    float HasCover;
    float HasMask;
    float MaskWidth;
    float MaskHeight;
};

float maskAt(int2 p, float2 size)
{
    if (HasMask <= 0.5f || MaskWidth <= 0.5f || MaskHeight <= 0.5f)
        return 0.0f;
    const float2 uv = (float2(p) + 0.5f) / size;
    const int2 maxM = int2(int(MaskWidth) - 1, int(MaskHeight) - 1);
    const int2 mp = clamp(int2(uv * float2(MaskWidth, MaskHeight)), int2(0, 0), maxM);
    return MaskTex.Load(int3(mp, 0));
}

float coverAt(int2 p)
{
    if (HasCover <= 0.5f)
        return 0.0f;
    return CoverTex.Load(int3(p, 0)).a;
}

float maskSample(float2 uv)
{
    if (HasMask <= 0.5f || MaskWidth <= 0.5f || MaskHeight <= 0.5f)
        return 0.0f;
    uint texW = 0u;
    uint texH = 0u;
    MaskTex.GetDimensions(texW, texH);
    if (texW == 0u || texH == 0u)
        return 0.0f;
    const float2 texSize = float2(float(texW), float(texH));
    const float2 maskSize = float2(MaskWidth, MaskHeight);
    const float2 minUv = float2(0.5f, 0.5f) / texSize;
    const float2 maxUv = max(minUv, (maskSize - 0.5f) / texSize);
    const float2 scaledUv = clamp(uv * (maskSize / texSize), minUv, maxUv);
    return MaskTex.SampleLevel(LinearClamp, scaledUv, 0.0f);
}

float coverSample(float2 uv)
{
    if (HasCover <= 0.5f)
        return 0.0f;
    return CoverTex.SampleLevel(LinearClamp, uv, 0.0f).a;
}

float perceptualLuma(float3 rgb)
{
    // Preserves full [0, 1] contrast for already-perceptual SDR sRGB and HDR10 PQ without
    // double-compression, while switching to logarithmic Weber-Fechner compression above 1.0
    // so FP16 linear scRGB highlights (>80 nits) never saturate bilateral edge weights.
    const float y = max(0.0f, dot(rgb, float3(0.2126f, 0.7152f, 0.0722f)));
    return (y <= 1.0f) ? y : (1.0f + 0.25f * log2(y));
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

    float3 result = here.rgb;
    [branch] if (Strength > 0.01f && from.w > 1e-6f && any(abs(from.xy) > from.w))
    {
        if (coverAt(coord) <= 0.001f && maskAt(coord, size) < 0.5f)
        {
            const float2 overPx = max(abs(from.xy) / from.w - 1.0f, 0.0f) * (0.5f * size);
            const float borderDistPx = max(overPx.x, overPx.y);
            const float borderFade = smoothstep(0.0f, 5.0f, borderDistPx);

            // Half-texel inset keeps reflected taps cleanly inside the valid border without a hard seam jump.
            const float2 limit = (1.0f - 1.0f / size) * from.w;
            const float2 reflected = 2.0f * clamp(from.xy, -limit, limit) - from.xy;
            const float4 back = mul(float4(reflected, from.zw), FromDrawn);
            if (back.w > 1e-6f)
            {
                const float2 centre =
                    clamp((back.xy / back.w * float2(0.5f, -0.5f) + 0.5f) * size, float2(0.5f, 0.5f), size - 0.5f);
                const float2 centreUv = centre / size;
                const bool hasRef = (coverSample(centreUv) <= 0.001f && maskSample(centreUv) < 0.05f);
                const float refLuma = hasRef ? perceptualLuma(PictureTex.SampleLevel(LinearClamp, centreUv, 0.0f).rgb)
                                             : 0.0f;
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
                    const bool validTap = inBounds && coverSample(uv) <= 0.001f && maskSample(uv) < 0.05f;
                    const float3 tapCol = PictureTex.SampleLevel(LinearClamp, uv, 0.0f).rgb;
                    float w = 0.0f;
                    if (validTap)
                    {
                        const float dl = perceptualLuma(tapCol) - refLuma;
                        w = hasRef ? max(exp(-16.0f * dl * dl), 1e-4f) : 1.0f;
                    }
                    sum += tapCol * w;
                    weight += w;
                }

                [branch] if (weight <= 1e-5f)
                {
                    const float2 qFallback = clamp(centre + 2.0f * dir, float2(0.5f, 0.5f), size - 0.5f);
                    const float2 uvFallback = qFallback / size;
                    if (coverSample(uvFallback) <= 0.001f && maskSample(uvFallback) < 0.05f)
                    {
                        sum = PictureTex.SampleLevel(LinearClamp, uvFallback, 0.0f).rgb;
                        weight = 1.0f;
                    }
                }

                if (weight > 1e-5f)
                    result = lerp(here.rgb, sum / weight, borderFade);
            }
        }
    }

    OutputTex[coord] = float4(result, here.a);
}
