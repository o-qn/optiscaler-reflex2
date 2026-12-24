// SM5.0 narrow-strip post-warp edge reflection shader (precompiled via fxc /T cs_5_0 /E main).
// Adapted from JeanueOW/reflex2warp (MIT).
// Reflects uncovered border pixels across the original image edge and filters a narrow strip
// while excluding HUD (CoverTex) and protected foreground/character masks (MaskTex).

Texture2D<float4> PictureTex : register(t0);
Texture2D<float4> CoverTex : register(t1);
Texture2D<float> MaskTex : register(t2);
RWTexture2D<float4> OutputTex : register(u0);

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
            // One-pixel inset keeps reflected taps cleanly inside the valid border at corners.
            const float2 limit = (1.0f - 2.0f / size) * from.w;
            const float2 reflected = 2.0f * clamp(from.xy, -limit, limit) - from.xy;
            const float4 back = mul(float4(reflected, from.zw), FromDrawn);
            if (back.w > 1e-6f)
            {
                const float2 centre =
                    clamp((back.xy / back.w * float2(0.5f, -0.5f) + 0.5f) * size, float2(0.5f, 0.5f), size - 0.5f);
                const float2 delta = centre - at;
                const float dLen = max(length(delta), 1.0f);
                const float2 span = delta * min(0.2f * Strength, 32.0f / dLen);

                float3 sum = float3(0.0f, 0.0f, 0.0f);
                float weight = 0.0f;
                [unroll] for (int i = 0; i < 8; ++i)
                {
                    const float2 q = centre + span * ((float(i) + 0.5f) * 0.25f - 1.0f);
                    const int2 k = clamp(int2(q), int2(0, 0), int2(int(Width) - 1, int(Height) - 1));
                    const bool inBounds = all(q >= float2(0.0f, 0.0f)) && all(q < size);
                    const float w = (inBounds && coverAt(k) <= 0.001f && maskAt(k, size) < 0.5f) ? 1.0f : 0.0f;
                    sum += PictureTex.Load(int3(k, 0)).rgb * w;
                    weight += w;
                }

                [branch] if (weight == 0.0f)
                {
                    const int2 k = clamp(int2(centre + 2.0f * delta / dLen), int2(0, 0),
                                         int2(int(Width) - 1, int(Height) - 1));
                    if (coverAt(k) <= 0.001f && maskAt(k, size) < 0.5f)
                    {
                        sum = PictureTex.Load(int3(k, 0)).rgb;
                        weight = 1.0f;
                    }
                }

                if (weight > 0.0f)
                    result = sum / weight;
            }
        }
    }

    OutputTex[coord] = float4(result, here.a);
}
