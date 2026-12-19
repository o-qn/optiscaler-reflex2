// SM5.0 edge blur compute shader (precompiled via fxc /T cs_5_0 /E main).
// Softens exposed/inpainted screen edges during fast Frame Warp turns.
// Adapted from chasmlol/reflex2-framewarp-reshade (MIT) SMEAR_SOURCE.

Texture2D<float4> PictureTex : register(t0);
Texture2D<float4> CoverTex : register(t1);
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
    float Pad0;
    float Pad1;
    float Pad2;
};

[numthreads(8, 8, 1)]
void main(uint3 dtid : SV_DispatchThreadID)
{
    if (dtid.x >= Width || dtid.y >= Height)
        return;

    const int2 coord = int2(dtid.xy);
    const float4 here = PictureTex.Load(int3(coord, 0));
    const float2 size = float2(float(Width), float(Height));
    const float2 at = float2(dtid.xy) + 0.5f;
    const float2 ndc = float2(at.x / size.x * 2.0f - 1.0f, 1.0f - at.y / size.y * 2.0f);

    const float4 from = mul(float4(ndc, FarZ, 1.0f), ToDrawn);
    const float2 came = (from.w > 1e-6f) ? (from.xy / from.w) : (ndc * 4.0f);
    const float2 moved = float2(came.x - ndc.x, ndc.y - came.y) * size * 0.5f;
    const float shift = length(moved);
    const float over = max((abs(came.x) - 1.0f) * size.x, (abs(came.y) - 1.0f) * size.y) * 0.5f;
    const float soft = max(3.0f, shift * 0.2f);
    const float madeUp = smoothstep(-soft, soft, over) * (1.0f - HasCover * CoverTex.Load(int3(coord, 0)).a);

    if (madeUp <= 0.001f || shift < 0.5f)
    {
        OutputTex[coord] = here;
        return;
    }

    const float2 inward = -moved / shift;
    const float reach = min(max(shift, over) * (0.5f + Strength), 240.0f);
    const float noise = frac(52.9829189f * frac(dot(at, float2(0.06711056f, 0.00583715f))));

    float3 sum = float3(0.0f, 0.0f, 0.0f);
    float weight = 0.0f;
    const int2 maxCoord = int2(int(Width) - 1, int(Height) - 1);
    for (int i = 0; i < 16; ++i)
    {
        const float2 p = at + inward * reach * ((float(i) + noise) / 16.0f * 1.5f - 0.5f);
        const int2 q = clamp(int2(p), int2(0, 0), maxCoord);
        const float w = 1.0f - HasCover * CoverTex.Load(int3(q, 0)).a;
        sum += PictureTex.Load(int3(q, 0)).rgb * w;
        weight += w;
    }

    const float3 smear = (weight > 0.01f) ? (sum / weight) : here.rgb;
    OutputTex[coord] = float4(lerp(here.rgb, smear, madeUp), here.a);
}
