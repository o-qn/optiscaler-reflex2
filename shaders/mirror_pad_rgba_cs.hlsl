// SM5.0 mirrored edge-padding shader for RGBA / color textures (precompiled via fxc /T cs_5_0 /E main).
// Centers the source image inside DstTex (DstWidth x DstHeight) and reflects out-of-bounds pixels
// across each edge (or clears them to zero when ZeroOutside > 0.5).
// When HasMask > 0.5, border reflections check NoWarpMaskTex (t1) and step inward to the nearest
// unmasked interior pixel so corner HUD / gun / character pixels are not duplicated into the border.

Texture2D<float4> SrcTex : register(t0);
Texture2D<float> NoWarpMaskTex : register(t1);
RWTexture2D<float4> DstTex : register(u0);

cbuffer MirrorPadParams : register(b0)
{
    uint SrcWidth;
    uint SrcHeight;
    uint DstWidth;
    uint DstHeight;
    float ScaleX;
    float ScaleY;
    float ZeroOutside;
    float HasMask;
};

float mirror01(float t)
{
    t = abs(t);
    if (t > 1.0f)
        t = 2.0f - t;
    return clamp(t, 0.0f, 1.0f);
}

bool isMaskedUv(float2 uv, uint maskW, uint maskH)
{
    if (maskW == 0u || maskH == 0u)
        return false;
    const int2 maxM = int2(int(maskW) - 1, int(maskH) - 1);
    const int2 mp = clamp(int2(floor(saturate(uv) * float2(float(maskW), float(maskH)))), int2(0, 0), maxM);
    return NoWarpMaskTex.Load(int3(mp, 0)) > 0.5f;
}

[numthreads(8, 8, 1)]
void main(uint3 dtid : SV_DispatchThreadID)
{
    if (dtid.x >= DstWidth || dtid.y >= DstHeight || SrcWidth == 0u || SrcHeight == 0u)
        return;

    const float uPad = (float(dtid.x) + 0.5f) / float(DstWidth);
    const float vPad = (float(dtid.y) + 0.5f) / float(DstHeight);
    const float u = (uPad - 0.5f) * ScaleX + 0.5f;
    const float v = (vPad - 0.5f) * ScaleY + 0.5f;
    const bool outside = (u < 0.0f || u >= 1.0f || v < 0.0f || v >= 1.0f);

    if (ZeroOutside > 0.5f && outside)
    {
        DstTex[dtid.xy] = float4(0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }

    float2 sampleUv = float2(mirror01(u), mirror01(v));

    [branch] if (outside && HasMask > 0.5f)
    {
        uint maskW = 0u;
        uint maskH = 0u;
        NoWarpMaskTex.GetDimensions(maskW, maskH);
        if (isMaskedUv(sampleUv, maskW, maskH))
        {
            const float2 clampedEdge = clamp(float2(u, v), float2(0.0f, 0.0f), float2(1.0f, 1.0f));
            const float2 inward = float2(0.5f, 0.5f) - clampedEdge;
            const float inwardLen = max(length(inward), 1e-5f);
            const float2 inwardDir = inward / inwardLen;
            const float stepUv = max(4.0f / float(min(SrcWidth, SrcHeight)), 0.015f);
            bool found = false;
            [unroll] for (int s = 1; s <= 8; ++s)
            {
                const float2 candUv = saturate(clampedEdge + inwardDir * (stepUv * float(s)));
                if (!isMaskedUv(candUv, maskW, maskH))
                {
                    sampleUv = candUv;
                    found = true;
                    break;
                }
            }
            if (!found)
                sampleUv = clampedEdge;
        }
    }

    const int2 maxCoord = int2(int(SrcWidth) - 1, int(SrcHeight) - 1);
    const int2 srcCoord =
        clamp(int2(floor(sampleUv.x * float(SrcWidth)), floor(sampleUv.y * float(SrcHeight))), int2(0, 0), maxCoord);
    DstTex[dtid.xy] = SrcTex.Load(int3(srcCoord, 0));
}
