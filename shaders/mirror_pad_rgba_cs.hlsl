// SM5.0 mirrored edge-padding shader for RGBA / color textures (precompiled via fxc /T cs_5_0 /E main).
// Centers the source image inside DstTex (DstWidth x DstHeight) and reflects out-of-bounds pixels
// across each edge (or clears them to zero when ZeroOutside > 0.5).

Texture2D<float4> SrcTex : register(t0);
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
    float Pad0;
};

float mirror01(float t)
{
    t = abs(t);
    if (t > 1.0f)
        t = 2.0f - t;
    return clamp(t, 0.0f, 1.0f);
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

    if (ZeroOutside > 0.5f && (u < 0.0f || u >= 1.0f || v < 0.0f || v >= 1.0f))
    {
        DstTex[dtid.xy] = float4(0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }

    const float su = mirror01(u);
    const float sv = mirror01(v);
    const int2 maxCoord = int2(int(SrcWidth) - 1, int(SrcHeight) - 1);
    const int2 srcCoord = clamp(int2(floor(su * float(SrcWidth)), floor(sv * float(SrcHeight))), int2(0, 0), maxCoord);
    DstTex[dtid.xy] = SrcTex.Load(int3(srcCoord, 0));
}
