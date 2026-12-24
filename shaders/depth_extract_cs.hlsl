// SM5.0 packed depth-stencil plane-0 extractor (precompiled via fxc /T cs_5_0 /E main).
// Copies the depth plane (SRV PlaneSlice = 0, e.g. R32_FLOAT_X8X24_TYPELESS or R24_UNORM_X8_TYPELESS)
// into a clean single-plane R32_FLOAT texture so Latewarp and aux compute shaders never touch stencil.

Texture2D<float> SrcDepth : register(t0);
RWTexture2D<float> DstDepth : register(u0);

cbuffer DepthExtractParams : register(b0)
{
    uint Width;
    uint Height;
    uint Pad0;
    uint Pad1;
};

[numthreads(8, 8, 1)]
void main(uint3 dtid : SV_DispatchThreadID)
{
    if (dtid.x >= Width || dtid.y >= Height)
        return;

    DstDepth[dtid.xy] = SrcDepth.Load(int3(int2(dtid.xy), 0));
}
