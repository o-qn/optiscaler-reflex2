// SM5.0 FG HUD removal shader (precompiled via fxc /T cs_5_0 /E main).
// Subtracts the latest base frame's HUD residual from a generated frame before warping.

Texture2D<float4> MadeTex : register(t0);
Texture2D<float4> ApartTex : register(t1);
RWTexture2D<float4> SceneOut : register(u0);

cbuffer FgUnhudParams : register(b0)
{
    uint Width;
    uint Height;
    float Reserved0;
    float Reserved1;
};

[numthreads(8, 8, 1)]
void main(uint3 dtid : SV_DispatchThreadID)
{
    if (dtid.x >= Width || dtid.y >= Height)
        return;

    const int2 coord = int2(dtid.xy);
    const float3 made = MadeTex.Load(int3(coord, 0)).rgb;
    const float3 apart = ApartTex.Load(int3(coord, 0)).rgb;
    SceneOut[coord] = float4(max(made - apart, 0.0f), 1.0f);
}
