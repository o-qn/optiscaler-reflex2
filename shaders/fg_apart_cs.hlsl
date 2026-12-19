// SM5.0 FG HUD residual extraction shader (precompiled via fxc /T cs_5_0 /E main).
// Records what the HUD added over the clean scene on a real base frame.

Texture2D<float4> ShownTex : register(t0);
Texture2D<float4> SceneTex : register(t1);
RWTexture2D<float4> ApartOut : register(u0);

cbuffer FgApartParams : register(b0)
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
    const float3 d = ShownTex.Load(int3(coord, 0)).rgb - SceneTex.Load(int3(coord, 0)).rgb;
    const float gap = max(abs(d.r), max(abs(d.g), abs(d.b)));
    ApartOut[coord] = float4(d * smoothstep(1.5f / 255.0f, 4.0f / 255.0f, gap), 1.0f);
}
