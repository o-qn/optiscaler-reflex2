// SM5.0 first-person gun/hands exclusion mask shader (precompiled via fxc /T cs_5_0 /E main).
// Produces Latewarp.NoWarpMask: 1.0 where depth is nearer than NearestDepth (left unwarped).

Texture2D<float> DepthTex : register(t0);
RWTexture2D<float> MaskOut : register(u0);

cbuffer GunMaskParams : register(b0)
{
    uint Width;
    uint Height;
    float NearestDepth;
    float DepthInverted;
};

[numthreads(8, 8, 1)]
void main(uint3 dtid : SV_DispatchThreadID)
{
    if (dtid.x >= Width || dtid.y >= Height)
        return;

    const int2 coord = int2(dtid.xy);
    const float d = DepthTex.Load(int3(coord, 0));
    const bool held = (DepthInverted > 0.5f) ? (d > NearestDepth) : (d < NearestDepth);
    MaskOut[coord] = held ? 1.0f : 0.0f;
}
