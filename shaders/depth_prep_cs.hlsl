// SM5.0 fused depth prep pass (compiled via fxc /T cs_5_0 /E main).
// Reads raw/packed depth (SRV PlaneSlice = 0) once into a 16x16 (+1-px halo) LDS tile and emits:
//   u0: CleanDepthOut       (full-res R32_FLOAT plane-0 depth copy)
//   u1: DepthPyramidQResOut (1/4-res RG32_FLOAT (minDepth, maxDepth) via two-stage LDS reduction)
//   u2: GunMaskOut          (full-res R8_UNORM 1P viewmodel mask with LH/RH-safe depth-edge refinement)
// Uses plain SM5.0 Texture2D/RWTexture2D ops only (fxc and vkd3d-proton safe).

Texture2D<float> RawDepthTex : register(t0);
RWTexture2D<float> CleanDepthOut : register(u0);
RWTexture2D<float2> DepthPyramidQResOut : register(u1);
RWTexture2D<unorm float> GunMaskOut : register(u2);

cbuffer DepthPrepParams : register(b0)
{
    uint Width;
    uint Height;
    uint PyramidW;
    uint PyramidH;
    float EffM10;       // wSign * viewToClip.m[10], where wSign = (m[11] < 0) ? -1 : +1
    float ProjM14;      // viewToClip.m[14]
    float GunDistMeters;// <= 0.01 disables gun mask
    float DepthInverted;// > 0.5 for reversed-Z
};

groupshared float s_depth[18][18];
groupshared float s_min16[16][16];
groupshared float s_max16[16][16];
groupshared float s_min8[8][8];
groupshared float s_max8[8][8];

float linearDist(float d) { return abs(ProjM14 / max(abs(d - EffM10), 1e-6f)); }

bool isHeldDepth(float d, float nearestDepth, bool inverted)
{
    return inverted ? (d > nearestDepth) : (d < nearestDepth);
}

[numthreads(16, 16, 1)]
void main(uint3 dtid : SV_DispatchThreadID, uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID,
          uint gi : SV_GroupIndex)
{
    const int2 maxCoord = int2(max(int(Width) - 1, 0), max(int(Height) - 1, 0));
    const int2 tileOrigin = int2(gid.xy * 16u) - int2(1, 1);

    // Cooperatively load the 18x18 depth tile (16x16 interior + 1-px halo) into LDS.
    // All 256 threads participate unconditionally before every GroupMemoryBarrierWithGroupSync().
    for (uint i = gi; i < 324u; i += 256u)
    {
        const uint ly = i / 18u;
        const uint lx = i - ly * 18u;
        const int2 srcCoord = clamp(tileOrigin + int2(int(lx), int(ly)), int2(0, 0), maxCoord);
        const float d = (Width > 0u && Height > 0u) ? RawDepthTex.Load(int3(srcCoord, 0)) : 0.0f;
        s_depth[ly][lx] = d;
    }

    const int2 clampedCoord = clamp(int2(dtid.xy), int2(0, 0), maxCoord);
    const float centerD = (Width > 0u && Height > 0u) ? RawDepthTex.Load(int3(clampedCoord, 0)) : 0.0f;
    // Wait until the halo tile is populated; also seed reduction arrays with the clamped in-bounds
    // sample so partial edge 4x4 blocks never leak FLT_MAX or 0.0 into min/max.
    s_min16[tid.y][tid.x] = centerD;
    s_max16[tid.y][tid.x] = centerD;
    GroupMemoryBarrierWithGroupSync();

    // Two-stage LDS reduction: 16x16 -> 8x8 -> 4x4 quarter-res (minDepth, maxDepth).
    if (tid.x < 8u && tid.y < 8u)
    {
        const uint sx = tid.x * 2u;
        const uint sy = tid.y * 2u;
        const float mn0 = min(s_min16[sy][sx], s_min16[sy][sx + 1u]);
        const float mn1 = min(s_min16[sy + 1u][sx], s_min16[sy + 1u][sx + 1u]);
        const float mx0 = max(s_max16[sy][sx], s_max16[sy][sx + 1u]);
        const float mx1 = max(s_max16[sy + 1u][sx], s_max16[sy + 1u][sx + 1u]);
        s_min8[tid.y][tid.x] = min(mn0, mn1);
        s_max8[tid.y][tid.x] = max(mx0, mx1);
    }
    GroupMemoryBarrierWithGroupSync();

    if (tid.x < 4u && tid.y < 4u)
    {
        const uint sx = tid.x * 2u;
        const uint sy = tid.y * 2u;
        const float mn0 = min(s_min8[sy][sx], s_min8[sy][sx + 1u]);
        const float mn1 = min(s_min8[sy + 1u][sx], s_min8[sy + 1u][sx + 1u]);
        const float mx0 = max(s_max8[sy][sx], s_max8[sy][sx + 1u]);
        const float mx1 = max(s_max8[sy + 1u][sx], s_max8[sy + 1u][sx + 1u]);
        const uint2 pyrCoord = gid.xy * 4u + tid.xy;
        if (pyrCoord.x < PyramidW && pyrCoord.y < PyramidH)
            DepthPyramidQResOut[pyrCoord] = float2(min(mn0, mn1), max(mx0, mx1));
    }

    if (dtid.x >= Width || dtid.y >= Height)
        return;

    const int cx = int(tid.x) + 1;
    const int cy = int(tid.y) + 1;
    const float dCenter = s_depth[cy][cx];
    CleanDepthOut[dtid.xy] = dCenter;

    float maskVal = 0.0f;
    const bool gunEnabled = (GunDistMeters > 0.01f && abs(ProjM14) > 1e-6f);
    if (gunEnabled)
    {
        const bool inverted = (DepthInverted > 0.5f);
        const float nearestDepth = EffM10 + ProjM14 / GunDistMeters;
        const bool centerHeld = isHeldDepth(dCenter, nearestDepth, inverted);
        const float zCenter = linearDist(dCenter);

        int heldNeighbors = 0;
        int held4Neighbors = 0;
        float minHeldZ = 1e9f;

        [unroll] for (int oy = -1; oy <= 1; ++oy)
        {
            [unroll] for (int ox = -1; ox <= 1; ++ox)
            {
                if (ox == 0 && oy == 0)
                    continue;
                const float dn = s_depth[cy + oy][cx + ox];
                if (isHeldDepth(dn, nearestDepth, inverted))
                {
                    ++heldNeighbors;
                    if (ox == 0 || oy == 0)
                    {
                        ++held4Neighbors;
                        minHeldZ = min(minHeldZ, linearDist(dn));
                    }
                }
            }
        }

        if (centerHeld)
        {
            // Suppress isolated 1-px noise spikes while preserving solid viewmodel silhouettes.
            maskVal = (heldNeighbors >= 1) ? 1.0f : 0.0f;
        }
        else if (held4Neighbors >= 2 && minHeldZ < zCenter * 0.90f)
        {
            // Close 1-px anti-aliased cracks / thin optic wires on the foreground side of a sharp edge.
            maskVal = 1.0f;
        }
        else if (held4Neighbors >= 1 && zCenter <= GunDistMeters * 1.08f)
        {
            // Soft ramp only right at the GunDistMeters cutoff plane so stocks do not pop;
            // far background pixels adjacent to the weapon remain strictly 0.0 (zero halo).
            maskVal = 0.5f;
        }
    }

    GunMaskOut[dtid.xy] = saturate(maskVal);
}
