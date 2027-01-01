// SM5.0 generated-frame depth reprojection shader (compiled via fxc /T cs_5_0 /E main).
// Reprojects CurDepthTex (frame N, t=1.0) and optional PrevDepthTex (frame N-1, t=0.0) into the
// interpolated sourceCam(phaseT) frustum so generated FG frame depth aligns with optical-flow frames
// on fast camera turns, eliminating parallax tearing.
// Plain SM5.0 Texture2D/RWTexture2D ops only (fxc and vkd3d-proton safe).
//
// Resource & CB Layout (for Phase 3 engine wiring):
//   t0: CurDepthTex         (Texture2D<float>, frame N depth)
//   t1: PrevDepthTex        (Texture2D<float>, optional frame N-1 depth; merged only when HasMv > 0.5f; bind t0 dummy if unused)
//   t2: MvTex               (Texture2D<float4>, optional OBJECT-RELATIVE motion vectors cur->prev in px;
//                            camera rotation MUST be subtracted out first because PhaseToCurClip/PhaseToPrevClip
//                            already account for camera rotation; feeding full DLSS/FSR camera+object MVs directly
//                            would double-count camera rotation. Bind dummy if unused.)
//   u0: ReprojectedDepthOut (RWTexture2D<float>, R32_FLOAT, Width x Height)
//   b0: DepthReprojectCameras (128B CBV):
//         @0  row_major float4x4 PhaseToCurClip  (phaseT clip -> frame N clip)
//         @64 row_major float4x4 PhaseToPrevClip (phaseT clip -> frame N-1 clip)
//   b1: DepthReprojectParams (64B / 16 dwords root constants):
//         @0  uint Width, @4 Height, @8 CurDepthW, @12 CurDepthH,
//         @16 uint PrevDepthW, @20 PrevDepthH, @24 MvW, @28 MvH,
//         @32 float MvScaleX, @36 MvScaleY, @40 PhaseT, @44 HasPrevDepth,
//         @48 float HasMv, @52 DepthInverted, @56 FarZ, @60 Pad0

Texture2D<float> CurDepthTex : register(t0);
Texture2D<float> PrevDepthTex : register(t1);
Texture2D<float4> MvTex : register(t2);
RWTexture2D<float> ReprojectedDepthOut : register(u0);

cbuffer DepthReprojectCameras : register(b0)
{
    row_major float4x4 PhaseToCurClip;
    row_major float4x4 PhaseToPrevClip;
};

cbuffer DepthReprojectParams : register(b1)
{
    uint Width;
    uint Height;
    uint CurDepthW;
    uint CurDepthH;
    uint PrevDepthW;
    uint PrevDepthH;
    uint MvW;
    uint MvH;
    float MvScaleX;
    float MvScaleY;
    float PhaseT;
    float HasPrevDepth;
    float HasMv;
    float DepthInverted;
    float FarZ;
    float Pad0;
};

float closerDepth(float a, float b, bool inverted) { return inverted ? max(a, b) : min(a, b); }

bool isValidUv(float2 uv) { return all(uv >= float2(0.0f, 0.0f)) && all(uv <= float2(1.0f, 1.0f)); }

float loadDepthAtUv(Texture2D<float> tex, float2 uv, uint w, uint h, float fallback)
{
    if (w == 0u || h == 0u || !isValidUv(uv))
        return fallback;
    const int2 maxC = int2(int(w) - 1, int(h) - 1);
    const int2 coord = clamp(int2(floor(uv * float2(float(w), float(h)))), int2(0, 0), maxC);
    const float d = tex.Load(int3(coord, 0));
    return isfinite(d) ? d : fallback;
}

float loadCurDepthWithSilhouetteGuard(float2 uv, bool inverted, float fallback)
{
    if (CurDepthW == 0u || CurDepthH == 0u || !isValidUv(uv))
        return fallback;

    const int2 maxC = int2(int(CurDepthW) - 1, int(CurDepthH) - 1);
    const int2 center = clamp(int2(floor(uv * float2(float(CurDepthW), float(CurDepthH)))), int2(0, 0), maxC);
    const float centerD = CurDepthTex.Load(int3(center, 0));
    const float safeCenter = isfinite(centerD) ? centerD : fallback;

    // 3x3 foreground silhouette dilation guard: keep the closest foreground neighbor only across
    // a real depth discontinuity so thin silhouettes do not drop out without bloating flat surfaces.
    float bestD = safeCenter;
    [unroll] for (int oy = -1; oy <= 1; ++oy)
    {
        [unroll] for (int ox = -1; ox <= 1; ++ox)
        {
            if (ox == 0 && oy == 0)
                continue;
            const int2 c = clamp(center + int2(ox, oy), int2(0, 0), maxC);
            const float dn = CurDepthTex.Load(int3(c, 0));
            if (isfinite(dn))
                bestD = closerDepth(bestD, dn, inverted);
        }
    }

    const float gap = inverted ? (bestD - safeCenter) : (safeCenter - bestD);
    return (gap > 0.02f) ? bestD : safeCenter;
}

[numthreads(8, 8, 1)]
void main(uint3 dtid : SV_DispatchThreadID)
{
    if (dtid.x >= Width || dtid.y >= Height)
        return;

    const bool inverted = (DepthInverted > 0.5f);
    const float2 outSize = float2(float(Width), float(Height));
    const float2 uv = (float2(dtid.xy) + 0.5f) / outSize;
    const float2 ndc = float2(uv.x * 2.0f - 1.0f, 1.0f - uv.y * 2.0f);
    const float4 phaseClip = float4(ndc, FarZ, 1.0f);
    const float tPhase = clamp(PhaseT, 0.0f, 1.0f);

    float outDepth = FarZ;
    bool hasAny = false;

    const float4 curClip = mul(phaseClip, PhaseToCurClip);
    float2 curUv = float2(-1.0f, -1.0f);
    bool curValid = false;
    if (curClip.w > 1e-6f && isfinite(curClip.x) && isfinite(curClip.y))
    {
        curUv = (curClip.xy / curClip.w) * float2(0.5f, -0.5f) + 0.5f;
        curValid = isValidUv(curUv);
        if (curValid)
        {
            // Only dilate foreground silhouettes when object-relative MVs are active; without MVs,
            // 3x3 dilation thickens moving foreground depth halos by +-1 depth px.
            outDepth = (HasMv > 0.5f) ? loadCurDepthWithSilhouetteGuard(curUv, inverted, FarZ)
                                      : loadDepthAtUv(CurDepthTex, curUv, CurDepthW, CurDepthH, FarZ);
            hasAny = true;
        }
    }

    float2 mvUv = float2(0.0f, 0.0f);
    bool mvValid = false;
    if (HasMv > 0.5f && curValid && MvW > 0u && MvH > 0u)
    {
        const int2 maxM = int2(int(MvW) - 1, int(MvH) - 1);
        const int2 mc = clamp(int2(floor(curUv * float2(float(MvW), float(MvH)))), int2(0, 0), maxM);
        const float2 mvRaw = MvTex.Load(int3(mc, 0)).xy;
        const float2 mvPx = float2(mvRaw.x * MvScaleX, mvRaw.y * MvScaleY);
        if (isfinite(mvPx.x) && isfinite(mvPx.y) && abs(mvPx.x) <= float(MvW) && abs(mvPx.y) <= float(MvH))
        {
            mvUv = mvPx / float2(float(MvW), float(MvH));
            mvValid = true;
            // Repo MV convention: mv points cur -> prev; pull moving foreground object from frame N.
            const float2 curMvUv = curUv - mvUv * (1.0f - tPhase);
            if (isValidUv(curMvUv))
            {
                const float curMvD = loadDepthAtUv(CurDepthTex, curMvUv, CurDepthW, CurDepthH, FarZ);
                outDepth = hasAny ? closerDepth(outDepth, curMvD, inverted) : curMvD;
                hasAny = true;
            }
        }
    }

    // Without object-relative MVs (HasMv <= 0.5f), merging PrevDepthTex stamps moving objects at
    // both N-1 and N camera-rotated positions (double-depth silhouettes). Reproject curDepth only.
    if (HasMv > 0.5f && HasPrevDepth > 0.5f && PrevDepthW > 0u && PrevDepthH > 0u)
    {
        const float4 prevClip = mul(phaseClip, PhaseToPrevClip);
        if (prevClip.w > 1e-6f && isfinite(prevClip.x) && isfinite(prevClip.y))
        {
            float2 prevUv = (prevClip.xy / prevClip.w) * float2(0.5f, -0.5f) + 0.5f;
            if (mvValid)
                prevUv = prevUv + mvUv * tPhase;
            if (isValidUv(prevUv))
            {
                const float prevD = loadDepthAtUv(PrevDepthTex, prevUv, PrevDepthW, PrevDepthH, FarZ);
                outDepth = hasAny ? closerDepth(outDepth, prevD, inverted) : prevD;
                hasAny = true;
            }
        }
    }

    ReprojectedDepthOut[dtid.xy] = isfinite(outDepth) ? outDepth : FarZ;
}
