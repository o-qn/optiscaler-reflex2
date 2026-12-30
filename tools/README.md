# Reflex 2 Debug & Trace Harness (`reflex2_debug`)

`reflex2_debug` is a standalone, portable C++20 CLI tool for inspecting, simulating, benchmarking, and diagnosing Reflex 2 Frame Warp offline or from recorded JSONL game sessions.

Built automatically when `-DREFLEX2_BUILD_TOOLS=ON` (default `ON`).

## Subcommands

### 1. Generate synthetic traces (`gen-trace`)
```bash
reflex2_debug gen-trace --list
reflex2_debug gen-trace cold-start -o cold_start.jsonl
reflex2_debug gen-trace ads-scope -o ads_scope.jsonl
reflex2_debug gen-trace fg-3x-drop -o fg_3x_drop.jsonl
```

Built-in scenarios: `cold-start`, `dpi-shift`, `invert-y`, `ads-scope`, `fg-2x`, `fg-3x-drop`, `fast-flick-8khz`, `rh-projection`, `pitched-turn`.

### 2. Replay a trace (`replay`)
Drives the real `CameraTracker`, `FgCadenceTracker`, `FgWarpGateSmoother`, `DrawAheadHand`, `TemporalHudTracker`, `estimateRotationFromMvGrid`, and `buildLatewarpMatrixBuffer` over any recorded or generated JSONL trace:
```bash
reflex2_debug replay cold_start.jsonl --format text --summary-only
reflex2_debug replay cold_start.jsonl --format csv > frames.csv
reflex2_debug replay cold_start.jsonl --format json
```

### 3. Stress benchmark scorecard (`bench`)
```bash
reflex2_debug bench --scenario all --format text
reflex2_debug bench --scenario all --format json
```

### 4. Inspect a game's projection matrix (`inspect-proj`)
Checks handedness (LH vs RH), reversed-Z vs standard-Z, near/far planes, vertical/horizontal FOV, TAA jitter, gun-mask depth threshold, 6% FG edge budget, and mirror-pad layout:
```bash
reflex2_debug inspect-proj --m00 0.97428 --m11 1.73205 --m22 0 --m23 -1 --m32 0.1 \
  --width 2560 --height 1440 --pad 32 --gun-dist 0.75
```

### 5. Diagnose HDR HUD-diff bleed-through (`inspect-hud`)
Simulates `shaders/hud_diff_cs.hlsl` opacity curves for SDR, HDR10 PQ, and FP16 scRGB, comparing raw 10,000-nit PQ normalization against UI-peak-normalized PQ:
```bash
reflex2_debug inspect-hud --mode pq --ui-nits 250 --bg-nits 20
reflex2_debug inspect-hud --mode scrgb --ui-nits 250 --bg-nits 20 --format json
```

### 6. Repository & configuration health check (`doctor`)
Validates `WarpConfig` bounds, mirror-pad layout alignment across resolutions/upscalers, LH/RH Latewarp matrix inversion precision, and all 12 SM5.0 DXBC shader bytecode headers:
```bash
reflex2_debug doctor --repo .
```

## JSONL Trace Format (`include/reflex2/trace_log.h`)

Each line is a compact JSON object with `"t"` (event type) and `"ts"` (microseconds):
- `"config"`: `WarpConfig` snapshot + optional `"scenario"`
- `"raw_mouse"`: `{"t":"raw_mouse","ts":...,"dx":...,"dy":...}`
- `"sim_start"` / `"sim_end"`: `{"t":"sim_start","ts":...,"fid":...,"mx":...,"my":...}`
- `"camera"`: `{"t":"camera","ts":...,"fid":...,"pos":[...],"right":[...],"up":[...],"fwd":[...],"near":...,"far":...,"fovY":...,"aspect":...,"depthInv":...,"v2c":[...16...]}`
- `"present_start"` / `"present"`: `{"t":"present","ts":...,"fid":...,"w":...,"h":...,"fg":...,"depth":...}`
- `"mv_probe"`: 8x8 motion-vector probe samples
