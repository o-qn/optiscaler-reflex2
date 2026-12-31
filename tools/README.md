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

### 5. Diagnose HDR HUD-diff bleed-through & linear matting (`inspect-hud`)
Simulates `shaders/hud_diff_cs.hlsl` opacity curves for SDR, HDR10 PQ, and FP16 scRGB, comparing raw 10,000-nit PQ normalization against UI-peak-normalized PQ. Pass `--compare-matte` to compare legacy `hud_diff_cs` (`lerp`) against linear-light premultiplied `hud_matte_linear_cs` (opacity error, trapped old-background leakage, and highlight retention):
```bash
reflex2_debug inspect-hud --mode pq --ui-nits 250 --bg-nits 20
reflex2_debug inspect-hud --mode scrgb --ui-nits 250 --bg-nits 20 --bg2-nits 120 --alpha 0.5 --compare-matte
reflex2_debug inspect-hud --mode pq --ui-nits 250 --bg-nits 20 --compare-matte --format json
```

### 6. Repository & configuration health check (`doctor`)
Validates `WarpConfig` bounds, mirror-pad layout alignment across resolutions/upscalers, LH/RH Latewarp matrix inversion precision, and all 12 SM5.0 DXBC shader bytecode headers:
```bash
reflex2_debug doctor --repo .
```

### 7. Simulate late-latching modes (`simulate-latch`)
Models a render queue ahead of Latewarp and compares `Off`, `QueueWait`, and `BoundedPresentWait` side-by-side (p50/p95/p99 Turn-to-GPU latency, average/p95 gain, residual pose error, and watchdog miss rate):
```bash
reflex2_debug simulate-latch --scenario all --queue-ms 12 --pre-warp-ms 0.8 --watchdog-ms 16
reflex2_debug simulate-latch --trace cold_start.jsonl --queue-ms 12 --watchdog-ms 2.5 --format json
```

### 8. Inspect border reprojection & mirror padding (`inspect-border`)
Compares raw crop/clamp, `mirror_pad`, and `temporal_border` (previous-frame reprojection + 2D fallback) across steady fast turns and turn reversals:
```bash
reflex2_debug inspect-border --width 1920 --height 1080 --fov-deg 70 --pad 32 --yaw-dps 360 --reversal-deg 8 --fps 60
reflex2_debug inspect-border --format json
```

### 9. Diff two traces for regressions (`diff-traces`)
Replays both traces and reports `IMPROVED`, `REGRESSED`, or `UNCHANGED` across convergence, warp error, soft-cap clipping, FG lock rate, pause frames, matrix residual, latency (real GPU Turn-to-GPU when telemetry is present, else anchor age), and anomaly count. Pass `--fail-on-regression` to exit with code `2` on regression:
```bash
reflex2_debug diff-traces before.jsonl after.jsonl --fail-on-regression
reflex2_debug diff-traces before.jsonl after.jsonl --format json
```

### 10. Inspect Frame Generation queue, depth reprojection & soft-cap sawtooth (`inspect-fg`)
Simulates 2x/3x/4x FG under variable queue depth comparing async `ePresentStart` cadence guessing against deterministic FIFO / explicit `onBeforePresentEx` tagging, plus generated-frame depth misalignment before/after `depth_reproject_cs` and real-vs-generated soft-cap sawtooth before/after unified `anchorCam -> targetCam` capping:
```bash
reflex2_debug inspect-fg --mult 3 --queue-depth 3 --yaw-dps 240 --fps 60 --fov-deg 60
reflex2_debug inspect-fg --mult 4 --queue-depth 4 --format json
```

### 11. Inspect 6-DOF MV camera solver & virtual pitch (`inspect-mv6dof`)
Builds a synthetic 16×12 full-frustum depth+MV grid with combat strafing and moving-object outliers, comparing `estimateRotationFromMvGrid` against joint 6-DOF `(ω, t)` Cauchy IRLS + virtual world-up pitch correction:
```bash
reflex2_debug inspect-mv6dof --yaw-deg 3 --pitch-deg 1.5 --strafe-mps 6 --fps 60 --depth-m 4 --outliers 20
reflex2_debug inspect-mv6dof --format json
```

### 12. Inspect gamepad analog-stick curve calibration (`inspect-stick`)
Simulates a deadzone + power-law analog-stick ramp (`ω = k * max(0, |s| - z)^p`), fits the response curve online, and reports recovered parameters, rate RMSE (°/s), and lead-angle error (°):
```bash
reflex2_debug inspect-stick --max-dps 360 --deadzone 0.10 --exp 2.0 --curve-frames 40 --anchor-age-ms 20
reflex2_debug inspect-stick --format json
```

### 13. Benchmark Huber-IRLS calibration vs legacy median window (`inspect-calib`)
Compares legacy `CameraTracker` median-window convergence/outlier resilience/fixed-FOV scaling/constant-gain residual against Huber-IRLS + continuous `tan(fov/2)^γ` + 2-parameter mouse-accel curve fitting:
```bash
reflex2_debug inspect-calib --sens 0.06 --fov-deg 70 --ads-fov-deg 30 --accel 0.00015
reflex2_debug inspect-calib --format json
```

## JSONL Trace Format (`include/reflex2/trace_log.h`)

Each line is a compact JSON object with `"t"` (event type) and `"ts"` (microseconds):
- `"config"`: `WarpConfig` snapshot + optional `"scenario"`
- `"raw_mouse"`: `{"t":"raw_mouse","ts":...,"dx":...,"dy":...}`
- `"sim_start"` / `"sim_end"`: `{"t":"sim_start","ts":...,"fid":...,"mx":...,"my":...}`
- `"camera"`: `{"t":"camera","ts":...,"fid":...,"pos":[...],"right":[...],"up":[...],"fwd":[...],"near":...,"far":...,"fovY":...,"aspect":...,"depthInv":...,"v2c":[...16...]}`
- `"present_start"` / `"present"`: `{"t":"present","ts":...,"fid":...,"w":...,"h":...,"fg":...,"depth":...}`
  - Optional Phase 2 telemetry fields on `"present"` (omitted when unset; Phase 1 traces remain 100% compatible): `"latchMode"` (`0`/`1`/`2`), `"preWarpDoneUs"`, `"cpuLatchUs"`, `"gpuDoneUs"`, `"transLeadM"`, `"borderUncovPct"`
  - Optional Phase 3 FG metadata fields on `"present"` (omitted when unset; Phase 1 & 2 traces remain 100% compatible): `"fgPhaseT"` (`[0, 1]`), `"fgGen"` (`bool`), `"fgSrc"` (`0=auto, 1=explicit, 2=dlssg-queue`), `"fgQ"` (queue depth), `"uiAlpha"` (`bool`)
- `"mv_probe"`: 8x8 motion-vector probe samples
