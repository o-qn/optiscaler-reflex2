# optiscaler-reflex2

A C++20 module that runs NVIDIA Reflex 2 Frame Warp (`nvngx_latewarp.dll`, NGX feature 15) inside OptiScaler for D3D12 games.

## Why build it into OptiScaler

Existing Frame Warp mods ship as ReShade add-ons, which run into two walls on Linux under Wine and Proton. First, ReShade's separate overlay presenter relies on Windows DirectComposition, which fails with `0x80004001` (`E_NOTIMPL`). Second, compiling helper HLSL compute shaders at runtime through Wine's builtin `d3dcompiler_47.dll` (`vkd3d-shader`) rejects `RWByteAddressBuffer.InterlockedAdd`.

Running inside OptiScaler avoids both issues. Frame Warp operates directly on the game's swapchain backbuffer right before `Present`, with no overlay window or DirectComposition dependency. The helper compute shaders in `shaders/` use plain SM5.0 `Texture2D`/`RWTexture2D` operations and ship as precompiled `fxc` bytecode headers. Instead of initializing a competing NGX runtime or calling `Shutdown`, the module takes D3D12 NGX function pointers from OptiScaler and reuses its Streamline and upscaler camera, HUD-less, UI-alpha, motion-vector, and depth hooks.

All non-D3D12 code (matrix/SO(3) math, `Latewarp.MatrixBuffer` packing, camera history, pitched world-up calibration, menu pause detection, FG cadence & DLSS-G FIFO tracking, temporal HUD & border reprojection, depth reprojection & linear HUD matting, MV rotation estimation, Draw Ahead prediction, late-latching math, `LatewarpSession` lifecycle, JSONL tracing, and the lock-free mouse delta ring) is portable C++20 and tested directly on Linux.

## Key capabilities (v0.8+)

- **1x Frame Warp (Streamline & Universal):**
  - Streamline mode consumes exact-frame `sl::Constants` camera poses, `eSimulationStart` / `ePresentStart` markers, typed `StreamlineResourceTag` resources (depth, HUD-less, motion vectors, and optional native `eBufferTypeUIColorAndAlpha` with `uiPremultiplied`), and SDR / HDR10 PQ / FP16 scRGB swapchains.
  - Universal view-space mode (`CameraSourceMode::Auto` / `Universal`) drives non-Streamline games from OptiScaler's DX12 upscaler depth and motion vectors using a depth-edge-filtered 16x12 6-DOF MV camera probe (`mv_camera_probe_16x12_cs` + `VirtualPitchEstimator`, with fallback to `mv_camera_probe_cs` 8x8).
  - Fast Huber-IRLS calibration (`tan(fov/2)^gamma` + mouse-accel detection), persistent per-game profile caching (`saveCalibrationProfile()` / `loadCalibrationProfile()`), 8 kHz `GetRawInputBuffer` burst batching, and opt-in analog-stick hooks (`onGamepadStickArrived()` / `onGamepadStickConsumed()`).
  - Fused `depth_prep_cs` extracts plane 0 of packed depth-stencil buffers, builds a 1/4-res min/max depth pyramid, and optionally emits the viewmodel mask in a single pass (with fallback to `depth_extract_cs`).
  - Opt-in zero-copy direct swapchain SRV read (`setBackbufferHasShaderResourceUsage(true)`) skips the `backbuffer -> colourCopy_` copy when HUD, border-history, mirror-pad, and host-FG passes are inactive.
- **Masking, HUD matting & border reconstruction:**
  - Linear-light color-line HUD matting (`hud_matte_linear_cs`) recovers HDR/SDR alpha with 1-px grain suppression and solid-panel closure (defaulting to alpha-only backcompat `OutputMode = 2` with fallback to `hud_diff_cs`).
  - Native `UIColorAlpha` forwarding (`Latewarp.UsePremultiplyUIAlpha`), temporal static-HUD locking (`autoStaticHud`), first-person viewmodel exclusion, and 1/4-res third-person character protection (`character_mask_qres_cs`, falling back to `character_mask_cs` for full-res incoming masks).
  - Temporal previous-frame border reprojection (`temporal_border_cs` with dedicated `t4 PrevNoWarpMaskTex` and `prevBackbuffer_` color history across `autoStaticHud`, non-HUD-less, and format-checked HUD-less modes), falling back to `edge_blur_cs` in `QueueWait` or when unavailable.
  - Optional mirrored border padding (`mirrorEdgePadPx`, 0 to 128 px), Edge Overscan (`overscanZoomIn`), and Zoom Out debug projection (`debugZoomOut`).
- **Low-latency scheduling, SO(3) roll & parallax:**
  - `LateLatchMode`: `Off` (single-stage default), `QueueWait` (two-stage async worker thread updating `Latewarp.MatrixBuffer`), and `BoundedPresentWait` (capped wait for pre-warp completion before latching fresh input).
  - GPU-clock calibration telemetry via `GetClockCalibration()` timestamps, plus optional `TraceRecorder` JSONL recording (`recordPresentWithTelemetry()`, `recordPresentEx()`).
  - `preserveCameraRoll` (SO(3) log/exp composition) and opt-in bounded `translationLeadScale` camera-velocity parallax lead (applied cleanly inside `recomputeLateLatchMatrix()`).
  - Per-slot N-4 GPU fence pipelining, `kUnknownResourceState` (`UINT32_MAX`) vs `COMMON` (`0u`) safety, `onSwapChainResize()`, splash-format recovery, and `LatewarpSession` create/eval backoff.
- **Frame Generation (2x–4x+):**
  - `onDlssgEvaluate(...)` + `DlssgQueueTracker` match `slEvaluateFeature(kFeatureDLSS_G)` calls to Presents in deterministic FIFO order (handling variable queue depth and dynamic multiplier switches).
  - `onBeforePresentEx(..., PresentFrameMeta)` accepts explicit OptiFG/FSR-FG or DLSS-G metadata and falls back to `FgCadenceTracker` (`Auto` / `Original` / `Spaced`).
  - `computeUnifiedFgMaxAngleDeg(...)` shares one C0-continuous `anchorCam -> targetCam` soft-cap across real and generated frames (preventing sawtooth wobble).
  - `depth_reproject_cs` reprojects generated-frame depth into `sourceCam(phaseT)` (`HasMv = 0.0f` until object-relative MVs are supplied), and `Latewarp.MotionVectors` / `MV.Scale.X/Y` forward exact-frame MVs when unpadded.

## What you need

Supply your own `nvngx_latewarp.dll` next to the game executable or OptiScaler DLL. No NVIDIA runtime binaries or proprietary NGX SDK headers are included in this repository.

## Project layout

```text
CMakeLists.txt                   Portable CMake build (reflex2::reflex2 static lib, tools, 18 CTest targets)
scripts/shader_bytecode.py       SM5.0 HLSL compile, canonical header wrap, verify, and self-check tool
include/reflex2/
  types.h                        Log callback types, camera constants, config, input, and status structs
  math.h                         Row-major 4x4 math, SO(3) log/exp/compose, world-up & MatrixBuffer helpers
  camera_tracker.h               Camera history, frame-pair lookup, pitched calibration, parallax & pause logic
  draw_ahead.h                   Header-only Draw Ahead velocity & braking predictor
  engine_policy.h                Snapshot freshness, StreamlineResourceTag, PresentFrameMeta & unified FG cap
  fg_cadence.h                   Frame Generation cadence and spaced-present phase tracker
  dlssg_queue.h                  Header-only bounded FIFO DLSS-G evaluate-to-Present tracker (1x..6x)
  fg_depth_and_hud.h             Header-only FP64 depth reprojection & linear-light HUD matting references
  temporal_hud.h                 Temporal static-HUD reprojection matrix & update gating
  temporal_border.h              Header-only FP64 temporal border matrices, depth pyramid & qres mask refs
  mv_camera.h                    8x8 rotation & 16x12 6-DOF IRLS MV estimators + VirtualPitchEstimator
  profile_cache.h                Header-only persistent per-game CalibrationProfile serialization/IO
  gamepad_input.h                Header-only lock-free StickStateRing & StickCurveCalibrator
  raw_input.h                    Lock-free atomic seqlock mouse delta ring and Win32 Raw Input reader
  late_latch.h                   Two-stage late-latch job, state machine, clock calibration & EMA/p95 metrics
  latewarp_ngx.h                 Host-injected NGX feature 15 wrapper (MV, UIAlpha, EvalFlags, FrameID)
  trace_log.h                    Optional JSONL trace recorder/reader (Phase 1-3 compatible)
  framewarp_engine.h             D3D12 pre-Present Frame Warp orchestrator
  *_cs_bytecode.h                18 precompiled SM5.0 compute shader bytecodes (fxc)
src/                             Implementations (portable core plus _WIN32 D3D12 and Raw Input code)
shaders/                         18 SM5.0 HLSL compute shaders:
                                   character_mask_cs, character_mask_qres_cs, depth_extract_cs,
                                   depth_prep_cs, depth_reproject_cs, edge_blur_cs, fg_apart_cs,
                                   fg_unhud_cs, gun_mask_cs, hud_diff_cs, hud_matte_linear_cs,
                                   mirror_pad_r_cs, mirror_pad_rgba_cs, mv_camera_probe_16x12_cs,
                                   mv_camera_probe_cs, temporal_border_cs, temporal_hud_mask_cs,
                                   temporal_hud_update_cs
tools/reflex2_debug.cpp          Offline diagnostic CLI (doctor, replay, inspect-fg/hud/border/mv6dof/stick/calib, ...)
tests/                           18 CTest checks (17 C++20 unit/CLI tests + shader_bytecode self-check)
```

## Building and running tests

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DREFLEX2_BUILD_TESTS=ON -DREFLEX2_WARNINGS_AS_ERRORS=ON
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

Verify the 18 canonical SM5.0 shader headers:

```bash
python3 scripts/shader_bytecode.py self-check --header-dir include/reflex2
```

Run the offline diagnostic CLI (see [tools/README.md](tools/README.md) for all subcommands):

```bash
./build/reflex2_debug doctor --repo .
./build/reflex2_debug inspect-fg --mult 3 --queue-depth 3 --yaw-dps 240 --fps 60 --fov-deg 60
./build/reflex2_debug inspect-hud --mode pq --ui-nits 250 --bg-nits 20 --bg2-nits 100 --alpha 1.0 --ui-peak-nits 250 --compare-matte
```

## Host integration guide

Consume via `add_subdirectory(optiscaler-reflex2)` and link `reflex2::reflex2` (C++20, public `include/`). The repo compiles cleanly on Windows MSVC **without `NOMINMAX`**.

1. **Initialize once per D3D12 device:**
   Populate `NgxD3D12Callbacks` (`init`, `destroyParams`, and `setFloat` are optional), optionally call `setLogCallback(...)` / `setTraceRecorder(...)`, and call `engine.initialize(device, callbacks, latewarpDir, logDir, startOwnRawInput)`.
2. **Per-frame hook order:**
   - **Input thread (lock-free, no GPU wait):** `onRawMouseArrived(dx, dy)` -> optional `computeDrawAheadPacketDelta(...)` -> `onRawMouseConsumed(seq, leadTotalX, leadTotalY)`.
   - **Simulation start (Streamline):** `onSimulationStart(frameId)` (and optional `onSimulationEnd(frameId)`).
   - **Camera, FG & resources:**
     - Streamline: `onStreamlineConstants(cam)` -> `onStreamlineResources(StreamlineResourceTag, cmdList)` (legacy 12-arg overload also supported) -> `onStreamlineEvaluate(frameId, cmdList)` -> optional `onDlssgEvaluate(frameToken, prevFrameToken, numFramesToGenerate, evalUs, backbufferHint)`.
     - Non-Streamline / fallback: `onUpscalerInputs(inputs, cmdList)`.
   - **Present boundary:** `onPresentStart(frameId)` (when available), then `onBeforePresentEx(queue, backbuffer, PresentFrameMeta)` (or legacy `onBeforePresent(queue, backbuffer, frameId)`) right before `IDXGISwapChain::Present`.
3. **Resource state & lifecycle contracts:**
   - `onBeforePresentEx()` expects `backbuffer` in `D3D12_RESOURCE_STATE_PRESENT` and leaves it in `D3D12_RESOURCE_STATE_PRESENT`.
   - Call `setBackbufferHasShaderResourceUsage(true)` only when swapchain buffers include `DXGI_USAGE_SHADER_INPUT`.
   - Pass accurate `D3D12_RESOURCE_STATES`: `kUnknownResourceState` (`UINT32_MAX`) skips snapshots and live reads; `0u` is strictly `D3D12_RESOURCE_STATE_COMMON` and emits explicit `COMMON <-> COPY_SOURCE` barriers.
   - Call `setSwapChainColorSpace(dxgiColorSpace)` on `SetColorSpace1`, `onSwapChainResize()` before `ResizeBuffers()`, `setHostFrameGenActive(active)` when external FG is running, and `shutdown()` before destroying the D3D12 device. `LatewarpSession` never calls the host's NGX `Shutdown`.

## Contributing

- See [CONTRIBUTING.md](CONTRIBUTING.md) for formatting, testing, and shader regeneration instructions.
- See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for MIT notices covering files adapted from [JeanueOW/reflex2warp](https://github.com/JeanueOW/reflex2warp).

## Inspiration

Inspired by earlier ReShade-based Reflex 2 Frame Warp projects ([chasmlol/reflex2-framewarp-reshade](https://github.com/chasmlol/reflex2-framewarp-reshade) and [JeanueOW/reflex2warp](https://github.com/JeanueOW/reflex2warp)).
