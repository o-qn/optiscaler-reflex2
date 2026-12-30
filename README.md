# optiscaler-reflex2

A C++20 module that runs NVIDIA Reflex 2 Frame Warp (`nvngx_latewarp.dll`, NGX feature 15) inside OptiScaler for D3D12 games.

## Why build it into OptiScaler

Existing Frame Warp mods ship as ReShade add-ons, which run into two walls on Linux under Wine and Proton. First, ReShade's separate overlay presenter relies on Windows DirectComposition, which fails with `0x80004001` (`E_NOTIMPL`). Second, compiling helper HLSL compute shaders at runtime through Wine's builtin `d3dcompiler_47.dll` (`vkd3d-shader`) rejects `RWByteAddressBuffer.InterlockedAdd`.

Running inside OptiScaler avoids both issues. Frame Warp writes into the game's swapchain backbuffer right before `Present`, so there is no extra overlay window or DirectComposition dependency. The helper compute shaders in `shaders/` use plain SM5.0 `Texture2D`/`RWTexture2D` operations and ship as precompiled `fxc` bytecode headers. Instead of initializing a competing NGX runtime or calling `Shutdown`, the module takes D3D12 NGX function pointers from OptiScaler and reuses its Streamline and upscaler camera, HUD-less, motion-vector, and depth hooks.

All of the non-D3D12 code (matrix math, `Latewarp.MatrixBuffer` packing, camera history, pitched world-up calibration, menu pause detection, FG cadence tracking, temporal HUD tracking, MV rotation estimation, Draw Ahead prediction, `LatewarpSession` lifecycle, and the lock-free mouse delta ring) is portable C++20 and tested directly on Linux.

## Current features

Tested in Cyberpunk 2077 under Linux/Proton (`vkd3d-proton`) on RTX 3080 Ti:

- **1x Frame Warp (Streamline & Universal):**
  - Streamline mode uses exact-frame `sl::Constants` camera poses, `eSimulationStart` / `ePresentStart` markers, and HUD-less / depth snapshots (with SDR, 10-bit HDR10 PQ, and FP16 linear scRGB normalization).
  - Universal view-space mode (`CameraSourceMode::Auto` / `Universal`) drives non-Streamline games from OptiScaler's DX12 upscaler depth and motion vectors, estimating camera rotation via an 8x8 MV probe for sensitivity auto-calibration and menu pause detection.
  - Packed depth-stencil extraction (`depth_extract_cs`) copies plane 0 into clean `R32_FLOAT` for Latewarp and aux compute passes.
- **Masking & edge handling:**
  - Temporal static-HUD lock (`autoStaticHud`) protects static HUD elements in steady 1x when Streamline HUD-less buffers are unavailable.
  - First-person viewmodel exclusion mask (0.0 to 2.0 m, default 0.75 m).
  - Third-person character protection mask with automatic orbit-pivot distance estimation and MV residual checks.
  - Optional mirrored border padding (`mirrorEdgePadPx`, 0 to 128 px) with shared color/depth frustum scaling, narrow-strip post-warp edge reflection (`edgeBlur`), Edge Overscan (`overscanZoomIn`), and Zoom Out debug projection (`debugZoomOut`).
- **Input & latency tuning:**
  - Live pre-game mouse anchoring with world-up-aware yaw/pitch auto-calibration, smooth trust fade, reversal clamping, FOV-scaled max warp angle, artificial Input Delay (0 to 30 ms), optional Draw Ahead velocity/braking predictor (offline single-player only), and GPU-fence Turn-to-GPU latency tracking.
  - Transient `LatewarpSession::createFeature` recovery with exponential backoff, lazy `uiColorAlphaTex_` allocation, safe GPU fence-timeout handling, and optional `LogCallback` diagnostics.
- **Frame Generation (2x and higher, experimental):** `FgTimingMode` supports `Auto`, `Original`, and `Spaced` cadence tracking, the 2x+ lock rides through single-frame stalls, and the host FG guard keeps 1x HUD/mask passes from firing during active FG. Because `sl.dlss_g` presents asynchronously with variable queue depth relative to game-thread `ePresentStart` markers, fast turns can still show phase drift or edge artifacts.

## What you need

You must supply your own `nvngx_latewarp.dll` (placed next to the game executable or OptiScaler DLL). No NVIDIA runtime binaries or proprietary NGX SDK headers are included in this repository.

## Project layout

```text
CMakeLists.txt                   Portable CMake build (reflex2::reflex2 static library + CTest)
scripts/shader_bytecode.py       SM5.0 HLSL compile, header wrap, verify, and self-check tool
include/reflex2/
  types.h                        Log callback types, camera constants, config, input, and status structs
  math.h                         Row-major 4x4 math, world-up helpers, mirror-pad layout, MatrixBuffer builder
  camera_tracker.h               Camera history, frame-pair lookup, pitched calibration, pivot & pause detection
  draw_ahead.h                   Header-only Draw Ahead velocity & braking predictor
  engine_policy.h                Header-only snapshot freshness, legacy tag, universal ring, and pivot policies
  fg_cadence.h                   Frame Generation cadence and spaced-present phase tracker
  temporal_hud.h                 Temporal static-HUD reprojection matrix & update gating
  mv_camera.h                    8x8 motion-vector camera rotation estimator
  raw_input.h                    Lock-free atomic seqlock mouse delta ring and Win32 Raw Input reader
  latewarp_ngx.h                 Host-injected NGX feature 15 session wrapper with create retry backoff
  framewarp_engine.h             D3D12 pre-Present Frame Warp coordinator
  *_cs_bytecode.h                Precompiled SM5.0 compute shader bytecodes (fxc)
src/                             Implementations (portable core plus _WIN32 D3D12 and Raw Input code)
shaders/                         12 SM5.0 HLSL compute shaders:
                                   character_mask_cs, depth_extract_cs, edge_blur_cs, fg_apart_cs,
                                   fg_unhud_cs, gun_mask_cs, hud_diff_cs, mirror_pad_r_cs,
                                   mirror_pad_rgba_cs, mv_camera_probe_cs, temporal_hud_mask_cs,
                                   temporal_hud_update_cs
tests/                           9 standalone C++20 unit tests (math, camera_tracker, raw_input,
                                 fg_cadence, temporal_hud, mv_camera, draw_ahead, latewarp_ngx,
                                 engine_policy)
```

## Building and running tests

### CMake + CTest (Linux and Windows)

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DREFLEX2_BUILD_TESTS=ON -DREFLEX2_WARNINGS_AS_ERRORS=ON
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

### Direct `g++` on Linux

```bash
mkdir -p build
g++ -std=c++20 -Wall -Wextra -Werror -Iinclude src/math.cpp tests/test_math.cpp -o build/test_math && ./build/test_math
g++ -std=c++20 -Wall -Wextra -Werror -Iinclude src/math.cpp src/camera_tracker.cpp tests/test_camera_tracker.cpp -o build/test_camera && ./build/test_camera
g++ -std=c++20 -Wall -Wextra -Werror -Iinclude src/raw_input_win32.cpp tests/test_raw_input.cpp -o build/test_raw_input && ./build/test_raw_input
g++ -std=c++20 -Wall -Wextra -Werror -Iinclude src/math.cpp src/fg_cadence.cpp tests/test_fg_cadence.cpp -o build/test_fg_cadence && ./build/test_fg_cadence
g++ -std=c++20 -Wall -Wextra -Werror -Iinclude src/math.cpp src/temporal_hud.cpp tests/test_temporal_hud.cpp -o build/test_temporal_hud && ./build/test_temporal_hud
g++ -std=c++20 -Wall -Wextra -Werror -Iinclude src/math.cpp src/mv_camera.cpp tests/test_mv_camera.cpp -o build/test_mv_camera && ./build/test_mv_camera
g++ -std=c++20 -Wall -Wextra -Werror -Iinclude tests/test_draw_ahead.cpp -o build/test_draw_ahead && ./build/test_draw_ahead
g++ -std=c++20 -Wall -Wextra -Werror -Iinclude src/latewarp_ngx_d3d12.cpp tests/test_latewarp_ngx.cpp -o build/test_latewarp_ngx && ./build/test_latewarp_ngx
g++ -std=c++20 -Wall -Wextra -Werror -Iinclude src/math.cpp src/temporal_hud.cpp tests/test_engine_policy.cpp -o build/test_engine_policy && ./build/test_engine_policy
```

## Host integration guide

Consume the module in CMake via `add_subdirectory(optiscaler-reflex2)` and link against `reflex2::reflex2` (sets C++20 and public include paths automatically).

1. **Initialize once per D3D12 device:**
   Populate `NgxD3D12Callbacks` (all callbacks except `init`/`destroyParams` are required by `isComplete()`), optionally register `engine.setLogCallback(...)`, and call `engine.initialize(device, callbacks, latewarpDir, logDir, startOwnRawInput)`. Pass `startOwnRawInput = false` if the host feeds raw mouse input directly.
2. **Per-frame hook order:**
   - **Input thread (lock-free, no GPU wait):** `onRawMouseArrived(dx, dy)` → optional `computeDrawAheadPacketDelta(...)` → `onRawMouseConsumed(seq, leadTotalX, leadTotalY)` (or `pollDrawAheadSettle(...)` when idle).
   - **Simulation start (Streamline):** `onSimulationStart(frameId)` from `slReflexSetMarker` / `slPCLSetMarker`.
   - **Camera & resource hooks:**
     - Streamline games: `onStreamlineConstants(cam)` → `onStreamlineResources(depth, ..., hudless, ...)` → `onStreamlineEvaluate(frameId, cmdList)`.
     - Non-Streamline games (or fallback): `onUpscalerInputs(inputs, cmdList)`.
   - **Present boundary:** `onPresentStart(frameId)` (when available), then `onBeforePresent(queue, backbuffer, frameId)` right before `IDXGISwapChain::Present`.
3. **Resource state & threading contracts:**
   - `onBeforePresent()` expects `backbuffer` in `D3D12_RESOURCE_STATE_PRESENT` and leaves it in `D3D12_RESOURCE_STATE_PRESENT`.
   - Pass accurate `D3D12_RESOURCE_STATES` for depth/HUD-less/MV snapshots (`kUnknownResourceState` / `UINT32_MAX` skips snapshots and live reads; `0` is strictly `D3D12_RESOURCE_STATE_COMMON` and emits explicit `COMMON ↔ COPY_SOURCE` barriers).
   - Call `setSwapChainColorSpace(dxgiColorSpace)` when `SetColorSpace1` is observed so 10-bit SDR is not misclassified as HDR10 PQ, and call `onSwapChainResize()` before `IDXGISwapChain::ResizeBuffers()`.
   - Call `setHostFrameGenActive(active)` when external Frame Generation is active so 1x HUD and mask passes stay disabled.
   - Call `shutdown()` before destroying the D3D12 device. `LatewarpSession` intentionally never calls the host's NGX `Shutdown`.

## Contributing

- See [CONTRIBUTING.md](CONTRIBUTING.md) for formatting, testing, and shader regeneration instructions.
- See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for MIT notices covering files adapted from [JeanueOW/reflex2warp](https://github.com/JeanueOW/reflex2warp).

## Inspiration

Inspired by earlier ReShade-based Reflex 2 Frame Warp projects ([chasmlol/reflex2-framewarp-reshade](https://github.com/chasmlol/reflex2-framewarp-reshade) and [JeanueOW/reflex2warp](https://github.com/JeanueOW/reflex2warp)).
