# optiscaler-reflex2

A C++20 module that runs NVIDIA Reflex 2 Frame Warp (`nvngx_latewarp.dll`, NGX feature 15) inside OptiScaler for D3D12 games.

## Why build it into OptiScaler

Existing Frame Warp mods ship as ReShade add-ons, which run into two walls on Linux under Wine and Proton. First, ReShade's separate overlay presenter relies on Windows DirectComposition, which fails with `0x80004001` (`E_NOTIMPL`). Second, compiling helper HLSL compute shaders at runtime through Wine's builtin `d3dcompiler_47.dll` (`vkd3d-shader`) rejects `RWByteAddressBuffer.InterlockedAdd`.

Running inside OptiScaler avoids both issues. Frame Warp writes into the game's swapchain backbuffer right before `Present`, so there is no extra overlay window or DirectComposition dependency. The helper compute shaders in `shaders/` use plain SM5.0 `Texture2D`/`RWTexture2D` operations and ship as precompiled `fxc` bytecode headers. Instead of initializing a competing NGX runtime or calling `Shutdown`, the module takes D3D12 NGX function pointers from OptiScaler and reuses its Streamline camera, HUD-less, and depth hooks.

All of the non-D3D12 code (matrix math, `Latewarp.MatrixBuffer` packing, Streamline camera history, sensitivity auto-calibration, menu pause detection, FG cadence tracking, and the lock-free mouse delta ring) is portable C++20 and tested directly on Linux.

## Current status

Tested in Cyberpunk 2077 under Linux/Proton (`vkd3d-proton`) on RTX 3080 Ti:

- 1x Frame Warp works with live pre-game mouse anchoring, automatic yaw/pitch sensitivity calibration, exact-frame depth and HUD-less snapshots (keeping the HUD still during warps), and a 0.75 m first-person viewmodel mask to keep weapons from smearing against the background.
- Frame Generation (2x and higher) is experimental. `sl.dlss_g` presents asynchronously with variable queue depth relative to game-thread `ePresentStart` markers, so HUD separation stays disabled in FG mode and fast turns can still show phase drift or edge artifacts.
- At low base framerates (around 30 FPS), edge inpainting on fast mouse turns is noticeable because each frame covers a larger rotation angle.

## What you need

You must supply your own `nvngx_latewarp.dll` (placed next to the game executable or OptiScaler DLL). No NVIDIA runtime binaries or proprietary NGX SDK headers are included in this repository.

## Project layout

```text
include/reflex2/
  types.h              Camera constants, config, input samples, and status structs
  math.h               Row-major 4x4 matrix math and Latewarp.MatrixBuffer builder
  camera_tracker.h     Streamline camera history, exact frame-pair lookup, sensitivity calibration, and pause detection
  fg_cadence.h         Frame Generation cadence and spaced-present phase tracker
  raw_input.h          Lock-free mouse delta ring with consumed sequence tracking and Win32 Raw Input reader
  latewarp_ngx.h       Host-injected NGX feature 15 session wrapper
  framewarp_engine.h   D3D12 pre-Present Frame Warp coordinator
  *_cs_bytecode.h      Precompiled SM5.0 compute shader bytecodes (fxc)
src/                   Implementations (portable core plus _WIN32 D3D12 and Raw Input code)
shaders/               SM5.0 HLSL compute shaders (hud_diff_cs, gun_mask_cs, fg_apart_cs, fg_unhud_cs)
tests/                 Standalone C++20 unit tests
```

## Running the tests on Linux

```bash
g++ -std=c++20 -Wall -Wextra -Werror -Iinclude src/math.cpp tests/test_math.cpp -o test_math && ./test_math
g++ -std=c++20 -Wall -Wextra -Werror -Iinclude src/math.cpp src/camera_tracker.cpp tests/test_camera_tracker.cpp -o test_camera && ./test_camera
g++ -std=c++20 -Wall -Wextra -Werror -Iinclude src/raw_input_win32.cpp tests/test_raw_input.cpp -o test_raw_input && ./test_raw_input
g++ -std=c++20 -Wall -Wextra -Werror -Iinclude src/math.cpp src/fg_cadence.cpp tests/test_fg_cadence.cpp -o test_fg_cadence && ./test_fg_cadence
```

## Credits

The NGX feature 15 parameter names, `Latewarp.MatrixBuffer` layout, Streamline camera matching, and pause heuristics draw from two MIT-licensed projects:

- [chasmlol/reflex2-framewarp-reshade](https://github.com/chasmlol/reflex2-framewarp-reshade)
- [JeanueOW/reflex2warp](https://github.com/JeanueOW/reflex2warp)
