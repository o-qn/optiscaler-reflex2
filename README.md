# optiscaler-reflex2

A C++20 module that runs NVIDIA Reflex 2 Frame Warp (`nvngx_latewarp.dll`, NGX feature 15) directly inside OptiScaler for D3D12 games.

## Why build it into OptiScaler

Existing Frame Warp mods ship as ReShade add-ons, which run into two walls on Linux under Wine and Proton. First, ReShade's separate overlay presenter relies on Windows DirectComposition, which fails with `0x80004001` (`E_NOTIMPL`). Second, compiling helper HLSL compute shaders at runtime through Wine's builtin `d3dcompiler_47.dll` (`vkd3d-shader`) rejects `RWByteAddressBuffer.InterlockedAdd`.

Running inside OptiScaler avoids both issues. Frame Warp writes into the game's swapchain backbuffer right before `Present`, so there is no extra overlay window or DirectComposition dependency. The HUD difference shader (`shaders/hud_diff_cs.hlsl`) uses plain SM5.0 `Texture2D`/`RWTexture2D` reads and writes and is compiled at build time with `fxc`. Instead of initializing a competing NGX runtime or calling `Shutdown`, the module takes D3D12 NGX function pointers from OptiScaler and reuses its Streamline camera and depth hooks.

All of the non-D3D12 code (matrix math, `Latewarp.MatrixBuffer` packing, Streamline camera ring, sensitivity auto-calibration, menu pause detection, and the lock-free mouse delta ring) is portable C++20 and tested directly on Linux.

## What you need

You must supply your own `nvngx_latewarp.dll` (placed next to the game executable or OptiScaler DLL). No NVIDIA runtime binaries or proprietary NGX SDK headers are included in this repository.

## Project layout

```text
include/reflex2/
  types.h            Camera constants, config, input samples, and status structs
  math.h             Row-major 4x4 matrix math and Latewarp.MatrixBuffer builder
  camera_tracker.h   Streamline camera history, sensitivity calibration, and pause detection
  raw_input.h        Lock-free mouse delta ring and Win32 Raw Input reader
  latewarp_ngx.h     Host-injected NGX feature 15 session wrapper
  framewarp_engine.h D3D12 pre-Present Frame Warp coordinator
src/                 Implementations (portable core plus _WIN32 D3D12 and Raw Input code)
shaders/             SM5.0 HLSL HUD-difference mask compute shader
tests/               Standalone C++20 unit tests
```

## Running the tests on Linux

```bash
g++ -std=c++20 -Wall -Wextra -Werror -Iinclude src/math.cpp tests/test_math.cpp -o test_math && ./test_math
g++ -std=c++20 -Wall -Wextra -Werror -Iinclude src/math.cpp src/camera_tracker.cpp tests/test_camera_tracker.cpp -o test_camera && ./test_camera
g++ -std=c++20 -Wall -Wextra -Werror -Iinclude src/raw_input_win32.cpp tests/test_raw_input.cpp -o test_raw_input && ./test_raw_input
```

## Credits

The NGX feature 15 parameter names, `Latewarp.MatrixBuffer` layout, Streamline camera matching, and pause heuristics draw from two MIT-licensed projects:

- [chasmlol/reflex2-framewarp-reshade](https://github.com/chasmlol/reflex2-framewarp-reshade)
- [JeanueOW/reflex2warp](https://github.com/JeanueOW/reflex2warp)
