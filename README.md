# optiscaler-reflex2

Native C++20 NVIDIA Reflex 2 Frame Warp (`nvngx_latewarp.dll`, NGX Feature 15) module designed for direct in-place integration into **OptiScaler**, without ReShade or Windows DirectComposition dependencies.

## Why in-place OptiScaler integration?

Running ReShade's `DirectComposition` overlay presenter (`Own presentation`) under Wine/Proton fails with `0x80004001`, and runtime HLSL compilation via Wine's builtin `d3dcompiler_47.dll` (`vkd3d-shader`) rejects compute shaders using `RWByteAddressBuffer.InterlockedAdd`.

`optiscaler-reflex2` avoids both problems:
- **In-place pre-Present warping**: warps directly into the swapchain backbuffer before `Present`, working cleanly on both Windows and Linux/Proton.
- **Precompilable SM5.0 HLSL**: simple `Texture2D`/`RWTexture2D` compute shader (`shaders/hud_diff_cs.hlsl`) compiled at build time via `fxc`.
- **Host-injected NGX callbacks**: plugs into OptiScaler's existing D3D12 NGX / Streamline hooks without managing a conflicting NGX lifecycle or calling `Shutdown`.
- **Portable core**: matrix math, `Latewarp.MatrixBuffer` computation, Streamline camera tracking, auto-sensitivity calibration, pause gating, and lock-free mouse delta queue are OS-agnostic and unit-tested natively on Linux.

## Layout

```text
include/reflex2/
  types.h            Core camera, config, input, and status types
  math.h             Row-major 4x4 matrix math & MatrixBuffer builder
  camera_tracker.h   Streamline camera ring, sensitivity calibrator, pause gate
  raw_input.h        Lock-free mouse delta ring + Win32 Raw Input reader
  latewarp_ngx.h     Host-injected NGX Feature 15 session wrapper
  framewarp_engine.h High-level D3D12 pre-Present Frame Warp orchestrator
src/                 Implementations (portable core + _WIN32 D3D12/RawInput)
shaders/             SM5.0 HLSL HUD-difference mask shader
tests/               Standalone C++20 unit tests (run natively on Linux/Windows)
```

## Building & Running Tests (Linux)

```bash
g++ -std=c++20 -Wall -Wextra -Werror -Iinclude src/math.cpp tests/test_math.cpp -o test_math && ./test_math
g++ -std=c++20 -Wall -Wextra -Werror -Iinclude src/math.cpp src/camera_tracker.cpp tests/test_camera_tracker.cpp -o test_camera && ./test_camera
g++ -std=c++20 -Wall -Wextra -Werror -Iinclude tests/test_raw_input.cpp -o test_raw_input && ./test_raw_input
```

## Credits & Inspirations

Design details for NGX Feature 15 (`Latewarp.*` parameters, `Latewarp.MatrixBuffer` convention, Streamline camera/tag pairing, and pause heuristics) draw inspiration from:
- [chasmlol/reflex2-framewarp-reshade](https://github.com/chasmlol/reflex2-framewarp-reshade) (MIT License)
- [JeanueOW/reflex2warp](https://github.com/JeanueOW/reflex2warp) (MIT License)

No NVIDIA runtime DLLs or proprietary SDK headers are included in this repository.
