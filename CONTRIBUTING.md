# Contributing

Thanks for contributing to `optiscaler-reflex2`.

## Code formatting

C++ headers and sources follow `.clang-format` (checked in CI with `clang-format==23.1.3`):

```bash
find include src tests -type f \( -name '*.h' -o -name '*.cpp' \) | sort | \
  xargs clang-format --dry-run --Werror --style=file
```

To format modified files in place:

```bash
clang-format -i --style=file <files...>
```

## Building and running tests

With CMake (Linux or Windows):

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DREFLEX2_BUILD_TESTS=ON -DREFLEX2_WARNINGS_AS_ERRORS=ON
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

To run AddressSanitizer + UndefinedBehaviorSanitizer locally on Linux:

```bash
cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DREFLEX2_BUILD_TESTS=ON -DREFLEX2_WARNINGS_AS_ERRORS=ON \
  -DCMAKE_CXX_FLAGS="-O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer" \
  -DCMAKE_EXE_LINKER_FLAGS="-fsanitize=address,undefined"
cmake --build build-asan --parallel
ctest --test-dir build-asan --output-on-failure
```

Keep MSVC compatibility in mind for headers and Windows sources: parenthesize `(std::min)` / `(std::max)` where `<windows.h>` may be included, and avoid warnings under `/W4 /WX` and `-Wall -Wextra -Werror`.

## Updating HLSL shaders

All compute shaders in `shaders/` target SM5.0 (`cs_5_0`) and avoid `RWByteAddressBuffer.InterlockedAdd` so they stay compatible with Wine/Proton (`vkd3d-proton`).

After editing any `.hlsl` file, regenerate its committed bytecode header on Windows using `fxc` and `scripts/shader_bytecode.py`:

```cmd
python scripts\shader_bytecode.py compile --shaders-dir shaders --out-dir build\shaders --wrap-dir include\reflex2
python scripts\shader_bytecode.py verify --cso-dir build\shaders --header-dir include\reflex2
```

Windows CI compiles all 12 shaders, uploads the regenerated `*_cs_bytecode.h` headers as the `reflex2-shader-bytecodes` artifact, and verifies byte-for-byte parity against the headers committed in `include/reflex2/`. If you edit a shader on Linux without `fxc`, open a draft PR, download the `reflex2-shader-bytecodes` artifact from the Windows CI run (`gh run download <run-id> -n reflex2-shader-bytecodes`), copy the changed header(s) into `include/reflex2/`, and push again to pass verification.
