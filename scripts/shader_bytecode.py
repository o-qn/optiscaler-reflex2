#!/usr/bin/env python3
"""Compile, wrap, and verify SM5.0 HLSL compute shader bytecode headers."""

from __future__ import annotations

import argparse
from pathlib import Path
import re
import subprocess
import sys
import tempfile

SHADERS: tuple[tuple[str, str], ...] = (
    ("hud_diff_cs", "kHudDiffCsBytecode"),
    ("gun_mask_cs", "kGunMaskCsBytecode"),
    ("fg_apart_cs", "kFgApartCsBytecode"),
    ("fg_unhud_cs", "kFgUnhudCsBytecode"),
    ("edge_blur_cs", "kEdgeBlurCsBytecode"),
    ("temporal_hud_update_cs", "kTemporalHudUpdateCsBytecode"),
    ("temporal_hud_mask_cs", "kTemporalHudMaskCsBytecode"),
    ("mv_camera_probe_cs", "kMvCameraProbeCsBytecode"),
    ("depth_extract_cs", "kDepthExtractCsBytecode"),
    ("mirror_pad_rgba_cs", "kMirrorPadRgbaCsBytecode"),
    ("mirror_pad_r_cs", "kMirrorPadRCsBytecode"),
    ("character_mask_cs", "kCharacterMaskCsBytecode"),
)


def strip_if0_and_comments(text: str) -> str:
    """Remove #if 0 ... #endif blocks (with nesting) and C/C++ comments."""
    lines: list[str] = []
    depth = 0
    for line in text.splitlines():
        stripped = line.lstrip()
        if depth == 0 and re.match(r"#\s*if\s+0\b", stripped):
            depth = 1
            continue
        if depth > 0:
            if re.match(r"#\s*if(def|ndef)?\b", stripped):
                depth += 1
            elif re.match(r"#\s*endif\b", stripped):
                depth -= 1
            continue
        lines.append(line)

    cleaned = "\n".join(lines)
    cleaned = re.sub(r"/\*.*?\*/", "", cleaned, flags=re.S)
    cleaned = re.sub(r"//.*", "", cleaned)
    return cleaned


def parse_header_bytes(header_path: Path, var_name: str) -> bytes:
    """Extract raw bytecode array values from a committed C++ header."""
    raw = header_path.read_text(encoding="utf-8")
    cleaned = strip_if0_and_comments(raw)
    pattern = re.compile(rf"\b{re.escape(var_name)}\s*\[\s*\]\s*=\s*\{{(.*?)\}}\s*;", re.S)
    match = pattern.search(cleaned)
    if not match:
        raise ValueError(f"Could not find array '{var_name}[] = {{ ... }};' in {header_path}")

    body = match.group(1)
    tokens = [tok.strip() for tok in body.split(",") if tok.strip()]
    values = [int(tok, 0) for tok in tokens]
    for v in values:
        if not (0 <= v <= 255):
            raise ValueError(f"Byte value out of range ({v}) in {header_path}")
    return bytes(values)


def format_header(data: bytes, shader_rel: str, var_name: str) -> str:
    """Format compiled CSO bytes into the repository's canonical C++ header layout."""
    lines = [
        "#pragma once",
        f"// Auto-generated SM5.0 bytecode for {shader_rel} (compiled via fxc).",
        "// clang-format off",
        "",
        "#include <cstdint>",
        "",
        "namespace reflex2",
        "{",
        "",
        f"inline constexpr uint8_t {var_name}[] = {{",
    ]
    for offset in range(0, len(data), 12):
        chunk = ", ".join(f"0x{b:02x}" for b in data[offset : offset + 12])
        lines.append(f"    {chunk},")
    lines.extend(
        [
            "};",
            "",
            "} // namespace reflex2",
            "// clang-format on",
            "",
        ]
    )
    return "\n".join(lines)


def cmd_wrap(args: argparse.Namespace) -> int:
    data = Path(args.cso).read_bytes()
    if data[:4] != b"DXBC":
        print(f"ERROR: {args.cso} does not start with DXBC magic", file=sys.stderr)
        return 1
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(format_header(data, args.shader, args.var), encoding="utf-8", newline="\n")
    print(f"WROTE {out_path} ({len(data)} bytes)")
    return 0


def cmd_compile(args: argparse.Namespace) -> int:
    shaders_dir = Path(args.shaders_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    wrap_dir = Path(args.wrap_dir) if args.wrap_dir else None
    if wrap_dir:
        wrap_dir.mkdir(parents=True, exist_ok=True)

    for stem, var_name in SHADERS:
        hlsl = shaders_dir / f"{stem}.hlsl"
        cso = out_dir / f"{stem}.cso"
        if not hlsl.is_file():
            print(f"MISSING shader source: {hlsl}", file=sys.stderr)
            return 1
        cmd = [args.fxc, "/nologo", "/T", "cs_5_0", "/E", "main", "/Fo", str(cso), str(hlsl)]
        proc = subprocess.run(cmd, check=False)
        if proc.returncode != 0:
            print(f"FAILED compiling {hlsl} (exit {proc.returncode})", file=sys.stderr)
            return proc.returncode
        if wrap_dir:
            data = cso.read_bytes()
            header_out = wrap_dir / f"{stem}_bytecode.h"
            shader_rel = f"shaders/{stem}.hlsl"
            header_out.write_text(format_header(data, shader_rel, var_name), encoding="utf-8", newline="\n")
        print(f"COMPILED {stem}.hlsl -> {cso} ({cso.stat().st_size} bytes)")
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    cso_dir = Path(args.cso_dir)
    header_dir = Path(args.header_dir)
    failed = False

    for stem, var_name in SHADERS:
        cso_path = cso_dir / f"{stem}.cso"
        header_path = header_dir / f"{stem}_bytecode.h"
        if not cso_path.is_file():
            print(f"MISSING CSO: {cso_path}", file=sys.stderr)
            failed = True
            continue
        if not header_path.is_file():
            print(f"MISSING HEADER: {header_path}", file=sys.stderr)
            failed = True
            continue

        compiled = cso_path.read_bytes()
        committed = parse_header_bytes(header_path, var_name)
        if compiled != committed:
            print(
                f"MISMATCH {stem}: compiled {len(compiled)} bytes vs header {len(committed)} bytes",
                file=sys.stderr,
            )
            failed = True
        else:
            print(f"OK {stem} ({len(compiled)} bytes)")

    return 1 if failed else 0


def cmd_self_check(args: argparse.Namespace) -> int:
    header_dir = Path(args.header_dir)
    failed = False

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        for stem, var_name in SHADERS:
            header_path = header_dir / f"{stem}_bytecode.h"
            if not header_path.is_file():
                print(f"MISSING HEADER: {header_path}", file=sys.stderr)
                failed = True
                continue
            data = parse_header_bytes(header_path, var_name)
            if len(data) < 4 or data[:4] != b"DXBC":
                print(f"INVALID DXBC: {header_path} ({len(data)} bytes)", file=sys.stderr)
                failed = True
                continue
            wrapped_path = tmp / f"{stem}_bytecode.h"
            wrapped_path.write_text(format_header(data, f"shaders/{stem}.hlsl", var_name), encoding="utf-8")
            roundtrip = parse_header_bytes(wrapped_path, var_name)
            if roundtrip != data:
                print(f"ROUNDTRIP MISMATCH: {header_path}", file=sys.stderr)
                failed = True
                continue
            print(f"OK {stem} ({len(data)} bytes, DXBC roundtrip verified)")

    return 1 if failed else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_wrap = sub.add_parser("wrap", help="Wrap a single .cso file into a C++ bytecode header")
    p_wrap.add_argument("--cso", required=True)
    p_wrap.add_argument("--shader", required=True)
    p_wrap.add_argument("--var", required=True)
    p_wrap.add_argument("--out", required=True)
    p_wrap.set_defaults(func=cmd_wrap)

    p_compile = sub.add_parser("compile", help="Compile all SM5.0 HLSL shaders with fxc")
    p_compile.add_argument("--fxc", default="fxc")
    p_compile.add_argument("--shaders-dir", default="shaders")
    p_compile.add_argument("--out-dir", required=True)
    p_compile.add_argument("--wrap-dir", default="")
    p_compile.set_defaults(func=cmd_compile)

    p_verify = sub.add_parser("verify", help="Verify committed bytecode headers match compiled .cso files")
    p_verify.add_argument("--cso-dir", required=True)
    p_verify.add_argument("--header-dir", default="include/reflex2")
    p_verify.set_defaults(func=cmd_verify)

    p_self = sub.add_parser("self-check", help="Validate committed bytecode headers parse as DXBC and round-trip")
    p_self.add_argument("--header-dir", default="include/reflex2")
    p_self.set_defaults(func=cmd_self_check)

    args = parser.parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
