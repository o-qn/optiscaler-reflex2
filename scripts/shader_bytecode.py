#!/usr/bin/env python3
"""Compile, wrap, and verify SM5.0 HLSL compute shader bytecode headers."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import re
import struct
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
    ("depth_prep_cs", "kDepthPrepCsBytecode"),
    ("character_mask_qres_cs", "kCharacterMaskQresCsBytecode"),
    ("temporal_border_cs", "kTemporalBorderCsBytecode"),
    ("depth_reproject_cs", "kDepthReprojectCsBytecode"),
    ("hud_matte_linear_cs", "kHudMatteLinearCsBytecode"),
    ("mv_camera_probe_16x12_cs", "kMvCameraProbe16x12CsBytecode"),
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


_MD5_SHIFTS = (
    7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22,
    5, 9, 14, 20, 5, 9, 14, 20, 5, 9, 14, 20, 5, 9, 14, 20,
    4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23,
    6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21,
)
_MD5_K = tuple(int(abs(math.sin(i + 1)) * (1 << 32)) & 0xFFFFFFFF for i in range(64))


def _md5_compress(state: tuple[int, int, int, int], block: bytes) -> tuple[int, int, int, int]:
    a, b, c, d = state
    words = struct.unpack("<16I", block)
    for i in range(64):
        if i < 16:
            f = (b & c) | (~b & d)
            g = i
        elif i < 32:
            f = (d & b) | (~d & c)
            g = (5 * i + 1) % 16
        elif i < 48:
            f = b ^ c ^ d
            g = (3 * i + 5) % 16
        else:
            f = c ^ (b | ~d)
            g = (7 * i) % 16
        f = (f + a + _MD5_K[i] + words[g]) & 0xFFFFFFFF
        a, d, c = d, c, b
        rot = _MD5_SHIFTS[i]
        b = (b + (((f << rot) | (f >> (32 - rot))) & 0xFFFFFFFF)) & 0xFFFFFFFF
    return (
        (state[0] + a) & 0xFFFFFFFF,
        (state[1] + b) & 0xFFFFFFFF,
        (state[2] + c) & 0xFFFFFFFF,
        (state[3] + d) & 0xFFFFFFFF,
    )


def compute_dxbc_checksum(data: bytes) -> bytes:
    """Compute the standard DXBC container MD5 checksum covering bytes [20:]."""
    payload = data[20:]
    n = len(payload)
    state = (0x67452301, 0xEFCDAB89, 0x98BADCFE, 0x10325476)
    full = (n // 64) * 64
    for off in range(0, full, 64):
        state = _md5_compress(state, payload[off : off + 64])
    rem = payload[full:]
    rem_len = len(rem)
    bit_len = (n * 8) & 0xFFFFFFFF
    word_len_tag = ((n << 1) | 1) & 0xFFFFFFFF
    if rem_len >= 56:
        blk1 = rem + b"\x80" + b"\x00" * (63 - rem_len)
        state = _md5_compress(state, blk1)
        blk2 = struct.pack("<I", bit_len) + b"\x00" * 56 + struct.pack("<I", word_len_tag)
        state = _md5_compress(state, blk2)
    else:
        blk = bytearray(64)
        blk[0:4] = struct.pack("<I", bit_len)
        blk[4 : 4 + rem_len] = rem
        blk[4 + rem_len] = 0x80
        blk[60:64] = struct.pack("<I", word_len_tag)
        state = _md5_compress(state, bytes(blk))
    return struct.pack("<4I", *state)


def validate_dxbc_container(data: bytes) -> str | None:
    """Validate DXBC header magic, container size, and embedded MD5 checksum."""
    if len(data) < 32 or data[:4] != b"DXBC":
        return f"invalid DXBC magic or truncated container ({len(data)} bytes)"
    total_size = struct.unpack_from("<I", data, 24)[0]
    if total_size != len(data):
        return f"DXBC size mismatch (header={total_size}, actual={len(data)})"
    expected = data[4:20]
    actual = compute_dxbc_checksum(data)
    if actual != expected:
        return f"DXBC MD5 checksum mismatch (header={expected.hex()}, computed={actual.hex()})"
    return None


def validate_canonical_header(header_path: Path, var_name: str) -> str | None:
    """Verify the committed header uses canonical inline constexpr uint8_t without legacy const BYTE."""
    raw = header_path.read_text(encoding="utf-8")
    if re.search(r"\bconst\s+BYTE\b", raw):
        return "uses legacy 'const BYTE' declaration instead of 'inline constexpr uint8_t'"
    if not re.search(rf"\binline\s+constexpr\s+uint8_t\s+{re.escape(var_name)}\s*\[\s*\]\s*=", raw):
        return f"missing canonical 'inline constexpr uint8_t {var_name}[] =' declaration"
    return None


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
            fmt_err = validate_canonical_header(header_path, var_name)
            if fmt_err:
                print(f"NON-CANONICAL HEADER {header_path}: {fmt_err}", file=sys.stderr)
                failed = True
                continue
            data = parse_header_bytes(header_path, var_name)
            dxbc_err = validate_dxbc_container(data)
            if dxbc_err:
                print(f"INVALID DXBC {header_path}: {dxbc_err}", file=sys.stderr)
                failed = True
                continue
            wrapped_path = tmp / f"{stem}_bytecode.h"
            wrapped_path.write_text(format_header(data, f"shaders/{stem}.hlsl", var_name), encoding="utf-8")
            roundtrip = parse_header_bytes(wrapped_path, var_name)
            if roundtrip != data:
                print(f"ROUNDTRIP MISMATCH: {header_path}", file=sys.stderr)
                failed = True
                continue
            print(f"OK {stem} ({len(data)} bytes, canonical header + DXBC MD5 verified)")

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
