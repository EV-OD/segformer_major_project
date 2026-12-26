#!/usr/bin/env python3
"""Reference models and weight packing of engine 1: MATMUL (rtl/seg_accel_mm.v)
and DWCONV 3 x 3 (rtl/seg_accel_dw.v, phase 4.3: dw_ref, pack_dw_weights).

    y[t][n] = sat8( (((sum_k x[t][k] * W[n][k] + bias[n]) * M[n] + round) >> S) + zp )
    round = 1 << (S - 1) (0 if S = 0), >> = arithmetic shift, x / W / y INT8,
    bias INT32, M INT16 per output channel, S 0..31 and zp INT8 per layer.

Weights in DDR (WEIGHT_BASE + w_off), one chunk after the other; chunk c holds
output channels [c*tile_c, (c+1)*tile_c), each 32-channel block nb (phase 7.1) as
    6 parameter words (bias[32] INT32 in words 0-3, M[32] INT16 in words 4-5)
    then for kb in 0..C_in/32-1, j in 0..31: 32 bytes W[32nb+j][32kb:32kb+32]
(256-bit words, byte i = bits 8i+7:8i). Chunk bytes = tile_c * (C_in + 6).

    python3 scripts/mm_ref.py --vectors sim/mm_vectors    test vectors for sim/tb_matmul.v
"""
import argparse
from pathlib import Path

import numpy as np


def matmul_ref(x, w, bias, m, s, zp):
    """x [T, C_in] int8, w [C_out, C_in] int8, bias [C_out] int32, m [C_out] int16 -> [T, C_out] int8."""
    acc = x.astype(np.int64) @ w.astype(np.int64).T + bias.astype(np.int64)
    p = acc * m.astype(np.int64)
    if s:
        p = (p + (1 << (s - 1))) >> s
    return np.clip(p + zp, -128, 127).astype(np.int8)


def pack_weights(w, bias, m, tile_c):
    """Blocked weight layout (see the module docstring) as bytes."""
    c_out, c_in = w.shape
    assert c_in % 32 == 0 and c_out % tile_c == 0 and tile_c % 32 == 0
    out = bytearray()
    for n0 in range(0, c_out, 32):
        out += bias[n0:n0 + 32].astype("<i4").tobytes()
        out += m[n0:n0 + 32].astype("<i2").tobytes()
        for k0 in range(0, c_in, 32):
            out += w[n0:n0 + 32, k0:k0 + 32].astype(np.int8).tobytes()
    assert len(out) == c_out * (c_in + 6)
    return bytes(out)


def dw_ref(x, w, bias, m, s, zp):
    """Depthwise 3 x 3, padding 1: x [H, W, C] int8, w [C, 3, 3] int8, bias [C] int32,
    m [C] int16 -> [H, W, C] int8 with the same requant as matmul_ref."""
    h, wd, c = x.shape
    xp = np.zeros((h + 2, wd + 2, c), np.int64)
    xp[1:-1, 1:-1] = x
    acc = np.zeros((h, wd, c), np.int64)
    for dy in range(3):
        for dx in range(3):
            acc += xp[dy:dy + h, dx:dx + wd] * w[:, dy, dx].astype(np.int64)
    p = (acc + bias.astype(np.int64)) * m.astype(np.int64)
    if s:
        p = (p + (1 << (s - 1))) >> s
    return np.clip(p + zp, -128, 127).astype(np.int8)


def pack_dw_weights(w, bias, m):
    """Per 16-channel block: 9 tap words (byte i = w[16cb+i][dy][dx], tap dy*3+dx),
    4 bias words (INT32), 2 M words (INT16): 15 * C bytes."""
    c = w.shape[0]
    assert c % 16 == 0
    out = bytearray()
    for c0 in range(0, c, 16):
        for t in range(9):
            out += w[c0:c0 + 16, t // 3, t % 3].astype(np.int8).tobytes()
        out += bias[c0:c0 + 16].astype("<i4").tobytes()
        out += m[c0:c0 + 16].astype("<i2").tobytes()
    assert len(out) == 15 * c
    return bytes(out)


def chunk_for(c_in, c_out, page=65536):
    """Largest tile_c (multiple of 32, divides C_out) whose chunk fits one page."""
    best = 0
    for tc in range(32, c_out + 1, 32):
        if c_out % tc == 0 and tc * (c_in + 6) <= page:
            best = tc
    assert best, f"C_in {c_in}: not even 32 output channels fit a page"
    return best


def words(b):
    """bytes -> lines of 128-bit hex words (byte 0 = least significant)."""
    assert len(b) % 16 == 0
    return [b[i:i + 16][::-1].hex() for i in range(0, len(b), 16)]


# test cases of sim/tb_matmul.v: name, T_total (H*W), C_in, C_out, tile_c, zp
# (S is chosen so the outputs spread over about +-40, few saturate)
CASES = [
    ("a", 128, 64, 64, 64, 3),          # one tile, one chunk
    ("b", 256, 128, 96, 32, -7),        # 4 tiles of 64 tokens, 3 chunks, strided stores
    ("c", 128, 256, 256, 64, 0),        # 32 KB input tile, 4 chunks of 16.8 KB
    ("d", 256, 32, 128, 128, -20),      # FC1-like 32 -> 128, then GELU on engine 0
    ("e", 4096, 32, 128, 128, 0),       # stage-1 Mix-FFN FC1 on 64 x 64 tokens, 32 KB output tiles, + GELU
]


# DWCONV cases of sim/tb_dwconv.v: name, H, W, C, tile_h, tile_w, zp
DW_CASES = [
    ("p", 8, 8, 16, 4, 4, 5),           # 4 tiles, every tile touches 2 image edges
    ("q", 16, 32, 128, 8, 16, -3),      # stage-1 like: C = 128, tiles 8 x 16 (frame 23 KB)
    ("r", 12, 12, 32, 4, 3, 0),         # 3 x 4 tiles: middle tiles with halo on all sides
    ("s", 16, 16, 1024, 2, 2, 7),       # stage-4 like: C = 1024, frame 16 KB, 64 tiles
    ("t", 4, 4, 64, 1, 1, 3),           # smallest frame (3 x 3): the parameter swap waits for the read
]


def pick_shift(x, w, bias, m, target=40.0):
    """S such that the requantised outputs have a spread of about +-target."""
    p = (x.astype(np.int64) @ w.astype(np.int64).T + bias) * m.astype(np.int64)
    return int(np.clip(np.round(np.log2(max(p.std(), 1.0) / target)), 0, 31))


def make_case(rng, t, c_in, c_out, tile_c, zp):
    x = rng.integers(-128, 128, (t, c_in), dtype=np.int64).astype(np.int8)
    w = rng.integers(-128, 128, (c_out, c_in), dtype=np.int64).astype(np.int8)
    bias = rng.integers(-40000, 40000, c_out).astype(np.int32)
    m = rng.integers(-3000, 3000, c_out).astype(np.int16)
    s = pick_shift(x, w, bias, m)
    y = matmul_ref(x, w, bias, m, s, zp)
    return x, w, bias, m, s, y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vectors", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    a.vectors.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    params = []
    for name, t, c_in, c_out, tile_c, zp in CASES:
        x, w, bias, m, s, y = make_case(rng, t, c_in, c_out, tile_c, zp)
        params.append(f"{name} {t} {c_in} {c_out} {tile_c} {s} {zp & 0xFF}")
        (a.vectors / f"{name}_x.mem").write_text("\n".join(words(x.tobytes())) + "\n")
        (a.vectors / f"{name}_w.mem").write_text("\n".join(words(pack_weights(w, bias, m, tile_c))) + "\n")
        (a.vectors / f"{name}_y.mem").write_text("\n".join(words(y.tobytes())) + "\n")
        print(f"case {name}: {t} tokens, {c_in} -> {c_out}, chunks of {tile_c}, S {s} zp {zp}, "
              f"{t * c_in * c_out} MACs, |y| mean {np.abs(y.astype(int)).mean():.1f}, "
              f"saturated {np.mean((y == 127) | (y == -128)) * 100:.1f} %")
    (a.vectors / "params.txt").write_text("\n".join(params) + "\n")

    # DWCONV cases (sim/tb_dwconv.v): name, H, W, C, tile_h, tile_w, zp
    dparams = []
    for name, h, w_, c, th, tw, zp in DW_CASES:
        x = rng.integers(-128, 128, (h, w_, c), dtype=np.int64).astype(np.int8)
        w = rng.integers(-128, 128, (c, 3, 3), dtype=np.int64).astype(np.int8)
        bias = rng.integers(-20000, 20000, c).astype(np.int32)
        m = rng.integers(-3000, 3000, c).astype(np.int16)
        acc_std = np.sqrt(9) * 5461 * 1732
        s = int(np.round(np.log2(acc_std / 40)))
        y = dw_ref(x, w, bias, m, s, zp)
        dparams.append(f"{name} {h} {w_} {c} {th} {tw} {s} {zp & 0xFF}")
        (a.vectors / f"{name}_x.mem").write_text("\n".join(words(x.tobytes())) + "\n")
        (a.vectors / f"{name}_w.mem").write_text("\n".join(words(pack_dw_weights(w, bias, m))) + "\n")
        (a.vectors / f"{name}_y.mem").write_text("\n".join(words(y.tobytes())) + "\n")
        print(f"dw case {name}: {h} x {w_} x {c}, tiles {th} x {tw}, S {s} zp {zp}, "
              f"saturated {np.mean((y == 127) | (y == -128)) * 100:.1f} %")
    (a.vectors / "dw_params.txt").write_text("\n".join(dparams) + "\n")


if __name__ == "__main__":
    main()
