#!/usr/bin/env python3
"""Reference model and weight packing of the MATMUL engine (rtl/seg_accel_mm.v).

    y[t][n] = sat8( (((sum_k x[t][k] * W[n][k] + bias[n]) * M[n] + round) >> S) + zp )
    round = 1 << (S - 1) (0 if S = 0), >> = arithmetic shift, x / W / y INT8,
    bias INT32, M INT16 per output channel, S 0..31 and zp INT8 per layer.

Weights in DDR (WEIGHT_BASE + w_off), one chunk after the other; chunk c holds
output channels [c*tile_c, (c+1)*tile_c), each 16-channel block nb as
    6 parameter words (bias[16] INT32 in words 0-3, M[16] INT16 in words 4-5)
    then for kb in 0..C_in/16-1, j in 0..15: 16 bytes W[16nb+j][16kb:16kb+16]
(128-bit words, byte i = bits 8i+7:8i). Chunk bytes = tile_c * (C_in + 6).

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
    assert c_in % 16 == 0 and c_out % tile_c == 0 and tile_c % 16 == 0
    out = bytearray()
    for n0 in range(0, c_out, 16):
        out += bias[n0:n0 + 16].astype("<i4").tobytes()
        out += m[n0:n0 + 16].astype("<i2").tobytes()
        for k0 in range(0, c_in, 16):
            out += w[n0:n0 + 16, k0:k0 + 16].astype(np.int8).tobytes()
    assert len(out) == c_out * (c_in + 6)
    return bytes(out)


def chunk_for(c_in, c_out, page=32768):
    """Largest tile_c (multiple of 16, divides C_out) whose chunk fits one page."""
    best = 0
    for tc in range(16, c_out + 1, 16):
        if c_out % tc == 0 and tc * (c_in + 6) <= page:
            best = tc
    assert best, f"C_in {c_in}: not even 16 output channels fit a page"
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


if __name__ == "__main__":
    main()
