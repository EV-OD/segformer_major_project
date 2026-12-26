#!/usr/bin/env python3
"""Phase 5.4 test cases: CONV (type 0x22, MATMUL on an im2col gather) and UPSAMPLE
(op 0x18, engine 0), expected outputs from scripts/mm_ref.py / int_ops.py (bit-exact).

    .venv/bin/python scripts/p54_vectors.py --sim     sim/p54_vectors/ (read by sim/tb_p52.v)
    .venv/bin/python scripts/p54_vectors.py --board   data/p54/blob.bin (simple_test group 28)

Cases (letter: what):
  a  CONV 3x3 s2 p1, 8 x 8 x 32 -> 4 x 4 x 32, one tile row per tile
  b  CONV 3x3 s2 p1, 16 x 16 x 32 -> 8 x 8 x 64, tiles of 2 rows, chunks of 32
  c  CONV 4x4 s4 (SR-like), 16 x 16 x 64 -> 4 x 4 x 32, K = 1024, tiles of 2 rows
  d  CONV 8x8 s8 (SR), 32 x 32 x 32 -> 4 x 4 x 64, K = 2048: two ping-pong weight chunks of two pages
  e  real stage-2 patch embedding (3x3 s2 p1, 128 x 128 x 32 -> 64 x 64 x 64; sim: 2 output rows)
  f  real stage-1 SR conv (8x8 s8, 128 x 128 x 32 -> 16 x 16 x 32, K = 2048; sim: 2 output rows)
  g  real stage-4 patch embedding (3x3 s2 p1, 32 x 32 x 160 -> 16 x 16 x 256, K = 1440, 8 chunks;
     sim: the first 64 output channels, 2 chunks)
  h  real stage-3 SR conv (2x2 s2, 32 x 32 x 160 -> 16 x 16 x 160, K = 640)
  u  UPSAMPLE x2, 8 x 8 x 32, tiles of 4 rows x 16 channels
  v  UPSAMPLE x4, 4 x 6 x 16 (non-square)
  w  UPSAMPLE x8, 4 x 4 x 48, tiles of 8 rows x 16 channels
  x  real decoder map dec.f3 (16 x 16, x8; sim: 16 of its 256 channels)
  y  real decoder map dec.f1 (64 x 64, x2; board only, all channels)
  i  UPADD (phase 6.2), 8 x 8 x 32 -> 16 x 16 x 32, tiles of 2 rows, no ReLU, saturating
  j  UPADD, 5 x 7 x 16 -> 10 x 14 x 16, one tile, ReLU
  k  UPADD, 8 x 8 x 256 -> 16 x 16 x 256, tiles of 4 rows, ReLU
  l  MATMUL (engine 1) kept on chip -> UPADD's second input: the decoder's chained pair
CONV layout: input at FRAME, packed weights at WEIGHT_BASE, output at OUT.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gen_desc_rom as gd  # noqa: E402
import int_ops as io  # noqa: E402
import mm_ref  # noqa: E402
import p52_vectors as p52  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
MAGIC = 0x34355053          # "SP54"


def conv_case(name, x, w, bias, m, S, k, s, pad, tile_h, tile_c):
    H, W, C = x.shape
    cols, Ho, Wo = io.im2col(x, k, s, pad)
    y = mm_ref.matmul_ref(cols, w, bias, m, S, 0)
    C_out = w.shape[0]
    wp = mm_ref.pack_weights(w, bias, m, tile_c)
    d = [gd.conv_layer(Ho, Wo, C, k, s, pad, C_out, tile_h, tile_c, 0, 4, 12, S, flags=gd.F_LAST)]
    return dict(name=name, x=x.tobytes(), w=wp, y=y.tobytes(), d=d)


def up_case(name, x, f, tile_h, tile_c):
    H, W, C = x.shape
    y = io.upsample_ref(x, f)
    d = [gd.up_layer(H, W, C, f, tile_h, tile_c, 0, 4, flags=gd.F_LAST)]
    return dict(name=name, x=x.tobytes(), w=b"", y=y.tobytes(), d=d)


def upadd_case(name, a, b, tile_h, ma, mb, S, relu):
    """a at FRAME, b behind it (4 KB aligned)."""
    H, W, C = a.shape
    y = io.upadd_ref(a, b, ma, mb, S, relu)
    off = (a.size + 4095) // 4096 * 4096
    d = [gd.upadd_layer(H, W, C, tile_h, 0, 12, 4, ma, mb, S, relu, flags=gd.F_LAST, in2_off=off)]
    return dict(name=name, x=a.tobytes() + bytes(off - a.size) + b.tobytes(), w=b"", y=y.tobytes(), d=d)


def upadd_chain_case(name, rng):
    """b = MATMUL(x) on engine 1, 16 x 16 x 32 -> 64, tiles of 2 rows, never stored."""
    a = rng.integers(-128, 128, (8, 8, 64)).astype(np.int8)
    x = rng.integers(-128, 128, (256, 32)).astype(np.int8)
    w = rng.integers(-128, 128, (64, 32)).astype(np.int8)
    bias, m = rng.integers(-50000, 50000, 64), rng.integers(8000, 32768, 64)
    b = mm_ref.matmul_ref(x, w, bias, m, 24, 0).reshape(16, 16, 64)
    y = io.upadd_ref(a, b, 77, 45, 6, True)
    d = [gd.mm_layer(16, 16, 32, 64, 2, 64, 0, 4, 12, 24, 0, flags=gd.F_KEEP_ON_CHIP | gd.F_CONCURRENT, in_off=4096),
         gd.upadd_layer(8, 8, 64, 2, 6, 4, 8, 77, 45, 6, True, flags=gd.F_IN_FROM_PAGE | gd.F_LAST)]
    return dict(name=name, x=a.tobytes() + x.tobytes(), w=mm_ref.pack_weights(w, bias, m, 64), y=y.tobytes(), d=d)


def rand_conv(rng, name, H, W, C, k, s, pad, C_out, tile_h, tile_c):
    x = rng.integers(-128, 128, (H, W, C)).astype(np.int8)
    w = rng.integers(-128, 128, (C_out, k * k * C)).astype(np.int8)
    bias = rng.integers(-50000, 50000, C_out)
    m = rng.integers(8000, 32768, C_out)
    S = 22 + int(np.log2(k * k * C) / 2)
    return conv_case(name, x, w, bias, m, S, k, s, pad, tile_h, tile_c)


def real_trace():
    import torch
    from transformers import SegformerForSemanticSegmentation
    import seg_int8 as si
    m = SegformerForSemanticSegmentation.from_pretrained(si.MODEL).eval()
    fold = si.fold_decoder(m)
    cal = si.Calib(99.99)
    with torch.no_grad():
        for seed in range(6):
            si.fwd_float(m, si.test_image(seed=seed), cal, fold)
    net = si.Int8Model(m, fold, cal.scales("max"), {"softmax": "B", "add_bits": 8, "gelu_zp": True})
    net.trace = dict.fromkeys(["s0.out", "s1.pe", "s0.b0.ln1", "s0.b0.sr", "s2.out", "s3.pe",
                               "s2.b0.ln1", "s2.b0.sr", "dec.f3", "dec.f1"])
    net.run(si.test_image(seed=100))
    return net.trace


def cases(board):
    rng = np.random.default_rng(54)
    out = [rand_conv(rng, "a", 8, 8, 32, 3, 2, 1, 32, 1, 32),
           rand_conv(rng, "b", 16, 16, 32, 3, 2, 1, 64, 2, 32),
           rand_conv(rng, "c", 16, 16, 64, 4, 4, 0, 32, 2, 32),
           rand_conv(rng, "d", 32, 32, 32, 8, 8, 0, 64, 1, 32)]
    tr = real_trace()

    def real_conv(letter, xname, lname, side, k, s, pad, rows, tile_h, tile_c, n_out=0):
        x = tr[xname]["y"].reshape(side, side, -1)
        t = tr[lname]
        if rows:                                         # top output rows only (no bottom padding)
            x = x[:rows * s]
        n = n_out or t["w"].shape[0]                     # sim: the first n_out output channels
        c = conv_case(letter, x, t["w"][:n], t["bias"][:n], t["M"][:n], t["S"], k, s, pad, tile_h, tile_c)
        if not rows and not n_out:
            assert c["y"] == t["y"].tobytes()            # the whole-model reference
        return c
    out.append(real_conv("e", "s0.out", "s1.pe", 128, 3, 2, 1, 0 if board else 2, 1, 64))
    out.append(real_conv("f", "s0.b0.ln1", "s0.b0.sr", 128, 8, 8, 0, 0 if board else 2, 1, 32))
    out.append(real_conv("g", "s2.out", "s3.pe", 32, 3, 2, 1, 0, 1, 32, 0 if board else 64))
    out.append(real_conv("h", "s2.b0.ln1", "s2.b0.sr", 32, 2, 2, 0, 0, 2, 32))

    r8 = lambda *s: rng.integers(-128, 128, s).astype(np.int8)  # noqa: E731
    out += [up_case("u", r8(8, 8, 32), 2, 4, 16), up_case("v", r8(4, 6, 16), 4, 4, 16),
            up_case("w", r8(4, 4, 48), 8, 8, 16)]
    out += [upadd_case("i", r8(8, 8, 32), r8(16, 16, 32), 2, 127, -128, 6, False),
            upadd_case("j", r8(5, 7, 16), r8(10, 14, 16), 10, 90, 61, 7, True),
            upadd_case("k", r8(8, 8, 256), r8(16, 16, 256), 4, 64, 100, 7, True),
            upadd_chain_case("l", rng)]
    f3 = tr["dec.f3"]["y"].reshape(16, 16, 256)
    out.append(up_case("x", f3 if board else np.ascontiguousarray(f3[:, :, :16]), 8, 8, 16 if not board else 32))
    if board:
        out.append(up_case("y", tr["dec.f1"]["y"].reshape(64, 64, 256), 2, 4, 32))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", action="store_true")
    ap.add_argument("--board", action="store_true")
    a = ap.parse_args()
    if a.sim:
        p52.write_sim(cases(False), ROOT / "sim/p54_vectors")
    if a.board:
        p52.write_blob(cases(True), ROOT / "data/p54/blob.bin", MAGIC)


if __name__ == "__main__":
    main()
