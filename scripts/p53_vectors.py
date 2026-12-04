#!/usr/bin/env python3
"""Phase 5.3 test cases: ATTN (op 0x21) in engine 1's matmul unit, expected outputs
from scripts/int_ops.py attention_ref (bit-exact).

    .venv/bin/python scripts/p53_vectors.py --sim     sim/p53_vectors/ (read by sim/tb_p52.v)
    .venv/bin/python scripts/p53_vectors.py --board   data/p53/blob.bin (simple_test group 27)

Cases (letter: what):
  a  random, 64 queries (one tile), C = 32 (1 head), 64 keys
  b  random, 128 queries (2 tiles of 64), C = 64 (2 heads), 256 keys
  c  random, 64 queries (4 tiles of 16), C = 96 (3 heads), 16 keys (one key block)
  d  random, 256 queries (one tile), C = 32, 64 keys (T * M / 16 = 1024, the buffer limit)
  e  random extremes: saturated scores, one dominant key per row (sum = 127) and flat
     rows (sum = M * 127), 64 queries, C = 64, 128 keys
  r  real: SegFormer-B0 stage 4 block 0 (256 queries, 8 heads, 256 keys), tiles of 64
  s  real: stage 1 block 0 (1 head, 256 keys from the SR path), first 512 queries (sim) /
     all 16384 (board), tiles of 64
Layout at FRAME: Q (N x C) at 0, K (M x C) at the next 4 KB boundary, V right after K;
parameters (272 bytes per head) at WEIGHT_BASE; ctx (N x C) at OUT.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gen_desc_rom as gd  # noqa: E402
import int_ops as io  # noqa: E402
import p52_vectors as p52  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
MAGIC = 0x33355053          # "SP53"


def attn_case(name, q, k, v, heads, T):
    """heads: per head (M_sc, S_sc, Kc, Rk, table)."""
    N, C = q.shape
    M = k.shape[0]
    ctx = np.concatenate([io.attention_ref(q[:, 32 * h:32 * h + 32], k[:, 32 * h:32 * h + 32],
                                           v[:, 32 * h:32 * h + 32], *hp[:2], hp[4], *hp[2:4])
                          for h, hp in enumerate(heads)], 1)
    kv_off = (N * C + 4095) & ~4095
    x = bytearray(kv_off + 2 * M * C)
    x[:N * C] = q.tobytes()
    x[kv_off:kv_off + M * C] = k.tobytes()
    x[kv_off + M * C:] = v.tobytes()
    w = b"".join(io.pack_attn_params(*hp[:4], hp[4]) for hp in heads)
    d = [gd.attn_layer(N, T, C, M, 0, 8, 12, flags=gd.F_LAST, kv_off=kv_off)]
    return dict(name=name, x=bytes(x), w=w, y=ctx.tobytes(), d=d)


def rand_heads(rng, n):
    return [(int(rng.integers(128, 256)), int(rng.integers(14, 18)), int(rng.integers(8192, 32768)), 14,
             io.exp_table(float(rng.uniform(0.03, 0.3)))) for _ in range(n)]


def cases(real_rows):
    rng = np.random.default_rng(53)
    r8 = lambda *s: rng.integers(-128, 128, s).astype(np.int8)  # noqa: E731
    out = [attn_case("a", r8(64, 32), r8(64, 32), r8(64, 32), rand_heads(rng, 1), 64),
           attn_case("b", r8(128, 64), r8(256, 64), r8(256, 64), rand_heads(rng, 2), 64),
           attn_case("c", r8(64, 96), r8(16, 96), r8(16, 96), rand_heads(rng, 3), 16),
           attn_case("d", r8(256, 32), r8(64, 32), r8(64, 32), rand_heads(rng, 1), 256)]
    # e: extremes
    q = np.full((64, 64), 127, np.int8)
    q[32:] = 0                                           # rows 32..63: all scores 0 -> flat rows
    k = r8(128, 64)
    k[5] = 127                                           # key 5 dominates rows 0..31 (saturated scores)
    hp = [(255, 10, 32767, 14, io.exp_table(0.3)), (200, 12, 12000, 13, io.exp_table(0.05))]
    out.append(attn_case("e", q, k, r8(128, 64), hp, 64))

    tr = real_trace()
    for nm, letter in (("s3.b0.attn", "r"), ("s0.b0.attn", "s")):
        t = tr[nm]
        n = t["q"].shape[0] if letter == "r" else real_rows
        heads = [(*h["params"], h["table"]) for h in t["heads"]]
        c = attn_case(letter, t["q"][:n], t["k"], t["v"], heads, 64)
        if n == t["q"].shape[0]:
            assert c["y"] == t["ctx"].tobytes()          # same as the whole-model reference
        out.append(c)
    return out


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
    net.trace = dict.fromkeys(["s3.b0.attn", "s0.b0.attn"])
    net.run(si.test_image(seed=100))
    return net.trace


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", action="store_true")
    ap.add_argument("--board", action="store_true")
    a = ap.parse_args()
    if a.sim:
        p52.write_sim(cases(512), ROOT / "sim/p53_vectors")
    if a.board:
        p52.write_blob(cases(16384), ROOT / "data/p53/blob.bin", MAGIC)


if __name__ == "__main__":
    main()
