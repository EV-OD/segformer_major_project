#!/usr/bin/env python3
"""Phase 5.2 test cases: LAYERNORM (op 0x16) and LUT (op 0x17) on engine 0,
expected outputs from scripts/int_ops.py (bit-exact).

    .venv/bin/python scripts/p52_vectors.py --sim     sim/p52_vectors/ (8-row slices of the real layers)
    .venv/bin/python scripts/p52_vectors.py --board   data/p52/blob.bin (full 128 x 128 real layers)

Cases (letter: what):
  a  LAYERNORM C = 32, 8 x 8 tokens, one tile (constant and saturating tokens)
  b  LAYERNORM C = 160 (n = 10), 8 x 8, tiles 4 x 4 (parameters kept across tiles)
  c  LAYERNORM C = 256 (n = 16), 16 x 16, tiles 2 x 16
  d  LAYERNORM C = 16 (n = 1, one token per word), 4 x 64, tiles 4 x 16
  e  LAYERNORM real: SegFormer-B0 stage 1 block 0 ln1 (scripts/seg_int8.py), tiles 2 x 128
  l  LUT random table, 16 x 16 x 64, tiles 4 x 16
  m  LUT real: stage 1 block 0 GELU table on the real DWCONV output, tiles 1 x 128
  k  real ln2 (engine 0, KEEP_ON_CHIP) pipelined into FC1 32 -> 128 (engine 1, IN_FROM_PAGE)

Each case: x (input, at FRAME), w (parameters / weights, at WEIGHT_BASE), y
(expected output, at OUT), descriptors (program 16, words 0x40..). Sim files:
<c>_x.mem, <c>_w.mem, <c>_y.mem (128-bit words), <c>_d.mem (256-bit
descriptors), list.txt "<c> words_x words_w words_y n_desc". Board blob: header
(magic "SP52", version, case count), then per case a 64-byte entry
{letter, n_desc, off_d, off_x, off_w, off_y, bytes_x, bytes_w, bytes_y}, sections 4 KB aligned.
"""
import argparse
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gen_desc_rom as gd  # noqa: E402
import int_ops as io  # noqa: E402
import mm_ref  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
MAGIC = 0x32355053          # "SP52"
W_FC1 = 4096                # w_off of FC1's weights in case k (after the ln2 parameters)


def ln_random(rng, T, C):
    mu = rng.integers(-60, 61, T)
    sd = rng.choice([0.3, 2.0, 8.0, 25.0, 60.0], T)
    x = np.clip(np.round(mu[:, None] + sd[:, None] * rng.standard_normal((T, C))), -128, 127).astype(np.int8)
    x[0] = 7                                          # constant token: v = 0
    x[1] = np.where(np.arange(C) % 2, 127, -128)      # extreme token
    bias = rng.integers(-(1 << 14), 1 << 14, C)
    bias[:2] = [(1 << 24) - 1, -(1 << 24) + 1]        # widest bias the unit takes
    m = rng.integers(12000, 32768, C) * rng.choice([-1, 1], C)
    return x, bias, m, 20, int(rng.integers(0, 1000)), int(rng.integers(-20, 21))


def ln_case(name, x, bias, m, s, eps_q, zp, H, W, th, tw):
    C = x.shape[1]
    y = io.layernorm_ref(x, bias, m, s, eps_q, zp)
    d = [gd.ln_layer(H, W, C, th, tw, 0, 4, s, zp, flags=gd.F_LAST)]
    return dict(name=name, x=x.tobytes(), w=io.pack_ln_params(bias, m, eps_q), y=y.tobytes(), d=d)


def lut_case(name, x, table, H, W, C, th, tw):
    y = io.lut_ref(x, table)
    d = [gd.lut_layer(H, W, C, th, tw, C, 0, 4, flags=gd.F_LAST)]
    return dict(name=name, x=x.tobytes(), w=io.pack_lut(table), y=y.tobytes(), d=d)


def real_trace(rows):
    """Integer inputs / parameters of stage 1 block 0's ln1, GELU, ln2, fc1."""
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
    net.trace = dict.fromkeys(["s0.b0.ln1", "s0.b0.gelu", "s0.b0.ln2", "s0.b0.fc1"])
    net.run(si.test_image(seed=100))
    n = rows * 128
    tr = {}
    for k, v in net.trace.items():
        tr[k] = {a: (b[:n] if isinstance(b, np.ndarray) and b.ndim == 2 and b.shape[0] == 16384 else b)
                 for a, b in v.items()}
    return tr


def cases(rows):
    rng = np.random.default_rng(52)
    out = []
    for name, H, W, C, th, tw in (("a", 8, 8, 32, 8, 8), ("b", 8, 8, 160, 4, 4),
                                  ("c", 16, 16, 256, 2, 16), ("d", 4, 64, 16, 4, 16)):
        out.append(ln_case(name, *ln_random(rng, H * W, C), H, W, th, tw))

    tr = real_trace(rows)
    t = tr["s0.b0.ln1"]
    out.append(ln_case("e", t["x"], t["bias"], t["M"], t["S"], t["eps_q"], 0, rows, 128, 2, 128))

    x = rng.integers(-128, 128, (16 * 16, 64)).astype(np.int8)
    out.append(lut_case("l", x, rng.integers(-128, 128, 256).astype(np.int8), 16, 16, 64, 4, 16))
    t = tr["s0.b0.gelu"]
    out.append(lut_case("m", t["x"], t["table"], rows, 128, 128, 1, 128))

    # k: ln2 -> FC1 across the two engines, through pages 4 / 5
    ln, fc = tr["s0.b0.ln2"], tr["s0.b0.fc1"]
    assert np.array_equal(io.layernorm_ref(ln["x"], ln["bias"], ln["M"], ln["S"], ln["eps_q"]), fc["x"])
    y = mm_ref.matmul_ref(fc["x"], fc["w"], fc["bias"], fc["M"], fc["S"], 0)
    assert np.array_equal(y, fc["y"])
    lnp = io.pack_ln_params(ln["bias"], ln["M"], ln["eps_q"])
    assert len(lnp) <= W_FC1
    w = lnp + bytes(W_FC1 - len(lnp)) + mm_ref.pack_weights(fc["w"], fc["bias"], fc["M"], 128)
    d = [gd.ln_layer(rows, 128, 32, 2, 128, 0, 4, ln["S"], flags=gd.F_KEEP_ON_CHIP | gd.F_CONCURRENT),
         gd.mm_layer(rows, 128, 32, 128, 2, 128, 4, 8, 13, fc["S"], 0, flags=gd.F_IN_FROM_PAGE | gd.F_LAST,
                     w_off=W_FC1)]
    out.append(dict(name="k", x=ln["x"].tobytes(), w=w, y=y.tobytes(), d=d))
    return out


def pad16(b):
    return b + bytes((-len(b)) % 16)


def write_sim(cs, v):
    """<c>_x / _w / _y / _d.mem and list.txt in directory v (read by sim/tb_p52.v)."""
    v.mkdir(parents=True, exist_ok=True)
    lines = []
    for c in cs:
        for k in "xwy":
            (v / f"{c['name']}_{k}.mem").write_text("\n".join(mm_ref.words(pad16(c[k]))) + "\n")
        (v / f"{c['name']}_d.mem").write_text("\n".join(f"{d:064x}" for d in c["d"]) + "\n")
        lines.append(f"{c['name']} {len(pad16(c['x'])) // 16} {len(pad16(c['w'])) // 16} "
                     f"{len(pad16(c['y'])) // 16} {len(c['d'])}")
    (v / "list.txt").write_text("\n".join(lines) + "\n")
    print(f"sim vectors -> {v}: " + ", ".join(l.split()[0] for l in lines))


def write_blob(cs, path, magic=MAGIC):
    """Board blob (format in the module docstring; simple_test blob_cases())."""
    def align(n):
        return (n + 4095) & ~4095
    o = 4096
    ents, secs = [], []
    for c in cs:
        dbytes = b"".join(d.to_bytes(32, "little") for d in c["d"])
        offs = []
        for b in (dbytes, c["x"], c["w"], c["y"]):
            offs.append(o)
            secs.append((o, b))
            o = align(o + len(b))
        ents.append(struct.pack("<16I", ord(c["name"]), len(c["d"]), *offs, len(c["x"]), len(c["w"]),
                                len(c["y"]), 0, 0, 0, 0, 0, 0, 0))
    blob = bytearray(o)
    hdr = struct.pack("<4I", magic, 1, len(cs), 0) + b"".join(ents)
    assert len(hdr) <= 4096
    blob[:len(hdr)] = hdr
    for off, b in secs:
        blob[off:off + len(b)] = b
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(bytes(blob))
    print(f"board blob -> {path} ({len(blob)} bytes, {len(cs)} cases)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", action="store_true")
    ap.add_argument("--board", action="store_true")
    a = ap.parse_args()
    if a.sim:
        write_sim(cases(8), ROOT / "sim/p52_vectors")
    if a.board:
        write_blob(cases(128), ROOT / "data/p52/blob.bin")


if __name__ == "__main__":
    main()
