#!/usr/bin/env python3
"""Phase 4.2: one real SegFormer-B0 layer, quantised to INT8, for the board.

    .venv/bin/python scripts/export_layer.py            -> data/fc1/ (+ sim vectors)

Layer: stage 1, block 0, Mix-FFN FC1 (Linear 32 -> 128) of
nvidia/segformer-b0-finetuned-cityscapes-512-1024, on a 512 x 512 input
(128 x 128 = 16384 tokens at stage 1).

1. Float model forward pass on a test image; a hook captures FC1's input x
   (the LayerNorm output) and output y (before the depthwise conv / GELU).
2. Quantisation (static, calibrated on this image):
     x_q = round(x / s_x), s_x = max|x| / 127               INT8 per tensor
     w_q = round(w / s_w[n]), s_w[n] = max|w[n]| / 127       INT8 per output channel
     b_q = round(b / (s_x s_w[n]))                           INT32
     y_q = round(acc * s_x s_w[n] / s_y), s_y = max|y| / 127 -> M[n] / 2^S (INT16, one S)
3. References:
     y_int   = the engine's integer arithmetic (scripts/mm_ref.py)  -> board must be bit-exact
     y_torch = round(y_float / s_y), PyTorch's own output, quantised -> board within rounding

Outputs:
  data/fc1/blob.bin   header + x_q + packed weights + y_int + y_torch, loaded to DDR by
                      scripts/run_board.tcl (simple_test group 24 reads it)
  data/fc1/meta.json  scales, S, sizes, accuracy of the INT8 layer vs float
  sim/mm_vectors/f_*.mem, f in params.txt: the first 8 token rows (1024 tokens) for tb_matmul.v
"""
import json
import struct
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mm_ref  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
MODEL = "nvidia/segformer-b0-finetuned-cityscapes-512-1024"
BLOB_MAGIC = 0x53464331          # "SFC1"
SIM_ROWS = 8                     # token rows of the simulation slice


def test_image(h=512, w=512, seed=3):
    """A synthetic street-like scene (sky, buildings, road, cars), RGB uint8.
    Only the activations' statistics matter for this test, not the labels."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w]
    img = np.zeros((h, w, 3), np.float32)
    img[:] = [70, 130, 180]                                     # sky
    img[yy > h * 0.55] = [128, 64, 128]                          # road
    img[(yy > h * 0.5) & (yy <= h * 0.55)] = [244, 35, 232]      # sidewalk
    for x0 in range(0, w, 70):                                   # buildings
        top = int(h * rng.uniform(0.15, 0.4))
        img[(yy > top) & (yy <= h * 0.5) & (xx >= x0) & (xx < x0 + 60)] = rng.uniform(60, 160, 3)
    for _ in range(5):                                           # cars
        cx, cy = rng.integers(20, w - 80), rng.integers(int(h * 0.6), h - 40)
        img[cy:cy + 30, cx:cx + 70] = rng.uniform(0, 255, 3)
    img += rng.normal(0, 8, img.shape)                           # texture
    img += 25 * np.sin(xx / 9.0)[..., None] * (yy < h * 0.5)[..., None]
    return np.clip(img, 0, 255).astype(np.uint8)


def main():
    from transformers import SegformerForSemanticSegmentation
    torch.manual_seed(0)
    model = SegformerForSemanticSegmentation.from_pretrained(MODEL).eval()
    fc1 = model.segformer.stages[0].blocks[0].mlp.fc1

    img = test_image()
    mean, std = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])
    t = torch.tensor(((img / 255.0 - mean) / std).transpose(2, 0, 1)[None], dtype=torch.float32)

    cap = {}
    fc1.register_forward_hook(lambda m, i, o: cap.update(x=i[0].detach(), y=o.detach()))
    with torch.no_grad():
        logits = model(pixel_values=t).logits
    x = cap["x"][0].numpy().astype(np.float64)          # [16384, 32]
    y = cap["y"][0].numpy().astype(np.float64)          # [16384, 128]
    w = fc1.weight.detach().numpy().astype(np.float64)  # [128, 32]
    b = fc1.bias.detach().numpy().astype(np.float64)
    T, C_in = x.shape
    C_out = w.shape[0]
    H = W = int(round(T ** 0.5))
    assert H * W == T and np.allclose(x @ w.T + b, y, atol=1e-4)

    # ---- quantisation ----
    s_x = np.abs(x).max() / 127
    s_w = np.abs(w).max(axis=1) / 127
    s_y = np.abs(y).max() / 127
    x_q = np.clip(np.round(x / s_x), -128, 127).astype(np.int8)
    w_q = np.clip(np.round(w / s_w[:, None]), -128, 127).astype(np.int8)
    b_q = np.round(b / (s_x * s_w)).astype(np.int32)
    ratio = s_x * s_w / s_y                                  # real multiplier per channel
    S = int(np.floor(np.log2(32767 / ratio.max())))
    M = np.round(ratio * 2 ** S).astype(np.int16)
    zp = 0

    y_int = mm_ref.matmul_ref(x_q, w_q, b_q, M, S, zp)                   # engine arithmetic
    y_torch = np.clip(np.round(y / s_y), -128, 127).astype(np.int8)      # PyTorch, quantised
    d = y_int.astype(int) - y_torch.astype(int)
    deq = y_int.astype(np.float64) * s_y
    cos = float((deq * y).sum() / np.sqrt((deq ** 2).sum() * (y ** 2).sum()))
    snr = float(10 * np.log10((y ** 2).sum() / ((deq - y) ** 2).sum()))
    stats = {"exact": float(np.mean(d == 0)), "within_1": float(np.mean(np.abs(d) <= 1)),
             "max_abs_lsb": int(np.abs(d).max()), "cosine_vs_float": cos, "snr_db_vs_float": snr}

    # ---- program 0xE layout: tiles of 2 rows (256 tokens), one weight chunk ----
    tile_h, tile_c = 256 // W, mm_ref.chunk_for(C_in, C_out)
    assert tile_c == C_out
    wpack = mm_ref.pack_weights(w_q, b_q, M, tile_c)

    # ---- blob for the board: header (64 B) + sections, 4 KB aligned ----
    def align(n):
        return (n + 4095) & ~4095
    sec = [x_q.tobytes(), wpack, y_int.tobytes(), y_torch.tobytes()]
    offs, o = [], 4096
    for s_ in sec:
        offs.append(o)
        o = align(o + len(s_))
    hdr = struct.pack("<16I", BLOB_MAGIC, 1, H, W, C_in, C_out, tile_h, tile_c, S, zp & 0xFF,
                      offs[0], offs[1], offs[2], offs[3], len(wpack), 0)
    blob = bytearray(o)
    blob[:64] = hdr
    for off, s_ in zip(offs, sec):
        blob[off:off + len(s_)] = s_
    out = ROOT / "data/fc1"
    out.mkdir(parents=True, exist_ok=True)
    (out / "blob.bin").write_bytes(bytes(blob))
    meta = {"model": MODEL, "layer": "segformer.stages[0].blocks[0].mlp.fc1", "input": "512x512 synthetic",
            "H": H, "W": W, "C_in": C_in, "C_out": C_out, "tile_h": tile_h, "tile_c": tile_c,
            "S": S, "zp": zp, "s_x": s_x, "s_y": s_y, "M_min": int(M.min()), "M_max": int(M.max()),
            "blob_offsets": {"x": offs[0], "w": offs[1], "y_int": offs[2], "y_torch": offs[3]},
            "blob_bytes": len(blob), "macs": T * C_in * C_out, "int8_vs_torch": stats,
            "predicted_classes": int(len(np.unique(logits.argmax(1).numpy())))}
    (out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")

    # ---- simulation slice: first SIM_ROWS token rows ----
    v = ROOT / "sim/mm_vectors"
    v.mkdir(parents=True, exist_ok=True)
    n = SIM_ROWS * W
    (v / "f_x.mem").write_text("\n".join(mm_ref.words(x_q[:n].tobytes())) + "\n")
    (v / "f_w.mem").write_text("\n".join(mm_ref.words(wpack)) + "\n")
    (v / "f_y.mem").write_text("\n".join(mm_ref.words(y_int[:n].tobytes())) + "\n")
    p = v / "params.txt"
    lines = [l for l in (p.read_text().splitlines() if p.exists() else []) if not l.startswith("f ")]
    lines.append(f"f {n} {C_in} {C_out} {tile_c} {S} {zp & 0xFF}")
    p.write_text("\n".join(lines) + "\n")

    print(f"FC1 {MODEL}: {T} tokens ({H} x {W}), {C_in} -> {C_out}, {T * C_in * C_out / 1e6:.1f} M MACs")
    print(f"  s_x {s_x:.5f}  s_y {s_y:.5f}  S {S}  M {M.min()}..{M.max()}  bias {b_q.min()}..{b_q.max()}")
    print(f"  INT8 engine vs PyTorch (quantised): {stats['exact'] * 100:.2f} % equal, "
          f"{stats['within_1'] * 100:.2f} % within 1 LSB, max {stats['max_abs_lsb']} LSB")
    print(f"  dequantised vs float: cosine {cos:.5f}, SNR {snr:.1f} dB")
    print(f"  blob {len(blob)} bytes -> {out / 'blob.bin'}; tiles of {tile_h} rows, one weight chunk of {tile_c}")


if __name__ == "__main__":
    main()
