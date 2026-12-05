#!/usr/bin/env python3
"""Phase 5.5: SegFormer-B0 as one accelerator program (a frame from one start).

    .venv/bin/python scripts/seg_program.py --sim 128      sim/frame_vectors/ (tb_frame.v, 128 x 128 input)
    .venv/bin/python scripts/seg_program.py --board        data/frame/blob.bin (simple_test group 29, 512 x 512)
    .venv/bin/python scripts/seg_program.py --list         the layer list (tiles, offsets, sizes)

Steps:
1. scripts/seg_int8.py runs the INT8 model with its layer IR on (Int8Model.ir):
   one record per op with its inputs, output grid, the integer parameters it used
   and its output.
2. Every record becomes one descriptor (LAYERNORM, LUT, ADD, RELU, UPSAMPLE,
   ARGMAX on engine 0; MATMUL, CONV, ATTN, DWCONV on engine 1), with tiles that
   fit the 32 KB pages (largest legal tile per layer). Layers run one after the
   other through DDR (no CONCURRENT yet).
3. Memory plan: FRAME_ADDR = the stage-1 patch-embedding input, im2col'd by the
   CPU (16 384 x 160 bytes at 512 x 512); OUT_ADDR = an arena with every tensor at
   its own 4 KB-aligned offset (so any layer can be checked afterwards), V right
   after K (ATTN); WEIGHT_BASE = all weights and parameters, 64-byte aligned.
4. The classifier is padded from 19 to 32 output channels (zero weights, bias
   -2^28, so the padding logits are -128 and ARGMAX never picks them).
The CPU-side input step: x = qtab[c][rgb] (768-entry table, the model's
normalisation and input scale), then im2col 7 x 7 / 4, padding 3, K = 147 + 13
zero bytes.
"""
import argparse
import struct
import sys
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gen_desc_rom as gd  # noqa: E402
import int_ops as io  # noqa: E402
import mm_ref  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
PAGE = 32768
PROG_BASE = 0x40                 # first descriptor word in the descriptor RAM
PROG_MAX = 0xFF - PROG_BASE      # word 255 stays empty
NCLS, PAD_CLS = 19, 32
MAGIC = 0x4D525046               # "FPRM"
ENG0 = {"LN", "LUT", "ADD", "RELU", "UP", "ARGMAX"}


def divisors_desc(n):
    return [d for d in range(n, 0, -1) if n % d == 0]


def align(n, a):
    return (n + a - 1) // a * a


# ------------------------------------------------------------------ tiles

def mm_tiles(H, W, cin, cout):
    th = next(t for t in divisors_desc(H) if t * W <= 256 and t * W * cin <= PAGE)
    T = th * W
    for tc in range(cout, 0, -16):
        if cout % tc == 0 and T * tc <= PAGE and tc * (cin + 6) <= PAGE:
            return th, tc
    assert 16 * (cin + 6) <= 65520 and T * 16 <= PAGE
    return th, 16                                     # two-page weight chunk


def rows_tile(H, W, C, extra=None):
    """Element-wise: whole rows, tile_h * W * C <= 32 KB."""
    return next(t for t in divisors_desc(H) if t * W * C <= PAGE and (extra is None or extra(t)))


def dw_tiles(H, W, C):
    best = None
    for tw in divisors_desc(W):
        if tw > 254:
            continue
        for th in divisors_desc(H):
            if th <= 255 and (th + 2) * (tw + 2) * C <= PAGE and (best is None or th * tw > best[0] * best[1]):
                best = (th, tw)
    return best


def up_tiles(H, W, C, f):
    """Widest channel chunk first (whole rows of the output are contiguous in DDR)."""
    for tc in (256, 128, 64, 32, 16):
        if C % tc:
            continue
        for th in divisors_desc(H * f):
            if th * W * f * tc <= PAGE and ((th + f - 2) // f + 2) * W * tc <= PAGE:
                return th, tc
    raise AssertionError("no UPSAMPLE tile")


# ------------------------------------------------------------------ model -> IR

def model_ir(res, seed=100, calib=6):
    import torch
    from transformers import SegformerForSemanticSegmentation
    import seg_int8 as si
    m = SegformerForSemanticSegmentation.from_pretrained(si.MODEL).eval()
    fold = si.fold_decoder(m)
    cal = si.Calib(99.99)
    with torch.no_grad():
        for s in range(calib):
            si.fwd_float(m, si.test_image(res, res, seed=s), cal, fold)
    S = cal.scales("max")
    net = si.Int8Model(m, fold, S, {"softmax": "B", "add_bits": 8, "gelu_zp": True})
    net.ir = []
    img = si.test_image(res, res, seed=seed)
    net.run(img)
    # CPU input step: per-channel table of the normalisation + input quantisation
    qtab = np.stack([io.sat8(np.round(((np.arange(256) / 255.0 - si.MEAN[c]) / si.STD[c]) / S["img"]))
                     for c in range(3)])
    xq = net.q("img", si.normalise(img))
    assert np.array_equal(qtab[np.arange(3)[None, None, :], img], xq), "qtab = the model's input step"
    return net.ir, img, qtab


def cpu_frame(img, qtab):
    """The CPU-side input: quantise with qtab, im2col 7 x 7 / 4, padding 3, K = 147 + 13."""
    x = qtab[np.arange(3)[None, None, :], img]
    cols, _, _ = io.im2col(x, 7, 4, 3, 13)
    return cols


# ------------------------------------------------------------------ compile

class Program:
    def __init__(self, ir):
        self.ir = ir
        self.t = {}                      # tensor name -> dict(H, W, C, y, off)
        self.layers = []                 # (record, descriptor, w_off, info)
        self.wblob = bytearray()
        self.arena = 0
        self.compile()

    def tensor(self, name):
        return self.t[name]

    def alloc(self, nbytes):
        off = self.arena
        self.arena = align(off + nbytes, 4096)
        return off

    def weights(self, b):
        off = len(self.wblob)
        self.wblob += b + bytes(align(len(b), 64) - len(b))
        return off

    def compile(self):
        ir = self.ir
        byname = {r["name"]: r for r in ir}
        # tensors and their arena offsets (V right after K)
        for r in ir:
            y = r["y"]
            H, W = r["hw"]
            if r["op"] == "MATMUL" and r["name"] == "dec.logits":
                C = PAD_CLS
            elif r["op"] == "ARGMAX":
                C = 1
            else:
                C = y.shape[-1]
            self.t[r["name"]] = dict(H=H, W=W, C=C, y=y, off=None)
        for r in ir:
            n = r["name"]
            tt = self.t[n]
            if r["op"] == "INPUT" or tt["off"] is not None:
                continue
            size = tt["H"] * tt["W"] * tt["C"]
            if n.endswith(".k"):
                v = self.t[n[:-1] + "v"]
                tt["off"] = self.alloc(size + v["H"] * v["W"] * v["C"])
                v["off"] = tt["off"] + size
            else:
                tt["off"] = self.alloc(size)
        # layers
        for r in ir:
            if r["op"] == "INPUT":
                continue
            self.layers.append(self.layer(r, byname))
        assert len(self.layers) <= PROG_MAX, f"{len(self.layers)} layers > {PROG_MAX} descriptor words"
        last = self.layers[-1]
        self.layers[-1] = (last[0], last[1] | (gd.F_LAST << 8), last[2], last[3])

    def src_flags(self, name):
        return 0 if self.t[name]["off"] is None else gd.F_IN_BASE_OUT

    def layer(self, r, byname):
        op, n = r["op"], r["name"]
        out = self.t[n]
        H, W = r["hw"]
        src = r["src"]
        s0 = self.t[src[0]]
        in_off = s0["off"] or 0
        fl = self.src_flags(src[0])
        if op == "MATMUL":
            w, bias, M = r["w"], r["bias"], r["M"]
            if n == "dec.logits":                                 # 19 -> 32 classes
                padn = PAD_CLS - w.shape[0]
                w = np.concatenate([w, np.zeros((padn, w.shape[1]), np.int8)])
                bias = np.concatenate([bias, np.full(padn, -(1 << 28))])
                M = np.concatenate([M, np.ones(padn, np.int64)])
                out["y"] = mm_ref.matmul_ref(s0["y"].reshape(-1, w.shape[1]), w, bias, M, r["S"], 0)
                assert np.array_equal(out["y"][:, :NCLS], r["y"])
            cin, cout = w.shape[1], w.shape[0]
            th, tc = mm_tiles(H, W, cin, cout)
            w_off = self.weights(mm_ref.pack_weights(w, bias, M, tc))
            d = gd.mm_layer(H, W, cin, cout, th, tc, 0, 4, 12, r["S"], 0, flags=fl,
                            in_off=in_off, w_off=w_off, out_off=out["off"])
            info = f"tile {th}x{W}, chunk {tc}"
        elif op == "CONV":
            c = r["conv"]
            w, bias, M = r["w"], r["bias"], r["M"]
            K, cout = w.shape[1], w.shape[0]
            th = next(t for t in divisors_desc(H) if t * W <= 256 and t * W * K <= PAGE)
            tc = next((t for t in range(cout, 0, -16) if cout % t == 0 and t * (K + 6) <= PAGE and th * W * t <= PAGE), 16)
            w_off = self.weights(bytes(512) + mm_ref.pack_weights(w, bias, M, tc))
            d = gd.conv_layer(H, W, c["C"], c["k"], c["s"], c["pad"], cout, th, tc, 0, 4, 12, r["S"],
                              flags=fl, in_off=in_off, w_off=w_off, out_off=out["off"])
            info = f"k {c['k']} s {c['s']} p {c['pad']}, tile {th}x{W}, chunk {tc}"
        elif op == "LN":
            C = out["C"]
            th = rows_tile(H, W, C)
            w_off = self.weights(io.pack_ln_params(r["bias"], r["M"], r["eps_q"]))
            d = gd.ln_layer(H, W, C, th, W, 0, 4, r["S"], 0, flags=fl, w_page=12,
                            in_off=in_off, w_off=w_off, out_off=out["off"])
            info = f"tile {th}x{W}"
        elif op == "LUT":
            C = out["C"]
            th = rows_tile(H, W, C)
            w_off = self.weights(io.pack_lut(r["table"]))
            d = gd.lut_layer(H, W, C, th, W, C, 0, 4, flags=fl, w_page=12,
                             in_off=in_off, w_off=w_off, out_off=out["off"])
            info = f"tile {th}x{W}"
        elif op == "DW":
            C = out["C"]
            th, tw = dw_tiles(H, W, C)
            w_off = self.weights(mm_ref.pack_dw_weights(r["w"], r["bias"], r["M"]))
            d = gd.dw_layer(H, W, C, th, tw, 0, 4, 12, r["S"], 0, flags=fl,
                            in_off=in_off, w_off=w_off, out_off=out["off"])
            info = f"tile {th}x{tw}"
        elif op == "ATTN":
            q, k = self.t[src[0]], self.t[src[1]]
            N, C, M = H * W, out["C"], r["keys"]
            T = next(t for t in divisors_desc(N) if t <= 256 and t * M // 16 <= 1024)
            w_off = self.weights(b"".join(io.pack_attn_params(*h[:4], h[4]) for h in r["heads"]))
            d = gd.attn_layer(N, T, C, M, 0, 8, 12, flags=gd.F_IN_BASE_OUT | gd.F_IN2_BASE_OUT,
                              in_off=q["off"], kv_off=k["off"], w_off=w_off, out_off=out["off"])
            w_off = w_off
            info = f"{C // 32} heads, {M} keys, tiles of {T}"
        elif op == "ADD":
            b = self.t[src[1]]
            C = out["C"]
            th = rows_tile(H, W, C)
            d = gd.layer("ADD", H, W, C, th, W, 0, 4, flags=gd.F_IN_BASE_OUT | gd.F_IN2_BASE_OUT,
                         in_off=in_off, out_off=out["off"], arg=gd.add_arg(r["ma"], r["mb"], r["S"], 0),
                         in2_off=b["off"], engine=0)
            w_off = None
            info = f"tile {th}x{W}, Ma {r['ma']} Mb {r['mb']} S {r['S']}"
        elif op == "RELU":
            C = out["C"]
            th = rows_tile(H, W, C)
            d = gd.layer("RELU", H, W, C, th, W, 0, 4, flags=fl, in_off=in_off, out_off=out["off"], engine=0)
            w_off = None
            info = f"tile {th}x{W}"
        elif op == "UP":
            hs, ws, C = s0["H"], s0["W"], s0["C"]
            th, tc = up_tiles(hs, ws, C, r["f"])
            d = gd.up_layer(hs, ws, C, r["f"], th, tc, 0, 4, flags=fl, in_off=in_off, out_off=out["off"])
            w_off = None
            info = f"x{r['f']}, tile {th} rows x {tc} channels"
        elif op == "ARGMAX":
            th = rows_tile(H, W, PAD_CLS, lambda t: (t * W) % 16 == 0)
            d = gd.layer("ARGMAX", H, W, PAD_CLS, th, W, 0, 4, flags=fl, in_off=in_off,
                         out_off=out["off"], engine=0)
            out["y"] = s0["y"].reshape(-1, PAD_CLS).argmax(1).astype(np.uint8)
            assert np.array_equal(out["y"], r["y"]), "padded classes never win"
            w_off = None
            info = f"tile {th}x{W}"
        else:
            raise AssertionError(op)
        assert ((d >> 148) & 0xF) == (0 if op in ENG0 else 1), (n, op)
        return (r, d, w_off, info)

    def tensor_bytes(self, name):
        return np.ascontiguousarray(self.t[name]["y"]).astype(np.int8 if self.t[name]["C"] > 1 else np.uint8).tobytes()

    def listing(self):
        lines = []
        for i, (r, d, w_off, info) in enumerate(self.layers):
            t = self.t[r["name"]]
            lines.append(f"{i + 1:3d} {r['name']:14s} {r['op']:6s} eng {(d >> 148) & 0xF}  "
                         f"{t['H']:3d}x{t['W']:3d}x{t['C']:4d}  out +{t['off']:#09x}  "
                         f"w {'-' if w_off is None else hex(w_off):>9s}  {info}")
        return lines


# ------------------------------------------------------------------ outputs

def write_sim(prog, frame, v):
    """sim/frame_vectors: desc.mem (descriptors), frame.mem, wts.mem, arena.mem (expected OUT
    arena), tensors.txt (layer, name, word offset, words), meta.txt."""
    v.mkdir(parents=True, exist_ok=True)
    (v / "desc.mem").write_text("\n".join(f"{d:064x}" for _, d, _, _ in prog.layers) + "\n")
    (v / "frame.mem").write_text("\n".join(mm_ref.words(frame.tobytes())) + "\n")
    wb = bytes(prog.wblob) + bytes(align(len(prog.wblob), 16) - len(prog.wblob))
    (v / "wts.mem").write_text("\n".join(mm_ref.words(wb)) + "\n")
    arena = bytearray(prog.arena)
    lines = []
    for i, (r, _, _, _) in enumerate(prog.layers):
        t = prog.t[r["name"]]
        b = prog.tensor_bytes(r["name"])
        arena[t["off"]:t["off"] + len(b)] = b
        lines.append(f"{i + 1} {r['name']} {t['off'] // 16} {align(len(b), 16) // 16}")
    (v / "arena.mem").write_text("\n".join(mm_ref.words(bytes(arena))) + "\n")
    (v / "tensors.txt").write_text("\n".join(lines) + "\n")
    (v / "meta.txt").write_text(f"{len(prog.layers)} {len(frame.tobytes()) // 16} {len(wb) // 16} {prog.arena // 16}\n")
    print(f"sim program -> {v}: {len(prog.layers)} layers, frame {len(frame.tobytes())} B, "
          f"weights {len(wb)} B, arena {prog.arena} B")


def write_blob(prog, frame, img, qtab, path):
    """Board blob: header (16 words) {magic, version, layers, tensors, off_desc, off_frame,
    off_w, bytes_frame, bytes_w, arena bytes, off_rgb, H, W, off_qtab, off_table, off_cmap};
    descriptors (32 B each); frame (im2col'd input); weights; RGB image (H x W x 3);
    qtab (3 x 256); tensor table (16 B per layer: arena offset, bytes, crc32, layer);
    expected class map."""
    secs, o = [], 4096
    def put(b):
        nonlocal o
        off = o
        secs.append((off, b))
        o = align(off + len(b), 4096)
        return off
    desc = b"".join(d.to_bytes(32, "little") for _, d, _, _ in prog.layers)
    table = b""
    for i, (r, _, _, _) in enumerate(prog.layers):
        t = prog.t[r["name"]]
        b = prog.tensor_bytes(r["name"])
        table += struct.pack("<4I", t["off"], len(b), zlib.crc32(b), i + 1)
    cmap = prog.tensor_bytes("dec.argmax")
    offs = [put(desc), put(frame.tobytes()), put(bytes(prog.wblob)), put(img.tobytes()),
            put(qtab.astype(np.int8).tobytes()), put(table), put(cmap)]
    H, W = img.shape[:2]
    hdr = struct.pack("<16I", MAGIC, 1, len(prog.layers), len(prog.layers), offs[0], offs[1], offs[2],
                      len(frame.tobytes()), len(prog.wblob), prog.arena, offs[3], H, W, offs[4], offs[5], offs[6])
    blob = bytearray(o)
    blob[:len(hdr)] = hdr
    for off, b in secs:
        blob[off:off + len(b)] = b
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(bytes(blob))
    names = "\n".join(f"{i + 1} {r['name']}" for i, (r, _, _, _) in enumerate(prog.layers))
    (path.parent / "layers.txt").write_text(names + "\n")
    print(f"board blob -> {path}: {len(blob)} bytes, {len(prog.layers)} layers, weights {len(prog.wblob)} B, "
          f"arena {prog.arena} B")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", type=int, metavar="RES")
    ap.add_argument("--board", action="store_true")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--res", type=int, default=512)
    a = ap.parse_args()
    res = a.sim or a.res
    ir, img, qtab = model_ir(res)
    prog = Program(ir)
    frame = cpu_frame(img, qtab)
    assert np.array_equal(frame, prog.t["frame"]["y"]), "CPU input step = the model's stage-1 input"
    if a.list:
        print("\n".join(prog.listing()))
        print(f"{len(prog.layers)} layers, weights {len(prog.wblob)} B, arena {prog.arena} B")
    if a.sim:
        write_sim(prog, frame, ROOT / "sim/frame_vectors")
    if a.board:
        write_blob(prog, frame, img, qtab, ROOT / "data/frame/blob.bin")


if __name__ == "__main__":
    main()
