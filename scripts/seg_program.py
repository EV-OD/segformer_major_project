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
   other through DDR, except the pairs of Program.pairs (phase 6.3): the first layer
   leaves its tiles in pages (KEEP_ON_CHIP, CONCURRENT) and the second, on the other
   engine, takes them from there; the tensor between them never reaches DDR.
3. Memory plan: FRAME_ADDR = the stage-1 patch-embedding input, im2col'd by the
   CPU (16 384 x 160 bytes at 512 x 512); OUT_ADDR = an arena with every tensor at
   its own 4 KB-aligned offset (so any layer can be checked afterwards), V right
   after K (ATTN); WEIGHT_BASE = all weights and parameters, 64-byte aligned.
4. The classifier is padded from 19 to 32 output channels (zero weights, bias
   -2^28 with M = 2^14, so the padding logits are -128 for any shift and ARGMAX never picks them).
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
PAGE = 65536
PROG_BASE = 0x40                 # first descriptor word in the descriptor RAM
PROG_MAX = 0xFF - PROG_BASE      # word 255 stays empty
NCLS, PAD_CLS = 19, 32
MAGIC = 0x4D525046               # "FPRM"
ENG0 = {"LN", "LUT", "ADD", "RELU", "UP", "UPADD", "ARGMAX"}


def divisors_desc(n):
    return [d for d in range(n, 0, -1) if n % d == 0]


def align(n, a):
    return (n + a - 1) // a * a


# ------------------------------------------------------------------ tiles

# A tile goes through load -> engine(s) -> store; every step has its own port or engine and two
# pages per tile stream, so small tiles overlap better and large ones have less overhead and
# fewer repeated reads. The tiles of a layer are the ones with the shortest schedule (phase 7.1).
LAT, ENG_OVH, CMD = 60, 60, 4            # cycles: DDR read latency, engine start / drain, per DataMover command


def pipe(nt, stages, first=0):
    """Cycles of nt tiles through stages [(port, cycles, latency)], two pages between stages;
    `first` extra cycles on the first stage of tile 0 (weights)."""
    free, end = {}, [[0] * len(stages) for _ in range(nt)]
    for t in range(nt):
        e = 0
        for s, (port, dur, lat) in enumerate(stages):
            st = max(e, free.get(port, 0))
            if t >= 2 and s + 1 < len(stages):
                st = max(st, end[t - 2][s + 1])
            free[port] = st + dur + (first if t == 0 and s == 0 else 0)
            e = end[t][s] = free[port] + lat
    return end[-1][-1]


def ld(nbytes, cmds=1):
    return ("R", nbytes / 32 + CMD * cmds, LAT)          # two DDR read ports (phase 8.1)


def sto(nbytes, cmds=1):
    return ("W", nbytes / 16 + CMD * cmds, LAT / 2)


def mm_cycles(T, cin, tc):
    return cin // 32 * (tc // 32) * max(T, 39) + ENG_OVH


def dw_cycles(th, tw, C):
    return C // 16 * max((th + 2) * (tw + 2), 35) + 45       # blocks back to back since phase 8.2


def in_bytes(th, W, cin, cv):
    """Bytes a MATMUL / CONV tile loads."""
    return gd.conv_band(th, W, cv["C"], cv["k"], cv["s"]) if cv else th * W * cin


def mm_tiles(H, W, cin, cout, cv=None):
    """(tile_h, tile_c) of a MATMUL or CONV with the shortest schedule."""
    best = None
    for th in divisors_desc(H):
        T, b = th * W, in_bytes(th, W, cin, cv)
        if T > 256 or b > PAGE:
            continue
        for tc in range(cout, 0, -32):
            if cout % tc or T * tc > PAGE or tc * (cin + 6) > gd.CHUNK_MAX:
                continue
            chunks, n = cout // tc, H // th
            wb = tc * (cin + 6)
            c = pipe(n * chunks, [ld(b + wb / n, 1), ("E1", mm_cycles(T, cin, tc), 0),
                                  sto(T * tc, 1 if tc == cout else T)])
            if best is None or c < best[0]:
                best = (c, th, tc)
    return best[1:]


def rows_tile(H, W, C, extra=None, inputs=1, out=None):
    """Element-wise layer: whole rows, tile_h * W * C <= 64 KB."""
    out = C if out is None else out
    ok = [t for t in divisors_desc(H) if t * W * C <= PAGE and (extra is None or extra(t))]
    return min(ok, key=lambda t: pipe(H // t, [ld(t * W * C * inputs, inputs), ("E0", t * W * C / 16 + ENG_OVH, 0),
                                               sto(t * W * out)]))


def dw_tiles(H, W, C):
    """DWCONV on engine 1 chained into LUT on engine 0."""
    ok = [(th, tw) for tw in divisors_desc(W) if tw <= 254 for th in divisors_desc(H)
          if th <= 255 and (th + 2) * (tw + 2) * C <= PAGE]
    return min(ok, key=lambda t: pipe((H // t[0]) * (W // t[1]), [
        ld((t[0] + 2) * (t[1] + 2) * C, t[0] + 2), ("E1", dw_cycles(*t, C), 0),
        ("E0", t[0] * t[1] * C / 16 + ENG_OVH, 0), sto(t[0] * t[1] * C, 1 if t[1] == W else t[0])]))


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
        self.pairs = {}                  # consumer -> producer (chained on chip)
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
        self.find_pairs(byname)
        # layers
        for r in ir:
            if r["op"] == "INPUT":
                continue
            self.layers.append(self.layer(r, byname))
        assert len(self.layers) <= PROG_MAX, f"{len(self.layers)} layers > {PROG_MAX} descriptor words"
        last = self.layers[-1]
        self.layers[-1] = (last[0], last[1] | (gd.F_LAST << 8), last[2], last[3])

    def find_pairs(self, byname):
        """Neighbouring layers on different engines, the first one's output read only by the
        second: chained through pages if both can use the same tiles (self.tile)."""
        self.tile = {}                                    # layer -> forced (tile_h, tile_w)
        ops = [r for r in self.ir if r["op"] != "INPUT"]
        uses = {}
        for r in ops:
            for n in r["src"]:
                uses[n] = uses.get(n, 0) + 1
        busy = set()
        for p, c in zip(ops, ops[1:]):
            n, m = p["name"], c["name"]
            if (p["op"] in ENG0) == (c["op"] in ENG0) or n in busy or uses.get(n) != 1:
                continue
            H, W = p["hw"]
            cp = self.t[n]["C"]
            if p["op"] in ("MATMUL", "CONV"):             # -> LN, ADD / UPADD (second input)
                cin, cout = p["w"].shape[1], cp
                cv = p.get("conv")
                fits = (lambda t: gd.conv_band(t, W, cv["C"], cv["k"], cv["s"]) <= PAGE and t * W * cp <= PAGE) if p["op"] == "CONV" \
                    else (lambda t: t * W * max(cin, cp) <= PAGE)
                nb = in_bytes
                ok = [t for t in divisors_desc(H) if t * W <= 256 and fits(t)]
                if not ok or not (c["op"] in ("UPADD", "LN") or (c["op"] == "ADD" and c["src"][1] == n)):
                    continue
                other = {"UPADD": lambda t: (t // 2 + 1) * (W // 2) * cp, "ADD": lambda t: t * W * cp,
                         "LN": lambda t: 0}[c["op"]]             # the consumer's own DDR input
                th = min(ok, key=lambda t: pipe(H // t, [
                    ld(nb(t, W, cin, cv) + other(t), 2 if other(t) else 1), ("E1", mm_cycles(t * W, cin, cout), 0),
                    ("E0", t * W * cp / 16 * (1.25 if c["op"] == "UPADD" else 1) + ENG_OVH, 0), sto(t * W * cp)],
                    cout * (cin + 6) / 16))
                if cout * (cin + 6) > gd.CHUNK_MAX or th * W > 256 or not fits(th):
                    continue
                self.tile[n] = self.tile[m] = (th, W)
            elif p["op"] == "DW" and c["op"] == "LUT":
                self.tile[n] = self.tile[m] = dw_tiles(H, W, cp)
            elif p["op"] == "LN" and c["op"] == "MATMUL":
                cin, cout = cp, self.t[m]["C"]
                th, tc = mm_tiles(H, W, cin, cout)
                if tc != cout or cout * (cin + 6) > gd.CHUNK_MAX:
                    continue
                self.tile[n] = self.tile[m] = (th, W)
            else:
                continue
            self.pairs[m] = n
            busy |= {n, m}
        self.kept = set(self.pairs.values())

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
        # pages: the first layer of a pair uses 0 / 1 -> 4 / 5 (weights 12, 13), the second 4 / 5 (-> 6 / 7 for
        # its other input) -> 8 / 9 (weights 14)
        ip, op_, wp = 0, 4, 12
        ft = self.tile.get(n)
        if n in self.kept:
            fl |= gd.F_KEEP_ON_CHIP | gd.F_CONCURRENT
        elif n in self.pairs:
            fl |= gd.F_IN_FROM_PAGE
            ip, op_, wp = (4 if self.pairs[n] == src[0] else 6), 8, 14
        if op == "MATMUL":
            w, bias, M = r["w"], r["bias"], r["M"]
            if n == "dec.logits":                                 # 19 -> 32 classes
                padn = PAD_CLS - w.shape[0]
                w = np.concatenate([w, np.zeros((padn, w.shape[1]), np.int8)])
                bias = np.concatenate([bias, np.full(padn, -(1 << 28))])
                M = np.concatenate([M, np.full(padn, 1 << 14)])      # -2^42 >> S: -128 for every S
                out["y"] = mm_ref.matmul_ref(s0["y"].reshape(-1, w.shape[1]), w, bias, M, r["S"], 0)
                assert np.array_equal(out["y"][:, :NCLS], r["y"])
            cin, cout = w.shape[1], w.shape[0]
            th, tc = (ft[0], cout) if ft else mm_tiles(H, W, cin, cout)
            w_off = self.weights(mm_ref.pack_weights(w, bias, M, tc))
            d = gd.mm_layer(H, W, cin, cout, th, tc, ip, op_, wp, r["S"], 0, flags=fl,
                            in_off=in_off, w_off=w_off, out_off=out["off"])
            info = f"tile {th}x{W}, chunk {tc}"
        elif op == "CONV":
            c = r["conv"]
            w, bias, M = r["w"], r["bias"], r["M"]
            K, cout = w.shape[1], w.shape[0]
            th, tc = (ft[0], cout) if ft else mm_tiles(H, W, K, cout, c)
            w_off = self.weights(mm_ref.pack_weights(w, bias, M, tc))
            d = gd.conv_layer(H, W, c["C"], c["k"], c["s"], c["pad"], cout, th, tc, ip, op_, wp, r["S"],
                              flags=fl, in_off=in_off, w_off=w_off, out_off=out["off"])
            info = f"k {c['k']} s {c['s']} p {c['pad']}, tile {th}x{W}, chunk {tc}"
        elif op == "LN":
            C = out["C"]
            th, tw = ft or (rows_tile(H, W, C), W)
            w_off = self.weights(io.pack_ln_params(r["bias"], r["M"], r["eps_q"]))
            d = gd.ln_layer(H, W, C, th, tw, ip, op_, r["S"], 0, flags=fl, w_page=wp,
                            in_off=in_off, w_off=w_off, out_off=out["off"])
            info = f"tile {th}x{W}"
        elif op == "LUT":
            C = out["C"]
            th, tw = ft or (rows_tile(H, W, C), W)
            w_off = self.weights(io.pack_lut(r["table"]))
            d = gd.lut_layer(H, W, C, th, tw, C, ip, op_, flags=fl, w_page=wp,
                             in_off=in_off, w_off=w_off, out_off=out["off"])
            info = f"tile {th}x{W}"
        elif op == "DW":
            C = out["C"]
            th, tw = ft or dw_tiles(H, W, C)
            w_off = self.weights(mm_ref.pack_dw_weights(r["w"], r["bias"], r["M"]))
            d = gd.dw_layer(H, W, C, th, tw, ip, op_, wp, r["S"], 0, flags=fl,
                            in_off=in_off, w_off=w_off, out_off=out["off"])
            info = f"tile {th}x{tw}"
        elif op == "ATTN":
            q, k = self.t[src[0]], self.t[src[1]]
            N, C, M = H * W, out["C"], r["keys"]
            mp = (M // 16 + 1) // 2
            T = min((t for t in divisors_desc(N) if t <= 256 and t * M // 16 <= 2048 and t * C <= PAGE // 2),
                    key=lambda t: pipe(N // t, [ld(t * C), ("E1", C // 32 * (2 * mp * max(t, 39) + 40) + ENG_OVH, 0),
                                                sto(t * C)]))
            w_off = self.weights(b"".join(io.pack_attn_params(*h[:4], h[4]) for h in r["heads"]))
            d = gd.attn_layer(N, T, C, M, 0, 8, 12, flags=gd.F_IN_BASE_OUT | gd.F_IN2_BASE_OUT,
                              in_off=q["off"], kv_off=k["off"], w_off=w_off, out_off=out["off"])
            w_off = w_off
            info = f"{C // 32} heads, {M} keys, tiles of {T}"
        elif op == "ADD":
            b = self.t[src[1]]
            C = out["C"]
            th, tw = ft or (rows_tile(H, W, C, inputs=2), W)
            d = gd.layer("ADD", H, W, C, th, W, ip, op_, flags=fl | gd.F_IN2_BASE_OUT,
                         in_off=in_off, out_off=out["off"], arg=gd.add_arg(r["ma"], r["mb"], r["S"], 0),
                         in2_off=b["off"], engine=0, in2_page=4 if n in self.pairs else 12)
            w_off = None
            info = f"tile {th}x{W}, Ma {r['ma']} Mb {r['mb']} S {r['S']}"
        elif op == "RELU":
            C = out["C"]
            th, tw = ft or (rows_tile(H, W, C), W)
            d = gd.layer("RELU", H, W, C, th, W, 0, 4, flags=fl, in_off=in_off, out_off=out["off"], engine=0)
            w_off = None
            info = f"tile {th}x{W}"
        elif op == "UP":
            hs, ws, C = s0["H"], s0["W"], s0["C"]
            th, tc = up_tiles(hs, ws, C, r["f"])
            d = gd.up_layer(hs, ws, C, r["f"], th, tc, 0, 4, flags=fl, in_off=in_off, out_off=out["off"])
            w_off = None
            info = f"x{r['f']}, tile {th} rows x {tc} channels"
        elif op == "UPADD":
            b, C = self.t[src[1]], out["C"]
            th = ft[0] if ft else rows_tile(H, W, C)
            d = gd.upadd_layer(s0["H"], s0["W"], C, th, ip, 4 if n in self.pairs else 12, op_, r["ma"], r["mb"],
                               r["S"], r["relu"], flags=fl | gd.F_IN2_BASE_OUT, in_off=in_off, in2_off=b["off"],
                               out_off=out["off"])
            w_off = None
            info = f"tile {th} rows, Ma {r['ma']} Mb {r['mb']} S {r['S']}{' relu' if r['relu'] else ''}"
        elif op == "ARGMAX":
            th = rows_tile(H, W, PAD_CLS, lambda t: (t * W) % 16 == 0, out=1)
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
            if r["name"] in self.kept:
                info += "  [kept on chip]"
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
        if r["name"] in prog.kept:                       # never in DDR
            continue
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
        if r["name"] in prog.kept:                       # never in DDR, nothing to check
            continue
        t = prog.t[r["name"]]
        b = prog.tensor_bytes(r["name"])
        table += struct.pack("<4I", t["off"], len(b), zlib.crc32(b), i + 1)
    cmap = prog.tensor_bytes("dec.argmax")
    offs = [put(desc), put(frame.tobytes()), put(bytes(prog.wblob)), put(img.tobytes()),
            put(qtab.astype(np.int8).tobytes()), put(table), put(cmap)]
    H, W = img.shape[:2]
    hdr = struct.pack("<16I", MAGIC, 2, len(prog.layers), len(table) // 16, offs[0], offs[1], offs[2],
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
