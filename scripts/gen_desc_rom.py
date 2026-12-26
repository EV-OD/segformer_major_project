#!/usr/bin/env python3
"""Generate the Layer Descriptor ROM (rtl/mem/desc_rom.mem).

ROM layout (256-bit words, 256 deep):
  words 0..31 : program directory, word p [7:0] = first descriptor of PROG_SEL p
  words 32..  : descriptors, layout in docs/ARCHITECTURE.md §6.3
  words 0x40..0xFE : free for programs written at run time (seg_load_program)
A program ends at the descriptor with flags.last set. Unused directory entries
point at word 255, which stays zero (type 0) -> the CU reports "empty descriptor".

Test programs use the element-wise engine ops (TEST_COPY, RELU, GELU, REQUANT),
multi-tile layers and layer chaining (flags below); later this script walks the
PyTorch SegFormer-B0 model. For element-wise ops the w_off field carries the
engine argument (eng_arg).

A layer processes an H x W x C tensor (DDR row stride W * C) in tiles of
tile_h x tile_w x C; input and output keep that layout. Page ids 0-15 are
separate 64 KB banks (0-7 act window, 8-11 out, 12-15 wgt); multi-tile layers
use page and page + 1. The `engine` field picks the lane / engine (0 or 1);
F_CONCURRENT lets the next layer start without waiting for this one.
"""
import argparse
from pathlib import Path

DEPTH = 256
DIR_WORDS = 32
EMPTY = DEPTH - 1

TYPES = {
    "NONE": 0x00, "PATCH_EMB": 0x01, "LN": 0x02, "QKV": 0x03, "SR_CONV": 0x04,
    "ATTN": 0x05, "PROJ": 0x06, "FC1": 0x07, "DWCONV": 0x08, "FC2": 0x09,
    "DEC_MLP": 0x0B, "UPSAMPLE": 0x0C,
    # engine ops (implemented in rtl/seg_accel_engine.v)
    "RELU": 0x10, "GELU": 0x11, "REQUANT": 0x12, "ADD": 0x13, "ARGMAX": 0x14, "TEST_COPY": 0xF0,
    "MATMUL": 0x20,     # engine 1's matmul unit (rtl/seg_accel_mm.v), phase 4
    "DWCONV": 0x15,     # engine 1's depthwise 3 x 3 unit (rtl/seg_accel_dw.v), phase 4.3
    "LAYERNORM": 0x16,  # engine 0's LayerNorm unit (rtl/seg_accel_ln.v), phase 5.2
    "LUT": 0x17,        # engine 0, 256-entry table per layer (GELU at any scale), phase 5.2
    "ATTN": 0x21,       # engine 1's matmul unit, one attention head per chunk, phase 5.3
    "CONV": 0x22,       # MATMUL on an im2col gather (patch embeddings, SR conv), phase 5.4
    "UPSAMPLE": 0x18,   # engine 0, bilinear x 2 / 4 / 8, phase 5.4
    "UPADD": 0x19,      # engine 0, x 2 upsample + second input + ReLU, phase 6.2
}
# descriptor flags (rtl/seg_accel_loopgen.v)
F_LAST         = 1 << 0   # last layer of the program
F_IN2_BASE_OUT = 1 << 1   # ADD: second input from OUT_ADDR instead of FRAME_ADDR
F_KEEP_ON_CHIP = 1 << 2   # no STORE, output page stays READY for the next layer
F_IN_FROM_PAGE = 1 << 3   # no LOAD, input is the READY page in_page_base
                          # (ADD, UPADD: the second input, READY in in2_page)
F_IN_BASE_OUT  = 1 << 4   # LOAD from OUT_ADDR + in_off instead of FRAME_ADDR + in_off
F_CONCURRENT   = 1 << 5   # layer_seq starts the next layer without waiting for this one
F_PAD1         = 1 << 6   # CONV: padding 1 (top / left)

PAGES = range(0, 16)       # 16 banks of 64 KB in page_mem (URAM)
IN2_PAGE = 12              # ADD's default second-input page (+1 for ping-pong); descriptor in2_page
ENGINES = 2
PAGE_BYTES = 65536
CHUNK_MAX = 131040          # MATMUL / CONV weight chunk: at most two pages

# (name, lsb, width)
FIELDS = [
    ("type", 0, 8), ("flags", 8, 8), ("H", 16, 16), ("W", 32, 16),
    ("C_in", 48, 16), ("C_out", 64, 16), ("heads", 80, 8), ("sr_ratio", 88, 8),
    ("tile_h", 96, 16), ("tile_w", 112, 16), ("tile_c", 128, 16),
    ("in_page_base", 144, 4), ("engine", 148, 4), ("out_page_base", 152, 4), ("in2_page", 156, 4),
    ("in_off", 160, 32), ("w_off", 192, 32), ("out_off", 224, 32),
]


def pack(**kw):
    word = 0
    for name, lsb, width in FIELDS:
        v = kw.pop(name, 0)
        if name == "type" and isinstance(v, str):
            v = TYPES[v]
        assert 0 <= v < (1 << width), f"{name}={v} does not fit in {width} bits"
        word |= v << lsb
    assert not kw, f"unknown fields: {kw}"
    return word


def copy_layer(H, W, C, tile_h, tile_w, in_page, out_page, in_off=0, out_off=0, last=False,
               op="TEST_COPY", arg=0):
    # output pages are global ids 8..11 (output bank)
    return pack(type=op, flags=F_LAST if last else 0, H=H, W=W, C_in=C, C_out=C,
                tile_h=tile_h, tile_w=tile_w, tile_c=C,
                in_page_base=in_page, out_page_base=8 + out_page,
                in_off=in_off, w_off=arg, out_off=out_off)


def layer(op, H, W, C, tile_h, tile_w, in_page, out_page, flags=0, in_off=0, out_off=0, arg=0,
          in2_off=0, engine=0, in2_page=IN2_PAGE):
    """One layer; in_page / out_page are page ids 0-15, engine is the lane (0 or 1).

    ADD: second input at (FRAME_ADDR, or OUT_ADDR with F_IN2_BASE_OUT) + in2_off
    (4 KB aligned), loaded into wgt pages 12 / 13; arg from add_arg().
    ARGMAX: C channels per pixel (multiple of 16), output 1 byte per pixel (C_out = 1);
    the argument (words per pixel) is set here.
    """
    single = tile_h == H and tile_w == W
    tile = tile_h * tile_w * C
    assert tile_w * C <= 65520, "row length"
    C_out = 1 if op == "ARGMAX" else C
    assert H % tile_h == 0 and W % tile_w == 0, "tiles must cover H x W exactly"
    assert tile % 16 == 0 and tile <= PAGE_BYTES, f"tile of {tile} bytes"
    assert (tile_w * C) % 16 == 0 and (tile_w * C_out) % 16 == 0, "row length must be a multiple of 16 bytes"
    assert 0 <= engine < ENGINES, f"engine {engine} does not exist"
    ins = [in_page] if single else [in_page, in_page + 1]
    outs = [out_page] if single else [out_page, out_page + 1]
    assert not set(ins) & set(outs), "input and output pages overlap"
    pages = ins + outs
    if op == "ADD":
        assert in2_off % 4096 == 0 and in2_off >> 12 < (1 << 16), "ADD: in2_off 4 KB aligned"
        in2 = [in2_page] if single else [in2_page, in2_page + 1]
        assert 0 < in2_page and not set(in2) & set(pages), "ADD: second-input pages overlap (in2_page 0 = 12)"
        pages += in2
    if op == "ARGMAX":
        assert C % 16 == 0 and C <= 256, "ARGMAX: C multiple of 16, at most 256 classes"
        assert (tile_h * tile_w) % 16 == 0, "ARGMAX: pixels per tile multiple of 16"
        arg = C // 16
    for p in pages:
        assert p in PAGES, f"page {p} does not exist"
    in2_4k = in2_off >> 12
    return pack(type=op, flags=flags, H=H, W=W, C_in=C, C_out=C_out,
                heads=in2_4k & 0xFF, sr_ratio=in2_4k >> 8,        # [95:80] = in2_off / 4 KB
                tile_h=tile_h, tile_w=tile_w, tile_c=C,
                in_page_base=in_page, engine=engine, out_page_base=out_page,
                in2_page=in2_page if op == "ADD" else 0,
                in_off=in_off, w_off=arg, out_off=out_off)


def mm_layer(H, W, C_in, C_out, tile_h, tile_c, in_page, out_page, w_page, S, zp, flags=0,
             in_off=0, w_off=0, out_off=0, engine=1):
    """MATMUL: tokens = H x W pixels, C_in -> C_out, weights at WEIGHT_BASE + w_off in the
    blocked layout of scripts/mm_ref.py (pack_weights). Tiles of tile_h full rows
    (T = tile_h * W <= 256 tokens); weight chunks of tile_c output channels in pages
    w_page (+1 when there are several chunks); requant shift S and zero point zp."""
    T = tile_h * W
    assert H % tile_h == 0 and 0 < T <= 256, "tiles of full rows, at most 256 tokens"
    assert C_in % 32 == 0 and C_in <= 4064 and tile_c % 32 == 0 and C_out % tile_c == 0
    assert T * C_in <= PAGE_BYTES and T * tile_c <= PAGE_BYTES, "token / output tile > 64 KB"
    big = tile_c * (C_in + 6) > PAGE_BYTES                 # two-page chunk: w_page and w_page + 1
    assert tile_c * (C_in + 6) <= CHUNK_MAX, "weight chunk > two pages"
    assert 0 <= S < 32 and -128 <= zp < 128 and engine == 1, "MATMUL runs on engine 1"
    if flags & (F_KEEP_ON_CHIP | F_IN_FROM_PAGE):
        assert tile_c == C_out, "on-chip chaining needs a single weight chunk"
    single = tile_h == H
    pages = [in_page, out_page] if single else [in_page, in_page + 1, out_page, out_page + 1]
    pages += [w_page + i for i in range((1 if tile_c == C_out else 2) * (2 if big else 1))]
    assert len(set(pages)) == len(pages) and all(p in PAGES for p in pages), f"pages {pages}"
    return pack(type="MATMUL", flags=flags, H=H, W=W, C_in=C_in, C_out=C_out,
                heads=zp & 0xFF, sr_ratio=S, tile_h=tile_h, tile_w=W, tile_c=tile_c,
                in_page_base=in_page, engine=engine, out_page_base=out_page, in2_page=w_page,
                in_off=in_off, w_off=w_off, out_off=out_off)


def dw_layer(H, W, C, tile_h, tile_w, in_page, out_page, w_page, S, zp, flags=0,
             in_off=0, w_off=0, out_off=0, engine=1):
    """DWCONV 3 x 3, padding 1, on an H x W x C tensor: weights (scripts/mm_ref.py
    pack_dw_weights, 15 * C bytes) at WEIGHT_BASE + w_off, loaded once into w_page.
    Each tile is loaded with a one-pixel halo: (tile_h + 2) x (tile_w + 2) x C <= 64 KB."""
    assert H % tile_h == 0 and W % tile_w == 0 and C % 16 == 0 and engine == 1
    assert (tile_h + 2) * (tile_w + 2) * C <= PAGE_BYTES, "halo frame > 64 KB"
    assert tile_w <= 254 and tile_h <= 255 and 15 * C <= 32768
    assert not flags & F_IN_FROM_PAGE, "DWCONV loads its input with halos from DDR"
    single = tile_h == H and tile_w == W
    pages = [in_page, out_page, w_page] if single else [in_page, in_page + 1, out_page, out_page + 1, w_page]
    assert len(set(pages)) == len(pages) and all(p in PAGES for p in pages), f"pages {pages}"
    return pack(type="DWCONV", flags=flags, H=H, W=W, C_in=C, C_out=C,
                heads=zp & 0xFF, sr_ratio=S, tile_h=tile_h, tile_w=tile_w, tile_c=C,
                in_page_base=in_page, engine=engine, out_page_base=out_page, in2_page=w_page,
                in_off=in_off, w_off=w_off, out_off=out_off)


def ln_layer(H, W, C, tile_h, tile_w, in_page, out_page, S, zp=0, flags=0, w_page=0,
             in_off=0, w_off=0, out_off=0, engine=0):
    """LAYERNORM over C channels per pixel (token), element-wise tiling: parameters
    (scripts/int_ops.py pack_ln_params, 16 + 6 * C bytes) at WEIGHT_BASE + w_off,
    loaded once into w_page (0 = page 12)."""
    assert H % tile_h == 0 and W % tile_w == 0 and C % 16 == 0 and 0 < C <= 256 and engine == 0
    assert tile_h * tile_w * C <= PAGE_BYTES and 0 <= S < 32 and -128 <= zp < 128
    return pack(type="LAYERNORM", flags=flags, H=H, W=W, C_in=C, C_out=C,
                heads=zp & 0xFF, sr_ratio=S, tile_h=tile_h, tile_w=tile_w, tile_c=C,
                in_page_base=in_page, engine=engine, out_page_base=out_page, in2_page=w_page,
                in_off=in_off, w_off=w_off, out_off=out_off)


def lut_layer(H, W, C, tile_h, tile_w, tile_c, in_page, out_page, flags=0, w_page=0,
              in_off=0, w_off=0, out_off=0, engine=0):
    """LUT: y = table[x + 128], the 256-byte table (int_ops.pack_lut) at WEIGHT_BASE + w_off."""
    assert engine == 0 and tile_h * tile_w * tile_c <= PAGE_BYTES
    return pack(type="LUT", flags=flags, H=H, W=W, C_in=C, C_out=C, tile_h=tile_h, tile_w=tile_w,
                tile_c=tile_c, in_page_base=in_page, engine=engine, out_page_base=out_page,
                in2_page=w_page, in_off=in_off, w_off=w_off, out_off=out_off)


def attn_layer(N, T, C, M, in_page, out_page, w_page, flags=0, in_off=0, kv_off=0, w_off=0,
               out_off=0, engine=1):
    """ATTN: N query tokens (C channels, heads of 32) against M keys; Q at in_off, K at
    kv_off (4 KB aligned; IN2_BASE_OUT: from OUT_ADDR) with V right after it (M * C bytes),
    one 272-byte parameter block per head at WEIGHT_BASE + w_off (int_ops.pack_attn_params),
    ctx at out_off. Tiles of T tokens (the token stream as N / T rows of T), all heads at once.
    K | V in w_page (and + 1 above 64 KB), parameters in w_page + 2."""
    assert N % T == 0 and T <= 256 and C % 32 == 0 and C <= 256 and M % 16 == 0 and 16 <= M <= 256
    assert T * M // 16 <= 2048 and T * C <= 65520 and kv_off % 4096 == 0 and engine == 1
    assert not flags & (F_KEEP_ON_CHIP | F_IN_FROM_PAGE)
    single = N == T
    pages = [in_page, out_page] if single else [in_page, in_page + 1, out_page, out_page + 1]
    pages += [w_page, w_page + 2] + ([w_page + 1] if 2 * M * C > PAGE_BYTES else [])
    assert len(set(pages)) == len(pages) and all(p in PAGES for p in pages), f"pages {pages}"
    k4 = kv_off // 4096
    return pack(type="ATTN", flags=flags, H=N // T, W=T, C_in=C, C_out=C, heads=k4 & 0xFF,
                sr_ratio=k4 >> 8, tile_h=1, tile_w=T, tile_c=M, in_page_base=in_page, engine=engine,
                out_page_base=out_page, in2_page=w_page, in_off=in_off, w_off=w_off, out_off=out_off)


def conv_band(tile_h, Wo, C, k, s):
    """Bytes of the input rows one CONV tile needs."""
    return ((tile_h - 1) * s + k) * Wo * s * C


def conv_layer(Ho, Wo, C, k, s, pad, C_out, tile_h, tile_c, in_page, out_page, w_page, S, flags=0,
               in_off=0, w_off=0, out_off=0, engine=1):
    """CONV: k x k, stride s, padding pad (0 / 1) on an (Ho*s) x (Wo*s) x C input, as MATMUL
    on patches (K = k*k*C, order ky, kx, c), weights (mm_ref.pack_weights, K inputs) at w_off.
    A tile loads the band of (tile_h - 1) s + k input rows (<= 64 KB). A chunk of more than
    64 KB (32 x (2048 + 6) bytes) uses w_page and w_page + 1 (the next one w_page + 2 and + 3)."""
    K = k * k * C
    T = tile_h * Wo
    assert C % 32 == 0 and C <= 256 and Ho % tile_h == 0 and 0 < T <= 256 and Wo <= 255
    assert conv_band(tile_h, Wo, C, k, s) <= PAGE_BYTES and Wo * s * C <= 32768
    assert k <= 8 and s in (1, 2, 4, 8) and pad in (0, 1) and (not pad or k >= 2)
    assert tile_c % 32 == 0 and C_out % tile_c == 0 and T * tile_c <= PAGE_BYTES and engine == 1
    chunk = tile_c * (K + 6)
    assert chunk <= CHUNK_MAX
    single = tile_h == Ho
    pages = [in_page, out_page] if single else [in_page, in_page + 1, out_page, out_page + 1]
    pages += [w_page + i for i in range((1 if tile_c == C_out else 2) * (2 if chunk > PAGE_BYTES else 1))]
    assert len(set(pages)) == len(pages) and all(p in PAGES for p in pages), f"pages {pages}"
    return pack(type="CONV", flags=flags | (F_PAD1 if pad else 0), H=Ho, W=Wo, C_in=K, C_out=C_out,
                heads=k | (s << 4), sr_ratio=S, tile_h=tile_h, tile_w=C, tile_c=tile_c,
                in_page_base=in_page, engine=engine, out_page_base=out_page, in2_page=w_page,
                in_off=in_off, w_off=w_off, out_off=out_off)


def up_layer(H, W, C, f, tile_h, tile_c, in_page, out_page, flags=0, in_off=0, out_off=0, engine=0):
    """UPSAMPLE: bilinear x f of an H x W x C tensor, tiles of tile_h output rows and tile_c
    channels; a tile needs ceil((tile_h - 1) / f) + 2 input rows."""
    assert f in (2, 4, 8) and (H * f) % tile_h == 0 and W <= 255 and H <= 256
    assert C % tile_c == 0 and tile_c % 16 == 0 and tile_h * W * f * tile_c <= PAGE_BYTES
    assert ((tile_h + f - 2) // f + 2) * W * tile_c <= PAGE_BYTES and engine == 0
    single = tile_h == H * f
    pages = [in_page, out_page] if single else [in_page, in_page + 1, out_page, out_page + 1]
    assert len(set(pages)) == len(pages) and all(p in PAGES for p in pages), f"pages {pages}"
    return pack(type="UPSAMPLE", flags=flags, H=H, W=W, C_in=C, C_out=C, heads=f, tile_h=tile_h,
                tile_w=W * f, tile_c=tile_c, in_page_base=in_page, engine=engine, out_page_base=out_page,
                in_off=in_off, out_off=out_off)


def upadd_layer(H, W, C, tile_h, in_page, in2_page, out_page, ma, mb, S, relu, flags=0, in_off=0,
                in2_off=0, out_off=0):
    """UPADD: up2(a) ma + b mb (int_ops.upadd_ref); a = H x W x C, b and the output 2H x 2W x C,
    tiles of tile_h output rows, all channels. F_IN_FROM_PAGE: b is READY in in2_page (+ t%2)."""
    out = tile_h * 2 * W * C
    assert (2 * H) % tile_h == 0 and W <= 255 and H <= 256 and C % 16 == 0 and C <= 256 and out <= PAGE_BYTES
    assert (tile_h // 2 + 2) * W * C <= PAGE_BYTES and in2_off % 4096 == 0
    assert -128 <= ma < 128 and -128 <= mb < 128 and 0 <= S < 32
    n = 1 if tile_h == 2 * H else 2
    pages = [p + i for p in (in_page, in2_page, out_page) for i in range(n)]
    assert len(set(pages)) == len(pages) and all(p in PAGES for p in pages), f"pages {pages}"
    k4 = in2_off >> 12
    return pack(type="UPADD", flags=flags, H=H, W=W, C_in=C, C_out=C, heads=k4 & 0xFF, sr_ratio=k4 >> 8,
                tile_h=tile_h, tile_w=2 * W, tile_c=C, in_page_base=in_page, engine=0, out_page_base=out_page,
                in2_page=in2_page, in_off=in_off, out_off=out_off,
                w_off=(int(relu) << 21) | (S << 16) | ((mb & 0xFF) << 8) | (ma & 0xFF))


def add_arg(ma, mb, s, zp):
    """eng_arg for ADD: y = sat8(((a * ma + b * mb + round) >>> s) + zp), ma / mb signed 8-bit."""
    assert -128 <= ma < 128 and -128 <= mb < 128 and 0 <= s < 32 and -128 <= zp < 128
    return ((zp & 0xFF) << 24) | (s << 16) | ((mb & 0xFF) << 8) | (ma & 0xFF)


def requant_arg(m, s, zp):
    """eng_arg for REQUANT: y = sat8(((x * m + round) >>> s) + zp)."""
    assert -32768 <= m < 32768 and 0 <= s < 32 and -128 <= zp < 128
    return ((zp & 0xFF) << 24) | (s << 16) | (m & 0xFFFF)


PROGRAMS = {
    # 0: LOAD -> COMPUTE(copy) -> STORE, one 4 KB page
    0x0: [copy_layer(16, 256, 1, 16, 256, 0, 0, last=True)],
    # 1: multi-tile ping-pong (two pages in, two pages out)
    0x1: [copy_layer(16, 256, 1, 16, 256, 0, 0),
          copy_layer(16, 256, 1, 16, 256, 1, 1, in_off=0x1000, out_off=0x1000, last=True)],
    # 2: multi-tile 2D: 128 x 512 bytes in 16 tiles of 64 x 64 (strided rows), ping-pong pages
    0x2: [layer("TEST_COPY", 128, 512, 1, 64, 64, 0, 8, F_LAST)],
    # 3..5: element-wise engine ops on one 4 KB page
    0x3: [copy_layer(16, 256, 1, 16, 256, 0, 0, last=True, op="RELU")],
    0x4: [copy_layer(16, 256, 1, 16, 256, 0, 0, last=True, op="GELU")],
    0x5: [copy_layer(16, 256, 1, 16, 256, 0, 0, last=True, op="REQUANT", arg=requant_arg(3, 2, -5))],
    # 6: fused on-chip, one 4 KB tile: REQUANT -> GELU -> REQUANT, 1 LOAD + 1 STORE
    0x6: [layer("REQUANT", 16, 256, 1, 16, 256, 0, 8, F_KEEP_ON_CHIP, arg=requant_arg(3, 2, -5)),
          layer("GELU",    16, 256, 1, 16, 256, 8, 1, F_IN_FROM_PAGE | F_KEEP_ON_CHIP),
          layer("REQUANT", 16, 256, 1, 16, 256, 1, 9, F_IN_FROM_PAGE | F_LAST, arg=requant_arg(2, 1, 3))],
    # 7: chained through DDR: RELU -> OUT+0, then GELU reads OUT+0 -> OUT+0x1000
    0x7: [layer("RELU", 16, 256, 1, 16, 256, 0, 8),
          layer("GELU", 16, 256, 1, 16, 256, 0, 8, F_IN_BASE_OUT | F_LAST, out_off=0x1000)],
    # 8: GELU on 64 KB (16 x 16 x 256) in 16 tiles of 4 KB, one start
    0x8: [layer("GELU", 16, 16, 256, 1, 16, 0, 8, F_LAST)],
    # 9: 64 KB REQUANT -> GELU chained through DDR, multi-tile: result at OUT+0x10000
    0x9: [layer("REQUANT", 16, 16, 256, 1, 16, 0, 8, arg=requant_arg(3, 2, -5)),
          layer("GELU",    16, 16, 256, 1, 16, 0, 8, F_IN_BASE_OUT | F_LAST, out_off=0x10000)],
    # 10: residual block on 64 KB, one start: y = x + GELU(REQUANT(x))
    #     REQUANT -> OUT+0, GELU -> OUT+0x10000, ADD(OUT+0x10000, x = FRAME+0) -> OUT+0x20000
    0xA: [layer("REQUANT", 16, 16, 256, 1, 16, 0, 8, arg=requant_arg(3, 2, -5)),
          layer("GELU",    16, 16, 256, 1, 16, 0, 8, F_IN_BASE_OUT, out_off=0x10000),
          layer("ADD",     16, 16, 256, 1, 16, 0, 8, F_IN_BASE_OUT | F_LAST, in_off=0x10000,
                in2_off=0, out_off=0x20000, arg=add_arg(1, 1, 0, 0))],
    # 11: ARGMAX over 32 classes on a 32 x 32 map (32 KB), 8 tiles -> 1 KB class map
    0xB: [layer("ARGMAX", 32, 32, 32, 4, 32, 0, 8, F_LAST)],
    # phase 3: two engines from one start (result of both = program 9's, at OUT+0)
    # 12: pipelined across engines, 64 KB in 16 tiles: lane 0 REQUANT leaves tile t
    #     in page 4 + t%2 (KEEP_ON_CHIP, CONCURRENT), lane 1 GELU takes it from
    #     there (IN_FROM_PAGE) and stores it: 1 LOAD + 1 STORE per tile
    0xC: [layer("REQUANT", 16, 16, 256, 1, 16, 0, 4, F_KEEP_ON_CHIP | F_CONCURRENT,
                arg=requant_arg(3, 2, -5), engine=0),
          layer("GELU",    16, 16, 256, 1, 16, 4, 8, F_IN_FROM_PAGE | F_LAST, engine=1)],
    # 13: two independent 32 KB halves, one per engine, each REQUANT -> GELU on-chip;
    #     the two engines compute at the same time (PERF_BOTH)
    0xD: [layer("REQUANT", 8, 16, 256, 8, 16, 0, 4, F_KEEP_ON_CHIP | F_CONCURRENT,
                arg=requant_arg(3, 2, -5), engine=0),
          layer("REQUANT", 8, 16, 256, 8, 16, 1, 5, F_KEEP_ON_CHIP | F_CONCURRENT, in_off=0x8000,
                arg=requant_arg(3, 2, -5), engine=1),
          layer("GELU",    8, 16, 256, 8, 16, 4, 8, F_IN_FROM_PAGE | F_CONCURRENT, engine=0),
          layer("GELU",    8, 16, 256, 8, 16, 5, 9, F_IN_FROM_PAGE | F_LAST, out_off=0x8000, engine=1)],
    # 0xE (phase 4.2): a real SegFormer-B0 layer, stage 1 block 0 Mix-FFN FC1 (32 -> 128) on
    #     128 x 128 tokens (512 x 512 input), INT8 per-channel, scripts/export_layer.py; the
    #     software sets WEIGHT_BASE to the exported weights. S = 23 comes from that export.
    #     phase 4.3: then the depthwise 3 x 3 conv after it (128 ch, through DDR: FC1 result
    #     at OUT + 0, DWCONV result at OUT + 2 MB, its weights at WEIGHT_BASE + 8 KB, S = 21)
    0xE: [mm_layer(128, 128, 32, 128, 2, 128, 0, 8, 12, S=23, zp=0),
          dw_layer(128, 128, 128, 8, 16, 0, 8, 12, S=21, zp=0, flags=F_IN_BASE_OUT | F_LAST,
                   w_off=0x2000, out_off=0x200000)],
    # 0xF: full SegFormer-B0 (TBD) -> empty for now
    # 16..31: free directory slots for programs written at run time
}


def field(word, name):
    for n, lsb, width in FIELDS:
        if n == name:
            return (word >> lsb) & ((1 << width) - 1)
    raise KeyError(name)


def check_program(p, layers):
    """A multi-tile KEEP_ON_CHIP producer stops at tile 2 unless a consumer runs at the
    same time: it needs CONCURRENT and a later IN_FROM_PAGE layer on another engine
    reading its output pages (otherwise only the watchdog would end the run)."""
    for i, d in enumerate(layers):
        f = field(d, "flags")
        single = field(d, "tile_h") == field(d, "H") and field(d, "tile_w") == field(d, "W")
        if f & F_KEEP_ON_CHIP and not single:
            assert f & F_CONCURRENT, f"program {p} layer {i}: multi-tile KEEP_ON_CHIP needs CONCURRENT"
            out = field(d, "out_page_base")
            assert any(field(c, "flags") & F_IN_FROM_PAGE and field(c, "in_page_base") == out and
                       field(c, "engine") != field(d, "engine") for c in layers[i + 1:]), \
                f"program {p} layer {i}: no consumer on another engine reads pages {out} / {out + 1}"


def build():
    rom = [0] * DEPTH
    nxt = DIR_WORDS
    for p in range(DIR_WORDS):
        layers = PROGRAMS.get(p)
        if not layers:
            rom[p] = EMPTY
            continue
        check_program(p, layers)
        rom[p] = nxt
        for d in layers:
            assert nxt < EMPTY, "descriptor ROM full"
            rom[nxt] = d
            nxt += 1
    return rom


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-o", "--out", default=Path(__file__).resolve().parent.parent / "rtl/mem/desc_rom.mem")
    a = ap.parse_args()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    rom = build()
    out.write_text("".join(f"{w:064x}\n" for w in rom))
    print(f"wrote {out}")
    # same contents for the Block Memory Generator ROM (desc_rom IP)
    coe = out.with_suffix(".coe")
    coe.write_text("memory_initialization_radix=16;\nmemory_initialization_vector=\n"
                   + ",\n".join(f"{w:064x}" for w in rom) + ";\n")
    print(f"wrote {coe}")


if __name__ == "__main__":
    main()
