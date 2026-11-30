#!/usr/bin/env python3
"""Generate the Layer Descriptor ROM (rtl/mem/desc_rom.mem).

ROM layout (256-bit words, 256 deep):
  words 0..15 : program directory, word p [7:0] = first descriptor of PROG_SEL p
  words 16..  : descriptors, layout in docs/ARCHITECTURE.md §6.3
A program ends at the descriptor with flags.last set. Unused directory entries
point at word 255, which stays zero (type 0) -> the CU reports "empty descriptor".

Phase 1 programs are single-tile test layers (TEST_COPY and the element-wise
engine ops RELU / GELU / REQUANT); later this script walks the PyTorch SegFormer-B0 model.
For element-wise ops the w_off field carries the engine argument (eng_arg).
"""
import argparse
from pathlib import Path

DEPTH = 256
DIR_WORDS = 16
EMPTY = DEPTH - 1

TYPES = {
    "NONE": 0x00, "PATCH_EMB": 0x01, "LN": 0x02, "QKV": 0x03, "SR_CONV": 0x04,
    "ATTN": 0x05, "PROJ": 0x06, "FC1": 0x07, "DWCONV": 0x08, "FC2": 0x09,
    "ADD": 0x0A, "DEC_MLP": 0x0B, "UPSAMPLE": 0x0C, "ARGMAX": 0x0D,
    # element-wise engine ops (implemented in rtl/seg_accel_engine.v)
    "RELU": 0x10, "GELU": 0x11, "REQUANT": 0x12, "TEST_COPY": 0xF0,
}
F_LAST, F_RESIDUAL, F_KEEP_ON_CHIP, F_GELU = 1 << 0, 1 << 1, 1 << 2, 1 << 3

# (name, lsb, width)
FIELDS = [
    ("type", 0, 8), ("flags", 8, 8), ("H", 16, 16), ("W", 32, 16),
    ("C_in", 48, 16), ("C_out", 64, 16), ("heads", 80, 8), ("sr_ratio", 88, 8),
    ("tile_h", 96, 16), ("tile_w", 112, 16), ("tile_c", 128, 16),
    ("in_page_base", 144, 8), ("out_page_base", 152, 8),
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
    # 2: 2D strided cut-out: 64x64 tile out of a 512-wide map
    0x2: [copy_layer(512, 512, 1, 64, 64, 0, 0, last=True)],
    # 3..5: element-wise engine ops on one 4 KB page
    0x3: [copy_layer(16, 256, 1, 16, 256, 0, 0, last=True, op="RELU")],
    0x4: [copy_layer(16, 256, 1, 16, 256, 0, 0, last=True, op="GELU")],
    0x5: [copy_layer(16, 256, 1, 16, 256, 0, 0, last=True, op="REQUANT", arg=requant_arg(3, 2, -5))],
    # 0xE: one real layer vs PyTorch (TBD), 0xF: full SegFormer-B0 (TBD) -> empty for now
}


def build():
    rom = [0] * DEPTH
    nxt = DIR_WORDS
    for p in range(DIR_WORDS):
        layers = PROGRAMS.get(p)
        if not layers:
            rom[p] = EMPTY
            continue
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
