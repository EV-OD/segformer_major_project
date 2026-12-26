#!/usr/bin/env python3
"""Per-layer performance: measured cycles against the array and DDR lower bounds.

    python3 scripts/perf_model.py build/uart_57.log

Reads the program from data/frame/blob.bin (no PyTorch needed) and the per-layer
cycles of simple_test group 29 ("L n cycles") from a UART log. A layer without a
measurement is chained into the next one, whose time covers both. Per layer:
MACs, bytes read from / written to DDR by the current tiling (weight chunks are
re-read for every token tile when a layer has several), and three lower bounds in
cycles: engine 1 at 1024 MAC/cycle (phase 7.1), DDR reads at 32 B/cycle (two ports, phase 8.1), writes at 16.
"""
import re
import struct
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gen_desc_rom import TYPES, field  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
MHZ = 166.665
OPS = {TYPES[n]: n for n in ("RELU", "ADD", "ARGMAX", "MATMUL", "DWCONV", "LAYERNORM", "LUT", "ATTN", "CONV", "UPSAMPLE", "UPADD")}
KEEP, FROM = 4, 8               # flags: output stays on chip, input is on chip


def analyse(d):
    f = lambda n: field(d, n)
    op = OPS[f("type")]
    H, W, ci, co, th, tw, tc = (f(n) for n in ("H", "W", "C_in", "C_out", "tile_h", "tile_w", "tile_c"))
    N = H * W
    mac, rd, wr = 0, N * ci, N * co
    if op in ("MATMUL", "CONV"):
        mac = N * ci * co
        nt, nc = H // th, co // tc
        rd = N * ci * nc + co * (ci + 6)               # tokens once per weight chunk, weights once
        if op == "CONV":                               # bands of input rows (tile_w = C, heads = k | s << 4)
            k, s = f("heads") & 15, f("heads") >> 4
            rd = nt * ((th - 1) * s + k) * W * s * tw * nc + co * (ci + 6)
    elif op == "ATTN":
        mac = 2 * N * tc * ci
        rd = N * ci + 2 * tc * ci
    elif op == "DWCONV":
        mac = 9 * N * ci
        rd = (H // th) * (W // tw) * (th + 2) * (tw + 2) * ci
    elif op == "ADD":
        rd *= 2
    elif op == "UPSAMPLE":
        fac = f("heads")
        wr = N * fac * fac * ci
        rows = (th + fac - 2) // fac + 2
        rd = (H * fac // th) * rows * W * ci
    elif op == "UPADD":
        a, wr = (2 * H // th) * (th // 2 + 2) * W * ci, 4 * N * ci
        rd = a if f("flags") & FROM else a + wr
    if f("flags") & FROM and op != "UPADD":
        rd = rd - N * ci
    if f("flags") & KEEP:
        wr = 0
    return op, mac, rd, wr


def main():
    blob = (ROOT / "data/frame/blob.bin").read_bytes()
    h = struct.unpack("<16I", blob[:64])
    names = [l.split()[1] for l in (ROOT / "data/frame/layers.txt").read_text().splitlines()]
    descs = [int.from_bytes(blob[h[4] + 32 * i:h[4] + 32 * i + 32], "little") for i in range(h[2])]
    meas = {}
    if len(sys.argv) > 1:
        for m in re.finditer(r"^\s*L (\d+) (\d+)", Path(sys.argv[1]).read_text(errors="ignore"), re.M):
            meas[int(m[1])] = int(m[2])
    tot = defaultdict(lambda: [0] * 7)
    print("  # layer          op           MMAC   rd KB   wr KB   array     rd     wr |  meas  bound%")
    for i, d in enumerate(descs, 1):
        op, mac, rd, wr = analyse(d)
        a = mac / (1024 if op != "DWCONV" else 144)
        r, w = rd / 32, wr / 16          # two DDR read ports since phase 8.1
        c = meas.get(i, 0)
        b = max(a, r, w)
        print(f"{i:3d} {names[i-1]:14s} {op:9s} {mac/1e6:8.1f} {rd/1024:7.0f} {wr/1024:7.0f} "
              f"{a/1e3:7.0f} {r/1e3:6.0f} {w/1e3:6.0f} | {c/1e3:6.0f}  {100*b/c if c else 0:4.0f}")
        for k in (op, "TOTAL"):
            for j, x in enumerate((1, mac, rd, wr, a, b, c)):
                tot[k][j] += x
    ms = lambda c: c / MHZ / 1e3
    print("\nop         n     GMAC   rd MB   wr MB  array ms  bound ms  measured ms")
    for k, (n, mac, rd, wr, a, b, c) in tot.items():
        print(f"{k:9s} {n:3d} {mac/1e9:8.3f} {rd/1e6:7.1f} {wr/1e6:7.1f} {ms(a):9.1f} {ms(b):9.1f} {ms(c):9.1f}")


if __name__ == "__main__":
    main()
