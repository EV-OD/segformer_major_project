#!/usr/bin/env python3
"""Tables of the book from the real program: ch/gen_layers.tex, ch/gen_stats.tex.
Needs sim/frame_vectors/desc.mem and build/sims/{gen,frame}.log (scripts/run_sims.sh)."""
import re, sys
from collections import OrderedDict
from pathlib import Path
R = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(R / "scripts"))
import gen_desc_rom as gd
T = {v: k for k, v in gd.TYPES.items()}
D = [int(x, 16) for x in (R / "sim/frame_vectors/desc.mem").read_text().split()]
N = [l.split()[1] for l in (R / "build/sims/gen.log").read_text().splitlines() if re.match(r" *\d+ \S+ +[A-Z]+ +eng", l)]
C = {int(m[1]): int(m[2]) for m in re.finditer(r"layer +(\d+) +\S+ +\d+ +words +(\d+) +cycles", (R / "build/sims/frame.log").read_text())}
assert len(D) == len(N) == 137
L, tiles_all, stage, keep = [], 0, OrderedDict(), 0
for i, d in enumerate(D):
    f = {n: (d >> l) & ((1 << w) - 1) for n, l, w in gd.FIELDS}; o = T[f["type"]]
    k = bool(f["flags"] & 4); keep += k
    if o in ("MATMUL", "CONV"): n = f["H"] // f["tile_h"] * (f["C_out"] // f["tile_c"]); tl = f"{f['tile_h']} rows"
    elif o == "UPADD": n = 2 * f["H"] // f["tile_h"]; tl = f"{f['tile_h']} out rows"
    elif o == "DWCONV" or (o == "LUT"): n = (f["H"] // f["tile_h"]) * (f["W"] // f["tile_w"]); tl = f"{f['tile_h']}\\by{f['tile_w']}"
    else: n = (f["H"] // f["tile_h"]) * max(1, f["W"] // f["tile_w"]); tl = f"{f['tile_h']} rows"
    tl = re.sub(r"^1 (out )?rows$", r"1 \1row", tl)
    tiles_all += n
    cy = C.get(i + 1)
    s = N[i].split(".")[0]; stage[s] = stage.get(s, 0) + (cy or 0)
    L.append(f"{i+1} & \\code{{{N[i].replace('_', chr(92)+'_')}}} & {o.lower() if 0 else o} & {f['engine']} & {f['H']}\\by{f['W']} & {f['C_in']}$\\to${f['C_out']} & {tl} & {n} & "
             + ("on chip" if k else f"{cy:,}") + r" \\")
(R / "docs/book/ch/gen_layers.tex").write_text("\n".join(L) + "\n")
tot = sum(C.values()); print("pairs", keep, "tiles", tiles_all, "cycles", tot, {k: (v, round(100 * v / tot, 1)) for k, v in stage.items()})
print("frame.log checks", len(C))
