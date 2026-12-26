#!/usr/bin/env python3
"""Cycles of the simulated frame (build/sims/frame.log) against each layer's limits (engine, DDR read at
32 B/cycle, DDR write at 16 B/cycle): scripts/sim_breakdown.py [frame.log]. A chained pair is one entry."""
import re, sys
from collections import defaultdict
from pathlib import Path
R = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(R / "scripts"))
from gen_desc_rom import field                                                  # noqa: E402
from perf_model import analyse                                                  # noqa: E402
import seg_program as sp                                                        # noqa: E402
args = [a for a in sys.argv[1:] if a != "-v"]
log = Path(args[0] if args else R / "build/sims/frame.log").read_text(errors="ignore")
cyc = {int(m[1]): (m[2], int(m[3])) for m in re.finditer(r"ok +layer +(\d+) +(\S+) +\d+ +words +(\d+)", log)}
names = [l.split()[1] for l in (R / "build/sims/gen.log").read_text().splitlines() if re.match(r" *\d+ \S+ +[A-Z]+ +eng", l)]
descs = [int(x, 16) for x in (R / "sim/frame_vectors/desc.mem").read_text().split()]
acc, rows = [0, 0, 0, 0], []
for i, d in enumerate(descs, 1):
    op, mac, rd, wr = analyse(d)
    f = lambda n: field(d, n)
    th, W, tc, ci, co = f("tile_h"), f("W"), f("tile_c"), f("C_in"), f("C_out")
    n = f("H") * W
    e1 = e0 = 0
    if op in ("MATMUL", "CONV"):
        e1 = (f("H") // th) * (co // tc) * sp.mm_cycles(th * W, ci, tc)
    elif op == "ATTN":
        mp = (tc // 16 + 1) // 2
        e1 = f("H") * (ci // 32 * (2 * mp * max(W, 39) + 40) + sp.ENG_OVH)
    elif op == "DWCONV":
        e1 = (f("H") // th) * (W // f("tile_w")) * (sp.dw_cycles(th, f("tile_w"), ci) + sp.ENG_OVH)
    else:
        fac = 4 if op == "UPADD" else 1
        e0 = fac * n * ci / 16
    acc = [a + b for a, b in zip(acc, (e1, e0, rd / 32, wr / 16))]
    if i in cyc and cyc[i][1] > 0 and not (f("flags") & 4):
        rows.append((names[i - 1] if i <= len(names) else str(i), i, op, cyc[i][1], *acc))
        acc = [0, 0, 0, 0]
print(f"{'layer':16s}{'cycles':>8s}{'limit':>8s}{'lost':>8s} | {'eng1':>7s}{'eng0':>7s}{'read':>7s}{'write':>7s}")
g = defaultdict(lambda: [0] * 7)
for nm, i, op, c, *a in rows:
    k = re.sub(r"^s\d\.(b\d\.)?", "", nm)
    for q in (k, "TOTAL"):
        for j, x in enumerate((c, max(a), c - max(a), *a)):
            g[q][j] += x
for k, v in sorted(g.items(), key=lambda t: -t[1][2]):
    print(f"{k:16s}" + "".join(f"{x / 1e3:8.0f}" for x in v[:3]) + " | " + "".join(f"{x / 1e3:7.0f}" for x in v[3:]))
if "-v" in sys.argv:
    for nm, i, op, c, *a in sorted(rows, key=lambda r: -(r[3] - max(r[4:]))):
        print(f"{i:3d} {nm:14s}{op:9s}{c:8d}{max(a):9.0f}{c - max(a):8.0f} | " + " ".join(f"{x:8.0f}" for x in a))
