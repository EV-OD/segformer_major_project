#!/usr/bin/env python3
"""The experiments behind the answers in the book.

    .venv/bin/python docs/book/lab/lab.py 5       experiment of chapter 5 (1 to 11, 13, 14)
    .venv/bin/python docs/book/lab/lab.py math    the examples of the maths appendix
    .venv/bin/python docs/book/lab/lab.py all     all of them, a few seconds
    .venv/bin/python docs/book/lab/lab.py hw      three runs of the real RTL in Verilator, under a minute
    .venv/bin/python docs/book/lab/lab.py write   all and hw, output into lab/*.txt (printed in the book)

Uses the project's own reference functions (scripts/int_ops.py) and the real program (program.mem, a copy
of sim/frame_vectors/desc.mem). No board needed. 10 and 13 also read data/frame/blob.bin. hw needs Verilator and sim/frame_vectors.
"""
import contextlib, io as _io, math, re, struct, subprocess, sys
from pathlib import Path
import numpy as np
LAB = Path(__file__).resolve().parent; ROOT = LAB.parents[2]; sys.path.insert(0, str(ROOT / "scripts"))
import int_ops as io, gen_desc_rom as gd, mm_ref                                         # noqa: E402
from perf_model import analyse                                                   # noqa: E402
PROG = [int(x, 16) for x in (LAB / "program.mem").read_text().split()]
F = lambda n, name: gd.field(PROG[n - 1], name)                                  # field of layer n (from 1)
ROWS = [[c.strip(" \\") for c in l.split("&")] for l in (LAB.parent / "ch/gen_layers.tex").read_text().splitlines()]
NAME = [re.sub(r"code\{(.*)\}", r"\1", r[1]).replace("\\", "") for r in ROWS]
CYC = [0 if "chip" in r[-1] else int(r[-1].replace(",", "")) for r in ROWS]
FLAGS = ["LAST", "IN2_BASE_OUT", "KEEP_ON_CHIP", "IN_FROM_PAGE", "IN_BASE_OUT", "CONCURRENT", "PAD1"]
flags = lambda n: " ".join(f for b, f in enumerate(FLAGS) if F(n, "flags") >> b & 1)
MHZ, MACS = 166.665, 3.605e9


def pipeline(n, load, comp, store):
    """n tiles through load, compute, store; two pages before and two after the engine."""
    L, C, S = [0] * n, [0] * n, [0] * n                                          # end times
    for t in range(n):
        L[t] = max(L[t-1] if t else 0, C[t-2] if t > 1 else 0) + load            # the page of tile t-2 is free
        C[t] = max(L[t], C[t-1] if t else 0, S[t-2] if t > 1 else 0) + comp
        S[t] = max(C[t], S[t-1] if t else 0) + store
    return S[-1]


def ch1():
    print("multipliers   best possible time    frames per second")
    for n in (100, 256, 650, 1024):
        ms = MACS / n / MHZ / 1e3
        print(f"{n:11d} {ms:16.1f} ms {1e3 / ms:17.1f}")
    print()
    for i, g in enumerate((128, 64, 32, 16)): print(f"stage {i+1}: {g:3d} x {g:3d} = {g*g:5d} tokens")


def ch2():
    s = 0.05
    for x in (1.37, 6.35, 7.0):
        q = int(io.sat8(np.array(round(x / s))))
        print(f"store {x:5.2f}: {round(x / s):4d} -> kept as {q:4d} -> reads back as {q * s:.2f}")
    p = (14000 + 320) * 31038
    print(f"\nproduct {p}")
    print(f"with rounding    : {int(io.requant_ref(14320, 31038, 23))}\nwithout rounding : {p >> 23}      exact: {p / 2**23:.2f}")
    print(f"\nINT8 inputs: {2**8}     32-bit float patterns: {2**32:,}")


def ch3():
    print("two pages in, two pages out; load 3, compute 4, store 2 units")
    print("tile   load      compute   store")
    L, C, S = [], [], []
    for t in range(12):
        a = max(L[t-1] if t else 0, C[t-2] if t > 1 else 0); L.append(a + 3)
        b = max(L[t], C[t-1] if t else 0, S[t-2] if t > 1 else 0); C.append(b + 4)
        c = max(C[t], S[t-1] if t else 0); S.append(c + 2)
        if t >= 7: print(f"{t:4d}   {a:2d} to {a+3:2d}  {b:2d} to {b+4:2d}  {c:2d} to {c+2:2d}" + ("   <- look at this row" if t == 9 else ""))


def ch4():
    for n in (12, 13):
        w = [(PROG[n - 1] >> 32 * i) & 0xffffffff for i in range(8)]
        print(f"layer {n} {NAME[n-1]:10s} word 0 = {w[0]:08x}   word 4 = {w[4]:08x}")
        print(f"   engine {F(n,'engine')}, input page {F(n,'in_page_base')}, output page {F(n,'out_page_base')}")
        print(f"   flags 0x{F(n,'flags'):02x} = {flags(n)}")


def ch5():
    print("tiles   one after another   overlapped")
    for n in (3, 10, 100): print(f"{n:5d} {n * 9:19d} {pipeline(n, 3, 4, 2):12d}")
    print("\n100 tiles, one step made one unit faster:")
    for nm, a in (("load 3->2", (2, 4, 2)), ("compute 4->3", (3, 3, 2)), ("store 2->1", (3, 4, 1))):
        print(f"   {nm:13s}{pipeline(100, *a):5d}")
    e = 0x04000D04
    print(f"\n0x{e:08x}: source {e >> 24}, layer index {e >> 8 & 0xffff} (layer {(e >> 8 & 0xffff) + 1} of the list), code {e & 255}")


def ch6():
    pic = np.arange(128 * 128 * 128).reshape(128, 128, 128)                      # each value = its own address
    t = pic[:16, :16].reshape(16, -1)
    print(f"tile: {t.shape[0]} rows of {t.shape[1]} bytes, next row starts {t[1,0] - t[0,0]} later")
    ci, co = F(16, "C_in"), F(16, "C_out")
    print(f"\nFC2, one tile of 128 tokens, {ci} -> {co} channels:")
    print(f"   load  {128*ci:6d} bytes at 32 per cycle = {128*ci//32} cycles\n   store {128*co:6d} bytes at 16 per cycle = {128*co//16} cycles")
    print(f"\n5-cycle read, 512 words one by one   : {512*5} cycles\n5-cycle read, a new one every cycle  : {512+5} cycles")


def ch7():
    print(f"LUT, 16x16 points, 128 channels: {16*16*128} bytes / 16 = {16*16*128//16} cycles")
    ma, mb, s = io.add_params(0.05, 0.05, 0.10)
    y = io.add_ref(np.array([40]), np.array([60]), ma, mb, s)[0]
    print(f"\nADD with scales 0.05, 0.05 -> 0.10: Ma = {ma}, Mb = {mb}, S = {s}, so Ma/2^S = {ma / 2**s}")
    print(f"   40 + 60 -> {y}   in decimals: {40*.05:.1f} + {60*.05:.1f} = {y*.1:.1f}")
    x = np.array([10, 20, 30, 40] + [0] * 12); c, S, q = 16, x.sum(), (x**2).sum(); v = c * q - S * S
    k = 0
    while v >> 2*k >= 1024: k += 1
    T = round(2**19 / math.sqrt(v >> 2*k))
    print("\nLayerNorm of 10, 20, 30, 40 and twelve zeros:")
    for a in (40, 0):
        h = ((c * a - S) * T + 1024) >> 11
        print(f"   value {a:2d}: x_hat = {h:5d} = {h/2048:6.3f}    exact {(a - x.mean()) / x.std():6.3f}")


def ch8():
    T, ci, co = F(1, "tile_h") * F(1, "W"), F(1, "C_in"), F(1, "C_out")
    p = ci // 32 * co // 32; n = F(1, "H") // F(1, "tile_h")
    print(f"layer 1: {ci} -> {co} channels, {T} tokens per tile: {p} passes, {p*T+60} cycles per tile")
    print(f"   {n} tiles: {n*(p*T+60)} cycles; the pair 1+2 was simulated at {CYC[1]}")
    print("\npacked multiplication      lower  upper  corrected upper")
    for a, b, x in ((3, -2, 5), (-4, 6, 2)):
        P = (a * 2**18 + b) * x; lo = (P & 0x3ffff) - (1 << 18 if P >> 17 & 1 else 0); up = P >> 18
        print(f"   w1={a:2d} w2={b:2d} x={x}         {lo:5d} {up:6d} {up + (lo < 0):10d}      wanted {a*x}, {b*x}")
    sc = np.array([40, 38, 20, -60]); e = io.exp_table(0.05)
    d = sc.max() - sc; w = np.array([int(np.asarray(e)[i]) for i in d]); ex = np.exp(sc * .05); ex /= ex.sum()
    print("\nsoftmax of scores 40, 38, 20, -60 (step 0.05)")
    print("   from the table :", " ".join(f"{100*i/w.sum():5.1f}%" for i in w) + "\n   exact          :", " ".join(f"{100*i:5.1f}%" for i in ex))


def ch9():
    for T in (128, 256, 512): print(f"{T} tokens x 256 channels = {T*256:6d} bytes: {'fits' if T*256 <= 65536 else 'too big for'} a 65536-byte page")
    print("\nwho reads the result of a layer from DDR?")
    for n in (3, 4, 11):
        r = [f"{m} ({NAME[m-1]})" for m in range(n + 1, 138) if F(m, "in_off") == F(n, "out_off") and F(m, "flags") & 16 and not F(m, "flags") & 8]
        print(f"   layer {n:2d} {NAME[n-1]:11s}-> {', '.join(r) if r else '(as second input only)'}")


def ch10():
    mark = lambda shape, idx: (np.arange(int(np.prod(shape))) == np.ravel_multi_index(idx, shape)).reshape(shape).astype(np.int8)
    find = lambda b: np.flatnonzero(np.frombuffer(b, np.int8))
    z = np.zeros
    print("We put a single 1 into a tensor of zeros, pack it, and look where it went.")
    print(f"tile, 4 points of 32 channels, point 2, channel 5       -> byte {find(mark((4, 32), (2, 5)).tobytes())[0]}")
    w = mm_ref.pack_weights(mark((128, 32), (70, 5)), z(128, np.int32), z(128, np.int16), 128)
    print(f"layer 13 weight, output 70, input 5                     -> byte {find(w)[0]} of {len(w)}")
    b = z(128, np.int32); b[70] = 1
    print(f"layer 13 bias of output 70                              -> byte {find(mm_ref.pack_weights(z((128, 32), np.int8), b, z(128, np.int16), 128))[0]}")
    d = mm_ref.pack_dw_weights(mark((128, 3, 3), (20, 1, 2)), z(128, np.int32), z(128, np.int16))
    print(f"depthwise weight, channel 20, row 1, column 2           -> byte {find(d)[0]} of {len(d)}")
    B = (ROOT / "data/frame/blob.bin").read_bytes(); h = struct.unpack("<16I", B[:64]); o = h[6] + F(13, "w_off")
    print("\nthe first real bytes of layer 13 in the weight file")
    for nm, a in (("bias 0-3 ", 0), ("M 0-7    ", 128), ("W[0][0..]", 192)):
        r = B[o + a:o + a + 16]; t = {0: "<4i", 128: "<8h", 192: "<16b"}[a]
        print(f"   {nm} {r.hex(' ')}\n      = {' '.join(map(str, struct.unpack(t, r)))}")


def ch13():
    B = (ROOT / "data/frame/blob.bin").read_bytes(); h = struct.unpack("<16I", B[:64])
    print(f"data/frame/blob.bin, {len(B):,} bytes, loaded to 0x50000000: {h[2]} commands, {h[3]} checksums")
    for nm, o, n in (("commands", h[4], 32 * h[2]), ("expected input", h[5], h[7]), ("weights and tables", h[6], h[8]), ("RGB picture", h[10], h[11] * h[12] * 3),
                     ("colour table", h[13], 768), ("checksums", h[14], 16 * h[3]), ("expected class map", h[15], 16384)):
        print(f"   {nm:20s} at 0x{0x50000000 + o:08X}   {n:9,} bytes")
    print(f"register writes to load the program: {h[2] + 1} words x 10 = {(h[2] + 1) * 10}")


def ch11():
    for n, f in ((256, 142.857), (512, 142.857), (1024, MHZ)):
        print(f"{n:5d} MACs at {f:7.3f} MHz: at least {3.6e9 / n / f / 1e3:5.1f} ms")


def ch14():
    acc, rows = np.zeros(5), []                                                  # array, depthwise, engine 0, read, write
    for i in range(1, 138):
        op, mac, rd, wr = analyse(PROG[i - 1]); f = lambda n: F(i, n)
        n, ci, co, th, W, tc = f("H") * f("W"), f("C_in"), f("C_out"), f("tile_h"), f("W"), f("tile_c"); a = d = e = 0
        if op in ("MATMUL", "CONV"): a = f("H") // th * (co // 32) * (ci // 32 * max(th * W, 39))
        elif op == "ATTN": a = f("H") * (ci // 32) * 2 * ((tc // 16 + 1) // 2) * max(W, 39)
        elif op == "DWCONV": d = f("H") // th * (W // f("tile_w")) * (ci // 16) * (th + 2) * (f("tile_w") + 2)
        else: e = (4 if op == "UPADD" else 1) * n * ci / 16
        acc += (a, d, e, rd / 32, wr / 16)
        if CYC[i - 1]: rows.append((i, CYC[i - 1], acc)); acc = np.zeros(5)
    tot = sum(r[1] for r in rows)
    def new(r, k):                                                               # start-up losses stay as they are
        return r[1] - max(r[2]) + max(r[2] / k)
    A, W = np.array([2, 1, 1, 1, 1]), np.array([1, 1, 1, 1, 2])
    print("cycles (estimate)            now   array x2   write x2")
    for i in (4, 9, 13, 15, 17, 135):
        r = next(r for r in rows if r[0] == i)
        nm = NAME[i-1] if F(i - 1, "flags") & 4 == 0 else f"{NAME[i-2]}+{NAME[i-1].split('.')[-1]}"
        print(f"{i:4d} {nm:18s}{r[1]:9d}{new(r, A):11.0f}{new(r, W):11.0f}")
    t = [tot, sum(new(r, A) for r in rows), sum(new(r, W) for r in rows)]
    print(f"{'whole frame':23s}{t[0]:9.0f}{t[1]:11.0f}{t[2]:11.0f}\n{'frames per second':23s}" + "".join(f"{MHZ*1e6/x:{w}.1f}" for x, w in zip(t, (9, 11, 11))))


def math_():
    import textwrap
    def print(*t):                                  # keep the lines short enough for the book
        sys.stdout.write(textwrap.fill(" ".join(map(str, t)), 80, subsequent_indent=" " * 12, drop_whitespace=True) + "\n")

    r = 0.05 * 0.002 / 0.027027
    m, sh = io.mult_shift(r)
    x, w = np.array([[10, -20, 30]], np.int8), np.array([[50, -100, 25]], np.int8)
    acc = int(x[0].astype(int) @ w[0].astype(int)); y = int(mm_ref.matmul_ref(x, w, np.array([320], np.int32), np.array([m], np.int16), sh, 0)[0, 0])
    print(f"1 neuron    ratio {r:.6f} -> M = {m}, S = {sh};  sum {acc} + bias 320 = {acc + 320} -> {y} -> {y * .027027:.3f}  (float: 0.357)")
    from math import erf, sqrt
    g = lambda v: v * (1 + erf(v / sqrt(2))) / 2
    print(f"2 GELU      input 20 = 1.0: GELU = {g(1.0):.4f} -> {round(g(1.0) / .025)} + zero point (-121) = {round(g(1.0) / .025) - 121}")
    X = np.array([1, 3, 5, 7]); c, S, q = 4, 16, 84; v = c * q - S * S
    T, k = io.rsqrt_ref(np.array([v])); d = c * 7 - S; h = int((d * T[0] + (1 << (io.RSQRT_Q + k[0] - 12))) >> (io.RSQRT_Q + k[0] - 11))
    gm, be, sy = .8, .1, .02; b, M, Sh, _ = io.layernorm_params(np.array([gm]), np.array([be]), sy, 0, 1.0, c)
    out = int(io.layernorm_ref(X[None].astype(np.int8), np.repeat(b, 4), np.repeat(M, 4), Sh)[0, 3])
    print(f"3 LayerNorm v = {v}, k = {k[0]}, table T = {T[0]}, x_hat(7) = {h} / 2048 = {h/2048:.4f}  (exact {3/np.sqrt(5):.4f})")
    print(f"            offset {b[0]}, M = {M[0]}, S = {Sh} -> {out}  (exact {(gm*3/np.sqrt(5)+be)/sy:.2f})")
    Q, K, V = np.array([[10, 20]], np.int8), np.array([[20, 10], [-10, 10]], np.int8), np.array([[40, -20], [0, 60]], np.int8)
    a = io.attn_params(.1, .1, .05, .025, .05, d=2); t = io.exp_table(.025)
    sc = io.sat8(io.shift_round(Q.astype(int) @ K.astype(int).T * a[0], a[1]))[0]; e = t[sc.max() - sc.astype(int)]; sm = int(e.sum())
    xx = int(np.floor(np.log2(sm))) + 1 - 10; mm = sm >> xx if xx >= 0 else sm << -xx; R = int(io._RCP[mm]); rr = (a[2] * R + 4096) >> 13
    ctx = io.attention_ref(Q, K, V, a[0], a[1], t, a[2], a[3])[0]
    f = np.exp(np.array([4., 1.]) / np.sqrt(2)); f /= f.sum()
    print(f"4 attention products {(Q.astype(int) @ K.astype(int).T)[0].tolist()}, M = {a[0]}, S = {a[1]} -> scores {sc.tolist()} -> e = {e.tolist()}, sum {sm}")
    print(f"            sum = {mm} x 2^{xx}, table {R}, r = {rr}, shift {a[3] + 11 + xx} -> result {ctx.tolist()}  (exact {np.round(f @ V, 1).tolist()})")
    one = lambda n: np.ones(n, np.int16)
    P = np.arange(1, 10, dtype=np.int8).reshape(3, 3, 1); kr = np.array([[[0, -1, 0], [-1, 4, -1], [0, -1, 0]]], np.int8)
    print("5 depthwise", mm_ref.dw_ref(P, kr, np.zeros(1, np.int32), one(1), 0, 0)[:, :, 0].tolist())
    tk = io.im2col(np.arange(1, 17, dtype=np.int8).reshape(4, 4, 1), 2, 2, 0)[0]
    print("6 conv      tokens", tk.tolist(), "-> results", (tk.astype(int) @ np.array([1, 2, 3, 4])).tolist())
    print("7 enlarge   10, 20 ->", (io.upsample_acc(np.array([[[10], [20]]], np.int8), 2)[0][0, :, 0] / 16).tolist())
    tA, W = np.array([[1, 2, 3, 4], [2, 0, 1, 1]]), np.array([[1, 1, 2, 0], [0, 1, -1, 3]])
    print("8 array     after pass 1", (tA[:, :2] @ W[:, :2].T).tolist(), " after pass 2", (tA @ W.T).tolist())
    lo, hi = 8 * 128 * 127, 2**17 - 1
    print(f"9 packing   eight products at most {lo:,}; the lower field holds {hi:,}")


def hw():
    O = ROOT / "build/lab"; O.mkdir(parents=True, exist_ok=True)
    src = [str(LAB / "tb_lab.v"), "accel_sys.v"] + [str(p) for d in ("rtl", "ip_repo/seg_accel_regs_1_0/hdl") for p in sorted((ROOT / d).glob("*.v")) if d != "rtl" or p.name.startswith("seg_accel_")]
    b = subprocess.run("verilator --binary --timing -O3 -Wno-fatal -Wno-lint -Wno-style -Wno-TIMESCALEMOD --output-split 4000 --output-split-cfuncs 400 -j 6 -CFLAGS -O2 --top-module tb_lab -Mdir".split() + [str(O)] + src, cwd=ROOT / "sim", capture_output=True, text=True)
    if b.returncode: sys.exit(b.stderr[-2000:])
    runs = [("A. the real program, during layer 9 (attention)", "+stop=9 +layer=9", (0, 1, 8, 9, 12, 14)),
            ("B. the real program, during layer 13 (pair 12+13)", "+stop=13 +layer=13", (0, 1, 4, 5, 8, 9)),
            ("C. CONCURRENT removed from layer 12, watchdog 300000", "+stop=13 +noconc=12 +wdt=300000 +layer=12", (0, 1, 4, 5, 8, 9)),
            ("D", "+stop=13 +dump=1", ())]
    ps = [subprocess.Popen([str(O / "Vtb_lab"), *a.split()], cwd=ROOT / "sim", stdout=subprocess.PIPE, text=True) for _, a, _ in runs]
    for (title, _, pages), p in zip(runs, ps):
        out = p.communicate(timeout=300)[0]
        if title == "D":
            print("\n".join(re.findall(r"DUMP (.*)", out))); continue
        m = re.search(r"DONE cycles=(\d+) error=(\d) err_info=(\w+)", out)
        print(f"{title}\n   finished after {int(m[1]):,} cycles, error {m[2]}, ERR_INFO {m[3]}")
        print("   share of the time   EMPTY LOADING READY IN_USE DIRTY STORING")
        for l in re.findall(r"PAGE (.*)", out):
            pg, *v = map(int, l.split())
            if pg in pages: print(f"      page {pg:2d}      " + "".join(f"{100*x/sum(v):6.0f}%" for x in v))
        print()


ALL = {str(n): globals()[f"ch{n}"] for n in (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14)}
ALL["math"] = math_
if __name__ == "__main__":
    a = sys.argv[1] if len(sys.argv) > 1 else ""
    if a == "write":
        for k, fn in {**ALL, "hw": hw}.items():
            b = _io.StringIO()
            with contextlib.redirect_stdout(b): fn()
            if k == "hw":
                for nm, part in zip(("layer9", "layer13", "deadlock", "dump"), b.getvalue().strip().split("\n\n")):
                    (LAB / f"{nm}.txt").write_text(part + "\n")
            else: (LAB / f"out_{k}.txt").write_text(b.getvalue().rstrip() + "\n")
    elif a == "all":
        for k, fn in ALL.items(): print(f"===== chapter {k}"); fn(); print()
    elif a == "hw": hw()
    elif a in ALL: ALL[a]()
    else: sys.exit(__doc__)
