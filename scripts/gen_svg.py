#!/usr/bin/env python3
"""Generate the documentation diagrams (design as of phase 5.7).

    python3 scripts/gen_svg.py        -> docs/accel_shell_arch.svg, docs/svg/*.svg

One small helper layer (boxes, text, arrows) with the colour scheme of the
earlier hand-drawn diagrams: blue = Vivado IP, dashed orange = edited Vivado
template, orange = custom RTL, dashed purple = custom RTL still growing,
grey = external. Check the result with rsvg-convert.
"""
from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parent.parent

STYLE = """
  <defs>
    <marker id="aBlue" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#1d4ed8"/></marker>
    <marker id="aCyan" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#0891b2"/></marker>
    <marker id="aTeal" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#0d9488"/></marker>
    <marker id="aGreen" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#16a34a"/></marker>
    <marker id="aRed" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#dc2626"/></marker>
    <marker id="aGray" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#6b7280"/></marker>
    <style>
      .h  { font-size: 19px; font-weight: bold; fill: #111827; }
      .t  { font-size: 13px; font-weight: bold; fill: #111827; }
      .s  { font-size: 11px; fill: #374151; }
      .xs { font-size: 10px; fill: #4b5563; }
      .mono { font-size: 10px; fill: #374151; font-family: Menlo, Consolas, monospace; }
      .tag{ font-size: 9.5px; font-style: italic; fill: #6b7280; }
      .w  { font-size: 10px; font-weight: bold; }
      .ctl{ font-size: 9.5px; fill: #b91c1c; }
      .grn{ font-size: 9.5px; fill: #15803d; }
      .tl { font-size: 9.5px; fill: #0f766e; }
      .bl { font-size: 9.5px; fill: #1d4ed8; font-weight: bold; }
      .vivado { fill: #dbeafe; stroke: #2563eb; stroke-width: 1.5; }
      .tmpl { fill: #e0f2fe; stroke: #ea580c; stroke-width: 1.5; stroke-dasharray: 5 2; }
      .custom { fill: #ffedd5; stroke: #ea580c; stroke-width: 1.5; }
      .new { fill: #fef3c7; stroke: #ea580c; stroke-width: 2.2; }
      .partial { fill: #f3e8ff; stroke: #9333ea; stroke-width: 2; stroke-dasharray: 7 4; }
      .ext { fill: #f3f4f6; stroke: #6b7280; stroke-width: 1.5; }
      .frame { fill: #fffaf5; stroke: #ea580c; stroke-width: 1.5; stroke-dasharray: 6 3; }
      .panel { fill: #fafafa; stroke: #d1d5db; stroke-width: 1.2; }
      .white { fill: #ffffff; stroke: #2563eb; stroke-width: 1.2; }
      .axi  { fill: none; stroke: #1d4ed8; stroke-width: 4; }
      .lite { fill: none; stroke: #0891b2; stroke-width: 2.5; }
      .axis { fill: none; stroke: #0d9488; stroke-width: 2.5; stroke-dasharray: 8 3; }
      .bram { fill: none; stroke: #16a34a; stroke-width: 3; }
      .ctrl { fill: none; stroke: #dc2626; stroke-width: 1.6; }
      .irq  { fill: none; stroke: #dc2626; stroke-width: 2.2; stroke-dasharray: 2 4; stroke-linecap: round; }
      .mem  { fill: none; stroke: #6b7280; stroke-width: 5; }
      .grid { fill: none; stroke: #e5e7eb; stroke-width: 1; }
    </style>
  </defs>
"""

MARK = {"axi": "aBlue", "lite": "aCyan", "axis": "aTeal", "bram": "aGreen", "ctrl": "aRed",
        "irq": "aRed", "mem": "aGray"}


class Svg:
    def __init__(self, w, h, title):
        self.w, self.h, self.o = w, h, []
        self.o.append(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
                      f'font-family="Helvetica, Arial, sans-serif">')
        self.o.append(STYLE)
        self.o.append(f'<rect x="0" y="0" width="{w}" height="{h}" fill="#ffffff"/>')
        self.text(w / 2, 30, title, "h", "middle")

    def text(self, x, y, s, cls="s", anchor="start", rot=None, fill=None):
        t = f' transform="rotate({rot} {x} {y})"' if rot else ""
        f = f' fill="{fill}"' if fill else ""
        self.o.append(f'<text x="{x}" y="{y}" class="{cls}" text-anchor="{anchor}" xml:space="preserve"{t}{f}>{escape(s)}</text>')

    def rect(self, x, y, w, h, cls, rx=6, fill=None):
        f = f' style="fill:{fill}"' if fill else ""
        self.o.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" class="{cls}"{f}/>')

    def box(self, x, y, w, h, cls, title, sub=None, lines=(), mono=False, center=False, lh=14, top=20):
        self.rect(x, y, w, h, cls)
        cx = x + w / 2 if center else x + 10
        an = "middle" if center else "start"
        self.text(cx, y + top, title, "t", an)
        yy = y + top + 15
        if sub:
            self.text(cx, yy, sub, "tag", an)
            yy += lh
        for ln in lines:
            if ln == "":
                yy += lh / 2
                continue
            cls2 = "mono" if mono else "s"
            if isinstance(ln, tuple):
                ln, cls2 = ln
            self.text(cx, yy, ln, cls2, an)
            yy += lh

    def path(self, d, cls, a0=False, a1=True):
        m = MARK.get(cls, "aGray")
        ms = f' marker-start="url(#{m})"' if a0 else ""
        me = f' marker-end="url(#{m})"' if a1 else ""
        self.o.append(f'<path d="{d}" class="{cls}"{ms}{me}/>')

    def line(self, pts, cls, a0=False, a1=True):
        d = "M" + " L".join(f"{x},{y}" for x, y in pts)
        self.path(d, cls, a0, a1)

    def save(self, path):
        self.o.append("</svg>")
        Path(path).write_text("\n".join(self.o) + "\n")
        print(f"wrote {path}")


def legend(s, x, y, w, h, items):
    s.rect(x, y, w, h, "panel", 8)
    s.text(x + 15, y + 22, "Legend", "t")
    yy = y + 45
    col2 = x + w / 2 + 10
    boxes = [("vivado", "Vivado IP catalog block"), ("tmpl", "Vivado template IP, edited by us"),
             ("custom", "Custom RTL (module reference)"), ("new", "Custom RTL, new / rewritten in phases 3-5"),
             ("partial", "Custom RTL, still growing (engines)"), ("ext", "External / off-chip")]
    for i, (c, t) in enumerate(boxes):
        s.rect(x + 15, yy + i * 22 - 11, 28, 15, c, 3)
        s.text(x + 52, yy + i * 22, t, "s")
    for i, (c, t) in enumerate(items):
        yl = yy + i * 22 - 4
        s.line([(col2, yl), (col2 + 45, yl)], c, a1=False)
        s.text(col2 + 55, yl + 4, t, "s")


# ============================================================================
# 1. block design
# ============================================================================
def arch():
    s = Svg(1500, 1290, "SegFormer Accelerator: block design design_1, phase 5.7 (K26 / KR260, pl_clk0 = 142.857 MHz)")

    # ---- PS ----
    s.box(30, 55, 260, 560, "vivado", "Zynq UltraScale+ MPSoC PS", "zynq_ultra_ps_e_0 (board preset)")
    s.box(45, 105, 120, 48, "white", "APU 4x Cortex-A53", None, ["bare-metal driver"], center=True, top=18)
    s.box(45, 190, 120, 48, "white", "GIC-400", None, ["accel irq = ID 121"], center=True, top=18)
    s.box(45, 545, 130, 48, "white", "DDR controller", None, ["HP0: non-coherent"], center=True, top=18)
    s.text(285, 100, "M_AXI_HPM0_FPD (32b)", "xs", "end")
    s.text(285, 205, "pl_ps_irq0[0]", "xs", "end")
    s.text(285, 520, "S_AXI_HP0_FPD (128b)", "xs", "end")
    s.text(285, 535, "read + write at once", "tag", "end")
    s.text(285, 600, "pl_clk0 · pl_resetn0", "xs", "end")
    s.box(30, 640, 260, 62, "ext", "DDR4 (off-chip, 4 GB)", None,
          ["frame · weights · results", "0x0 (2 GB) and 0x8_0000_0000 (2 GB)"], center=True)
    s.line([(105, 597), (105, 636)], "mem", True, True)
    s.box(30, 725, 260, 60, "vivado", "proc_sys_reset_0", None,
          ["interconnect_aresetn -> SmartConnects", "peripheral_reset -> CU, dm_cmd"])
    s.box(30, 800, 260, 60, "vivado", "cu_rst_or", "Utility Vector Logic (OR)",
          ["peripheral_reset | soft_reset -> CU rst"])

    # ---- control path ----
    s.box(330, 75, 150, 72, "vivado", "smartconnect_ctrl", None, ["1 S x 2 M", "M00 regs · M01 debug"], center=True)
    s.line([(290, 111), (326, 111)], "lite")
    s.box(330, 185, 110, 52, "vivado", "irq_concat", None, ["ilconcat · In0"], center=True)
    s.line([(326, 211), (294, 211)], "irq")
    s.box(520, 55, 245, 250, "tmpl", "seg_accel_regs_0", "packaged AXI4-Lite IP v3 · @ 0xA000_0000", [
        "00 CTRL start · soft_reset", "04 STATUS busy·done·error", "08 IRQ_EN 0C IRQ_STS W1C",
        "10 FRAME_ADDR 18 OUT_ADDR", "20 WEIGHT_BASE (64-bit)", "28 PROG_SEL 2C STOP_AT",
        "30 CUR_LAYER 34 CYCLES", "38 ID 3C ERR_INFO", "40 VERSION 0x00030000", "44 WDT_LIMIT 48-6C PROG_*",
        "70 PERF_ENG0 74 PERF_ENG1", "78 PERF_BOTH 7C PERF_DM"], mono=True, lh=13)
    s.line([(480, 101), (516, 101)], "lite")
    s.text(484, 94, "AXI4-Lite", "bl")
    s.line([(520, 280), (500, 280), (500, 211), (444, 211)], "irq")
    s.text(505, 300, "irq", "ctl")

    # ---- control unit ----
    s.rect(790, 42, 690, 400, "frame", 10)
    s.text(805, 62, "Control Unit", "t")
    s.text(900, 62, "self-driving: one start, one interrupt; each layer goes to the lane of its engine", "tag")
    s.box(805, 80, 140, 92, "vivado", "desc_rom", "BMG Simple Dual Port RAM",
          ["256 x 256-bit", "A <- CPU (PROG_*)", "B -> layer_seq"], center=True)
    s.box(965, 75, 250, 135, "new", "layer_seq", "Layer Sequencer: dispatch to lanes", [
        "RD_DIR (32 programs) -> RD_DESC", "-> DISPATCH to lane desc.engine", "-> NEXT: CONCURRENT? next at once",
        "   else BARRIER (all lanes idle)", "error -> ABORT: lanes, engines, page", "   table, dm_cmd drain -> DONE"],
        mono=True, lh=13)
    s.line([(945, 125), (961, 125)], "ctrl", True, True)
    s.box(1235, 75, 230, 135, "new", "page_table", "Page Table / scoreboard", [
        "16 pages: EMPTY->LOADING->READY", "->IN_USE->DIRTY->STORING", "set port per lane",
        "dm_done (LOAD) / dm_done2 (STORE)", "clear on abort"], mono=True, lh=13)
    for x, name, eng in ((965, "loop_gen", "lane 0 -> engine"), (1235, "loop_gen_1", "lane 1 -> engine_1")):
        s.box(x, 255, 230 if x > 1000 else 250, 172, "new", name, f"Tile / Loop Generator, {eng}", [
            "per layer: LOAD -> COMPUTE -> STORE", "3 FSMs, ping-pong pages (t%2)",
            "weights / params once per chunk", "CONV: im2col gather (2D cmds)", "ATTN: heads as chunks",
            "UPSAMPLE: row bands, channel chunks", "KEEP_ON_CHIP / IN_FROM_PAGE", "watchdog WDT_LIMIT"], mono=True, lh=13)
    s.line([(1090, 210), (1090, 251)], "ctrl", True, True)
    s.line([(1300, 251), (1300, 230), (1180, 230), (1180, 210)], "ctrl", True, False)
    s.text(1096, 244, "desc, start / done, err", "ctl")
    s.line([(1440, 210), (1440, 251)], "ctrl", True, True)
    s.text(1434, 242, "pt_set_* / pt_state (each lane)", "ctl", "end")
    s.line([(765, 150), (801, 150)], "ctrl")
    s.text(770, 145, "PROG_*", "ctl")
    s.line([(765, 190), (961, 190)], "ctrl")
    s.text(775, 203, "start, prog_sel, stop_at", "ctl")
    s.line([(961, 160), (780, 160), (780, 170), (765, 170)], "ctrl")
    s.text(785, 225, "<- busy, done, err_info, cur_layer", "ctl")
    s.line([(765, 270), (961, 270)], "ctrl")
    s.text(775, 265, "addresses, WDT_LIMIT", "ctl")
    s.text(775, 330, "<- perf: eng busy x2, dm_busy", "ctl")

    # ---- data plane ----
    s.box(330, 470, 150, 270, "vivado", "smartconnect_data", "Data Router A", [
        "", "S00 MM2S (read)", "S01 S2MM (write)", "S02 CPU debug", "", "M00 DDR (HP0)", "M01-M03 page", "windows (CPU)"],
        center=True)
    s.line([(462, 147), (462, 466)], "axi")
    s.text(468, 330, "CPU debug -> S02", "bl", rot=90)
    s.line([(326, 520), (294, 520)], "axi")
    ctrl_y = (470, 565, 660)
    for (name, addr, size), y in zip((("act_bram_ctrl", "0xA100_0000", "256 KB · pages 0-7"),
                                      ("wgt_bram_ctrl", "0xA120_0000", "128 KB · pages 12-15"),
                                      ("out_bram_ctrl", "0xA140_0000", "128 KB · pages 8-11")), ctrl_y):
        s.box(525, y, 160, 72, "vivado", name, "AXI BRAM Ctrl · CPU debug", [addr, size], center=True)
        s.line([(480, y + 36), (521, y + 36)], "axi")
        s.line([(685, y + 36), (726, y + 36)], "bram")
    s.box(730, 465, 220, 285, "new", "page_mem", "16 x 32 KB pages, each a URAM bank", [
        "xpm_memory_tdpram, 2 URAM each", "", "port A (1-cycle read):", "  page writer (LOAD)  > ",
        "  page reader (STORE) >", "  CPU via BRAM ctrls", "", "port B -> crossbar (reads take", "  4 cycles, registered both ways)",
        "", "act 0-7 · out 8-11 · wgt 12-15", "any page: any layer's in / out"], mono=True, lh=13)
    s.box(990, 465, 64, 285, "new", "", None)
    s.text(1027, 610, "router_b: crossbar 6 ports x 16 pages", "t", "middle", rot=-90)
    for y in (520, 600, 690):
        s.line([(950, y), (986, y)], "bram", True, True)
    s.text(955, 760, "pb_* (16 banks)", "grn")
    s.box(1100, 465, 370, 135, "new", "engine", "Engine 0 (lane 0) · vector unit, 16 INT8 lanes", [
        "F0 COPY  10 RELU  11 GELU  12 REQUANT  13 ADD", "14 ARGMAX  17 LUT (table per layer)",
        "16 LAYERNORM: sum / sum^2, rsqrt ROM, requant", "18 UPSAMPLE x2/x4/x8: row buffer, sliding pair",
        ("ports in / w / out: addr = {page, word}", "tag")], mono=True, lh=14)
    s.box(1100, 615, 370, 135, "new", "engine_1", "Engine 1 (lane 1) · vector + matmul + DWCONV", [
        "20 MATMUL 16 x 16 INT8, 256 MACs / cycle,", "   two weight banks: passes back to back",
        "21 ATTN one head: QK^T, softmax, P V on chip", "15 DWCONV 3 x 3, 144 MACs / cycle",
        ("CONV = MATMUL on loop_gen's im2col gather", "tag")], mono=True, lh=14)
    for name, y in (("engine", 465), ("engine_1", 615)):
        for dy, lbl in ((40, "in"), (70, "w"), (100, "out")):
            s.line([(1054, y + dy), (1096, y + dy)], "bram", True, True)
            s.text(1060, y + dy - 4, lbl, "grn")
    s.line([(1080, 427), (1080, 461)], "ctrl", True, True)
    s.line([(1350, 427), (1350, 445), (1490, 445), (1490, 640), (1474, 640)], "ctrl", True, True)
    s.text(1088, 450, "eng_start/op/pages <-> busy/done", "ctl")

    # ---- DataMover ----
    s.box(330, 800, 210, 105, "vivado", "axi_datamover_0", "AXI DataMover", [
        "MM2S + S2MM, independent", "128-bit, 64-bit address", "burst 64 · 4 KB rule", "cmd queues (commands ahead)"],
        center=True)
    s.line([(365, 796), (365, 744)], "axi")
    s.line([(392, 796), (392, 744)], "axi")
    s.text(400, 768, "M_AXI_MM2S -> S00", "bl")
    s.text(400, 782, "M_AXI_S2MM -> S01", "bl")
    s.box(620, 790, 420, 150, "new", "dm_cmd", "DataMover side of the CU (phase 3.5)", [
        "LOAD queue (4 jobs) -> MM2S cmds, rows or 1 per block", "STORE queue (4 jobs) -> S2MM cmds",
        "page writer: MM2S stream -> page_mem port A", "page reader: page_mem port A -> S2MM stream",
        "LOAD done = words + statuses -> dm_done", "  (quiet LOAD: no dm_done, multi-command pages)",
        "STORE done = S2MM statuses -> dm_done2",
        "abort / soft reset: drain, then idle"], mono=True, lh=14)
    s.line([(540, 820), (616, 820)], "axis", True, False)
    s.text(548, 814, "cmd x2", "tl")
    s.line([(616, 840), (544, 840)], "axis", True, False)
    s.text(548, 855, "sts x2", "tl")
    s.line([(540, 875), (616, 875)], "axis")
    s.text(546, 870, "MM2S data", "tl")
    s.line([(616, 895), (544, 895)], "axis")
    s.text(546, 910, "S2MM data", "tl")
    s.line([(840, 786), (840, 754)], "bram", True, True)
    s.text(846, 775, "pw_* / pr_* (port A)", "grn")
    s.line([(1040, 830), (1070, 830), (1070, 446)], "ctrl", True, True)
    s.text(1046, 822, "2 command ports <- lanes", "ctl")
    s.text(1046, 846, "-> dm_done, dm_done2, dm_err", "ctl")
    s.text(1046, 860, "-> dm_busy (layer_seq, PERF_DM)", "ctl")

    # ---- legend + programs ----
    legend(s, 30, 960, 560, 200, [("axi", "AXI4 memory-mapped"), ("lite", "AXI4-Lite"),
                                  ("axis", "AXI4-Stream (cmd / sts / data)"), ("bram", "memory port"),
                                  ("ctrl", "control signals"), ("irq", "interrupt (level, GIC 121)")])
    s.rect(610, 960, 860, 315, "panel", 8)
    s.text(625, 982, "Programs in the descriptor RAM (PROG_SEL; power-on contents)", "t")
    progs = ["0 COPY 4 KB         6 RQ>GELU>RQ on-chip    12 RQ (eng 0) -> GELU (eng 1), pipelined",
             "1 COPY two layers   7 RELU -> GELU via DDR  13 two 32 KB halves, one per engine",
             "2 COPY 64x64 tiles  8 GELU 64 KB            14 SegFormer FC1 -> DWCONV (real weights)",
             "3 RELU  4 GELU      9 64 KB RQ -> GELU      16-31 run time; whole SegFormer-B0 = 141 layers",
             "5 REQUANT          10 residual x+GELU(RQ(x))",
             "                   11 ARGMAX 32 classes"]
    for i, p in enumerate(progs):
        s.text(625, 1004 + i * 14, p, "mono")
    s.text(625, 1105, "One run (software)", "t")
    for i, t in enumerate([
            "1. Frame in DDR, flush cache. 2. FRAME_ADDR, OUT_ADDR, PROG_SEL, IRQ_EN = 1. 3. CTRL = 1.",
            "4. layer_seq walks the program, each layer to its engine's lane; lanes overlap LOAD / COMPUTE / STORE,",
            "   LOAD and STORE run at the same time, pipelined layers pass tiles through pages.",
            "5. Done -> IRQ 121 -> W1C IRQ_STATUS -> invalidate OUT range -> read result, CYCLES, PERF_*, ERR_INFO."]):
        s.text(625, 1127 + i * 15, t, "s")
    s.text(625, 1200, "Board (v0.16-phase5.7): a whole SegFormer-B0 512 x 512 frame in 155.8 ms (6.4 FPS), 141 layers bit-exact;", "tag")
    s.text(625, 1214, "WNS +0.234 ns; 73.5 K LUT, 30 BRAM36, 32 URAM, 706 DSP. Per-block diagrams and the frame: docs/svg/.", "tag")
    s.text(625, 1240, "Arrows point master -> slave. All blocks on pl_clk0. Names are the BD cell names.", "tag")
    s.save(ROOT / "docs/accel_shell_arch.svg")


# ============================================================================
# 2. data mover (phase 3.5)
# ============================================================================
def data_mover():
    s = Svg(1400, 980, "Data movement: AXI DataMover + dm_cmd (phase 3.5: LOAD and STORE in parallel)")
    # before
    s.rect(30, 50, 1340, 175, "panel", 8)
    s.text(45, 72, "Until phase 3: every transfer went MM2S -> dm_fifo -> S2MM through the AXI address map", "t")
    s.box(60, 90, 150, 60, "vivado", "MM2S", None, ["read DDR or page"], center=True)
    s.box(260, 90, 120, 60, "vivado", "dm_fifo", None, ["loopback"], center=True)
    s.box(430, 90, 150, 60, "vivado", "S2MM", None, ["write page or DDR"], center=True)
    s.line([(210, 120), (256, 120)], "axis")
    s.line([(380, 120), (426, 120)], "axis")
    s.text(60, 175, "LOAD uses MM2S (HP0 read) and S2MM (BRAM write);", "s")
    s.text(60, 190, "STORE uses MM2S (BRAM read) and S2MM (HP0 write):", "s")
    s.text(60, 205, "a LOAD and a STORE never overlap; one command at a time.", "s")
    x0, sc = 640, 0.27                      # px per cycle, same scale for both rows
    s.text(x0, 95, "4 KB tiles, one engine (program 8), before: ~415 cycles per transfer, one at a time", "xs")
    for i in range(6):
        s.rect(x0 + i * 415 * sc, 102, 415 * sc - 2, 16, "custom", 2, "#bfdbfe" if i % 2 == 0 else "#fecaca")
        s.text(x0 + i * 415 * sc + 5, 114, f"LOAD t{i // 2}" if i % 2 == 0 else f"STORE t{i // 2}", "xs")
    s.text(x0, 140, "after: LOAD stream and STORE stream at the same time, commands queued ahead", "xs")
    for i in range(9):
        s.rect(x0 + i * 280 * sc, 147, 270 * sc - 2, 14, "custom", 2, "#bfdbfe")
        s.text(x0 + i * 280 * sc + 4, 158, f"LOAD t{i}", "xs")
        if i:
            s.rect(x0 + i * 280 * sc + 40 * sc, 165, 270 * sc - 2, 14, "custom", 2, "#fecaca")
            s.text(x0 + i * 280 * sc + 40 * sc + 4, 176, f"STORE t{i - 1}", "xs")
    s.text(x0, 205, "board: program 8 (64 KB GELU) 13,290 -> 5,918 cycles; program 9 26,543 -> 11,862; up to 2.2 GB/s", "s")

    # now
    s.rect(30, 245, 1340, 470, "panel", 8)
    s.text(45, 267, "Phase 3.5: two independent paths", "t")
    s.box(50, 300, 150, 70, "new", "loop_gen", "lane 0", ["dm_* command port"], center=True)
    s.box(50, 390, 150, 70, "new", "loop_gen_1", "lane 1", ["dm1_* command port"], center=True)
    s.rect(250, 285, 560, 400, "new", 8)
    s.text(265, 307, "dm_cmd", "t")
    s.text(325, 307, "accept: a LOAD and a STORE per cycle, round robin when both lanes want the same queue", "tag")
    s.line([(200, 335), (246, 335)], "ctrl")
    s.line([(200, 425), (246, 425)], "ctrl")
    for y, name, cmd, ring, data in ((325, "LOAD queue", "MM2S commands", "lq_*", "page writer"),
                                     (505, "STORE queue", "S2MM commands", "sq_*", "page reader")):
        s.rect(270, y, 250, 120, "white", 6)
        s.text(280, y + 18, name + " (4 jobs, ring)", "w")
        for i in range(4):
            s.rect(285 + i * 55, y + 30, 50, 34, "ext", 3)
            s.text(310 + i * 55, y + 51, f"job {i}", "xs", "middle")
        s.text(280, y + 82, "wp accepted   ip commands sent", "mono")
        s.text(280, y + 96, "dp data moved cp completed", "mono")
        s.text(280, y + 110, "job = rows x row_len, DDR stride", "mono")
        s.rect(560, y, 230, 50, "white", 6)
        s.text(570, y + 20, cmd, "w")
        s.text(570, y + 36, "1 per row, or 1 per block", "xs")
        s.rect(560, y + 65, 230, 55, "white", 6)
        s.text(570, y + 85, data, "w")
        s.text(570, y + 101, "-> page_mem port A (pw_*)" if "writer" in data else "<- page_mem port A (pr_*), FIFO 4", "xs")
        s.line([(520, y + 25), (556, y + 25)], "ctrl")
        s.line([(520, y + 90), (556, y + 90)], "ctrl")
    s.text(270, 470, "LOAD done: all words written + all MM2S statuses -> dm_done", "ctl")
    s.text(270, 485, "STORE done: all S2MM statuses -> dm_done2 (both -> page_table)", "ctl")
    s.text(270, 650, "abort / soft reset: drop jobs not started, finish the rest quietly, dm_busy until empty", "ctl")
    s.text(270, 665, "no new jobs until the drain has finished (reset by peripheral_reset only)", "ctl")
    s.box(880, 300, 200, 380, "vivado", "axi_datamover_0", "AXI DataMover (Vivado IP)", [
        "", "MM2S", "  cmd queue", "  HP0 read", "  -> M_AXIS_MM2S", "", "", "", "", "", "S2MM", "  cmd queue",
        "  S_AXIS_S2MM ->", "  HP0 write"])
    s.line([(790, 350), (876, 350)], "axis")
    s.text(800, 343, "MM2S cmd", "tl")
    s.line([(876, 430), (790, 430)], "axis")
    s.text(800, 423, "load data", "tl")
    s.line([(790, 530), (876, 530)], "axis")
    s.text(800, 523, "S2MM cmd", "tl")
    s.line([(790, 600), (876, 600)], "axis")
    s.text(800, 593, "store data", "tl")
    s.line([(876, 640), (790, 640)], "axis")
    s.text(800, 655, "statuses", "tl")
    s.box(1140, 300, 200, 160, "vivado", "smartconnect_data", None, ["S00 MM2S -> M00 HP0 read", "S01 S2MM -> M00 HP0 write",
                                                                      "", "HP0 read and write are", "separate AXI channels:", "both at full rate"])
    s.box(1140, 520, 200, 100, "ext", "DDR4", None, ["frame, weights, results", "2.3 GB/s per direction", "at 128-bit x 143 MHz"])
    s.line([(1080, 380), (1136, 380)], "axi")
    s.line([(1080, 410), (1136, 410)], "axi")
    s.line([(1240, 460), (1240, 516)], "mem", True, True)

    # command word
    s.rect(30, 735, 660, 225, "panel", 8)
    s.text(45, 757, "DataMover command (104 bits) and status (8 bits)", "t")
    rows = [("[22:0]", "BTT", "bytes of the row / block (multiple of 16, <= 32 KB)"),
            ("[23]", "TYPE", "1 = INCR"), ("[30]", "EOF", "1 (TLAST at the end of the command)"),
            ("[95:32]", "SADDR", "DDR address (pages are no longer AXI targets)"), ("[99:96]", "TAG", "0"),
            ("status", "", "[7] OKAY [6] SLVERR [5] DECERR [4] INTERR; not OKAY -> dm_err")]
    for i, (a, b, c) in enumerate(rows):
        s.text(55, 782 + i * 18, a, "mono")
        s.text(135, 782 + i * 18, b, "w")
        s.text(195, 782 + i * 18, c, "s")
    s.text(55, 900, "Board test [22]: STORE to / LOAD from an unmapped address -> SmartConnect DECERR ->", "s")
    s.text(55, 915, "ERR_INFO 0x02000002, the run ends, the next run is correct.", "s")
    s.rect(710, 735, 660, 225, "panel", 8)
    s.text(725, 757, "Board cycles, phase 3 -> phase 3.5 (100 MHz)", "t")
    res = [("0 copy 4 KB", 1125, 999), ("2 strided 64 B rows", 27231, 13361), ("8 GELU 64 KB", 13290, 5918),
           ("9 REQUANT -> GELU (DDR)", 26543, 11862), ("10 residual block", 46489, 20801),
           ("12 two engines, pipelined", 13278, 6188)]
    for i, (n, a, b) in enumerate(res):
        y = 785 + i * 26
        s.text(725, y + 10, n, "s")
        s.rect(900, y, a / 46489 * 360, 10, "custom", 2, "#fecaca")
        s.rect(900, y + 11, b / 46489 * 360, 10, "custom", 2, "#86efac")
        s.text(905 + a / 46489 * 360, y + 9, f"{a:,}", "xs")
        s.text(905 + b / 46489 * 360, y + 20, f"{b:,}", "xs")
    s.text(725, 950, "red: phase 3 (loopback, one command at a time)   green: phase 3.5", "tag")
    s.save(ROOT / "docs/svg/data_mover.svg")


# ============================================================================
# 3. control unit
# ============================================================================
def control_unit():
    s = Svg(1400, 960, "Control Unit: layer_seq dispatch, two lanes, page states (phase 3.5)")
    s.rect(30, 50, 640, 420, "panel", 8)
    s.text(45, 72, "layer_seq FSM", "t")
    st = [("IDLE", 60, 100), ("RD_DIR", 200, 100), ("RD_DESC", 340, 100), ("DISPATCH", 480, 100),
          ("NEXT", 480, 220), ("BARRIER", 300, 220), ("DONE", 120, 220), ("ABORT", 300, 340)]
    pos = {}
    for n, x, y in st:
        s.rect(x, y, 120, 44, "new" if n in ("DISPATCH", "BARRIER", "ABORT") else "custom", 8)
        s.text(x + 60, y + 27, n, "w", "middle")
        pos[n] = (x, y)
    s.line([(180, 122), (196, 122)], "ctrl"); s.text(150, 95, "start", "ctl")
    s.line([(320, 122), (336, 122)], "ctrl")
    s.line([(460, 122), (476, 122)], "ctrl")
    s.line([(540, 144), (540, 216)], "ctrl"); s.text(546, 185, "lane free: start it", "ctl")
    s.line([(600, 230), (630, 230), (630, 90), (400, 90), (400, 96)], "ctrl"); s.text(625, 84, "CONCURRENT: next layer at once", "ctl", "end")
    s.line([(476, 242), (424, 242)], "ctrl"); s.text(425, 268, "no CONCURRENT, LAST, STOP_AT", "ctl")
    s.line([(300, 242), (244, 242)], "ctrl"); s.text(250, 236, "fin", "ctl")
    s.line([(360, 220), (360, 150)], "ctrl"); s.text(366, 190, "all lanes idle", "ctl")
    s.line([(120, 220), (100, 220), (100, 148)], "ctrl"); s.text(30 + 20, 200, "done pulse", "ctl")
    s.line([(300, 362), (180, 362), (180, 268)], "ctrl"); s.text(190, 380, "dm_busy = 0", "ctl")
    s.text(430, 345, "any error: empty descriptor (0x01),", "ctl")
    s.text(430, 358, "no such engine (0x06), lane error ->", "ctl")
    s.text(430, 371, "lg_abort: lanes, engines, page_table,", "ctl")
    s.text(430, 384, "dm_cmd drain", "ctl")
    s.text(45, 420, "Without CONCURRENT every layer waits for all earlier ones (phase 2 behaviour).", "s")
    s.text(45, 436, "With it, layers on the two lanes run at the same time and meet only through page states.", "s")
    s.text(45, 452, "Dispatch is in program order: a layer waiting for its busy lane blocks the ones behind it.", "s")

    s.rect(690, 50, 680, 420, "panel", 8)
    s.text(705, 72, "Page states (page_table, one set port per lane)", "t")
    ps = [("EMPTY", 720, 110), ("LOADING", 880, 110), ("READY", 1040, 110), ("IN_USE", 1200, 110),
          ("DIRTY", 1200, 230), ("STORING", 1040, 230)]
    for n, x, y in ps:
        s.rect(x, y, 130, 44, "white", 22)
        s.text(x + 65, y + 27, n, "w", "middle")
    s.line([(850, 132), (876, 132)], "ctrl"); s.text(845, 105, "LOAD issued", "ctl")
    s.line([(1010, 132), (1036, 132)], "ctrl"); s.text(1000, 165, "dm_done", "ctl")
    s.line([(1170, 132), (1196, 132)], "ctrl"); s.text(1160, 105, "engine reads", "ctl")
    s.line([(1265, 154), (1265, 226)], "ctrl"); s.text(1272, 195, "output written", "ctl")
    s.line([(1196, 252), (1174, 252)], "ctrl"); s.text(1120, 285, "STORE issued", "ctl")
    s.line([(1040, 252), (785, 252), (785, 158)], "ctrl"); s.text(800, 270, "dm_done2 (STORE landed)", "ctl")
    s.line([(1200, 120), (1180, 90), (790, 90), (785, 106)], "ctrl"); s.text(900, 84, "engine done with the input", "ctl")
    s.text(705, 320, "KEEP_ON_CHIP producer: output page -> READY (no STORE).", "s")
    s.text(705, 336, "IN_FROM_PAGE consumer (other lane): waits READY, computes, -> EMPTY,", "s")
    s.text(705, 352, "which frees the page for the producer's tile t+2 (pages p and p+1 alternate).", "s")
    s.text(705, 376, "Abort clears every page to EMPTY. A producer with no running consumer stops", "s")
    s.text(705, 392, "at tile 2 (watchdog); gen_desc_rom.py refuses such programs. A 3-stage", "s")
    s.text(705, 408, "pipeline on 2 engines deadlocks the same way (board test [17]).", "s")

    # descriptor
    s.rect(30, 490, 1340, 180, "panel", 8)
    s.text(45, 512, "Layer descriptor, 256 bits (one RAM word per layer)", "t")
    f = [(0, 8, "type", "#fde68a"), (8, 8, "flags", "#fecaca"), (16, 16, "H", "#e5e7eb"), (32, 16, "W", "#e5e7eb"),
         (48, 16, "C_in", "#e5e7eb"), (64, 16, "C_out", "#e5e7eb"), (80, 16, "in2_off/4K", "#ddd6fe"),
         (96, 16, "tile_h", "#bfdbfe"), (112, 16, "tile_w", "#bfdbfe"), (128, 16, "tile_c", "#bfdbfe"),
         (144, 4, "in", "#bbf7d0"), (148, 4, "eng", "#fca5a5"), (152, 4, "out", "#bbf7d0"), (156, 4, "in2", "#ddd6fe"),
         (160, 32, "in_off", "#e0f2fe"), (192, 32, "w_off / arg", "#e0f2fe"), (224, 32, "out_off", "#e0f2fe")]
    k = 1300 / 256
    for lsb, w, n, c in f:
        x = 50 + lsb * k
        s.rect(x, 525, w * k - 1, 34, "custom", 2, c)
        s.text(x + w * k / 2, 546, n, "xs", "middle")
        s.text(x, 572, str(lsb), "xs")
    s.text(55, 600, "flags: [0] LAST  [1] IN2_BASE_OUT  [2] KEEP_ON_CHIP  [3] IN_FROM_PAGE  [4] IN_BASE_OUT  [5] CONCURRENT", "mono")
    s.text(55, 616, "eng [151:148]: lane / engine 0 or 1 (phase 3).  in2 [159:156]: ADD's second-input page, 0 = 12 (phase 3.5).", "mono")
    s.text(55, 632, "Offsets are added to FRAME_ADDR / OUT_ADDR / WEIGHT_BASE. For element-wise ops w_off carries the engine argument.", "mono")
    s.text(55, 648, "loop_gen checks a descriptor in 3 pipeline stages at start (tile <= 32 KB, multiples of 16 B): error 0x04 / 0x05.", "mono")

    # example
    s.rect(30, 690, 1340, 250, "panel", 8)
    s.text(45, 712, "Example: program 12 (REQUANT on engine 0 -> GELU on engine 1, 64 KB, 16 tiles of 4 KB)", "t")
    rows = [("layer 0", "REQUANT", "eng 0", "KEEP_ON_CHIP | CONCURRENT", "pages 0/1 -> 4/5", "LOAD from FRAME, no STORE"),
            ("layer 1", "GELU", "eng 1", "IN_FROM_PAGE | LAST", "pages 4/5 -> 8/9", "no LOAD, STORE to OUT")]
    for i, r in enumerate(rows):
        for j, (c, x) in enumerate(zip(r, (55, 140, 240, 310, 540, 700))):
            s.text(x, 740 + i * 18, c, "mono" if j else "w")
    steps = ["layer_seq: RD_DESC layer 0 -> DISPATCH to lane 0 -> CONCURRENT -> RD_DESC layer 1 -> DISPATCH to lane 1",
             "-> LAST -> BARRIER until both lanes are done -> DONE -> one interrupt.",
             "lane 0: LOAD tile t into page t%2, REQUANT into page 4 + t%2 (READY, kept), next tile when the page is EMPTY again.",
             "lane 1: waits page 4 + t%2 READY, GELU into page 8 + t%2, sets page 4 + t%2 EMPTY, STOREs page 8 + t%2.",
             "dm_cmd: lane 0's LOADs and lane 1's STOREs run on MM2S and S2MM at the same time.",
             "Board: 6,188 cycles (61 us) vs 11,862 for the same math on one engine through DDR (program 9);",
             "both engines busy together 3,016 cycles. Timeline: svg/run_sequence.svg."]
    for i, t in enumerate(steps):
        s.text(55, 790 + i * 18, t, "s")
    s.save(ROOT / "docs/svg/control_unit.svg")


# ============================================================================
# 4. engines and crossbar
# ============================================================================
def engine():
    s = Svg(1400, 900, "Engines, crossbar and page banks (phase 5.4)")
    s.rect(30, 50, 640, 480, "panel", 8)
    s.text(45, 72, "router_b: 6 engine ports x 16 page banks", "t")
    ports = ["e0 out (write)", "e1 out (write)", "e0 in", "e0 w", "e1 in", "e1 w"]
    for i, p in enumerate(ports):
        s.text(60, 125 + i * 40, p, "s")
        s.text(60, 139 + i * 40, f"priority {i}", "tag")
    for j in range(16):
        x = 200 + j * 28
        s.text(x + 10, 100, str(j), "xs", "middle")
        for i in range(6):
            s.rect(x, 110 + i * 40, 22, 30, "custom", 3, "#f0fdf4")
    for i, j in ((0, 4), (1, 8), (2, 0), (4, 5)):
        s.rect(200 + j * 28, 110 + i * 40, 22, 30, "custom", 3, "#4ade80")
    s.text(200, 375, "green: one cycle of program 12 (e0 reads page 0, writes 4; e1 reads 5, writes 8)", "xs")
    s.text(45, 400, "The page id travels in the port address {0, page[3:0], word[10:0]}:", "s")
    s.text(45, 416, "no select signals. The page table never gives one page to two ports;", "s")
    s.text(45, 432, "if it happened, the priority above decides and simulation prints an error.", "s")
    s.text(45, 456, "Read data: from the page that port addressed 2 cycles earlier", "s")
    s.text(45, 472, "(URAM output register on since phase 3.5). 4.8 K LUT.", "s")
    s.text(45, 496, "page_mem: 16 x 32 KB, each 2 URAM288 (xpm_memory_tdpram), port A for", "s")
    s.text(45, 512, "the DataMover writer / reader and the CPU, port B for the crossbar.", "s")

    s.rect(690, 50, 680, 480, "panel", 8)
    s.text(705, 72, "Engine pipeline (engine and engine_1, same RTL)", "t")
    stg = [("read", "addr {page, word}", "#bfdbfe"), ("p0", "URAM output reg", "#bfdbfe"), ("p1", "data -> d_in, d_w", "#ddd6fe"),
           ("p2", "16 lanes compute", "#fde68a"), ("res", "result register", "#fde68a"), ("write", "out port", "#bbf7d0")]
    for i, (n, d, c) in enumerate(stg):
        x = 710 + i * 108
        s.rect(x, 95, 100, 60, "custom", 6, c)
        s.text(x + 50, 118, n, "w", "middle")
        s.text(x + 50, 136, d, "xs", "middle")
        if i:
            s.line([(x - 8, 125), (x - 1, 125)], "ctrl", False, True)
    s.text(705, 180, "One 128-bit word (16 INT8 lanes) per cycle; a 4 KB tile = 256 words + 5 cycles.", "s")
    ops = [("F0", "TEST_COPY", "y = x"), ("10", "RELU", "y = max(x, 0)"), ("11", "GELU", "y = LUT[x], Q4.4 (BRAM)"),
           ("12", "REQUANT", "y = sat8(((x*M + r) >>> S) + zp), M 16-bit"),
           ("13", "ADD", "y = sat8(((a*Ma + b*Mb + r) >>> S) + zp), b via w port"),
           ("14", "ARGMAX", "index of the largest of C channels, 1 byte / pixel"),
           ("16", "LAYERNORM", "per token: sum, sum^2, rsqrt ROM, (x^ + b) M >>> S (engine 0)"),
           ("17", "LUT", "y = table[x], 256 entries loaded per layer (engine 0)"),
           ("18", "UPSAMPLE", "bilinear x2 / x4 / x8, row buffer + sliding pair (engine 0)")]
    for i, (c, n, d) in enumerate(ops):
        s.text(710, 210 + i * 18, c, "mono")
        s.text(740, 210 + i * 18, n, "w")
        s.text(830, 210 + i * 18, d, "s")
    s.text(705, 374, "Engine interface (every engine, ARCHITECTURE.md 5.5)", "w")
    sig = ["in:  eng_start, eng_op[8], eng_arg[32], eng_in_page, eng_in2_page, eng_out_page,",
           "     eng_len[16] (words, <= 2048), abort",
           "out: eng_busy (also PERF_ENGx), eng_done / eng_err pulses",
           "ports: in, w (read, 4-cycle), out (write) BRAM masters to router_b"]
    for i, t in enumerate(sig):
        s.text(710, 392 + i * 16, t, "mono")
    s.text(705, 462, "Engine 0: vector unit + LayerNorm unit + 16 LUT tables + UPSAMPLE unit (phases 5.2, 5.4).", "s")
    s.text(705, 478, "Page reads take 4 cycles since phase 4.4; WNS +0.117 ns at 142.857 MHz, 704 DSP in the design.", "s")
    s.text(705, 498, "engine_1 = the vector unit (no LayerNorm / LUT) + 16 x 16 INT8 matmul (op 0x20)", "s")
    s.text(705, 512, "+ ATTN (0x21) + depthwise 3 x 3 (op 0x15); same interface and crossbar ports.", "s")

    s.rect(30, 550, 1340, 320, "panel", 8)
    s.text(45, 572, "Board tests of the engines (simple_test [14]-[16], [21])", "t")
    rows = ["[14] GELU 8x64x32 (16 KB tile, engine 1), REQUANT 32x32x64 (2 KB tiles, 512 B rows), RELU 64x128x16 (8 KB tiles),",
            "     REQUANT saturating M = 127, COPY 4x512x16 (32 KB tiles), GELU at 16-B aligned offsets: bit-exact, nothing written past the end",
            "[15] REQUANT M = 1, -1, 300, -32768, 32767, 5, -3, 1000 with S 0..15, zp -128..127: bit-exact on random data",
            "[16] ADD with the second input in pages 6/7 (in2_page), two ADDs at the same time on both engines (pages 12/13 and 6/7)",
            "     -> found and fixed a dm_cmd queue-full bug (4 LOAD jobs, pointer wrap)",
            "[21] tile size, 64 KB:   GELU one engine      REQUANT -> GELU two engines",
            "       4 KB tiles           5,925 cycles         6,198 cycles",
            "       8 KB tiles           5,876                6,404",
            "      16 KB tiles           6,646                7,683",
            "      32 KB tiles           8,599               10,661",
            "     small tiles win: more tiles overlap LOAD / COMPUTE / STORE; 32 KB tiles leave the pipeline mostly empty."]
    for i, t in enumerate(rows):
        s.text(55, 597 + i * 22, t, "mono")
    s.save(ROOT / "docs/svg/engine.svg")


# ============================================================================
# 5. run sequence from a simulation trace
# ============================================================================
def intervals(path):
    ev = {}
    open_ = {}
    end = 0
    for ln in Path(path).read_text().splitlines():
        p = ln.split()
        if p[0] == "END":
            end = int(p[1]); continue
        k, on, t = p[0], int(p[1]), int(p[2])
        pg = p[3] if len(p) > 3 else ""
        if on:
            open_[k] = (t, pg)
        elif k in open_:
            t0, pg0 = open_.pop(k)
            ev.setdefault(k, []).append((t0, t, pg0))
    return ev, end


def run_sequence():
    s = Svg(1400, 600, "One run on the timeline: REQUANT -> GELU on 64 KB (simulation trace)")
    tracks = [("LD", "MM2S: LOAD data", "#bfdbfe"), ("E0", "engine 0", "#fde68a"), ("E1", "engine 1", "#fdba74"),
              ("ST", "S2MM: STORE data", "#fecaca")]
    sc = 1 / 9.6                            # px per cycle: program 9 (11,370 cycles) fits
    for row, (path, title, sub) in enumerate((
            (ROOT / "sim/traces/prog12.txt", "program 12: engine 0 -> engine 1, pipelined through pages 4 / 5",
             "LOAD and STORE overlap, engine 1 works on tile t while engine 0 does t+1"),
            (ROOT / "sim/traces/prog9.txt", "program 9: one engine, REQUANT to DDR, then GELU from DDR",
             "two layers one after the other, twice the DDR traffic"))):
        ev, end = intervals(path)
        y0 = 60 + row * 260
        s.rect(30, y0, 1340, 240, "panel", 8)
        s.text(45, y0 + 22, title, "t")
        s.text(45, y0 + 38, sub + f"; {end:,} cycles", "tag")
        for i, (k, name, col) in enumerate(tracks):
            y = y0 + 55 + i * 40
            s.text(45, y + 20, name, "s")
            for (a, b, pg) in ev.get(k, []):
                s.rect(170 + a * sc, y + 4, max((b - a) * sc, 1.5), 24, "custom", 2, col)
                if (b - a) * sc > 24 and pg not in ("", "x"):
                    s.text(170 + a * sc + 3, y + 21, f"p{pg}", "xs")
        s.rect(170 + end * sc - 1, y0 + 50, 2, 165, "custom", 0, "#111827")
        xe = 170 + end * sc
        s.text(xe - 4 if xe > 1280 else xe + 4, y0 + 62, f"done {end:,}", "xs", "end" if xe > 1280 else "start")
        for c in range(0, 12000, 2000):
            s.text(170 + c * sc, y0 + 230, f"{c}", "xs", "middle")
    s.text(45, 590, "Trace: sim/tb_trace.v (accel_sys.v model, DataMover latency calibrated to the board). Board: program 12 6,188, program 9 11,862 cycles.", "tag")
    s.save(ROOT / "docs/svg/run_sequence.svg")



# ============================================================================
# 6. a whole frame (phases 5.5 - 5.7)
# ============================================================================
FRAME_OPS = [  # (part, layers, ms phase 5.5, ms phase 5.7), board, 512 x 512 (PHASE5_RESULTS.md)
    ("attention (ATTN)", 8, 52.6, 37.1), ("Mix-FFN FC1 / FC2", 16, 50.4, 35.1),
    ("decoder ADD / ReLU / ARGMAX", 5, 13.3, 13.3), ("Q / K / V / O", 32, 14.5, 12.0),
    ("patch embeddings", 4, 20.5, 11.5), ("decoder matmuls", 5, 13.4, 11.1), ("DWCONV", 8, 10.2, 10.2),
    ("decoder upsample", 3, 18.6, 9.2), ("SR conv", 6, 8.4, 4.3), ("GELU table", 8, 4.2, 4.2),
    ("residual ADD", 16, 4.0, 4.0), ("LayerNorm", 30, 3.8, 3.8)]


def frame():
    import json
    s = Svg(1500, 870, "SegFormer-B0 on the KR260: a 512 x 512 frame from one start (phase 5.7)")
    # ---- flow ----
    s.box(30, 60, 210, 100, "ext", "RGB image", None, ["512 x 512 x 3 (one half of a", "1024 x 512 Cityscapes frame)"])
    s.box(270, 60, 240, 100, "vivado", "A53 CPU: input step", None,
          ["768-entry table (normalise + scale)", "+ im2col 7 x 7 / 4 -> 16 384 x 160 B", ("106 ms (plain C, one core)", "bl")])
    s.line([(240, 110), (266, 110)], "axi")
    s.line([(510, 110), (536, 110)], "axi")
    s.rect(540, 50, 930, 330, "frame", 10)
    s.text(555, 72, "Accelerator program: 141 layers, one start, one interrupt (155.8 ms)", "t")
    st = [("stage 1", "128 x 128 x 32", "1 head"), ("stage 2", "64 x 64 x 64", "2 heads"),
          ("stage 3", "32 x 32 x 160", "5 heads"), ("stage 4", "16 x 16 x 256", "8 heads")]
    for i, (n, sh, at) in enumerate(st):
        x = 555 + i * 180
        s.box(x, 85, 170, 175, "custom", n, sh, [
            "patch embed (CONV)", "LayerNorm", "2 blocks, each:", " LN Q SR LN K V", " ATTN " + at,
            " O ADD LN FC1", " DWCONV GELU FC2 ADD", "LayerNorm (out)"], mono=True, lh=13)
        if i:
            s.line([(x - 10, 172), (x - 2, 172)], "axi")
    s.box(1275, 85, 180, 175, "custom", "decoder (folded)", "4 x MATMUL C -> 256", [
        "UPSAMPLE x2 / x4 / x8", "3 x ADD, ReLU", "classifier 256 -> 32", "ARGMAX -> 128 x 128", "class map"], mono=True, lh=13)
    s.line([(1265, 172), (1273, 172)], "axi")
    s.text(555, 285, "engine 0 (lane 0): LayerNorm, GELU table, ADD, ReLU, UPSAMPLE, ARGMAX", "s")
    s.text(555, 302, "engine 1 (lane 1): MATMUL, CONV (im2col gather), ATTN, DWCONV  ->  busy 76 % of the frame", "s")
    s.text(555, 319, "every layer output stays in DDR (80 MB arena): all 141 checked bit-exact against the INT8 model", "s")
    s.text(555, 336, "weights 3.57 MB, loaded per layer by the DataMover; layers run one after the other (engine overlap: next)", "tag")
    s.text(555, 358, "Real Cityscapes images: mIoU 63.2 % (float model on the same tiles 65.3 %); board = INT8 model on every pixel", "tag")
    # ---- bars: time per part ----
    x0, y0, wbar = 30, 420, 560
    s.rect(x0, y0, 720, 420, "panel", 8)
    s.text(x0 + 15, y0 + 24, "Board time per part of the model (ms per 512 x 512 frame)", "t")
    s.rect(x0 + 450, y0 + 36, 14, 10, "ext", 2, fill="#d1d5db")
    s.text(x0 + 470, y0 + 45, "phase 5.5 (214.0 ms)", "xs")
    s.rect(x0 + 590, y0 + 36, 14, 10, "ext", 2, fill="#ea580c")
    s.text(x0 + 610, y0 + 45, "phase 5.7 (155.8 ms)", "xs")
    mx = 55.0
    for i, (n, nl, a, b) in enumerate(FRAME_OPS):
        y = y0 + 64 + i * 29
        s.text(x0 + 205, y + 12, f"{n} ({nl})", "s", "end")
        s.rect(x0 + 215, y, a / mx * 470, 11, "ext", 1, fill="#d1d5db")
        s.rect(x0 + 215, y + 12, b / mx * 470, 11, "ext", 1, fill="#ea580c")
        s.text(x0 + 220 + b / mx * 470, y + 22, f"{b:.1f}" + ("" if a == b else f"  (was {a:.1f})"), "xs")
    # ---- platform comparison ----
    cmp_ = {}
    for k in ("cpu", "cuda"):
        f = ROOT / "data/compare" / f"{k}.json"
        if f.exists():
            cmp_[k] = json.loads(f.read_text())
    x1 = 770
    s.rect(x1, y0, 700, 420, "panel", 8)
    s.text(x1 + 15, y0 + 24, "One 1024 x 512 Cityscapes image (two 512 x 512 halves), image to class map", "t")
    hdr = ["", "PyTorch CPU", "PyTorch CUDA", "KR260 FPGA"]
    rows = [["device"], ["model / precision"], ["inference, 2 halves"], ["image to class map"],
            ["throughput (halves / s)"], ["power while running"], ["energy per image"], ["mIoU on this image"]]
    def val(k, key, fmt):
        r = cmp_.get(k)
        return fmt(r) if r else "(not run)"
    cpu_inf = val("cpu", 0, lambda r: f"{r['stages_ms']['inference']:.0f} ms")
    cuda_inf = val("cuda", 0, lambda r: f"{r['stages_ms']['inference']:.0f} ms")
    fp = dict(FRAME_FPGA)
    if "cpu" in cmp_:                      # PNG decode + resize run on the PC for every platform
        fp["host"] = cmp_["cpu"]["stages_ms"]["decode"] + cmp_["cpu"]["stages_ms"]["resize"]
    rows[0] += [val("cpu", 0, lambda r: "i5-12450HX, " + str(r["threads"]) + " threads"),
                val("cuda", 0, lambda r: r["name"].replace("NVIDIA GeForce ", "")), "K26 SOM, PL 142.857 MHz"]
    rows[1] += ["SegFormer-B0 fp32", "SegFormer-B0 fp32", "SegFormer-B0 INT8"]
    rows[2] += [cpu_inf, cuda_inf, f"{2 * fp['accel']:.0f} ms"]
    rows[3] += [val("cpu", 0, lambda r: f"{r['total_ms']:.0f} ms"), val("cuda", 0, lambda r: f"{r['total_ms']:.0f} ms"),
                f"{fp['host'] + 2 * (fp['prep'] + fp['accel']):.0f} ms"]
    rows[4] += [val("cpu", 0, lambda r: f"{2000 / r['stages_ms']['inference']:.1f}"),
                val("cuda", 0, lambda r: f"{2000 / r['stages_ms']['inference']:.1f}"), f"{1000 / fp['accel']:.1f}"]
    rows[5] += [val("cpu", 0, lambda r: f"CPU pkg {r['cpu_pkg_w']:.1f} W" if r.get("cpu_pkg_w") else "CPU pkg n/a"),
                val("cuda", 0, lambda r: f"GPU {r['gpu_w']:.1f} W" + (f" + CPU {r['cpu_pkg_w']:.1f} W" if r.get("cpu_pkg_w") else "")),
                f"SOM {fp['som_run']:.2f} W ({fp['som_run'] - fp['som_idle']:+.2f} vs idle)"]
    rows[6] += [val("cpu", 0, lambda r: f"{r['cpu_pkg_w'] * r['stages_ms']['inference'] / 1000:.1f} J" if r.get("cpu_pkg_w") else "n/a"),
                val("cuda", 0, lambda r: f"{(r['gpu_w'] + (r.get('cpu_pkg_w') or 0)) * r['stages_ms']['inference'] / 1000:.2f} J" if r.get("gpu_w") else "n/a"),
                f"{fp['som_run'] * 2 * fp['accel'] / 1000:.2f} J"]
    mi = {}
    af = ROOT / "data/compare/agreement.json"
    if af.exists():
        mi = json.loads(af.read_text()).get("miou", {})
    rows[7] += [f"{mi['PyTorch CPU (fp32)']:.1f} %" if "PyTorch CPU (fp32)" in mi else "-",
                f"{mi['PyTorch CUDA (fp32)']:.1f} %" if "PyTorch CUDA (fp32)" in mi else "-",
                f"{mi['KR260 FPGA accelerator (INT8)']:.1f} %" if "KR260 FPGA accelerator (INT8)" in mi else "-"]
    cx = [x1 + 15, x1 + 215, x1 + 375, x1 + 535]
    for j, h in enumerate(hdr):
        s.text(cx[j], y0 + 56, h, "t")
    for i, r in enumerate(rows):
        y = y0 + 84 + i * 30
        for j, c in enumerate(r):
            s.text(cx[j], y, c, "s" if j else "w")
    s.text(x1 + 15, y0 + 344, "Power: CPU = Intel RAPL package; GPU = nvidia-smi board power; FPGA = INA260 on the K26 SOM 5 V supply", "xs")
    s.text(x1 + 15, y0 + 360, "(PS + PL + DDR). Different boundaries: the laptop numbers exclude its RAM, board and screen.", "xs")
    s.text(x1 + 15, y0 + 376, "FPGA image to class map: PNG decode + resize on the PC, then on the board per half: A53 input step + accelerator.", "xs")
    s.text(x1 + 15, y0 + 392, "PyTorch runs the float model; the FPGA the INT8 model (bit-exact with its Python reference).", "xs")
    s.save(ROOT / "docs/svg/segformer_frame.svg")


FRAME_FPGA = {"accel": 155.81, "prep": 105.84, "host": 0.0, "som_idle": 3.702, "som_run": 4.345}

if __name__ == "__main__":
    arch()
    data_mover()
    control_unit()
    engine()
    run_sequence()
    frame()
