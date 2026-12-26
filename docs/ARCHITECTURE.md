# SegFormer FPGA Accelerator: System Architecture (Outer Shell)

Model-aware hardware acceleration of SegFormer-B0 for real-time semantic
segmentation on the AMD Xilinx K26 SOM (`xck26-sfvc784-2LV-c`, board part
KR260 SOM).

This document describes the **outer architecture** as built in the Vivado block
design `design_1`: how the accelerator sits next to the Zynq UltraScale+ PS, how
data moves between DDR and on-chip memory, and how the Control Unit (CU) drives
everything. Vivado IP is used wherever one exists; custom RTL only where no IP
fits (register behaviour, control unit, engine-side routing, compute engine).

![Architecture](accel_shell_arch.svg)

**Status legend** used below: ✅ implemented, simulated and tested on the
KR260 board · 🟡 partly implemented · ⬜ planned.

**Phase 6:** a 16 × 32 array (512 MACs), UPADD, layers chained on chip by the compiler
and a faster CPU input step. A 512 × 512 frame: 76.9 ms (12.9 FPS), 12.8 FPS end to end
([PHASE6_RESULTS.md](PHASE6_RESULTS.md)).

**Phase 5.7 (tag `v0.16-phase5.7`):** the matmul unit double-buffers its
weights (two banks, loader and streamer side by side, the bank carried with each
token), so passes run back to back; UPSAMPLE tiles are whole output rows with
all channels. A 512 × 512 frame: 155.8 ms (6.4 FPS), was 214.0 ms.

**Phase 5.6 (tag `v0.15-phase5.6`):** on real Cityscapes images the board's
class maps equal the INT8 model on every pixel; mIoU 63.2 % against 65.3 % for
the float model on the same 512 × 512 tiles (pixel accuracy 96.4 % / 96.5 %).

**Phase 5.5 (tag `v0.14-phase5.5`):** the whole SegFormer-B0 runs as one
program: `scripts/seg_program.py` compiles the INT8 graph into 141 descriptors,
a weight blob and a DDR plan; the CPU only prepares the input (table + im2col).
A 512 × 512 frame takes 214 ms (4.6 FPS) on the board, every layer bit-exact
with the INT8 reference. Results: [PHASE5_RESULTS.md](PHASE5_RESULTS.md).

**Phase 5.4 (tag `v0.13-phase5.4`):** convolutions as MATMUL on an im2col
gather built by `loop_gen` (CONV 0x22: SR convs, stage 2–4 patch embeddings,
§5.11) and a bilinear UPSAMPLE unit in engine 0 (0x18). With 5.2–5.4 every op of
the INT8 SegFormer-B0 graph has hardware; the stage-1 patch embedding's input is
im2col'd by the CPU.

**Phase 5.3 (tag `v0.12-phase5.3`):** attention as one fused op (ATTN 0x21)
in engine 1's matmul unit (§5.10): QK^T, softmax and P·V of a head on chip,
bit-exact on the board, including SegFormer-B0's full stage-1 attention
(16,384 queries × 256 keys, 13.5 ms) and stage 4 (8 heads, 1.76 ms).

**Phase 5.2 (tag `v0.11-phase5.2`):** engine 0 gains LAYERNORM (op 0x16, a
streaming unit, §5.9) and LUT (op 0x17, a 256-entry table per layer), both with
a parameter block loaded once per layer. Bit-exact with `scripts/int_ops.py` on
the board, including SegFormer-B0's stage-1 ln1 (128 × 128 tokens, 279 µs) and
GELU (2 MB, 1.0 ms); ln2 → FC1 across the two engines costs no more than FC1.

**Phase 5.1 (tag `v0.10-phase5.1`):** whole SegFormer-B0 as an INT8
integer graph in Python (`scripts/seg_int8.py`, `scripts/int_ops.py`), the
golden model for the phase 5 RTL. The decoder is folded (7.84 → 3.55 GMAC per
frame); integer specs for LayerNorm, softmax, table lookup and upsample are in
§5.8. Results: [PHASE5_RESULTS.md](PHASE5_RESULTS.md).

**Phase 4.4 (tag `v0.9-phase4.4`):** `pl_clk0` raised from 100 to
142.857 MHz (IOPLL / 7) after pipelining the crossbar (registered requests
and read data, page read latency 2 → 4 cycles), the vector engine (extra
stage after the multiplier) and the matmul / DWCONV read chains; WNS
+0.125 ns. Every program is 1.39–1.41× faster on the board (FC1 2.13 ms,
DWCONV 1.55 ms, 31.4 GMAC/s on FC1).

**Phase 4.3 (tag `v0.8-phase4.3`):** `engine_1` also holds a depthwise 3 × 3
unit (§5.7). Program 14 runs SegFormer-B0's stage-1 FC1 → DWCONV with real
weights: FC1 3.0 ms, DWCONV 2.2 ms, both bit-exact against the integer model
and within 1 / 2 LSB of PyTorch. 600 DSP, 47.4 K LUT, WNS +0.284 ns.

**Phase 4.1 (tag `v0.6-phase4.1`):** `engine_1` now also holds a 16 × 16
INT8 matmul unit (§5.6): MATMUL layers with weights streamed from DDR in
32 KB chunks, per-channel requant fused, bit-exact against the Python and C
references; up to 20.2 GMAC/s on the board, FC1 + GELU of a SegFormer stage-1
Mix-FFN (64 × 64 tokens) in 796 µs with the two engines pipelined. 418 DSP,
WNS +0.757 ns. Results: [PHASE4_RESULTS.md](PHASE4_RESULTS.md).

**Phase 3 (tag `v0.4-phase3`):** two vector
engines, each with its own loop generator (lane), share 16 page banks of 32 KB
in URAM through a crossbar; layers on different engines run at the same time
and synchronise through page states only. On the board REQUANT → GELU on 64 KB
takes 132 µs pipelined across the two engines (program 12) and 110 µs as two
parallel halves (program 13), against 265 µs on one engine through DDR; the
DataMover is drained on errors and soft reset. **Phase 3.5** (tags
`v0.5-phase3.5`, `v0.5.1-phase3.5`) splits LOAD and STORE into independent stream paths with
several commands in flight: 64 KB GELU 59 µs (was 133), REQUANT → GELU on two
engines 61 µs, up to 2.2 GB/s of DDR traffic. Timing at 100 MHz: WNS
+0.594 ns. `simple_test` runs 77 checks in 22 groups on the board (shapes,
REQUANT corner cases, concurrent ADDs, high DDR, 300-run stress, DataMover
DECERR, …), all pass. Results and analysis: [PHASE3_RESULTS.md](PHASE3_RESULTS.md).

**Phase 2 state (tag `v0.3-phase2`):** the bitstream
meets timing at 100 MHz (WNS +0.560 ns). On the KR260 `simple_test` passes
every check (`RESULT: PASS`) and `accel_demo` passes: registers, buffers,
DataMover, all twelve built-in programs bit-exact, interrupt 121, error path,
watchdog and soft reset, multi-tile layers from one start, layer chaining
through DDR and fused on-chip, a residual block `x + GELU(REQUANT(x))` on
64 KB from one start (two-input ADD), ARGMAX to a class map, and programs
written into the descriptor RAM by the CPU at run time. A 64 KB GELU from one
start takes 133 µs, against 2,502 µs when the CPU drives 16 separate runs. Build and test instructions:
[BUILD_AND_TEST.md](BUILD_AND_TEST.md). Next steps, phase by phase:
[ROADMAP.md](ROADMAP.md).

### Diagrams

| Diagram | Shows |
|---|---|
| [accel_shell_arch.svg](accel_shell_arch.svg) | the whole block design (above), phase 3.5 |
| [svg/control_unit.svg](svg/control_unit.svg) | `layer_seq` dispatch FSM, page states, descriptor layout, program 12 step by step |
| [svg/data_mover.svg](svg/data_mover.svg) | phase 3 loopback vs phase 3.5 LOAD / STORE paths, `dm_cmd` queues, command word, board speed-ups |
| [svg/engine.svg](svg/engine.svg) | `router_b` crossbar (6 ports x 16 pages), engine pipeline, ops, interface, board tests of the engines |
| [svg/run_sequence.svg](svg/run_sequence.svg) | timeline of programs 12 and 9 from a simulation trace (MM2S, engines, S2MM) |

All diagrams are generated by `scripts/gen_svg.py` (the timeline from
`sim/traces/*.txt`, made by `sim/tb_trace.v`).

---

## 1. Design principles

1. **DDR is the main store; on-chip memory is a tile cache.** One frame,
   the weights (≈3.7 MB INT8) and the larger intermediate feature maps do not
   fit on-chip (K26: ≈0.6 MB BRAM + ≈2.25 MB URAM). Data is moved in tiles.
2. **The accelerator is self-driving (model-aware).** The CPU does not send
   instructions. The CU walks a fixed per-layer schedule stored on-chip.
3. **Schedule as data, control as logic.** The *what* (one descriptor per
   layer) lives in a ROM; the *how* (tile loops, address generation, paging)
   is hardwired RTL. Changing the schedule does not need a new implementation
   run.
4. **One interrupt per frame.** No per-tile or per-layer interrupts.
5. **Same shell from first test to final model.** Only the ROM contents and
   the compute engine change.
6. **Vivado IP first.** Data movement, interconnect, memories and the ROM are
   catalog IP; every block is visible at the top level of `design_1`.

---

## 2. Block overview

### 2.1 Vivado IP (from the IP catalog)

| BD cell | IP | Role |
|---|---|---|
| `zynq_ultra_ps_e_0` | Zynq UltraScale+ MPSoC | A53 CPU, GIC, DDR controller. Ports: `M_AXI_HPM0_FPD` (32-bit), `S_AXI_HP0_FPD`, `S_AXI_HP1_FPD`, `S_AXI_HP3_FPD` (128-bit, phase 8.1), `pl_ps_irq0`, `pl_clk0` (166.665 MHz), `pl_resetn0` |
| `proc_sys_reset_0` | Processor System Reset | `interconnect_aresetn` → SmartConnects, `peripheral_aresetn` → all other AXI blocks, `peripheral_reset` → CU reset |
| `smartconnect_ctrl` | SmartConnect (1 S × 4 M) | HPM0 → `seg_accel_regs_0` (M00) and the three BRAM controllers (M01 act, M02 wgt, M03 out: CPU debug path into the pages) |
| (until phase 7: `smartconnect_data`) | SmartConnect (3 S × 4 M) | removed in phase 8.1: every DataMover channel has its own HP port |
| `axi_datamover_0` | AXI DataMover — **Data Mover** | MM2S (LOAD path a) → HP0, S2MM (STORE) → HP3; Full mode, 128-bit memory and stream, 64-bit address, burst 64, BTT 23 bits |
| `axi_datamover_1` | AXI DataMover | MM2S only (LOAD path b, phase 8.1) → HP1, same settings |
| (until phase 3: `dm_fifo`) | AXI4-Stream Data FIFO | MM2S → S2MM loopback; removed in phase 3.5 (MM2S and S2MM now stream to / from `dm_cmd`) |
| `act_bram_ctrl`, `wgt_bram_ctrl`, `out_bram_ctrl` | AXI BRAM Controller | AXI4, 128-bit, one BRAM port each → `page_mem` port A (act window 256 KB, wgt / out 128 KB) |
| (phase 2: `act_buf`, `wgt_buf`, `out_buf`) | Block Memory Generator | replaced in phase 3 by `page_mem` (URAM; the BMG cannot target URAM) |
| `desc_rom` | Block Memory Generator | Stand-alone **Simple Dual Port RAM**, 256 × 256-bit. Port A (write) ← `seg_accel_regs_0` `prog_we` / `prog_addr` / `prog_wdata`; port B (read) → `layer_seq`, output register (2-cycle read). Power-on contents `rtl/mem/desc_rom.coe` (programs 0–11). The name stays `desc_rom`. |
| `irq_concat` | Concat (`ilconcat`) | `In0` ← `seg_accel_regs_0/irq` → `pl_ps_irq0[0]` |
| `cu_rst_or` | Utility Vector Logic (OR) | CU reset = `peripheral_reset` OR `soft_reset` |
| ILA / System ILA | | debug only, added when needed |

### 2.2 Vivado-generated template (edited by us)

| BD cell | Source | Our edits |
|---|---|---|
| `seg_accel_regs_0` (`ip_repo/seg_accel_regs_1_0`) | *Tools → Create and Package New IP → Create AXI4 Peripheral* (AXI4-Lite slave, 32-bit registers, 8-bit address since v2) | Write channel rewritten (AW and W accepted in any order — the template could pair data with the wrong address), self-clearing `start` / `soft_reset`, W1C `IRQ_STATUS`, read-only status registers, `CYCLES` counter, ports to the CU and `irq` (interrupt interface, level-high). v2 (phase 2): `VERSION`, `WDT_LIMIT` → `loop_gen`, `PROG_*` → descriptor RAM write port |

There is no catalog IP that is a configurable register map (AXI GPIO has only
two 32-bit channels and no W1C; AXI Register Slice is a pipeline stage).

### 2.3 Custom RTL (module references, `rtl/`)

| BD cell | File | Role | Status |
|---|---|---|---|
| `layer_seq` | `seg_accel_seq.v` | **Layer Sequencer**: reads the program directory and descriptors from `desc_rom`, runs one layer at a time | ✅ |
| `loop_gen` | `seg_accel_loopgen.v` | **Tile / Loop Generator**: turns a descriptor into LOAD → COMPUTE → STORE, three overlapped FSMs over the tile grid, second input for ADD | ✅ |
| `page_table` | `seg_accel_page_table.v` | **Page Table / Scoreboard**: state of every on-chip page; one set port per lane, cleared on abort | ✅ |
| `dm_cmd` | `seg_accel_dm_cmd.v` | **DataMover command generator**: one LOAD/STORE/COPY → per-row MM2S + S2MM commands; checks status bytes. Phase 8.1: two LOAD paths (`seg_accel_dm_load.v`). Phase 3: two command ports (one per lane, round robin), drains the DataMover on abort / soft reset, reset by `peripheral_reset` only | ✅ |
| `loop_gen_1` | `seg_accel_loopgen.v` | lane 1: the same loop generator for engine 1 (phase 3) | ✅ |
| `router_b` | `seg_accel_router_b.v` | **Data Router B**, a crossbar since phase 3: 2 engines × {in, w, out} → port B of any of the 16 pages; the page id is in the port address | ✅ |
| `page_mem` | `seg_accel_page_mem.v` | **Page memory** (phase 3): 16 × 32 KB pages, each its own bank of 2 URAM288 (`xpm_memory_tdpram`); port A ← the three AXI BRAM Controllers, port B ← `router_b` | ✅ |
| `engine` | `seg_accel_engine.v` (+ `seg_accel_gelu_lut.v`) | **Vector engine**: 16 INT8 lanes: COPY, RELU, GELU, REQUANT, ADD, ARGMAX | ✅ |
| `engine_1` | `seg_accel_engine_mm.v` → `seg_accel_engine.v` + `seg_accel_mm.v` | **Engine 1** (phase 4): the same vector unit + a 16 × 32 INT8 matmul unit (16 × 16 before phase 6.1) (op 0x20) + a depthwise 3 × 3 unit (op 0x15, `seg_accel_dw.v`) behind one engine interface | ✅ |

---

## 3. Interfaces, wiring and address map

| Signal | Type | Width | From → To | Notes |
|---|---|---|---|---|
| Control | AXI4-Lite | 32-bit | PS HPM0 → `smartconnect_ctrl` → `seg_accel_regs_0` | CPU registers |
| CPU debug | AXI4 | 32 → 128-bit | `smartconnect_ctrl/M01`–`M03` → AXI BRAM controllers | CPU can read/write the buffers |
| MM2S | AXI4 read | 128-bit, 64-bit addr | `axi_datamover_0` → PS `S_AXI_HP0_FPD`, `axi_datamover_1` → PS `S_AXI_HP1_FPD` | the two halves of every LOAD |
| S2MM | AXI4 write | 128-bit, 64-bit addr | `axi_datamover_0` → PS `S_AXI_HP3_FPD` | STORE |
| Commands | AXI4-Stream | 104-bit | `dm_cmd` → DataMover `S_AXIS_MM2S_CMD` / `S_AXIS_S2MM_CMD` | |
| Status | AXI4-Stream | 8-bit | DataMover `M_AXIS_*_STS` → `dm_cmd` | |
| `irq` | level, active-high | 1 | `seg_accel_regs_0` → `irq_concat/In0` → `pl_ps_irq0[0]` | **GIC ID 121** |
| clock | | – | `pl_clk0`, 142.857 MHz (100 MHz up to phase 4.3) | single clock domain |

**Address map.** Since phase 8.1 the DataMovers see the DDR only; `dm_cmd` refuses
any other address with `dm_err`. The buffer windows are for the CPU:

| Region | Address | Size | Seen by |
|---|---|---|---|
| `seg_accel_regs_0` | `0xA000_0000` | 64 KB (16 regs used) | CPU |
| Act window (pages 0–7) | `0xA100_0000` | 256 KB | CPU (debug) |
| Wgt window (pages 12–15) | `0xA120_0000` | 128 KB | CPU (debug) |
| Out window (pages 8–11) | `0xA140_0000` | 128 KB | CPU (debug) |
| DDR low (HP0, HP1, HP3) | `0x0000_0000` | 2 GB | DataMover |
| DDR high (HP0, HP1, HP3) | `0x8_0000_0000` | 32 GB window | DataMover |

HP0 QSPI / OCM segments are excluded, and the CPU's own view excludes HP0
(the CPU reaches DDR directly, not out through HPM0 and back in through HP0).

**GIC ID rule (learned on the DMA test):** the SDT-flow `xparameters.h` gives
SPI numbers (`pl_ps_irq0[0]` = 89). The GIC driver needs the full ID,
**SPI + 32 = 121**. Configure the trigger as level-high (`0x1`).

**HP ports are not cache-coherent.** Flush the CPU cache before the
accelerator reads a buffer and invalidate it before the CPU reads results.

---

## 4. Register map (`seg_accel_regs_0`, 32-bit registers)

| Offset | Name | Access | Bits |
|---|---|---|---|
| 0x00 | CTRL | W (reads 0) | [0] `start` pulse, [1] `soft_reset` pulse (resets the CU and clears status / IRQ) |
| 0x04 | STATUS | RO | [0] `busy` (live), [1] `done` (sticky), [2] `error` (sticky); `start` clears done / error |
| 0x08 | IRQ_EN | RW | [0] enable done interrupt |
| 0x0C | IRQ_STATUS | R/W1C | [0] done pending. `irq = IRQ_EN[0] & IRQ_STATUS[0]` |
| 0x10 / 0x14 | FRAME_ADDR lo / hi | RW | input frame base in DDR |
| 0x18 / 0x1C | OUT_ADDR lo / hi | RW | output base in DDR |
| 0x20 / 0x24 | WEIGHT_BASE lo / hi | RW | weights + quant params base in DDR (not used yet) |
| 0x28 | PROG_SEL | RW | [3:0] ROM program (§6.4) |
| 0x2C | STOP_AT | RW | [15:0] 0 = run all; N = stop after the N-th layer |
| 0x30 | CUR_LAYER | RO | layer index currently running (0-based) |
| 0x34 | CYCLES | RO | clock cycles while `busy`, cleared on `start` |
| 0x38 | ID | RO | `0x5E6F_0001` |
| 0x3C | ERR_INFO | RO | [7:0] code, [23:8] layer, [31:24] source |
| 0x40 | VERSION | RO | `0x0003_0000` (register map v3, phase 3; v2 = `0x0002_0000`) |
| 0x44 | WDT_LIMIT | RW | per-layer watchdog in cycles; 0 = default 2²⁴ − 1 |
| 0x48 | PROG_ADDR | RW | [7:0] descriptor RAM word to write |
| 0x4C | PROG_CTRL | W (reads 0) | [0] write `PROG_DATA0–7` to word `PROG_ADDR` (one `prog_we` pulse) |
| 0x50–0x6C | PROG_DATA0–7 | RW | the 256-bit word, `PROG_DATA0` = bits [31:0] |
| 0x70 | PERF_ENG0 | RO | cycles engine 0 was busy (v3; all PERF_* count while STATUS.busy, cleared on start) |
| 0x74 | PERF_ENG1 | RO | cycles engine 1 was busy |
| 0x78 | PERF_BOTH | RO | cycles both engines were busy (overlap) |
| 0x7C | PERF_DM | RO | cycles `dm_cmd` was busy (a command or a drain) |

`ERR_INFO` values: source `0x01` descriptor / code `0x01` empty descriptor;
source `0x02` Data Mover / code `0x02` DataMover status not OKAY; source
`0x03` engine / code `0x03` unsupported op; source `0x04` loop generator /
code `0x04` watchdog timeout, code `0x05` bad descriptor (tile does not fit a
32 KB page, sizes not multiples of 16 B); source `0x01` / code `0x06` engine
id without a lane (phase 3). The layer in `ERR_INFO` is the layer of the lane
that failed; the other lane is aborted.

Writing a program at run time (driver `seg_load_program()`): write each
descriptor word (free words 0x40–0xFE), then the directory word `PROG_SEL` →
first descriptor, last. Since phase 3 the directory has 32 entries; slots
16–31 are free for run-time programs. Word 0xFF must stay zero (empty directory entries point
at it). Programs survive soft reset; reloading the bitstream restores the
`.coe` contents.

Descriptor addresses are **offsets** from `FRAME_ADDR`, `WEIGHT_BASE` and
`OUT_ADDR`, so the CPU memory map can move without rebuilding the ROM.

---

## 5. Data plane

### 5.1 Data Mover (AXI DataMover + `dm_cmd`)

Since phase 3.5, LOAD and STORE are two **independent** paths that run at
the same time. Since phase 8.1 every LOAD is split over two DataMovers with a DDR
port each (`seg_accel_dm_load`, up to 32 bytes per cycle): contiguous data at the middle,
rows alternately. Both halves go into the same page, on different 128-bit lanes; when both
want the same lane, path b waits a cycle. Transfers under 256 bytes use path a only.

```
LOAD  : DDR --MM2S a--> dm_cmd page writer a --> page_mem port A    (job ends: both halves written + all MM2S statuses)
        DDR --MM2S b--> dm_cmd page writer b --> page_mem port A
STORE : page_mem port A --> dm_cmd page reader --S2MM--> DDR        (job ends: all S2MM statuses)
```

| Op | src → dst | Use | Status |
|---|---|---|---|
| LOAD | DDR → page | frame tiles, weight blocks, spilled activations | ✅ |
| STORE | page → DDR | spilled activations, final class map | ✅ |
| COPY | page → page | re-layout, halo / overlap rows | ⬜ not in the phase 3.5 path (`dm_err`); planned as reader → writer on chip for halos |

Each direction keeps a queue of 4 jobs and sends DataMover commands ahead, so
the DDR latency of the next command hides behind the data of the current one.
A job is **2D strided** on the DDR side (`rows × row_len` bytes, DDR stride)
and contiguous in the page: one command per row, or one command for the whole
block (≤ 32 KB) when the rows are contiguous in DDR too. Until phase 3 every
transfer went MM2S → `dm_fifo` → S2MM through the AXI address map, so a LOAD
and a STORE each used both channels and never overlapped; phase 3.5 made every
DDR-bound program 2.0–2.25× faster on the board
([PHASE3_RESULTS.md](PHASE3_RESULTS.md) §8).

DataMover command word (64-bit address, 104 bits):

| Bits | Field | Value |
|---|---|---|
| [22:0] | BTT | row length in bytes (multiple of 16) |
| [23] | TYPE | 1 = INCR |
| [29:24] | DSA | 0 |
| [30] | EOF | 1 (TLAST at the end of each row) |
| [31] | DRR | 0 |
| [95:32] | SADDR | start address |
| [99:96] | TAG | 0 |

Status byte: [3:0] TAG, [4] INTERR, [5] DECERR, [6] SLVERR, [7] OKAY. Any
status without OKAY, or with an error bit, ends the layer with `dm_err`.
Burst splitting and the 4 KB rule are handled inside the DataMover.

See [svg/data_mover.svg](svg/data_mover.svg).

### 5.2 On-chip buffers: 16 page banks (`page_mem`, phase 3)

The on-chip buffers are 16 pages of 32 KB, each its **own bank** of two URAM288
(`xpm_memory_tdpram`, `MEMORY_PRIMITIVE = "ultra"`; 32 URAM in total). Two
engines can therefore use two different pages in the same cycle. **Port A** of
every page takes the LOAD / STORE data of `dm_cmd` and the CPU's debug accesses
(AXI BRAM Controller ← `smartconnect_ctrl`),
**port B** by the engines through the crossbar `router_b`, so loading and
computing never compete for a port.

| Window | Address | Size | Pages | Use today |
|---|---|---|---|---|
| act | `0xA100_0000` | 256 KB | 0–7 | inputs, on-chip intermediates (programs 12 / 13: pages 4 / 5) |
| out | `0xA140_0000` | 128 KB | 8–11 | outputs |
| wgt | `0xA120_0000` | 128 KB | 12–15 | ADD's second input (12 / 13); weights in phase 4 |

Page *p* lives at `0xA100_0000 + p × 32 KB` (p = 0..7) or
`0xA140_0000 + (p − 8) × 32 KB` (p = 8..11) or `0xA120_0000 + (p − 12) × 32 KB`
(p = 12..15); `page_mem` picks the page from the controller's byte address.
Since every page is a separate bank, any page can be any layer's input or
output (phase 2 required input and output in different buffers).

Port A: 32-bit byte address, 16 byte write enables, 128-bit data, 1-cycle read
latency (as the BRAM Controller expects); since phase 3.5 it is shared by
`dm_cmd`'s page writer (LOAD) and page reader (STORE) and the CPU debug path
(priority writer > reader > CPU; the CPU should use the pages only while the
accelerator is idle). Port B: 11-bit word address, whole-word writes, 2-cycle
read (URAM output register on since phase 3.5). A 32 KB page uses half
the depth of its two URAMs; 64 KB pages would double the capacity with the
same 32 URAM. The phase 2 Block Memory Generator buffers used 84 BRAM36.

K26 budget for reference: 117 K LUT, 234 K FF, 1,248 DSP, 144 BRAM36,
64 URAM.

### 5.2a Crossbar (`router_b`, phase 3)

Six engine ports (engine 0 and 1 × in, w, out) to port B of the 16 pages. The
address on each engine port is `{0, page[3:0], word[10:0]}`, so no select
signals are needed: page *p* is driven by the port that addresses it in that
cycle, and read data comes from the page each read port used one cycle
earlier. The Page Table gives a page to one port at a time; if two ports still
meet on one page, the fixed priority e0 out > e1 out > e0 in > e0 w > e1 in >
e1 w decides and simulation prints an error. 4.2 K LUT.

### 5.3 Paging and the Page Table

A *page* is a fixed-size region of a buffer that holds one tile. The Page
Table keeps, for each of 16 page ids:

- `state`: EMPTY → LOADING → READY → IN_USE → DIRTY → STORING → EMPTY
- `tag`: which tile is resident (not used yet)
- `bank`: which buffer the page belongs to

`loop_gen` sets states explicitly; `dm_done` + `dm_done_page` finish the
mover's transitions on their own (LOADING → READY, STORING → EMPTY). Rules:

- COMPUTE on a page only when it is READY. ✅
- LOAD into a page only when it is EMPTY. ⬜
- An output page is reused only after its STORE has finished. ⬜

Planned **double buffering** (⬜): while the engine computes page 0, the mover
loads the next tile into page 1:

```
LOAD t0→p0 · LOAD t1→p1 · WAIT p0 · COMPUTE p0→o0
LOAD t2→p0 (after p0 released) · WAIT p1 · COMPUTE p1→o1
STORE o0→DDR · … · DONE
```

### 5.4 Compute Engine

Streams `eng_len` 128-bit words from the input page to the output page and
applies one op to each of the 16 signed INT8 lanes (ADD also streams the same
number of words from the wgt page through the `w` port). Pipeline: read → data
from port B 4 cycles later (crossbar request register, URAM, crossbar data
register; phase 4.4) → registered → multiply / table → registered → shift,
zero point, saturate → registered result → write. The last two stages
(phase 4.4) keep the multipliers and the rounding / saturation in separate
cycles at 142.857 MHz.

| `eng_op` | Name | Operation | SegFormer use | Status |
|---|---|---|---|---|
| `0xF0` | TEST_COPY | `y = x` | bring-up | ✅ |
| `0x10` | RELU | `y = max(x, 0)` | MLP decoder (`linear_fuse` + ReLU) | ✅ |
| `0x11` | GELU | `y = LUT[x]`, Q4.4 in and out (real = int8 / 16) | every Mix-FFN | ✅ |
| `0x12` | REQUANT | `y = sat8(((x·M + round) >>> S) + zp)` | rescale INT8 between layers, add zero point | ✅ |
| `0x13` | ADD | `y = sat8(((a·Ma + b·Mb + round) >>> S) + zp)`, a = input page, b = `w` port | encoder residuals | ✅ |
| `0x14` | ARGMAX | per pixel, index of the largest of `C` = 16·wpp channels (first wins); 1 byte per pixel, 16 pixels per word | final class map | ✅ |
| `0x16` | LAYERNORM | per token, §5.8 / §5.9; engine 0 only | every LayerNorm | ✅ phase 5.2 |
| `0x17` | LUT | `y = table[x + 128]`, 256 entries per layer; engine 0 only | GELU at any scale (zero point folded into FC2) | ✅ phase 5.2 |
| `0x21` | ATTN | one head: QK^T, softmax, P·V (engine 1, matmul unit, §5.10) | every efficient-attention layer | ✅ phase 5.3 |
| `0x18` | UPSAMPLE | bilinear x2 / x4 / x8, §5.8 / §5.11; engine 0 only | folded decoder | ✅ phase 5.4 |

`eng_arg` for REQUANT: [15:0] `M` (signed), [20:16] `S`, [31:24] `zp`
(signed). ADD: [7:0] `Ma`, [15:8] `Mb` (signed 8-bit), [20:16] `S`, [31:24]
`zp`. ARGMAX: [7:0] words per pixel (`C / 16`, set by `gen_desc_rom.py`).
Other ops raise `eng_err`. The GELU table is generated by
`scripts/gen_gelu_lut.py`; layers with other scales use REQUANT before / after.

See [svg/engine.svg](svg/engine.svg).

### 5.5 Engine interface (every engine, phase 3)

| Signal | Dir | Width | Meaning |
|---|---|---|---|
| `eng_start` | in | 1 | pulse: begin one tile |
| `eng_op`, `eng_arg` | in | 8, 32 | operation and argument |
| `eng_in_page`, `eng_in2_page`, `eng_out_page` | in | 4 each | pages of the input, second input (`w` port) and output |
| `eng_len` | in | 16 | 128-bit words, 1–2048 (one page); more → `eng_err` |
| `abort` | in | 1 | drop the tile at once (from `layer_seq`) |
| `eng_busy` | out | 1 | level while working (also `PERF_ENGx`) |
| `eng_done`, `eng_err` | out | 1 each | one-cycle pulses |
| `in_port`, `w_port`, `out_port` | BRAM masters | 16-bit addr, 128-bit data | address `{0, page, word}`, 1-cycle read latency |

A new engine (matmul, DWConv) gets a `loop_gen` lane and three crossbar ports.

---

### 5.6 Matmul unit (`seg_accel_mm`, in `engine_1`, phase 4)

`out[t][n] = sat8((((Σ_k in[t][k]·W[n][k] + bias[n]) · M[n] + round) >>> S) + zp)`
for T ≤ 256 tokens (a tile of full rows), C_in = 16·KB input channels and the
16·NB output channels of one weight chunk.

- **Array (16 × 32 since phase 6.1):** 32 weight rows (one per output channel of
  a pair of 16-channel blocks, 16 input channels each) in registers; each cycle
  one token word (16 input channels) from the in page → 512 INT8 products → 32
  dot products → INT32 accumulators of that token. Two products that share the
  input byte are packed into one DSP48E2 (`seg_accel_dot4x2`: cascades of four
  DSPs, `(w_hi·2^18 + w_lo)·x` summed, low half sign-corrected), so 512 MACs
  still take 256 DSPs. One pass per 16 input channels; after the last pass bias +
  per-channel INT16 multiplier, rounding shift S and zero point zp give INT8,
  written as word `t·NB + nb` of the out page. The upper 16 results of a token
  wait in a queue for a free write cycle (the out page takes one word per
  cycle); passes of a one-pass layer (KB = 1) wait for the queue. An odd NB
  leaves half the array idle in the last pair, so the compiler prefers chunks of
  32·n channels. 512 MACs / cycle peak (73.1 GMAC/s at 142.857 MHz).
- **Weights** (w port, page `in2_page` / `+1`): per 16-channel block 6 parameter
  words (bias[16] INT32, M[16] INT16) then KB·16 weight words. A chunk of
  `tile_c` output channels is `tile_c · (C_in + 6)` bytes ≤ 32 KB; `loop_gen`
  loads chunk c + 1 into the other page while chunk c computes.
- **eng_arg:** [7:0] KB, [15:8] NB, [20:16] S, [31:24] zp; **eng_len** = T.
- **Descriptor (type 0x20):** H, W (tokens = pixels), C_in, C_out, tile_h
  (tile_w = W), `tile_c` = output channels per chunk, `in2_page` = weight page,
  [87:80] zp, [92:88] S, `w_off` from WEIGHT_BASE. Generator: `mm_layer()` in
  `gen_desc_rom.py`; driver: `SEG_OP_MATMUL`, `SEG_MM_QUANT`,
  `seg_pack_weights()`, `seg_set_weight_base()`.
- **Resources:** 288 DSP (256 array + 32 requant), ~11 K LUT, 7 BRAM36.

### 5.7 Depthwise 3 × 3 unit (`seg_accel_dw`, in `engine_1`, phase 4.3)

`out[y][x][c] = sat8((((Σ in[y+dy−1][x+dx−1][c] · w[c][dy][dx] + bias[c]) · M[c] + round) >>> S) + zp)`,
zero padding, as in every Mix-FFN (Conv2d(C, C, 3, padding 1, groups C)).

- **Tiles with halos:** `loop_gen` loads each tile_h × tile_w tile as its
  (tile_h + 2) × (tile_w + 2) × C frame, clipped to the image; `dm_cmd`'s page
  writer places the clipped rows at the frame's row pitch. The engine masks the
  frame rows / columns outside the image (edge flags in eng_arg).
- **Datapath:** per 16-channel block, the frame streams in raster order, one
  word per cycle; two line buffers (frame rows above) and a 3 × 3 window of
  registers give one output pixel per cycle: 144 multipliers (DSP48E2), a
  9-term sum, bias, INT16 multiplier, shift, zero point.
- **Weights:** per 16-channel block 15 words (9 taps, 4 bias, 2 M), 15 · C
  bytes for the layer, loaded once into `in2_page`.
- **Descriptor (type 0x15):** H, W, C (C_in = C_out = tile_c), tile_h,
  tile_w, `in2_page`, [87:80] zp, [92:88] S, `w_off`. Generator `dw_layer()`.
  `eng_len` = {tile_h, tile_w}; `eng_arg` = {zp, S, edges, C / 16}.
- **Speed:** one output word per frame word; since phase 8.2 the channel blocks
  follow each other without a gap (the next block's parameters are read into a
  second register set meanwhile), which leaves the halo as the main loss.
  **Resources:** 176 DSP, 6.6 K LUT.

### 5.8 Phase 5 integer ops (specification)

Bit-exact models in `scripts/int_ops.py`; the whole graph in
`scripts/seg_int8.py`. INT8 tokens × channels; `>>` arithmetic; `rnd` = 1 << (S − 1).

| Op | Integer definition | Parameters |
|---|---|---|
| LUT | `y = table[x + 128]` | 256 INT8 per layer (GELU: `round(gelu(x·s_in)/s_out) + zp`) |
| LAYERNORM | per token: `s = Σx`, `q = Σx²`, `d = C·x − s`, `v = C·q − s² + eps_q`; `v = m·4^k`, `m ∈ [256, 1024)`, `T = round(2^19/√m)` (table); `x̂ = (d·T + rnd) >> (19 + k − 11)` (Q.11); `y = sat8(((x̂ + bias[c])·M[c] + rnd) >> S)` | bias INT32 = round(β/γ·2^11), M INT16 per channel, S, eps_q |
| SOFTMAX (scheme B) | per row of 256 scores: `e = exp_table[max − x]` (0..127), `Σe`, `r = round(K·2^R / Σe)`; P·V output `y = sat8((Σ e·v · r + rnd) >> R)` | exp table per layer (scale of the scores), K = s_v / s_out, R |
| UPSAMPLE | bilinear, align_corners = False, factor f: per axis `i0 = ⌊max(2o + 1 − f, 0) / 2f⌋`, weights `(2f − fr, fr)` in units 1/(2f); `y = (Σ w_y w_x x + 2f²) >> log2(4f²)` | f = 2, 4, 8 |
| ADD | as op 0x13 | 8-bit Ma, Mb are enough |

Input zero points of a matmul fold into its bias (`bias −= zp·Σw`); the
GELU table output uses one.

### 5.9 LayerNorm unit (`seg_accel_ln`, in engine 0, phase 5.2)

Streams one 128-bit word per cycle; a token is C = 16·n channels (n = 1..16 words).

| Stage | What |
|---|---|
| parameters | on the first tile of a layer (`eng_arg[8]`): 1 + 6n words from the w page → `eps_q`, bias[C] (INT32), M[C] (INT16) in distributed RAM, kept for the next tiles |
| reduction | each input word read once: Σx (16-lane adder tree), Σx² (16 squares), accumulated per token; the word is kept in a 64-word ring |
| statistics | per token, pipelined: `v = C·Σx² − (Σx)² + eps_q`, bit length, `m = v / 4^k ∈ [256, 1024)`, `T = rsqrt_rom[m]` (1024 × 16 bit, `seg_accel_rsqrt_rom.v`), FIFO of (Σx, T, 8 + k) |
| output | the token's words from the ring: `d = C·x − Σx` → `d·T` → `>>> (8 + k)` (x̂, Q.11) → `+ bias` → `· M` → `>>> S`, `+ zp`, saturate → out page |

`eng_arg`: [7:0] n, [8] load parameters, [20:16] S, [31:24] zp. About 32 DSP
(d·T and (x̂ + bias)·M per lane); |bias| < 2^24. The ring bounds the words in
flight, so a token of 16 words and its statistics latency overlap the next tokens.
`loop_gen` (types 0x16 / 0x17) tiles the layer element-wise (whole tokens per
tile) and loads the parameter block from WEIGHT_BASE + w_off into in2_page once.

### 5.10 Fused attention (ATTN, op 0x21, in `seg_accel_mm`, phase 5.3)

One head (d = 32) of a tile of T queries against M ≤ 256 keys, in the matmul
unit's array (16 × 32 since phase 6.1: two key blocks and both P·V halves at once, 32 softmax lanes); bit-exact with `int_ops.attention_ref`. Separate
QK^T / softmax / P·V layers would send the T × M score matrix to DDR and back
for every head and need V transposed; the fused op keeps both on chip.

| Phase | What |
|---|---|
| parameters | first tile of a head (`eng_arg[8]`): word 1024 of the w page = {M_sc, S_sc, Kc, Rk}, words 1025–1040 = exp table → 16 lane copies (LUTRAM) |
| 1 scores | passes (key block nb, kb = 0..1): weights = 16 K rows as stored (key-major), tokens = Q words; `sc = sat8((q·k · M_sc + rnd) >> S_sc)` → local score buffer (1024 × 128 bit, BRAM) at `t·MB + nb`; row max (4-level compare tree) → `maxbuf[t]` |
| 2 softmax | every score word once: `e = exp_table[max − sc]` written back, row sum; `sum = m·2^x`, `r = min((Kc·RT[m] + 2^12) >> 13, 2^17 − 1)` (`seg_accel_recip_rom`, 512 × 16 bit), shift `Rk + 11 + x` → `rbuf[t]` |
| 3 P·V | passes (dim block nb = 0..1, key block kb): weights = V transposed while loading (16 key words → 16 columns), tokens = e words from the score buffer; output stage `ctx = sat8((acc · r[t] + rnd) >> shift[t])` |

Pages: in = Q (word 2t + kb), w = K (key j at 2j) | V (at 2M + 2j) | parameters
(word 1024), out = ctx (word 2t + nb). `eng_arg`: [7:0] MB = M / 16, [8] load
parameters. T · MB ≤ 1024 (T = 64 at M = 256). `loop_gen` (type 0x21) treats heads
as weight chunks (K_h and V_h as one 2D LOAD of 2M rows of 32 bytes, stride C;
the head's 272-byte parameter block) and loads / stores Q and ctx as T rows of
32 bytes at channel offset 32h. No new multipliers: the array, its accumulator
and output stage are reused; +5 BRAM36, ~7 K LUT (exp tables, buffers).

### 5.11 Convolution gather and UPSAMPLE (phase 5.4)

**CONV (layer type 0x22)** = MATMUL (engine 1, unchanged) on tokens gathered
by `loop_gen`: a k × k, stride s, padding p ∈ {0, 1} convolution, token = patch
in (ky, kx, c) order, K = k²·C. Per tile, output row and kernel row ky the LOAD
side sends up to three 2D DataMover commands into the token page:

| Command | DDR | Page |
|---|---|---|
| main | W − p rows of k·C bytes from input row `oy·s − p + ky`, column `s − p`, stride s·C (windows overlap) | token p, offset ky·k·C, stride K |
| first token (p = 1) | C zero bytes (zero block at WEIGHT_BASE + w_off), then (k − 1)·C bytes from column 0 | token 0 |
| top row (p = 1, oy = 0, ky = 0) | W rows of k·C zero bytes, DDR stride 0 | every token |

All but the last command of a tile are quiet LOADs (`dm_cmd` op 3, no
`dm_done`); LOADs land in order, so the page turns READY when the whole patch
tile is there. Weight chunks larger than one page (16 × (2048 + 6) bytes for the
stage-1 SR conv) continue in in2_page + 1 (the matmul unit's weight address is
12 bits). Descriptor: H × W = output grid, C_in = K, tile_w = C, [83:80] k,
[87:84] s, flags[6] = p. SR conv = kernel = stride, p = 0 (space-to-depth, no
padding); patch embeddings of stages 2–4 = 3 × 3, s 2, p 1; the stage-1 7 × 7
patch embedding on RGB (21-byte rows, not 16-byte aligned) gets its input
im2col'd by the CPU when it prepares the frame.

**UPSAMPLE (op 0x18, `seg_accel_up`, engine 0):** per output row and 16-channel
word j: A) two reads per input pixel blend the rows y0, y1 into a 256-entry row
buffer at full precision (13 bits per lane); B) one output word per cycle from a
sliding pair (R[x0], R[x1]) (x0 grows by at most one per output pixel, so one
buffer read per step), `(wx0·R0 + wx1·R1 + 2f²) >> log2(4f²)`: one rounding,
bit-exact with `upsample_ref`. `loop_gen` (type 0x18) tiles output rows (a
multiple of f) and channel chunks and loads the clipped input band per tile.
Since phase 6.2 A and B overlap on two halves of the row buffer.

**UPADD (op 0x19, `seg_accel_up`, engine 0, phase 6.2):** one level of the decoder
pyramid in one layer, `y = ReLU?(sat8((U·ma + 16·b·mb + round) >> (S + 4)))`, where U is the
unrounded × 2 bilinear sum of the in page and b (the size of the output) comes
through the w port. It replaces UPSAMPLE + ADD + RELU and their DDR round trips;
one rounding instead of three. Reference: `int_ops.upadd_ref`. The decoder
became a pyramid, `p2 = up2(f3) + f2, p1 = up2(p2) + f1, p0 = ReLU(up2(p1) + f0)`,
instead of upsampling every level straight to 128 × 128 (× 8, × 4, × 2).
Descriptor (type 0x19): H × W × C of the small input, tile_h output rows,
tile_c = C, [95:80] = b's offset (4 KB units), `in2_page`, `w_off` = {relu [21],
S [20:16], mb [15:8], ma [7:0]} → `loop_gen/eng_arg2` → `engine/eng_arg2`.
With IN_FROM_PAGE, b is the READY page `in2_page` left by a KEEP_ON_CHIP layer.

## 6. Control plane

### 6.1 Layer Sequencer (`layer_seq`): dispatch to lanes (phase 3)

A **lane** is one `loop_gen` driving one engine. The descriptor field
`engine` (`[151:148]`) picks the lane.

```
IDLE ─start─► RD_DIR ─► RD_DESC ─► DISPATCH (lane free? start it) ─► NEXT
NEXT: LAST or STOP_AT reached ─► BARRIER (all lanes idle) ─► DONE
      CONCURRENT flag         ─► RD_DESC (next layer at once)
      otherwise               ─► BARRIER ─► RD_DESC (next layer)
any error ─► ABORT (lg_abort: lanes, engines, page table, dm_cmd drain; wait dm_busy = 0) ─► DONE
```

- `RD_DIR`: read word `PROG_SEL[4:0]` (32-entry directory) → first descriptor.
- `RD_DESC`: read the descriptor (2-cycle latency); type 0 → error 0x01 "empty
  descriptor"; engine ≥ 2 → error 0x06.
- `DISPATCH`: wait until the layer's lane is idle, give it the descriptor
  (shared bus, latched by the lane) and pulse its start. Dispatch is in
  program order.
- Without `CONCURRENT` (flags bit 5) every layer waits for all earlier ones,
  exactly the phase 2 behaviour. With it, the next layer is dispatched at once,
  and layers on the two lanes run at the same time, synchronised only by page
  states: a `KEEP_ON_CHIP` producer on lane 0 and an `IN_FROM_PAGE` consumer on
  lane 1 pipeline tile by tile (program 12). A layer that reads DDR written by
  an earlier layer needs a barrier (no `CONCURRENT` on the layer before it).
- `STOP_AT` = N stops after the N-th dispatched layer and every running one.
- Errors from either lane, or descriptor errors, go to ABORT: both lanes and
  both engines stop, the page table is cleared, `dm_cmd` drains the DataMover;
  DONE (with `ERR_INFO` of the failing layer) comes only when the mover is
  quiet, so software may soft-reset and restart at once.
- In DONE, `layer_seq` sends **`done_pulse` and, if the run failed, an
  `error` pulse in the same cycle** (internal sticky `err_q`). Until commit
  `114eef7` `error` was a level held until the next start; `seg_accel_regs`
  treats `ERROR` as a pulse, so soft reset could not clear `STATUS.error` and a
  good run after a failed one also reported an error. Found on the board
  (`simple_test` [7]), reproduced in `sim/tb_status.v`.

See [svg/control_unit.svg](svg/control_unit.svg).

### 6.2 Tile / Loop Generator (`loop_gen`)

✅ A layer is an **H × W × C tensor** (DDR row stride `W · C`) processed in
tiles of `tile_h × tile_w × C`. Input and output keep the same layout. Three
FSMs run **at the same time** and synchronise only through page states:

```
load    : tile t  DDR (base + in_off + tile offset) → act page in_page_base + t%2   EMPTY → LOADING (→ READY on dm_done)
compute : tile t  in page → engine (op = type, arg = w_off) → out page out_page_base + t%2
                                                         in READY → IN_USE → EMPTY; out EMPTY → DIRTY
store   : tile t  out page → DDR (OUT_ADDR + out_off + tile offset)                 DIRTY → STORING (→ EMPTY on dm_done)
```

So LOAD of tile *n+1* and STORE of tile *n−1* overlap COMPUTE of tile *n*
(ping-pong pages). Load and store share the Data Mover (store first, to free
output pages). The layer ends when the last STORE has landed.

✅ **Layer chaining**, by descriptor flags (§6.3), with no CPU in between:

- `IN_BASE_OUT`: LOAD from `OUT_ADDR + in_off`, i.e. the output of an earlier
  layer in DDR (program 7, 9).
- `KEEP_ON_CHIP` on layer *n* (no STORE, the output page stays READY) and
  `IN_FROM_PAGE` on layer *n+1* (no LOAD, the engine reads that page, which may
  be in `out_buf`). Fused layers alternate between the two buffers because a
  layer must read and write different buffers (one port B each). Program 6 runs
  REQUANT → GELU → REQUANT with 1 LOAD and 1 STORE. Fusion needs single-tile
  layers for now.

✅ **Two inputs (ADD):** the second input is loaded per tile into wgt pages
12 / 13 from `FRAME_ADDR` (or `OUT_ADDR` with `IN2_BASE_OUT`) + `in2_off`, at
the same position in the tile grid as the first input; compute waits for both
pages and the engine reads the second one through its `w` port. Program 10
runs the residual block `x + GELU(REQUANT(x))` on 64 KB from one start.

✅ **Watchdog and checks:** a layer longer than `WDT_LIMIT` cycles (register,
0 = `WDT_CYCLES` = 2²⁴ − 1, about 168 ms) stops with `ERR_INFO` source `0x04` code `0x04`; a bad descriptor (zero
tile, tile > 32 KB or not a multiple of 16 B, fusion flag on a multi-tile layer)
with code `0x05`. Any error stops all three FSMs.

⬜ Next: weight blocks from `WEIGHT_BASE + w_off`, fused multi-tile groups,
COPY for halos (see [ROADMAP.md](ROADMAP.md)).

See [svg/run_sequence.svg](svg/run_sequence.svg).

### 6.3 Layer descriptor (256 bits, one ROM word per layer)

| Bits | Field | Notes |
|---|---|---|
| [7:0] | `type` | engine op today (TEST_COPY 0xF0, RELU 0x10, GELU 0x11, REQUANT 0x12, ADD 0x13, ARGMAX 0x14, UPSAMPLE 0x18, UPADD 0x19); reserved: PATCH_EMB, LN, QKV, SR_CONV, ATTN, PROJ, FC1, DWCONV, FC2, DEC_MLP, UPSAMPLE |
| [15:8] | `flags` | [0] LAST ✅, [1] IN2_BASE_OUT ✅ (ADD's second input from OUT_ADDR), [2] KEEP_ON_CHIP ✅, [3] IN_FROM_PAGE ✅ (ADD, UPADD: the *second* input is in a page, the first is loaded; phase 6.3), [4] IN_BASE_OUT ✅, [5] CONCURRENT ✅ (phase 3: start the next layer without waiting); KEEP_ON_CHIP / IN_FROM_PAGE work on multi-tile layers since phase 3 |
| [31:16] | `H` | tensor height (tile rows = H / tile_h) |
| [47:32] | `W` | input width (DDR row stride = W · C_in) |
| [63:48] | `C_in` | |
| [79:64] | `C_out` | ✅ output channels per pixel, sizes the STORE (ARGMAX: 1); 0 = `C_in` |
| [95:80] | `in2_off` / 4 KB | ✅ ADD: second-input offset (4 KB units). Later split back into `heads` [87:80] / `sr_ratio` [95:88] for attention layers |
| [111:96] | `tile_h` | |
| [127:112] | `tile_w` | |
| [143:128] | `tile_c` | |
| [147:144] | `in_page_base` | input page 0–15 (multi-tile: this and the next page) |
| [151:148] | `engine` | lane / engine 0 or 1 (phase 3; ≥ 2 → error 0x06) |
| [155:152] | `out_page_base` | output page 0–15, must not overlap the input pages |
| [159:156] | `in2_page` | ADD's second-input page (+1 for multi-tile); 0 = page 12 (phase 3.5) |
| [191:160] | `in_off` | offset from FRAME_ADDR (or OUT_ADDR with IN_BASE_OUT) |
| [223:192] | `w_off` | offset from WEIGHT_BASE; **element-wise ops: the engine argument** |
| [255:224] | `out_off` | offset from OUT_ADDR |

Descriptor RAM layout (power-on contents from `scripts/gen_desc_rom.py` →
`rtl/mem/desc_rom.coe` + `.mem`; the CPU may overwrite any word, §4):
words 0–15 are the program directory (word *p* [7:0] = first descriptor of
program *p*), descriptors start at word 16, unused directory entries point at
word 255 (all zero → empty-descriptor error). After a bitstream exists, the
ROM can be replaced with `updatemem` (needs the `.mmi`) without re-implementation.

SegFormer-B0 needs ≈60 descriptors (4 stages × [patch embed + 2 blocks of
LN, Q, SR-conv, K/V, attention, proj, LN, FC1, DWConv, FC2] + decoder).

### 6.4 Programs (`PROG_SEL`)

The whole model (phase 5.5) is a run-time program: `scripts/seg_program.py`
writes its 141 descriptors, which the driver puts into the descriptor RAM (words
0x40–0xCC) with a directory entry, plus a weight blob for WEIGHT_BASE. FRAME_ADDR
= the im2col'd stage-1 input, OUT_ADDR = an arena with every layer's output at
its own 4 KB-aligned offset (80 MB at 512 × 512); the class map is the last
layer's output.

| PROG_SEL | Program | What it proves | Status |
|---|---|---|---|
| 0 | TEST_COPY, one 4 KB page | DataMover LOAD/STORE, engine handshake, irq | ✅ board |
| 1 | TEST_COPY, two layers, pages 0/1 → 8/9 | multi-layer sequencing, two pages | ✅ board |
| 2 | TEST_COPY, 128 × 512 in 16 tiles of 64 × 64 | multi-tile, strided rows, ping-pong | ✅ board |
| 3 | RELU, one page | engine op | ✅ board |
| 4 | GELU, one page | engine op (LUT) | ✅ board |
| 5 | REQUANT M=3, S=2, zp=−5, one page | engine op (multiply, shift, saturate) | ✅ board |
| 6 | REQUANT → GELU → REQUANT fused on-chip, 4 KB | KEEP_ON_CHIP / IN_FROM_PAGE, 1 LOAD + 1 STORE | ✅ board |
| 7 | RELU → GELU through DDR, 4 KB | IN_BASE_OUT chaining | ✅ board |
| 8 | GELU on 64 KB (16 × 16 × 256), 16 tiles | multi-tile overlap, one start | ✅ board |
| 9 | 64 KB REQUANT → GELU, two multi-tile layers | chaining + tiles, one start | ✅ board |
| 10 | residual `x + GELU(REQUANT(x))` on 64 KB, 3 layers, result at OUT + 0x20000 | two-input ADD, one start | ✅ board |
| 11 | ARGMAX over 32 classes, 32 × 32 map, 8 tiles → 1 KB | class map, `C_out` | ✅ board |
| 12 | REQUANT on engine 0 → GELU on engine 1, 64 KB, 16 tiles, pipelined through pages 4 / 5 | two engines, producer / consumer through page states | ✅ board, 13,278 cycles |
| 13 | two 32 KB halves, REQUANT → GELU on-chip, one half per engine | engines busy at the same time | ✅ board, 11,018 cycles, `PERF_BOTH` 1,827 |
| 16–31 | free for `seg_load_program()` | run-time programs | ✅ board (slots 16, 17, 0x10–0x12) |
| 0xE | SegFormer-B0 stage-1 Mix-FFN FC1 (32 → 128) on 128 × 128 tokens (phase 4.2), then its depthwise 3 × 3 conv through DDR (phase 4.3), real INT8 weights from PyTorch; software sets WEIGHT_BASE | numerics vs PyTorch | ✅ board: FC1 2.13 ms + DWCONV 1.55 ms (142.857 MHz), both bit-exact vs the integer reference, within 1 / 2 LSB of PyTorch |
| 0xF | full SegFormer-B0 | end to end; `STOP_AT` dumps any layer | ⬜ empty |

---

## 7. Control signal interfaces (inside the CU)

### 7.1 `seg_accel_regs_0` ↔ CU

| Signal | Dir | Width | Meaning |
|---|---|---|---|
| `start`, `soft_reset` | regs → CU | 1, 1 | one-cycle pulses (`soft_reset` goes through `cu_rst_or`) |
| `frame_addr`, `out_addr`, `weight_base` | regs → `loop_gen` | 64 each | DDR bases |
| `prog_sel`, `stop_at` | regs → `layer_seq` | 32 each | low 4 / 16 bits used |
| `busy`, `done`, `error` | `layer_seq` → regs | 1 each | `busy` level; `done` = `layer_seq/done_pulse`; `error` one-cycle pulse with it |
| `cur_layer`, `err_info` | `layer_seq` → regs | 32 each | |
| `wdt_limit` | regs → `loop_gen` | 32 | per-layer watchdog, 0 = default |
| `prog_we`, `prog_addr`, `prog_wdata` | regs → `desc_rom` port A | 1, 8, 256 | descriptor RAM write (one pulse per `PROG_CTRL` write) |

### 7.2 `layer_seq` ↔ `desc_rom`, `loop_gen`

| Signal | Dir | Width | Meaning |
|---|---|---|---|
| `rom_en`, `rom_addr` → `rom_dout` | seq ↔ RAM port B | 1, 8 → 256 | 2-cycle read |
| `desc`, `lg_start` | seq → lg | 256, 1 | descriptor and start pulse |
| `lg_done`, `lg_err`, `lg_err_code`, `lg_err_src` | lg → seq | 1, 1, 8, 8 | layer finished / failed |

### 7.3 `loop_gen` → `dm_cmd` (Data Mover command)

| Signal | Dir | Width | Meaning |
|---|---|---|---|
| `dm_valid` / `dm_ready` | → / ← | 1 | command handshake |
| `dm_op` | → | 2 | 0 LOAD / 1 STORE / 2 COPY |
| `dm_ddr_addr` | → | 40 | absolute DDR address (base + offset) |
| `dm_page`, `dm_buf_addr` | → | 4, 16 | page id and byte offset in it |
| `dm_src_page` | → | 4 | COPY source page |
| `dm_rows`, `dm_row_len` | → | 16, 16 | 2D shape (row_len in bytes, multiple of 16) |
| `dm_ddr_stride`, `dm_buf_stride` | → | 32, 16 | strides in bytes |
| `dm_done`, `dm_done_page` | ← | 1, 4 | finished; also to the Page Table |
| `dm_err` | ← | 1 | a DataMover status was not OKAY |

### 7.4 `loop_gen` → `router_b`

| Signal | Width | Meaning |
|---|---|---|
| `sel_b_in`, `sel_b_out` | 2, 2 | bank of the engine's read / write port (0 act, 1 wgt, 2 out) |
| `page_base_b_in`, `page_base_b_out` | 16, 16 | word address of the selected page |

`loop_gen/sel_a` and `page_base_a` are left open: Router A is now
`smartconnect_data` plus the address map.

### 7.5 `loop_gen` ↔ `engine`

| Signal | Dir | Width | Meaning |
|---|---|---|---|
| `eng_start` | → | 1 | pulse: begin one tile |
| `eng_op`, `eng_arg` | → | 8, 32 | operation and argument (§5.4) |
| `eng_in_page`, `eng_w_base`, `eng_out_page` | → | 4, 16, 4 | operands |
| `eng_len` | → | 16 | number of 128-bit words |
| `eng_busy`, `eng_done`, `eng_err` | ← | 1 each | `done` / `err` are one-cycle pulses |

### 7.6 `loop_gen` ↔ `page_table`

| Signal | Dir | Meaning |
|---|---|---|
| `pt_set_valid`, `pt_set_page`, `pt_set_state`, `pt_set_tag`, `pt_set_bank` | → | state transition |
| `pt_state[47:0]` | ← | 3 bits per page id, checked before COMPUTE |

---

## 8. Software flow (bare-metal A53, later Linux + UIO)

**Boot (once):**

1. Copy INT8 weights + quant parameters to DDR at `WEIGHT_BASE`;
   `Xil_DCacheFlushRange`. (Not needed by programs 0–5.)
2. Set up the GIC: connect the ISR to **ID 121**, level-high (`0x1`), enable.
3. Read `ID` (`0xA000_0038`) and check `0x5E6F_0001`.

**Per frame:**

1. Frame is in DDR at `FRAME_ADDR`; flush its range.
2. Write `FRAME_ADDR`, `OUT_ADDR`, `PROG_SEL`, `STOP_AT = 0`, `IRQ_EN = 1`.
3. `CTRL = 1` (start).
4. ISR: read `STATUS`, write 1 to `IRQ_STATUS`, set a flag.
5. `Xil_DCacheInvalidateRange(OUT_ADDR, size)`, read the result. `CYCLES`
   gives latency; on error read `ERR_INFO`.

For debugging, the buffers can be read directly at `0xA100_0000` /
`0xA120_0000` / `0xA140_0000`.

**Driver** (`accel_demo/src/seg_accel.{h,c}`):

```c
seg_init();                                 // check ID, set up GIC 121 (level-high), IRQ_EN = 1
seg_start(SEG_PROG_GELU, src, dst);         // FRAME_ADDR = src, OUT_ADDR = dst, PROG_SEL, CTRL = 1
seg_done();                                 // set by the interrupt handler
seg_result_t r = seg_wait();                // status, cycles, err_info
seg_run(SEG_PROG_RELU, src, dst);           // start + wait
seg_reset();                                // CTRL = 2
```

Programs 0–7 work on 4 KB at `FRAME_ADDR + 0`; programs 8 and 9 on 64 KB.
`accel_demo` shows both ways for a 64 KB GELU: part A, the CPU moves
`FRAME_ADDR` / `OUT_ADDR` by 4 KB for 16 interrupt-driven runs (and computes
statistics meanwhile): 2,502 µs; part D, one start of program 8: **133 µs**.

`seg_accel_regs` is not in the Vitis 2025.2 `xparameters.h`: the
"Create AXI4 Peripheral" template ships an old-style driver that the SDT BSP
ignores. The device tree (`segformer_platform/hw/sdt/pl.dtsi`) is correct
(`reg = 0xa0000000`, `interrupts = <0 89 4>`), so the software defines
`0xA0000000` and IRQ 121 itself.

---

## 9. Bring-up plan

| Step | Test | Pass criterion | Status |
|---|---|---|---|
| 1 | Simulation: registers, sequencer, full CU path, regs + sequencer STATUS (`sim/`) | all testbenches PASS | ✅ |
| 2 | Board: read `ID` over AXI-Lite | `0x5E6F_0001` | ✅ |
| 3 | CPU write / read of the buffers (debug path) | data reads back | ✅ |
| 4 | PROG_SEL 0, polling on `STATUS.done` | output = input | ✅ |
| 5 | PROG_SEL 0 with interrupt on ID 121 | ISR fires once | ✅ |
| 6 | PROG_SEL 1–5 | each output matches the CPU reference | ✅ bit-exact |
| 6b | error path: empty program, soft reset | `STATUS = 0x6`, `ERR_INFO = 0x0100_0001`, soft reset clears | ✅ |
| 6c | phase 1: programs 6–9 (fusion, DDR chaining, 64 KB one start) | bit-exact, one interrupt | ✅ |
| 7 | Bandwidth: `bytes / (CYCLES / f_clk)` | close to 16 B × f_clk per direction | ✅ measured, see below |
| 8 | PROG_SEL 0xE vs PyTorch INT8 | bit-exact (or within requant rounding) | ⬜ |
| 9 | Real engines, PROG_SEL 0xF | mIoU / FPS / power evaluation | ⬜ |

**Board results** (KR260, 100 MHz, `simple_test`; DDR traffic = bytes in + out):

| Program | Data moved | Before phase 1 | Phase 1 | DDR traffic rate |
|---|---|---|---|---|
| 0: copy 4 KB | 4 KB + 4 KB | 1,236 cycles | 1,123 cycles (11.2 µs) | 729 MB/s |
| 1: two layers, 8 KB | 8 KB + 8 KB | 2,460 | 2,231 (22.3 µs) | 734 MB/s |
| 2: 128 × 512 in 16 strided 64 × 64 tiles (64 B rows) | 64 KB + 64 KB | – | 27,174 (272 µs) | 483 MB/s |
| 6: REQUANT → GELU → REQUANT fused | 4 KB + 4 KB, 3 ops | – | 1,665 (16.7 µs) | – |
| 8: GELU 64 KB, one start | 64 KB + 64 KB | 16 × 1,117 = 17,872 | 13,271 (133 µs) | **987 MB/s** |
| 9: 64 KB REQUANT → GELU, one start | 128 KB + 128 KB | – | 26,562 (266 µs) | 986 MB/s |

- Merging contiguous rows into one DataMover command took program 0 from
  1,236 to 1,123 cycles.
- Overlap (program 8) runs a 64 KB layer in 74 % of the time of 16 separate
  runs; the engine (≈ 258 cycles per tile) is now hidden behind the data
  movement. The DataMover, shared by LOAD and STORE, is the limit: ≈ 1 GB/s of
  the 1.6 GB/s per direction available at 100 MHz.
- Fusion (program 6) does three ops in 1,665 cycles, against ≈ 3 × 1,120 for
  three separate runs.
- Short strided rows are expensive (program 2: one command pair per 64 B row).

Simulation (Icarus Verilog, from `sim/`); full list in
[BUILD_AND_TEST.md](BUILD_AND_TEST.md):

```bash
iverilog -g2012 -o tb tb_seg_accel_regs.v ../ip_repo/seg_accel_regs_1_0/hdl/*.v && vvp tb
iverilog -g2012 -o tb tb_seg_accel_seq.v ../rtl/seg_accel_seq.v && vvp tb
iverilog -g2012 -o tb tb_status.v ../rtl/seg_accel_seq.v ../ip_repo/seg_accel_regs_1_0/hdl/*.v && vvp tb
iverilog -g2012 -o tb tb_step6.v ../rtl/seg_accel_seq.v ../rtl/seg_accel_loopgen.v ../rtl/seg_accel_page_table.v ../rtl/seg_accel_dm_cmd.v ../rtl/seg_accel_router_b.v ../rtl/seg_accel_engine.v ../rtl/seg_accel_gelu_lut.v && vvp tb
```

---

## 10. Specification

| Item | Now | Target |
|---|---|---|
| Device | K26 SOM, `xck26-sfvc784-2LV-c` | same |
| Clock | 142.857 MHz (`pl_clk0`, IOPLL / 7), single domain; WNS +0.234 ns, WHS +0.010 ns (phase 5.7); critical paths: 128-bit engine fan-out (routing) | 200–250 MHz |
| Resources | 73.5 K LUT (63 %), 30 BRAM36 (21 %), 32 URAM (50 %), 706 DSP (57 %) |
| Measured (phase 6) | 512 × 512 SegFormer-B0 frame 76.9 ms (12.9 FPS), INT8 peak 73.1 GMAC/s; K26 SOM 4.54 W while running, 3.81 W idle (INA260) | | weights in URAM |
| Measured (phase 8) | 512 × 512 SegFormer-B0 frame 31.68 ms (31.5 FPS), 31.0 FPS end to end at 166.665 MHz; K26 SOM 5.35 W while running, 3.97 W idle ([PHASE8_RESULTS.md](PHASE8_RESULTS.md)) | |
| Data movement | up to 3.2 GB/s of DDR traffic (LOAD and STORE at the same time; 2.2 GB/s at 100 MHz) | 4.6 GB/s at 142.857 MHz (2.3 per direction) |
| Data movement | 415–666 MB/s measured (row-sized DataMover commands) | close to 1.6 GB/s per direction at 100 MHz |
| Data path | 128-bit AXI4 on HP0 | more HP ports if needed |
| Input resolution | test tiles | 512 × 512 first (B0 ≈ 8 GFLOPs / frame), 512 × 1024 later |
| Precision | INT8 element-wise | INT8 weights / activations, INT32 accumulate, per-channel requant |
| Systolic array | – | 32 × 32 INT8, 2 MACs / DSP48E2 → ≈512 DSP, ≈256 GMAC/s peak at 250 MHz |
| Expected rate | – | ≈15–30 FPS at 512 × 512 at 30–50 % utilisation (to be measured) |
| Output | tile in DDR, one irq per run | class map H/4 × W/4 uint8, one irq per frame |

---

## 11. Repository layout

| Path | Contents |
|---|---|
| `segformer_major_project.xpr`, `segformer_major_project.srcs/sources_1/bd/design_1/` | Vivado project and block design (`.bd` + IP `.xci`) |
| `scripts/design_1_bd.tcl` | block design exported with `write_bd_tcl` |
| `ip_repo/seg_accel_regs_1_0/` | packaged register IP |
| `rtl/` | custom RTL (module references), `rtl/mem/desc_rom.{coe,mem}` |
| `scripts/gen_desc_rom.py`, `scripts/gen_gelu_lut.py` | ROM and GELU table generators |
| `scripts/vivado_tcl_server.tcl`, `scripts/vtcl.py` | Tcl server for a running Vivado GUI and its client |
| `sim/` | self-checking testbenches (`tb_seg_accel_regs`, `tb_seg_accel_seq`, `tb_status`, `tb_step6`) |
| `scripts/build_lowmem.tcl`, `scripts/export_xsa.tcl` | batch build for an 11 GB machine and XSA export ([BUILD_AND_TEST.md](BUILD_AND_TEST.md)) |
| `scripts/build.tcl` | normal project-mode batch build (needs more RAM) |
| `simple_test/` | Vitis app: board test, 8 test groups (`src/seg_accel_test.c`) |
| `accel_demo/` | Vitis app: driver `seg_accel.{h,c}` and demo (`src/accel_demo.c`) |
| `docs/` | this document, `BUILD_AND_TEST.md`, `accel_shell_arch.svg`, `svg/` per-block diagrams |

---

## 12. Open questions

- Which intermediate tensors stay on-chip between layers (operator fusion)
  vs spill to DDR — decided per layer in the descriptor `flags`.
- Weight buffer policy: per layer vs per stage residency; URAM via
  `xpm_memory` since Block Memory Generator cannot target URAM.
- Second clock domain for the compute engine if 250 MHz closes for the shell
  but not for the array.
- Residual ADD needs a second engine input; ARGMAX produces a smaller output
  than its input — both need `loop_gen` changes.
- Layer chaining inside one program (§6.2): DDR chaining first (small change),
  then on-chip fusion.
- ~~Soft reset does not reset the AXI DataMover~~: solved in phase 3 by the
  drain in `dm_cmd`. New trade-off: `dm_cmd` is reset only by
  `peripheral_reset`, so a DataMover that never returns a status needs a PL
  reset. Board test [22]: an unmapped address (DECERR) does return a status,
  the run ends with `0x02000002` and the next run works without a PL reset.
- ~~The DataMover is the bottleneck~~: phase 3.5 overlaps LOAD and STORE and
  keeps commands in flight (2.0–2.25× faster). Next: deeper page rings (3–4
  pages) or larger tiles to hide the rest of the latency, a second HP port for
  weights ([PHASE3_RESULTS.md](PHASE3_RESULTS.md) §8).
- ADD scales are 8-bit; widen when the real model's residual scales are known.
- Live video path: bare-metal MIPI pipeline vs Linux + V4L2 + `u-dma-buf` +
  UIO (the hardware shell is the same either way).
