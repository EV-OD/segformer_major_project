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

**Current state (board-tested, phase 2, tag `v0.3-phase2`):** the bitstream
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
| [accel_shell_arch.svg](accel_shell_arch.svg) | the whole block design (above) |
| [svg/control_unit.svg](svg/control_unit.svg) | descriptor ROM contents, `layer_seq` FSM, `loop_gen` steps, page states |
| [svg/data_mover.svg](svg/data_mover.svg) | `dm_cmd` → AXI DataMover → `smartconnect_data`, address decode, command word, strided example |
| [svg/engine.svg](svg/engine.svg) | `router_b` and the engine pipeline, ops, REQUANT argument, tile timing |
| [svg/run_sequence.svg](svg/run_sequence.svg) | one run step by step across all blocks; CPU-chained vs planned fused layers |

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
| `zynq_ultra_ps_e_0` | Zynq UltraScale+ MPSoC | A53 CPU, GIC, DDR controller. Ports: `M_AXI_HPM0_FPD` (32-bit), `S_AXI_HP0_FPD` (128-bit), `pl_ps_irq0`, `pl_clk0` (100 MHz), `pl_resetn0` |
| `proc_sys_reset_0` | Processor System Reset | `interconnect_aresetn` → SmartConnects, `peripheral_aresetn` → all other AXI blocks, `peripheral_reset` → CU reset |
| `smartconnect_ctrl` | SmartConnect (1 S × 2 M) | HPM0 → `seg_accel_regs_0` (M00) and → `smartconnect_data` (M01, CPU debug path into the buffers) |
| `smartconnect_data` | SmartConnect (3 S × 4 M) — **Data Router A** | S00 DataMover MM2S, S01 DataMover S2MM, S02 CPU debug → M00 PS HP0 (DDR), M01 act, M02 wgt, M03 out buffer. The address picks the target. |
| `axi_datamover_0` | AXI DataMover — **Data Mover** | MM2S + S2MM, Full mode, 128-bit memory and stream, 64-bit address, burst 64, BTT 23 bits, S2MM store-and-forward |
| `dm_fifo` | AXI4-Stream Data FIFO | 512 × 16 B between MM2S and S2MM |
| `act_bram_ctrl`, `wgt_bram_ctrl`, `out_bram_ctrl` | AXI BRAM Controller | AXI4, 128-bit, one BRAM port each (port A of the buffers) |
| `act_buf`, `wgt_buf`, `out_buf` | Block Memory Generator | BRAM Controller mode, true dual port, 128-bit, 1-cycle read |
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
| `page_table` | `seg_accel_page_table.v` | **Page Table / Scoreboard**: state of every on-chip page | ✅ |
| `dm_cmd` | `seg_accel_dm_cmd.v` | **DataMover command generator**: one LOAD/STORE/COPY → per-row MM2S + S2MM commands; checks status bytes | ✅ |
| `router_b` | `seg_accel_router_b.v` | **Data Router B**: engine ports → port B of the buffers | ✅ |
| `engine` | `seg_accel_engine.v` (+ `seg_accel_gelu_lut.v`) | **Compute Engine**: vector unit, 16 INT8 lanes: COPY, RELU, GELU, REQUANT, ADD, ARGMAX | 🟡 no matmul / conv yet |

---

## 3. Interfaces, wiring and address map

| Signal | Type | Width | From → To | Notes |
|---|---|---|---|---|
| Control | AXI4-Lite | 32-bit | PS HPM0 → `smartconnect_ctrl` → `seg_accel_regs_0` | CPU registers |
| CPU debug | AXI4 | 32 → 128-bit | `smartconnect_ctrl/M01` → `smartconnect_data/S02` | CPU can read/write the buffers |
| MM2S | AXI4 read | 128-bit, 64-bit addr | DataMover → `smartconnect_data/S00` | source side of every transfer |
| S2MM | AXI4 write | 128-bit, 64-bit addr | DataMover → `smartconnect_data/S01` | destination side |
| DDR | AXI4 | 128-bit | `smartconnect_data/M00` → PS `S_AXI_HP0_FPD` | |
| Commands | AXI4-Stream | 104-bit | `dm_cmd` → DataMover `S_AXIS_MM2S_CMD` / `S_AXIS_S2MM_CMD` | |
| Status | AXI4-Stream | 8-bit | DataMover `M_AXIS_*_STS` → `dm_cmd` | |
| `irq` | level, active-high | 1 | `seg_accel_regs_0` → `irq_concat/In0` → `pl_ps_irq0[0]` | **GIC ID 121** |
| clock | | – | `pl_clk0`, 100 MHz | single clock domain |

**Address map.** The CPU and the DataMover see the buffers at the same
addresses, so one map serves both:

| Region | Address | Size | Seen by |
|---|---|---|---|
| `seg_accel_regs_0` | `0xA000_0000` | 64 KB (16 regs used) | CPU |
| Activation buffer | `0xA100_0000` | 128 KB | CPU (debug), DataMover |
| Weight buffer | `0xA120_0000` | 128 KB | CPU (debug), DataMover |
| Output buffer | `0xA140_0000` | 64 KB | CPU (debug), DataMover |
| DDR low (HP0) | `0x0000_0000` | 2 GB | DataMover |
| DDR high (HP0) | `0x8_0000_0000` | 32 GB window | DataMover |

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
| 0x40 | VERSION | RO | `0x0002_0000` (register map v2, phase 2) |
| 0x44 | WDT_LIMIT | RW | per-layer watchdog in cycles; 0 = default 2²⁴ − 1 |
| 0x48 | PROG_ADDR | RW | [7:0] descriptor RAM word to write |
| 0x4C | PROG_CTRL | W (reads 0) | [0] write `PROG_DATA0–7` to word `PROG_ADDR` (one `prog_we` pulse) |
| 0x50–0x6C | PROG_DATA0–7 | RW | the 256-bit word, `PROG_DATA0` = bits [31:0] |

`ERR_INFO` values: source `0x01` descriptor / code `0x01` empty descriptor;
source `0x02` Data Mover / code `0x02` DataMover status not OKAY; source
`0x03` engine / code `0x03` unsupported op; source `0x04` loop generator /
code `0x04` watchdog timeout, code `0x05` bad descriptor (tile does not fit a
32 KB page, sizes not multiples of 16 B).

Writing a program at run time (driver `seg_load_program()`): write each
descriptor word (free words 0x40–0xFE), then the directory word `PROG_SEL` →
first descriptor, last. Word 0xFF must stay zero (empty directory entries point
at it). Programs survive soft reset; reloading the bitstream restores the
`.coe` contents.

Descriptor addresses are **offsets** from `FRAME_ADDR`, `WEIGHT_BASE` and
`OUT_ADDR`, so the CPU memory map can move without rebuilding the ROM.

---

## 5. Data plane

### 5.1 Data Mover (AXI DataMover + `dm_cmd`)

Every operation is "read *src*, write *dst*": MM2S reads into the stream,
`dm_fifo` buffers it, S2MM writes it out. The address map decides whether
src / dst is DDR or a buffer, so there is no separate DMA-side router.

| Op | src → dst | Use | Status |
|---|---|---|---|
| LOAD | DDR → page | frame tiles, weight blocks, spilled activations | ✅ |
| STORE | page → DDR | spilled activations, final class map | ✅ |
| COPY | page → page | re-layout, halo / overlap rows | ✅ in `dm_cmd`, not issued by `loop_gen` yet |

All ops are **2D strided** (`rows × row_len` bytes, separate src and dst
strides). `dm_cmd` sends **one MM2S + one S2MM command per row** and finishes
when it has one OKAY status per row from each side. When both strides equal the row length (contiguous rows on both sides) the whole block goes out as one command pair (≤ 32 KB), which saves per-command DDR latency.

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

### 5.2 On-chip buffers (paged)

Each buffer is a Block Memory Generator in true dual-port mode. **Port A** is
reached over AXI (AXI BRAM Controller ← `smartconnect_data`), **port B** by
the engine through Router B, so loading and computing never compete for a port.

| Buffer | Memory | Current size | Pages (32 KB) | Target size |
|---|---|---|---|---|
| Activation | BRAM | 128 KB (≈29 BRAM36) | ids 0–3 exist (0–7 reserved) | 256 KB |
| Weight | BRAM (stand-in) | 128 KB (≈29 BRAM36) | ids 12–15 (ADD's second input today) | ≈1.1 MB URAM |
| Output | BRAM | 64 KB (≈15 BRAM36) | ids 8–9 exist (8–11 reserved) | 128 KB |

Page *p* lives at `0xA100_0000 + p × 32 KB` (p = 0..7) or
`0xA140_0000 + (p − 8) × 32 KB` (p = 8..11) or `0xA120_0000 + (p − 12) × 32 KB`
(p = 12..15). The engine reads the weight buffer through its `w` port only. Block Memory Generator cannot
target URAM, so the weight buffer moves to `xpm_memory` / URAM later.

Port B (BRAM Controller mode): 32-bit **byte** address, 16 byte write enables,
128-bit data, 1-cycle read latency. Router B converts the engine's word
addresses (`byte = word << 4`).

K26 budget for reference: 117 K LUT, 234 K FF, 1,248 DSP, 144 BRAM36,
64 URAM.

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
from port B (1 cycle) → registered → compute → registered result → write. The
extra register (phase 2) keeps the BRAM output and the ADD multipliers in
separate cycles at 100 MHz.

| `eng_op` | Name | Operation | SegFormer use | Status |
|---|---|---|---|---|
| `0xF0` | TEST_COPY | `y = x` | bring-up | ✅ |
| `0x10` | RELU | `y = max(x, 0)` | MLP decoder (`linear_fuse` + ReLU) | ✅ |
| `0x11` | GELU | `y = LUT[x]`, Q4.4 in and out (real = int8 / 16) | every Mix-FFN | ✅ |
| `0x12` | REQUANT | `y = sat8(((x·M + round) >>> S) + zp)` | rescale INT8 between layers, add zero point | ✅ |
| `0x13` | ADD | `y = sat8(((a·Ma + b·Mb + round) >>> S) + zp)`, a = input page, b = `w` port | encoder residuals | ✅ |
| `0x14` | ARGMAX | per pixel, index of the largest of `C` = 16·wpp channels (first wins); 1 byte per pixel, 16 pixels per word | final class map | ✅ |
| – | matmul (systolic), DWConv, LayerNorm, softmax | | the real layers | ⬜ |

`eng_arg` for REQUANT: [15:0] `M` (signed), [20:16] `S`, [31:24] `zp`
(signed). ADD: [7:0] `Ma`, [15:8] `Mb` (signed 8-bit), [20:16] `S`, [31:24]
`zp`. ARGMAX: [7:0] words per pixel (`C / 16`, set by `gen_desc_rom.py`).
Other ops raise `eng_err`. The GELU table is generated by
`scripts/gen_gelu_lut.py`; layers with other scales use REQUANT before / after.

See [svg/engine.svg](svg/engine.svg).

---

## 6. Control plane

### 6.1 Layer Sequencer FSM (`layer_seq`)

```
IDLE ─start─► RD_DIR ─► RD_DESC ─► RUN ─lg_done─► NEXT ─┬─► RD_DESC (next layer)
                                                        └─► DONE ─► done pulse → STATUS.done, IRQ_STATUS[0]
```

- `RD_DIR`: read ROM word `PROG_SEL` (program directory) → address of the
  program's first descriptor.
- `RD_DESC`: read the descriptor (waits for the ROM's 2-cycle latency); type 0
  → error "empty descriptor".
- `RUN`: hand the 256-bit descriptor to `loop_gen`, pulse `lg_start`, wait for
  `lg_done` / `lg_err`.
- `NEXT`: stop if the descriptor has `flags.last`, or if `STOP_AT` is reached
  (`STOP_AT` = N stops after the N-th layer); otherwise next descriptor,
  `CUR_LAYER++`.
- Any error → DONE with `ERR_INFO` filled.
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
| [7:0] | `type` | engine op today (TEST_COPY 0xF0, RELU 0x10, GELU 0x11, REQUANT 0x12, ADD 0x13, ARGMAX 0x14); reserved: PATCH_EMB, LN, QKV, SR_CONV, ATTN, PROJ, FC1, DWCONV, FC2, DEC_MLP, UPSAMPLE |
| [15:8] | `flags` | [0] LAST ✅, [1] IN2_BASE_OUT ✅ (ADD's second input from OUT_ADDR), [2] KEEP_ON_CHIP ✅, [3] IN_FROM_PAGE ✅, [4] IN_BASE_OUT ✅ |
| [31:16] | `H` | tensor height (tile rows = H / tile_h) |
| [47:32] | `W` | input width (DDR row stride = W · C_in) |
| [63:48] | `C_in` | |
| [79:64] | `C_out` | ✅ output channels per pixel, sizes the STORE (ARGMAX: 1); 0 = `C_in` |
| [95:80] | `in2_off` / 4 KB | ✅ ADD: second-input offset (4 KB units). Later split back into `heads` [87:80] / `sr_ratio` [95:88] for attention layers |
| [111:96] | `tile_h` | |
| [127:112] | `tile_w` | |
| [143:128] | `tile_c` | |
| [151:144] | `in_page_base` | input page (multi-tile: this and the next page) |
| [159:152] | `out_page_base` | output page (0–7 act, 8–11 out; must be the other buffer). Pages 12–15 (wgt) hold ADD's second input |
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
| 12, 13 | free for `seg_load_program()` | run-time programs | ✅ board (slots 12, 0xD) |
| 0xE | one real layer vs PyTorch INT8 | numerics | ⬜ empty |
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
| Clock | 100 MHz (`pl_clk0`), single domain; WNS +0.978 ns, WHS +0.011 ns | 250 MHz |
| Resources | 17.4 K LUT (15 %), 22.8 K FF (10 %), 88.5 BRAM36 (61 %), 19 DSP, 0 URAM | weights in URAM |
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
- Soft reset resets the CU but not the AXI DataMover: after an error, software
  waits for in-flight transfers before the soft reset (`simple_test` [10]).
  Drain or reset the DataMover in phase 3.
- ADD scales are 8-bit; widen when the real model's residual scales are known.
- Live video path: bare-metal MIPI pipeline vs Linux + V4L2 + `u-dma-buf` +
  UIO (the hardware shell is the same either way).
