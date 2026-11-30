# SegFormer FPGA Accelerator: System Architecture (Outer Shell)

Model-aware hardware acceleration of SegFormer-B0 for real-time semantic
segmentation on the AMD Xilinx K26 SOM (`xck26-sfvc784-2LV-c`, KV260 / KR260).

This document describes the **outer architecture**: how the accelerator sits
next to the Zynq UltraScale+ PS, how data moves between DDR and on-chip
memory, and how the Control Unit (CU) drives everything. The compute engines
(systolic array, vector unit, DWConv) are treated as an abstract placeholder
here; they plug into the interfaces defined below without changing the shell.

![Architecture](accel_shell_arch.svg)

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

---

## 2. Block overview

### 2.1 Vivado IP (from the IP catalog)

| Block | IP | Role |
|---|---|---|
| Zynq UltraScale+ MPSoC PS | `zynq_ultra_ps_e` | A53 CPU, GIC, DDR controller. Ports used: `M_AXI_HPM0_FPD`, `S_AXI_HP0_FPD`, `pl_ps_irq0`, `pl_clk0`, `pl_resetn0` |
| SmartConnect (control) | `smartconnect` | HPM0 → accelerator `s_axi_ctrl` (1 S → 1 M) |
| SmartConnect (data) | `smartconnect` | accelerator `m_axi_rd` + `m_axi_wr` → HP0 (2 S → 1 M) |
| Interrupt concat | `ilconcat` | `In2` ← accelerator `irq` → `pl_ps_irq0[2]` |
| Processor System Reset | `proc_sys_reset` | `peripheral_aresetn` for every AXI port and the shell |
| ILA / System ILA | `ila`, `system_ila` | debug only |

### 2.2 Vivado-generated template (edited by us)

| Block | Source | Our edits |
|---|---|---|
| AXI4-Lite Register File | *Tools → Create and Package New IP → Create AXI4 Peripheral* (AXI4-Lite slave, 16 × 32-bit regs) | self-clearing `start`, write-1-to-clear `IRQ_STATUS`, read-only `STATUS` / `CUR_LAYER` / `CYCLES` / `ID` / `ERR_INFO`, `irq` output |

There is no catalog IP that is a configurable register map (AXI GPIO has only
two 32-bit channels and no W1C; AXI Register Slice is a pipeline stage, not a
register file).

### 2.3 Custom RTL (written by us)

| Block | Role |
|---|---|
| `seg_accel_shell` | Top level, packaged as one BD module |
| Layer Sequencer FSM | Steps through the layer descriptors of the selected program |
| Tile / Loop Generator | Expands one layer into per-tile LOAD / COMPUTE / STORE; computes addresses; runs paging |
| Page Table / Scoreboard | State of every on-chip page; prevents races between mover and engine |
| Data Mover (DMA) | AXI4 master; LOAD (DDR → page), STORE (page → DDR), COPY (page → page); 2D strided |
| Data Router A / B | Mux on-chip buffer ports to the Data Mover (A) and the engine (B) |
| Compute Engine | **Abstract placeholder.** Phase 1: dummy byte op. Later: systolic + vector + DWConv |

### 2.4 Xilinx XPM primitives (instantiated inside our RTL)

| Primitive | Use |
|---|---|
| `xpm_memory_sprom` | Layer Descriptor ROM, initialised with `$readmemh` |
| `xpm_memory_tdpram` | Activation buffer (BRAM), Weight buffer (URAM), Output buffer (BRAM) |
| `xpm_fifo_sync` | Read / write data FIFOs inside the Data Mover |

---

## 3. Interfaces and wiring

| Signal | Type | Width | From → To | Notes |
|---|---|---|---|---|
| `s_axi_ctrl` | AXI4-Lite | 32-bit data | PS HPM0 → SmartConnect → Register File | CPU control |
| `m_axi_rd` | AXI4 (AR/R) | 128-bit data, 40/49-bit addr | Data Mover → SmartConnect S00 → HP0 | LOAD, weights, frame |
| `m_axi_wr` | AXI4 (AW/W/B) | 128-bit data | Data Mover → SmartConnect S01 → HP0 | STORE, results |
| `irq` | level, active-high | 1 | Register File → `ilconcat/In2` → `pl_ps_irq0[2]` | **GIC ID 123** |
| `aclk` | clock | – | `pl_clk0` (≈250 MHz target) | single clock domain to start |
| `aresetn` | reset, active-low | – | `proc_sys_reset/peripheral_aresetn` | |

**GIC ID rule (learned on the DMA test):** the SDT-flow `xparameters.h` gives
SPI numbers (`pl_ps_irq0[0]` = 89). The GIC driver needs the full ID,
**SPI + 32** (121, 122, 123 …). Configure the trigger as level-high (`0x1`).

**HP ports are not cache-coherent.** Flush the CPU cache before the
accelerator reads a buffer and invalidate it before the CPU reads results.
(Switch to HPC ports + CCI later if cache maintenance becomes a bottleneck.)

---

## 4. Register map (`s_axi_ctrl`, 32-bit registers)

| Offset | Name | Access | Bits |
|---|---|---|---|
| 0x00 | CTRL | RW | [0] `start` (self-clearing), [1] `soft_reset` |
| 0x04 | STATUS | RO | [0] `busy`, [1] `done`, [2] `error`, [3] `stopped_at_layer` |
| 0x08 | IRQ_EN | RW | [0] enable done interrupt |
| 0x0C | IRQ_STATUS | R/W1C | [0] done pending. `irq = IRQ_EN[0] & IRQ_STATUS[0]` |
| 0x10 / 0x14 | FRAME_ADDR lo / hi | RW | input frame base in DDR (4 KB aligned) |
| 0x18 / 0x1C | OUT_ADDR lo / hi | RW | output / class-map base in DDR (4 KB aligned) |
| 0x20 / 0x24 | WEIGHT_BASE lo / hi | RW | weights + quant params base in DDR (4 KB aligned) |
| 0x28 | PROG_SEL | RW | which ROM program to run (see §6.4) |
| 0x2C | STOP_AT | RW | 0 = run all; N = stop after layer N and STORE its output (debug) |
| 0x30 | CUR_LAYER | RO | layer index currently running |
| 0x34 | CYCLES | RO | clock cycles counted while `busy` |
| 0x38 | ID | RO | constant, e.g. `0x5E6F_0001` (sanity check) |
| 0x3C | ERR_INFO | RO | [7:0] error code, [23:8] layer index, [31:24] source (mover / engine / desc) |

Descriptor addresses are **offsets** from `FRAME_ADDR`, `WEIGHT_BASE` and
`OUT_ADDR`, so the CPU memory map can move without rebuilding the ROM.

---

## 5. Data plane

### 5.1 Data Mover

| Op | Direction | Use |
|---|---|---|
| LOAD | DDR → page | frame tiles, weight blocks, spilled activations |
| STORE | page → DDR | spilled activations, final class map |
| COPY | page → page | re-layout, halo / overlap rows between neighbouring tiles |

All ops are **2D strided**: `rows × row_len` bytes, with a DDR stride and a
buffer stride, so one command cuts a tile (h, w, c-block) out of a feature map
stored in DDR.

AXI rules:

- 128-bit beats (`AxSIZE = 4`), `INCR` bursts of up to 256 beats.
- A burst never crosses a 4 KB boundary (base addresses are 4 KB aligned; row
  bursts are split at 4 KB).
- A read burst is issued only when the internal FIFO has room for the whole
  burst (no deadlock). A write burst starts when the FIFO holds a full burst or
  the last data.
- Start with one outstanding burst per direction; raise it later for
  bandwidth.
- `RRESP` / `BRESP` ≠ OKAY → `dm_err`.

### 5.2 On-chip buffers (paged)

All buffers are `xpm_memory_tdpram`: **port A** belongs to the Data Mover
side (via Router A), **port B** to the engine side (via Router B), so loading
and computing never compete for a port.

| Buffer | Memory | Initial sizing (K26) | Purpose |
|---|---|---|---|
| Activation buffer | BRAM | 8 pages × 32 KB = 256 KB (≈57 BRAM36) | input tiles, ping-pong |
| Weight buffer | URAM | ≈1.1 MB (32 of 64 URAM) | current layer / stage weights + scales |
| Output buffer | BRAM | 4 pages × 32 KB = 128 KB (≈29 BRAM36) | results before STORE |

K26 budget for reference: 117 K LUT, 234 K FF, 1,248 DSP, 144 BRAM36,
64 URAM. Page counts and sizes are parameters; they are ablation knobs.

Buffer port (both A and B): `addr`, `wdata[127:0]`, `we`, `en`,
`rdata[127:0]`, 1–2 cycle read latency.

### 5.3 Paging and the Page Table

A *page* is a fixed-size region of a buffer that holds one tile. The Page
Table keeps, for every page:

- `state`: EMPTY → LOADING → READY → IN_USE → DIRTY → STORING → EMPTY
- `tag`: which tile (h, w, c-block, layer) is resident
- `bank`: which buffer the page belongs to

Rules enforced by the Loop Generator:

- COMPUTE on a page only when it is READY.
- LOAD into a page only when it is EMPTY.
- An output page is reused only after its STORE has finished.

This gives **double buffering**: while the engine computes page 0, the mover
loads the next tile into page 1, and vice versa:

```
LOAD t0→p0 · LOAD t1→p1 · WAIT p0 · COMPUTE p0→o0
LOAD t2→p0 (after p0 released) · WAIT p1 · COMPUTE p1→o1
STORE o0→DDR · … · DONE
```

The schedule is static (known at design time), so this is a
software-managed scratchpad: no cache lookup or eviction policy in hardware.

---

## 6. Control plane

### 6.1 Layer Sequencer FSM

```
IDLE ──start──► RD_DESC ──► RUN_LAYER ──layer_done──► NEXT ──more layers──► RD_DESC
                                                        │
                                       last layer / STOP_AT reached
                                                        ▼
                                                      DONE ──► set STATUS.done, IRQ_STATUS[0]
```

- `RD_DESC`: read descriptor `prog_base[PROG_SEL] + layer_idx` from the ROM.
- `RUN_LAYER`: hand the descriptor to the Loop Generator, wait for `layer_done`.
- `NEXT`: `layer_idx++`, update `CUR_LAYER`; stop if `STOP_AT` matched.
- Any `*_err` → DONE with `STATUS.error` and `ERR_INFO` filled.

### 6.2 Tile / Loop Generator

One generator per layer type family (matmul-like, attention, DWConv,
element-wise), sharing the same output command interface. For each layer it:

1. Computes the tile grid from `H, W, C` and `tile_h, tile_w, tile_c`.
2. For each tile: `addr = base + offset + tile_index × stride`.
3. Issues LOAD (inputs, weights when they change), COMPUTE, STORE (when the
   output does not stay on-chip for the next layer).
4. Overlaps LOAD of tile *n+1* with COMPUTE of tile *n* using the Page Table.
5. Raises `layer_done` when every tile is stored or committed on-chip.

### 6.3 Layer descriptor (256 bits, one ROM word per layer)

| Bits | Field | Notes |
|---|---|---|
| [7:0] | `type` | PATCH_EMB, LN, QKV, SR_CONV, ATTN, PROJ, FC1, DWCONV, FC2, ADD, DEC_MLP, UPSAMPLE, ARGMAX, TEST_COPY … |
| [15:8] | `flags` | last-in-program, residual add, keep-output-on-chip, activation (GELU) |
| [31:16] | `H` | input height (tokens / pixels) |
| [47:32] | `W` | input width |
| [63:48] | `C_in` | |
| [79:64] | `C_out` | |
| [87:80] | `heads` | attention heads |
| [95:88] | `sr_ratio` | efficient-attention spatial reduction |
| [111:96] | `tile_h` | |
| [127:112] | `tile_w` | |
| [143:128] | `tile_c` | |
| [151:144] | `in_page_base` | first activation page used |
| [159:152] | `out_page_base` | first output page used |
| [191:160] | `in_off` | offset from FRAME_ADDR (or scratch region) |
| [223:192] | `w_off` | offset from WEIGHT_BASE; per-channel scales / shifts stored with the weights |
| [255:224] | `out_off` | offset from OUT_ADDR (or scratch region) |

SegFormer-B0 needs ≈60 descriptors (4 stages × [patch embed + 2 blocks of
LN, Q, SR-conv, K/V, attention, proj, LN, FC1, DWConv, FC2] + decoder).

The ROM is generated by a Python script that walks the PyTorch model and
writes a `.mem` file. After a bitstream exists, the ROM contents can be
replaced with `updatemem` (needs the `.mmi`) in seconds, without synthesis or
implementation.

### 6.4 Programs (`PROG_SEL`)

| PROG_SEL | Program | What it proves |
|---|---|---|
| 0 | LOAD → COMPUTE(copy) → STORE, one page | AXI master read/write, engine handshake, irq |
| 1 | multi-tile ping-pong | paging, page table, mover/engine overlap |
| 2 | 2D strided tile cut-out + COPY | strided address generation, halo handling |
| 3 | one real layer (e.g. FC1 of stage 1) | numerics vs PyTorch INT8 reference |
| 0xF | full SegFormer-B0 | end-to-end; `STOP_AT` dumps any layer for debug |

---

## 7. Control signal interfaces (inside the shell)

### 7.1 CU → Data Mover

| Signal | Dir | Width | Meaning |
|---|---|---|---|
| `dm_valid` / `dm_ready` | → / ← | 1 | command handshake |
| `dm_op` | → | 2 | LOAD / STORE / COPY |
| `dm_ddr_addr` | → | 40 | absolute DDR address (base + offset already added) |
| `dm_page`, `dm_buf_addr` | → | 4, 16 | destination / source page and offset in it |
| `dm_src_page` | → | 4 | COPY source page |
| `dm_rows`, `dm_row_len` | → | 16, 16 | 2D transfer shape (row_len in bytes, multiple of 16) |
| `dm_ddr_stride`, `dm_buf_stride` | → | 32, 16 | 2D strides in bytes |
| `dm_done`, `dm_done_page` | ← | 1, 4 | transfer finished, which page became READY / EMPTY |
| `dm_err` | ← | 1 | AXI error or bad command |

### 7.2 CU → Data Routers

| Signal | Dir | Width | Meaning |
|---|---|---|---|
| `sel_a` | → | 2 | bank connected to the Data Mover (act / weight / out) |
| `sel_b` | → | 2 per engine port | banks connected to the engine read / write ports |
| `page_base_a`, `page_base_b` | → | 16 | address offset of the selected page |

### 7.3 CU → Compute Engine

| Signal | Dir | Width | Meaning |
|---|---|---|---|
| `eng_start` | → | 1 | pulse: begin one tile |
| `eng_op`, `eng_arg` | → | 8, 32 | operation and parameter (Phase 1: copy / add / invert / threshold) |
| `eng_in_page`, `eng_w_base`, `eng_out_page` | → | 4, 16, 4 | operands |
| `eng_len` | → | 16 | number of 128-bit beats in the tile |
| `eng_busy`, `eng_done` | ← | 1, 1 | status, `done` is a one-cycle pulse |
| `eng_err` | ← | 1 | e.g. overflow / bad op |

### 7.4 CU ↔ Page Table

| Signal | Dir | Meaning |
|---|---|---|
| `pt_set(page, state, tag)` | → | state transition (from CU, `dm_done`, `eng_done`) |
| `pt_state[page]`, `pt_tag[page]` | ← | checked before every LOAD / COMPUTE / STORE |

---

## 8. Software flow (bare-metal A53, later Linux + UIO)

**Boot (once):**

1. Copy INT8 weights + quant parameters to DDR at `WEIGHT_BASE`;
   `Xil_DCacheFlushRange`.
2. Set up the GIC: connect the ISR to **ID 123**, level-high, enable.
3. Read `ID` and check it.

**Per frame:**

1. Frame is in DDR at `FRAME_ADDR` (camera / file); flush its range.
2. Write `FRAME_ADDR`, `OUT_ADDR`, `PROG_SEL`, `STOP_AT = 0`, `IRQ_EN = 1`.
3. `CTRL.start = 1`.
4. ISR: read `STATUS`, write 1 to `IRQ_STATUS[0]`, set a flag.
5. `Xil_DCacheInvalidateRange(OUT_ADDR, size)`, read the class map
   (H/4 × W/4 uint8). `CYCLES` gives latency.

---

## 9. Bring-up plan

| Step | Test | Pass criterion |
|---|---|---|
| 1 | AXI VIP simulation of the shell (master VIP on `s_axi_ctrl`, slave VIP as DDR) | programs 0–2 pass in simulation |
| 2 | Board: read `ID` over AXI-Lite | `0x5E6F_0001` |
| 3 | PROG_SEL 0, polling on `STATUS.done` | output = input (copy) |
| 4 | PROG_SEL 0 with interrupt on ID 123 | ISR fires once |
| 5 | Sizes 16 B, 4 KB, 4 KB + 16 B, 512×512×3; unaligned address | data correct; unaligned → `error` |
| 6 | Bandwidth: `bytes / (CYCLES / f_clk)` | close to 16 B × f_clk per direction |
| 7 | PROG_SEL 1, 2 | paging and strided cut-out correct |
| 8 | PROG_SEL 3 vs PyTorch INT8 | bit-exact (or within requant rounding) |
| 9 | Replace dummy engine with real engines, PROG_SEL 0xF | mIoU / FPS / power evaluation |

---

## 10. Initial specification targets

| Item | Target |
|---|---|
| Device | K26 SOM, `xck26-sfvc784-2LV-c` |
| Input resolution | 512 × 512 first (B0 ≈ 8 GFLOPs / frame), 512 × 1024 later |
| Precision | INT8 weights / activations, INT32 accumulate, per-channel requant |
| Clock | 250 MHz (`pl_clk0`), single domain initially |
| Data path | 128-bit AXI4 on HP0 (≈4 GB/s per direction ideal); more HP ports if needed |
| Systolic array (later) | 32 × 32 INT8, 2 MACs / DSP48E2 → ≈512 DSP, ≈256 GMAC/s peak |
| Expected rate | ≈15–30 FPS at 512 × 512 at 30–50 % utilisation (to be measured) |
| Output | class map H/4 × W/4 uint8 in DDR, one irq per frame |

---

## 11. Open questions

- Which intermediate tensors stay on-chip between layers (operator fusion)
  vs spill to DDR — decided per layer in the descriptor `flags`.
- Weight buffer policy: per layer vs per stage residency.
- Second clock domain for the compute engine if 250 MHz closes for the shell
  but not for the array.
- Live video path: bare-metal MIPI pipeline vs Linux + V4L2 + `u-dma-buf` +
  UIO (the hardware shell is the same either way).
