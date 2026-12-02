# Roadmap: from one engine to a self-driving multi-engine accelerator

Goal: the CPU writes `FRAME_ADDR`, `OUT_ADDR`, `PROG_SEL`, presses **start
once**, and gets **one interrupt at the end** (or at once on an error). In
between, the accelerator runs every layer of the program, moves data, chains
layers on-chip and keeps several engines busy at the same time.

Tick the boxes as tasks are done. Every phase ends with the design working on
the KR260, so the project never sits in a half-built state.

Where we start (see [ARCHITECTURE.md](ARCHITECTURE.md)): one element-wise engine
(TEST_COPY, RELU, GELU, REQUANT), one 4 KB tile per layer, LOAD → COMPUTE →
STORE strictly in sequence, layers cannot use the previous layer's output,
board-tested at 415–666 MB/s with the engine idle about 80 % of each run.

Constraints found while planning:

- All 16 registers of `seg_accel_regs` are used (6-bit address). New registers
  (watchdog limit, performance counters, program RAM control) need
  `seg_accel_regs` v2 with an 8-bit address (64 registers).
- Free after the current build: 55 of 144 BRAM36, all 64 URAM, ~1,229 DSP,
  ~100 K LUT. Enough for a 16 × 16 systolic array and URAM weights.
- Each buffer has a single port B, so only one engine can use a buffer at a
  time; running engines in parallel (phase 3) needs the buffers split into
  per-page banks.
- Builds take ~17 min with the low-memory flow
  ([BUILD_AND_TEST.md](BUILD_AND_TEST.md) §3); group RTL changes per rebuild.

---

## Phase 0: finish the current state

- [x] Rebuild the bitstream with the `STATUS.error` fix (`114eef7`) and export the XSA
      (built together with phase 1)
- [ ] Vitis: Update Hardware Specification for `segformer_platform` (apps were
      rebuilt from the terminal and loaded with `scripts/run_board.tcl`; the PS
      did not change, so this is only to keep the IDE consistent)
- [x] Board: `simple_test` → `RESULT: PASS`
- [x] Board: `accel_demo` → `DEMO: PASS`; times recorded in ARCHITECTURE.md
- [x] Tag: `v0.2-phase1` (phase 0 and 1 passed on the same bitstream; no separate `v0.1`)

**Done when:** 30 / 30 and the demo pass on the board. ✅

---

## Phase 1: one start, many layers, many tiles

Make `loop_gen` handle a whole chain of layers and layers larger than one page,
overlapping data movement with compute.

### 1.1 Descriptor flags (format v2)

- [x] Define the flag bits in `scripts/gen_desc_rom.py` and ARCHITECTURE.md §6.3:
  `[0] LAST`, `[1] RESIDUAL` (reserved for phase 2), `[2] KEEP_ON_CHIP`
  (skip STORE), `[3] IN_FROM_PAGE` (skip LOAD, input = previous output page),
  `[4] IN_BASE_OUT` (LOAD from `OUT_ADDR + in_off` instead of `FRAME_ADDR`).
  The old `F_GELU` bit goes away (GELU is an engine op now).
- [x] Previous layer's output page: named directly in the next descriptor's
  `in_page_base` (the generator knows it), no extra state in `layer_seq`.

### 1.2 Layer chaining in `loop_gen`

- [x] `IN_BASE_OUT`: choose the LOAD base (`frame_addr` or `out_addr`).
- [x] `KEEP_ON_CHIP`: skip STORE; set the output page to READY (not DIRTY) so the
  next layer can read it.
- [x] `IN_FROM_PAGE`: skip LOAD; drive `sel_b_in = BANK_OUT` and
  `page_base_b_in` = previous output page; after COMPUTE set that page EMPTY.
- [x] Output page alternation for chained layers (8 → 9 → 8 …) so a layer never
  reads and writes the same page.

### 1.3 Multi-tile layers with ping-pong pages

- [x] Tile grid: `n_h = H / tile_h`, `n_w = W / tile_w` (channels whole per
  tile for element-wise ops); per-tile DDR address
  `base + off + (th · tile_h · W + tw · tile_w) · C`.
- [x] Split `loop_gen` into three cooperating FSMs: **load**, **compute**,
  **store**, each walking the tile list and synchronised only through page
  states (scoreboard): load fills page A while compute uses page B; store drains
  out page A while compute fills out page B.
- [x] `dm_cmd` arbitration: one DataMover command stream shared by load and
  store (round-robin per command; one MM2S + S2MM pair per row as today).
- [x] `layer_done` when the last tile is stored (or committed on-chip).
- [x] Optional: longer DataMover commands when rows are contiguous
  (`row_len · rows` in one command if `stride == row_len`) to cut per-row
  latency (program 0 today: 16 commands of 256 B).

### 1.4 Watchdog and error stop

- [x] Per-layer cycle limit in `loop_gen` (parameter, e.g. 2²⁴ cycles for now;
  register in phase 3): on expiry stop, `ERR_INFO` source `0x04` code `0x04`
  ("timeout") with the layer number, one interrupt.
- [x] Any `dm_err` / `eng_err` in any FSM stops all FSMs (no further commands
  issued) before reporting.

### 1.5 New ROM programs

- [x] 6: REQUANT → GELU → REQUANT, 4 KB, fused on-chip (1 LOAD, 1 STORE)
- [x] 7: RELU → GELU chained through DDR (`IN_BASE_OUT`)
- [x] 8: GELU on 64 KB (16 tiles) from one start
- [x] 9: 64 KB, REQUANT → GELU fused, multi-tile (the Mix-FFN activation step)

### 1.6 Verification

- [x] `tb_step6.v`: programs 6–9 byte-exact; count DataMover commands to prove
  LOAD / STORE were skipped; check one interrupt per program.
- [x] Overlap measured in `tb_step6.v` (DataMover model with latency): program 8
  vs 16 × program 4 (69 % in simulation, 74 % on the board).
- [x] Watchdog test: engine model that never finishes → timeout error.
- [x] Rebuild (one build for all of phase 1), timing at 100 MHz.
- [x] `simple_test` groups [9]–[12] for programs 6–9 and the cycle counts.
- [x] `accel_demo` part A from one start; part B with program 6 / 7.
- [x] Docs: ARCHITECTURE.md §6, `svg/control_unit.svg` (three FSMs),
  `svg/run_sequence.svg` (fused path now real).

**Done when:** 64 KB REQUANT → GELU runs from one start with one interrupt,
byte-exact on the board, and faster than 16 separate runs. ✅ (`v0.2-phase1`:
program 9 bit-exact; 64 KB GELU in 13,271 cycles vs 17,872 for 16 runs)

Carried over: fused **multi-tile** groups (KEEP_ON_CHIP / IN_FROM_PAGE need
single-tile layers today), and a faster path for short strided rows
(program 2: 483 MB/s with 64 B rows).

---

## Phase 2: richer vector engine and run-time programs

### 2.1 Two-input element-wise: residual ADD

- [x] Engine op `ADD` (0x13): `y = sat8(((a·Ma + b·Mb + r) >> S) + zp)`, `Ma` /
  `Mb` signed 8-bit (enough for test scales; wider multipliers when the real
  model's residual scales are known).
- [x] Second operand read through the engine's `w` port from the **wgt** buffer:
  pages 12–15 (12 / 13 ping-pong) are the second-input pages, so ADD uses three
  buffers at once (in1 act, in2 wgt, out out) and `router_b` stays unchanged.
- [x] Descriptor `[95:80]` = second-input offset / 4 KB, flag `IN2_BASE_OUT`
  (bit 1) picks `OUT_ADDR` instead of `FRAME_ADDR` as its base; `loop_gen`
  loads both inputs per tile and waits for both pages.

### 2.2 ARGMAX (final class map)

- [x] Engine op `ARGMAX` (0x14) over `C` channels per pixel (C multiple of 16,
  ≤ 256): 16-lane max tree + running max across `C/16` words, first index wins
  on ties; 1 byte per pixel, packed 16 per output word.
- [x] Descriptor `C_out` field (`[79:64]`, 0 = `C_in`): `loop_gen` sizes the
  STORE from the output shape.

### 2.3 Program RAM instead of a fixed ROM

- [x] `desc_rom` → Block Memory Generator **Simple Dual Port RAM**: port A
  written through the register IP (`PROG_ADDR`, `PROG_DATA0–7`, `PROG_CTRL`;
  simpler than a second AXI BRAM controller and no new address range), port B
  to `layer_seq` (unchanged 2-cycle read).
- [x] The `.coe` contents stay the power-on default (programs 0–11).
- [x] Driver: `seg_load_program()` (slots 12–15, words 0x40–0xFE),
  `SEG_REQUANT_ARG` / `SEG_ADD_ARG` set arguments from software.
- [x] Still self-driving: the CPU writes the program once, never per layer.

### 2.4 Register IP v2

- [x] `seg_accel_regs` 8-bit address: `VERSION` (0x40 = `0x0002_0000`),
  `WDT_LIMIT` (0x44, 0 = default 2²⁴), `PROG_*` (0x48–0x6C); 0x00–0x3C
  unchanged, so phase 1 software runs as before.
- [x] Re-packaged and upgraded by `scripts/bd_phase2.tcl`;
  `tb_seg_accel_regs.v` and `tb_status.v` (RAM write → run) extended.

### 2.5 Verification

- [x] `tb_step6.v`: program 10 (residual, 64 KB) and 11 (ARGMAX) byte-exact;
  `tb_status.v`: program written through the registers runs.
- [x] Rebuild: first build missed timing (−0.200 ns, wgt_buf → ADD multipliers);
  one register stage after the buffer reads in the engine → WNS +0.560 ns.
- [x] Board (`simple_test` [10]–[12], `accel_demo` E): residual
  `x + GELU(REQUANT(x))` on 64 KB from one start; ARGMAX over 32 classes
  (SegFormer's 19 Cityscapes classes pad to 32); watchdog error from
  `WDT_LIMIT` and recovery; a new program written at run time.

**Done when:** a residual block and an ARGMAX run on the board, with arguments
chosen by software at run time. ✅ (`v0.3-phase2`: program 10 in 46,557 cycles,
program 11 in 4,295 cycles, run-time program GELU(x / 2) on 64 KB bit-exact;
19,426 LUT, 93 BRAM36, 61 DSP)

Carried over: soft reset does not reset the AXI DataMover; after an error
(e.g. watchdog) software waits for in-flight transfers before the soft reset.
A clean drain / DataMover reset belongs with the phase 3 error handling.

---

## Phase 3: several engines working at the same time

### 3.1 Engine interface and dispatch

- [ ] Write the engine interface spec (start, op, arg, in / in2 / out pages,
  len → busy, done, err) in ARCHITECTURE.md; every engine follows it.
- [ ] Descriptor: `engine` field (which engine) separate from `op`.
- [ ] Engine 0 = today's vector engine; engine 1 = placeholder second engine
  (e.g. a second vector engine) until phase 4.

### 3.2 Memory for parallel access

- [ ] Split act / out buffers into per-page banks so two engines can use two
  pages at once, built directly in **URAM** with `xpm_memory`
  (`MEMORY_PRIMITIVE = "ultra"`; Block Memory Generator cannot make URAM).
  Today 84 of 88.5 BRAM36 are the test buffers + ROM; moving them to URAM
  (≈ 28 of 64 URAM for weights + activation + output pages) frees BRAM for the
  matmul engine's accumulators and staging buffers.
- [ ] Weight buffer in URAM at the same time (≈ 512 KB: the largest SegFormer-B0
  layer, 256 ↔ 1024 channels = 256 KB, plus prefetch of the next layer).
- [ ] `router_b` → crossbar: N engine ports × page banks, conflict-free by
  construction (the scheduler never gives one page to two engines).
- [ ] DataMover side: address map per bank (SmartConnect M ports or one BRAM
  controller per bank group).

### 3.3 Scheduler

- [ ] Task queue per engine; a task is issued when its input pages are READY
  and its output page is EMPTY (scoreboard on the page table).
- [ ] Dependencies between layers through pages only (no global barriers).
- [ ] Deadlock check: every page has exactly one producer and one consumer per
  layer; simulation assertion if a task waits longer than N cycles.

### 3.4 Performance counters

- [ ] Per engine busy / idle cycles, DataMover busy cycles, per layer cycles
  (registers in `seg_accel_regs` v2, or a small counter RAM read by the CPU).
- [ ] `simple_test` prints a utilisation table.

### 3.5 Verification

- [ ] `tb_parallel.v`: two engines on different pages at the same time, results
  byte-exact, total cycles < sum of both.
- [ ] Rebuild; board test with two engines.

**Done when:** two engines run concurrently on the board, from one start, and
the counters show the overlap.

---

## Phase 4: matmul and DWConv engines (the real SegFormer work)

### 4.1 Systolic matmul engine

- [ ] Choose the dataflow (weight-stationary vs output-stationary) and size
  (start 16 × 16 INT8; 2 MACs per DSP48E2 later).
- [ ] INT8 × INT8 → INT32 accumulate, K split into tiles with an accumulator
  buffer, bias add, REQUANT fused at the output.
- [ ] Weight path: LOAD weight blocks from `WEIGHT_BASE + w_off` into
  `wgt_buf`; define the weight layout in DDR (blocked for the array).
- [ ] Weight buffer in URAM (`xpm_memory`, Block Memory Generator cannot target
  URAM).
- [ ] Unit testbench against a Python reference (random INT8 matrices).

### 4.2 Reference flow from PyTorch

- [ ] Python: quantise one SegFormer-B0 linear layer (e.g. stage-1 FC1) to INT8,
  export input, weights, bias, scales and the expected output.
- [ ] `gen_desc_rom.py` (or program RAM) program `0xE` = that layer.
- [ ] Board: program `0xE` output vs PyTorch: bit-exact or within rounding.

### 4.3 DWConv engine

- [ ] 3 × 3 depthwise conv with line buffers; halo rows via `COPY` between tiles.
- [ ] Testbench vs Python; board test.

### 4.4 Clock and timing

- [ ] Try 150 → 250 MHz for the engines (second clock domain if the shell does
  not close timing); measure.

**Done when:** one real SegFormer-B0 layer runs on the board and matches
PyTorch.

---

## Phase 5: SegFormer-B0 end to end

- [ ] Attention: Q / K / V projections (matmul), efficient attention with spatial
  reduction (SR conv), softmax (vector engine LUT + reduction), tiled with
  online normalisation.
- [ ] LayerNorm in the vector engine (mean / variance reduction, rsqrt LUT).
- [ ] Overlap patch embedding (conv as matmul), decoder MLP, upsample, ARGMAX.
- [ ] Program generator that walks the PyTorch model → full program `0xF`
  (~60 layers), `STOP_AT` to compare any layer.
- [ ] Evaluation: latency, FPS, PL power, mIoU on Cityscapes vs PyTorch.
- [ ] Optional: Linux + UIO driver, camera input.

**Done when:** a 512 × 512 frame is segmented on the board from one start, with
mIoU, FPS and power measured for the report.
