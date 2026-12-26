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

Results and analysis: [PHASE3_RESULTS.md](PHASE3_RESULTS.md).

### 3.1 Engine interface and dispatch

- [x] Engine interface spec in ARCHITECTURE.md §5.5 (start, op, arg, in / in2 /
  out page, len → busy, done, err, abort); the page id travels in the port address.
- [x] Descriptor `engine` field `[151:148]`, separate from `op`; flag
  `CONCURRENT` (flags bit 5) starts the next layer without waiting.
- [x] Engine 0 = vector engine; engine 1 = a second vector engine (placeholder
  until phase 4). One `loop_gen` per engine ("lane"); `layer_seq` dispatches in
  program order to the lane named by the descriptor.

### 3.2 Memory for parallel access

- [x] Buffers split into 16 page banks of 32 KB in **URAM** (`page_mem`,
  `xpm_memory_tdpram`, 2 URAM288 per page = 32 URAM). BRAM 93 → 17.5 BRAM36.
- [ ] Weight buffer ≈ 512 KB in URAM: moved to phase 4 (needs the weight layout
  of the matmul engine). Note: a 32 KB page uses only half the depth of its two
  URAMs; 64 KB pages would double capacity with the same 32 URAM.
- [x] `router_b` → crossbar: 2 engines × {in, w, out} → 16 pages (5 K LUT),
  conflict-free because the page table gives a page to one port at a time
  (simulation prints an error otherwise).
- [x] DataMover side: the three AXI BRAM Controllers stay (act window 256 KB,
  out / wgt 128 KB); `page_mem` decodes the page from the address.

### 3.3 Scheduler

- [x] Task queue per engine: a tile is issued when its input page is READY and
  its output page EMPTY (page table scoreboard, second set port per lane).
- [x] Dependencies between layers through pages only: `KEEP_ON_CHIP` /
  `IN_FROM_PAGE` now work on multi-tile layers (producer on one lane, consumer
  on the other, ping-pong pages).
- [x] Deadlock check: a producer without a consumer stops at tile 2; the
  watchdog ends the run (`tb_parallel.v`, board-tested via the lane-error case).
  Dispatch is in program order (a layer waiting for a busy lane blocks the
  ones after it).

### 3.4 Performance counters

- [x] `seg_accel_regs` v3: `PERF_ENG0`, `PERF_ENG1`, `PERF_BOTH` (overlap),
  `PERF_DM` at 0x70–0x7C, `VERSION` = `0x0003_0000`; `seg_perf()` in the driver.
- [x] `simple_test` [13] and `accel_demo` F print the table.

### 3.5 Error handling (carried over from phase 2)

- [x] `dm_cmd` drains the DataMover on abort / soft reset (reset by
  `peripheral_reset` only); a run that fails reports done only when the mover
  is quiet; the abort clears the page table and stops both engines. Software no
  longer waits before a soft reset (`simple_test` [10], [13]).

### 3.6 Verification

- [x] `tb_parallel.v`: programs 12 and 13 byte-exact and faster than program 9,
  `PERF_BOTH` > 0, engine-id error, producer without consumer, lane error
  aborts the other lane, soft reset in the middle of a transfer (fails with
  the phase 2 wiring: 49,392 bytes wrong; passes with the drain).
  `tb_page_mem.v`: both ports of all 16 pages, byte enables.
- [x] Rebuild: WNS +0.190 ns at 100 MHz; board test with two engines.

**Done when:** two engines run concurrently on the board, from one start, and
the counters show the overlap. ✅ (`v0.4-phase3`: program 12 in 13,278 cycles
and program 13 in 11,018 cycles against 26,576 for program 9, same result;
`PERF_BOTH` = 1,827 cycles in program 13; 28,093 LUT, 17.5 BRAM36, 32 URAM,
121 DSP)

Open after phase 3 (see PHASE3_RESULTS.md): the DataMover is the bottleneck
(busy 99.6 % of program 12); the critical path is the start-time descriptor
check in `loop_gen`; ADD's second-input pages are fixed (12 / 13), so only one
lane at a time can run ADD; a hung DataMover now needs a PL reset.

## Phase 3.5: DataMover and timing fixes

- [x] LOAD and STORE as independent stream paths (MM2S → page writer, page
  reader → S2MM; `dm_fifo` removed), 4 jobs in flight per direction.
- [x] `loop_gen` descriptor check pipelined; URAM output register (2-cycle
  engine reads).
- [x] `in2_page` descriptor field for ADD; generator check for producers
  without a consumer; simulation DataMover model calibrated to the board.

**Done:** ✅ (`v0.5-phase3.5`) every DDR-bound program 2.0–2.25× faster on the
board (64 KB GELU 133 → 59 µs, up to 2.2 GB/s), program 12 61 µs with both
engines busy 3,016 cycles; WNS +0.369 ns. Details:
[PHASE3_RESULTS.md](PHASE3_RESULTS.md) §8.

- [x] Extended board tests (`simple_test` [14]–[22], 77 checks): shapes,
  REQUANT corners, concurrent ADDs (found and fixed a `dm_cmd` queue-full bug),
  STOP_AT, high DDR, 300-run stress, tile sweep, DataMover DECERR (recovers
  without a PL reset). Diagrams regenerated (`scripts/gen_svg.py`).
  (`v0.5.1-phase3.5`)

Open: page rings of 3–4 pages per lane (hide the rest of the latency), COPY in
the new path (halos), engine lane math is the critical path, pipelines longer
than the number of engines deadlock (in-order dispatch; generator check to add).

---

## Phase 4: matmul and DWConv engines (the real SegFormer work)

### 4.1 Systolic matmul engine ✅ (`v0.6-phase4.1`, [PHASE4_RESULTS.md](PHASE4_RESULTS.md))

- [x] Dataflow: weight-stationary 16 × 16 INT8 (16 weight rows in registers,
  one token word per cycle); 2 MACs per DSP48E2 later.
- [x] DSP budget (1,248): now 418 (matmul 288, vectors 96, control 26).
  Target with a 32 × 32 packed array ≈ 650–700. `engine_1` = vector unit +
  matmul unit (programs 12 / 13 keep working).
- [x] INT8 × INT8 → INT32 accumulate (BRAM per token), K in 16-channel passes,
  per-channel bias + INT16 multiplier, layer shift / zero point fused.
- [x] Weight path: chunks of output channels (one 32 KB page, two pages
  ping-pong) from `WEIGHT_BASE + w_off`; blocked layout (`scripts/mm_ref.py`).
- [ ] Weight buffer in URAM larger than a page (32 URAM still free): today
  weights stream one chunk at a time.
- [x] Testbench against a Python reference (`tb_matmul.v`, 5 shapes) and board
  tests vs a C reference (`simple_test` [23], `accel_demo` G): bit-exact,
  up to 202 MACs / cycle (79 % of peak).
- [ ] Double-buffer the weight registers and the accumulator (array waits
  between passes: 50–82 % of peak).

### 4.2 Reference flow from PyTorch ✅ (`v0.7-phase4.2`)

- [x] Python (`scripts/export_layer.py`, PyTorch + transformers in `.venv`):
  SegFormer-B0 Cityscapes stage-1 block-0 FC1 (32 → 128) on 128 × 128 tokens,
  calibrated on a test image; INT8 per-tensor activations, INT8 per-channel
  weights, INT32 bias, INT16 multiplier + shift; exports input, packed
  weights, the integer result and PyTorch's own output.
- [x] `gen_desc_rom.py` program `0xE` = that layer (`mm_layer`, S = 23).
- [x] Board (`simple_test` [24]): 300,699 cycles (3.0 ms, 22.3 GMAC/s);
  bit-exact vs the integer reference; vs PyTorch 87.3 % equal, 100 % within
  1 LSB (cosine 0.99958 vs float).
- [ ] Next layers of the same flow: FC2 (after DWConv + GELU), Q / K / V, the
  decoder 1 × 1 fuse conv (56 % of all MACs).

### 4.3 DWConv engine ✅ (`v0.8-phase4.3`)

- [x] 3 × 3 depthwise conv in engine 1 (`seg_accel_dw.v`): 144 INT8
  multipliers (9 taps × 16 channels), two line buffers, per-channel requant.
  Halos are loaded with each tile (clipped at the image edge, `dm_cmd` writes
  them with the frame's row pitch) instead of a COPY between tiles; frame
  pixels outside the image are masked (zero padding).
- [x] Testbench vs Python (`tb_dwconv.v`, 4 shapes + DWCONV → GELU + real
  slice); board: `simple_test` [25] (6 shapes) and program 14 = real
  SegFormer FC1 → DWCONV: DWCONV 2.17 ms, bit-exact, within 2 LSB of PyTorch.
- [ ] Speed: 12–87 MACs / cycle of 144. Double-buffer the per-block parameters
  and overlap the drain; small tiles (C = 1024 → 2 × 2) need channel tiling.

### 4.4 Clock and timing

- [x] Pipeline the crossbar (registered requests / data, page read latency 4),
  the vector engine (stage after the multiplier) and the matmul / DWCONV read
  chains; `pl_clk0` 100 → 142.857 MHz (`scripts/set_clock.tcl`), WNS
  +0.125 ns; FSBL regenerated (`scripts/update_platform.py`).
- [x] Measured on the board: every program 1.39–1.41× faster (cycle counts
  +1–2 % from the deeper pipeline); FC1 2.13 ms (31.4 GMAC/s), DWCONV 1.55 ms.
- [ ] 167–250 MHz: remaining paths are routing of the 128-bit engine buses
  (engines 145–154 MHz out of context); needs floorplanning or a second,
  faster clock domain for the engines.

**Done when:** one real SegFormer-B0 layer runs on the board and matches
PyTorch.

---

## Phase 5: SegFormer-B0 end to end

Results: [PHASE5_RESULTS.md](PHASE5_RESULTS.md).

### 5.1 Whole-model INT8 reference (tag `v0.10-phase5.1`)

- [x] `scripts/seg_int8.py` + `scripts/int_ops.py`: SegFormer-B0 end to end with
  only accelerator integer ops; own float forward pass = HF logits (2.7e-5).
- [x] Decoder folded (linear_proj · linear_fuse · BatchNorm per stage, before
  the upsample): 7.84 → 3.55 GMAC per frame, exact in float.
- [x] Integer specs: LayerNorm (sum / sum of squares, rsqrt table, matmul output
  stage), softmax B (exp table, per-row reciprocal after P·V), GELU table per
  layer with zero point folded into FC2, exact bilinear upsample.
- [x] Quantisation chosen by experiment: per-tensor max scales, INT8 per-channel
  weights, 8-bit ADD multipliers. Synthetic scenes: 88 % of pixels agree with
  float (96 % where float is confident). Stage 4 is the weakest point.
- [ ] Accuracy on real Cityscapes images (needs the dataset).

### 5.2 Vector engine: LUT and LayerNorm (tag `v0.11-phase5.2`)

- [x] LUT op (0x17): 256-entry table per layer, loaded on the first tile into 16
  lane copies (LUTRAM); GELU at any scale, with zero point.
- [x] LAYERNORM op (0x16, `rtl/seg_accel_ln.v`): per-token sum / sum of squares,
  1024-entry rsqrt ROM, per-channel output stage; streams ~1 word / cycle.
- [x] Engine 0 only (`HAS_PARAM_OPS`); `loop_gen` loads the parameter block
  once per layer, like DWCONV weights.
- [x] Bit-exact vs `int_ops.py` in simulation (`tb_p52.v`) and on the board
  (`simple_test` [26], 109 checks): C = 16 / 32 / 160 / 256, real stage-1 ln1
  and GELU on 128 x 128 tokens, ln2 pipelined into FC1 on engine 1.
  142.857 MHz kept (WNS +0.093 ns).

### 5.3 Attention (tag `v0.12-phase5.3`)

- [x] Fused ATTN op (0x21) in engine 1's matmul unit instead of separate
  QK^T / SOFTMAX / P·V layers: scores in a local 16 KB buffer (no DDR round
  trip), row max while scoring, exp table + row sum + table reciprocal, V
  transposed while it loads, per-row multiplier in the output stage.
- [x] `loop_gen`: heads as weight chunks (K_h + V_h in one 2D LOAD, a 272-byte
  parameter block per head), Q / ctx as 32-byte strided rows.
- [x] Bit-exact on the board (`simple_test` [27], 118 checks): random heads,
  extreme rows, real stage-4 (8 heads, 1.76 ms) and full stage-1 attention
  (16,384 queries, 13.5 ms). Timing met at 142.857 MHz (WNS +0.419 ns).
- [ ] Speed: ~53 % of the array's peak (pass drains, softmax); double-buffer
  the weight registers and overlap the softmax with the next tile.

### 5.4 Patch embeddings, SR conv, decoder upsample (tag `v0.13-phase5.4`)

- [x] CONV layer (0x22): MATMUL on an im2col gather built by `loop_gen` from 2D
  DataMover commands (k rows of k·C bytes per output row, overlapping windows),
  zero padding from a zero block; quiet LOADs (`dm_cmd` op 3) so a gathered
  page turns READY once; weight chunks over two pages (SR conv K = 2048).
  Covers the SR convs (kernel = stride) and the stage 2–4 patch embeddings.
- [x] Stage-1 patch embedding (7 × 7 on RGB, 21-byte rows): the CPU writes the
  input im2col'd while it normalises the frame (driver, phase 5.5).
- [x] UPSAMPLE op (0x18, engine 0): bilinear x2 / x4 / x8, row buffer + sliding
  pair, one rounding; bit-exact vs `int_ops.upsample_ref`.
- [x] Board (`simple_test` [28], 131 checks): real stage-2 / stage-4 patch
  embeddings, stage-1 / stage-3 SR convs, decoder maps x8 and x2 (4 MB each).
  Timing met at 142.857 MHz (WNS +0.117 ns).
- [ ] Speed: patch embedding of stage 4 re-gathers its tokens for each of 16
  weight chunks (8.6 ms); upsample stores 32-byte rows (9.2 ms per map).

### 5.5 Full program (tag `v0.14-phase5.5`)

- [x] `seg_int8.py` records its INT8 graph as a layer IR; `scripts/seg_program.py`
  compiles it into 141 descriptors (tiles, DDR plan, one weight blob), the
  classifier padded to 32 classes.
- [x] CPU input step (768-entry table + im2col 7 × 7 / 4) in C, byte-exact.
- [x] Board (`simple_test` [29]): a 512 × 512 frame from one start in 214 ms
  (4.6 FPS); all 141 layer outputs bit-exact (CRC32), class map identical.
  Per-layer cycles with `STOP_AT`. *sim*: `tb_frame.v` at 128 × 128.
- [ ] Speed: layers still run one after the other through DDR; overlap the
  engine-0 layers (LayerNorm, GELU, ADD) with engine 1 (CONCURRENT /
  KEEP_ON_CHIP), attention and Mix-FFN efficiency, decoder stores.

### 5.6 Evaluation on real images (tag `v0.15-phase5.6`)

- [x] 8 real Cityscapes images (Ultralytics cityscapes8, Aachen) as 16 tiles of
  512 × 512, INT8 calibrated on real images (`scripts/eval_real.py`); the
  board's class maps read back over JTAG (`scripts/read_results.tcl`).
- [x] Board = INT8 model on every pixel; mIoU 63.2 % (float 65.3 % on the same
  tiles, 66.2 % on the whole image), pixel accuracy 96.4 % (float 96.5 %);
  214 ms per tile on the board.
- [ ] Official Cityscapes val set (500 images, needs the Cityscapes login);
  these 8 are from the training split, so the absolute mIoU is optimistic.
- [ ] PL power (no measurement set-up yet; Vivado's estimate as a first number).
### 5.7 Speed: double-buffered matmul weights, whole-channel upsample (tag `v0.16-phase5.7`)

- [x] Matmul unit: two banks of weights / bias / M, a loader filling the idle
  bank while the streamer runs the current pass, the bank travelling with each
  token: passes back to back, no drain (small token tiles were ~50 % idle).
  Helps every engine-1 layer, including ATTN.
- [x] UPSAMPLE tiles of any row count: one output row with all 256 channels
  (32 KB contiguous) per tile instead of 128-channel slices.
- [x] Board: a 512 × 512 frame in 155.8 ms (6.4 FPS, was 214.0 ms), all 141
  layers still bit-exact, real-image class maps unchanged. WNS +0.234 ns.
- [x] Measured against PyTorch CPU / CUDA on one image (time per stage, power:
  SOM 4.35 W by its INA260), collage in `docs/img/`; checkpoint
  `checkpoints/v0.16-phase5.7` (bitstream, XSA, FSBL, apps).
- [x] Next (done in phase 6): overlap engine 0 with engine 1 (CONCURRENT /
  KEEP_ON_CHIP), fuse the decoder sums into the upsample.

- [ ] Optional: Linux + UIO driver, camera input.

**Done when:** a 512 × 512 frame is segmented on the board from one start, with
mIoU, FPS and power measured for the report. ✅

---

## Phase 6: speed ([PHASE6_RESULTS.md](PHASE6_RESULTS.md))

- [x] 6.1 Matmul array 16 × 32 = 512 MACs, two products per DSP.
- [x] 6.2 UPADD (upsample + add + ReLU in one layer), pyramid decoder.
- [x] 6.3 Compiler chains 24 layer pairs through on-chip pages on both engines.
- [x] 6.4 CPU input step 106 → 6.3 ms; streaming with two input buffers.
- [x] Board: 76.9 ms per frame (12.9 FPS), 12.8 FPS end to end, bit-exact, mIoU 62.8 %.
- 6.5 - 6.8 became phase 7.

## Phase 7: 1024 MACs, less memory traffic, faster clock ([PHASE7_RESULTS.md](PHASE7_RESULTS.md))

- [x] 7.1 32 x 32 array, 256-bit 64 KB pages, attention and convolution fed from whole blocks (simulated).
- [x] 7.2 Pipelining for 200 MHz (every block meets 5 ns out of context).
- [x] Full frame bit-exact in simulation: 6.12 M cycles (phase 6: 11.80 M).
- [x] Full build: timing met at 166.7 MHz; 200 MHz misses by 0.82 ns (wiring, spread over the design).
- [x] Board: 36.96 ms per frame (27.0 FPS), 26.6 FPS end to end, 5.21 W, bit-exact, mIoU 62.8 %.
- 30 FPS became phase 8.

## Phase 8: 30 FPS ([PHASE8_RESULTS.md](PHASE8_RESULTS.md))

- [x] 8.1 Second DDR read port: every LOAD split over two DataMovers; no SmartConnect in the data path.
- [x] 8.2 Depthwise unit without a pause between channel blocks.
- [x] 8.3 Streaming: the next frame starts before the CPU copies the last class map.
- [x] Full frame bit-exact in simulation: 5.26 M cycles; full build: timing met at 166.7 MHz (+0.090 ns).
- [x] Board: 31.68 ms per frame (31.5 FPS), 31.0 FPS end to end, 5.35 W, bit-exact, mIoU 62.8 %.

**Done when:** the frame rate target is reached (30 FPS) with the board still bit-exact. Reached 2026-12-26.
