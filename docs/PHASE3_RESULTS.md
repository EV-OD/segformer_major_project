# Phase 3 results: two engines, URAM page banks, DataMover drain

Board: KR260 (K26, `xck26-sfvc784-2LV-c`), PL clock 100 MHz, bitstream of tag
`v0.4-phase3`. Every number below is from the board unless marked *sim*.
Logs: `build/uart_phase3_test.log` (`simple_test`), `build/uart_phase3_demo.log`
(`accel_demo`), not in git.

## 1. Test summary

| Test | Where | Result |
|---|---|---|
| 7 testbenches (regs, seq, status, loopgen errors, page_mem, all programs 0–11, two engines + errors) | Icarus | all PASS |
| `simple_test` groups 1–13 | board | **RESULT: PASS** |
| `accel_demo` parts A–F | board | **DEMO: PASS**, every output bit-exact |
| Timing | Vivado 2025.2 | WNS +0.190 ns, WHS +0.010 ns at 100 MHz |
| Descriptor RAM power-on contents | `.mif` vs `desc_rom.mem` | 256 / 256 words match |

New board checks in phase 3 (`simple_test` [3], [10], [13], `accel_demo` F):

- all three AXI windows at their new sizes (256 / 128 / 128 KB), one word in
  each of the 16 URAM pages;
- programs 12 and 13 bit-exact, both engines used, overlap counted;
- engine id 2 → `ERR_INFO 0x01000006`;
- an engine-1 error while engine 0 runs a 64 KB layer → both stop,
  `ERR_INFO 0x03000103` (engine / layer 1 / unsupported op), STATUS idle, the
  next run is bit-exact without a soft reset;
- watchdog, then soft reset **without** the old 1 M-iteration wait;
- soft reset while the DataMover is moving data (STATUS busy), new start at
  once → bit-exact (the drain works on silicon);
- a two-engine program written at run time (`seg_layer_t.engine`).

## 2. Performance

REQUANT → GELU on 64 KB, same output three ways (cycles at 100 MHz):

| Program | Cycles | µs | Engine 0 busy | Engine 1 busy | Both busy | DataMover busy | DDR transfers |
|---|---|---|---|---|---|---|---|
| 9: one engine, chained through DDR | 26,576 | 265 | 8,320 (31 %) | 0 | 0 | 26,480 (99.6 %) | 64 |
| 12: engine 0 → engine 1, tile by tile on chip | 13,278 | 132 | 4,160 (31 %) | 4,160 (31 %) | 232 | 13,228 (99.6 %) | 32 |
| 13: two 32 KB halves, one per engine | 11,018 | 110 | 4,104 (37 %) | 4,104 (37 %) | 1,827 | 9,155 (83 %) | 4 |

- Program 12 takes **50 %** and program 13 **41 %** of program 9's time.
- Programs 0–11 run as fast as in phase 2 (program 8: 13,290 vs 13,271
  cycles, program 10: 46,489 vs 46,557), so URAM + crossbar cost nothing at
  100 MHz.
- *sim* vs board: program 13 10,491 vs 11,018 (+5 %), program 12 10,322 vs
  13,278 (+29 %). The DataMover model (60-cycle latency per command) is
  optimistic for many 4 KB commands. On the board a 4 KB transfer costs about
  415 cycles, of which 256 move data.

## 3. Resources

| | Phase 2 | Phase 3 | K26 |
|---|---|---|---|
| LUT | 19,426 | 28,093 (24 %) | 117,120 |
| FF | – | 25,950 (11 %) | 234,240 |
| BRAM36 | 93 (65 %) | **17.5** (12 %) | 144 |
| URAM | 0 | **32** (50 %) | 64 |
| DSP | 61 | 121 (10 %) | 1,248 |

Per block (LUT / FF / DSP): `router_b` 4,172 / 34 / 0; each `engine`
2,962 / 504 / 48 (+ 9 RAMB18 GELU tables); each `loop_gen` 1,257 / 970 / 12;
`page_mem` 608 / 7 / 0 + 32 URAM; `dm_cmd` 413 / 416 / 1; `layer_seq` 106 /
345; `page_table` 97 / 48. The two SmartConnects (11.4 K LUT) are still the
largest single item.

## 4. Good things

1. **Two engines from one start, proved on silicon.** The counters show real
   overlap: 1,827 cycles with both engines busy in program 13, out of 4,104
   per engine (89 % of the possible overlap).
2. **Dataflow scheduling through page states only.** No global barrier, no
   new control block. A producer layer on engine 0 and a consumer on engine 1
   pipeline tile by tile with the existing page table, and the same descriptors
   still work with one engine.
3. **Half the DDR traffic for chained layers.** Program 12 keeps the
   intermediate on chip: 32 transfers instead of 64, and half the time.
4. **Backwards compatible.** Programs 0–11 and all phase 1–2 software run
   unchanged, with identical results and almost identical cycle counts.
   Without `CONCURRENT` the sequencer behaves exactly as before.
5. **BRAM freed for phase 4.** The buffers moved to URAM: 93 → 17.5 BRAM36,
   126 BRAM36 free for matmul accumulators and staging.
6. **Robust error handling.** Errors from either lane abort both; the
   DataMover is drained; the page table is cleared; done comes only when the
   hardware is quiet. The phase 2 rule "wait before soft reset" is gone, and
   the test that proves it fails on the old wiring (49,392 bytes wrong in *sim*).
7. **Vivado IP kept where it fits.** DataMover, SmartConnect, BRAM
   Controllers, the descriptor RAM BMG; XPM for URAM because the Block Memory
   Generator cannot make URAM.
8. **Scripted and reproducible.** `bd_phase3.tcl` made every BD change, with
   backups; the build script now refreshes every module reference.

## 5. Bottlenecks

1. **The DataMover is the limit (main bottleneck).** It is busy 99.6 % of
   programs 9 and 12, while each engine is busy only 31 %. One command pair
   runs at a time, LOAD and STORE share it, and each command pays ~160 cycles
   of DDR latency. Effective rate: ~990 MB/s for 4 KB tiles, ~1,190 MB/s for
   32 KB transfers, against 1,600 MB/s per direction that the 128-bit port could
   carry at 100 MHz. With element-wise engines a second engine cannot help
   once data comes from DDR; its value starts with the compute-heavy matmul
   engine (phase 4). Options:
   - several commands in flight (the DataMover can queue commands; `dm_cmd`
     waits for all statuses of one command before it takes the next);
   - separate read and write movers, or a second DataMover on HP1;
   - bigger tiles (fewer commands).
2. **Clock headroom is small.** WNS +0.190 ns. The worst paths, in order:
   - `loop_gen` start-time descriptor check: `C_out` → `tile_w × C_out ×
     tile_h` multiplications → `bad_desc` → clock enable of the start
     registers, 21 logic levels and 6 DSP stages. Easy fix: check the
     descriptor one cycle after latching it.
   - engine lane math: 0.607 ns slack, 23 levels.
   - URAM → crossbar → engine: 7.6 ns, of which the URAM output (no output
     register, as the 1-cycle BRAM-controller protocol needs) is most. Limits
     this path to ~118 MHz.

   Going to 150–250 MHz (phase 4.4) needs an output register on the URAMs
   (2-cycle reads in the engines and `READ_LATENCY 2` for the controllers),
   a pipelined descriptor check and a deeper engine pipeline.
3. **In-order dispatch.** A layer waiting for its busy lane blocks every
   layer behind it, even one for the idle lane. Program order has to be
   written with this in mind.

## 6. Problems and limits found

| Problem | Effect | Status / fix |
|---|---|---|
| An aborted lane left pages READY / DIRTY | the next run hung (found in `tb_parallel`) | fixed: abort clears the page table and stops the engines |
| The first drain test passed on the old wiring too | proved nothing | fixed: new test resets in the middle of a transfer |
| AXI BRAM Controller needs `READ_WRITE_MODE` on the memory side | BD did not validate | fixed in `bd_phase3.tcl` (the BMG used to set it) |
| ADD's second-input pages are fixed (12 / 13) | two lanes cannot run ADD at the same time | open: needs a descriptor field for the in2 page |
| A producer without a consumer only stops at the watchdog | default watchdog is 168 ms | open: shorter default, or a "waiting for page" timeout |
| `dm_cmd` is reset only by `peripheral_reset` | a DataMover that never returns a status now needs a PL reset (soft reset cannot clear it) | accepted trade-off; add a drain timeout + DataMover reset later |
| 32 KB page = half the depth of its two URAMs | URAM used at 50 % efficiency | 64 KB pages would double on-chip capacity with the same 32 URAM |
| Page states persist across runs | a run that left KEEP_ON_CHIP pages READY affects the next one | by design for future residency; the abort / soft reset clears them |
| *sim* DataMover model too optimistic | program 12 sim 22 % faster than board | refine the model's per-command latency |
| `STOP_AT` counts dispatched layers | with `CONCURRENT`, "stop after N" still waits for every running layer | documented |
| Vitis IDE platform still uses the phase 2 XSA | none (software defines the addresses) | new `design_1_wrapper.xsa` exported, update when Vitis is open |

## 7. What phase 4 should take from this

- Make the DataMover faster before adding engines: more commands in flight
  and fewer, larger transfers matter more than a third engine.
- The matmul engine plugs into the same interface (start / op / arg / pages /
  len → busy / done / err / abort) and the same crossbar; weights go to the 32
  free URAMs with `xpm_memory`.
- Fix the start-time descriptor path and register the URAM outputs before
  trying a faster clock.

## 8. Phase 3.5: the fixes (tag `v0.5-phase3.5`, board-tested)

What changed, from the recommendations in §5 and §6:

| Change | Block |
|---|---|
| LOAD and STORE are independent paths: MM2S streams into a **page writer**, a **page reader** streams into S2MM; `dm_fifo` (the MM2S → S2MM loopback) is gone, so HP0 reads and writes run at the same time | `dm_cmd`, `page_mem` port A, block design |
| Several commands in flight: a queue of 4 jobs per direction, DataMover commands sent ahead | `dm_cmd` |
| `loop_gen` descriptor check in 3 pipeline stages (was one cycle of chained multipliers; 4 cycles more per layer) | `loop_gen` |
| URAM output register on port B (2-cycle reads for the engines) | `page_mem`, `router_b`, `engine` |
| ADD's second-input page in the descriptor (`in2_page`, [159:156], 0 = 12) | `loop_gen`, generator, driver |
| Generator refuses a multi-tile `KEEP_ON_CHIP` producer without a concurrent consumer on another engine | `gen_desc_rom.py` |
| Simulation DataMover model: independent MM2S / S2MM queues, read latency 100, write latency 60 cycles (calibrated to the board) | `sim/accel_sys.v` |

All 7 testbenches pass; `simple_test` **RESULT: PASS** (49 checks), `accel_demo`
**DEMO: PASS**, every output bit-exact.

**Board cycles, phase 3 → phase 3.5** (100 MHz):

| Program | Phase 3 | Phase 3.5 | Speed-up |
|---|---|---|---|
| 0: copy 4 KB | 1,125 | 999 | 1.13× |
| 2: 128 × 512 in 16 strided tiles (64 B rows) | 27,231 | 13,361 | 2.04× |
| 8: GELU 64 KB, 16 tiles | 13,290 | **5,918** (59 µs, 2.2 GB/s) | 2.25× |
| 9: REQUANT → GELU through DDR | 26,543 | 11,862 | 2.24× |
| 10: residual block 64 KB | 46,489 | 20,801 | 2.23× |
| 11: ARGMAX | 4,313 | 2,700 | 1.60× |
| 12: engine 0 → engine 1 pipelined | 13,278 | **6,188** (61 µs) | 2.15× |
| 13: two 32 KB halves | 11,018 | 10,666 | 1.03× |

- Engines are now busy most of the time: program 12 has both engines busy for
  **3,016 cycles** (was 232), each engine 67 % of the run (was 31 %).
- Program 13 barely changes: its two 32 KB LOADs still go one after the other
  on MM2S, and a single-tile layer cannot overlap its load with its compute.
  Tiled, pipelined layers (program 12) are the pattern to use.
- 64 KB GELU from one start: 133 µs → 59 µs; the CPU-driven version (16 runs)
  stays at 2,500 µs.

**Timing:** WNS +0.190 → **+0.369 ns**. The `loop_gen` start path is gone;
URAM → crossbar → engine went from 1.56 to 3.45 ns slack. The critical path is
now the engine lane math (op decode → REQUANT / ADD → result, 21 levels): the
next item for a faster clock (phase 4.4).

**Resources:** 31,079 LUT (+3.0 K: port A mux in `page_mem` 2.5 K, `router_b`
4.8 K), 15 BRAM36 (−2.5, no `dm_fifo`), 32 URAM, 121 DSP.

**What is left:**

- 4 KB tiles still pay ~110 cycles of latency each (370 cycles per tile for
  256 data cycles): a lane has only two pages per ring, so the LOAD of tile
  t+2 waits for the engine. Rings of 3–4 pages or larger tiles hide it.
- DDR traffic peaks at 2.2 GB/s of 3.2 GB/s (1.6 per direction) on one HP
  port; a second HP port (weights, phase 4) adds bandwidth.
- COPY (page → page) is not in the new path; halos (DWConv, phase 4.3) need it
  as reader → writer on chip.
- The CPU debug path shares port A with the DataMover: CPU reads of a page
  during a run may lose to the writer / reader.

## 9. Extended board testing (`simple_test` groups 14–22, tag `v0.5.1-phase3.5`)

Nine new groups in `simple_test/src/more_tests.inc`, on random data with a C
reference model of every engine op. Final run: **77 checks, all pass**;
`accel_demo` PASS.

| Group | What | Result |
|---|---|---|
| 14 | 6 layer shapes, both engines: 2 / 4 / 8 / 16 / 32 KB tiles, 512 B and 2 KB strided rows, 16-B (not 4 KB) aligned offsets; nothing written past the tensor | pass |
| 15 | REQUANT M = 1, −1, 300, −32768, 32767, 5, −3, 1000; S 0–15; zp −128 / 127 (rounding of negative values, saturation) | pass |
| 16 | ADD with the second input in pages 6 / 7 (`in2_page`); two ADDs on the two engines at once | **found a bug**, fixed, pass |
| 17 | 4 layers: pipelined pair → DDR → pipelined pair (12,377 cycles); a 3-stage pipeline E0 → E1 → E0 | pass; the 3-stage case deadlocks as expected → watchdog `0x04000004`, recovery |
| 18 | `STOP_AT` 1 / 2: later outputs untouched, `CUR_LAYER` 0 / 1 | pass |
| 19 | bases `0x3000_0FF0` → `0x4000_0010`, high DDR `0x8_0000_0100` → `0x8_0100_0000`, `0x7FE0_0000` → high DDR | pass, same speed (5,918–5,927 cycles) |
| 20 | 300 runs of programs 0, 3, 4, 5, 6, 8, 9, 10, 12, 13 with interrupts, output checksums | 0 wrong, 0 timeouts, 300 interrupts |
| 21 | tile-size sweep (below) | pass |
| 22 | 64 KB tile → `0x04000005`; bad layer 1 after a good layer 0 → `0x04000105`; STORE to / LOAD from `0x9000_0000` (unmapped) → DECERR → `0x02000002` | pass; the DataMover reports DECERR and the drain finishes, so a bad address does **not** need a PL reset |

**Bug found (group 16).** With two ADDs at once, each tile pair needs four
LOAD jobs, which fills `dm_cmd`'s LOAD queue. The queue-full check
`(ld_wp - ld_cp) != Q` was evaluated 32 bits wide (comparison with an
integer), so after the 3-bit pointers wrapped, "4 jobs" read as −4 and a fifth
job overwrote one in flight: its completion reported the wrong page and both
lanes waited forever (watchdog after 16.7 M cycles). Fix: 3-bit difference
wires. The earlier tests never had 4 LOADs outstanding at a pointer wrap.
Regression test added to `tb_parallel.v`; on the board the case now runs in
17,199 cycles, bit-exact.

**Tile size (group 21, 64 KB, cycles):**

| Tile | GELU, one engine | REQUANT → GELU, two engines pipelined |
|---|---|---|
| 4 KB | 5,920 (2.21 GB/s) | 6,191 |
| 8 KB | 5,878 (2.23 GB/s) | 6,403 |
| 16 KB | 6,644 | 7,680 |
| 32 KB | 8,598 | 10,662 |

Small tiles win: with only two pages per ring, a large tile leaves LOAD,
COMPUTE and STORE waiting for each other at the start and end of the layer.
4–8 KB tiles are the sweet spot for element-wise layers.

**Limits these tests confirm:**

- A pipeline longer than the number of engines (E0 → E1 → E0) deadlocks with
  in-order dispatch; split it with a DDR barrier (group 17's 4-layer program).
- Two concurrent ADDs barely overlap (64 cycles both busy): 4 LOADs per tile
  pair keep the MM2S path busy; LOAD-heavy layers are still DataMover-bound.
- Throughput is the same in low and high DDR and at 16-B aligned addresses.
