# Phase 8: 30 FPS

Status: **built and tested on the KR260 (2026-12-26): 31.5 FPS, all tests pass, bit-exact.** Checkpoint
`checkpoints/v0.19-phase8`, log `uart_8.log` there.

## Board results

| | Phase 7 | Phase 8 |
|---|---|---|
| PL clock | 166.665 MHz | 166.665 MHz |
| Cycles per 512 x 512 frame | 6,159,217 | 5,279,851 |
| Time per frame, accelerator | 36.96 ms (27.0 FPS) | 31.68 ms (31.5 FPS) |
| End to end (streaming, 32 frames, CPU input included) | 26.6 FPS | 31.0 FPS |
| Module power while running / idle | 5.21 / 4.00 W | 5.35 / 3.97 W |
| Energy per frame (module) | 192 mJ | 169 mJ |
| mIoU, 8 images (float model 65.3 %) | 62.8 % | 62.8 % |
| LUT / DSP / URAM | 75.3 % / 1028 / 64 | 72.7 % / 1031 / 64 |
| Timing (WNS) | +0.029 ns | +0.090 ns |

143 checks, no failure; all 16 real tiles match the INT8 model on every pixel.

## What changed

| Step | Change | Simulated cycles |
|---|---|---|
| Phase 7 | | 6,115,313 |
| 8.1 | Every LOAD is split over two DataMovers (`seg_accel_dm_load`), each with its own DDR port: up to 32 bytes per cycle. Page memory takes both writers at once, one 128-bit lane each | 5,458,395 |
| 8.1 | `seg_program.py` picks the tile sizes for the faster reads | 5,415,325 |
| 8.2 | The depthwise unit reads the parameters of the next 16 channels while it works on the current ones; no pause between channel blocks | 5,259,069 |
| 8.3 | Software: the CPU starts the next frame before it copies the last class map | (end to end only) |

**Block design.** The large SmartConnect is gone. LOAD a, LOAD b and STORE go straight to HP0, HP1 and HP3; the CPU
reaches the pages over `smartconnect_ctrl`. That saves more LUTs than the second path costs and gave a little timing
margin back. Without the SmartConnect nothing would answer an address outside the DDR, so `dm_cmd` checks the start
address of every job and reports the same error code as before.

## Where the time goes now (simulated, thousand cycles)

`scripts/sim_breakdown.py` compares each layer with its slowest part (array, vector engine, DDR read, DDR write):
5,259 in all, 4,905 of them the limit itself, 353 lost to start-up and tile changes. Largest groups:

| Layers | Cycles | Held back by |
|---|---|---|
| Attention | 1,099 | array |
| Depthwise + GELU | 768 | depthwise unit (16 channels per cycle), then DDR writes |
| FC1 | 766 | array and DDR writes |
| FC2 + residual | 541 | array |

DDR reads no longer limit much. Going faster now needs a higher clock (200 MHz failed in phase 7 on wiring) or more
arithmetic, and 82.6 % of the DSPs are in use.

## Checks

- All testbenches pass, `scripts/run_sims.sh` (13 runs in parallel, about 2 minutes), the 137-layer frame included.
  New cases: two writers on one page (tb_page_mem), smallest depthwise tile (tb_dwconv case t), and a check in
  `accel_sys.v` that the writers never use one lane of a page in the same cycle.
- Block design: `scripts/bd_phase8.tcl` checks every pin of the custom blocks (0 open, 0 width differences).
- The depthwise unit still has no netlist check; the board test covers it.

## Build and board test

    scripts/phase8_board.sh build
    scripts/phase8_board.sh platform
    scripts/phase8_board.sh test
