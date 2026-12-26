# Phase 7: 1024 MACs, less memory traffic, 166.7 MHz

Status: **built and tested on the KR260 (2026-12-26): all tests pass, bit-exact.** Checkpoint
`checkpoints/v0.18-phase7`, log `uart_7.log` there.

## Board results

| | Phase 6 | Phase 7 |
|---|---|---|
| PL clock | 142.857 MHz | 166.665 MHz |
| Cycles per 512 x 512 frame | 10,990,640 | 6,159,217 |
| Time per frame, accelerator | 76.9 ms (13.0 FPS) | 36.96 ms (27.0 FPS) |
| End to end (streaming, 32 frames, CPU input included) | 12.8 FPS | 26.6 FPS |
| Module power while running | 4.54 W | 5.21 W |
| Energy per frame (module) | 0.35 J | 0.19 J |
| mIoU, 8 images (float model 65.3 %) | 62.8 % | 62.8 % |
| LUT / DSP / URAM | 69.6 % / 768 / 32 | 75.3 % / 1028 / 64 |
| Timing (WNS) | met | met, +0.029 ns |

All 16 real tiles match the INT8 model on every pixel.

## Why not 200 MHz

The full build at 200 MHz fits but misses timing by 0.821 ns (15,130 of 395,400 endpoints). The failures are
spread over nearly every block (361 groups, SmartConnect included), and the worst paths are about 5 ns of
wiring with little or no logic, in a device with all URAMs and 82 % of the DSPs in use. More pipelining of a
few paths does not fix that; it would need a smaller design or floorplanning. At 166.7 MHz the design was
rebuilt and meets timing, with almost no margin, so any later change needs a fresh timing check.

## What changed

| Step | Change |
|---|---|
| Array | 32 x 32 = 1024 multiplications per cycle (512 DSP48E2, 8 per cascade); softmax runs inside the P x V pass |
| Pages | 16 pages of 64 KB, two 128-bit lanes each (256-bit ports for engine 1); uses all 64 URAMs |
| Weights | a layer's weight chunk (up to 128 KB, two pages) stays on chip while its tiles run |
| Attention | Q, K and V of all heads are loaded as whole blocks; heads are picked out on chip (before: 32-byte rows from DDR) |
| Convolution | a band of input rows is loaded once; the array generates the patch addresses itself (no im2col from DDR) |
| Tiling | `seg_program.py` picks tile sizes with a small schedule model instead of "largest that fits" |
| Clock | extra registers in `up`, `loopgen`, `dm_cmd`, `dw`, `mm`, page read latency 5; block design set to 166.665 MHz |

A second memory port was not added: the changes above cut the traffic instead.

## Simulated frame (512 x 512, 137 layers, bit-exact against the INT8 reference)

| | Phase 6 | Phase 7 |
|---|---|---|
| Cycles, simulator | 11,795,538 | 6,115,313 |
| Cycles, board | 10,990,640 | 6,159,217 |
| DDR read / written | 85 / 37 MB | 60.5 / 35.9 MB |

## Out-of-context synthesis at 5.0 ns (before place and route)

| Block | Slack | LUT | DSP |
|---|---|---|---|
| mm (array) | +2.45 ns | 28,652 | 578 |
| engine (with ln, up) | +0.39 ns | 17,283 | 164 |
| dw | +1.39 ns | 6,546 | 176 |
| loopgen (two in the design) | +0.68 ns | 3,620 | 30 |
| dm_cmd | +1.39 ns | 958 | 2 |
| router_b | +4.16 ns | 7,695 | 0 |
| seq | +2.37 ns | 152 | 0 |

Every block met 5 ns alone, but the routed design did not (see above): these numbers leave out the paths between
blocks and the wiring delay of a full chip.

## Checks

- Testbenches: tb_p52 on the p52 / p53 / p54 sets, tb_matmul, tb_dwconv, tb_parallel, tb_step6, tb_page_mem,
  tb_loopgen_err, tb_status, tb_seg_accel_regs, tb_seg_accel_seq, tb_frame (512): all pass.
- Netlist against RTL: `scripts/check_mm_netlist.sh` (138 words: MATMUL, CONV, ATTN) and
  `scripts/check_up_netlist.sh` (4096 words): no differences. The DWCONV unit has no netlist check.
- Bug found on the way: a MATMUL with a negative output zero point was taken for a CONV (`eng_arg2` repeated
  `eng_arg`). The frame has no such layer; tb_matmul cases b and d caught it.

## Build and board test

    scripts/phase7_board.sh build
    scripts/phase7_board.sh platform
    scripts/phase7_board.sh test
