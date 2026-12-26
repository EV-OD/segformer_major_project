# SegFormer accelerator on the KR260

Model-aware FPGA acceleration of SegFormer-B0 for real-time semantic
segmentation, on the AMD Xilinx K26 SOM (KR260 board, Zynq UltraScale+).

This repository holds the **outer shell** of the accelerator: the Vivado block
design that connects the Zynq PS, DDR, an AXI DataMover, paged on-chip
buffers, a self-driving control unit and a compute engine. The CPU picks a
program and the DDR addresses; the accelerator runs the program's layers from
its own descriptor ROM and raises one interrupt when it is done.

![Architecture](docs/accel_shell_arch.svg)

## Status

| Part | State |
|---|---|
| Block design (`design_1`) | built at 142.857 MHz (phase 4.4, was 100 MHz), timing met (WNS +0.234 ns); 73.5 K LUT, 30 BRAM36, 32 URAM, 706 DSP |
| Matmul engine (phase 4.1): 16 x 16 INT8 array in engine 1, weights streamed in 32 KB chunks, per-channel requant fused | bit-exact on the board, up to 31.4 GMAC/s (142.857 MHz); SegFormer stage-1 FC1 + GELU on 64 x 64 tokens in 564 us |
| Control unit: register IP, layer sequencer, loop generator (multi-tile, overlapping load / compute / store, layer chaining, watchdog), page table, descriptor RAM the CPU can rewrite at run time | working on the board |
| Data movement: AXI DataMover with LOAD and STORE as independent stream paths (phase 3.5), commands in flight, 16 × 32 KB URAM page banks, 2D strided transfers, drain on error / soft reset | working on the board, up to 2.2 GB/s of DDR traffic (981 MB/s on 64 B strided rows) |
| Two engines (phase 3): one loop generator per engine, crossbar to the page banks, layers dispatched to engines and synchronised through page states, performance counters | working on the board: REQUANT → GELU on 64 KB in 61 µs pipelined across the two engines (118 µs on one engine through DDR) |
| Engine ops: TEST_COPY, RELU, GELU (Q4.4 LUT), REQUANT, two-input ADD (residual), ARGMAX (class map) | bit-exact on the board |
| Board test (`simple_test`) | `RESULT: PASS`, 23 groups: programs 0–13, shapes, REQUANT corners, concurrent ADDs, 64-bit addresses, 300-run stress, DataMover errors, MATMUL (tag `v0.6-phase4.1`) |
| Demo (`accel_demo`) | `DEMO: PASS`; 64 KB GELU from one start in 42 µs (2,500 µs CPU-driven); 64 KB residual block in 207 µs; two engines (part F) |
| Real SegFormer-B0 layers (phases 4.2–4.3): stage-1 FC1 -> depthwise 3x3 conv with PyTorch-trained INT8 weights, ROM program 14 | board: FC1 2.13 ms + DWConv 1.55 ms, both bit-exact vs the integer reference, within 1 / 2 LSB of PyTorch |
| Depthwise 3x3 conv unit (phase 4.3) in engine 1: line buffers, halo tiles, zero padding | bit-exact on the board (6 shapes up to 64x64x256 and C = 1024), 12-87 MACs/cycle |
| Clock (phase 4.4): pipelined crossbar and engines, `pl_clk0` 100 → 142.857 MHz | every program 1.4× faster on the board, all checks pass |
| Whole-model INT8 reference (phase 5.1): SegFormer-B0 as an integer graph of accelerator ops, decoder folded (7.84 → 3.55 GMAC / frame) | Python golden model; synthetic scenes: 88 % of pixels match float (96 % where float is confident) |
| LAYERNORM and LUT ops on engine 0 (phase 5.2): streaming LayerNorm unit, 256-entry table per layer (GELU at any scale) | bit-exact on the board; real stage-1 ln1 on 128 x 128 tokens in 279 us, ln2 -> FC1 pipelined across both engines |
| Fused attention (phase 5.3): ATTN op in engine 1, QK^T / softmax / P·V of a head on chip | bit-exact on the board; real stage-1 attention (16,384 queries x 256 keys) in 13.5 ms, stage 4 (8 heads) in 1.76 ms |
| Convolutions and decoder upsample (phase 5.4): CONV = MATMUL on an im2col gather (SR convs, patch embeddings), UPSAMPLE x2/x4/x8 in engine 0 | bit-exact on the board; every op of SegFormer-B0 now has hardware |
| **The whole SegFormer-B0 from one start (phase 5.5)**: 141 layers compiled from the INT8 model (`scripts/seg_program.py`), CPU input step in C | **on the board: a 512 x 512 frame in 155.8 ms (6.4 FPS; 214 ms before phase 5.7), every layer bit-exact with the INT8 reference, class map identical** |
| **Real images (phase 5.6)**: 8 Cityscapes images as 16 tiles of 512 x 512 | **board class maps = INT8 model on every pixel; mIoU 63.2 % vs 65.3 % float (same tiles), pixel accuracy 96.4 % vs 96.5 %; pictures in docs/img/** |
| Speed (phase 5.7): double-buffered matmul weights, whole-channel upsample tiles | 214 -> 155.8 ms per frame; 500-image Cityscapes val; PL power |
| **Speed (phase 6)**: 512-MAC array, fused decoder layers, layers chained on chip, fast CPU input step ([results](docs/PHASE6_RESULTS.md)) | **on the board: 76.9 ms per frame (12.9 FPS), 12.8 FPS end to end, bit-exact**; mIoU 62.8 % (8 images) |
| **Speed (phase 7)**: 1024-MAC array, 64 KB pages, attention and convolution fed from whole blocks, 166.7 MHz ([results](docs/PHASE7_RESULTS.md)) | **on the board: 36.96 ms per frame (27.0 FPS), 26.6 FPS end to end, bit-exact**; mIoU 62.8 % (8 images); 5.21 W, 0.19 J per frame |
| **Speed (phase 8)**: second DDR read port, gap-free depthwise unit ([results](docs/PHASE8_RESULTS.md)) | **on the board: 31.68 ms per frame (31.5 FPS), 31.0 FPS end to end, bit-exact**; mIoU 62.8 % (8 images); 5.35 W, 0.17 J per frame |

## One image on every platform

![SegFormer-B0 on one Cityscapes image: PyTorch CUDA, PyTorch CPU and the KR260, with time, power and energy](docs/img/comparison_poster.png)

| | PyTorch CPU (i5-12450HX) | PyTorch CUDA (RTX 2050) | KR260 FPGA (this accelerator) |
|---|---|---|---|
| inference, 1024 x 512 image (2 halves) | 291 ms | 39 ms | 312 ms |
| image to class map | 365 ms | 106 ms | 593 ms (CPU input step 2 x 106 ms) |
| power while running | CPU package 25.0 W | GPU 11.0 W + CPU package 27.1 W | whole K26 SOM 4.35 W (+0.64 W over idle) |
| energy per image (inference) | 7.3 J | 1.47 J | 1.35 J |
| precision, mIoU on this image | fp32, 64.5 % | fp32, 64.5 % | INT8, 58.3 % |

Details and method: [docs/PHASE5_RESULTS.md](docs/PHASE5_RESULTS.md). Frame flow and time per part:
[docs/svg/segformer_frame.svg](docs/svg/segformer_frame.svg). A ready-to-run bitstream / XSA / FSBL / app set:
[checkpoints/v0.16-phase5.7](checkpoints/v0.16-phase5.7/README.md).

## Documentation

- [docs/PHASE3_RESULTS.md](docs/PHASE3_RESULTS.md), [docs/PHASE4_RESULTS.md](docs/PHASE4_RESULTS.md), [docs/PHASE5_RESULTS.md](docs/PHASE5_RESULTS.md):
  board results, bottlenecks, problems and good points per phase.
- [docs/SegFormer_Accelerator_Book.pdf](docs/SegFormer_Accelerator_Book.pdf): start here to
  understand the design: every block, every command and a whole frame, with
  diagrams and worked examples (source in [docs/book](docs/book)).
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): blocks, address map,
  register map, data mover, buffers and pages, engine, control unit,
  descriptor format, programs, board results.
- [docs/BUILD_AND_TEST.md](docs/BUILD_AND_TEST.md): simulation, low-memory
  bitstream build, Vitis platform, board setup, tests, troubleshooting.
- [docs/ROADMAP.md](docs/ROADMAP.md): phased to-do list towards a
  multi-engine accelerator (one start, one interrupt), with checkboxes.
- Per-block diagrams (generated by `scripts/gen_svg.py`):
  [control unit](docs/svg/control_unit.svg), [data mover](docs/svg/data_mover.svg),
  [engines and crossbar](docs/svg/engine.svg), [timeline of one run](docs/svg/run_sequence.svg).

## Layout

| Path | Contents |
|---|---|
| `segformer_major_project.xpr`, `segformer_major_project.srcs/sources_1/bd/design_1/` | Vivado project and block design |
| `ip_repo/seg_accel_regs_1_0/` | packaged AXI4-Lite register IP |
| `rtl/` | custom RTL (control unit, `dm_cmd`, router B, engine, GELU LUT), `rtl/mem/` ROM contents |
| `sim/` | self-checking testbenches (Icarus Verilog) |
| `scripts/` | builds (`build_lowmem.tcl`, `export_xsa.tcl`, `build.tcl`), generators (`gen_desc_rom.py`, `gen_gelu_lut.py`), BD export, Vivado Tcl server |
| `simple_test/` | Vitis app: board test |
| `accel_demo/` | Vitis app: driver (`seg_accel.{h,c}`) and demo |
| `docs/` | documentation and diagrams |

## Quick start

Simulate the whole control unit and data path:

```bash
cd sim && iverilog -g2012 -o tb tb_step6.v ../rtl/seg_accel_seq.v ../rtl/seg_accel_loopgen.v ../rtl/seg_accel_page_table.v ../rtl/seg_accel_dm_cmd.v ../rtl/seg_accel_router_b.v ../rtl/seg_accel_engine.v ../rtl/seg_accel_gelu_lut.v && vvp tb
```

Build the bitstream and XSA, then run on the board: see
[docs/BUILD_AND_TEST.md](docs/BUILD_AND_TEST.md).
