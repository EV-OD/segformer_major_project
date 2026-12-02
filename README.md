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
| Block design (`design_1`) | built at 100 MHz, timing met (WNS +0.369 ns); 31.1 K LUT, 15 BRAM36, 32 URAM, 121 DSP |
| Control unit: register IP, layer sequencer, loop generator (multi-tile, overlapping load / compute / store, layer chaining, watchdog), page table, descriptor RAM the CPU can rewrite at run time | working on the board |
| Data movement: AXI DataMover with LOAD and STORE as independent stream paths (phase 3.5), commands in flight, 16 × 32 KB URAM page banks, 2D strided transfers, drain on error / soft reset | working on the board, up to 2.2 GB/s of DDR traffic (981 MB/s on 64 B strided rows) |
| Two engines (phase 3): one loop generator per engine, crossbar to the page banks, layers dispatched to engines and synchronised through page states, performance counters | working on the board: REQUANT → GELU on 64 KB in 61 µs pipelined across the two engines (118 µs on one engine through DDR) |
| Engine ops: TEST_COPY, RELU, GELU (Q4.4 LUT), REQUANT, two-input ADD (residual), ARGMAX (class map) | bit-exact on the board |
| Board test (`simple_test`) | `RESULT: PASS`, every check (phase 3.5 bitstream, tag `v0.5-phase3.5`) |
| Demo (`accel_demo`) | `DEMO: PASS`; 64 KB GELU from one start in 59 µs (2,500 µs CPU-driven); 64 KB residual block in 207 µs; two engines (part F) |
| Matmul, DWConv, attention, LayerNorm, SegFormer programs (phases 4–5) | planned, see the roadmap |

## Documentation

- [docs/PHASE3_RESULTS.md](docs/PHASE3_RESULTS.md): phase 3 board results,
  bottlenecks, problems and good points.
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): blocks, address map,
  register map, data mover, buffers and pages, engine, control unit,
  descriptor format, programs, board results.
- [docs/BUILD_AND_TEST.md](docs/BUILD_AND_TEST.md): simulation, low-memory
  bitstream build, Vitis platform, board setup, tests, troubleshooting.
- [docs/ROADMAP.md](docs/ROADMAP.md): phased to-do list towards a
  multi-engine accelerator (one start, one interrupt), with checkboxes.
- Per-block diagrams: [control unit](docs/svg/control_unit.svg),
  [data mover](docs/svg/data_mover.svg), [engine](docs/svg/engine.svg),
  [one run step by step](docs/svg/run_sequence.svg).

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
