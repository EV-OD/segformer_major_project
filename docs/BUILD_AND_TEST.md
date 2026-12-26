# Build and test

How to simulate, build the bitstream, create the Vitis platform and run the
board tests for the SegFormer accelerator shell. Hardware description:
[ARCHITECTURE.md](ARCHITECTURE.md).

Tools used: Vivado / Vitis **2025.2** (`/tools/Xilinx/2025.2`), Icarus Verilog
(`iverilog`), Python 3, a **KR260** board (K26 SOM, `xck26-sfvc784-2LV-c`).

---

## 1. Simulation (no hardware needed)

All testbenches are self-checking and end with `RESULT: PASS` or
`RESULT: FAIL (n)`. Run them from `sim/`:

| Testbench | Checks |
|---|---|
| `tb_seg_accel_regs.v` | register IP: every register, W before AW, byte strobes, read-only registers, `start` pulse, sticky `done` / `error`, `CYCLES`, interrupt + W1C (20 checks) |
| `tb_seg_accel_seq.v` | layer sequencer: 1- and 2-layer programs, `STOP_AT`, empty-program error |
| `tb_status.v` | register IP + sequencer wired as in `design_1`: STATUS after error, soft reset, and a good run after a bad one |
| `tb_loopgen_err.v` | loop generator errors: watchdog, bad descriptors |
| `tb_page_mem.v` | `page_mem` (behavioural model of the URAM banks): both ports of all 16 pages, address decode of the three AXI windows, byte enables |
| `tb_step6.v` | whole CU and data path (`accel_sys.v`: sequencer, two lanes, page table, `dm_cmd`, crossbar, `page_mem`, two engines) with DataMover / DDR models: programs 0–11 byte-exact on engine 0 |
| `tb_parallel.v` | phase 3: programs 12 / 13 byte-exact and faster than program 9, overlap counters, engine-id error, producer without consumer (watchdog), lane error aborts the other lane, soft reset in the middle of a transfer (drain), two ADDs at once (`dm_cmd` queue full) |
| `tb_dwconv.v` | phase 4.3: DWCONV on engine 1 vs `mm_ref.py dw_ref` (same vectors run): edge tiles, middle tiles, C = 1024, DWCONV -> GELU over two engines, program 14's DWCONV on the real slice; IN_FROM_PAGE refused |
| `tb_p52.v` | phase 5.2: LAYERNORM and LUT on engine 0 vs `int_ops.py` (vectors: `.venv/bin/python scripts/p52_vectors.py --sim`): C = 16 / 32 / 160 / 256, constant and saturating tokens, random table, real stage-1 ln1 / GELU, ln2 → FC1 on engine 1, all cases again in reverse order; C = 272 refused, LAYERNORM on engine 1 → engine error. Add `../rtl/seg_accel_ln.v ../rtl/seg_accel_rsqrt_rom.v ../rtl/seg_accel_recip_rom.v ../rtl/seg_accel_up.v` to the RTL list. Phase 5.3: `vvp tb +dir=p53_vectors` runs the ATTN cases (`scripts/p53_vectors.py --sim`): 1-3 heads, 16-256 keys, tiles of 16-256 queries, extreme rows, real stage-4 and stage-1 attention; 272 keys / KEEP_ON_CHIP refused, ATTN on engine 0 → engine error. Phase 5.4: `vvp tb +dir=p54_vectors` (`scripts/p54_vectors.py --sim`): CONV 3x3 s2 p1 / 4x4 s4 / 8x8 s8 (K = 2048, two-page chunks), real stage-2 / stage-4 patch embeddings and stage-1 / stage-3 SR convs, UPSAMPLE x2 / x4 / x8 and a real decoder map; bad K, f = 3 and UPSAMPLE on engine 1 refused |
| `tb_frame.v` | phase 5.5: the whole program (`seg_program.py --sim 128`, 128 × 128 input, 141 layers) from one start; every layer output compared with the INT8 reference, per-layer cycles. Same RTL list as `tb_p52.v`; DDR model of 24 MB (`accel_sys` parameters); ~1 h |
| `run_all.sh` | every self-checking testbench above (and the 5.3 / 5.4 case sets), one RESULT line each; `cd sim && ./run_all.sh` after the vector generators (~1 h) |
| `tb_matmul.v` | phase 4: MATMUL on engine 1 vs `scripts/mm_ref.py` vectors (run `python3 ../scripts/mm_ref.py --vectors mm_vectors` first): 5 shapes incl. 3-4 weight chunks, FC1 -> GELU over two engines, the 64 x 64-token demo case; bad descriptor |
| `tb_trace.v` | not a check: writes an event trace (engines, MM2S / S2MM data) for the timeline diagram |

```bash
cd ~/projects/segformer_major_project/sim
```
```bash
iverilog -g2012 -o tb tb_seg_accel_regs.v ../ip_repo/seg_accel_regs_1_0/hdl/*.v && vvp tb
```
```bash
iverilog -g2012 -o tb tb_seg_accel_seq.v ../rtl/seg_accel_seq.v && vvp tb
```
```bash
iverilog -g2012 -o tb tb_status.v ../rtl/seg_accel_seq.v ../ip_repo/seg_accel_regs_1_0/hdl/*.v && vvp tb
```
```bash
iverilog -g2012 -o tb tb_loopgen_err.v ../rtl/seg_accel_loopgen.v ../rtl/seg_accel_page_table.v && vvp tb
```
```bash
iverilog -g2012 -o tb tb_page_mem.v ../rtl/seg_accel_page_mem.v && vvp tb
```
```bash
iverilog -g2012 -o tb tb_step6.v accel_sys.v ../rtl/seg_accel_seq.v ../rtl/seg_accel_loopgen.v ../rtl/seg_accel_page_table.v ../rtl/seg_accel_dm_cmd.v ../rtl/seg_accel_router_b.v ../rtl/seg_accel_page_mem.v ../rtl/seg_accel_engine.v ../rtl/seg_accel_gelu_lut.v && vvp tb
```
```bash
iverilog -g2012 -o tb tb_parallel.v accel_sys.v ../rtl/seg_accel_seq.v ../rtl/seg_accel_loopgen.v ../rtl/seg_accel_page_table.v ../rtl/seg_accel_dm_cmd.v ../rtl/seg_accel_router_b.v ../rtl/seg_accel_page_mem.v ../rtl/seg_accel_engine.v ../rtl/seg_accel_gelu_lut.v && vvp tb
```

`page_mem` uses `xpm_memory_tdpram` under `SYNTHESIS`; Icarus runs its
behavioural model (same ports, latency and write mode).

The compiled `sim/tb` is ignored by git.

## 2. Generated files

| Script | Writes | When to run |
|---|---|---|
| `scripts/gen_desc_rom.py` | `rtl/mem/desc_rom.coe` (power-on contents of the descriptor RAM) and `.mem` (simulation) | after changing the built-in programs (programs for slots 12–15 can instead be written at run time with `seg_load_program()`) |
| `scripts/mm_ref.py` | `sim/mm_vectors/*.mem` (matmul test vectors); also the reference model and weight packing (`pack_weights`) | before `tb_matmul.v` |
| `scripts/export_layer.py` | `data/fc1/blob.bin`, `meta.json` (real SegFormer-B0 FC1, INT8) and `sim/mm_vectors/f_*` | phase 4.2; needs the PyTorch venv: `python3 -m venv .venv`, `.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu`, `.venv/bin/pip install transformers safetensors`, then `HF_HOME=.venv/hf .venv/bin/python scripts/export_layer.py` (downloads the 15 MB model once) |
| `scripts/seg_int8.py` (+ `int_ops.py`) | `data/seg_int8/report.json`: whole SegFormer-B0 in INT8 vs float, quantisation variants, op list with MACs | phase 5.1; `HF_HOME=.venv/hf .venv/bin/python scripts/seg_int8.py` (~1 min, `--quick` for the chosen variant) |
| `scripts/seg_program.py` | the whole model as one program: `--board` → `data/frame/blob.bin` (512 × 512: 141 descriptors, weights, RGB test image, CPU input table, CRC32 per layer, class map), `--sim 128` → `sim/frame_vectors/`, `--list` the layer list | phase 5.5; ~2 min |
| `scripts/eval_real.py` | phase 5.6: `--prepare` → `data/real/blob.bin` (program calibrated on real images, 16 RGB tiles, expected class maps) and `ref.npz` (float / INT8 maps); `--evaluate` → mIoU table, `data/real/results.md`, pictures in `data/real/vis/`. Needs `data/cityscapes8_dl/` (Ultralytics cityscapes8.zip, 17.5 MB, unpacked into `extracted/`) | phase 5.6 |
| `scripts/read_results.tcl` | after simple_test group 30: reads the board's 16 class maps from DDR (PSU AXI access, no caches) into `data/real/board_cmaps.bin` | phase 5.6 |
| `scripts/compare_platforms.py` | one Cityscapes image on PyTorch CPU (`.venv`) and CUDA (`.venv-cuda`, torch for CUDA 12.6), time per stage and power (RAPL, nvidia-smi); `--collage` → `data/compare/collage.png` with the board's class map | needs `data/real/board_cmaps.bin`; CPU power needs a readable `/sys/class/powercap/intel-rapl:0/energy_uj` |
| `scripts/gen_svg.py` | `docs/accel_shell_arch.svg`, `docs/svg/*.svg` (timeline from `sim/traces/prog12.txt`, `prog9.txt`) | after a design change |
| `scripts/gen_gelu_lut.py` | `rtl/seg_accel_gelu_lut.v`, and `gelu_ref.h` in `simple_test/src` and `accel_demo/src` | after changing the GELU format |

`scripts/bd_phase2.tcl` made the phase 2 block design changes (register IP v2,
descriptor RAM, `wdt_limit`); it is kept as a record and is not run again.

After regenerating the ROM contents, rebuild the bitstream (or swap the ROM contents in
an existing bitstream with `updatemem`).

---

## 3. Build the bitstream

### 3.1 Why a special build on this laptop

The laptop has **11 GB of RAM**. Vivado 2025.2 needs about 4 GB per synthesis
process, and Ubuntu's `systemd-oomd` kills processes as soon as memory
**pressure** passes 50 %, long before swap is used. What happened:

| Attempt | Result |
|---|---|
| GUI Generate Bitstream, 8 jobs | `systemd-oomd` killed the whole desktop session |
| GUI, 2 jobs | desktop killed again |
| batch, 1 job, memory-limited scope | the build itself was killed |
| **batch, single process, exempt from `systemd-oomd`** | **finished in about 17 minutes**, timing met |

### 3.2 The build that works

Close the **Vivado GUI and Vitis** first (two Vivados on one project can
corrupt it, and both use memory). Then:

```bash
cd ~/projects/segformer_major_project && systemd-run --user --wait -p ManagedOOMPreference=omit -p MemoryMax=7G -p MemorySwapMax=8G --working-directory=$PWD /tools/Xilinx/2025.2/Vivado/bin/vivado -mode batch -nojournal -log build/vivado_build.log -source scripts/build_lowmem.tcl
```

- `ManagedOOMPreference=omit` stops `systemd-oomd` from killing the build. It
  works without `sudo` because the build's cgroup and the monitored
  `user@1000.service` belong to the same user. If memory gets very tight,
  `systemd-oomd` may close another app instead (it closed the Claude app once);
  the build keeps going.
- `MemoryMax=7G` + `MemorySwapMax=8G`: above 7 GB the build swaps instead of
  taking the whole machine.
- `scripts/build_lowmem.tcl` runs everything in one Vivado process with global
  synthesis (`synth_checkpoint_mode None`): synth → opt → place → phys_opt →
  route → bitstream, 2 threads.

Follow progress:

```bash
grep STEP ~/projects/segformer_major_project/build/vivado_build.log
```

Outputs in `build/` (ignored by git): `design_1_wrapper.bit`,
`design_1_routed.dcp`, `timing_summary.rpt`, `utilization.rpt`. The log prints
`TIMING: WNS = … WHS = …`; both must be ≥ 0.

The script's own XSA step fails ("Unable to get BIT file from implementation
run"): in project mode `write_hw_platform` only accepts a bitstream from an
`impl_1` run. Export the XSA from the routed checkpoint instead:

```bash
cd ~/projects/segformer_major_project && systemd-run --user --wait -p ManagedOOMPreference=omit -p MemoryMax=5G --working-directory=$PWD /tools/Xilinx/2025.2/Vivado/bin/vivado -mode batch -nojournal -log build/export_xsa.log -source scripts/export_xsa.tcl
```

→ `design_1_wrapper.xsa` in the project root (contains the bitstream,
`design_1.hwh` and `psu_init`).

On a machine with 16 GB or more, `scripts/build.tcl` (normal `launch_runs`
flow, one job) or Generate Bitstream in the GUI also work.

### 3.3 Last good build

| | |
|---|---|
| Timing at 142.857 MHz | WNS +0.199 ns, WHS +0.010 ns, all constraints met (phase 6) |
| Resources | 73,481 LUT (63 %), 30 BRAM36 (21 %), 32 URAM (50 %), 706 DSP (57 %) |
| Critical path | 128-bit engine buses (routing-dominated fan-out) |

The PL clock is set once in the block design: `vivado -mode batch -source
scripts/set_clock.tcl -tclargs 150` (gives 142.857 MHz, IOPLL / 7). The
software constants `CLK_KHZ` (`simple_test`) and `SEG_CLK_KHZ` (driver) must
match; `simple_test` group [23] measures the clock against the A53 timer.

Phase 3.5 (`scripts/bd_phase3_5.tcl`, run once): `dm_fifo` removed, the
DataMover streams connected to `dm_cmd`, page writer / reader to `page_mem`.
Phase 3 block design changes were made once by `scripts/bd_phase3.tcl`
(backs up the BD to `build/phase3_backup/` first); like `bd_phase2.tcl` it is
kept as a record and not run again. `build_lowmem.tcl` refreshes every module
reference before synthesis.

---

## 4. Working with Vivado from scripts

`scripts/vivado_tcl_server.tcl` lets tools send Tcl to a running Vivado GUI
(127.0.0.1:9955 only). In the Vivado Tcl console:

```tcl
source /home/rabin/projects/segformer_major_project/scripts/vivado_tcl_server.tcl
```

Client: `python3 scripts/vtcl.py 'get_bd_cells'`. Stop with `vts_stop`.

Things learned with the GUI:

- After editing RTL used as a **module reference**, run
  `update_module_reference` on those cells (or reopen the project): the GUI
  keeps the version it parsed when the project was opened.
- In **BRAM Controller mode** the Block Memory Generator shows its default
  width until **Validate Design** runs parameter propagation.
- After a crash, the GUI may show runs as "Running / Queued" although nothing
  runs; `reset_runs` clears them.

---

## 5. Vitis platform and apps

1. Vitis 2025.2, workspace = the project folder (`~/projects/segformer_major_project`).
2. **New Component → Platform**: name `segformer_platform`, hardware
   `design_1_wrapper.xsa`, standalone, `psu_cortexa53_0`, boot artifacts on.
   Build it. (The folder is generated and ignored by git.)
3. Apps in the repo (both on `segformer_platform`): `simple_test` and
   `accel_demo`. Select → **Build**.

After a new bitstream: right-click `segformer_platform` → **Update Hardware
Specification** → the new XSA → build the platform, then the apps.

`seg_accel_regs` is missing from `xparameters.h` (old-style template driver,
ignored by the SDT BSP). The device tree has it right (`0xa0000000`,
`interrupts = <0 89 4>`), so both apps define `0xA0000000` and IRQ **121**
(SPI 89 + 32) themselves. All program sections link into DDR
(`psu_ddr_0_memory_0`), never into the buffers.

---

## 6. Board

### 6.1 Setup

- Boot-mode switches: the board boots from **QSPI** by default (factory
  U-Boot). Vitis and `scripts/run_board.tcl` override the boot mode to JTAG for
  their reset (`BOOT_MODE_USER` `0xFF5E0200 = 0x100`), so the switches can stay.
  Without the override, U-Boot from flash starts and interferes with the app.
- USB: FTDI FT4232H "KR Carrier Card":
  `/dev/ttyUSB0` JTAG, **`/dev/ttyUSB1` PS UART (115200 8N1)**, `ttyUSB2/3` unused.
- Only **one** program may read `ttyUSB1`; a second reader gets nothing.
  Open the serial monitor **before** Run. From a terminal:

```bash
python3 -m serial.tools.miniterm /dev/ttyUSB1 115200
```

(Ctrl+] to quit.)

### 6.2 `simple_test`: board test

Run configuration `simple_test_app_hw_1` (programs the bitstream, runs the
FSBL, then the test).

| Group | Checks |
|---|---|
| [1] | `ID = 0x5E6F0001` (stops here if not) |
| [2] | registers read back; `ID` ignores writes; `CTRL` reads 0 |
| [3] | CPU writes / reads start and end of the act (256 KB), wgt and out (128 KB) windows; one word in each of the 16 URAM pages |
| [4] | PROG 0 by polling: output = input, `STATUS = done` |
| [5] | PROG 0 with interrupt 121: exactly one interrupt, `IRQ_STATUS` cleared |
| [6] | PROG 1–5 against a CPU reference (copy ×2, strided tile, RELU, GELU, REQUANT) |
| [7] | empty program 0xF: `STATUS = 0x6`, `ERR_INFO = 0x01000001`; soft reset clears; runs again |
| [8] | cycles and MB/s for PROG 0, 1, 2 |
| [9] | phase 1: PROG 6 fused on-chip chain, PROG 7 DDR chain, PROG 8 / 9 64 KB from one start; one start vs 16 runs |
| [10] | `VERSION = 0x00030000`; `WDT_LIMIT = 2000` on PROG 8 → watchdog error `ERR_INFO = 0x04000004`; soft reset at once (no drain wait since phase 3), runs again |
| [11] | phase 2: PROG 10 residual `x + GELU(REQUANT(x))` on 64 KB; PROG 11 ARGMAX over 32 classes |
| [12] | phase 2: CPU writes REQUANT(5,3,7) → RELU → GELU into the descriptor RAM (slot 0x10) and runs it; PROG 0 still intact |
| [13] | phase 3: PROG 9 vs 12 vs 13 with the performance counters; engine id 2 → `0x01000006`; engine-1 error aborts engine 0 → `0x03000103`, next run exact; soft reset while the DataMover is busy, restart at once → exact |
| [14] | (`more_tests.inc`) six layer shapes on random data, both engines: tiles of 2, 4, 8, 16 and 32 KB, strided 512 B / 2 KB rows, 16-B aligned offsets; bit-exact and nothing written past the tensor |
| [15] | REQUANT corner cases: M = 1, −1, 300, −32768, 32767, 5, −3, 1000; S 0–15; zp −128 / 127 |
| [16] | ADD with the second input in pages 6 / 7 (`in2_page`); two ADDs on the two engines at the same time |
| [17] | 4-layer program: pipelined pair → DDR → pipelined pair; a 3-stage pipeline on 2 engines deadlocks (by design) → watchdog, recovery |
| [18] | `STOP_AT` 1 on PROG 9 and 2 on PROG 10: later outputs untouched, `CUR_LAYER` |
| [19] | DDR addresses: 16-B aligned bases crossing 4 KB pages, high DDR at `0x8_0000_0000` (64-bit `FRAME` / `OUT`) |
| [20] | stress: 300 runs of 10 programs with interrupts, output checksums, exactly one interrupt per run |
| [21] | tile-size sweep 4 / 8 / 16 / 32 KB, one engine and pipelined on two |
| [23] | (`mm_tests.inc`, phase 4) MATMUL on engine 1, random data vs a C reference: 64 -> 64, 128 -> 96 (3 chunks), 256 -> 256 (4 chunks), stage-1 FC1 32 -> 128 on 1024 tokens, stage-4 FC1 256 -> 1024 (16 chunks), FC1 -> GELU pipelined; MATMUL on engine 0 -> `0x03000003` |
| [24] | (`layer_test.inc`, phases 4.2-4.3) ROM program 14 = real SegFormer-B0 stage-1 FC1 -> DWCONV on `data/fc1/blob.bin` (loaded by `run_board.tcl ... data/fc1/blob.bin 0x16000000`): both bit-exact vs the integer reference, within 1 / 2 LSB of PyTorch, times per layer; skipped without the blob |
| [25] | (`dw_tests.inc`, phase 4.3) DWCONV on engine 1 vs a C reference: 8x8x16 (edge tiles), 16x32x128, 12x12x32 (halo on all sides), 16x16x1024, 64x64x256, DWCONV -> GELU pipelined |
| [26] | (`p52_tests.inc`, phase 5.2) LAYERNORM and LUT on engine 0, cases from `data/p52/blob.bin` (`scripts/p52_vectors.py --board`, loaded at 0x18000000): random LayerNorm shapes, random table, real stage-1 ln1 and GELU on 128 × 128 tokens, ln2 → FC1 on engine 1, bit-exact; LAYERNORM on engine 1 → `0x03000003`, then case a again |
| [27] | (`p53_tests.inc`, phase 5.3) ATTN on engine 1, cases from `data/p53/blob.bin` (`scripts/p53_vectors.py --board`, loaded at 0x1A000000): random heads, extreme rows, real stage-4 attention (8 heads) and full stage-1 attention (16,384 queries), bit-exact; ATTN on engine 0 → `0x03000003`, then case a again |
| [28] | (`p54_tests.inc`, phase 5.4) CONV and UPSAMPLE, cases from `data/p54/blob.bin` (`scripts/p54_vectors.py --board`, loaded at 0x1C000000): random convolutions incl. K = 2048, real stage-2 / stage-4 patch embeddings, stage-1 / stage-3 SR convs, x2 / x4 / x8 upsamples incl. the real decoder maps (4 MB each), bit-exact |
| [29] | (`frame_test.inc`, phase 5.5) a whole 512 × 512 frame from `data/frame/blob.bin` (loaded at 0x50000000): CPU input step vs Python, the 137-layer program from one start, CRC32 of every layer output in DDR (113), class map, then per-layer cycles with STOP_AT (a layer kept on chip is timed with the next one) |
| [30] | (`real_test.inc`, phase 5.6) real Cityscapes images from `data/real/blob.bin` (loaded at 0x60000000): per 512 × 512 tile the CPU input step, one start, class map vs the INT8 model; maps saved at 0x63000000 for `read_results.tcl`; then 32 frames streaming (CPU prepares the next tile while the accelerator runs), end-to-end FPS |
| [31] | (`power_test.inc`) K26 SOM power from the INA260 on PS I2C1 (address 0x40, 5 V supply): idle, during the CPU input step, during 10 accelerator frames; energy per frame |
| [22] | errors: 64 KB tile → `0x04000005`; bad layer after a good one → `0x04000105`; STORE to / LOAD from an unmapped address → DataMover DECERR → `0x02000002`, next run correct |

The output area is filled with `0xA5` before every run, so stale data cannot
pass. Last line: `RESULT: PASS` or `RESULT: FAIL (n)`.

Phase 3.5 bitstream with the `dm_cmd` fix (`v0.5.1-phase3.5`): **`RESULT:
PASS`, 77 checks** (PROG 8: 5,918 cycles; PROG 9: 11,834; PROG 12: 6,190 with
3,015 cycles of both engines busy; PROG 13: 10,667; 300-run stress clean).
Groups [14]–[22] found one hardware bug (concurrent ADDs, `dm_cmd`, fixed).
Results of every group: [PHASE3_RESULTS.md](PHASE3_RESULTS.md) §9. Phase 3 bitstream: PROG 8 13,290, PROG 9 26,576,
PROG 12 13,278. Phase 2 bitstream: PROG 10 46,557, PROG 11 4,295. Analysis in
[PHASE3_RESULTS.md](PHASE3_RESULTS.md).

### 6.3 `accel_demo`: the CPU uses the accelerator

| Part | What it does |
|---|---|
| A | GELU on a 64 KB tensor (16 × 16 × 256, INT8 Q4.4) in 16 runs of 4 KB, interrupt-driven; the CPU computes mean / min / max of the next tile meanwhile; all bytes checked |
| B | RELU → GELU chained in DDR: the second run's `FRAME_ADDR` is the first run's `OUT_ADDR` (no CPU copy) |
| C | the same GELU by the CPU (table lookup) for comparison |
| D | phase 1: the same 64 KB GELU from **one start** (program 8), and the fused REQUANT → GELU → REQUANT chain (program 6) |
| E | phase 2: residual block `x + GELU(REQUANT(x))` on 64 KB from one start (program 10), and GELU(x / 2) on 64 KB as a program written with `seg_load_program()` (slot 16) |
| G | phase 4: SegFormer stage-1 Mix-FFN FC1 (32 -> 128) + GELU on 64 x 64 tokens, matmul on engine 1 pipelined into GELU on engine 0, vs the same on the CPU |
| F | phase 3: REQUANT → GELU on 64 KB on one engine (9), pipelined across two engines (12), as two parallel halves (13), with the performance counters; GELU(x / 2) as a two-engine run-time program (slot 17) |

Last line: `DEMO: PASS` or `DEMO: FAIL (n)`.

Board run (phase 1): A 2,502 µs (CPU drives 16 runs), C 1,428 µs (CPU alone),
**D 133 µs** (one start). Phase 2: E residual 465 µs, run-time program 265 µs,
both bit-exact. Phase 3: F 265 / 132 / 110 µs. Phase 3.5: D 59 µs, E 207 /
118 µs, F 118 / 61 / 106 µs, run-time two-engine program 61 µs, all bit-exact. The apps are built at `-O0` (Vitis debug default), so
the CPU numbers are pessimistic; the point stands that the CPU is free while the
accelerator runs and that one start removes the per-tile CPU work.

### 6.3a Phase 6 tools

| Script | What |
|---|---|
| `scripts/build_staged.sh [synth\|place\|route]` | the low-memory build in three Vivado processes with checkpoints, held to 8.5 GB of RAM (`MEM_MAX`); ~25 min; resumes at the given stage |
| `scripts/sim_verilator.sh <testbench> [+plusargs]` | any testbench with Verilator; `tb_frame` in about a minute (Icarus: ~1 h). `scripts/seg_program.py --sim 512` makes the full-size frame |
| `scripts/check_up_netlist.sh` | synthesised netlist of `seg_accel_up` vs the RTL (see PHASE6_RESULTS.md) |
| `scripts/perf_model.py <uart log>` | per-layer time against the array and DDR bounds |

### 6.4 Running without the Vitis IDE

Everything above can be done from a terminal (this is how the phase 1 board run
was done). Build the apps with their existing Vitis build files, then load and
capture:

```bash
cd ~/projects/segformer_major_project && export LD_LIBRARY_PATH=/tools/Xilinx/2025.2/Vivado/lib/lnx64.o:$LD_LIBRARY_PATH PATH=/tools/Xilinx/2025.2/Vitis/gnu/aarch64/lin/aarch64-none/bin:$PATH && ninja -C simple_test/build && ninja -C accel_demo/build
```

In one terminal, start the UART capture (stops at the result line):

```bash
python3 scripts/uart_capture.py /dev/ttyUSB1 build/uart.log "RESULT:" 1500
```

(The last argument is how long to listen, default 150 s. Loading all four data
blobs over JTAG takes ~140 s, so give it more. Always load the blobs with the
run: DDR does not reliably keep its contents across the system reset, and a
run on leftover data shows scattered wrong bytes.)

In another, load bitstream, FSBL and app over JTAG (system reset with the JTAG
boot-mode override, program the PL, run the FSBL, start the app):

```bash
/tools/Xilinx/2025.2/Vitis/bin/xsdb scripts/run_board.tcl build/design_1_wrapper.bit segformer_platform/export/segformer_platform/sw/boot/fsbl.elf simple_test/build/simple_test.elf data/fc1/blob.bin 0x16000000 data/p52/blob.bin 0x18000000 data/p53/blob.bin 0x1A000000 data/p54/blob.bin 0x1C000000 data/frame/blob.bin 0x50000000 data/real/blob.bin 0x60000000
```

The FSBL comes from the Vitis platform and its `psu_init` sets the PL clock.
After a change to the PS configuration (e.g. `pl_clk0`, phase 4.4) regenerate
the platform from the new XSA, or the PL keeps running at the old clock:

```bash
/tools/Xilinx/2025.2/Vitis/bin/vitis -s scripts/update_platform.py
```

(Vitis' Update Hardware Specification does not refresh
`segformer_platform/zynqmp_fsbl/psu_init.c`; the script copies it.)

### 6.5 Selfie demo GUI

`gui/selfie_app.py` is a local web page: take or upload a photo, and it runs on
PyTorch CPU, PyTorch CUDA and the board, then shows the class maps with time, power
and energy per platform. The board runs `simple_test.elf` in server mode:
`run_board.tcl` loads `data/demo/mailbox.bin` at 0x6400_0000, and the PC sends
images over JTAG with `scripts/demo_board.tcl`. See `gui/README.md`.

```bash
cd ~/projects/segformer_major_project && HF_HOME=.venv/hf .venv-cuda/bin/python gui/selfie_app.py
```

---

## 7. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| Desktop or an app closes during a build | `systemd-oomd` (memory pressure). Use §3.2 with Vivado GUI and Vitis closed. `journalctl -b 0 \| grep oomd` shows what was killed. |
| Build log ends with `XSA EXPORT FAILED` | expected with `build_lowmem.tcl`; run `export_xsa.tcl` (§3.2) |
| No output in the serial monitor | wrong port (use `ttyUSB1`), monitor opened after Run, or another program reading the port |
| `ID` is not `0x5E6F0001` / CPU hangs on the first register read | bitstream not loaded (check the run configuration programs the device) |
| `timeout: STATUS=… CUR_LAYER=… ERR_INFO=…` | read `ERR_INFO`: source `0x01` descriptor, `0x02` Data Mover, `0x03` engine; add an ILA on `dm_cmd` command / status streams |
| `FAIL PL clock = CLK_KHZ within 2 %` (e.g. 99937 kHz measured) | FSBL from an older platform sets the old `pl_clk0`; run `scripts/update_platform.py` |
| Output wrong but no error | cache: flush the input range before start, invalidate the output range before reading |
| Vitis builds `helloworld.c` | refresh the component; `UserConfig.cmake` lists the sources |
