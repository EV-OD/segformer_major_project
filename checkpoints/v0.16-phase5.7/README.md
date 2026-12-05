# Checkpoint v0.16-phase5.7

A known-good set to run the accelerator on a KR260 without rebuilding anything.
It was built from commit `67bbffc` (tag `v0.16-phase5.7`), plus the measurement
groups 31 in `simple_test`. Check the files with `sha256sum -c SHA256SUMS`.

| File | What |
|---|---|
| `design_1_wrapper.bit` | PL bitstream. 142.857 MHz, WNS +0.234 ns, 73.5 K LUT, 706 DSP (`timing_summary.rpt`, `utilization.rpt`) |
| `design_1_wrapper.xsa` | hardware platform for Vitis (contains the bitstream, `psu_init` with `pl_clk0` = IOPLL / 7) |
| `fsbl.elf` | FSBL built from this XSA; it sets the PL clock to 142.857 MHz, which an older FSBL would not |
| `simple_test.elf` | board test, groups 1–31, including a whole SegFormer-B0 frame (29), real images (30) and SOM power (31) |
| `accel_demo.elf` | driver demo (parts A–G) |

Run from the project root (the data blobs are made by the scripts in `docs/BUILD_AND_TEST.md`):

```bash
/tools/Xilinx/2025.2/Vitis/bin/xsdb scripts/run_board.tcl checkpoints/v0.16-phase5.7/design_1_wrapper.bit checkpoints/v0.16-phase5.7/fsbl.elf checkpoints/v0.16-phase5.7/simple_test.elf data/frame/blob.bin 0x50000000 data/real/blob.bin 0x60000000
```

Measured with this set: a 512 × 512 frame in 155.8 ms (6.4 FPS), bit-exact with the
INT8 reference. K26 SOM power (5 V supply): 3.70 W idle, 4.35 W while running.
