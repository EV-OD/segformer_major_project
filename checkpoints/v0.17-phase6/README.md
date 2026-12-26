# Checkpoint v0.17-phase6

A known-good set to run the accelerator on a KR260 without rebuilding anything.
Check the files with `sha256sum -c SHA256SUMS`.

| File | What |
|---|---|
| `design_1_wrapper.bit` | PL bitstream. 142.857 MHz, WNS +0.199 ns, 81.6 K LUT, 768 DSP (`timing_summary.rpt`, `utilization.rpt`) |
| `design_1_wrapper.xsa` | hardware platform for Vitis |
| `fsbl.elf` | FSBL with the 142.857 MHz PL clock (the PS setup is that of phase 5.7) |
| `simple_test.elf` | board test, groups 1–31 |

Run from the project root. The data blobs must be made by the phase 6 scripts (`docs/BUILD_AND_TEST.md`):
the phase 5.7 bitstream cannot run a phase 6 program.

```bash
/tools/Xilinx/2025.2/Vitis/bin/xsdb scripts/run_board.tcl checkpoints/v0.17-phase6/design_1_wrapper.bit checkpoints/v0.17-phase6/fsbl.elf checkpoints/v0.17-phase6/simple_test.elf data/frame/blob.bin 0x50000000 data/real/blob.bin 0x60000000
```

Measured with this set: a 512 × 512 frame in 76.9 ms (12.9 FPS), 12.8 FPS end to end, bit-exact
with the INT8 reference. K26 SOM power: 3.81 W idle, 4.54 W while running.
