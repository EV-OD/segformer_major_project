# Phase 6 results: speed

512 × 512 SegFormer-B0 on the KR260 at 142.857 MHz, one 128-bit DDR port.

| | Phase 5.7 | Phase 6 |
|---|---|---|
| Accelerator, one frame | 155.8 ms (6.4 FPS) | **76.9 ms (12.9 FPS)** |
| CPU input step | 106 ms | **6.3 ms** |
| End to end, streaming (32 frames) | not measured | **77.9 ms per frame (12.8 FPS)** |
| mIoU, 8 Cityscapes images (INT8 = board) | 63.2 % | 62.8 % |
| K26 SOM power while running / idle | 4.35 / 3.70 W | 4.54 / 3.81 W |
| SOM energy per accelerator frame | 0.68 J | 0.35 J |
| LUT / DSP / BRAM36 / URAM | 73.5 K / 706 / 30 / 32 | 81.6 K / 768 / 37 / 32 |
| WNS | +0.234 ns | +0.199 ns |

`simple_test`: 143 checks, **RESULT: PASS**. All 113 layer outputs that reach DDR are bit-exact
(the other 24 of the 137 layers stay on chip), and the class maps of all 16 real tiles equal the
INT8 model on every pixel. mIoU is on 8 images only, 4 of which were also used for calibration;
on the 4 others it is 60.5 % (60.9 % with the old decoder, 65.8 % in float).

## What changed

| | Change | Why |
|---|---|---|
| 6.1 | Matmul array 16 × 16 → 16 × 32 = 512 MACs, two products per DSP48E2 (`seg_accel_mm.v`) | 3.6 GMAC per frame need 100 ms on 256 MACs even at 100 % use |
| 6.2 | UPADD: × 2 upsample + add + ReLU in one layer (`seg_accel_up.v`, op 0x19); decoder as a pyramid | the decoder moved 4 MB maps through DDR ten times (~22 ms); now 3 layers, 3.3 ms |
| 6.3 | The compiler chains 24 pairs of layers through on-chip pages, one layer on each engine (`Program.find_pairs`) | engine 0 works beside engine 1, and those tensors skip DDR: 134 + 80 MB → 85 + 37 MB per frame |
| 6.4 | CPU input step: each image row quantised once, tokens copied as 21-byte runs; two input buffers in the streaming test | the CPU step was as long as the accelerator's frame |

The pyramid decoder (`p2 = up2(f3) + f2, p1 = up2(p2) + f1, p0 = ReLU(up2(p1) + f0)`) is not the
same function as PyTorch's (× 8, × 4, × 2 straight to 128 × 128). It costs 0.4 points of INT8 mIoU
(0.2 in float). `Int8Model(var={"dec": "sum"})` still runs the original.

## A synthesis fault found on the board

The first phase 6 bitstream passed timing, and every simulation was bit-exact, but the three UPADD
layers (and the two after them) were wrong on the board. The RTL summed `mu + {mv, 4'd0} + round`.
Vivado 2025.2 packed the two products into a PCOUT → PCIN cascade and dropped the × 16: the netlist
has both multiplier inputs unshifted. Computing the reference without the × 16 gave the board's
bytes in every case checked. Now the shift is in the multiplier's operand, and
`scripts/check_up_netlist.sh` simulates the synthesised netlist against the RTL (~1 min):
2,293 of 4,096 words differ with the old code, none with the new.

**Lesson:** run a netlist simulation for new arithmetic that Vivado may pack into DSP cascades,
before a full build.

## Where the 76.9 ms go

Times of a chained pair count for its second layer, so matmul and DWCONV time also appears
under ADD, LUT, LAYERNORM and UPADD (`python3 scripts/perf_model.py build/uart_6.log`).

| Type | ms | | Type | ms |
|---|---|---|---|---|
| MATMUL | 23.0 | | ADD (with chained matmuls) | 7.4 |
| ATTN | 19.9 | | LAYERNORM (with patch embeddings) | 5.4 |
| LUT = GELU (with chained DWCONV) | 10.4 | | UPADD | 3.3 |
| CONV | 7.4 | | ARGMAX | 0.2 |

Engine 1 is busy 68.1 of the 76.9 ms, and the array's own lower bound is 51.8 ms. The design is
limited by the array again, so more FPS needs more MACs per second:

1. **1024 MACs (32 × 32):** needs two page words per cycle (256-bit pages) for tokens and weights.
   DSPs fit (480 free).
2. **Higher clock:** ~200 MHz needs more pipeline stages; WNS is only +0.2 ns at 143 MHz.
3. **Memory:** weights in the 32 unused URAMs, or a second HP port. s3.pe / s2.pe re-read their
   tokens once per weight chunk (3 MB each) and are half DDR time.
4. **Attention:** softmax overlapped with the next tile's scores (ATTN runs at 71 % of the array).
5. **DWCONV → GELU:** 53 % of its bound; wider tiles or a 32-lane depthwise unit.

1 and 2 together with 3 are estimated at 30–40 FPS. That is an estimate, not a measurement.
