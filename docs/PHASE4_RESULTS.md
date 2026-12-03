# Phase 4 results

Board: KR260 (K26, `xck26-sfvc784-2LV-c`), 100 MHz in 4.1–4.3, 142.857 MHz
from 4.4. Numbers from the board unless marked *sim*.

## 4.1 Matmul engine (tag `v0.6-phase4.1`)

**What was built**

| Block | Role |
|---|---|
| `seg_accel_mm` (new) | 16 x 16 INT8 weight-stationary array: 16 weight rows in registers, one token word (16 input channels) per cycle -> 256 MACs / cycle; INT32 accumulator per token in BRAM; per-channel bias (INT32) + multiplier (INT16), layer shift and zero point fused at the output. 256 multipliers in DSP48E2 (`seg_accel_mul8`, `use_dsp`) |
| `seg_accel_engine_mm` (new, cell `engine_1`) | vector unit + matmul unit behind the same engine interface; op `0x20` -> matmul, other ops -> vector unit. Programs 12 / 13 still run |
| `loop_gen` | MATMUL layers: outer loop over weight chunks (one 32 KB page each, pages `in2` / `in2+1` ping-pong), token tiles of full rows (T <= 256), strided STORE of each chunk's channels |
| `scripts/mm_ref.py` | reference model, blocked weight packing, test vectors |

Weights in DDR at `WEIGHT_BASE + w_off`: per 16-output-channel block, 6
parameter words (bias, M) then the weights by (input block, output channel);
`C_out * (C_in + 6)` bytes per layer.

**Tests**

- *sim* `tb_matmul.v`: 5 shapes bit-exact vs the Python reference, including
  a pipelined FC1 -> GELU over the two engines and the 64 x 64-token demo case;
  all earlier testbenches pass with the new `engine_1`.
- Board `simple_test` [23]: 6 random cases bit-exact vs a C reference, the
  wrong-engine error (`0x03000003`) and recovery; groups 1-22 unchanged:
  **RESULT: PASS**. `accel_demo` part G: **DEMO: PASS**.

| Case (board) | Cycles | MACs / cycle | GMAC/s |
|---|---|---|---|
| 128 tokens, 64 -> 64 | 4,110 | 127 | 12.7 |
| 256 tokens, 128 -> 96, 4 tiles x 3 chunks | 20,052 | 156 | 15.6 |
| 128 tokens, 256 -> 256, 4 chunks | 51,918 | 161 | 16.1 |
| 1024 tokens, 32 -> 128 (stage-1 FC1) | 21,759 | 192 | 19.2 |
| 256 tokens, 256 -> 1024 (stage-4 FC1), 16 chunks | 331,515 | **202** | **20.2** |
| FC1 32 -> 128 -> GELU, two engines | 8,005 | 130 | 13.0 |
| demo G: 4096 tokens, 32 -> 128 + GELU | 79,600 (796 us) | 211 | 21.1 |

Peak 256 MACs / cycle = 25.6 GMAC/s. Demo G on the CPU (A53, `-O0` debug
build): 550 ms; the accelerator output matches byte for byte.

**Build:** WNS +0.757 ns (critical path still the vector unit's REQUANT / ADD),
39.7 K LUT (34 %), 29.8 K FF, 22.5 BRAM36, 32 URAM, 418 DSP (33 %).

**Limits and next steps**

- Between input-channel passes the array waits for its next 16 weight words and
  for the pipeline to drain (no double buffering): 50-82 % of peak; small
  token tiles (T = 64-128) lose most.
- One multiplier per DSP; 2 INT8 MACs per DSP48E2 (phase 4.4) would halve the
  DSPs or double the array.
- Narrow chunks mean one small STORE per token per chunk (520 DataMover
  commands for 256 -> 256).
- Found while testing: `ugrep` (this machine's `grep`) skips files with NUL
  bytes, and the UART log starts with two NULs from the board reset; the
  capture script now drops them.

## 4.2 A real SegFormer-B0 layer from PyTorch (tag `v0.7-phase4.2`)

`scripts/export_layer.py` (PyTorch 2.15 CPU + transformers in `.venv`) loads
`nvidia/segformer-b0-finetuned-cityscapes-512-1024` (3.72 M parameters), runs
it on a 512 x 512 test image and captures stage 1, block 0, Mix-FFN **FC1**
(Linear 32 -> 128) on 128 x 128 = 16,384 tokens (67.1 M MACs).

Quantisation (static, calibrated on that image): activations INT8 per tensor
(s_x = 0.2263), weights INT8 per output channel, bias INT32, output scale
s_y = 0.2242, requant M[n] / 2^23 with M = 7,235 .. 29,028.

| Check | Result |
|---|---|
| INT8 layer (Python) vs PyTorch float, dequantised | cosine 0.99958, SNR 30.7 dB |
| Board, ROM program 14 | **300,699 cycles = 3.0 ms, 223 MACs / cycle (22.3 GMAC/s, 87 % of peak)** |
| Board vs the integer reference | 0 of 2,097,152 bytes differ (bit-exact) |
| Board vs PyTorch's output, quantised | 87.3 % equal, 12.7 % off by 1 LSB, 0 off by more |
| *sim*, program 14 on the first 8 token rows | bit-exact, 21,660 cycles |

The 1 LSB differences are the INT8 quantisation of input and weights (the
same in Python), not the hardware: the hardware matches its integer model
exactly.

**Estimate for the whole SegFormer-B0 at 512 x 512** (MACs counted from the
model): 7.84 GMAC = decoder 1 x 1 convs 4.38 (56 %), encoder linears 1.63
(21 %), attention QK^T / AV 1.04 (13 %), patch embeddings 0.34, decoder
linears 0.26, SR conv + depthwise 0.19. About 98 % is matmul.

| Engine | Frame time (estimate) | FPS |
|---|---|---|
| today: 16 x 16, 100 MHz, 15-22 GMAC/s measured | ~0.5-0.7 s with the vector ops and data movement | ~1.5-2 |
| + double-buffered weights | ~0.35-0.45 s | ~2.5 |
| + 32 x 32 array, 2 MACs / DSP | ~0.1 s | ~10 |
| + 200-250 MHz (phase 4.4) | ~35-50 ms | ~20-30 |

## 4.3 Depthwise 3 x 3 conv (tag `v0.8-phase4.3`)

**Built:** `seg_accel_dw` in engine 1 (op 0x15): 144 INT8 multipliers (9 taps
x 16 channels, DSP48E2), two line buffers and a sliding 3 x 3 window (each input
word read once), per-channel bias + INT16 multiplier requant. `loop_gen` loads
each tile with a one-pixel halo, clipped at the image edge; `dm_cmd`'s page
writer now honours a page row pitch for that; the engine masks frame pixels
outside the image (zero padding). Weights: 15 * C bytes, one page.

**Tests:** *sim* `tb_dwconv.v` bit-exact vs `mm_ref.dw_ref` (edge tiles, middle
tiles, C = 1024, DWCONV -> GELU pipelined, the real slice). Board:
`simple_test` 98 checks, groups 1-25, **RESULT: PASS**; `accel_demo` PASS.

| Case (board, random data) | Cycles | MACs / cycle |
|---|---|---|
| 8 x 8 x 16, tiles 4 x 4 | 588 | 15 |
| 16 x 32 x 128, tiles 8 x 16 | 9,334 | 63 |
| 12 x 12 x 32, tiles 4 x 3 | 1,822 | 22 |
| 16 x 16 x 1024, tiles 2 x 2 | 182,812 | 12 |
| 64 x 64 x 256, tiles 8 x 8 | 134,482 | 70 |
| 16 x 32 x 128 -> GELU on engine 0 | 10,374 | 56 (engines overlap 3,087 cycles) |

**Real layer (program 14 = SegFormer-B0 stage-1 FC1 -> DWCONV, 128 x 128 x 128):**

| | FC1 | DWCONV |
|---|---|---|
| Time | 300,700 cycles, 3.0 ms (22.3 GMAC/s) | 216,782 cycles, 2.17 ms (87 MACs / cycle) |
| vs integer reference | 0 of 2,097,152 bytes differ | 0 of 2,097,152 bytes differ |
| vs PyTorch (quantised) | 87.3 % equal, rest +-1 | 85.0 % equal, 15.0 % +-1, 59 bytes +-2 |
| vs float (dequantised) | cosine 0.99958 | cosine 0.99920, SNR 28.0 dB |

The DWCONV input is the board's own FC1 output, so its +-2 cases are FC1's
quantisation error carried into the next layer.

**Build:** WNS +0.284 ns, 47.4 K LUT (40 %), 24.5 BRAM36, 32 URAM, 600 DSP (48 %).

**Limits:** 12-87 of 144 MACs / cycle: 15 parameter words and a pipeline
drain per 16-channel block and tile; C = 1024 allows only 2 x 2 tiles (frame
<= 32 KB). Next: overlap parameter loads with the stream, channel tiling for
wide layers. All DWCONV layers of SegFormer-B0 at this speed: ~15-20 ms of a
frame, the next optimisation target after the clock.

## 4.4 Clock and timing (tag `v0.9-phase4.4`)

**Changed:** `pl_clk0` 100 → 142.857 MHz (`scripts/set_clock.tcl 150`;
IOPLL 1 GHz / 7, the nearest step to 150). At 143 MHz the old RTL missed by
0.846 ns; the fixes, from an out-of-context fmax map of every block:

| Block | Change |
|---|---|
| `router_b` | engine requests and read data registered; page reads now take 4 cycles (was 2) |
| `engine` (vector) | new stage: multiply + round registered before shift / zero point / saturate; GELU, ARGMAX max tree registered |
| `seg_accel_mm`, `seg_accel_dw` | read chains for latency 4 (`RD_LAT`); DWCONV zeroes padding pixels as they enter the line buffers instead of masking per tap |
| `dm_cmd` | abort / soft-reset drain from a register |
| platform | FSBL regenerated from the new XSA (`scripts/update_platform.py`); the old FSBL kept the PL at 100 MHz |

**Build:** WNS +0.125 ns, WHS +0.010 ns; 46.9 K LUT, 35.0 K FF, 24.5 BRAM36,
32 URAM, 600 DSP. Remaining paths: routing of the 128-bit engine buses
(engines 145–154 MHz out of context, the rest of the design >= 165 MHz).

**Tests:** *sim* all 9 testbenches pass. Board: `simple_test` 99 checks,
**RESULT: PASS**, including a new one: the PL clock measured against the A53
timer, 142,768 kHz. `accel_demo` **DEMO: PASS**.

| Case (board) | 100 MHz | 142.857 MHz | Speed-up |
|---|---|---|---|
| 64 KB GELU, one start (demo D) | 59 us | 42 us | 1.40 |
| REQUANT -> GELU 64 KB, two engines pipelined (program 12) | 61 us | 43 us | 1.42 |
| stage-4 FC1 256 -> 1024, 256 tokens | 331,515 cyc, 3.32 ms (20.2 GMAC/s) | 339,687 cyc, 2.38 ms (28.2 GMAC/s) | 1.39 |
| DWCONV 64 x 64 x 256 | 134,482 cyc, 1.34 ms | 138,587 cyc, 0.97 ms | 1.39 |
| demo G: FC1 + GELU, 64 x 64 tokens | 796 us | 564 us | 1.41 |
| **program 14: real FC1** (128 x 128 x 32 -> 128) | 300,700 cyc, 3.01 ms (22.3 GMAC/s) | 304,805 cyc, 2.13 ms (31.4 GMAC/s) | **1.41** |
| **program 14: real DWCONV** | 216,782 cyc, 2.17 ms | 220,887 cyc, 1.55 ms | **1.40** |

Cycle counts grew 1–3 % (deeper pipeline, longer drain per tile); the time
fell by 1.39–1.42x. Program 14 is still bit-exact against the integer model.
Peak matmul is now 36.6 GMAC/s; DDR traffic up to 3.2 GB/s (prog 8, 4 KB tiles).

**Full-model estimate** (same method as 4.2): ~0.35–0.5 s per 512 x 512 frame,
~2–3 FPS. The large steps left are architectural (32 x 32 array with 2 MACs /
DSP, double-buffered weights, faster DWCONV), not the clock.

**Not done:** 167–250 MHz. The failing paths are routing of the 128-bit buses
between the page crossbar and the engines; next options are a Pblock per
engine, or a second, faster clock domain for the engines with clock-crossing
at the crossbar.
