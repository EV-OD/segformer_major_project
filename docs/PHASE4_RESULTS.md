# Phase 4 results

Board: KR260 (K26, `xck26-sfvc784-2LV-c`), 100 MHz. Numbers from the board
unless marked *sim*.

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
