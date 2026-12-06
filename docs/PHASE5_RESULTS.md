# Phase 5 results

SegFormer-B0 (`nvidia/segformer-b0-finetuned-cityscapes-512-1024`) end to end,
512 x 512 input. Sub-phases in [ROADMAP.md](ROADMAP.md).

## 5.1 Whole-model INT8 reference (tag `v0.10-phase5.1`)

No hardware change. `scripts/seg_int8.py` runs the whole network with only
the integer ops the accelerator has or will get. `scripts/int_ops.py` holds
the bit-level models of the new ops, and `scripts/mm_ref.py` holds MATMUL and
DWCONV. It is the golden model for the phase 5 RTL and is where the
quantisation was designed.

```bash
HF_HOME=.venv/hf .venv/bin/python scripts/seg_int8.py           # all variants, ~1 min
HF_HOME=.venv/hf .venv/bin/python scripts/seg_int8.py --quick   # the chosen variant only
```

### Checks

| Check | Result |
|---|---|
| Own float forward pass vs transformers' logits | max diff 2.7e-5 |
| Folded decoder vs the HF decoder (float) | max diff 3e-14 (exact) |
| `upsample_ref` x2 / x4 / x8 vs `F.interpolate` (rounded) | identical |
| `layernorm_ref` vs `F.layer_norm` (C = 32, 64, 160, 256) | 99 % exact, max 1 LSB |

### Model-aware changes to the graph

- **Folded decoder.** In SegFormer the decoder runs `linear_proj[s]` → upsample → concat → `linear_fuse` (1×1 conv, 1024 → 256) → BatchNorm. All of these are linear up to the ReLU, and upsampling commutes with any per-pixel linear map. So each stage gets one folded linear (C_s → 256) at its own resolution, followed by upsample and a sum. This removes the 1024 → 256 conv at 128 × 128.
  - Result: **7.84 → 3.55 GMAC per frame (−55 %)**, with exactly the same float output.
- **Fixed attention size.** At 512 × 512 every attention layer has 256 keys (spatial reduction 8 / 4 / 2 / 1). A full score row fits on chip, so softmax needs no online normalisation.

### The integer graph (229 ops per frame)

| Op | Count | GMAC | Share | Hardware today |
|---|---|---|---|---|
| MATMUL (weights) | 49 | 1.709 | 48 % | ✅ |
| MATMUL, activation × activation (QK^T, P·V) | 64 | 1.040 | 29 % | ⬜ 5.3 |
| MATMUL on im2col patches (patch embeddings) | 4 | 0.348 | 10 % | ⬜ 5.4 (gather) |
| MATMUL, folded decoder | 4 | 0.260 | 7 % | ✅ |
| MATMUL on SR patches (kernel = stride) | 6 | 0.120 | 3 % | ⬜ 5.4 (gather, K up to 2048) |
| DWCONV 3 × 3 | 8 | 0.073 | 2 % | ✅ |
| LAYERNORM | 30 | – | – | ⬜ 5.2 |
| SOFTMAX (one score row per query) | 32 | – | – | ⬜ 5.3 |
| ADD (residuals, decoder sum) | 19 | – | – | ✅ (8-bit Ma / Mb are enough) |
| LUT (GELU at any scale) | 8 | – | – | ⬜ 5.2 (table per layer) |
| UPSAMPLE x2 / x4 / x8 | 3 | – | – | ⬜ 5.4 |
| RELU, ARGMAX | 2 | – | – | ✅ |

### Quantisation experiments

Setup: 6 calibration images and 3 test images, all synthetic street-like scenes (there is no Cityscapes data on this machine). Metric: the INT8 class map compared with the float model's class map at 128 × 128.

Many pixels of these synthetic scenes are near-ties even for the float model: 20 % have a top-1 margin under 0.5. So the table also reports agreement on pixels where float is confident (margin > 1). Differences under ~3 points are noise: the 8-bit and 16-bit ADD runs should be almost equal and differ by 2.4.

| Scales | Softmax | ADD mult. | GELU zero point | LN out per channel | Agreement | Confident pixels | Logits cosine |
|---|---|---|---|---|---|---|---|
| max | A | 8 bit | – | – | 80.2 % | 88.6 % | 0.9868 |
| max | B | 8 bit | – | – | 85.3 % | 94.2 % | 0.9943 |
| max | B | 16 bit | – | – | 82.9 % | 91.9 % | 0.9936 |
| **max** | **B** | **8 bit** | **yes** | – | **88.5 %** | **96.4 %** | 0.9937 |
| 99.99 % percentile | B | 8 bit | yes | – | 76.5 % | 84.8 % | 0.9828 |
| max | B | 8 bit | yes | yes | 85.6 % | 94.2 % | 0.9943 |
| max | A | 8 bit | yes | yes | 84.5 % | 93.0 % | 0.9909 |

### Decisions

**Scales: the max of |x| per tensor.** Clipping at a percentile is much worse. SegFormer's outlier activations (up to 4.6× the 99.99th percentile in stage 4) carry information.

**Weights:** INT8 per output channel, as in phase 4.

**Softmax: scheme B.**
- `e = exp_table[max − score]` (INT8, 0..127; the table is per layer).
- The row sum (≤ 32,512) gives one reciprocal per row (24 bit).
- `e` is multiplied by V unnormalised, and the reciprocal is applied per row in P·V's output stage.
- Scheme A (normalise P to INT8 first) loses the small probabilities: 5 points worse.

**GELU: a 256-entry table per layer** (any input / output scale).
- The output gets a zero point (range −0.17 … max), so all 256 codes are used.
- The zero point is folded into FC2's bias as `bias −= zp · Σw`, at no hardware cost.

**LayerNorm, per token:**
1. Sum and sum of squares give `d = C·x − Σx` and `v = C·Σx² − (Σx)² = C²·var`.
2. A 1024-entry rsqrt table normalises `v` to [256, 1024) by an even shift and gives `x̂ = d·T >> (19 + k − 11)` in Q.11.
3. The output stage is the matmul's: `((x̂ + bias[c]) · M[c] + rnd) >> S`, with γ, β and the output scale folded into `bias` and `M`.

**ADD:** the existing 8-bit `Ma` / `Mb` are enough (16 bit gains nothing).

**Per-channel LayerNorm output scales** (folded into the next matmul's weights): no measurable gain, so not used.

### Where the error is

Per-tensor cosine against float falls gradually through the network:
- stage 1: ≥ 0.99;
- stage 3: ~0.98;
- stage 4 output: ~0.90–0.91, the weakest point. Stage 4 has 256 tokens and 256 channels, its residual stream has outliers up to 4.6× the 99.99th percentile, and GELU's input there is heavy-tailed.

The decoder recovers to a logits cosine of 0.994. If real images show a mIoU loss that matters, the next step is a 16-bit residual stream in stage 4. It has only 256 tokens per frame, so the cost would be small.

### Hardware this model needs (sub-phases 5.2–5.4)

1. **LUT op:** 256 INT8 entries loaded per layer (GELU at any scale with zero point; also usable for other activations).
2. **LAYERNORM op:** two passes over a token (C/16 = 2–16 words), sum / sum of squares, the rsqrt table (1024 × 16 bit), then the matmul output stage (per-channel bias INT32, M INT16).
3. **SOFTMAX op:** per row of 256 INT8 scores: max, exp table, sum, one divide; writes `e` (INT8) and the per-row reciprocal.
4. **MATMUL with activation weights:**
   - weights read token-major from a page, with no per-block parameter words; uniform requant from the descriptor;
   - per-head channel slices (32 channels = 2 words per token);
   - P·V needs V transposed, and its output requant takes a per-row multiplier.
5. **im2col gathers in `loop_gen`:**
   - the patch embeddings: 7 × 7 / 4 on 3 channels (K = 147, padded to 160), then 3 × 3 / 2;
   - SR conv: kernel = stride, K = sr²·C up to 2048, which needs K split across weight chunks (16 × 2054 B does not fit a 32 KB page).
6. **UPSAMPLE op:** bilinear x2 / x4 / x8, align_corners = False. Exact in integers: weights are multiples of 1/(2f) per axis, and the result is `(Σ w·x + 2f²) >> log2(4f²)`.

### Speed estimate with the folded graph

3.55 GMAC per frame:
- At the measured 22–31 GMAC/s, the matmuls take ~115–160 ms.
- With the vector ops and data movement on top, a frame takes ~0.15–0.25 s, about **4–6 FPS** on today's 16 × 16 array at 142.857 MHz (was ~2–3 FPS before folding).

### Open

The accuracy numbers come from synthetic scenes. The real verdict needs Cityscapes images (val set, with labels for mIoU), which require a Cityscapes account to download.

## 5.2 LAYERNORM and LUT on engine 0 (tag `v0.11-phase5.2`)

**What was built**

| Block | Role |
|---|---|
| `seg_accel_ln` (new, engine 0) | LayerNorm streaming at ~1 word per cycle, in three parts. **Reduction:** each word is read once; Σx and Σx² are taken per token and the word is kept in a 64-word ring. **Statistics:** `v`, normalisation and a 1024-entry rsqrt ROM, pipelined per token. **Output:** `d·T`, x̂, `(x̂ + bias)·M >>> S`, zero point. ARCHITECTURE.md §5.9 |
| `seg_accel_rsqrt_rom` (generated, `scripts/gen_rsqrt_rom.py`) | `T[m] = round(2^19/√m)`, m ∈ [256, 1024) |
| `seg_accel_engine` | LUT op 0x17: 16 lane copies of a 256-entry table (LUTRAM), loaded on a layer's first tile (~350 cycles). `HAS_PARAM_OPS` = 1 on engine 0 and 0 inside `engine_1`, so only engine 0 pays for both ops |
| `loop_gen` | types 0x16 / 0x17: element-wise tiling (whole tokens per tile), and the parameter block (`int_ops.pack_ln_params` / `pack_lut`) loaded once into in2_page; `eng_arg[8]` marks the first tile |

**Tests**
- *sim* `tb_p52.v`: 8 cases bit-exact, run again in reverse order. C = 272 is refused as a bad descriptor; LAYERNORM on engine 1 gives an engine error. All earlier testbenches still pass.
- Board: `simple_test` 109 checks, groups 1–26, **RESULT: PASS**; `accel_demo` **DEMO: PASS**.

| Case (board, 142.857 MHz) | Data | Time | Engine 0 busy |
|---|---|---|---|
| a LAYERNORM C = 32, 64 tokens (constant / extreme tokens) | 2 KB | 668 cycles | 168 |
| b LAYERNORM C = 160, tiles of 16 tokens | 10 KB | 1,552 cycles | 826 |
| c LAYERNORM C = 256, tiles of 32 tokens | 64 KB | 43 µs | 4,486 |
| d LAYERNORM C = 16 (one token per word) | 4 KB | 832 cycles | 352 |
| **e SegFormer stage-1 ln1, 128 × 128 × 32** | 512 KB | **279 µs** (1.9 GB/s in) | 34,194 (32,768 words) |
| l LUT random table, 16 × 16 × 64 | 16 KB | 16 µs | 1,392 |
| **m SegFormer stage-1 GELU table, 128 × 128 × 128** | 2 MB | **1.02 ms** (2.0 GB/s in) | 132,432 |
| **k ln2 (engine 0) → FC1 32 → 128 (engine 1), pipelined** | 512 KB → 2 MB | **2.14 ms** (FC1 alone: 2.13 ms) | 34,194 / engine 1 301,056 |

All bit-exact with `scripts/int_ops.py`.

The LayerNorm unit streams at 0.96 words per cycle on the real layer. Run alone, a layer is limited by DDR traffic. Pipelined in front of a matmul (case k), it adds nothing: ln2 → FC1 takes as long as FC1.

**Build:** WNS +0.093 ns at 142.857 MHz; 54.1 K LUT (+7.2 K), 37.5 K FF, 25 BRAM36, 32 URAM, 650 DSP (+50).

**Per frame (estimate):** the 30 LayerNorms read ~381 K words and the 8 GELU tables ~508 K words: ~2.8 ms and ~3.6 ms if run alone. In the full program they follow or precede a matmul on the other engine, as in case k, so most of that time hides.

## 5.3 Fused attention (tag `v0.12-phase5.3`)

**Design change from the 5.1 plan.** The plan composed attention from separate layers: QK^T as a matmul with activation weights, SOFTMAX on engine 0, then P·V. Mapping that onto the hardware showed three problems:
- The T × M score matrix would go to DDR and back for every head: ~16 MB per stage-1 block.
- P·V needs V transposed.
- P·V's output needs a per-row multiplier that the matmul output stage has no path for.

So attention became **one op, ATTN (0x21), in engine 1's matmul unit**. It reuses the 16 × 16 array, its accumulator and its output stage. ARCHITECTURE.md §5.10 has the details:
1. **Scores:** K rows are the weights, as stored. Scores go into a local 16 KB buffer, with the row max tracked as they are written.
2. **Softmax:** one pass over the buffer: exp table per lane, row sum, then a 512-entry reciprocal table instead of a divider.
3. **P·V:** V is transposed while loading (each key word becomes one weight column). The e rows come from the buffer, and each row's reciprocal is applied in the output stage.

`loop_gen` runs heads as weight chunks: K_h and V_h load as one 2D transfer, followed by the head's parameter block.

**Integer spec** (`int_ops.attention_ref`): 8-bit score multiplier, exp table, table reciprocal. Against float attention on the same INT8 q, k, v, the error is the same as the 5.1 scheme B, per layer: e.g. stage 1 0.388 vs 0.391 LSB RMS, stage 4 1.72 vs 1.75.

**Timing.** The first build missed by 1.284 ns (224 endpoints). The new row max had been written as a 15-compare chain, and the extra logic pushed old near-critical stages over the edge. The fixes:
- the row max became a 4-level compare tree;
- the round / shift / zero point / saturate step was split over two stages in the matmul, DWCONV and LayerNorm output stages;
- the w-port data is registered once inside the matmul unit.

Result: **WNS +0.419 ns** at 142.857 MHz, the best margin so far. Resources: 63.1 K LUT (+9 K), 29.5 BRAM36, 653 DSP.

**Tests**
- *sim*: `tb_p52.v +dir=p53_vectors` passes 7 cases in both orders plus the error cases, and all earlier testbenches still pass.
- Board: `simple_test` 118 checks, groups 1–27, **RESULT: PASS**; `accel_demo` **DEMO: PASS**.

| Case (board, 142.857 MHz) | Shape | Time | Engine 1 busy |
|---|---|---|---|
| a random | 64 queries, 1 head, 64 keys | 21 µs | 2,242 |
| b random | 128 queries (2 tiles), 2 heads, 256 keys | 266 µs | 30,764 |
| c random | 64 queries (4 tiles of 16), 3 heads, 16 keys | 38 µs | 3,918 |
| d random | 256 queries (one tile), 1 head, 64 keys | 53 µs | 6,082 |
| e extremes | saturated scores, one dominant key, flat rows | 94 µs | 8,236 |
| **r SegFormer stage 4 block 0** | 256 queries, 8 heads, 256 keys | **1.76 ms** | 243,248 |
| **s SegFormer stage 1 block 0** | 16,384 queries, 1 head, 256 keys | **13.5 ms** | 1,923,430 |

All bit-exact with `scripts/int_ops.py`. The real cases also equal the whole-model INT8 reference.

**Speed.**
- **Efficiency:** the ideal is 64 cycles per query and head (32 for scores, 32 for P·V, at 256 MACs per cycle). Measured: 117 cycles on stage 1 and 122 on stage 4, about 53 % of peak. The losses are the drain of each 64-query pass (~30 cycles) and the softmax pass (16 cycles per query).
- **Per frame:** about 26 ms per encoder block of each stage → **~50 ms for the 8 attention layers**.
- **Next:** double-buffer the weight registers and run the softmax of one tile while the next tile scores.

## 5.4 Convolutions and decoder upsample (tag `v0.13-phase5.4`)

**What was built** (ARCHITECTURE.md §5.11)

| Block | Role |
|---|---|
| `loop_gen`, CONV layer (0x22) | im2col gather for MATMUL. Per output row and kernel row, one 2D DataMover command fetches the row's patches (overlapping windows, DDR stride s·C). Padding comes from a 512-byte zero block. All of a tile's commands except the last are quiet. The engine runs the existing MATMUL unchanged. |
| `dm_cmd` | quiet LOAD (op 3): the same as a LOAD, but with no page READY |
| `seg_accel_mm`, `loop_gen` | weight chunks over two pages (12-bit weight address): the stage-1 SR conv has K = 2048, which needs 16 × 2054 bytes per chunk |
| `seg_accel_up` (new, engine 0) | UPSAMPLE ×2 / ×4 / ×8. A row buffer blends two input rows at full precision, then a sliding pair gives one output word per cycle. One rounding step, bit-exact. |
| `loop_gen`, UPSAMPLE layer (0x18) | tiles of whole output rows × channel chunks; loads the clipped input band per tile |

**Design choices**
- **SR convs (kernel = stride) are space-to-depth plus a matmul.** The gather rows are contiguous k·C bytes, with no padding.
- **Stage 2–4 patch embeddings (3 × 3, stride 2, pad 1)** need padding only on the top row and left column, because the image sides are even.
- **The stage-1 7 × 7 patch embedding on RGB** has 21-byte rows that can't be 16-byte aligned. The CPU writes that input already im2col'd while it normalises the frame; this goes in the 5.5 driver. Its matmul runs on the accelerator.

**Tests**
- *sim* `tb_p52.v +dir=p54_vectors`: 12 cases, both orders, plus 3 error cases. All earlier testbenches still pass.
- Board: `simple_test` 131 checks, groups 1–28, **RESULT: PASS**; `accel_demo` **DEMO: PASS**.

Two bugs were found by simulation before the board:
- For CONV the descriptor's tile_w field carries C, but `loop_gen` also used it as the tile width.
- `log2 f + 1` was computed in 2 bits and wrapped for f = 8.

Two problems on the board were test artifacts, not hardware:
- The UART capture script stopped after 150 s, while four data blobs take ~140 s to load. It now takes a duration.
- A run on blobs left in DDR across a system reset showed scattered bit errors. With freshly loaded blobs everything is bit-exact.

| Case (board, 142.857 MHz) | Shape | Time | MAC rate |
|---|---|---|---|
| e real stage-2 patch embedding | 128×128×32 → 64×64×64, K = 288 | 3.30 ms | 22.9 GMAC/s |
| f real stage-1 SR conv | 128×128×32 → 16×16×32, K = 2048 (two-page chunks) | 1.59 ms | 10.6 GMAC/s |
| g real stage-4 patch embedding | 32×32×160 → 16×16×256, K = 1440, 16 chunks | 8.60 ms | 11.0 GMAC/s |
| h real stage-3 SR conv | 32×32×160 → 16×16×160, K = 640 | 1.57 ms | 16.7 GMAC/s |
| x real decoder map dec.f3 ×8 | 16×16×256 → 128×128×256 (4 MB) | 9.20 ms | – |
| y real decoder map dec.f1 ×2 | 64×64×256 → 128×128×256 (4 MB) | 9.21 ms | – |

All bit-exact with `scripts/mm_ref.py` / `int_ops.py`. At full size the real convolutions also equal the whole-model INT8 reference.

**Build:** WNS +0.117 ns at 142.857 MHz; 69.4 K LUT (59 %), 30 BRAM36, 32 URAM, 704 DSP (56 %).

**Where the time goes**
- **Stage-4 patch embedding:** the weights need 16 chunks of 16 output channels, and the tokens are gathered again for every chunk: 16 × 368 KB of small DDR reads. Fix: a larger token tile with weights resident, or K split over URAM weights.
- **Upsample:** the output is stored as 32-byte pixel rows (tile_c = 32) at stride 256, so the engine waits on per-row STORE commands. The units themselves are busy 26–41 % of the time. Fix: whole-channel output tiles or merged stores.
- **The whole graph:** every op of the INT8 SegFormer-B0 graph now has hardware. What remains is running it as one program (5.5).

## 5.5 The whole model as one program (tag `v0.14-phase5.5`)

**What was built**
- **`seg_int8.py` layer IR:** with `Int8Model.ir = []`, every op records its inputs, output grid, the exact integer parameters it used, and its output. Recording doesn't change the numbers.
- **`scripts/seg_program.py`** compiles the IR into one program:
  - **141 layers:** 30 LayerNorms, 49 matmuls, 6 SR convs + 3 patch-embedding convs, 8 ATTN, 8 DWCONV, 8 GELU tables, 19 ADDs, 3 upsamples, ReLU, ARGMAX.
  - **Tiles:** the largest that fit the 32 KB pages, per layer.
  - **Memory plan:** FRAME = the im2col'd stage-1 input; OUT = an arena with each layer's output at its own 4 KB offset (80 MB at 512 × 512), so any layer can be checked after the run; V placed right after K for ATTN.
  - **Weights:** one 3.57 MB blob.
  - **Classifier:** padded to 32 classes (padding logits are −128, so ARGMAX never picks them).
- **CPU input step** (`frame_test.inc` `prepare_frame`): a 768-entry table holding the model's normalisation and input scale, then im2col 7 × 7 / 4 with padding 3. Output: 16,384 tokens × 160 bytes. It takes 106 ms on the A53 in a plain C loop, and can overlap the previous frame's accelerator run.
- **Test group 29:** load the program into the descriptor RAM, one start, CRC32 of every layer output against the reference, class map, then a per-layer time for each layer from runs with STOP_AT = 1 … 141.

**Result on the KR260** (142.857 MHz, 512 × 512 synthetic street scene):

| | |
|---|---|
| CPU input step | byte-exact with Python, 106 ms (A53, not optimised) |
| Frame | **141 layers from one start, 30,564,349 cycles = 214.0 ms (4.6 FPS)** |
| Layer outputs | **141 of 141 bit-exact** with the INT8 reference (CRC32) |
| Class map (128 × 128) | **identical** to the reference (0 of 16,384 pixels differ) |
| Engine busy | engine 1 23.9 M cycles (78 %), engine 0 3.5 M; layers run one after the other |

Where the 214 ms go (sum of the per-layer times from STOP_AT):

| Part | Layers | Time | Share |
|---|---|---|---|
| Attention (ATTN) | 8 | 52.6 ms | 25 % |
| Mix-FFN FC1 / FC2 | 16 | 50.4 ms | 24 % |
| Patch embeddings | 4 | 20.5 ms | 10 % |
| Decoder upsample | 3 | 18.6 ms | 9 % |
| Q / K / V / O | 32 | 14.5 ms | 7 % |
| Decoder matmuls (4 folded + classifier) | 5 | 13.4 ms | 6 % |
| Decoder ADD / ReLU / ARGMAX | 5 | 13.3 ms | 6 % |
| DWCONV | 8 | 10.2 ms | 5 % |
| SR conv | 6 | 8.4 ms | 4 % |
| GELU table, residual ADD, LayerNorm | 54 | 12.0 ms | 6 % |

By stage: stage 1 53 ms, stage 2 36 ms, stage 3 47 ms, stage 4 33 ms, decoder 45 ms.

Slowest layers:
- the two stage-1 attentions: 13.5 ms each;
- the ×8 upsample: 9.2 ms;
- the stage-4 patch embedding: 8.6 ms;
- the stage-3 FC2s: 6.2 ms each, at 16.8 GMAC/s.

**Where the next speed comes from** (5.6 and later):
1. **Overlap the engines.** Engine-0 layers (LayerNorm, GELU, ADD, upsample: ~38 ms) can run beside engine 1 with CONCURRENT + KEEP_ON_CHIP, which already works on the board for FC1 → GELU and ln2 → FC1.
2. **Attention efficiency:** it runs at ~53 % of the array; double-buffered weights and overlapping the softmax with the next tile's scores.
3. **Matmul efficiency:** weights are re-read for every token tile.
4. **The decoder's 4 MB intermediates:** fuse the sums into the upsample, or store whole rows.

**Accuracy note:** the INT8 model's class map against float on the synthetic test image is 74.6 % with the phase-5.3 attention spec (84.2 % before it), with logits cosine 0.993 both times. Layer by layer, the attention error against float is the same for both specs (5.3), so this is the near-tie pixels of a synthetic scene. Real Cityscapes images (5.6) will settle it.

## 5.6 Real images (tag `v0.15-phase5.6`)

**Data:** Ultralytics *cityscapes8*, 8 real Cityscapes images of Aachen at 2048 × 1024 with label masks. It's a 17.5 MB zip, so no Cityscapes login is needed.
- **Optimistic numbers:** Aachen is in the Cityscapes *training* split, so the model has seen these images and the absolute mIoU is higher than it would be on unseen data. Comparing float, INT8 and the board is still fair.
- **License:** Cityscapes, research use only.

**Method** (`scripts/eval_real.py`):
- **Preprocessing:** each image is resized to 1024 × 512 (the model's "512-1024" setting) and run as two 512 × 512 tiles, because the hardware program is built for 512 × 512 (ATTN takes at most 256 keys).
- **Calibration:** INT8 scales from the 4 "train" images' tiles.
- **Comparison:** the 1/4-resolution class maps are stitched and scaled ×8 (nearest) to 2048 × 1024 and compared with the labels (19 classes, ignore = 255; per-class IoU over all pixels of all images).
- **Board:** `simple_test` group 30 does, per tile, the CPU input step, one start and a check against the INT8 model. It keeps the 16 class maps in DDR, and `scripts/read_results.tcl` reads them back over JTAG for scoring and the pictures.

**Results**

| Pipeline | mIoU (8 images) | Pixel accuracy | mIoU (4 "val") |
|---|---|---|---|
| float, whole 512 × 1024 image | 66.2 % | 96.6 % | 66.9 % |
| float, two 512 × 512 tiles | 65.3 % | 96.5 % | 65.8 % |
| INT8 model (Python) | 63.2 % | 96.4 % | 60.9 % |
| **KR260 accelerator** | **63.2 %** | **96.4 %** | **60.9 %** |

- **Board vs INT8:** the board's class maps equal the INT8 model on **every pixel** of all 16 tiles.
- **Board vs float:** they agree on 98.8 % of pixels.
- **Speed:** each tile takes 214.0 ms on the accelerator, plus 106 ms for the CPU input step.
- **Costs:** INT8 costs 2.1 mIoU points against float on the same tiles; tiling costs 0.9.

Per-class IoU on the board:

| Class | IoU | Class | IoU | Class | IoU |
|---|---|---|---|---|---|
| road | 99 | pole | 40 | sky | 94 |
| sidewalk | 88 | traffic light | 50 | person | 57 |
| building | 93 | traffic sign | 76 | rider | 26 |
| wall | 42 | vegetation | 93 | car | 88 |
| fence | 72 | terrain | 82 | bicycle | 11 |

Bus and motorcycle score 0; with bicycle (11), they cover only a few hundred pixels in these 8 images.

So the synthetic-scene metric was misleading: 74.6 % agreement there came from near-tie pixels, while on real images INT8 agrees with float on 98.8 % of pixels.

![Real Cityscapes images: input, label, float model, KR260 accelerator](report_images/real_overview.png)

*Each row: input | Cityscapes label (black = unlabelled) | float SegFormer-B0 | the KR260 accelerator (INT8, class map read back from the board). One image at full panel size: [img/real_aachen_000005.png](img/real_aachen_000005.png).*

**Still open:**
- the official 500-image val set (needs the Cityscapes login);
- PL power;
- speed: overlap the two engines, attention and Mix-FFN efficiency, and the decoder's 4 MB intermediates.

## 5.7 Speed: double-buffered matmul weights (tag `v0.16-phase5.7`)

**Finding.** Per-layer times (5.5) showed matmul efficiency tracking the token-tile size T:
- T = 256: 85 % of the 36.6 GMAC/s peak;
- T = 32 (stage-3 / stage-4 FC2, whose 640–1024 input channels limit T to fit a 32 KB page): 46 %;
- T = 16 (stage-4 patch embedding): 30 %;
- T = 64 (attention): 54 %.

The cause: every pass (one 16-channel block × one 16-channel slice of K) stopped to load 16 weight words, then drained the pipeline, about 31 idle cycles per pass.

**Changes**

| Block | Change |
|---|---|
| `seg_accel_mm` | Two banks of weights, bias and M. A **loader** fills the idle bank with the next pass through the w port: 16 weight words, plus an n-block's 6 parameter words with its last pass. At the same time the **streamer** runs the current pass through the in port. Each token carries its bank (`pb`) and an "n-block 0" flag down the pipeline. A bank is reloaded only once no token of it is left in stages 1 … D+6. Consecutive passes reach a token's accumulator T cycles apart (read at D+3, written at D+5), so T ≥ 8 runs back to back; smaller tiles still wait. ATTN uses the same loader (K rows; V transposed). |
| `loop_gen`, `seg_program.py` | UPSAMPLE tiles of any row count (input rows per tile ⌈(rows − 1)/f⌉ + 2). The program now uses one output row with all 256 channels per tile: 32 KB contiguous, one LOAD and one STORE command per tile instead of 128-channel slices. |

**Tests:** *sim* `run_all.sh` passes every testbench and the 5.3 / 5.4 case sets. `tb_frame.v` (128 × 128) is 141 layers bit-exact in 1.75 M cycles (was 2.20 M).

**Board** (all six data blobs): `simple_test` 137 checks, groups 1–30, **RESULT: PASS**.

| | Before (5.5) | After (5.7) |
|---|---|---|
| **512 × 512 frame** | 214.0 ms (4.6 FPS) | **155.8 ms (6.4 FPS)** |
| attention (8 layers) | 52.6 ms | 37.1 ms |
| Mix-FFN FC1 / FC2 (16) | 50.4 ms | 35.1 ms |
| patch embeddings (4) | 20.5 ms | 11.5 ms |
| decoder upsample (3) | 18.6 ms | 9.2 ms |
| Q / K / V / O (32) | 14.5 ms | 12.0 ms |
| decoder matmuls (5) | 13.4 ms | 11.1 ms |
| SR conv (6) | 8.4 ms | 4.3 ms |
| unchanged: decoder ADD / ReLU / ARGMAX 13.3, DWCONV 10.2, GELU 4.2, residual ADD 4.0, LayerNorm 3.8 | | |

Examples:

| Layer | Before | After |
|---|---|---|
| stage-1 attention | 13.5 ms | 9.5 ms |
| stage-3 FC2 | 6.2 ms | 3.1 ms |
| stage-4 patch embedding | 8.6 ms | 4.2 ms |
| ×8 upsample | 9.2 ms | 2.4 ms |

All 141 layer outputs are still bit-exact, and the class map is identical. On the real images the board still equals the INT8 model on every pixel (mIoU 63.2 %).

**Build:** WNS +0.234 ns at 142.857 MHz; 73.5 K LUT (+4 K for the second bank), 706 DSP.

**Next:**
1. **Overlap the engines.** Engine 1 is busy 16.9 M of the frame's 22.3 M cycles; engine 0's ~38 ms of work (LayerNorm, GELU, ADD, upsample, decoder sums) could run beside it with CONCURRENT / KEEP_ON_CHIP.
2. **Fuse the decoder sums into the upsample:** about 13 ms of 4 MB ADD / ReLU passes.
3. **Overlap attention's softmax with the next tile's scores.**

## Comparison: PyTorch CPU, PyTorch CUDA, KR260 (phase 5.7 checkpoint)

One Cityscapes image (aachen_000005, 2048 × 1024) through every platform, the
same work each time: decode the PNG, resize to 1024 × 512, run SegFormer-B0 on the
two 512 × 512 halves, stitch the class maps. Script: `scripts/compare_platforms.py`
(PyTorch: median of 20 runs after warm-up). FPGA: checkpoint `v0.16-phase5.7`,
`simple_test` groups 29–31.

![one image on every platform, with each platform's numbers](img/comparison_poster.png)

(Panels only: [img/compare_aachen_000005.png](img/compare_aachen_000005.png); made by `scripts/compare_platforms.py --poster` / `--collage`.)

**Image to class map, by stage (ms):**

| Stage | PyTorch CPU | PyTorch CUDA | KR260 FPGA |
|---|---|---|---|
| decode PNG (PC) | 61.3 | 54.5 | 61.3 (PC) |
| resize to 1024 × 512 (PC) | 8.8 | 8.4 | 8.8 (PC) |
| normalise / input step | 2.9 | 2.9 | 2 × 105.8 (A53: table + im2col) |
| copy to device | – | 1.2 | – (DDR shared) |
| **inference, 2 halves** | **291.2** | **38.6** | **2 × 155.8 = 311.6** |
| argmax, copy back | 0.4 | 0.3 | in the program (ARGMAX layer) |
| stitch + scale ×8 | 0.7 | 0.5 | ~1 |
| **total** | **365** | **106** | **593** (488 with the second input step overlapped) |

**Power and energy:**

| | PyTorch CPU | PyTorch CUDA | KR260 FPGA |
|---|---|---|---|
| device | Intel i5-12450HX (8 threads) | NVIDIA RTX 2050 laptop GPU (4 GB) | K26 SOM, PL at 142.857 MHz |
| precision | fp32 | fp32 | INT8 (INT32 accumulate) |
| power while running (measured) | CPU package 25.0 W (idle 11.6 W) | GPU 11.0 W + CPU package 27.1 W | SOM 4.35 W; idle 3.70 W, so +0.64 W (INA260) |
| energy per image (inference) | 7.3 J (CPU package) | 1.47 J (GPU + CPU package) | 1.35 J (whole SOM), 0.20 J above idle |
| inference throughput | 6.9 halves/s | 51.8 halves/s | 6.4 halves/s |
| mIoU on this image | 64.5 % | 64.5 % | 58.3 % |

What the measurements cover:
- **FPGA:** the INA260 on the K26 SOM's 5 V supply, i.e. PS + PL + DDR.
- **GPU:** nvidia-smi `power.draw`; the 9.5 W "idle" seen right after a run is the GPU still in its high-power state.
- **CPU:** Intel RAPL package energy, averaged over the timed loop (every stage, not only inference).

The laptop numbers leave out its RAM, board and screen. For scale, Intel rates the i5-12450HX at 55 W base power, and NVIDIA lists the RTX 2050 laptop GPU at 30–45 W.

**Reading it**
- **Speed:** the accelerator (36.6 GMAC/s INT8 peak) runs SegFormer-B0 about as fast as eight laptop CPU threads (311.6 vs 291.2 ms per two halves) and 8× slower than the RTX 2050.
- **Power:** it draws ~4.3 W for the whole SOM, against 25 W for the CPU package or 11 W GPU + 27 W CPU for the CUDA run. Per image it uses 1.35 J, about the GPU run's 1.47 J and a fifth of the CPU run's 7.3 J.
- **End to end, the FPGA is held back by its CPU step.** The A53's plain-C input step (106 ms per half) and the PNG decode on the PC are the largest costs after inference.
- **Accuracy:** INT8 costs more on this image (58.3 vs 64.5 % mIoU, 98.1 % of pixels agree) than on the 8-image average (63.2 vs 65.3 %).
