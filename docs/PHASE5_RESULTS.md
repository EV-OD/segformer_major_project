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
