# Model-Aware Hardware Acceleration of SegFormer for Real-Time Semantic Segmentation on FPGA

**Mid-defense progress report**, final year project

| | |
|---|---|
| Board | AMD Xilinx **Kria KR260** robotics kit (**K26 SOM**, Zynq UltraScale+ MPSoC, part `xck26-sfvc784-2LV-c`) |
| Model | **SegFormer-B0**, Cityscapes weights (`nvidia/segformer-b0-finetuned-cityscapes-512-1024`), 19 classes |
| Tools | Vivado / Vitis 2025.2, Verilog RTL, Icarus Verilog, Python (PyTorch, transformers), bare-metal C on the Cortex-A53 |
| State at this report | the **whole SegFormer-B0 runs on the FPGA** from one start: 512 × 512 frame in **155.8 ms (6.4 FPS)**, all 141 layers bit-exact with our INT8 reference model, **4.35 W** for the whole SOM |
| Code | this repository; checkpoint `checkpoints/v0.16-phase5.7` (bitstream, XSA, FSBL, apps) |

---

## Contents

1. [Abstract](#1-abstract)
2. [Problem and motivation](#2-problem-and-motivation)
3. [Background: semantic segmentation and SegFormer](#3-background-semantic-segmentation-and-segformer)
4. [How the system works: the short version](#4-how-the-system-works-the-short-version)
5. [How the system works: in detail](#5-how-the-system-works-in-detail)
6. [The individual components](#6-the-individual-components)
7. [From PyTorch to the FPGA: quantisation and compilation](#7-from-pytorch-to-the-fpga-quantisation-and-compilation)
8. [Verification method](#8-verification-method)
9. [Results](#9-results)
10. [Comparison with PyTorch CPU and GPU](#10-comparison-with-pytorch-cpu-and-gpu)
11. [Live demo: selfie GUI](#11-live-demo-selfie-gui)
12. [Progress by phase](#12-progress-by-phase)
13. [Problems met and how they were solved](#13-problems-met-and-how-they-were-solved)
14. [Remaining work](#14-remaining-work)
15. [Repository map and where to read more](#15-repository-map-and-where-to-read-more)

---

## 1. Abstract

Semantic segmentation gives every pixel of an image a class (road, car, person,
sky, …). It matters for robots, cars and drones, but transformer models such as
SegFormer are heavy for embedded processors, and a laptop GPU draws tens of watts.
This project builds a **model-aware hardware accelerator** for SegFormer-B0 in the
programmable logic (PL) of a Zynq UltraScale+ FPGA.

"Model-aware" means the hardware and the model were designed together:

- The network is converted to an **INT8 integer graph** whose every operation maps
  to a hardware unit.
- The decoder is mathematically **folded** to cut its work by 55 %.
- Attention is **one fused hardware operation**, so its score matrix never leaves
  the chip.
- The whole model is **compiled into a program of 141 layer descriptors** that
  the accelerator runs **on its own**: the CPU presses start once and gets one
  interrupt at the end.

The accelerator has two compute engines:

1. A vector engine with LayerNorm, table lookup (GELU), upsample, ADD and ARGMAX units.
2. A 16 × 16 INT8 systolic matrix unit that also does fused attention and
   convolutions, plus a 3 × 3 depthwise convolution unit.

They share 16 on-chip URAM pages through a crossbar, and an AXI DataMover moves
tiles between DDR and the pages.

**Results so far**, on the KR260 at 142.857 MHz:

- **Speed:** a 512 × 512 frame in **155.8 ms (6.4 FPS)**, about the same as eight
  laptop CPU threads.
- **Correctness:** every layer output is **bit-exact** with the Python INT8 golden
  model.
- **Accuracy:** on real Cityscapes images, **mIoU 63.2 %** against 65.3 % for the
  float model on the same tiles.
- **Power:** **4.35 W** for the whole SOM.
- **Energy:** **1.35 J per image**, close to a laptop RTX 2050 run (1.47 J) and
  about **5× less** than the laptop CPU (7.3 J).

---

## 2. Problem and motivation

| Need | Why it is hard |
|---|---|
| Per-pixel understanding of a scene, in real time, on a small battery-powered device | Segmentation networks do billions of multiply-accumulates (MACs) per frame |
| Transformers (attention) are more accurate than older CNNs | Attention is irregular: matrix products of activations, softmax, LayerNorm. Generic CNN accelerators do not cover it |
| Low power | A laptop CPU uses ~25 W and a GPU 10–45 W for this job; an embedded board has a few watts |

An FPGA lets us build exactly the datapath the model needs: INT8 arithmetic,
on-chip memory used as a tile cache, and units for the special operations. The
cost is engineering effort. **The aim of the project** is a working, measured
SegFormer accelerator on a real board, designed around the model, with every
number checked against a software reference.

**Objectives**
1. Run the complete SegFormer-B0 on the KR260's FPGA fabric with one start and
   one interrupt per frame. ✅
2. Match a software reference bit for bit, so the hardware can be trusted. ✅
3. Measure accuracy (mIoU) on real images, plus speed (FPS) and power. ✅
4. Compare with CPU and GPU implementations. ✅
5. Make it faster, reaching real time, and show it live. 🟡 in progress (6.4 FPS now)

---

## 3. Background: semantic segmentation and SegFormer

**Semantic segmentation** outputs a class map: for each pixel, one of 19
Cityscapes classes (road, sidewalk, building, wall, fence, pole, traffic light,
traffic sign, vegetation, terrain, sky, person, rider, car, truck, bus, train,
motorcycle, bicycle).

**SegFormer** (NVIDIA, 2021) is a transformer for segmentation with two parts.

**1. Hierarchical encoder (Mix Transformer, MiT-B0)**, 4 stages. Each stage
shrinks the image and adds channels:

| Stage | Resolution (512 × 512 input) | Channels | Blocks | Heads | SR ratio |
|---|---|---|---|---|---|
| 1 | 128 × 128 (16,384 tokens) | 32 | 2 | 1 | 8 |
| 2 | 64 × 64 | 64 | 2 | 2 | 4 |
| 3 | 32 × 32 | 160 | 2 | 5 | 2 |
| 4 | 16 × 16 (256 tokens) | 256 | 2 | 8 | 1 |

Each stage starts with an **overlapping patch embedding**: a convolution, 7 × 7
with stride 4 in stage 1, then 3 × 3 with stride 2. Every transformer block is:

```
x = x + Attention(LayerNorm(x))      efficient self-attention:
                                     Q from all tokens; K, V from a spatially reduced map
                                     (SR conv, kernel = stride = SR ratio) -> 256 keys
x = x + MixFFN(LayerNorm(x))         FC1 (x4 channels) -> 3x3 depthwise conv -> GELU -> FC2
```

**2. Lightweight all-MLP decoder:**

1. Project each stage's output to 256 channels.
2. Upsample all four to 1/4 resolution (128 × 128) and concatenate.
3. Fuse with a 1 × 1 conv, then BatchNorm and ReLU.
4. Classify into 19 classes.

The class map is 128 × 128, a quarter of the input resolution.

**Size:**

| | B0 |
|---|---|
| Parameters | 3.7 M (3.57 MB as INT8) |
| Work per 512 × 512 frame, original graph | 7.84 GMAC |
| Work per frame, after our decoder folding | 3.55 GMAC |

---

## 4. How the system works: the short version

```mermaid
flowchart LR
    A[Image] --> B["CPU (Cortex-A53)<br/>input step:<br/>normalise + im2col"]
    B -->|DDR| C["FPGA accelerator<br/>141 layers from one start<br/>(SegFormer-B0, INT8)"]
    C -->|DDR| D["Class map<br/>128 x 128"]
    B -. "start (1 register write)" .-> C
    C -. "1 interrupt" .-> B
```

1. **Offline, on a PC (Python):**
   - SegFormer-B0 is quantised to INT8 and rewritten as a graph of integer
     operations, each matching a hardware unit.
   - A compiler turns the graph into **141 layer descriptors**: 32-byte records
     saying what each layer does, its shapes, tiles and memory offsets.
   - All weights go into one **3.57 MB blob**.
2. **At boot:** the descriptors are written into the accelerator's descriptor RAM,
   and the weights into DDR.
3. **Per frame:**
   1. The A53 CPU does a small input step: per-channel normalisation with a lookup
      table, and rearranging the pixels for the first convolution.
   2. It writes three addresses and **presses start once**.
4. **The accelerator then runs alone.** For each layer it loads input tiles from
   DDR into on-chip pages, computes with the matching engine, and stores the results.
   - Loads, computes and stores of different tiles overlap.
   - Two engines can work at the same time.
5. After the last layer (ARGMAX) the class map is in DDR. The accelerator raises
   **one interrupt**.

The key idea: **the schedule is data and the control is logic.** The *what*, one
descriptor per layer, is a small RAM. The *how* (tile loops, addresses, paging,
synchronisation) is fixed hardware. Changing the model means a new program, not a
new FPGA build.

---

## 5. How the system works: in detail

### 5.1 The block design

![System architecture](svg/report/system_architecture.svg)

*Figure: system architecture.*

- **Control (dashed arrows):** the CPU configures the accelerator once and gets one interrupt per frame. The layer sequencer reads each layer's descriptor and dispatches it to a loop generator. The loop generators coordinate through the page table and issue tile load / store jobs to the DataMover.
- **Data (solid arrows):** tiles move DDR → DataMover → page memory → crossbar → engines, and back.

The full Vivado block design, with every IP: [accel_shell_arch.svg](accel_shell_arch.svg).

The design (`design_1`) has three parts:

| Part | Blocks |
|---|---|
| **Processing System (PS)** | A53 CPU, DDR controller, interrupt controller (GIC). Gives the PL its clock (`pl_clk0` = 142.857 MHz) |
| **Vivado IP** | AXI SmartConnects (routing), AXI DataMover (DDR ↔ stream), AXI BRAM controllers (CPU and DataMover window into the pages), descriptor RAM (Block Memory Generator), reset and interrupt glue |
| **Our RTL** (`rtl/`) | register block, layer sequencer, two loop generators, page table, DataMover command generator, page memory, crossbar, and the two compute engines with their units |

Two AXI paths connect the PS and the PL:

- **HPM0 (32-bit, control):** CPU → registers, plus a debug window into the pages.
- **HP0 (128-bit, data):** DataMover → DDR. HP0 is **not cache-coherent**, so the
  CPU flushes its cache before the accelerator reads, and invalidates before it reads results.

### 5.2 What happens in one run, step by step

**CPU side:**

1. **Setup (once):**
   - write the 141 descriptors into the descriptor RAM (`PROG_ADDR` / `PROG_DATA0–7` /
     `PROG_CTRL` registers);
   - write the directory entry for program slot 0x18;
   - set `WEIGHT_BASE` to the weight blob.
2. **Per frame:**
   - run the input step into DDR;
   - set `FRAME_ADDR` (input) and `OUT_ADDR` (an 80 MB arena where every layer has
     its own output area);
   - set `PROG_SEL = 0x18`, write `CTRL.start = 1`.

**Accelerator side:**

3. The **layer sequencer** reads the directory, then descriptor 0. From its
   `engine` field it hands the layer to **lane 0** (vector engine) or **lane 1**
   (matrix engine).
4. That lane's **loop generator** splits the layer into tiles that fit a 32 KB page.
   Three state machines then run side by side:
   - **load** asks the DataMover to bring tile *t + 1* from DDR into a free page;
   - **compute** starts the engine on tile *t* once its page is READY;
   - **store** writes finished tile *t − 1* back to DDR.
5. The **page table** holds the state of every page: EMPTY → LOADING → READY →
   IN_USE → DIRTY → STORING → EMPTY. The three state machines synchronise only
   through these states, which makes this a scoreboard.
6. When the layer's last tile is stored, the sequencer reads the next descriptor.
   - A layer marked `CONCURRENT` may be dispatched while the previous one still runs.
   - Otherwise there is a barrier.
7. After the descriptor marked `LAST`, `STATUS.done` is set, `CYCLES` holds the run
   time, and one interrupt goes to the CPU.
8. On any error, everything is aborted cleanly: DataMover error, watchdog timeout,
   bad descriptor, or an unsupported op. The DataMover is drained and `ERR_INFO`
   names the layer and the cause.

![Control unit](svg/report/control_unit.svg)

*Figure: control unit.*

- **(a)** The layer sequencer walks the program one descriptor at a time and ends with one interrupt.
- **(b)** Every on-chip page moves through these states. The load, compute and store machines and the DataMover each set only their own transitions.
- **(c)** As a result, the next tile loads and the previous one stores while the current one computes.

### 5.3 How one frame flows through the 141 layers

```mermaid
flowchart TB
    IN["CPU input step<br/>512x512x3 -> 16,384 tokens x 160 B"] --> PE1
    subgraph S1["Stage 1: 128x128, C=32"]
      PE1["Patch embed 7x7/4<br/>(MATMUL)"] --> B1["2 blocks:<br/>LN, Q, SR-conv, LN, K, V,<br/>ATTN, O, ADD,<br/>LN, FC1, DWCONV, GELU, FC2, ADD"]
    end
    subgraph S2["Stage 2: 64x64, C=64"]
      PE2["Patch embed 3x3/2<br/>(CONV gather)"] --> B2[2 blocks]
    end
    subgraph S3["Stage 3: 32x32, C=160"]
      PE3["Patch embed 3x3/2"] --> B3[2 blocks]
    end
    subgraph S4["Stage 4: 16x16, C=256"]
      PE4["Patch embed 3x3/2"] --> B4[2 blocks]
    end
    B1 --> PE2
    B2 --> PE3
    B3 --> PE4
    subgraph D["Decoder (folded)"]
      F["per stage: folded linear -> 256 ch<br/>upsample x1/x2/x4/x8 -> sum<br/>ReLU -> classifier (19 -> 32) -> ARGMAX"]
    end
    B1 --> F
    B2 --> F
    B3 --> F
    B4 --> F
    F --> OUT["class map 128x128"]
```

The 141 layers:

| Kind | Count |
|---|---|
| LayerNorms (2 per block, plus one after each patch embedding and SR conv) | 30 |
| Matmuls (Q, K, V, O, FC1, FC2, the stage-1 patch embedding on the CPU's im2col, 4 folded decoder layers, classifier) | 54 |
| Convolutions on the im2col gather (6 SR convs, 3 patch embeddings of stages 2–4) | 9 |
| Fused attentions | 8 |
| Depthwise convs | 8 |
| GELU tables | 8 |
| ADDs (residuals and decoder sums) | 19 |
| Upsamples | 3 |
| ReLU | 1 |
| ARGMAX | 1 |
| **Total** | **141** |

The full diagram, with the time spent in each part, is in
[svg/segformer_frame.svg](svg/segformer_frame.svg).

---

## 6. The individual components

### 6.1 Register block (`seg_accel_regs`, AXI4-Lite)

The CPU's only interface. It was generated by Vivado's "Create AXI4 Peripheral"
template and rewritten:

- the template could pair write data with the wrong address;
- start and soft reset are self-clearing pulses;
- the interrupt status is write-1-to-clear.

| Register | Purpose |
|---|---|
| `CTRL`, `STATUS`, `IRQ_EN`, `IRQ_STATUS` | start, soft reset, busy / done / error, interrupt |
| `FRAME_ADDR`, `OUT_ADDR`, `WEIGHT_BASE` | 64-bit DDR bases. Descriptors hold only **offsets**, so data can move without changing the program |
| `PROG_SEL`, `STOP_AT` | which program to run; stop after layer N (lets us check any single layer) |
| `CUR_LAYER`, `CYCLES`, `ERR_INFO` | progress, run time in cycles, error source / code / layer |
| `WDT_LIMIT` | per-layer watchdog |
| `PROG_ADDR`, `PROG_DATA0–7`, `PROG_CTRL` | write a 256-bit descriptor word at run time |
| `PERF_ENG0`, `PERF_ENG1`, `PERF_BOTH`, `PERF_DM` | cycles each engine was busy, both at once, and the DataMover busy |

### 6.2 Descriptor RAM and the layer descriptor

A Block Memory Generator RAM of 256 words × 256 bits:

- port A is written by the CPU through the registers;
- port B is read by the sequencer.

Layout:

| Words | Content |
|---|---|
| 0–31 | program directory: entry *p* points at the first descriptor of program *p* |
| 32–0x3F | built-in test programs (power-on contents) |
| 0x40–0xFE | run-time programs; the SegFormer program uses 141 of them (directory slot 0x18) |
| 0xFF | always zero: unused directory entries point here and report "empty descriptor" |

One descriptor describes one layer:

| Field | Meaning |
|---|---|
| `type` | operation: MATMUL 0x20, ATTN 0x21, CONV 0x22, DWCONV 0x15, LAYERNORM 0x16, LUT 0x17, UPSAMPLE 0x18, ADD 0x13, RELU 0x10, ARGMAX 0x14 … |
| `flags` | LAST, CONCURRENT (do not wait), KEEP_ON_CHIP / IN_FROM_PAGE (chain through a page instead of DDR), IN_BASE_OUT / IN2_BASE_OUT (read an earlier layer's output), PAD |
| `H`, `W`, `C_in`, `C_out` | tensor shape |
| `tile_h`, `tile_w`, `tile_c` | tile shape (fits a 32 KB page) |
| `engine` | lane 0 or 1 |
| `in_page`, `out_page`, `in2_page` | which on-chip pages to use |
| `in_off`, `w_off`, `out_off` | offsets from FRAME / WEIGHT / OUT base; for simple ops `w_off` is the argument (multiplier, shift, zero point) |

### 6.3 Layer sequencer (`layer_seq`)

A small state machine:

```
IDLE -> read directory -> read descriptor -> dispatch to its lane -> next
next: LAST or STOP_AT -> wait for all lanes -> DONE
      CONCURRENT      -> dispatch next layer at once
      otherwise       -> wait for all lanes, then next
any error -> ABORT (stop lanes and engines, clear page table, drain DataMover) -> DONE + error
```

- Layers are dispatched in program order.
- With `CONCURRENT`, a producer on one engine and a consumer on the other run
  tile by tile through shared pages: a pipeline across engines.

### 6.4 Loop generators (`loop_gen`, one per engine: "lanes")

These turn a descriptor into tile work. They are the largest control block,
because every layer type needs its own way of walking memory:

| Layer type | What `loop_gen` does |
|---|---|
| element-wise (ADD, RELU, LUT, LN) | tiles of whole tokens; for ADD it loads both inputs; for LN / LUT it loads the parameter block once per layer |
| MATMUL | token tiles × weight chunks (output-channel blocks, ≤ 32 KB). The next chunk loads into the other page while the current one computes |
| **CONV** | builds an **im2col gather with the DataMover**: for each output row and kernel row, one 2D command fetches all the overlapping patches straight into the token page. Zero padding comes from a zero block in DDR. "Quiet" loads mark the page READY only after the last command, so a convolution is a matmul with no extra copy pass |
| DWCONV | tiles with a one-pixel **halo**, clipped at image edges (edge flags tell the engine to zero-pad) |
| ATTN | each head is a weight chunk: K_h and V_h in one 2D load, plus a 272-byte parameter block; Q and the context as 32-byte strided rows |
| UPSAMPLE | whole output rows with all 256 channels (32 KB contiguous) per tile, plus the clipped input band |

- **Ping-pong pages:** load fills page A while compute uses page B, so data
  movement hides behind compute.
- **Watchdog:** a per-layer cycle limit, so a hang ends as an error instead of
  freezing the board.
- **Descriptor check:** it refuses bad descriptors, such as a tile that does not
  fit a page.

### 6.5 Page table (`page_table`)

The scoreboard: the state of each of the 16 pages (EMPTY / LOADING / READY /
IN_USE / DIRTY / STORING).

- Each lane has its own set port.
- The DataMover's completion moves a page from LOADING to READY, or from
  STORING to EMPTY.
- Compute only starts on READY pages, and a page is only refilled when it is EMPTY.

This is what lets load, compute and store run at the same time, and lets two
engines hand data to each other without the CPU.

### 6.6 Data movement: AXI DataMover + `dm_cmd`

The AXI DataMover (Vivado IP) does the DDR transfers. Our `dm_cmd` turns a
"LOAD/STORE these rows" job into DataMover commands:

- **LOAD and STORE are independent paths** (phase 3.5):
  - LOAD: DDR → MM2S stream → page writer → page;
  - STORE: page → page reader → S2MM stream → DDR.

  They run at the same time on HP0's separate read and write channels.
- **Up to 4 jobs in flight per direction:** commands are sent ahead, so DDR
  latency hides behind the previous transfer.
- **2D strided jobs:** `rows × row_len` with a DDR stride. Contiguous blocks are
  sent as one command.
- **Status checking:** any DataMover error ends the run.
- **Drain on abort / soft reset:** a failed run never leaves the mover half busy.

Measured: up to **2.2 GB/s** of DDR traffic.

![Data mover](svg/data_mover.svg)

### 6.7 On-chip memory (`page_mem`) and the crossbar (`router_b`)

**Pages:** **16 pages of 32 KB**, each its own bank of 2 URAM288 blocks
(32 URAM, 512 KB in total).

- **Port A** of every page goes to the DataMover and the CPU debug window.
- **Port B** goes to the engines.

**Crossbar (`router_b`):** connects the **6 engine ports** (2 engines × input,
weight / second input, output) to port B of any page.

- The page number is part of the port address, so no select logic is needed.
- The page table guarantees one owner per page.
- It is pipelined for 142.857 MHz: page read latency 4 cycles.

![Crossbar](svg/report/crossbar.svg)

*Figure: crossbar.*

- Six engine ports reach port B of any of the 16 pages.
- The page number inside each port address picks the bank, so no select signals are needed.
- Different pages work in the same cycle, for example engine 0 reading page 4 while engine 1 writes page 9.
- Port A of every page belongs to the DataMover and the CPU.

### 6.8 Engine 0: vector engine (`seg_accel_engine` + units)

16 INT8 lanes per 128-bit word, one word per cycle.

| Op | Function | Used for |
|---|---|---|
| ADD | `sat8(((a·Ma + b·Mb + rnd) >> S) + zp)` | residual connections, decoder sums |
| RELU, REQUANT, COPY | element-wise | decoder ReLU, rescaling |
| **LUT** | `y = table[x]`, 256 entries loaded per layer into 16 lane copies | **GELU** at any input/output scale, with a zero point |
| **LAYERNORM** (`seg_accel_ln`) | streaming: per token Σx and Σx² in one read; tokens kept in a 64-word ring; variance normalised with a **1024-entry rsqrt ROM**; output `((x̂ + bias)·M) >> S` | all 30 LayerNorms |
| **UPSAMPLE** (`seg_accel_up`) | bilinear ×2 / ×4 / ×8: a row buffer blends two input rows at full precision, then a sliding pair gives one output word per cycle, with **one rounding**, so it is bit-exact | decoder |
| ARGMAX | per pixel, the index of the largest of 32 channels (16-lane max tree) | final class map |

### 6.9 Engine 1: matrix engine (`seg_accel_engine_mm`)

**(a) Matmul unit (`seg_accel_mm`): a 16 × 16 weight-stationary INT8 systolic array**

- **Datapath:**
  - 16 output channels × 16 input channels of weights are held in registers;
  - each cycle one token word (16 input channels) enters, giving **256 MACs per cycle** on DSP48E2 slices;
  - an INT32 accumulator per token (in BRAM) collects the sum over input-channel passes.
- **Output stage, after the last pass:** per channel, `+bias` (INT32), `×M` (INT16),
  rounding shift S, `+zp`, saturate to INT8. Requantisation is fused, so there is no
  extra layer.
- **Peak:** 256 × 142.857 MHz = **36.6 GMAC/s**.
- **Phase 5.7 double buffering:** two banks of weights, bias and multipliers.
  - A *loader* fills the idle bank while the *streamer* runs the current pass.
  - Each token carries its bank bit down the pipeline.
  - Passes now run back to back. Small-tile layers were ~50 % idle before.

**(b) Fused attention (ATTN)**

One head of 32 dimensions, T queries against ≤ 256 keys, in the same array, in
three phases:

1. **Scores** `Q·Kᵀ`: K rows are used as weights. The scores go to a local 16 KB
   buffer while a compare tree tracks each row's maximum.
2. **Softmax:**
   - `e = exp_table[max − s]`;
   - the row sum, then its reciprocal from a **512-entry table** (no divider).
3. **P·V:** V is **transposed while it loads** (each key word becomes a weight
   column). The e-rows stream from the buffer, and each row's reciprocal is applied
   in the output stage.

The T × 256 score matrix **never goes to DDR**. That saves ~16 MB of traffic per
stage-1 block.

**(c) Depthwise 3 × 3 unit (`seg_accel_dw`)**

- 144 multipliers: 9 taps × 16 channels.
- Two line buffers and a 3 × 3 register window give one output pixel per cycle.
- Per-channel requantisation, zero padding at image edges.

**(d) CONV**

There is no separate convolution hardware. CONV = the matmul unit plus the im2col
gather that `loop_gen` builds with DataMover commands (§6.4). It covers:

- the SR convs (kernel = stride: space-to-depth);
- the 3 × 3 / 2 patch embeddings.

![Compute engines](svg/report/compute_engines.svg)

*Figure: compute engines.*

- **(a) Engine 0:** streams 16 INT8 lanes per cycle through the unit the layer's op selects. Tables, parameters or a second input come from its w page.
- **(b) Engine 1:** the 16 × 16 MAC array takes token words from the input page and weights from two banks that take turns loading. Results are accumulated in INT32 and requantised to INT8.
  - For attention (dashed), scores go to the score buffer for softmax, then come back into the same array for P·V.
  - Depthwise convolutions use their own 3 × 3 unit.

### 6.10 The CPU's part (bare-metal C on the A53)

1. **Input step**, per frame: a 768-entry table holds the per-channel normalisation
   and the input scale. Then an im2col for the first 7 × 7 / 4 convolution
   (16,384 tokens × 160 bytes).
   - This is done on the CPU because its RGB rows are 21 bytes, which cannot be
     16-byte aligned for the DataMover.
   - It takes 106 ms in plain C. It can overlap the previous frame's accelerator run.
2. Load the program, press start, wait for the interrupt.

The CPU never touches individual layers.

### 6.11 Resources used (K26)

| Resource | Used | Available | % |
|---|---|---|---|
| LUT | 73.5 K | 117 K | 63 % |
| DSP48E2 | 706 | 1,248 | 57 % |
| URAM | 32 | 64 | 50 % |
| BRAM36 | 30 | 144 | 21 % |
| Clock | 142.857 MHz, timing met (WNS +0.234 ns) | | |

---

## 7. From PyTorch to the FPGA: quantisation and compilation

```mermaid
flowchart LR
    P["PyTorch SegFormer-B0<br/>(HF transformers)"] --> Q["seg_int8.py<br/>calibrate scales,<br/>fold decoder,<br/>INT8 integer graph"]
    Q --> IR["layer IR<br/>(ops + exact<br/>integer params)"]
    IR --> C["seg_program.py<br/>compiler: tiles, pages,<br/>DDR plan, weights blob"]
    C --> D["141 descriptors<br/>+ 3.57 MB weights"]
    D --> FPGA[KR260]
    Q --> G["golden outputs<br/>(every layer)"]
    G -. "CRC32 compare" .-> FPGA
```

### 7.1 Quantisation: chosen by experiment (`scripts/seg_int8.py`, `scripts/int_ops.py`)

| Decision | Choice | Why |
|---|---|---|
| Activations | INT8, **per-tensor scale = max\|x\|** | percentile clipping was much worse: SegFormer's outliers (up to 4.6× the 99.99th percentile) carry information |
| Weights | INT8 **per output channel**, INT32 bias | standard; small error |
| Requantisation | INT16 multiplier M + shift S per channel | fused into each unit's output stage |
| Softmax | **scheme B:** exp table, then the per-row reciprocal applied **after** P·V | normalising P to INT8 first (scheme A) lost small probabilities: 5 points worse |
| GELU | **256-entry table per layer** with an output zero point; the zero point is folded into the next layer's bias | uses all 256 codes; no hardware cost |
| LayerNorm | integer sum / sum of squares, rsqrt table, matmul-style output stage | exact integer spec; within 1 LSB of float |
| Residual ADD | 8-bit multipliers | 16-bit gave nothing |

### 7.2 Model-aware changes to the network

- **Folded decoder.** Everything between each stage's projection and the ReLU is
  linear: projection → upsample → concat → 1 × 1 fuse conv → BatchNorm. Upsampling
  commutes with per-pixel linear maps.
  - So each stage gets **one folded linear layer at its own (small) resolution**,
    then upsample and sum.
  - This removes the 1024 → 256 conv at 128 × 128: **7.84 → 3.55 GMAC per frame
    (−55 %), identical float output.**
- **Fixed attention size.** At 512 × 512 every attention layer has exactly 256
  keys, so a whole score row fits on chip and softmax needs no online tricks.
- **Classifier padded** from 19 to 32 classes, with logits of −128 so ARGMAX never
  picks the padding.

### 7.3 The compiler (`scripts/seg_program.py`)

- The INT8 model records every op as **IR**: inputs, output shape, the exact
  integer parameters, and the output.
- The compiler then:
  - picks the largest tile per layer that fits a 32 KB page;
  - assigns engines and pages;
  - lays out DDR (an arena with every layer's output at its own offset, so any
    layer can be checked);
  - packs the weights into one blob;
  - writes the 256-bit descriptors.
- The same program file feeds the simulation testbench and the board.

---

## 8. Verification method

Every hardware feature went through the same ladder before it counted as done:

1. **Python bit-level model** of the op (`int_ops.py`, `mm_ref.py`).
2. **RTL simulation** with self-checking Icarus Verilog testbenches against vectors
   from the Python model (`sim/`, `sim/run_all.sh`), plus error cases such as bad
   descriptors, wrong engine and DataMover errors.
3. **FPGA build** with timing met.
4. **Board test** (`simple_test`, bare-metal app, 31 test groups, `RESULT: PASS`):
   - **Isolated ops:** each op on random and extreme data, then on **real SegFormer
     layers** with PyTorch-trained weights.
   - **Whole frame:** the full frame with a **CRC32 of every one of the 141 layer
     outputs** against the golden model.
   - **Real images:** class maps compared pixel by pixel.
   - **Power:** read from the INA260 sensor.
5. **Git tag per phase**; a known-good bitstream / XSA / FSBL / app set is kept as a
   checkpoint.

Bit-exactness is the standard. Since the hardware equals the INT8 model on every
layer, any accuracy difference from float comes from quantisation, not from
hardware bugs, and can be studied in Python.

---

## 9. Results

### 9.1 Whole frame on the board (512 × 512, 142.857 MHz)

| | |
|---|---|
| Frame time | **22.26 M cycles = 155.8 ms → 6.4 FPS** (214.0 ms / 4.6 FPS before the phase 5.7 speed-up) |
| Correctness | **141 of 141 layer outputs bit-exact** (CRC32); class map identical (0 of 16,384 pixels differ) |
| CPU input step | 106 ms on the A53 (plain C, not optimised) |
| Effective rate | 3.55 GMAC in 155.8 ms ≈ **22.8 GMAC/s** (62 % of the 36.6 GMAC/s peak) |

Where the time goes, after phase 5.7:

| Part | Layers | Time |
|---|---|---|
| Attention (ATTN) | 8 | 37.1 ms |
| Mix-FFN FC1 / FC2 | 16 | 35.1 ms |
| Decoder ADD / ReLU / ARGMAX | 5 | 13.3 ms |
| Q / K / V / O | 32 | 12.0 ms |
| Patch embeddings | 4 | 11.5 ms |
| Decoder matmuls | 5 | 11.1 ms |
| DWCONV | 8 | 10.2 ms |
| Decoder upsample | 3 | 9.2 ms |
| SR conv | 6 | 4.3 ms |
| GELU, residual ADD, LayerNorm | 54 | 12.0 ms |

### 9.2 Accuracy on real Cityscapes images

**Setup:**

- 8 real Cityscapes images (Aachen, 2048 × 1024, with labels; Ultralytics
  *cityscapes8*).
- Each image resized to 1024 × 512 and run as two 512 × 512 tiles.
- INT8 scales calibrated on 4 of the images.

| Pipeline | mIoU (8 images) | Pixel accuracy |
|---|---|---|
| float, whole 512 × 1024 image | 66.2 % | 96.6 % |
| float, two 512 × 512 tiles | 65.3 % | 96.5 % |
| INT8 model (Python) | 63.2 % | 96.4 % |
| **KR260 accelerator** | **63.2 %** | **96.4 %** |

- **Board vs INT8 model:** identical on **every pixel** of all 16 tiles.
- **Board vs float:** 98.8 % of pixels agree.
- **Costs:** INT8 costs 2.1 mIoU points; tiling costs 0.9.
- Aachen images are in the Cityscapes training split, so the absolute mIoU is
  optimistic; the float / INT8 / board comparison is fair.

![Real images: input, label, float, KR260](img/real_overview.png)

### 9.3 Power (measured on the board)

Measured with the INA260 sensor on the K26 SOM's 5 V supply, which covers PS +
PL + DDR:

| State | SOM power |
|---|---|
| idle (bitstream loaded) | 3.70 W |
| CPU input step | 3.78 W |
| **accelerator running** | **4.35 W** (+0.64 W over idle) |
| energy per 512 × 512 inference | 4.35 W × 155.8 ms = **0.68 J** |

---

## 10. Comparison with PyTorch CPU and GPU

**Same work on every platform:**

1. One Cityscapes image (aachen_000005, 2048 × 1024) is decoded and resized to
   1024 × 512.
2. SegFormer-B0 runs on its two 512 × 512 halves.
3. The class maps are stitched.

**Measurement:**

- PyTorch: median of 20 runs after warm-up (`scripts/compare_platforms.py`).
- FPGA: measured on the board with checkpoint v0.16-phase5.7.

![One image on every platform with each platform's numbers](img/comparison_poster.png)

**Time, image to class map (ms):**

| Stage | PyTorch CPU (i5-12450HX, 8 threads) | PyTorch CUDA (RTX 2050 laptop) | KR260 FPGA (ours) |
|---|---|---|---|
| decode PNG + resize (PC) | 70.1 | 62.9 | 70.1 |
| normalise / input step | 2.9 | 2.9 (+1.2 copy to GPU) | 2 × 105.8 (A53) |
| **inference, 2 halves** | **291.2** | **38.6** | **311.6** |
| argmax, stitch | 1.1 | 0.8 | in the program + ~1 |
| **total** | **365** | **106** | **593** |

**Power and energy:**

| | PyTorch CPU | PyTorch CUDA | KR260 FPGA |
|---|---|---|---|
| precision | fp32 | fp32 | INT8 (INT32 accumulate) |
| power while running | CPU package 25.0 W | GPU 11.0 W + CPU package 27.1 W | **whole SOM 4.35 W** |
| **energy per image (inference)** | 7.3 J | 1.47 J | **1.35 J** |
| throughput | 6.9 halves/s | 51.8 halves/s | 6.4 halves/s |
| mIoU on this image | 64.5 % | 64.5 % | 58.3 % |

**What this shows:**

- **Speed:** our 36.6 GMAC/s INT8 accelerator runs SegFormer-B0 **as fast as eight
  laptop CPU threads**. It is 8× slower than a laptop GPU.
- **Power:** it uses **~6× less power than the CPU** and **~9× less than the GPU
  run (GPU + CPU)**.
- **Energy:** per image it is the **most efficient of the three** (1.35 J vs 1.47 J
  vs 7.3 J), and the whole board fits a ~5 W budget.
- **Bottleneck:** end to end the FPGA is held back by the A53's unoptimised input
  step (106 ms per half). That is the clearest next target, along with engine
  overlap.
- **Measurement scope:** laptop numbers exclude its RAM, board and screen, so the
  real gap is larger. The FPGA number is the whole SOM.

---

## 11. Live demo: selfie GUI

For the defense there is a live demo (`gui/`):

1. Take a photo with the webcam, or upload one, then press **Apply**.
2. The photo is centre-cropped to the model's 512 × 512 tile and run on:
   - PyTorch CPU;
   - PyTorch CUDA;
   - the KR260.
3. The page shows the three class maps side by side, each with:
   - the time of every stage;
   - FPS;
   - power while running and idle;
   - energy per inference;
   - pixel agreement with the CPU result.
4. A collage PNG can be downloaded.

How the board side works:

- The board runs a small **server mode** of the bare-metal app
  (`simple_test/src/demo_server.inc`). It loads the 141-layer program once, then
  serves images posted over JTAG.
- The JTAG transfer (~1 s per photo) is a debug link, so it is shown separately and
  not counted in the FPGA's time.
- Checked: Cityscapes tiles sent through this path came back bit-exact with the
  earlier board run.

```bash
cd ~/projects/segformer_major_project && HF_HOME=.venv/hf .venv-cuda/bin/python gui/selfie_app.py
```

Typical numbers on one 512 × 512 photo:

| | CPU | CUDA | FPGA |
|---|---|---|---|
| inference | 185 ms | 20.4 ms | 155.8 ms |
| power | CPU package (RAPL) | ~14 W GPU | 4.35 W SOM |
| energy | – | 0.30 J (GPU only) | 0.68 J |
| pixels equal to CPU | – | 100 % | ~99 % |

The model is the Cityscapes street-scene model: on a selfie it finds "person" and
labels the background with the nearest street class.

---

## 12. Progress by phase

Each phase ended working on the board, with a git tag.

| Phase | Tag | What was built | Board result |
|---|---|---|---|
| 0–1 | `v0.2-phase1` | block design, register IP, DataMover path, layer sequencer, multi-tile loop generator (load / compute / store overlapped), layer chaining, watchdog | 64 KB GELU from one start; 2,500 µs CPU-driven → 133 µs |
| 2 | `v0.3-phase2` | residual ADD, ARGMAX, descriptor RAM programmable at run time, register map v2 | residual block and class map from one start |
| 3 | `v0.4-phase3` | **two engines**, 16 URAM page banks, crossbar, page-state scheduler, performance counters, DataMover drain | two engines pipelined: 265 µs → 132 µs |
| 3.5 | `v0.5-phase3.5` | independent LOAD / STORE paths, 4 jobs in flight | every DDR-bound program 2–2.25× faster, 2.2 GB/s |
| 4.1 | `v0.6-phase4.1` | **16 × 16 INT8 matmul** unit, fused requant | bit-exact; up to 31.4 GMAC/s (at 142.857 MHz) |
| 4.2 | `v0.7-phase4.2` | PyTorch → INT8 export flow, first real SegFormer layer (FC1) | bit-exact vs integer ref, within 1 LSB of PyTorch |
| 4.3 | `v0.8-phase4.3` | **depthwise 3 × 3** unit with halos | real FC1 → DWCONV bit-exact |
| 4.4 | `v0.9-phase4.4` | pipelining, clock 100 → **142.857 MHz** | every program 1.4× faster |
| 5.1 | `v0.10-phase5.1` | **whole-model INT8 golden model**, decoder folding (−55 % MACs), quantisation study | Python reference |
| 5.2 | `v0.11-phase5.2` | **LayerNorm** and **LUT (GELU)** units | real stage-1 LN in 279 µs, bit-exact |
| 5.3 | `v0.12-phase5.3` | **fused attention** | real stage-1 attention (16,384 × 256) in 13.5 ms, bit-exact |
| 5.4 | `v0.13-phase5.4` | **CONV gather** (im2col by DataMover), **UPSAMPLE** | every SegFormer op now in hardware |
| 5.5 | `v0.14-phase5.5` | **compiler**, whole model as one 141-layer program | **full frame 214 ms, all layers bit-exact** |
| 5.6 | `v0.15-phase5.6` | evaluation on real Cityscapes images | **mIoU 63.2 %, board = INT8 on every pixel** |
| 5.7 | `v0.16-phase5.7` | double-buffered matmul weights, whole-row upsample, power measurement, CPU / GPU comparison | **155.8 ms (6.4 FPS), 4.35 W, 1.35 J / image** |
| demo | – | selfie GUI, board server mode | live 3-way comparison |

**Speed over the project** (same work, cycles on the board):

| Milestone | Result |
|---|---|
| CPU-driven per-tile runs → self-driving one start | 19× faster (64 KB GELU) |
| phase 3.5 data path | 2× faster |
| phase 4.4 clock | 1.4× faster |
| full frame: phase 5.5 → 5.7 | 214 → 155.8 ms |

---

## 13. Problems met and how they were solved

| Problem | Fix |
|---|---|
| Vivado's AXI4-Lite template could pair write data with the wrong address | rewrote the write channel (AW and W accepted in any order) |
| GIC interrupt never arrived | the SDT flow gives the SPI number (89); the GIC needs **SPI + 32 = 121**, level-high |
| One shared buffer port stopped two engines working in parallel | 16 independent URAM page banks + crossbar |
| LOAD and STORE serialised through a loopback FIFO | split into independent MM2S / S2MM paths: 2× faster |
| Timing failures at 142.857 MHz (up to −1.28 ns after attention) | pipelined crossbar, split output stages, compare tree for the row max: WNS +0.419 ns |
| Score matrix of attention would cost 16 MB of DDR traffic per block | fused ATTN op, scores in a local buffer |
| The 7 × 7 RGB patch embedding has 21-byte rows (not DataMover-aligned) | the CPU im2cols the input while it normalises |
| Old FSBL kept the PL at 100 MHz after the clock change | regenerate the platform and FSBL from the new XSA (`scripts/update_platform.py`) |
| Data left in DDR across a reset gave scattered wrong bits | always reload data; boot script clears all blob magic words |
| Synthetic test images suggested poor INT8 accuracy (74.6 % agreement) | real images showed 98.8 %: synthetic scenes have many near-tie pixels |
| Matmul idle ~50 % on small token tiles | double-buffered weight banks (phase 5.7) |

---

## 14. Remaining work

| Area | Plan | Expected gain |
|---|---|---|
| **Engine overlap** | engine 0's ~38 ms (LayerNorm, GELU, ADD, upsample) runs beside engine 1 with CONCURRENT / KEEP_ON_CHIP, already proven on the board for FC1 → GELU and ln2 → FC1 | ~155 → ~120 ms |
| **Decoder** | fuse the decoder sums and ReLU into the upsample (4 MB passes today) | ~10 ms |
| **Attention** | overlap softmax with the next tile's scoring | part of 37 ms |
| **CPU input step** | NEON / multi-core A53, or move it into the PL; overlap with the previous frame | 106 ms off the end-to-end time |
| **Bigger array / clock** | ~540 DSP and 32 URAM still free: a 32 × 16 array, resident weights in URAM, a faster engine clock domain | towards 10+ FPS |
| **Evaluation** | the official 500-image Cityscapes val set (needs the account) | unbiased mIoU |
| **Deployment** | Linux + UIO driver, camera input instead of JTAG | real-time demo without a PC |
| **Larger SegFormers (B1+)** | head size 64 in ATTN, LayerNorm for 512 channels, longer programs (bigger descriptor RAM or program segments) | same architecture, ~2× work for B1 |

---

## 15. Repository map and where to read more

| Path | What |
|---|---|
| `rtl/` | our Verilog: control unit (`seg_accel_seq.v`, `seg_accel_loopgen.v`, `seg_accel_page_table.v`, `seg_accel_dm_cmd.v`), memory (`seg_accel_page_mem.v`, `seg_accel_router_b.v`), engines (`seg_accel_engine.v`, `seg_accel_engine_mm.v`, `seg_accel_mm.v`, `seg_accel_dw.v`, `seg_accel_ln.v`, `seg_accel_up.v`), ROMs |
| `ip_repo/seg_accel_regs_1_0/` | the register IP |
| `scripts/` | INT8 model (`seg_int8.py`, `int_ops.py`), compiler (`seg_program.py`), evaluation (`eval_real.py`), comparison (`compare_platforms.py`), builds (`build_lowmem.tcl`), board loading (`run_board.tcl`) |
| `sim/` | testbenches (`run_all.sh` runs them all) |
| `simple_test/` | bare-metal board test (31 groups) and demo server |
| `accel_demo/` | driver (`seg_accel.h/.c`) and demo |
| `gui/` | selfie demo |
| `checkpoints/v0.16-phase5.7/` | ready-to-run bitstream, XSA, FSBL, apps |

Detailed documents:

- [ARCHITECTURE.md](ARCHITECTURE.md): every block, register, descriptor field and op.
- [PHASE3_RESULTS.md](PHASE3_RESULTS.md), [PHASE4_RESULTS.md](PHASE4_RESULTS.md),
  [PHASE5_RESULTS.md](PHASE5_RESULTS.md): measurements per phase.
- [ROADMAP.md](ROADMAP.md): the phased plan with checkboxes.
- [BUILD_AND_TEST.md](BUILD_AND_TEST.md): how to simulate, build, and run on the board.
- Diagrams: [control unit](svg/control_unit.svg), [data mover](svg/data_mover.svg),
  [engines](svg/engine.svg), [run timeline](svg/run_sequence.svg),
  [SegFormer frame](svg/segformer_frame.svg).
