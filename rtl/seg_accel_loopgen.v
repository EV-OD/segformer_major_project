// Tile / Loop Generator (ARCHITECTURE.md §6.2).
//
// One layer descriptor = a tensor of H x W x C bytes (row stride W * C in DDR)
// processed in tiles of tile_h x tile_w x tile_c, by three FSMs that run at the
// same time and only synchronise through the Page Table states:
//
//   load    : tile t  DDR -> act page (in_page_base + t%2)      EMPTY -> LOADING (-> READY on dm_done)
//   compute : tile t  in page -> engine -> out page             READY -> IN_USE -> EMPTY, out EMPTY -> DIRTY
//   store   : tile t  out page (out_page_base + t%2) -> DDR     DIRTY -> STORING (-> EMPTY on dm_done)
//
// so LOAD of tile n+1 and STORE of tile n-1 overlap COMPUTE of tile n
// (ping-pong pages). Input and output keep the same H x W x C layout in DDR.
//
// Descriptor flags [15:8]:
//   [0] LAST          last layer of the program (layer_seq)
//   [2] KEEP_ON_CHIP  no STORE; the output page is left READY for the next layer
//   [3] IN_FROM_PAGE  no LOAD; the input is already READY in page in_page_base
//   [4] IN_BASE_OUT   LOAD from OUT_ADDR + in_off instead of FRAME_ADDR + in_off
//   [1] IN2_BASE_OUT  second input (ADD) from OUT_ADDR instead of FRAME_ADDR
// Page ids 0-15 are separate 32 KB banks (page_mem), so any page can be any
// layer's input or output. Phase 3: there is one loop_gen per engine ("lane");
// layer_seq starts a lane with the descriptor of a layer for its engine.
// KEEP_ON_CHIP / IN_FROM_PAGE also work on multi-tile layers: the producer
// leaves tile t READY in out page + t%2, the consumer (another lane, running
// at the same time) computes it and sets the page EMPTY, which lets the
// producer write tile t+2 there. A producer without a running consumer stops
// at tile 2 until the watchdog ends the run.
// abort (from layer_seq, when the other lane failed) stops all FSMs without
// done / err.
//
// Two-input layers (engine op ADD): the second operand of each tile is loaded
// from (FRAME_ADDR or OUT_ADDR) + in2_off (descriptor [95:80], 4 KB units) into
// page in2_page (+ t%2) and read by the engine through its w port; in2_page is
// descriptor [159:156], 0 = page 12 (the phase 2 default).
// Output channels come from C_out (descriptor [79:64]); ARGMAX writes 1 byte per
// pixel, so its store side uses C_out = 1 while the load side uses C_in.
//
// MATMUL (type 0x20, phase 4, engine 1's matmul unit): tokens = pixels of the
// H x W grid, C_in -> C_out channels, weights at WEIGHT_BASE + w_off in the
// blocked layout of seg_accel_mm.v (scripts/mm_ref.py). Tiles are bands of
// tile_h full rows (tile_w = W), T = tile_h * W <= 256 tokens. tile_c = output
// channels per weight chunk (one chunk fits a 32 KB page: tile_c * (C_in + 6)
// bytes); [87:80] zp and [92:88] S of the requant. Loop:
//   for each chunk c (C_out / tile_c):  LOAD weights -> page in2_page + c%2
//     for each tile: LOAD tokens -> in page, MATMUL -> out page (T x tile_c),
//                    STORE rows of tile_c bytes, DDR stride C_out
// so the activations are read once per chunk and the weights once per layer.
// KEEP_ON_CHIP / IN_FROM_PAGE need a single chunk (tile_c = C_out).
//
// DWCONV (type 0x15, phase 4.3, engine 1's depthwise unit): 3 x 3, padding 1,
// C channels (tile_c = C_in = C_out), tiles of tile_h x tile_w pixels. The
// weights (15 * C bytes, scripts/mm_ref.py pack_dw_weights) are loaded once into
// in2_page. Each tile is loaded as its frame of (tile_h + 2) x (tile_w + 2)
// pixels, clipped to the image (the LOAD writes the clipped rows with the
// frame's row pitch); the engine masks the frame pixels outside the image.
// [87:80] zp, [92:88] S. Not IN_FROM_PAGE (the input needs halos); KEEP_ON_CHIP
// works (e.g. DWCONV pipelined into GELU on engine 0, as in a Mix-FFN).
//
// LAYERNORM (type 0x16) and LUT (type 0x17), phase 5.2, engine 0: element-wise
// tiling (tokens of C = C_in channels; LAYERNORM needs tile_c = C_in = C_out,
// C_in a multiple of 16 and <= 256) plus a parameter block at WEIGHT_BASE +
// w_off, loaded once into in2_page (0 = page 12) like DWCONV's weights:
// LAYERNORM 16 + 6 * C_in bytes (eps_q word, then bias / M per 16 channels),
// LUT 256 bytes. [92:88] S and [87:80] zp of LAYERNORM. The engine gets
// eng_arg[8] = 1 on the first tile only (load the parameters into the engine).
//
// ATTN (type 0x21, phase 5.3, engine 1's matmul unit in ATTN mode): attention of
// N = H x W query tokens against M = tile_c keys (multiple of 16, <= 256), heads of
// 32 channels, C = C_in = C_out. Q at in_off (C channels per token), K at in2_off
// (4 KB units, [95:80]; IN2_BASE_OUT selects OUT_ADDR) with V right after it
// (M x C bytes later), ctx to out_off. Tiles of T = tile_h * W tokens (full rows,
// T * M / 16 <= 1024; e.g. H = N / 64, W = 64, tile_h = 1). Per head h (a chunk of
// 32 channels): LOAD K_h and V_h as one 2D transfer of 2M rows of 32 bytes (stride
// C) into in2_page (+ h%2) and the head's 272-byte parameter block (WEIGHT_BASE +
// w_off + 272 h, scripts/int_ops.py pack_attn_params) to word 1024 of that page;
// then per tile LOAD Q_h (T rows of 32 bytes), ATTN, STORE ctx_h (T rows of 32 bytes,
// stride C). The engine gets eng_arg = {first tile of the head [8], M / 16 [7:0]}.
// Not KEEP_ON_CHIP / IN_FROM_PAGE.
//
// CONV (type 0x22, phase 5.4): a k x k convolution with stride s and padding p
// (0 or 1, top / left only) as MATMUL on an im2col gather. H x W = output grid,
// C_in = K = k*k*C (token = patch, order ky, kx, c), tile_w = C (input channels),
// [83:80] k, [87:84] s, flags[6] = p; input H*s x W*s x C at in_off. Per tile and
// output row and ky, the LOAD gathers the row's patches as one 2D command: W - p
// rows of k*C bytes, DDR stride s*C (windows overlap), page stride K; with p = 1
// the first token's padded column is filled from 512 zero bytes at WEIGHT_BASE +
// w_off, the top row's ky = 0 likewise (DDR stride 0). Weights (as MATMUL) at
// w_off + 512. Every command of a tile but the last is a quiet LOAD (dm_op 3), so
// the page turns READY once all of it has landed. Then the engine runs MATMUL.
// SR conv = kernel = stride, p = 0 (space-to-depth + matmul); patch embeddings of
// stages 2-4 = 3 x 3, s 2, p 1. A weight chunk of more than 32 KB (K = 2048: 16
// channels x 2054 bytes) uses in2_page and in2_page + 1 (one chunk at a time).
//
// UPSAMPLE (type 0x18, phase 5.4, engine 0): bilinear x f (f = [87:80] = 2, 4, 8,
// align_corners = False). H x W x C = input, tile_w = W * f, tile_h = output rows
// per tile (a multiple of f), tile_c = channels per chunk (chunk loop as MATMUL,
// no weights). Per tile the LOAD brings the input rows the tile needs (clipped),
// tile_c bytes per pixel; the engine gets eng_arg = {first output row [31:22],
// H - 1 [21:14], W [13:6], tile_c / 16 - 1 [5:2], log2 f [1:0]}, eng_len = rows.
//
// Errors (err_src / err_code): 0x02/0x02 Data Mover, 0x03/0x03 engine,
// 0x04/0x04 watchdog (layer longer than wdt_limit, or WDT_CYCLES if 0),
// 0x04/0x05 bad descriptor.
`timescale 1ns / 1ps

module seg_accel_loopgen #(
    parameter integer WDT_CYCLES = 16777215     // ~168 ms at 100 MHz
) (
    (* X_INTERFACE_INFO = "xilinx.com:signal:clock:1.0 clk CLK" *)
    (* X_INTERFACE_PARAMETER = "ASSOCIATED_RESET rst" *)
    input  wire         clk,
    (* X_INTERFACE_INFO = "xilinx.com:signal:reset:1.0 rst RST" *)
    (* X_INTERFACE_PARAMETER = "POLARITY ACTIVE_HIGH" *)
    input  wire         rst,

    input  wire         start,
    input  wire         abort,
    input  wire [255:0] desc,
    input  wire [63:0]  frame_addr,
    input  wire [63:0]  out_addr,
    input  wire [63:0]  weight_base,
    input  wire [31:0]  wdt_limit,      // from seg_accel_regs WDT_LIMIT; 0 = WDT_CYCLES
    output reg          done,
    output reg          err,
    output reg  [7:0]   err_code,
    output reg  [7:0]   err_src,

    // Data Mover command (§7.3)
    output reg          dm_valid,
    input  wire         dm_ready,
    output reg  [1:0]   dm_op,
    output reg  [39:0]  dm_ddr_addr,
    output reg  [3:0]   dm_page,
    output reg  [15:0]  dm_buf_addr,
    output reg  [3:0]   dm_src_page,
    output reg  [15:0]  dm_rows,
    output reg  [15:0]  dm_row_len,
    output reg  [31:0]  dm_ddr_stride,
    output reg  [15:0]  dm_buf_stride,
    input  wire         dm_err,

    // Compute Engine (§7.5)
    output reg          eng_start,
    output reg  [7:0]   eng_op,
    output reg  [31:0]  eng_arg,
    output reg  [3:0]   eng_in_page,
    output reg  [3:0]   eng_in2_page,
    output reg  [3:0]   eng_out_page,
    output reg  [15:0]  eng_len,
    input  wire         eng_busy,
    input  wire         eng_done,
    input  wire         eng_err,

    // Page Table (§7.6)
    output reg          pt_set_valid,
    output reg  [3:0]   pt_set_page,
    output reg  [2:0]   pt_set_state,
    input  wire [47:0]  pt_state
);

    localparam [1:0] OP_LOAD = 2'd0, OP_STORE = 2'd1;
    localparam [7:0] OP_ADD = 8'h13, OP_MATMUL = 8'h20, OP_ATTN = 8'h21, OP_DWCONV = 8'h15, OP_LN = 8'h16, OP_LUT = 8'h17,
                     OP_CONV = 8'h22, OP_UP = 8'h18;
    localparam [1:0] OP_LOADQ = 2'd3;            // quiet LOAD (dm_cmd: no dm_done)
    localparam [2:0] PG_EMPTY = 3'd0, PG_LOADING = 3'd1, PG_READY = 3'd2,
                     PG_IN_USE = 3'd3, PG_DIRTY = 3'd4, PG_STORING = 3'd5;
    localparam [7:0] SRC_MOVER = 8'h02, SRC_ENGINE = 8'h03, SRC_LOOPGEN = 8'h04;
    localparam [7:0] ERR_DM = 8'h02, ERR_ENG = 8'h03, ERR_TIMEOUT = 8'h04, ERR_BAD_DESC = 8'h05;

    // descriptor fields (§6.3), from the copy latched at start (desc_q)
    reg  [255:0] desc_q;
    wire [7:0]  d_type     = desc_q[7:0];
    wire [7:0]  d_flags    = desc_q[15:8];
    wire [15:0] d_H        = desc_q[31:16];
    wire [15:0] d_W        = desc_q[47:32];
    wire [15:0] d_C_in     = desc_q[63:48];
    wire [15:0] d_C_out    = desc_q[79:64];
    wire [15:0] d_in2_4k   = desc_q[95:80];      // ADD: second input offset in 4 KB units
    wire [15:0] d_tile_h   = desc_q[111:96];
    wire [15:0] d_tile_w   = desc_q[127:112];
    wire [15:0] d_tile_c   = desc_q[143:128];
    wire [3:0]  d_in_page  = desc_q[147:144];
    wire [3:0]  d_out_page = desc_q[155:152];
    wire [31:0] d_in_off   = desc_q[191:160];
    wire [31:0] d_w_off    = desc_q[223:192];
    wire [31:0] d_out_off  = desc_q[255:224];
    wire [3:0]  d_in2_page = desc_q[159:156];  // ADD second input page; 0 = 12 (default)

    function [2:0]  st_of(input [3:0] p);      st_of = pt_state[p*3 +: 3];           endfunction

    // ------------------------------------------------------------------
    // layer parameters, latched at start
    // ------------------------------------------------------------------
    reg         running;
    reg  [7:0]  op;
    reg  [31:0] arg;
    reg         keep, in_pg, two_in;
    reg  [15:0] H, W, tile_h, tile_w, row_len, len_words, st_row_len;
    reg  [31:0] stride, tile_row_step, st_stride, st_tile_row_step, wdt_max;
    reg  [39:0] in_base, in2_base, out_base;
    reg  [3:0]  in_pg0, out_pg0, in2_pg0;
    reg         single;
    reg  [31:0] wdt;

    // MATMUL
    reg         mm, wsingle;                    // matmul layer; one weight chunk only
    reg  [15:0] mm_T, C_out, tile_cc, chunk_bytes, st_rows;
    reg  [15:0] ld_coff, cp_coff, st_coff;      // output-channel offset of the chunk
    reg         ld_cpar, cp_cpar, ld_wneed;
    reg  [39:0] ld_waddr;
    reg  [15:0] ld_dm_rows, ld_dm_len, ld_dm_baddr, ld_dm_bstride;
    reg  [31:0] ld_dm_stride;
    // DWCONV
    reg         dw;
    reg  [15:0] dw_fwc, dw_c;                   // frame row bytes (tile_w + 2) * C, C
    // LAYERNORM / LUT: element-wise layer with a parameter block
    reg         pl;
    // ATTN: runs the MATMUL chunk loop (mm = 1), heads = chunks of 32 channels
    reg         at, at_ws;                      // ATTN layer; second LOAD (parameters) of a head
    reg  [15:0] at_m, C_in_q;                   // keys, channels
    // CONV: MATMUL (mm = 1) on an im2col gather; two-page weight chunks
    reg         cv, big, ld_dm_q;
    reg  [3:0]  cv_k, cv_s;
    reg         cv_p;
    reg  [15:0] cv_c, cv_kc, cv_K, cv_wk;       // C, k*C, k*k*C, page bytes per output row
    reg  [31:0] cv_rs, cv_sc, cv_srs;           // input row stride, s*C, s * row stride
    reg  [39:0] cv_zero, cv_base0, cv_trow;     // zero bytes; row (-p) of the image; first row of the tile
    reg  [39:0] g_row0, g_raddr;                // gather: input row oy*s - p, row of ky
    reg  [15:0] g_r, g_bb, g_bk;                // output row in the tile, its page byte base, + ky*k*C
    reg  [3:0]  g_ky;
    reg  [1:0]  g_pt;                           // part: 0 left zero, 1 left data, 2 main
    // UPSAMPLE: chunk loop without weights
    reg         up;
    reg  [1:0]  up_lf, up_w;
    reg  [7:0]  up_hin1, up_win;
    reg  [15:0] up_ylo, up_yhi, up_rows;
    reg  [39:0] up_off;
    wire        ck = mm || up;                  // layer with a channel-chunk loop
    wire        wl = mm || dw || pl;            // layer with weights / parameters from WEIGHT_BASE

    // ------------------------------------------------------------------
    // shared resources: Page Table set port and Data Mover command port
    // ------------------------------------------------------------------
    // page-state requests (one per FSM; compute may need two in a row)
    reg        ld_ps_v, cp_ps_v, st_ps_v;
    reg [3:0]  ld_ps_pg, cp_ps_pg, st_ps_pg;
    reg [2:0]  ld_ps_st, cp_ps_st, st_ps_st;

    // Data Mover requests
    reg        ld_dm_v, st_dm_v;
    reg [39:0] ld_dm_addr, st_dm_addr;
    reg [3:0]  ld_dm_pg, st_dm_pg;
    reg        dm_owner_st;            // which FSM owns the command in flight on dm_valid

    // ------------------------------------------------------------------
    // the three FSMs
    // ------------------------------------------------------------------
    localparam [4:0] F_IDLE = 5'd0, F_WAIT = 5'd1, F_SET = 5'd2, F_GO = 5'd3,
                     F_BUSY = 5'd4, F_REL_IN = 5'd5, F_REL_OUT = 5'd6, F_FIN = 5'd7,
                     F_W2 = 5'd8, F_S2 = 5'd9, F_G2 = 5'd10, F_REL_IN2 = 5'd11,
                     F_WW = 5'd12, F_WS = 5'd13, F_WG = 5'd14,          // MATMUL weight chunk load
                     F_GC = 5'd15, F_GG = 5'd16;                        // CONV gather command / accepted

    reg [4:0]  ld_s, cp_s, st_s;
    reg [15:0] ld_t, cp_t, st_t;            // tile index
    reg [15:0] ld_r, ld_c, cp_r, cp_c, st_r, st_c;   // tile row / column start (pixels)
    reg [39:0] ld_row, ld_addr, st_row, st_addr;
    reg [3:0]  st_last_pg;

    wire [3:0] ld_pg  = in_pg0  + (single ? 4'd0 : {3'd0, ld_t[0]});
    wire [3:0] cp_in  = in_pg0  + (single ? 4'd0 : {3'd0, cp_t[0]});
    wire [3:0] cp_out = out_pg0 + (single ? 4'd0 : {3'd0, cp_t[0]});
    wire [3:0] st_pg  = out_pg0 + (single ? 4'd0 : {3'd0, st_t[0]});
    wire [3:0] ld_pg2 = in2_pg0 + (single ? 4'd0 : {3'd0, ld_t[0]});   // ADD second input
    wire [3:0] ld_wpg = in2_pg0 + (wsingle ? 4'd0 : {3'd0, ld_cpar});  // MATMUL weight chunk
    wire [3:0] cp_wpg = in2_pg0 + (wsingle ? 4'd0 : {3'd0, cp_cpar});
    wire [3:0] cp_in2 = wl ? cp_wpg : in2_pg0 + (single ? 4'd0 : {3'd0, cp_t[0]});
    wire [39:0] ld_addr2 = in2_base + (ld_addr - in_base);           // same tile offset

    // next tile position: along W, then the next tile row
    wire ld_last_col = (ld_c + tile_w >= W);
    wire st_last_col = (st_c + tile_w >= W);
    wire cp_last_col = (cp_c + tile_w >= W);
    wire ld_last     = ld_last_col && (ld_r + tile_h >= H);
    wire cp_last     = cp_last_col && (cp_r + tile_h >= H);
    wire st_last     = st_last_col && (st_r + tile_h >= H);

    // MATMUL: *_last = last tile of the chunk; the layer ends after the last chunk
    wire ld_clast = ld_coff + tile_cc >= C_out;
    wire cp_clast = cp_coff + tile_cc >= C_out;
    wire st_clast = st_coff + tile_cc >= C_out;
    wire ld_end   = ld_last && (!ck || ld_clast);
    wire cp_end   = cp_last && (!ck || cp_clast);
    wire st_end   = st_last && (!ck || st_clast);

    // UPSAMPLE: input rows of the tile at ld_r (two register stages; F_SET waits for up_w)
    wire [16:0] up_n0 = {ld_r, 1'b1};                                 // 2 * oy + 1
    wire [16:0] up_n1 = {ld_r + tile_h - 16'd1, 1'b1};
    wire [16:0] up_f  = 17'd1 << up_lf;
    wire [15:0] up_y0 = (up_n0 > up_f) ? (up_n0 - up_f) >> ({1'b0, up_lf} + 3'd1) : 16'd0;
    wire [15:0] up_y1 = ((up_n1 > up_f) ? (up_n1 - up_f) >> ({1'b0, up_lf} + 3'd1) : 16'd0) + 16'd1;

    wire layer_end = running && ld_s == F_FIN && cp_s == F_FIN && st_s == F_FIN;

    // DWCONV: tile at the image edge -> that side of its frame is padding
    wire ld_top = ld_r == 16'd0, ld_bot = ld_r + tile_h >= H, ld_lft = ld_c == 16'd0, ld_rgt = ld_c + tile_w >= W;
    wire cp_top = cp_r == 16'd0, cp_bot = cp_r + tile_h >= H, cp_lft = cp_c == 16'd0, cp_rgt = cp_c + tile_w >= W;

    // descriptor checks at start
    // Start takes 4 cycles (phase 3.5: this used to be one cycle of chained
    // multipliers and compares, the critical path of the design):
    //   pend 1: latch desc_q   pend 2: W*C, tile_w*C   pend 3: tile_h*(...)   then check + start
    reg  [1:0]  pend;
    reg  [15:0] out_c_q;
    reg  [31:0] wc_in_q, wc_out_q, twc_q, twc_out_q;              // stage 2
    reg  [31:0] tile_bytes_q, out_bytes_q, step_in_q, step_out_q; // stage 3
    reg  [31:0] mm_T_q, chunk_q, mm_out_q;                        // MATMUL: stage 2, 2, 3
    reg  [31:0] dw_fwc_q, dw_w_q, dw_frame_q;                     // DWCONV: stage 2, 2, 3
    reg  [31:0] cv_kc_q, cv_ws_q, cv_rs_q, cv_kk_q, cv_sc_q;      // CONV: stage 2, 2, 3, 3, 2
    reg  [31:0] up_wtc_q, up_in_q, up_str_q;                      // UPSAMPLE: stage 2, 3, 2
    wire        d_mm         = d_type == OP_MATMUL;
    wire        d_dw         = d_type == OP_DWCONV;
    wire        d_ln         = d_type == OP_LN;
    wire        d_at         = d_type == OP_ATTN;
    wire        d_pl         = d_ln || d_type == OP_LUT;
    wire        d_cv         = d_type == OP_CONV;
    wire        d_up         = d_type == OP_UP;
    wire [3:0]  d_k          = d_in2_4k[3:0];             // CONV kernel
    wire [3:0]  d_s          = d_in2_4k[7:4];             // CONV stride
    wire [1:0]  d_ls         = d_s[3] ? 2'd3 : d_s[2] ? 2'd2 : d_s[1] ? 2'd1 : 2'd0;
    wire [1:0]  d_lf         = d_in2_4k[7:0] == 8'd8 ? 2'd3 : d_in2_4k[7:0] == 8'd4 ? 2'd2 : 2'd1;   // UPSAMPLE log2 f
    wire [15:0] out_c_w      = (d_C_out == 16'd0) ? d_C_in : d_C_out;
    wire        single_w     = (d_tile_h == d_H) && (d_tile_w == d_W);
    wire        bad_ew       = (d_tile_h == 16'd0) || (d_tile_w == 16'd0) || (d_tile_c == 16'd0) ||
                               (tile_bytes_q > 32'd32768) || (tile_bytes_q[3:0] != 4'd0) ||
                               (out_bytes_q  > 32'd32768) || (out_bytes_q[3:0]  != 4'd0) ||
                               (twc_out_q[3:0] != 4'd0);
    // MATMUL: full-width bands, channels in multiples of 16, every page <= 32 KB, T <= 256
    wire        mm_one_chunk = d_tile_c == d_C_out;
    wire        bad_mm       = (d_tile_h == 16'd0) || (d_tile_w != d_W) || (d_C_in == 16'd0) ||
                               (d_C_in[3:0] != 4'd0) || (d_C_in > 16'd4080) || (d_tile_c == 16'd0) ||
                               (d_tile_c[3:0] != 4'd0) || (d_C_out[3:0] != 4'd0) || (d_tile_c > d_C_out) ||
                               (mm_T_q > 32'd256) || (step_in_q > 32'd32768) || (mm_out_q > 32'd32768) ||
                               (chunk_q > 32'd65520) || ((d_flags[2] || d_flags[3]) && !mm_one_chunk);
    // DWCONV: channels in multiples of 16, frame (tile + halo) and weights <= 32 KB
    wire        bad_dw       = (d_tile_h == 16'd0) || (d_tile_w == 16'd0) || (d_tile_h > 16'd255) ||
                               (d_tile_w > 16'd254) || (d_C_in == 16'd0) || (d_C_in[3:0] != 4'd0) ||
                               (d_C_in > 16'd2048) || (d_tile_c != d_C_in) || (out_c_w != d_C_in) ||
                               (tile_bytes_q > 32'd32768) || (dw_frame_q > 32'd32768) ||
                               (dw_w_q > 32'd32768) || d_flags[3];             // input needs halos: not IN_FROM_PAGE
    // LAYERNORM: whole tokens per tile, C <= 256 (16 words)
    wire        bad_ln       = bad_ew || (d_tile_c != d_C_in) || (out_c_w != d_C_in) || (d_C_in == 16'd0) ||
                               (d_C_in[3:0] != 4'd0) || (d_C_in > 16'd256);
    // ATTN: heads of 32 channels, full-row tiles of T <= 256 tokens, T * M / 16 <= 1024
    wire        bad_at       = (d_tile_h == 16'd0) || (d_tile_w != d_W) || (d_C_in == 16'd0) ||
                               (d_C_in[4:0] != 5'd0) || (d_C_in > 16'd4064) || (out_c_w != d_C_in) ||
                               (d_tile_c == 16'd0) || (d_tile_c[3:0] != 4'd0) || (d_tile_c > 16'd256) ||
                               (mm_T_q > 32'd256) || (mm_out_q > 32'd16384) || d_flags[2] || d_flags[3];
    // CONV: MATMUL checks with tile_w = C, plus kernel / stride / padding
    wire        bad_cv       = (d_tile_h == 16'd0) || (d_C_in == 16'd0) || (d_C_in[3:0] != 4'd0) || (d_C_in > 16'd4080) ||
                               (d_tile_c == 16'd0) || (d_tile_c[3:0] != 4'd0) || (d_C_out[3:0] != 4'd0) ||
                               (d_tile_c > d_C_out) || (mm_T_q > 32'd256) || (step_in_q > 32'd32768) ||
                               (mm_out_q > 32'd32768) || (chunk_q > 32'd65520) || d_flags[3] ||
                               (d_flags[2] && !mm_one_chunk) || (d_k == 4'd0) || (d_k > 4'd8) ||
                               !(d_s == 4'd1 || d_s == 4'd2 || d_s == 4'd4 || d_s == 4'd8) ||
                               (d_tile_w == 16'd0) || (d_tile_w[3:0] != 4'd0) || (cv_kk_q != {16'd0, d_C_in}) ||
                               (d_flags[6] && (cv_kc_q > 32'd512 || d_W < 16'd2 || d_k < 4'd2));
    // UPSAMPLE: f = 2, 4, 8; tiles of whole output rows (multiple of f), chunks of 16k channels
    wire        bad_up       = !(d_in2_4k[7:0] == 8'd2 || d_in2_4k[7:0] == 8'd4 || d_in2_4k[7:0] == 8'd8) ||
                               (d_tile_h == 16'd0) || (d_tile_h & ((16'd1 << d_lf) - 16'd1)) != 16'd0 ||
                               (d_tile_w != (d_W << d_lf)) || (d_W == 16'd0) || (d_W > 16'd255) ||
                               (d_H == 16'd0) || (d_H > 16'd256) || (d_C_in[3:0] != 4'd0) || (out_c_w != d_C_in) ||
                               (d_tile_c == 16'd0) || (d_tile_c[3:0] != 4'd0) || (d_tile_c > 16'd256) ||
                               (tile_bytes_q > 32'd32768) || (up_in_q > 32'd32768) || d_flags[2] || d_flags[3];
    wire        bad_desc     = d_mm ? bad_mm : d_at ? bad_at : d_cv ? bad_cv : d_up ? bad_up : d_dw ? bad_dw :
                               d_ln ? bad_ln : bad_ew;

    reg fail;           // stop all FSMs this cycle
    reg [7:0] fail_src, fail_code;

    always @(*) begin
        fail = 1'b0; fail_src = 8'd0; fail_code = 8'd0;
        if (running) begin
            if (dm_err)            begin fail = 1'b1; fail_src = SRC_MOVER;   fail_code = ERR_DM;      end
            else if (eng_err)      begin fail = 1'b1; fail_src = SRC_ENGINE;  fail_code = ERR_ENG;     end
            else if (wdt >= wdt_max) begin fail = 1'b1; fail_src = SRC_LOOPGEN; fail_code = ERR_TIMEOUT; end
        end
    end

    always @(posedge clk) begin
        if (rst) begin
            running <= 1'b0;
            done <= 1'b0; err <= 1'b0; err_code <= 8'd0; err_src <= 8'd0;
            dm_valid <= 1'b0; dm_op <= OP_LOAD; dm_ddr_addr <= 40'd0; dm_page <= 4'd0;
            dm_buf_addr <= 16'd0; dm_src_page <= 4'd0; dm_rows <= 16'd0; dm_row_len <= 16'd0;
            dm_ddr_stride <= 32'd0; dm_buf_stride <= 16'd0; dm_owner_st <= 1'b0;
            eng_start <= 1'b0; eng_op <= 8'd0; eng_arg <= 32'd0; eng_in_page <= 4'd0;
            eng_in2_page <= 4'd0; eng_out_page <= 4'd0; eng_len <= 16'd0;
            pt_set_valid <= 1'b0; pt_set_page <= 4'd0; pt_set_state <= PG_EMPTY;
            ld_ps_v <= 1'b0; cp_ps_v <= 1'b0; st_ps_v <= 1'b0;
            ld_ps_pg <= 4'd0; cp_ps_pg <= 4'd0; st_ps_pg <= 4'd0;
            ld_ps_st <= 3'd0; cp_ps_st <= 3'd0; st_ps_st <= 3'd0;
            ld_dm_v <= 1'b0; st_dm_v <= 1'b0; ld_dm_addr <= 40'd0; st_dm_addr <= 40'd0;
            ld_dm_pg <= 4'd0; st_dm_pg <= 4'd0;
            ld_s <= F_IDLE; cp_s <= F_IDLE; st_s <= F_IDLE;
            ld_t <= 16'd0; cp_t <= 16'd0; st_t <= 16'd0;
            ld_r <= 16'd0; ld_c <= 16'd0; cp_r <= 16'd0; cp_c <= 16'd0; st_r <= 16'd0; st_c <= 16'd0;
            ld_row <= 40'd0; ld_addr <= 40'd0; st_row <= 40'd0; st_addr <= 40'd0;
            st_last_pg <= 4'd0;
            op <= 8'd0; arg <= 32'd0; keep <= 1'b0; in_pg <= 1'b0; two_in <= 1'b0;
            H <= 16'd0; W <= 16'd0; tile_h <= 16'd0; tile_w <= 16'd0; row_len <= 16'd0; len_words <= 16'd0;
            st_row_len <= 16'd0; st_stride <= 32'd0; st_tile_row_step <= 32'd0; wdt_max <= 32'd0;
            stride <= 32'd0; tile_row_step <= 32'd0; in_base <= 40'd0; in2_base <= 40'd0; out_base <= 40'd0;
            in_pg0 <= 4'd0; out_pg0 <= 4'd0; in2_pg0 <= 4'd12; single <= 1'b0; wdt <= 32'd0;
            desc_q <= 256'd0; pend <= 2'd0; out_c_q <= 16'd0;
            mm <= 1'b0; wsingle <= 1'b1; mm_T <= 16'd0; C_out <= 16'd0; tile_cc <= 16'd0; chunk_bytes <= 16'd0;
            st_rows <= 16'd0; ld_coff <= 16'd0; cp_coff <= 16'd0; st_coff <= 16'd0;
            ld_cpar <= 1'b0; cp_cpar <= 1'b0; ld_wneed <= 1'b0; ld_waddr <= 40'd0;
            ld_dm_rows <= 16'd0; ld_dm_len <= 16'd0; ld_dm_stride <= 32'd0; ld_dm_baddr <= 16'd0; ld_dm_bstride <= 16'd0;
            pl <= 1'b0; at <= 1'b0; at_ws <= 1'b0; at_m <= 16'd0; C_in_q <= 16'd0;
            cv <= 1'b0; big <= 1'b0; ld_dm_q <= 1'b0; up <= 1'b0; up_w <= 2'd0;
            dw <= 1'b0; dw_fwc <= 16'd0; dw_c <= 16'd0; dw_fwc_q <= 32'd0; dw_w_q <= 32'd0; dw_frame_q <= 32'd0;
            mm_T_q <= 32'd0; chunk_q <= 32'd0; mm_out_q <= 32'd0;
            wc_in_q <= 32'd0; wc_out_q <= 32'd0; twc_q <= 32'd0; twc_out_q <= 32'd0;
            tile_bytes_q <= 32'd0; out_bytes_q <= 32'd0; step_in_q <= 32'd0; step_out_q <= 32'd0;
        end else begin
            done      <= 1'b0;
            err       <= 1'b0;
            eng_start <= 1'b0;

            // ---------- page-state set port: compute > store > load ----------
            pt_set_valid <= 1'b0;
            if (cp_ps_v) begin
                pt_set_valid <= 1'b1; pt_set_page <= cp_ps_pg; pt_set_state <= cp_ps_st;
                cp_ps_v <= 1'b0;
            end else if (st_ps_v) begin
                pt_set_valid <= 1'b1; pt_set_page <= st_ps_pg; pt_set_state <= st_ps_st;
                st_ps_v <= 1'b0;
            end else if (ld_ps_v) begin
                pt_set_valid <= 1'b1; pt_set_page <= ld_ps_pg; pt_set_state <= ld_ps_st;
                ld_ps_v <= 1'b0;
            end

            // ---------- Data Mover port: store first (frees output pages) ----------
            if (dm_valid) begin
                if (dm_ready) begin
                    dm_valid <= 1'b0;
                    if (dm_owner_st) st_dm_v <= 1'b0; else ld_dm_v <= 1'b0;
                end
            end else if (st_dm_v || ld_dm_v) begin
                dm_valid      <= 1'b1;
                dm_owner_st   <= st_dm_v;
                dm_op         <= st_dm_v ? OP_STORE : ld_dm_q ? OP_LOADQ : OP_LOAD;
                dm_ddr_addr   <= st_dm_v ? st_dm_addr : ld_dm_addr;
                dm_page       <= st_dm_v ? st_dm_pg : ld_dm_pg;
                dm_buf_addr   <= st_dm_v ? 16'd0 : ld_dm_baddr;
                dm_rows       <= st_dm_v ? st_rows    : ld_dm_rows;
                dm_row_len    <= st_dm_v ? st_row_len : ld_dm_len;
                dm_ddr_stride <= st_dm_v ? st_stride  : ld_dm_stride;
                dm_buf_stride <= st_dm_v ? st_row_len : ld_dm_bstride;
            end

            if (running) wdt <= wdt + 32'd1;

            // ---------- start of a layer (pipelined descriptor check) ----------
            if (!running && start && !abort && pend == 2'd0) begin
                desc_q <= desc;
                pend   <= 2'd1;
            end
            if (pend == 2'd1) begin
                out_c_q   <= out_c_w;
                wc_in_q   <= d_W * d_C_in;
                wc_out_q  <= d_W * out_c_w;
                twc_q     <= d_tile_w * d_tile_c;
                twc_out_q <= d_tile_w * out_c_w;
                mm_T_q    <= d_tile_h * d_W;
                chunk_q   <= d_tile_c * (d_C_in + 16'd6);
                dw_fwc_q  <= (d_tile_w + 16'd2) * d_C_in;
                dw_w_q    <= d_C_in * 16'd15;
                cv_kc_q   <= d_tile_w * d_k;
                cv_ws_q   <= d_W * d_s;
                cv_sc_q   <= d_tile_w * d_s;
                up_wtc_q  <= d_W * d_tile_c;
                up_str_q  <= d_W * d_C_in;
                pend      <= 2'd2;
            end
            if (pend == 2'd2) begin
                tile_bytes_q <= d_tile_h * twc_q;
                out_bytes_q  <= d_tile_h * twc_out_q;
                step_in_q    <= d_tile_h * wc_in_q;
                step_out_q   <= d_tile_h * wc_out_q;
                mm_out_q     <= mm_T_q * d_tile_c;
                dw_frame_q   <= (d_tile_h + 16'd2) * dw_fwc_q;
                cv_rs_q      <= cv_ws_q * d_tile_w;
                cv_kk_q      <= cv_kc_q * d_k;
                up_in_q      <= ((d_tile_h >> d_lf) + 16'd2) * up_wtc_q;
                pend         <= 2'd3;
            end
            if (abort) pend <= 2'd0;
            else if (pend == 2'd3) begin
                pend <= 2'd0;
                if (bad_desc) begin
                    err <= 1'b1; err_src <= SRC_LOOPGEN; err_code <= ERR_BAD_DESC;
                end else begin
                    running       <= 1'b1;
                    wdt           <= 32'd0;
                    op            <= d_cv ? OP_MATMUL : d_type;
                    arg           <= d_w_off;           // element-wise ops: w_off is the engine argument
                    keep          <= d_flags[2];
                    in_pg         <= d_flags[3];
                    two_in        <= (d_type == OP_ADD);
                    wdt_max       <= (wdt_limit != 32'd0) ? wdt_limit : WDT_CYCLES;
                    st_row_len    <= twc_out_q[15:0];
                    st_stride     <= wc_out_q;
                    st_tile_row_step <= step_out_q;
                    in2_base      <= (d_flags[1] ? out_addr[39:0] : frame_addr[39:0]) + {12'd0, d_in2_4k, 12'd0};
                    H             <= d_H;
                    W             <= d_W;
                    tile_h        <= d_tile_h;
                    tile_w        <= d_tile_w;
                    row_len       <= twc_q[15:0];
                    len_words     <= tile_bytes_q[19:4];
                    stride        <= wc_in_q;
                    tile_row_step <= step_in_q;
                    in_base       <= (d_flags[4] ? out_addr[39:0] : frame_addr[39:0]) + {8'd0, d_in_off};
                    out_base      <= out_addr[39:0] + {8'd0, d_out_off};
                    in_pg0        <= d_in_page;
                    out_pg0       <= d_out_page;
                    in2_pg0       <= (d_in2_page == 4'd0) ? 4'd12 : d_in2_page;
                    single        <= d_cv ? d_tile_h == d_H : d_up ? d_tile_h == (d_H << d_lf) : single_w;
                    // MATMUL
                    mm            <= d_mm;
                    wsingle       <= mm_one_chunk;
                    mm_T          <= mm_T_q[15:0];
                    C_out         <= out_c_w;
                    tile_cc       <= d_tile_c;
                    chunk_bytes   <= chunk_q[15:0];
                    ld_coff <= 16'd0; cp_coff <= 16'd0; st_coff <= 16'd0;
                    ld_cpar <= 1'b0;  cp_cpar <= 1'b0;  ld_wneed <= d_mm || d_dw || d_pl || d_at || d_cv;
                    big           <= chunk_q > 32'd32768;
                    dw            <= d_dw;
                    pl            <= d_pl;
                    dw_fwc        <= dw_fwc_q[15:0];
                    dw_c          <= d_C_in;
                    ld_waddr      <= weight_base[39:0] + {8'd0, d_w_off};
                    st_rows       <= (d_mm || d_at) ? mm_T_q[15:0] : d_tile_h;
                    at            <= d_at; at_ws <= 1'b0; at_m <= d_tile_c; C_in_q <= d_C_in;
                    if (d_at) begin                         // the MATMUL chunk loop, chunks = heads
                        mm          <= 1'b1;
                        arg         <= {24'd0, d_tile_c[11:4]};
                        wsingle     <= d_C_in == 16'd32;
                        tile_cc     <= 16'd32;
                        chunk_bytes <= 16'd272;
                        st_row_len  <= 16'd32;
                        st_stride   <= {16'd0, d_C_in};
                        in2_pg0     <= d_in2_page;
                    end
                    cv            <= d_cv;
                    up            <= d_up;
                    up_w          <= 2'd0;
                    if (d_mm || d_cv) wsingle <= mm_one_chunk || chunk_q > 32'd32768;   // two-page chunk: no ping-pong
                    if (d_cv) begin                         // MATMUL on an im2col gather, zp = 0
                        mm         <= 1'b1;
                        arg        <= {8'd0, 3'd0, d_in2_4k[12:8], d_tile_c[11:4], d_C_in[11:4]};
                        st_rows    <= mm_T_q[15:0];
                        st_row_len <= d_tile_c;
                        st_stride  <= {16'd0, out_c_w};
                        in2_pg0    <= d_in2_page;
                        tile_w     <= d_W;                    // full rows (the field holds C)
                        cv_k <= d_k; cv_s <= d_s; cv_p <= d_flags[6];
                        cv_c <= d_tile_w; cv_kc <= cv_kc_q[15:0]; cv_K <= d_C_in; cv_wk <= wc_in_q[15:0];
                        cv_rs <= cv_rs_q; cv_sc <= cv_sc_q; cv_srs <= cv_rs_q << d_ls;
                        cv_zero  <= weight_base[39:0] + {8'd0, d_w_off};
                        ld_waddr <= weight_base[39:0] + {8'd0, d_w_off} + 40'd512;
                        cv_base0 <= (d_flags[4] ? out_addr[39:0] : frame_addr[39:0]) + {8'd0, d_in_off} -
                                    (d_flags[6] ? {8'd0, cv_rs_q} : 40'd0);
                        cv_trow  <= (d_flags[4] ? out_addr[39:0] : frame_addr[39:0]) + {8'd0, d_in_off} -
                                    (d_flags[6] ? {8'd0, cv_rs_q} : 40'd0);
                    end
                    if (d_up) begin                         // chunk loop over channels, no weights
                        H          <= d_H << d_lf;           // output rows
                        W          <= d_tile_w;              // output width (one tile column)
                        tile_cc    <= d_tile_c;
                        C_out      <= d_C_in;
                        st_rows    <= d_tile_h * d_tile_w;
                        st_row_len <= d_tile_c;
                        st_stride  <= {16'd0, d_C_in};
                        st_tile_row_step <= out_bytes_q;
                        stride     <= up_str_q;               // input row bytes
                        up_lf <= d_lf; up_hin1 <= d_H[7:0] - 8'd1; up_win <= d_W[7:0];
                    end
                    if (d_mm) begin
                        arg        <= {d_in2_4k[7:0], 3'd0, d_in2_4k[12:8], d_tile_c[11:4], d_C_in[11:4]};
                        row_len    <= wc_in_q[15:0];             // full-width bands
                        len_words  <= step_in_q[19:4];
                        st_row_len <= d_tile_c;                  // one chunk of each token
                        st_stride  <= {16'd0, out_c_w};
                        in2_pg0    <= d_in2_page;
                    end
                    if (d_dw) begin                         // one weight "chunk": all channels
                        arg         <= {d_in2_4k[7:0], 3'd0, d_in2_4k[12:8], 8'd0, d_C_in[11:4]};
                        wsingle     <= 1'b1;
                        tile_cc     <= d_C_in;
                        chunk_bytes <= dw_w_q[15:0];
                        in2_pg0     <= d_in2_page;
                    end
                    if (d_pl) begin                         // parameter block, loaded once
                        arg         <= d_ln ? {d_in2_4k[7:0], 3'd0, d_in2_4k[12:8], 8'd0, d_C_in[11:4]} : 32'd0;
                        wsingle     <= 1'b1;
                        chunk_bytes <= d_ln ? 16'd16 + d_C_in * 16'd6 : 16'd256;
                    end
                    ld_s <= (d_flags[3] && !d_mm && !d_pl && !d_cv) ? F_FIN : F_WAIT;
                    cp_s <= F_WAIT;
                    st_s <= d_flags[2] ? F_FIN : F_WAIT;
                    ld_t <= 16'd0; cp_t <= 16'd0; st_t <= 16'd0;
                    ld_r <= 16'd0; ld_c <= 16'd0; cp_r <= 16'd0; cp_c <= 16'd0; st_r <= 16'd0; st_c <= 16'd0;
                    ld_row  <= (d_flags[4] ? out_addr[39:0] : frame_addr[39:0]) + {8'd0, d_in_off};
                    ld_addr <= (d_flags[4] ? out_addr[39:0] : frame_addr[39:0]) + {8'd0, d_in_off};
                    st_row  <= out_addr[39:0] + {8'd0, d_out_off};
                    st_addr <= out_addr[39:0] + {8'd0, d_out_off};
                end
            end

            // UPSAMPLE input band of the tile at ld_r / ld_coff (2 stages)
            up_ylo  <= up_y0;
            up_yhi  <= (up_y1 > {8'd0, up_hin1}) ? {8'd0, up_hin1} : up_y1;
            up_rows <= (up_yhi - up_ylo + 16'd1) * {8'd0, up_win};
            up_off  <= in_base + up_ylo * stride + {24'd0, ld_coff};
            if (up_w != 2'd3) up_w <= up_w + 2'd1;

            if (running) begin
                // ================= load =================
                case (ld_s)
                    F_WAIT: if (wl && ld_wneed) begin
                        ld_s <= F_WW;                                // weights of the chunk first
                    end else if (st_of(ld_pg) == PG_EMPTY && !ld_ps_v) begin
                        ld_ps_v <= 1'b1; ld_ps_pg <= ld_pg; ld_ps_st <= PG_LOADING;
                        ld_s <= F_SET;
                    end
                    F_SET: if (!ld_ps_v && (!up || up_w == 2'd3)) begin   // LOADING applied before the command
                        ld_dm_v <= 1'b1; ld_dm_pg <= ld_pg; ld_dm_q <= 1'b0;
                        if (dw) begin                                // halo frame, clipped to the image
                            ld_dm_addr    <= ld_addr - (ld_top ? 40'd0 : {8'd0, stride}) - (ld_lft ? 40'd0 : {24'd0, dw_c});
                            ld_dm_rows    <= tile_h + 16'd2 - {15'd0, ld_top} - {15'd0, ld_bot};
                            ld_dm_len     <= dw_fwc - (ld_lft ? dw_c : 16'd0) - (ld_rgt ? dw_c : 16'd0);
                            ld_dm_stride  <= stride;
                            ld_dm_baddr   <= (ld_top ? dw_fwc : 16'd0) + (ld_lft ? dw_c : 16'd0);
                            ld_dm_bstride <= dw_fwc;
                        end else if (at) begin                       // Q_h: T rows of 32 bytes
                            ld_dm_addr <= ld_addr + {24'd0, ld_coff};
                            ld_dm_rows <= mm_T; ld_dm_len <= 16'd32; ld_dm_stride <= {16'd0, C_in_q};
                            ld_dm_baddr <= 16'd0; ld_dm_bstride <= 16'd32;
                        end else if (up) begin                       // input band, tile_c bytes per pixel
                            ld_dm_addr <= up_off;
                            ld_dm_rows <= up_rows; ld_dm_len <= tile_cc; ld_dm_stride <= {16'd0, C_out};
                            ld_dm_baddr <= 16'd0; ld_dm_bstride <= tile_cc;
                        end else begin
                            ld_dm_addr <= ld_addr;
                            ld_dm_rows <= tile_h; ld_dm_len <= row_len; ld_dm_stride <= stride;
                            ld_dm_baddr <= 16'd0; ld_dm_bstride <= row_len;
                        end
                        ld_s <= F_GO;
                        if (cv) begin                                // CONV: gather command by command
                            ld_dm_v <= 1'b0;
                            g_r <= 16'd0; g_ky <= 4'd0; g_pt <= 2'd0;
                            g_row0 <= cv_trow; g_raddr <= cv_trow; g_bb <= 16'd0; g_bk <= 16'd0;
                            ld_s <= F_GC;
                        end
                    end
                    // CONV gather: per output row g_r and kernel row g_ky up to 3 commands
                    F_GC: begin
                        ld_dm_v <= 1'b1; ld_dm_pg <= ld_pg;
                        if (cv_p && g_ky == 4'd0 && ld_r + g_r == 16'd0) begin      // top padding row: zeros
                            ld_dm_addr <= cv_zero; ld_dm_rows <= W; ld_dm_len <= cv_kc; ld_dm_stride <= 32'd0;
                            ld_dm_baddr <= g_bk; ld_dm_bstride <= cv_K;
                        end else if (cv_p && g_pt == 2'd0) begin                   // first token: padded column
                            ld_dm_addr <= cv_zero; ld_dm_rows <= 16'd1; ld_dm_len <= cv_c; ld_dm_stride <= {16'd0, cv_c};
                            ld_dm_baddr <= g_bk; ld_dm_bstride <= cv_c;
                        end else if (cv_p && g_pt == 2'd1) begin                   // first token: the rest
                            ld_dm_addr <= g_raddr; ld_dm_rows <= 16'd1; ld_dm_len <= cv_kc - cv_c;
                            ld_dm_stride <= {16'd0, cv_kc - cv_c}; ld_dm_baddr <= g_bk + cv_c; ld_dm_bstride <= cv_kc - cv_c;
                        end else begin                                             // the row's other tokens
                            ld_dm_addr <= g_raddr + (cv_p ? {8'd0, cv_sc} - {24'd0, cv_c} : 40'd0);
                            ld_dm_rows <= W - {15'd0, cv_p}; ld_dm_len <= cv_kc; ld_dm_stride <= cv_sc;
                            ld_dm_baddr <= g_bk + (cv_p ? cv_K : 16'd0); ld_dm_bstride <= cv_K;
                        end
                        if (cv_p && g_pt != 2'd2 && !(g_ky == 4'd0 && ld_r + g_r == 16'd0)) begin
                            ld_dm_q <= 1'b1; g_pt <= g_pt + 2'd1; ld_s <= F_GG;
                        end else begin                               // last part of (g_r, g_ky)
                            g_pt <= 2'd0;
                            if (g_ky + 4'd1 == cv_k) begin
                                g_ky <= 4'd0; g_r <= g_r + 16'd1;
                                g_row0 <= g_row0 + {8'd0, cv_srs}; g_raddr <= g_row0 + {8'd0, cv_srs};
                                g_bb <= g_bb + cv_wk; g_bk <= g_bb + cv_wk;
                            end else begin
                                g_ky <= g_ky + 4'd1; g_raddr <= g_raddr + {8'd0, cv_rs}; g_bk <= g_bk + cv_kc;
                            end
                            if (g_ky + 4'd1 == cv_k && g_r + 16'd1 == tile_h) begin   // last command of the tile
                                ld_dm_q <= 1'b0; cv_trow <= g_row0 + {8'd0, cv_srs}; ld_s <= F_GO;
                            end else begin
                                ld_dm_q <= 1'b1; ld_s <= F_GG;
                            end
                        end
                    end
                    F_GG: if (!ld_dm_v) ld_s <= F_GC;
                    F_GO: if (!ld_dm_v) begin                        // command accepted
                        if (two_in) ld_s <= F_W2;
                        else if (ld_end) ld_s <= F_FIN;
                        else if (ck && ld_last) begin                // next weight / channel chunk, tokens again
                            ld_t <= ld_t + 16'd1;
                            ld_coff <= ld_coff + tile_cc; ld_cpar <= ~ld_cpar; ld_wneed <= wl;
                            ld_c <= 16'd0; ld_r <= 16'd0; ld_row <= in_base; ld_addr <= in_base;
                            cv_trow <= cv_base0; up_w <= 2'd0;
                            ld_s <= F_WAIT;
                        end else begin
                            ld_t <= ld_t + 16'd1; up_w <= 2'd0;
                            if (ld_last_col) begin
                                ld_c <= 16'd0; ld_r <= ld_r + tile_h;
                                ld_row <= ld_row + {8'd0, tile_row_step}; ld_addr <= ld_row + {8'd0, tile_row_step};
                            end else begin
                                ld_c <= ld_c + tile_w; ld_addr <= ld_addr + {24'd0, row_len};
                            end
                            ld_s <= F_WAIT;
                        end
                    end
                    // second input of a two-input layer (ADD), same tile position
                    F_W2: if (st_of(ld_pg2) == PG_EMPTY && !ld_ps_v) begin
                        ld_ps_v <= 1'b1; ld_ps_pg <= ld_pg2; ld_ps_st <= PG_LOADING;
                        ld_s <= F_S2;
                    end
                    F_S2: if (!ld_ps_v) begin
                        ld_dm_v <= 1'b1; ld_dm_addr <= ld_addr2; ld_dm_pg <= ld_pg2; ld_dm_q <= 1'b0;
                        ld_dm_rows <= tile_h; ld_dm_len <= row_len; ld_dm_stride <= stride;
                        ld_dm_baddr <= 16'd0; ld_dm_bstride <= row_len;
                        ld_s <= F_G2;
                    end
                    F_G2: if (!ld_dm_v) begin
                        if (ld_last) ld_s <= F_FIN;
                        else begin
                            ld_t <= ld_t + 16'd1;
                            if (ld_last_col) begin
                                ld_c <= 16'd0; ld_r <= ld_r + tile_h;
                                ld_row <= ld_row + {8'd0, tile_row_step}; ld_addr <= ld_row + {8'd0, tile_row_step};
                            end else begin
                                ld_c <= ld_c + tile_w; ld_addr <= ld_addr + {24'd0, row_len};
                            end
                            ld_s <= F_WAIT;
                        end
                    end
                    // MATMUL weight chunk: one contiguous LOAD of chunk_bytes
                    F_WW: if (st_of(ld_wpg) == PG_EMPTY && !ld_ps_v) begin
                        ld_ps_v <= 1'b1; ld_ps_pg <= ld_wpg; ld_ps_st <= PG_LOADING;
                        ld_s <= F_WS;
                    end
                    F_WS: if (!ld_ps_v) begin
                        ld_dm_v <= 1'b1; ld_dm_addr <= ld_waddr; ld_dm_pg <= ld_wpg; ld_dm_q <= 1'b0;
                        ld_dm_rows <= 16'd1; ld_dm_len <= chunk_bytes; ld_dm_stride <= {16'd0, chunk_bytes};
                        ld_dm_baddr <= 16'd0; ld_dm_bstride <= chunk_bytes;
                        if (at && !at_ws) begin                      // K_h and V_h: 2M rows of 32 bytes (quiet)
                            ld_dm_addr <= in2_base + {24'd0, ld_coff}; ld_dm_q <= 1'b1;
                            ld_dm_rows <= {at_m[14:0], 1'b0}; ld_dm_len <= 16'd32; ld_dm_stride <= {16'd0, C_in_q};
                            ld_dm_bstride <= 16'd32;
                        end else if (at)
                            ld_dm_baddr <= 16'd16384;                // parameters: word 1024
                        else if (big && !at_ws) begin                // > 32 KB chunk: the tail into page + 1 (quiet)
                            ld_dm_addr <= ld_waddr + 40'd32768; ld_dm_pg <= ld_wpg + 4'd1; ld_dm_q <= 1'b1;
                            ld_dm_len <= chunk_bytes - 16'd32768; ld_dm_stride <= {16'd0, chunk_bytes - 16'd32768};
                            ld_dm_bstride <= chunk_bytes - 16'd32768;
                        end else if (big) begin                      // then the first 32 KB into the page
                            ld_dm_len <= 16'd32768; ld_dm_stride <= 32'd32768; ld_dm_bstride <= 16'd32768;
                        end
                        ld_s <= F_WG;
                    end
                    // (ATTN / two-page chunk: a second LOAD; LOADs land in order and the first
                    // one is quiet, so the page turns READY when both have landed)
                    F_WG: if (!ld_dm_v && (at || big) && !at_ws) begin
                        at_ws <= 1'b1; ld_s <= F_WS;
                    end else if (!ld_dm_v) begin
                        at_ws <= 1'b0;
                        ld_wneed <= 1'b0;
                        ld_waddr <= ld_waddr + {24'd0, chunk_bytes};
                        ld_s <= in_pg ? F_FIN : F_WAIT;              // IN_FROM_PAGE: tokens are on chip
                    end
                    default: ;
                endcase

                // ================= compute =================
                case (cp_s)
                    F_WAIT: if (st_of(cp_in) == PG_READY && st_of(cp_out) == PG_EMPTY &&
                                (!(two_in || wl) || st_of(cp_in2) == PG_READY) && !eng_busy && !cp_ps_v) begin
                        cp_ps_v <= 1'b1; cp_ps_pg <= cp_in; cp_ps_st <= PG_IN_USE;
                        cp_s <= F_SET;
                    end
                    F_SET: if (!cp_ps_v) begin
                        eng_start       <= 1'b1;
                        eng_op          <= op;
                        eng_arg         <= dw ? {arg[31:12], cp_rgt, cp_lft, cp_bot, cp_top, arg[7:0]} :
                                           pl ? {arg[31:9], cp_t == 16'd0, arg[7:0]} :
                                           at ? {arg[31:9], cp_r == 16'd0 && cp_c == 16'd0, arg[7:0]} :
                                           up ? {cp_r[9:0], up_hin1, up_win, tile_cc[7:4] - 4'd1, up_lf} : arg;
                        eng_in_page     <= cp_in;
                        eng_out_page    <= cp_out;
                        eng_in2_page    <= cp_in2;
                        eng_len         <= mm ? mm_T : up ? tile_h : dw ? {tile_h[7:0], tile_w[7:0]} : len_words;
                        cp_s <= F_BUSY;
                    end
                    F_BUSY: if (eng_done) begin
                        cp_ps_v <= 1'b1; cp_ps_pg <= cp_in; cp_ps_st <= PG_EMPTY;     // input released
                        cp_s <= F_REL_IN;
                    end
                    F_REL_IN: if (!cp_ps_v) begin
                        if (two_in || (wl && cp_last)) begin         // ADD input / last tile of a weight chunk
                            cp_ps_v <= 1'b1; cp_ps_pg <= cp_in2; cp_ps_st <= PG_EMPTY;   // second input released
                            cp_s <= F_REL_IN2;
                        end else begin
                            cp_ps_v <= 1'b1; cp_ps_pg <= cp_out; cp_ps_st <= keep ? PG_READY : PG_DIRTY;
                            cp_s <= F_REL_OUT;
                        end
                    end
                    F_REL_IN2: if (!cp_ps_v) begin
                        cp_ps_v <= 1'b1; cp_ps_pg <= cp_out; cp_ps_st <= keep ? PG_READY : PG_DIRTY;
                        cp_s <= F_REL_OUT;
                    end
                    F_REL_OUT: if (!cp_ps_v) begin
                        if (cp_end) cp_s <= F_FIN;
                        else if (ck && cp_last) begin
                            cp_t <= cp_t + 16'd1;
                            cp_coff <= cp_coff + tile_cc; cp_cpar <= ~cp_cpar;
                            cp_c <= 16'd0; cp_r <= 16'd0;
                            cp_s <= F_WAIT;
                        end else begin
                            cp_t <= cp_t + 16'd1;
                            if (cp_last_col) begin cp_c <= 16'd0; cp_r <= cp_r + tile_h; end
                            else                     cp_c <= cp_c + tile_w;
                            cp_s <= F_WAIT;
                        end
                    end
                    default: ;
                endcase

                // ================= store =================
                case (st_s)
                    F_WAIT: if (st_of(st_pg) == PG_DIRTY && !st_ps_v) begin
                        st_ps_v <= 1'b1; st_ps_pg <= st_pg; st_ps_st <= PG_STORING;
                        st_s <= F_SET;
                    end
                    F_SET: if (!st_ps_v) begin
                        st_dm_v <= 1'b1; st_dm_addr <= st_addr; st_dm_pg <= st_pg;
                        st_last_pg <= st_pg;
                        st_s <= F_GO;
                    end
                    F_GO: if (!st_dm_v) begin
                        if (st_end) st_s <= F_BUSY;                   // wait for the last STORE to land
                        else if (ck && st_last) begin                // next chunk: its channels, from row 0
                            st_t <= st_t + 16'd1;
                            st_coff <= st_coff + tile_cc;
                            st_c <= 16'd0; st_r <= 16'd0;
                            st_row <= out_base; st_addr <= out_base + {24'd0, st_coff + tile_cc};
                            st_s <= F_WAIT;
                        end else begin
                            st_t <= st_t + 16'd1;
                            if (st_last_col) begin
                                st_c <= 16'd0; st_r <= st_r + tile_h;
                                st_row <= st_row + {8'd0, st_tile_row_step};
                                st_addr <= st_row + {8'd0, st_tile_row_step} + {24'd0, st_coff};
                            end else begin
                                st_c <= st_c + tile_w; st_addr <= st_addr + {24'd0, st_row_len};
                            end
                            st_s <= F_WAIT;
                        end
                    end
                    F_BUSY: if (st_of(st_last_pg) == PG_EMPTY) st_s <= F_FIN;
                    default: ;
                endcase

                // ---------- end of layer / error ----------
                if (fail || abort) begin
                    running <= 1'b0;
                    err <= !abort; err_src <= fail_src; err_code <= fail_code;
                    ld_s <= F_IDLE; cp_s <= F_IDLE; st_s <= F_IDLE;
                    ld_ps_v <= 1'b0; cp_ps_v <= 1'b0; st_ps_v <= 1'b0;
                    ld_dm_v <= 1'b0; st_dm_v <= 1'b0; dm_valid <= 1'b0;
                end else if (layer_end) begin
                    running <= 1'b0;
                    done <= 1'b1;
                    ld_s <= F_IDLE; cp_s <= F_IDLE; st_s <= F_IDLE;
                end
            end
        end
    end

    // keep unused inputs referenced (lint)
    wire _unused = &{1'b0, weight_base[63:40], out_c_q[0]};

endmodule
