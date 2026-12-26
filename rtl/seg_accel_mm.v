// Matmul unit (ARCHITECTURE.md §5.6, phase 4): 32 (inputs) x 32 (outputs) INT8
// weight-stationary array, 1024 MACs per cycle (phase 7.1; 16 x 32 in phase 6.1), and the
// fused attention of one head (ATTN mode, phase 5.3, §5.10).
//
// MATMUL tile:  out[t][n] = requant( sum_k in[t][k] * W[n][k] + bias[n] )
//   t = 0..T-1 tokens (T = len, 1..256), k = 0..C_in-1 input channels,
//   n = 0..tile_c-1 output channels of the weight chunk in the w page.
//   requant: y = sat8( (((acc + bias[n]) * M[n] + round) >>> S) + zp ),
//   bias INT32 and M INT16 per output channel, S and zp per layer.
//
// eng_arg: [7:0] C_in / 16, [15:8] tile_c / 16 (both even: channels come in multiples
//          of 32), [20:16] S, [31:24] zp (signed).
// CONV (arg2[31] = 1, phase 7.1): the same, but the k * k * C inputs of a token are picked
//          out of a band of the input image on the in page (no im2col in DDR transfers):
//          arg2: [3:0] k, [5:4] log2 stride, [6] padding 1 (top / left), [7] the band starts
//          at the image's top padding row, [11:8] CB = C / 32, [23:16] W = tokens per row.
//          Token (r, x), kernel pixel (ky, kx), channel word cb: in word
//          ((r s + ky - tp) * W s + x s + kx - p) * CB + cb (tp = padding row not stored);
//          pixels in the padding are 0. Input order (ky, kx, c), kb = (ky k + kx) CB + cb.
//
// Page layouts (256-bit words, byte i = bits 8i+7:8i; KB = C_in / 32, NB = tile_c / 32):
//   in page : token t, channels 32kb..32kb+31  at word t*KB + kb      (token-major, as in DDR)
//   w page  : 32-output block nb at word nb*(6 + 32*KB):
//               words 0-3  bias[32] INT32, words 4-5  M[32] INT16
//               then for kb = 0..KB-1, j = 0..31: word = W[32nb+j][32kb .. 32kb+31]
//   out page: token t, channels 32nb..32nb+31 at word t*NB + nb
// scripts/mm_ref.py writes this layout and is the reference model. A chunk larger
// than one page continues in page w_page + 1 (weight word w >= 2048 is word w - 2048 there).
//
// Array: one DSP48E2 does two products that share the activation, for output rows n
// and n + 16, and eight of them add up in a DSP cascade (seg_accel_dot8x2), so 512
// DSPs give 1024 MACs with few LUT adders. Input k of a cascade arrives k % 8 cycles
// late (one shared delay line for all rows) and its weight bank select with it.
//
// Schedule: passes (nb, kb) in order; a pass streams the T tokens' kb words (one
// token per cycle) through 32 weight rows and adds to the INT32 accumulators of
// each token (accbuf, BRAM); after the last kb the sum goes through bias + requant and
// one 256-bit word per token goes to the out page.
// Two weight banks (phase 5.7): a loader fills the idle bank with the next pass (32
// weight words, then for the last kb the 6 parameter words) through the w port while the
// streamer runs the current pass from the other bank through the in port. A bank is
// ready when its last weight word (or the first parameter word) is being read: both
// ports have the same latency and the bias is used much later than the weights. The
// loader leaves a bank alone for HOLD cycles after its last token was issued, because the
// tokens reach the last cascade stage that much later than new weights would land.
// Consecutive passes reach a token's accumulator T cycles apart (read at E+2, written
// at E+5), so T >= 8 is safe; smaller tiles wait for the pipeline between passes.
//
// ATTN (attn = 1, op 0x21): all heads (d = 32) of T query tokens against M = 16*MB keys,
// bit-exact with scripts/int_ops.py attention_ref. eng_arg: [7:0] MB (1..16), [8] load the
// parameters (first tile), [19:16] HC = C / 32 heads (1..8). MP = ceil(MB / 2), T * MP <= 1024.
//   in page : Q, token t, head h at word t*HC + h (whole rows, as in DDR; phase 7.1)
//   w page  : K, key j, head h at word j*HC + h, then V (M*HC words later), up to two pages;
//             page w_page + 2: per head 17 words of 128 bits: {Rk, Kc, S_sc, M_sc}, exp table
//   out page: ctx, token t, head h at word t*HC + h
//   per head: MP score passes: weights = 32 K rows, tokens = Q;
//              sc = sat8((acc * M_sc + rnd) >> S_sc) into sbuf[t*MP + p], row max in maxbuf[t]
//             MP P V passes (phase 7.1: softmax fused into the stream): tokens = e =
//              exp_table[max - sc] of keys 32p.. looked up on the way out of sbuf, weights = V
//              transposed while loading (key r -> column r). The row sum of e accumulates along
//              the passes; in the last one r = min((Kc * RT[m] + 2^12) >> 13, 2^17 - 1) with
//              sum = m 2^x (seg_accel_recip_rom) and the shift Rk + 11 + x are ready before the
//              token's sum reaches the requant stage: ctx = sat8((acc * r + rnd) >> shift)
//   (MB odd: the upper half of the last score word is masked)
//   Only the first P V pass of a head waits for the pipeline (row max); the next head's
//   scores follow the last P V pass directly.
//
// Pipeline of one token word, stage k = k-th cycle from the one that presents
// the read address (stage 1, in_rd); v[k] = stage k holds a token; D = 1 + RD_LAT:
//   D    page data (P V: e)                D+2 .. D+12 in the DSP cascades       E = D + 12
//   E+1  lower / upper fields and borrow    E+2  2 sums per n        E+3  32 dot products, accbuf data
//   E+4  acc = psum (+ accbuf)              E+5  not last kb: accbuf write | last kb: acc + bias
//   E+6 .. E+8 x M (3-stage multiplier)     E+9  + round    E+10 shift    E+11 zp, saturate -> res
//   E+12 out word (ATTN scores: sbuf)
`timescale 1ns / 1ps

module seg_accel_mm (
    input  wire         clk,
    input  wire         rst,
    input  wire         abort,
    input  wire         start,
    input  wire         attn,                   // with start: ATTN (op 0x21) instead of MATMUL
    input  wire [31:0]  arg,
    input  wire [31:0]  arg2,                   // CONV
    input  wire [3:0]   in_page,
    input  wire [3:0]   w_page,
    input  wire [3:0]   out_page,
    input  wire [15:0]  len,
    output reg          busy,
    output reg          done,
    output reg          err,

    output wire         in_en,
    output wire [15:0]  in_addr,                // {page, 128-bit word}; word[0] = 0
    input  wire [255:0] in_dout,
    output wire         w_en,
    output wire [15:0]  w_addr,
    input  wire [255:0] w_dout,
    output reg          o_en,
    output reg  [15:0]  o_addr,
    output reg  [255:0] o_din
);

    localparam integer N = 32;                  // inputs and outputs of the array
    localparam [1:0] S_IDLE = 2'd0, S_APARAM = 2'd1, S_RUN = 2'd2;
    localparam integer RD_LAT = 5;              // page read latency (router_b, phase 7.2); the ATTN stages rely on it
    localparam integer D = RD_LAT + 1;          // stage with the page data
    localparam integer E = D + 12;              // last register of the DSP cascades
    localparam integer LAST = E + 11;           // stage of res; stages 2 .. LAST tracked in v
    localparam integer WL = RD_LAT + 1;         // w read -> registered data
    localparam [2:0]   HOLD = 3'd6;

    reg  [1:0]  state;
    reg  [6:0]  KB, NB, kb, nb;                 // in units of 32 channels
    reg  [4:0]  S;
    reg  signed [7:0] zp;
    reg  [8:0]  T, t;
    reg  [3:0]  pg_in, pg_w, pg_out;
    reg  [10:0] in_ptr, out_ptr;
    reg  [10:0] ibase, nibase, rowp;            // in word of the pass's first token / of the next pass / of the token row
    reg  [6:0]  obase, nobase;                  // the same for the out word
    // CONV addressing
    reg         cvm, cp1, ctp;                  // CONV, padding, the band lacks the top padding row
    reg  [3:0]  ck, ccb;
    reg  [1:0]  cls;
    reg  [7:0]  cw, tx;                         // tokens per row, token's column
    reg         tr0;                            // token row 0 of the tile
    reg  [10:0] crk, csx, csy, cb0;             // words per input row, per token step in x / y; first pass's base
    reg  [6:0]  ckc, kcol;                      // k * CB; kernel word within its row
    reg  [10:0] kyb;                            // base of the current kernel row
    reg         ky0;                            // kernel row 0
    // loader (next pass into the idle bank) and streamer (current pass)
    reg  [13:0] npass, lp_cnt, sp_cnt;          // passes in the tile / loaded / streamed
    reg  [6:0]  lkb;                            // pass the loader works on
    reg  [11:0] lwbase, lwk;                    // first word of its n-block / next weight word
    reg  [11:0] blkw;                           // words per n-block (6 + 32 KB)
    reg  [1:0]  lst_s;                          // loader: 0 idle, 1 parameters, 2 weights
    reg  [4:0]  lridx;
    reg         lb, sb, strm;                   // loader bank, streamer bank, streaming
    reg  [1:0]  ready;                          // bank holds the next pass to stream
    reg  [2:0]  hold;                           // cycles until the released bank may change

    // ---------------- ATTN mode ----------------
    reg         at;                             // ATTN tile in progress
    reg  [4:0]  MB;
    reg  [3:0]  MP;                             // passes per phase (score words per token)
    reg  [3:0]  HC;                             // heads
    reg         lpv, spv;                       // loader / streamer is in the P V phase
    reg         swait;                          // the next pass is a head's first P V pass
    reg  [2:0]  lh, sh;                         // head of the loader / streamer
    reg  [11:0] mhc;                            // M * HC: first word of V
    reg  [7:0]  m_sc [0:7];                     // per head
    reg  [4:0]  s_sc [0:7], rk [0:7];
    reg  [14:0] kc [0:7];
    reg  [7:0]  m_scq;                          // registered for the pipeline stage that uses them
    reg  [4:0]  s_scq, rk_q;
    reg  [14:0] kc_q;
    reg         ap_rd, ap_we;
    reg  [4:0]  ap_w;                           // word 0 = parameters, 1..16 = table
    reg  [7:0]  ap_a;                           // page word
    reg  [2:0]  ap_h;                           // head
    reg  [3:0]  ap_b;
    reg  [1:0]  ap_st;
    reg  [1:RD_LAT] apv;
    reg  [127:0] ap_buf;
    wire [127:0] ap_d = ap_a[0] ? w_dout[255:128] : w_dout[127:0];
    // score buffer, row max, row sum of e
    (* ram_style = "block" *) reg [255:0] sbuf [0:1023];
    reg  [255:0] sb_q, sb_q2;                   // stages 2, 3
    reg  [255:0] sdf, e5, e6;                   // max - sc (4), e (5), e masked (6 = D)
    reg  [7:0]  maxbuf [0:255];
    reg  [7:0]  mx_q;                           // stage 3
    reg  [14:0] racc [0:255];
    reg  [10:0] ws4 [0:3];                      // D+1
    reg  [11:0] ws;                             // D+2
    reg  [14:0] rac_q, rsum, rs4;               // D+2, D+3, D+4
    reg  [3:0]  rl4;                            // bit length of the sum (D+4)
    reg  [8:0]  r5_i;
    reg  signed [3:0] rx [5:8];
    wire [15:0] rt_q;                           // D+6
    seg_accel_recip_rom u_rcp (.clk(clk), .i(r5_i), .t(rt_q));
    reg  [30:0] r7_p, r8_p;
    reg  [16:0] rr [D+9:E+4];                   // r and shift, carried to the requant stage
    reg  [5:0]  rs [D+9:E+6];
    // row max of the scores
    reg  [1:4]  mv, mf, mh;                     // valid, first pass, lower half only
    reg  [7:0]  mt [1:4];
    reg  signed [7:0] m1 [0:7], m2 [0:1], m3;

    // ---------------- w port reads: parameters and weights ----------------
    reg         w_rd;
    reg  [11:0] w_ra;
    reg  [7:0]  w_tag;                          // [7] transpose, [6] weight (0: parameter), [5] bank, [4:0] row / 0-5
    reg  [1:WL+1] wv;                           // w read issued k cycles ago
    reg  [7:0]  wt [1:WL+1];
    reg  [255:0] wdq;                           // w port data, registered twice
    (* max_fanout = 64 *) reg [255:0] wd2;
    reg  [255:0] wreg0 [0:N-1], wreg1 [0:N-1];  // two weight banks
    reg  signed [31:0] bias0 [0:N-1], bias1 [0:N-1];
    reg  signed [15:0] mul0  [0:N-1], mul1  [0:N-1];
    wire        lplast = (lkb + 7'd1 == (at ? {3'd0, MP} : KB));

    // ---------------- token pipeline ----------------
    reg         in_rd;
    reg  [10:0] in_ra;
    reg  [LAST:2] v;
    reg  [7:0]  tk   [1:LAST];                  // token index
    reg  [10:0] oa   [1:LAST];                  // out word address
    reg  [1:LAST] fst, lst;                     // first / last kb pass
    reg  [1:LAST] pb, nbz, hf, pv;              // bank of the token's pass; pass 0; lower half only; P V pass
    reg  [1:D]  zr;                             // CONV: the kernel pixel is padding
    reg  [2:0]  hd   [1:LAST];                  // ATTN head
    reg  [7:0]  da [0:N-1][0:7];                // input delay lines: da[k][k % 8] feeds the array
    (* max_fanout = 256 *) reg [7:0] wbs;       // weight bank of cascade stage g
    wire signed [47:0] dp [0:63];               // cascade outputs [j * 4 + i]
    reg  signed [18:0] ql [0:63], qh [0:63];    // lower / upper 8-term sums (qh: + qc)
    reg         qc [0:63];
    reg  signed [19:0] s8 [0:2*N-1];
    reg  [1:0]  c8 [0:15];
    reg  signed [31:0] psum [0:N-1];
    reg  [32*N-1:0] acc_rd, acc_wd;
    reg  signed [31:0] acc  [0:N-1];
    reg  signed [32:0] vb   [0:N-1];
    reg  signed [17:0] cf   [0:N-1];            // multiplier: M[n], M_sc or r[t]
    reg  signed [50:0] pm0 [0:N-1], pm1 [0:N-1], pm2 [0:N-1];
    reg  signed [50:0] pr  [0:N-1];             // rounded
    reg  signed [50:0] shv [0:N-1];             // shifted
    reg  [5:0]  sh7, sh8, sh9;                  // shift of the word at E+7 .. E+9
    reg  signed [50:0] rnd8;
    reg  [8*N-1:0] res;

    (* ram_style = "block" *) reg [32*N-1:0] accbuf [0:255];

    // the array: cascade (j, i) = rows n = j and j + 16, inputs k = 8i .. 8i + 7
    genvar gj, gi, gg;
    generate
        for (gj = 0; gj < 16; gj = gj + 1) begin : g_n
            for (gi = 0; gi < 4; gi = gi + 1) begin : g_k
                wire [63:0] ax, bl, bh;
                for (gg = 0; gg < 8; gg = gg + 1) begin : g_s
                    assign ax[gg * 8 +: 8] = da[gi * 8 + gg][gg];
                    assign bl[gg * 8 +: 8] = wbs[gg] ? wreg1[gj][(gi * 8 + gg) * 8 +: 8]      : wreg0[gj][(gi * 8 + gg) * 8 +: 8];
                    assign bh[gg * 8 +: 8] = wbs[gg] ? wreg1[gj + 16][(gi * 8 + gg) * 8 +: 8] : wreg0[gj + 16][(gi * 8 + gg) * 8 +: 8];
                end
                seg_accel_dot8x2 u_dot (.clk(clk), .a(ax), .bl(bl), .bh(bh), .p(dp[gj * 4 + gi]));
            end
        end
    endgenerate

    // weight banks: a word is row wt[4:0], or (P V) column wt[4:0]: byte j to row j
    wire        w_hit = wv[WL+1] && wt[WL+1][6];
    wire [N-1:0] w_col = {{(N-1){1'b0}}, 1'b1} << wt[WL+1][4:0];
    generate
        for (gj = 0; gj < N; gj = gj + 1) begin : g_wr
            wire [255:0] wb = wt[WL+1][7] ? {N{wd2[gj * 8 +: 8]}} : wd2;
            wire [N-1:0] en = !w_hit ? {N{1'b0}} : wt[WL+1][7] ? w_col : {N{w_col[gj]}};
            integer c;
            always @(posedge clk)
                for (c = 0; c < N; c = c + 1) if (en[c]) begin
                    if (wt[WL+1][5]) wreg1[gj][c * 8 +: 8] <= wb[c * 8 +: 8];
                    else             wreg0[gj][c * 8 +: 8] <= wb[c * 8 +: 8];
                end
        end
    endgenerate

    // exp tables of 8 heads, one copy per lane
    generate
        for (gj = 0; gj < N; gj = gj + 1) begin : g_exp
            (* ram_style = "block" *) reg [7:0] tab [0:2047];
            always @(posedge clk) begin
                if (ap_we) tab[{ap_h, ap_w[3:0] - 4'd1, ap_b}] <= ap_buf[ap_b * 8 +: 8];
                e5[gj * 8 +: 8] <= tab[{hd[4], sdf[gj * 8 +: 8]}];
            end
        end
    endgenerate

    assign in_en   = in_rd && !pv[1];               // P V tokens come from sbuf
    assign in_addr = {pg_in, in_ra, 1'b0};
    assign w_en    = w_rd || ap_rd;
    assign w_addr  = ap_rd ? {pg_w + 4'd2, 4'd0, ap_a} : {pg_w + {3'd0, w_ra[11]}, w_ra[10:0], 1'b0};

    wire pipe_empty = (v == {(LAST - 1){1'b0}}) && !in_rd && !o_en && mv == 4'd0;
    wire pass_end = (t + 9'd1 == T);
    wire [13:0] sp_n = sp_cnt + 14'd1;
    // loop bounds of the current phase; the pass after the current one
    wire [6:0]  KBe = !at ? KB : spv ? {3'd0, MP} : 7'd1;
    wire [6:0]  NBe = !at ? NB : spv ? 7'd1 : {3'd0, MP};
    wire        kb_l = kb + 7'd1 == KBe, nb_l = nb + 7'd1 == NBe;
    wire        pv_first = at && !spv && nb_l;                  // the next pass is a head's first P V pass
    wire [10:0] in_step  = cvm ? csx : at ? {7'd0, spv ? MP : HC} : {4'd0, KB};
    wire [10:0] out_step = at ? {7'd0, spv ? HC : MP} : {4'd0, NB};

    function automatic [7:0] sat8(input signed [50:0] x);
        sat8 = (x > 51'sd127) ? 8'h7F : (x < -51'sd128) ? 8'h80 : x[7:0];
    endfunction
    function automatic signed [7:0] smax(input signed [7:0] a, input signed [7:0] b);
        smax = (b > a) ? b : a;
    endfunction
    function automatic [3:0] bitlen15(input [14:0] x);
        integer b;
        begin
            bitlen15 = 4'd0;
            for (b = 0; b < 15; b = b + 1) if (x[b]) bitlen15 = b + 1;
        end
    endfunction

    // first level of the row max on wires: xsim 2025.2 returns X for nested calls on
    // res[j * 32 +: 8] in the clocked loop (sim/tb_mm_netlist.v runs there)
    wire signed [7:0] m0 [0:15];
    generate
        for (gj = 0; gj < 16; gj = gj + 1) begin : g_m0
            assign m0[gj] = smax(res[gj * 16 +: 8], res[gj * 16 + 8 +: 8]);
        end
    endgenerate

    integer i, j;
    reg [10:0] wsc [0:3];
    always @(*) begin
        for (i = 0; i < 4; i = i + 1) begin
            wsc[i] = 11'd0;
            for (j = 0; j < 8; j = j + 1) wsc[i] = wsc[i] + {3'd0, e6[(i * 8 + j) * 8 +: 8]};
        end
        for (j = 0; j < N; j = j + 1) acc_wd[j * 32 +: 32] = acc[j];
    end

    always @(posedge clk) begin
        // ---- datapath (no reset needed; qualified by v) ----
        for (j = 0; j < N; j = j + 1) begin
            da[j][0] <= pv[D] ? e6[j * 8 +: 8] : zr[D] ? 8'd0 : in_dout[j * 8 +: 8];
            for (i = 1; i < 8; i = i + 1) da[j][i] <= da[j][i - 1];
        end
        wbs <= {wbs[6:0], pb[D]};
        for (j = 0; j < 64; j = j + 1) begin
            // the lower field of eight products spans -130048 .. 2^17: the pattern 2^17 is positive
            ql[j] <= {dp[j][17] && |dp[j][16:0], dp[j][17:0]};
            qc[j] <= dp[j][17] && |dp[j][16:0];
            qh[j] <= dp[j][36:18];
        end
        for (j = 0; j < 16; j = j + 1) begin
            s8[2 * j]      <= ql[4 * j]     + ql[4 * j + 1];
            s8[2 * j + 1]  <= ql[4 * j + 2] + ql[4 * j + 3];
            s8[32 + 2 * j] <= qh[4 * j]     + qh[4 * j + 1] + $signed({1'b0, qc[4 * j]});
            s8[33 + 2 * j] <= qh[4 * j + 2] + qh[4 * j + 3] + $signed({1'b0, qc[4 * j + 1]});
            c8[j]          <= {1'b0, qc[4 * j + 2]} + {1'b0, qc[4 * j + 3]};
            psum[j]        <= s8[2 * j] + s8[2 * j + 1];
            psum[16 + j]   <= s8[32 + 2 * j] + s8[33 + 2 * j] + $signed({1'b0, c8[j]});
        end
        acc_rd <= accbuf[tk[E + 2]];
        for (j = 0; j < N; j = j + 1)
            acc[j] <= (fst[E + 3] ? 32'sd0 : $signed(acc_rd[j * 32 +: 32])) + psum[j];
        if (v[E + 4] && !lst[E + 4]) accbuf[tk[E + 4]] <= acc_wd;
        for (j = 0; j < N; j = j + 1) begin
            vb[j] <= acc[j] + (at ? 32'sd0 : pb[E + 4] ? bias1[j] : bias0[j]);
            cf[j] <= pv[E + 4] ? $signed({1'b0, rr[E + 4]}) : at ? $signed({10'd0, m_scq}) :
                     pb[E + 4] ? {{2{mul1[j][15]}}, mul1[j]} : {{2{mul0[j][15]}}, mul0[j]};
            pm0[j] <= vb[j] * cf[j];
            pm1[j] <= pm0[j];
            pm2[j] <= pm1[j];
            pr[j]  <= pm2[j] + rnd8;
            shv[j] <= pr[j] >>> sh9;
            res[j * 8 +: 8] <= sat8(shv[j] + zp);           // zp = 0 in ATTN
        end
        m_scq <= m_sc[hd[E + 3]];
        s_scq <= s_sc[hd[E + 5]];
        sh7  <= pv[E + 6] ? rs[E + 6] : {1'b0, at ? s_scq : S};
        sh8  <= sh7;
        rnd8 <= (sh7 == 6'd0) ? 51'sd0 : (51'sd1 <<< (sh7 - 6'd1));
        sh9  <= sh8;

        // ---- results ----
        o_addr <= {pg_out, oa[LAST], 1'b0}; o_din <= res;
        if (v[LAST] && lst[LAST] && at && !pv[LAST]) sbuf[oa[LAST][9:0]] <= res;

        // ---- w port data ----
        wdq <= w_dout; wd2 <= wdq;
        if (wv[WL+1] && !wt[WL+1][6]) begin
            if (wt[WL+1][2:0] < 3'd4) begin
                for (j = 0; j < 8; j = j + 1)
                    if (wt[WL+1][5]) bias1[{wt[WL+1][1:0], j[2:0]}] <= wd2[j * 32 +: 32];
                    else             bias0[{wt[WL+1][1:0], j[2:0]}] <= wd2[j * 32 +: 32];
            end else begin
                for (j = 0; j < 16; j = j + 1)
                    if (wt[WL+1][5]) mul1[{wt[WL+1][0], j[3:0]}] <= wd2[j * 16 +: 16];
                    else             mul0[{wt[WL+1][0], j[3:0]}] <= wd2[j * 16 +: 16];
            end
        end

        // ---- ATTN: scores -> e (stages 2 .. 6) ----
        sb_q <= sbuf[in_ra[9:0]];
        sb_q2 <= sb_q;
        mx_q <= maxbuf[tk[2]];
        for (j = 0; j < N; j = j + 1) sdf[j * 8 +: 8] <= mx_q - sb_q2[j * 8 +: 8];
        e6 <= {hf[5] ? 128'd0 : e5[255:128], e5[127:0]};

        // ---- ATTN: row sum -> reciprocal and shift (stages D+1 .. D+9) ----
        for (j = 0; j < 4; j = j + 1) ws4[j] <= wsc[j];
        ws    <= {1'b0, ws4[0]} + {1'b0, ws4[1]} + {1'b0, ws4[2]} + {1'b0, ws4[3]};
        rac_q <= racc[tk[D + 1]];
        rsum  <= (fst[D + 2] ? 15'd0 : rac_q) + {3'd0, ws};
        if (v[D + 3] && pv[D + 3]) racc[tk[D + 3]] <= rsum;
        rl4   <= bitlen15(rsum); rs4 <= rsum;
        r5_i  <= (rl4 >= 4'd10) ? rs4 >> (rl4 - 4'd10) : rs4 << (4'd10 - rl4);
        rx[5] <= $signed(rl4) - 4'sd10;                      // -9 .. 5 (4 bits, wraps)
        rx[6] <= rx[5]; rx[7] <= rx[6]; rx[8] <= rx[7];
        kc_q  <= kc[hd[D + 5]]; rk_q <= rk[hd[D + 7]];
        r7_p  <= kc_q * rt_q; r8_p <= r7_p;
        rr[D + 9] <= ((r8_p + 31'd4096) >> 13) > 31'd131071 ? 17'd131071 : (r8_p + 31'd4096) >> 13;
        rs[D + 9] <= {1'b0, rk_q} + 6'd11 + {{2{rx[8][3]}}, rx[8]};
        for (j = D + 10; j <= E + 4; j = j + 1) rr[j] <= rr[j - 1];
        for (j = D + 10; j <= E + 6; j = j + 1) rs[j] <= rs[j - 1];

        // ---- ATTN: row max of the scores, 3 stages after res, then the buffer ----
        for (j = 0; j < 8; j = j + 1)
            m1[j] <= smax(m0[2 * j], m0[2 * j + 1]);
        m2[0] <= smax(smax(m1[0], m1[1]), smax(m1[2], m1[3]));
        m2[1] <= smax(smax(m1[4], m1[5]), smax(m1[6], m1[7]));
        m3    <= mh[2] ? m2[0] : smax(m2[0], m2[1]);
        if (mv[3]) maxbuf[mt[3]] <= mf[3] ? m3 : smax($signed(maxbuf[mt[3]]), m3);
    end

    always @(posedge clk) begin
        if (rst) begin
            state <= S_IDLE; busy <= 1'b0; done <= 1'b0; err <= 1'b0;
            KB <= 7'd0; NB <= 7'd0; kb <= 7'd0; nb <= 7'd0; S <= 5'd0; zp <= 8'sd0;
            T <= 9'd0; t <= 9'd0; pg_in <= 4'd0; pg_w <= 4'd0; pg_out <= 4'd0;
            in_ptr <= 11'd0; out_ptr <= 11'd0; ibase <= 11'd0; nibase <= 11'd0; rowp <= 11'd0; obase <= 7'd0; nobase <= 7'd0; o_en <= 1'b0;
            npass <= 14'd0; lp_cnt <= 14'd0; sp_cnt <= 14'd0; lkb <= 7'd0; lwbase <= 12'd0; lwk <= 12'd0; blkw <= 12'd0;
            lst_s <= 2'd0; lridx <= 5'd0; lb <= 1'b0; sb <= 1'b0; strm <= 1'b0; ready <= 2'b00; hold <= 3'd0;
            w_rd <= 1'b0; w_ra <= 12'd0; w_tag <= 8'd0; wv <= {(WL + 1){1'b0}};
            in_rd <= 1'b0; in_ra <= 11'd0; v <= {(LAST - 1){1'b0}}; mv <= 4'd0; pv[1] <= 1'b0;
            at <= 1'b0; MB <= 5'd1; MP <= 4'd1; lpv <= 1'b0; spv <= 1'b0;
            HC <= 4'd1; swait <= 1'b0; lh <= 3'd0; sh <= 3'd0; mhc <= 12'd0; ap_a <= 8'd0; ap_h <= 3'd0;
            cvm <= 1'b0; cp1 <= 1'b0; ctp <= 1'b0; ck <= 4'd1; ccb <= 4'd1; cls <= 2'd0; cw <= 8'd0; tx <= 8'd0; tr0 <= 1'b1;
            crk <= 11'd0; csx <= 11'd0; csy <= 11'd0; cb0 <= 11'd0; ckc <= 7'd0; kcol <= 7'd0; kyb <= 11'd0; ky0 <= 1'b1;
            ap_rd <= 1'b0; ap_we <= 1'b0; ap_w <= 5'd0; ap_b <= 4'd0; ap_st <= 2'd0; apv <= {RD_LAT{1'b0}};
        end else begin
            done <= 1'b0;
            err  <= 1'b0;
            w_rd <= 1'b0;
            in_rd <= 1'b0;
            ap_rd <= 1'b0;

            // read data / pipeline valid bits
            wv <= {w_rd, wv[1:WL]}; wt[1] <= w_tag;
            for (i = 2; i <= WL + 1; i = i + 1) wt[i] <= wt[i - 1];
            apv <= {ap_rd, apv[1:RD_LAT-1]};
            v <= {v[LAST-1:2], in_rd};
            for (i = LAST; i > 1; i = i - 1) begin
                tk[i] <= tk[i - 1]; oa[i] <= oa[i - 1]; fst[i] <= fst[i - 1]; lst[i] <= lst[i - 1];
                pb[i] <= pb[i - 1]; nbz[i] <= nbz[i - 1]; hf[i] <= hf[i - 1]; pv[i] <= pv[i - 1]; hd[i] <= hd[i - 1];
            end
            for (i = D; i > 1; i = i - 1) zr[i] <= zr[i - 1];
            o_en <= v[LAST] && lst[LAST] && !(at && !pv[LAST]);
            mv <= {v[LAST] && at && !pv[LAST], mv[1:3]};
            mf <= {nbz[LAST], mf[1:3]}; mh <= {hf[LAST], mh[1:3]};
            mt[1] <= tk[LAST];
            for (i = 2; i <= 4; i = i + 1) mt[i] <= mt[i - 1];

            // registered step sizes and the base words of the next pass (a pass is longer than
            // these take, and the first one starts after 32 weight words)
            mhc <= {3'd0, MB, 4'd0} * HC;
            crk <= ({3'd0, cw} << cls) * ccb;
            csx <= {7'd0, ccb} << cls;
            csy <= crk << cls;
            ckc <= ck * ccb;
            cb0 <= !cvm ? 11'd0 : 11'd0 - (ctp ? crk : 11'd0) - (cp1 ? {7'd0, ccb} : 11'd0);
            nibase <= at ? (spv ? (kb_l ? {8'd0, sh} + 11'd1 : ibase + 11'd1) : nb_l ? 11'd0 : {8'd0, sh}) :
                      kb_l ? cb0 : (cvm && kcol + 7'd1 == ckc) ? kyb + crk : ibase + 11'd1;
            nobase <= at ? (spv ? (kb_l ? 7'd0 : {4'd0, sh}) : nb_l ? {4'd0, sh} : obase + 7'd1) :
                      kb_l ? nb + 7'd1 : nb;

            case (state)
                S_IDLE: if (start) begin
                    pg_in <= in_page; pg_w <= w_page; pg_out <= out_page;
                    T <= len[8:0]; kb <= 7'd0; nb <= 7'd0; t <= 9'd0;
                    lkb <= 7'd0; lwbase <= 12'd0; lp_cnt <= 14'd0; sp_cnt <= 14'd0; lpv <= 1'b0; spv <= 1'b0;
                    lst_s <= 2'd0; lb <= 1'b0; sb <= 1'b0; strm <= 1'b0; ready <= 2'b00; hold <= 3'd0;
                    swait <= 1'b0; lh <= 3'd0; sh <= 3'd0; ibase <= 11'd0; obase <= 7'd0; kcol <= 7'd0; ky0 <= 1'b1;
                    cvm <= !attn && arg2[31]; ck <= arg2[3:0]; cls <= arg2[5:4]; cp1 <= arg2[6]; ctp <= arg2[6] && arg2[7];
                    ccb <= arg2[11:8]; cw <= arg2[23:16];
                    if (attn) begin
                        if (len == 16'd0 || len > 16'd256 || arg[7:0] == 8'd0 || arg[7:0] > 8'd16 ||
                            len * ((arg[4:0] + 5'd1) >> 1) > 16'd1024 || arg[19:16] == 4'd0 || arg[19:16] > 4'd8) begin
                            err <= 1'b1;
                        end else begin
                            busy <= 1'b1; at <= 1'b1;
                            MB <= arg[4:0]; MP <= (arg[4:0] + 5'd1) >> 1; HC <= arg[19:16]; zp <= 8'sd0;
                            npass <= {4'd0, {1'b0, arg[4:0] + 5'd1} & 6'h3E} * {10'd0, arg[19:16]};   // MP score + MP P V passes a head
                            ap_w <= 5'd0; ap_st <= 2'd0; ap_a <= 8'd0; ap_h <= 3'd0;
                            state <= arg[8] ? S_APARAM : S_RUN;
                        end
                    end else if (len == 16'd0 || len > 16'd256 || arg[7:0] == 8'd0 || arg[15:8] == 8'd0 || arg[0] || arg[8]) begin
                        err <= 1'b1;
                    end else begin
                        busy <= 1'b1; at <= 1'b0;
                        KB <= arg[7:1]; NB <= arg[15:9]; S <= arg[20:16]; zp <= arg[31:24];
                        npass <= arg[7:1] * arg[15:9];
                        blkw <= 12'd6 + {arg[7:1], 5'd0};
                        state <= S_RUN;
                    end
                    lwk <= attn ? 12'd0 : 12'd6;
                end

                // ATTN parameters and exp table: read a word, wait, (table) write its 16 bytes
                S_APARAM: case (ap_st)
                    2'd0: begin ap_rd <= 1'b1; ap_st <= 2'd1; end
                    2'd1: if (apv[RD_LAT]) begin
                        ap_buf <= ap_d;
                        if (ap_w == 5'd0) begin
                            m_sc[ap_h] <= ap_d[7:0]; s_sc[ap_h] <= ap_d[12:8]; kc[ap_h] <= ap_d[30:16]; rk[ap_h] <= ap_d[36:32];
                            ap_w <= 5'd1; ap_a <= ap_a + 8'd1; ap_st <= 2'd0;
                        end else begin
                            ap_b <= 4'd0; ap_we <= 1'b1; ap_st <= 2'd2;
                        end
                    end
                    default: begin
                        ap_b <= ap_b + 4'd1;
                        if (ap_b == 4'd15) begin
                            ap_we <= 1'b0;
                            ap_a <= ap_a + 8'd1; ap_st <= 2'd0;
                            if (ap_w != 5'd16) ap_w <= ap_w + 5'd1;
                            else begin
                                ap_w <= 5'd0; ap_h <= ap_h + 3'd1;
                                if ({1'b0, ap_h} + 4'd1 == HC) state <= S_RUN;
                            end
                        end
                    end
                endcase

                // loader and streamer side by side
                S_RUN: begin
                    // ---- loader: the next pass into the idle bank ----
                    if (hold != 3'd0) hold <= hold - 3'd1;
                    if (lst_s == 2'd0) begin
                        if (lp_cnt != npass && !ready[lb] && lp_cnt <= sp_cnt + 14'd1 && !(strm && sb == lb) && hold == 3'd0) begin
                            lridx <= 5'd0;
                            lst_s <= 2'd2;
                        end
                    end else if (lst_s == 2'd2) begin                   // 32 weight words (ATTN: K rows, then V rows)
                        w_rd <= 1'b1; w_ra <= lwk; w_tag <= {lpv, 1'b1, lb, lridx};
                        lwk <= lwk + (at ? {8'd0, HC} : 12'd1);
                        lridx <= lridx + 5'd1;
                        if (lridx == 5'd31) begin
                            if (!at && lplast) lst_s <= 2'd1;           // bias / M with the last kb
                            else begin
                                ready[lb] <= 1'b1;
                                lst_s <= 2'd0; lb <= ~lb; lp_cnt <= lp_cnt + 14'd1;
                                lkb <= lplast ? 7'd0 : lkb + 7'd1;
                                if (at && lplast) begin                 // K -> V of the head -> K of the next head
                                    lpv <= !lpv;
                                    if (lpv) lh <= lh + 3'd1;
                                    lwk <= lpv ? {9'd0, lh} + 12'd1 : mhc + {9'd0, lh};
                                end
                            end
                        end
                    end else begin                                      // 6 parameter words of the n-block
                        w_rd <= 1'b1; w_ra <= lwbase + {7'd0, lridx}; w_tag <= {2'b00, lb, lridx};
                        lridx <= lridx + 5'd1;
                        if (lridx == 5'd0) ready[lb] <= 1'b1;
                        if (lridx == 5'd5) begin
                            lst_s <= 2'd0; lb <= ~lb; lp_cnt <= lp_cnt + 14'd1;
                            lkb <= 7'd0; lwbase <= lwbase + blkw; lwk <= lwbase + blkw + 12'd6;
                        end
                    end

                    // ---- streamer: one token word per cycle ----
                    if (cvm && sp_cnt == 14'd0 && !strm) begin ibase <= cb0; kyb <= cb0; end
                    if (!strm) begin
                        // accumulator distance (or nothing in flight); a head's scores must be complete before P V
                        if (sp_cnt != npass && ready[sb] && ((T >= 9'd8 && !swait) || pipe_empty)) begin
                            strm <= 1'b1; t <= 9'd0; ready[sb] <= 1'b0; swait <= 1'b0;
                            in_ptr <= ibase; rowp <= ibase;
                            out_ptr <= {4'd0, obase}; tx <= 8'd0; tr0 <= 1'b1;
                        end
                    end else begin
                        in_rd <= 1'b1; in_ra <= in_ptr;
                        tk[1] <= t[7:0]; oa[1] <= out_ptr; hd[1] <= sh;
                        fst[1] <= (kb == 7'd0); lst[1] <= kb_l;
                        pb[1] <= sb; nbz[1] <= (nb == 7'd0); pv[1] <= spv;
                        hf[1] <= at && MB[0] && (spv ? kb_l : nb_l);
                        zr[1] <= cvm && ((ctp && ky0 && tr0) || (cp1 && kcol < {3'd0, ccb} && tx == 8'd0));
                        out_ptr <= out_ptr + out_step;
                        if (cvm && tx + 8'd1 == cw) begin               // next token row of the tile
                            in_ptr <= rowp + csy; rowp <= rowp + csy; tx <= 8'd0; tr0 <= 1'b0;
                        end else begin
                            in_ptr <= in_ptr + in_step; tx <= tx + 8'd1;
                        end
                        t <= t + 9'd1;
                        if (pass_end) begin                             // pass streamed: the next one follows at once if loaded
                            sb <= ~sb; sp_cnt <= sp_n; hold <= HOLD; t <= 9'd0; tx <= 8'd0; tr0 <= 1'b1;
                            kb <= kb_l ? 7'd0 : kb + 7'd1;
                            if (kb_l) nb <= nb_l ? 7'd0 : nb + 7'd1;
                            if (at && kb_l && nb_l) begin
                                spv <= !spv;
                                if (spv) sh <= sh + 3'd1;
                            end
                            ibase <= nibase; rowp <= nibase; in_ptr <= nibase;
                            obase <= nobase; out_ptr <= {4'd0, nobase};
                            if (kb_l) begin kcol <= 7'd0; ky0 <= 1'b1; kyb <= nibase; end
                            else if (kcol + 7'd1 == ckc) begin kcol <= 7'd0; ky0 <= 1'b0; kyb <= nibase; end
                            else kcol <= kcol + 7'd1;
                            swait <= pv_first;
                            if (sp_n != npass && ready[~sb] && T >= 9'd8 && !pv_first)
                                ready[~sb] <= 1'b0;
                            else
                                strm <= 1'b0;
                        end
                    end

                    // ---- every pass streamed and out of the pipeline ----
                    if (sp_cnt == npass && !strm && pipe_empty && wv == {(WL + 1){1'b0}} && !w_rd && lst_s == 2'd0) begin
                        busy <= 1'b0; done <= 1'b1; state <= S_IDLE;
                    end
                end

                default: state <= S_IDLE;
            endcase

            if (abort) begin
                state <= S_IDLE; busy <= 1'b0; done <= 1'b0; err <= 1'b0; at <= 1'b0;
                v <= {(LAST - 1){1'b0}}; in_rd <= 1'b0; w_rd <= 1'b0; wv <= {(WL + 1){1'b0}};
                strm <= 1'b0; lst_s <= 2'd0; ready <= 2'b00; mv <= 4'd0; o_en <= 1'b0;
                ap_rd <= 1'b0; ap_we <= 1'b0; apv <= {RD_LAT{1'b0}};
            end
        end
    end

endmodule


// Two 8-term INT8 dot products with a shared operand vector a in eight cascaded
// DSP48E2 (phase 7.1; four in phase 6.1): stage i adds
//   (bh_i * 2^18 + bl_i) * a_i = bh_i a_i * 2^18 + bl_i a_i
// The lower 18 bits hold sum bl a (-130048 .. 2^17; the pattern 100..0 is + 2^17); when it is
// negative it borrows one from the upper field. Operand i must arrive i cycles after
// operand 0. Registers: inputs, pre-adder, M, P: p is valid 11 cycles after operand 0.
(* use_dsp = "yes" *)
module seg_accel_dot8x2 (
    input  wire               clk,
    input  wire [63:0]        a,
    input  wire [63:0]        bl,
    input  wire [63:0]        bh,
    output wire signed [47:0] p
);
    genvar g;
    generate
        for (g = 0; g < 8; g = g + 1) begin : s
            reg signed [7:0]  xa, xl, xh, a2;
            reg signed [26:0] ad;
            reg signed [34:0] m;
            reg signed [47:0] ps;
            wire signed [26:0] xhs = {xh[7], xh, 18'd0};
            always @(posedge clk) begin
                xa <= a[g * 8 +: 8]; xl <= bl[g * 8 +: 8]; xh <= bh[g * 8 +: 8];
                a2 <= xa;
                ad <= xhs + xl;
                m  <= ad * a2;
            end
            if (g == 0) begin : f always @(posedge clk) ps <= m; end
            else        begin : n always @(posedge clk) ps <= m + s[g - 1].ps; end
        end
    endgenerate
    assign p = s[7].ps;
endmodule


// One INT8 x INT8 multiplier with a registered product, kept in a DSP48E2
// (seg_accel_dw.v; without use_dsp Vivado builds these from LUTs).
(* use_dsp = "yes" *)
module seg_accel_mul8 (
    input  wire              clk,
    input  wire signed [7:0] a,
    input  wire signed [7:0] b,
    output reg  signed [15:0] p
);
    always @(posedge clk) p <= a * b;
endmodule
