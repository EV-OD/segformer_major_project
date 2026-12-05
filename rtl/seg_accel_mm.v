// Matmul unit (ARCHITECTURE.md §5.6, phase 4): 16 x 16 INT8 weight-stationary array,
// and the fused attention of one head (ATTN mode, phase 5.3, §5.10).
//
// MATMUL tile:  out[t][n] = requant( sum_k in[t][k] * W[n][k] + bias[n] )
//   t = 0..T-1 tokens (T = len, 1..256), k = 0..16*KB-1 input channels,
//   n = 0..16*NB-1 output channels of the weight chunk in the w page.
//   requant: y = sat8( (((acc + bias[n]) * M[n] + round) >>> S) + zp ),
//   bias INT32 and M INT16 per output channel, S and zp per layer.
//
// eng_arg: [7:0] KB = C_in / 16, [15:8] NB = output channels in the chunk / 16,
//          [20:16] S, [31:24] zp (signed).
//
// Page layouts (128-bit words, byte i = bits 8i+7:8i):
//   in page : token t, channels 16kb..16kb+15  at word t*KB + kb      (token-major, as in DDR)
//   w page  : n-block nb at word nb*(6 + 16*KB):
//               words 0-3  bias[16] INT32 (word w: bias[4w+q] at bits 32q)
//               words 4-5  M[16] INT16    (word 4+w: M[8w+q] at bits 16q)
//               then for kb = 0..KB-1, j = 0..15: word = W[16nb+j][16kb .. 16kb+15]
//   out page: token t, channels 16nb..16nb+15 at word t*NB + nb
// scripts/mm_ref.py writes this layout and is the reference model. A chunk larger
// than one page (phase 5.4: K = 2048, 16 * 2054 bytes) continues in page w_page + 1
// (weight word w >= 2048 is word w - 2048 there).
//
// Schedule: passes (nb, kb) in order; a pass streams the T tokens' kb words (one
// token per cycle = 256 MACs per cycle) through 16 weight rows and adds to the
// INT32 accumulator of each token (accbuf, BRAM); after the last kb the sum goes
// through bias + requant and is written to the out page.
// Phase 5.7: two weight banks (wreg, bias, M). A loader fills the idle bank with
// the next pass (16 weight words; for the last kb of an n-block also its 6
// parameter words) through the w port while the streamer runs the current pass
// from the other bank through the in port, so passes follow each other with no
// drain. Every token carries its bank down the pipeline (pb). The loader reuses a
// bank only when no token of it is in stages 1 .. D+6. Consecutive passes reach a
// token's accumulator T cycles apart (read at D+3, written at D+5), so T >= 8 is
// safe; smaller tiles wait for the pipeline between passes.
//
// ATTN (attn = 1, op 0x21): one head (d = 32) of T query tokens against M = 16*MB keys,
// bit-exact with scripts/int_ops.py attention_ref. eng_arg: [7:0] MB (1..16),
// [8] load the parameters (first tile of a head). T * MB <= 1024.
//   in page : Q, token t dims 16kb.. at word 2t + kb
//   w page  : K, key j at words 2j, 2j+1; V right after it, key j at 2M + 2j, 2j+1
//             (one 2D LOAD of 2M rows); parameters at word 1024: {Rk, Kc, S_sc, M_sc}
//             word, then the exp table (16 words)
//   out page: ctx, token t dims 16nb.. at word 2t + nb
//   1 scores : passes (nb = key block 0..MB-1, kb = 0..1), weights = 16 K rows (as
//              stored), tokens = Q words; sc = sat8((acc * M_sc + rnd) >> S_sc) into
//              the local score buffer sbuf[t*MB + nb]; running row max in maxbuf[t]
//   2 softmax: every sbuf word: e = exp_table[max - sc] (16 lane copies) written back,
//              row sum, reciprocal r = min((Kc * RT[m] + 2^12) >> 13, 2^17 - 1) with
//              sum = m 2^x (seg_accel_recip_rom), shift Rk + 11 + x -> rbuf[t]
//   3 P V    : passes (nb = dim block 0..1, kb = key block 0..MB-1), weights = V
//              transposed while loading (16 key words -> 16 columns), tokens = e words
//              from sbuf; ctx = sat8((acc * r[t] + rnd) >> shift[t]) -> out page
//
// Pipeline of one token word, stage k = k-th cycle from the one that presents
// the read address (stage 1, in_rd); v[k] = stage k holds a token; D = 1 + RD_LAT:
//   D    page data -> d_a                  D+1  256 products     D+2  2 x 8-term sums per n
//   D+3  16 dot products, accbuf read      D+4  acc = psum (+ accbuf)
//   D+5  not last kb: accbuf write | last kb: acc + bias          D+6  x M (ATTN P V: x r[t])
//   D+7  round, shift                      D+8  zp, saturate -> res
//   D+9  write the out word (ATTN scores: sbuf)
// The w port data is registered once more before it reaches the array (WL = RD_LAT + 1).
`timescale 1ns / 1ps

module seg_accel_mm (
    input  wire         clk,
    input  wire         rst,
    input  wire         abort,
    input  wire         start,
    input  wire         attn,                   // with start: ATTN (op 0x21) instead of MATMUL
    input  wire [31:0]  arg,
    input  wire [3:0]   in_page,
    input  wire [3:0]   w_page,
    input  wire [3:0]   out_page,
    input  wire [15:0]  len,
    output reg          busy,
    output reg          done,
    output reg          err,

    output wire         in_en,
    output wire [15:0]  in_addr,
    input  wire [127:0] in_dout,
    output wire         w_en,
    output wire [15:0]  w_addr,
    input  wire [127:0] w_dout,
    output wire         o_en,
    output wire [15:0]  o_addr,
    output wire [127:0] o_din
);

    localparam [2:0] S_IDLE = 3'd0, S_RUN = 3'd1, S_APARAM = 3'd5, S_SMAX = 3'd6;
    localparam integer RD_LAT = 4;              // page read latency (router_b registers both ways, phase 4.4)
    localparam integer D = RD_LAT + 1;          // stage with the page data
    localparam integer LAST = D + 9;            // stages 2 .. LAST tracked in v
    localparam integer WL = RD_LAT + 1;         // w read -> registered data

    reg  [2:0]  state;
    reg  [7:0]  KB, NB, kb, nb;
    reg  [4:0]  S;
    reg  signed [7:0] zp;
    reg  [8:0]  T, t;
    reg  [3:0]  pg_in, pg_w, pg_out;
    reg  [10:0] in_ptr, out_ptr;
    // phase 5.7: loader (next pass into the idle bank) and streamer (current pass)
    reg  [15:0] npass, lp_cnt, sp_cnt;           // passes in the phase / loaded / streamed
    reg  [7:0]  lnb, lkb;                       // pass the loader works on
    reg  [11:0] lwbase;                         // its n-block's first word in the w page(s)
    reg  [1:0]  lst_s;                          // loader: 0 idle, 1 parameters, 2 weights
    reg  [4:0]  lridx;
    reg         lb, sb, strm;                   // loader bank, streamer bank, streaming
    reg  [1:0]  ready;                          // bank holds the next pass to stream
    reg         bank_busy0, bank_busy1;         // a token of the bank in stages 1 .. D+6

    // ---------------- ATTN mode ----------------
    reg         at;                             // ATTN tile in progress
    reg         ph_pv;                          // phase 3 (P V); 0 = phase 1 (scores)
    reg  [4:0]  MB;
    reg  [10:0] sm_tot;                         // T * MB score words
    reg  [7:0]  m_sc;
    reg  [4:0]  s_sc, rk;
    reg  [14:0] kc;
    reg         sc_init;                        // load bias = 0, M = M_sc for the score passes
    wire        sc_ph = at && !ph_pv;
    wire        pv_ph = at && ph_pv;
    // parameter / exp table load
    reg         ap_rd, ap_we;
    reg  [4:0]  ap_w;                           // word 0 = parameters, 1..16 = table
    reg  [3:0]  ap_b;
    reg  [1:0]  ap_st;
    reg  [1:RD_LAT] apv;
    reg  [127:0] ap_buf;
    // score buffer, row max, per-row reciprocal and shift
    (* ram_style = "block" *) reg [127:0] sbuf [0:1023];
    reg  [9:0]  sb_ra;
    reg  [127:0] sb_q, sbd1, sbd2, sbd3;        // read data, delayed to stage D
    reg         sb_we;
    reg  [9:0]  sb_wa;
    reg  [127:0] sb_wd;
    reg  [7:0]  maxbuf [0:255];
    reg  [16:0] rbuf_r [0:255];
    reg  [5:0]  rbuf_sh [0:255];
    reg         mxv, mxfirst;
    reg  [7:0]  mxt;
    reg  signed [7:0] mxw;
    // softmax pipeline
    reg  [10:0] sm_a;                           // next score word to read (0 .. T * MB)
    reg  [7:0]  sm_t;
    reg  [3:0]  sm_w;
    reg         s0_v, s1_v, s2_v, s2_last;
    reg  [9:0]  s0_a, s1_a;
    reg  [7:0]  s0_t, s1_t, s2_t;
    reg  [3:0]  s0_w, s1_w, s2_w;
    reg  [7:0]  s0_mx;
    reg  [127:0] e1;
    reg  [10:0] ws2;
    reg  [14:0] racc;
    wire        sm_issue = (state == S_SMAX) && sm_a != sm_tot;
    reg         rc_v, r1_v, r2_v, r3_v;
    reg  [14:0] rc_sum;
    reg  [7:0]  rc_t, r1_t, r2_t, r3_t;
    reg  signed [3:0] r1_x, r2_x, r3_x;
    reg  [8:0]  r1_i;
    reg  [30:0] r3_p;
    wire [15:0] rt_q;
    seg_accel_recip_rom u_rcp (.clk(clk), .i(r1_i), .t(rt_q));
    // P V output stage: r and shift of the token
    reg  [16:0] r_q;
    reg  [5:0]  sh_q, sh_q2;

    // ---------------- w port reads: parameters and weights ----------------
    reg         w_rd;
    reg  [11:0] w_ra;
    reg  [6:0]  w_tag;                          // [6] last word of the pass, [5] bank, [4:0] 0-5 parameter / 16-31 weight row
    reg  [1:WL] wv;                            // w read issued k cycles ago
    reg  [6:0]  wt [1:WL];
    reg  [127:0] wdq;                           // w port data, registered
    reg  [127:0] wreg0 [0:15], wreg1 [0:15];    // two weight banks
    reg  signed [31:0] bias0 [0:15], bias1 [0:15];
    reg  signed [15:0] mul0  [0:15], mul1  [0:15];
    reg         wbq;                            // bank of the token at the array input

    // ---------------- token pipeline ----------------
    reg         in_rd;
    reg  [10:0] in_ra;
    reg  [LAST:2] v;
    reg  [7:0]  tk   [1:LAST];                  // token index
    reg  [10:0] oa   [1:LAST];                  // out word address
    reg  [1:LAST] fst, lst;                     // first / last kb pass
    reg  [1:LAST] pb, nbz;                      // bank of the token's pass; pass of n-block 0
    reg  [127:0] d_a;
    wire signed [15:0] prod [0:255];            // 256 multipliers, one DSP48E2 each (seg_accel_mul8)
    reg  signed [19:0] s8   [0:31];
    reg  signed [31:0] psum [0:15];
    reg  [511:0] acc_rd;
    reg  signed [31:0] acc  [0:15];
    reg  signed [32:0] vb   [0:15];
    reg  signed [47:0] pm   [0:15];
    reg  signed [47:0] shv  [0:15];             // rounded and shifted
    reg  [127:0] res;

    (* ram_style = "block" *) reg [511:0] accbuf [0:255];

    // the 16 x 16 array: product (n = j, k = i) registered in its DSP (stage 4)
    genvar gj, gi;
    generate
        for (gj = 0; gj < 16; gj = gj + 1) begin : g_n
            for (gi = 0; gi < 16; gi = gi + 1) begin : g_k
                seg_accel_mul8 u_mul (.clk(clk), .a(d_a[gi * 8 +: 8]),
                                      .b(wbq ? wreg1[gj][gi * 8 +: 8] : wreg0[gj][gi * 8 +: 8]),
                                      .p(prod[gj * 16 + gi]));
            end
        end
    endgenerate

    // exp table, one copy per lane (LUTRAM); softmax stage 1 looks up max - sc
    generate
        for (gj = 0; gj < 16; gj = gj + 1) begin : g_exp
            reg [7:0] tab [0:255];
            always @(posedge clk) begin
                if (ap_we) tab[{ap_w[3:0] - 4'd1, ap_b}] <= ap_buf[ap_b * 8 +: 8];
                e1[gj * 8 +: 8] <= tab[s0_mx - sb_q[gj * 8 +: 8]];
            end
        end
    endgenerate

    assign in_en   = in_rd && !pv_ph;               // P V tokens come from sbuf
    assign in_addr = {1'b0, pg_in, in_ra};
    assign w_en    = w_rd || ap_rd;
    assign w_addr  = ap_rd ? {1'b0, pg_w, 11'd1024 + {6'd0, ap_w}} : {1'b0, pg_w + {3'd0, w_ra[11]}, w_ra[10:0]};

    // tokens of each bank still using its weights / parameters (stages 1 .. D+6)
    integer q;
    always @(*) begin
        bank_busy0 = in_rd && !pb[1];
        bank_busy1 = in_rd &&  pb[1];
        for (q = 2; q <= D + 6; q = q + 1) begin
            bank_busy0 = bank_busy0 | (v[q] && !pb[q]);
            bank_busy1 = bank_busy1 | (v[q] &&  pb[q]);
        end
    end
    wire lb_busy = lb ? bank_busy1 : bank_busy0;
    wire pipe_empty = (v == {(LAST - 1){1'b0}}) && !in_rd;
    assign o_en    = v[LAST] && lst[LAST] && !sc_ph;    // written once, after the last kb pass
    assign o_addr  = {1'b0, pg_out, oa[LAST]};
    assign o_din   = res;

    wire signed [47:0] rnd    = (S == 5'd0) ? 48'sd0 : (48'sd1 <<< (S - 5'd1));
    wire signed [47:0] rnd_pv = 48'sd1 <<< (sh_q2 - 6'd1);
    function [7:0] sat8(input signed [47:0] x);
        sat8 = (x > 48'sd127) ? 8'h7F : (x < -48'sd128) ? 8'h80 : x[7:0];
    endfunction
    function signed [7:0] smax(input signed [7:0] a, input signed [7:0] b);
        smax = (b > a) ? b : a;
    endfunction
    function [3:0] bitlen15(input [14:0] x);
        integer b;
        begin
            bitlen15 = 4'd0;
            for (b = 0; b < 15; b = b + 1) if (x[b]) bitlen15 = b + 1;
        end
    endfunction

    // largest score of the result word (ATTN phase 1): 4-level tree
    wire signed [7:0] mt1 [0:7], mt2 [0:3], mt3 [0:1];
    wire signed [7:0] wm = smax(mt3[0], mt3[1]);
    genvar gm;
    generate
        for (gm = 0; gm < 8; gm = gm + 1) begin : g_mt1 assign mt1[gm] = smax(res[gm * 16 +: 8], res[gm * 16 + 8 +: 8]); end
        for (gm = 0; gm < 4; gm = gm + 1) begin : g_mt2 assign mt2[gm] = smax(mt1[2 * gm], mt1[2 * gm + 1]); end
        for (gm = 0; gm < 2; gm = gm + 1) begin : g_mt3 assign mt3[gm] = smax(mt2[2 * gm], mt2[2 * gm + 1]); end
    endgenerate
    integer i, j;

    // word sum of the 16 e values (softmax stage 2)
    reg [10:0] ws_c;
    always @(*) begin
        ws_c = 11'd0;
        for (j = 0; j < 16; j = j + 1) ws_c = ws_c + {3'd0, e1[j * 8 +: 8]};
    end

    always @(posedge clk) begin
        // ---- datapath (no reset needed; qualified by v) ----
        if (v[D]) begin d_a <= pv_ph ? sbd3 : in_dout; wbq <= pb[D]; end
        for (j = 0; j < 32; j = j + 1)
            s8[j] <= prod[j * 8 + 0] + prod[j * 8 + 1] + prod[j * 8 + 2] + prod[j * 8 + 3] +
                     prod[j * 8 + 4] + prod[j * 8 + 5] + prod[j * 8 + 6] + prod[j * 8 + 7];
        for (j = 0; j < 16; j = j + 1) psum[j] <= s8[2 * j] + s8[2 * j + 1];
        acc_rd <= accbuf[tk[D + 3]];
        for (j = 0; j < 16; j = j + 1)
            acc[j] <= (fst[D + 4] ? 32'sd0 : $signed(acc_rd[j * 32 +: 32])) + psum[j];
        if (v[D + 5] && !lst[D + 5])
            accbuf[tk[D + 5]] <= {acc[15], acc[14], acc[13], acc[12], acc[11], acc[10], acc[9], acc[8],
                              acc[7], acc[6], acc[5], acc[4], acc[3], acc[2], acc[1], acc[0]};
        for (j = 0; j < 16; j = j + 1) vb[j] <= acc[j] + (pb[D + 5] ? bias1[j] : bias0[j]);
        r_q <= rbuf_r[tk[D + 5]]; sh_q <= rbuf_sh[tk[D + 5]]; sh_q2 <= sh_q;
        for (j = 0; j < 16; j = j + 1)
            pm[j] <= vb[j] * (pv_ph ? $signed({1'b0, r_q}) : $signed(pb[D + 6] ? mul1[j] : mul0[j]));
        for (j = 0; j < 16; j = j + 1)
            shv[j] <= pv_ph ? (pm[j] + rnd_pv) >>> sh_q2 : (pm[j] + rnd) >>> S;
        for (j = 0; j < 16; j = j + 1)
            res[j * 8 +: 8] <= pv_ph ? sat8(shv[j]) : sat8(shv[j] + zp);

        // ---- w port data: registered RD_LAT cycles after the read, used at WL ----
        wdq <= w_dout;
        if (wv[WL]) begin
            if (wt[WL][4]) begin
                if (pv_ph) begin                        // V transposed: key word i -> column i
                    for (j = 0; j < 16; j = j + 1)
                        if (wt[WL][5]) wreg1[j][wt[WL][3:0] * 8 +: 8] <= wdq[j * 8 +: 8];
                        else           wreg0[j][wt[WL][3:0] * 8 +: 8] <= wdq[j * 8 +: 8];
                end else if (wt[WL][5]) wreg1[wt[WL][3:0]] <= wdq;
                else                    wreg0[wt[WL][3:0]] <= wdq;
            end else if (wt[WL][3:0] < 4'd4) begin
                for (j = 0; j < 4; j = j + 1)
                    if (wt[WL][5]) bias1[wt[WL][1:0] * 4 + j] <= wdq[j * 32 +: 32];
                    else           bias0[wt[WL][1:0] * 4 + j] <= wdq[j * 32 +: 32];
            end else begin
                for (j = 0; j < 8; j = j + 1)
                    if (wt[WL][5]) mul1[(wt[WL][3:0] - 4'd4) * 8 + j] <= wdq[j * 16 +: 16];
                    else           mul0[(wt[WL][3:0] - 4'd4) * 8 + j] <= wdq[j * 16 +: 16];
            end
        end
        if (sc_init) for (j = 0; j < 16; j = j + 1) begin
            bias0[j] <= 32'sd0; mul0[j] <= {8'd0, m_sc}; bias1[j] <= 32'sd0; mul1[j] <= {8'd0, m_sc};
        end

        // ---- score buffer: read port (stream or softmax), write port (scores or e) ----
        sb_q <= sbuf[sb_ra];
        sbd1 <= sb_q; sbd2 <= sbd1; sbd3 <= sbd2;
        if (sb_we) sbuf[sb_wa] <= sb_wd;
        if (mxv) maxbuf[mxt] <= mxfirst ? mxw : smax($signed(maxbuf[mxt]), mxw);
        if (r3_v) begin
            rbuf_r[r3_t]  <= ((r3_p + 31'd4096) >> 13) > 31'd131071 ? 17'd131071 : (r3_p + 31'd4096) >> 13;
            rbuf_sh[r3_t] <= {1'b0, rk} + 6'd11 + {{2{r3_x[3]}}, r3_x};
        end
    end

    // score buffer address / write muxes
    always @(*) begin
        sb_ra = (state == S_SMAX) ? sm_a[9:0] : in_ra[9:0];
        sb_we = 1'b0; sb_wa = oa[LAST][9:0]; sb_wd = res;
        if (v[LAST] && lst[LAST] && sc_ph) sb_we = 1'b1;
        else if (s1_v) begin sb_we = 1'b1; sb_wa = s1_a; sb_wd = e1; end
    end

    always @(posedge clk) begin
        if (rst) begin
            state <= S_IDLE; busy <= 1'b0; done <= 1'b0; err <= 1'b0;
            KB <= 8'd0; NB <= 8'd0; kb <= 8'd0; nb <= 8'd0; S <= 5'd0; zp <= 8'sd0;
            T <= 9'd0; t <= 9'd0; pg_in <= 4'd0; pg_w <= 4'd0; pg_out <= 4'd0;
            in_ptr <= 11'd0; out_ptr <= 11'd0;
            npass <= 16'd0; lp_cnt <= 16'd0; sp_cnt <= 16'd0; lnb <= 8'd0; lkb <= 8'd0; lwbase <= 12'd0;
            lst_s <= 2'd0; lridx <= 5'd0; lb <= 1'b0; sb <= 1'b0; strm <= 1'b0; ready <= 2'b00;
            w_rd <= 1'b0; w_ra <= 12'd0; w_tag <= 7'd0; wv <= {WL{1'b0}};
            in_rd <= 1'b0; in_ra <= 11'd0; v <= {(LAST - 1){1'b0}};
            at <= 1'b0; ph_pv <= 1'b0; MB <= 5'd1; sm_tot <= 11'd0;
            m_sc <= 8'd0; s_sc <= 5'd0; rk <= 5'd0; kc <= 15'd0; sc_init <= 1'b0;
            ap_rd <= 1'b0; ap_we <= 1'b0; ap_w <= 5'd0; ap_b <= 4'd0; ap_st <= 2'd0; apv <= {RD_LAT{1'b0}};
            mxv <= 1'b0; sm_a <= 11'd0; sm_t <= 8'd0; sm_w <= 4'd0;
            s0_v <= 1'b0; s1_v <= 1'b0; s2_v <= 1'b0; rc_v <= 1'b0; r1_v <= 1'b0; r2_v <= 1'b0; r3_v <= 1'b0;
        end else begin
            done <= 1'b0;
            err  <= 1'b0;
            w_rd <= 1'b0;
            in_rd <= 1'b0;
            ap_rd <= 1'b0;
            sc_init <= 1'b0;

            // read data / pipeline valid bits
            wv[1] <= w_rd; wt[1] <= w_tag;
            for (i = 2; i <= WL; i = i + 1) begin wv[i] <= wv[i - 1]; wt[i] <= wt[i - 1]; end
            apv <= {ap_rd, apv[1:RD_LAT-1]};
            if (wv[WL] && wt[WL][6]) ready[wt[WL][5]] <= 1'b1;
            if (state == S_RUN && !strm && sp_cnt != npass && ready[sb] && (T >= 9'd8 || pipe_empty))
                ready[sb] <= 1'b0;                                  // the streamer took the pass
            v <= {v[LAST-1:2], in_rd};
            for (i = LAST; i > 1; i = i - 1) begin
                tk[i] <= tk[i - 1]; oa[i] <= oa[i - 1]; fst[i] <= fst[i - 1]; lst[i] <= lst[i - 1];
                pb[i] <= pb[i - 1]; nbz[i] <= nbz[i - 1];
            end

            // ATTN phase 1: row max of the scores (one cycle after the sbuf write)
            mxv <= v[LAST] && lst[LAST] && sc_ph;
            mxt <= tk[LAST]; mxw <= wm; mxfirst <= nbz[LAST];

            // ATTN phase 2: softmax pipeline (issue -> s0 -> s1 -> s2 -> row sum -> reciprocal)
            s0_v <= sm_issue;
            s0_a <= sm_a[9:0]; s0_t <= sm_t; s0_w <= sm_w; s0_mx <= maxbuf[sm_t];
            s1_v <= s0_v; s1_a <= s0_a; s1_t <= s0_t; s1_w <= s0_w;
            s2_v <= s1_v; s2_t <= s1_t; s2_w <= s1_w; s2_last <= (s1_w == MB[3:0] - 4'd1);
            if (s1_v) ws2 <= ws_c;
            rc_v <= 1'b0;
            if (s2_v) begin
                racc <= (s2_w == 4'd0 ? 15'd0 : racc) + {4'd0, ws2};
                if (s2_last) begin rc_v <= 1'b1; rc_sum <= (s2_w == 4'd0 ? 15'd0 : racc) + {4'd0, ws2}; rc_t <= s2_t; end
            end
            r1_v <= rc_v; r1_t <= rc_t;
            if (rc_v) begin
                r1_x <= $signed({1'b0, bitlen15(rc_sum)}) - 4'sd10;
                r1_i <= (bitlen15(rc_sum) >= 4'd10) ? rc_sum >> (bitlen15(rc_sum) - 4'd10)
                                                    : rc_sum << (4'd10 - bitlen15(rc_sum));
            end
            r2_v <= r1_v; r2_t <= r1_t; r2_x <= r1_x;
            r3_v <= r2_v; r3_t <= r2_t; r3_x <= r2_x; r3_p <= kc * rt_q;

            case (state)
                S_IDLE: if (start) begin
                    if (attn) begin
                        if (len == 16'd0 || len > 16'd256 || arg[7:0] == 8'd0 || arg[7:0] > 8'd16 ||
                            len * arg[4:0] > 16'd1024) begin
                            err <= 1'b1;
                        end else begin
                            busy <= 1'b1; at <= 1'b1; ph_pv <= 1'b0;
                            MB <= arg[4:0]; KB <= 8'd2; NB <= {3'd0, arg[4:0]}; zp <= 8'sd0;
                            T <= len[8:0]; sm_tot <= len[10:0] * arg[4:0];
                            pg_in <= in_page; pg_w <= w_page; pg_out <= out_page;
                            nb <= 8'd0; kb <= 8'd0; npass <= {11'd0, arg[4:0], 1'b0};   // MB x 2 score passes
                            lnb <= 8'd0; lkb <= 8'd0; lwbase <= 12'd0; lp_cnt <= 16'd0; sp_cnt <= 16'd0;
                            lst_s <= 2'd0; lb <= 1'b0; sb <= 1'b0; strm <= 1'b0; ready <= 2'b00;
                            if (arg[8]) begin
                                ap_w <= 5'd0; ap_st <= 2'd0; state <= S_APARAM;
                            end else begin
                                sc_init <= 1'b1; S <= s_sc; state <= S_RUN;
                            end
                        end
                    end else if (len == 16'd0 || len > 16'd256 || arg[7:0] == 8'd0 || arg[15:8] == 8'd0) begin
                        err <= 1'b1;
                    end else begin
                        busy <= 1'b1; at <= 1'b0; ph_pv <= 1'b0;
                        KB <= arg[7:0]; NB <= arg[15:8]; S <= arg[20:16]; zp <= arg[31:24];
                        T <= len[8:0];
                        pg_in <= in_page; pg_w <= w_page; pg_out <= out_page;
                        nb <= 8'd0; kb <= 8'd0; npass <= arg[7:0] * arg[15:8];
                        lnb <= 8'd0; lkb <= 8'd0; lwbase <= 12'd0; lp_cnt <= 16'd0; sp_cnt <= 16'd0;
                        lst_s <= 2'd0; lb <= 1'b0; sb <= 1'b0; strm <= 1'b0; ready <= 2'b00;
                        state <= S_RUN;
                    end
                end

                // ATTN parameters and exp table: read a word, wait, (table) write its 16 bytes
                S_APARAM: case (ap_st)
                    2'd0: begin ap_rd <= 1'b1; ap_st <= 2'd1; end
                    2'd1: if (apv[RD_LAT]) begin
                        ap_buf <= w_dout;
                        if (ap_w == 5'd0) begin
                            m_sc <= w_dout[7:0]; s_sc <= w_dout[12:8]; kc <= w_dout[30:16]; rk <= w_dout[36:32];
                            ap_w <= 5'd1; ap_st <= 2'd0;
                        end else begin
                            ap_b <= 4'd0; ap_we <= 1'b1; ap_st <= 2'd2;
                        end
                    end
                    default: begin
                        ap_b <= ap_b + 4'd1;
                        if (ap_b == 4'd15) begin
                            ap_we <= 1'b0;
                            if (ap_w == 5'd16) begin
                                sc_init <= 1'b1; S <= s_sc; state <= S_RUN;
                            end else begin
                                ap_w <= ap_w + 5'd1; ap_st <= 2'd0;
                            end
                        end
                    end
                endcase

                // loader and streamer side by side (phase 5.7)
                S_RUN: begin
                    // ---- loader: the next pass into the idle bank ----
                    if (lst_s == 2'd0) begin
                        if (lp_cnt != npass && !ready[lb] && lp_cnt <= sp_cnt + 16'd1 && !lb_busy &&
                            !(strm && sb == lb)) begin
                            lridx <= 5'd0;
                            lst_s <= (!at && lkb == KB - 8'd1) ? 2'd1 : 2'd2;   // M / bias with the last kb
                        end
                    end else if (lst_s == 2'd1) begin                   // 6 parameter words of n-block lnb
                        w_rd <= 1'b1; w_ra <= lwbase + {7'd0, lridx}; w_tag <= {1'b0, lb, lridx};
                        if (lridx == 5'd5) begin lridx <= 5'd0; lst_s <= 2'd2; end
                        else lridx <= lridx + 5'd1;
                    end else begin                                      // 16 weight words of (lnb, lkb)
                        w_rd <= 1'b1;
                        w_ra <= !at   ? lwbase + 12'd6 + {1'b0, lkb[6:0], 4'd0} + {8'd0, lridx[3:0]} :
                                ph_pv ? {2'b0, MB, 5'd0} + {3'b000, lkb[3:0], lridx[3:0], lnb[0]} :  // V key 16kb+r, word nb
                                        {3'b000, lnb[3:0], lridx[3:0], lkb[0]};   // K key 16nb+r, word kb
                        w_tag <= {lridx[3:0] == 4'd15, lb, 1'b1, lridx[3:0]};
                        if (lridx == 5'd15) begin
                            lst_s <= 2'd0; lb <= ~lb; lp_cnt <= lp_cnt + 16'd1;
                            if (lkb + 8'd1 != KB) lkb <= lkb + 8'd1;
                            else begin
                                lkb <= 8'd0; lnb <= lnb + 8'd1;
                                lwbase <= lwbase + 12'd6 + {1'b0, KB[6:0], 4'd0};
                            end
                        end else lridx <= lridx + 5'd1;
                    end

                    // ---- streamer: one token word per cycle ----
                    if (!strm) begin
                        if (sp_cnt != npass && ready[sb] && (T >= 9'd8 || pipe_empty)) begin
                            strm <= 1'b1; t <= 9'd0;
                            in_ptr <= {3'd0, kb}; out_ptr <= {3'd0, nb};
                        end
                    end else begin
                        in_rd <= 1'b1; in_ra <= in_ptr;
                        tk[1] <= t[7:0]; oa[1] <= out_ptr;
                        fst[1] <= (kb == 8'd0); lst[1] <= (kb == KB - 8'd1);
                        pb[1] <= sb; nbz[1] <= (nb == 8'd0);
                        in_ptr  <= in_ptr + {3'd0, KB};
                        out_ptr <= out_ptr + {3'd0, NB};
                        t <= t + 9'd1;
                        if (t + 9'd1 == T) begin                        // pass streamed: next one
                            strm <= 1'b0; sb <= ~sb; sp_cnt <= sp_cnt + 16'd1;
                            if (kb + 8'd1 != KB) kb <= kb + 8'd1;
                            else begin kb <= 8'd0; nb <= nb + 8'd1; end
                        end
                    end

                    // ---- every pass streamed and out of the pipeline: phase / layer end ----
                    if (sp_cnt == npass && !strm && pipe_empty && !mxv && wv == {WL{1'b0}}) begin
                        if (sc_ph) begin
                            sm_a <= 11'd0; sm_t <= 8'd0; sm_w <= 4'd0;
                            state <= S_SMAX;
                        end else begin
                            busy <= 1'b0; done <= 1'b1; at <= 1'b0; ph_pv <= 1'b0; state <= S_IDLE;
                        end
                    end
                end

                // softmax over the score buffer (one word per cycle), then the P V passes
                S_SMAX: begin
                    if (sm_issue) begin                             // s0 samples sm_a / sm_t / sm_w
                        sm_a <= sm_a + 11'd1;
                        if (sm_w == MB[3:0] - 4'd1) begin sm_w <= 4'd0; sm_t <= sm_t + 8'd1; end
                        else sm_w <= sm_w + 4'd1;
                    end
                    if (!sm_issue && !s0_v && !s1_v && !s2_v && !rc_v && !r1_v && !r2_v && !r3_v) begin
                        ph_pv <= 1'b1; KB <= {3'd0, MB}; NB <= 8'd2; nb <= 8'd0; kb <= 8'd0;
                        npass <= {11'd0, MB, 1'b0};                              // 2 x MB P V passes
                        lnb <= 8'd0; lkb <= 8'd0; lwbase <= 12'd0; lp_cnt <= 16'd0; sp_cnt <= 16'd0;
                        lst_s <= 2'd0; lb <= 1'b0; sb <= 1'b0; strm <= 1'b0; ready <= 2'b00;
                        state <= S_RUN;
                    end
                end

                default: state <= S_IDLE;
            endcase

            if (abort) begin
                state <= S_IDLE; busy <= 1'b0; done <= 1'b0; err <= 1'b0; at <= 1'b0; ph_pv <= 1'b0;
                v <= {(LAST - 1){1'b0}}; in_rd <= 1'b0; w_rd <= 1'b0; wv <= {WL{1'b0}};
                strm <= 1'b0; lst_s <= 2'd0; ready <= 2'b00;
                ap_rd <= 1'b0; ap_we <= 1'b0; apv <= {RD_LAT{1'b0}}; mxv <= 1'b0;
                s0_v <= 1'b0; s1_v <= 1'b0; s2_v <= 1'b0; rc_v <= 1'b0; r1_v <= 1'b0; r2_v <= 1'b0; r3_v <= 1'b0;
            end
        end
    end

endmodule


// One INT8 x INT8 multiplier with a registered product, kept in a DSP48E2
// (without use_dsp Vivado builds these 256 multipliers from ~17 K LUTs).
(* use_dsp = "yes" *)
module seg_accel_mul8 (
    input  wire              clk,
    input  wire signed [7:0] a,
    input  wire signed [7:0] b,
    output reg  signed [15:0] p
);
    always @(posedge clk) p <= a * b;
endmodule
