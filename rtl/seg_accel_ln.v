// LayerNorm unit (phase 5.2, op 0x16, inside engine 0's seg_accel_engine).
// Bit-exact with scripts/int_ops.py layernorm_ref (ARCHITECTURE.md §5.8):
//
//   per token (C = 16 n channels, n words):  s = sum x,  q = sum x^2
//   v  = C q - s^2 + eps_q = m 4^k,  m in [256, 1024)      T = rsqrt_rom[m]
//   x^ = (d T + rnd) >>> (19 + k - 11),  d = C x - s       (Q.11)
//   y  = sat8((((x^ + bias[c]) M[c] + rnd) >>> S) + zp)
//
// Streaming, one 128-bit word per cycle:
//   reduction : each input word is read once from the in page, summed into its
//               token's s / q and kept in a 64-word ring buffer
//   stats     : per token, v -> normalise -> rsqrt ROM -> (s, T, shift) FIFO
//   output    : the token's words from the ring -> d -> d T -> x^ -> (x^ + bias) M
//               -> shift, zero point, saturate -> out page
// Parameters (w port, page w_page; loaded when arg[8] is set, i.e. on the first
// tile of a layer, and kept for the next tiles): word 0 = eps_q (bits 31:0),
// then per 16-channel block 4 words bias[16] (INT32) and 2 words M[16] (INT16),
// the layout of the matmul parameter words (scripts/int_ops.py pack_ln_params).
// |bias| must be < 2^24 (checked by the generator) so x^ + bias fits 27 bits.
//
// arg: [7:0] n = C / 16 (1..16), [8] load the parameters, [20:16] S, [31:24] zp.
// len = words in the tile (a multiple of n, <= 2048); n = 0, n > 16 or len > 2048
// raise err.
`timescale 1ns / 1ps

module seg_accel_ln (
    input  wire         clk,
    input  wire         rst,
    input  wire         abort,
    input  wire         start,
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
    localparam integer RD_LAT = 4;          // page read latency (router_b, phase 4.4)
    integer k;
    genvar g;

    // ---------------- layer / tile parameters ----------------
    reg  [4:0]  n;                          // words per token
    reg  [8:0]  cc;                         // C = 16 n
    reg  [4:0]  sh_s;
    reg  signed [7:0] zp;
    reg  [15:0] len_q;
    reg  [3:0]  in_pg, w_pg, out_pg;

    // ---------------- parameters (per 16-channel block) ----------------
    reg  [127:0] pm0 [0:15], pm1 [0:15], pm2 [0:15], pm3 [0:15];   // bias words
    reg  [127:0] pm4 [0:15], pm5 [0:15];                           // M words
    reg  [31:0]  eps_q;
    reg          ld;                        // parameter load in progress
    reg  [6:0]   pr_idx;                    // next parameter word to read
    reg  [6:0]   pa_cnt;                    // parameter words arrived
    reg  [2:0]   pa_sub;
    reg  [3:0]   pa_blk;
    reg  [RD_LAT:1] pv;
    reg          pd_v;
    reg  [127:0] pd;
    wire [6:0]   np = 7'd1 + 7'd6 * {2'd0, n};
    wire         p_rd = busy && ld && pr_idx != np;

    // ---------------- reduction ----------------
    reg  [15:0] rd_idx, fr_cnt;              // words read / freed by the output side
    wire [15:0] in_ring = rd_idx - fr_cnt;
    wire        reading = busy && !ld && rd_idx != len_q && in_ring < 16'd64;
    reg  [RD_LAT:1] rv;
    reg         a0_v, a1_v, a2_v;
    reg  [127:0] a0_x, a1_x;
    reg  [14:0] a1_sq [0:15];
    reg  signed [12:0] a2_ws;
    reg  [19:0] a2_wq;
    reg  [5:0]  wa;                          // ring write pointer
    reg  [127:0] ring [0:63];
    reg  [4:0]  tw;                          // word of the token (reduction side)
    reg  signed [16:0] acc_s;
    reg  [23:0] acc_q;

    // word sums (stage a1 -> a2)
    reg signed [12:0] ws_c;
    reg        [19:0] wq_c;
    always @(*) begin
        ws_c = 13'sd0; wq_c = 20'd0;
        for (k = 0; k < 16; k = k + 1) begin
            ws_c = ws_c + {{5{a1_x[k*8+7]}}, a1_x[k*8 +: 8]};
            wq_c = wq_c + {5'd0, a1_sq[k]};
        end
    end

    // ---------------- per-token statistics ----------------
    reg         t1_v, t2_v, t3_v, t4_v, t5_v;
    reg  signed [16:0] t1_s, t2_s, t3_s, t4_s, t5_s;
    reg  [31:0] t1_cq, t1_ss;
    reg  [32:0] t2_v_, t3_vv;
    reg  [5:0]  t3_l;
    reg  signed [5:0] t4_k, t5_k;
    reg  [9:0]  t4_m;
    wire [15:0] rom_t;
    seg_accel_rsqrt_rom u_rom (.clk(clk), .m(t4_m), .t(rom_t));

    function [5:0] bitlen(input [32:0] v);
        integer b;
        begin
            bitlen = 6'd0;
            for (b = 0; b < 33; b = b + 1) if (v[b]) bitlen = b + 1;
        end
    endfunction

    // stats FIFO: {s[16:0], T[15:0], sh[4:0]}
    reg  [37:0] sf [0:63];
    reg  [6:0]  sf_wp, sf_rp;
    wire        sf_any = sf_wp != sf_rp;
    wire [37:0] sf_head = sf[sf_rp[5:0]];

    // ---------------- output side ----------------
    reg         oh;                          // a token is being output
    reg  [4:0]  oj;                          // its word
    reg  signed [16:0] o_s;
    reg  [15:0] o_t;
    reg  [4:0]  o_sh;
    reg  [5:0]  ra;                          // ring read pointer
    wire        o_rd = busy && (oh || sf_any);
    wire        take = !oh || oj == n - 5'd1;   // the next ring word starts a new token
    wire signed [16:0] n_s  = take ? $signed(sf_head[37:21]) : o_s;
    wire        [15:0] n_t  = take ? sf_head[20:5] : o_t;
    wire        [4:0]  n_sh = take ? sf_head[4:0] : o_sh;
    wire        [4:0]  n_j  = take ? 5'd0 : oj + 5'd1;

    reg         o1_v, o2_v, o3_v, o3b_v, o4_v, o5_v, o6_v, o7_v;
    reg  [127:0] o1_x;
    reg  [3:0]  o1_j;
    reg  signed [16:0] o1_s;
    reg  [15:0] o1_t, o2_t;
    reg  [4:0]  o1_sh, o2_sh, o3_sh, o3b_sh;
    reg  signed [34:0] o3b_p [0:15];             // d T + rounding (phase 5.3: own stage)
    reg  signed [42:0] o7_q [0:15];              // (x^ + bias) M, rounded and shifted
    reg  signed [17:0] o2_d [0:15];
    reg  signed [34:0] o3_p [0:15];
    reg  signed [19:0] o4_xh [0:15];
    reg  [511:0] o2_b, o3_b, o3b_b, o4_b;
    reg  [255:0] o2_m, o3_m, o3b_m, o4_m, o5_m;
    reg  signed [26:0] o5_a [0:15];
    reg  signed [42:0] o6_r [0:15];
    reg  [127:0] res;
    reg  [15:0] wr_idx;
    reg         wr_v;
    wire signed [42:0] rnd_s = (sh_s == 5'd0) ? 43'sd0 : (43'sd1 <<< (sh_s - 5'd1));

    function [7:0] sat8(input signed [43:0] v);
        sat8 = (v > 44'sd127) ? 8'h7F : (v < -44'sd128) ? 8'h80 : v[7:0];
    endfunction

    assign in_en   = reading;
    assign in_addr = {1'b0, in_pg, rd_idx[10:0]};
    assign w_en    = p_rd;
    assign w_addr  = {1'b0, w_pg, 4'd0, pr_idx};
    assign o_en    = wr_v;
    assign o_addr  = {1'b0, out_pg, wr_idx[10:0]};
    assign o_din   = res;

    // ring and FIFO writes, parameter memories (no reset: distributed RAM)
    always @(posedge clk) begin
        if (a0_v) ring[wa] <= a0_x;
        if (t5_v) sf[sf_wp[5:0]] <= {t5_s, rom_t, 5'd8 + t5_k[4:0]};
        if (pd_v && pa_cnt != 7'd0) case (pa_sub)
            3'd0: pm0[pa_blk] <= pd;
            3'd1: pm1[pa_blk] <= pd;
            3'd2: pm2[pa_blk] <= pd;
            3'd3: pm3[pa_blk] <= pd;
            3'd4: pm4[pa_blk] <= pd;
            default: pm5[pa_blk] <= pd;
        endcase
    end

    // lane math of the output side
    generate
        for (g = 0; g < 16; g = g + 1) begin : g_lane
            always @(posedge clk) begin
                a1_sq[g] <= $signed(a0_x[g*8 +: 8]) * $signed(a0_x[g*8 +: 8]);
                o2_d[g]  <= $signed({1'b0, cc}) * $signed(o1_x[g*8 +: 8]) - o1_s;           // C x - s
                o3_p[g]  <= o2_d[g] * $signed({1'b0, o2_t});                                // d T
                o3b_p[g] <= o3_p[g] + (35'sd1 <<< (o3_sh - 5'd1));                          // + rounding
                o4_xh[g] <= o3b_p[g] >>> o3b_sh;                                            // x^ (Q.11)
                o5_a[g]  <= o4_xh[g] + $signed(o4_b[g*32 +: 27]);                           // + bias
                o6_r[g]  <= o5_a[g] * $signed(o5_m[g*16 +: 16]);                            // * M
                o7_q[g]  <= (o6_r[g] + rnd_s) >>> sh_s;                                     // round, shift
            end
        end
    endgenerate

    always @(posedge clk) begin
        if (rst) begin
            busy <= 1'b0; done <= 1'b0; err <= 1'b0;
            n <= 5'd1; cc <= 9'd16; sh_s <= 5'd0; zp <= 8'sd0; len_q <= 16'd0;
            in_pg <= 4'd0; w_pg <= 4'd0; out_pg <= 4'd0;
            eps_q <= 32'd0; ld <= 1'b0; pr_idx <= 7'd0; pa_cnt <= 7'd0; pa_sub <= 3'd0; pa_blk <= 4'd0;
            pv <= {RD_LAT{1'b0}}; pd_v <= 1'b0; pd <= 128'd0;
            rd_idx <= 16'd0; fr_cnt <= 16'd0; rv <= {RD_LAT{1'b0}};
            a0_v <= 1'b0; a1_v <= 1'b0; a2_v <= 1'b0; a0_x <= 128'd0; a1_x <= 128'd0;
            a2_ws <= 13'sd0; a2_wq <= 20'd0; wa <= 6'd0; tw <= 5'd0; acc_s <= 17'sd0; acc_q <= 24'd0;
            t1_v <= 1'b0; t2_v <= 1'b0; t3_v <= 1'b0; t4_v <= 1'b0; t5_v <= 1'b0;
            sf_wp <= 7'd0; sf_rp <= 7'd0;
            oh <= 1'b0; oj <= 5'd0; o_s <= 17'sd0; o_t <= 16'd0; o_sh <= 5'd0; ra <= 6'd0;
            o1_v <= 1'b0; o2_v <= 1'b0; o3_v <= 1'b0; o3b_v <= 1'b0; o4_v <= 1'b0; o5_v <= 1'b0;
            o6_v <= 1'b0; o7_v <= 1'b0; wr_idx <= 16'd0; wr_v <= 1'b0; res <= 128'd0;
        end else begin
            done <= 1'b0;
            err  <= 1'b0;

            // ---------- parameters ----------
            pv   <= {pv[RD_LAT-1:1], p_rd};
            pd_v <= pv[RD_LAT];
            if (pv[RD_LAT]) pd <= w_dout;
            if (p_rd) pr_idx <= pr_idx + 7'd1;
            if (pd_v) begin
                if (pa_cnt == 7'd0) eps_q <= pd[31:0];
                else if (pa_sub == 3'd5) begin pa_sub <= 3'd0; pa_blk <= pa_blk + 4'd1; end
                else pa_sub <= pa_sub + 3'd1;
                pa_cnt <= pa_cnt + 7'd1;
                if (pa_cnt + 7'd1 == np) ld <= 1'b0;
            end

            // ---------- reduction ----------
            rv   <= {rv[RD_LAT-1:1], reading};
            a0_v <= rv[RD_LAT];
            if (rv[RD_LAT]) a0_x <= in_dout;
            if (reading) rd_idx <= rd_idx + 16'd1;
            a1_v <= a0_v;
            if (a0_v) begin a1_x <= a0_x; wa <= wa + 6'd1; end
            a2_v <= a1_v;
            if (a1_v) begin a2_ws <= ws_c; a2_wq <= wq_c; end
            t1_v <= 1'b0;
            if (a2_v) begin
                if (tw == n - 5'd1) begin
                    t1_v  <= 1'b1;
                    t1_s  <= acc_s + a2_ws;
                    t1_cq <= cc * (acc_q + {4'd0, a2_wq});
                    t1_ss <= (acc_s + a2_ws) * (acc_s + a2_ws);
                    tw <= 5'd0; acc_s <= 17'sd0; acc_q <= 24'd0;
                end else begin
                    tw <= tw + 5'd1; acc_s <= acc_s + a2_ws; acc_q <= acc_q + {4'd0, a2_wq};
                end
            end

            // ---------- statistics ----------
            t2_v <= t1_v; t2_s <= t1_s;
            t2_v_ <= {1'b0, t1_cq} - {1'b0, t1_ss} + {1'b0, eps_q};
            t3_v <= t2_v; t3_s <= t2_s; t3_vv <= t2_v_; t3_l <= bitlen(t2_v_);
            t4_v <= t3_v; t4_s <= t3_s;
            if (t3_l > 6'd10) begin
                t4_k <= $signed({1'b0, (t3_l - 6'd9) >> 1});
                t4_m <= t3_vv >> ((t3_l - 6'd9) & 6'h3E);
            end else begin
                t4_k <= -$signed({1'b0, (6'd10 - t3_l) >> 1});
                t4_m <= t3_vv[9:0] << ((6'd10 - t3_l) & 6'h3E);
            end
            t5_v <= t4_v; t5_s <= t4_s; t5_k <= t4_k;
            if (t5_v) sf_wp <= sf_wp + 7'd1;

            // ---------- output side ----------
            o1_v <= 1'b0;
            if (o_rd && (oh || sf_any) && (!take || sf_any)) begin
                o1_v  <= 1'b1;
                o1_x  <= ring[ra];
                o1_j  <= n_j[3:0];
                o1_s  <= n_s; o1_t <= n_t; o1_sh <= n_sh;
                ra    <= ra + 6'd1;
                fr_cnt <= fr_cnt + 16'd1;
                if (take) sf_rp <= sf_rp + 7'd1;
                oh <= 1'b1; oj <= n_j; o_s <= n_s; o_t <= n_t; o_sh <= n_sh;
            end else if (oh && take)
                oh <= 1'b0;                  // token finished, no next one yet
            o2_v <= o1_v; o2_t <= o1_t; o2_sh <= o1_sh;
            if (o1_v) begin
                o2_b <= {pm3[o1_j], pm2[o1_j], pm1[o1_j], pm0[o1_j]};
                o2_m <= {pm5[o1_j], pm4[o1_j]};
            end
            o3_v <= o2_v; o3_sh <= o2_sh; o3_b <= o2_b; o3_m <= o2_m;
            o3b_v <= o3_v; o3b_sh <= o3_sh; o3b_b <= o3_b; o3b_m <= o3_m;
            o4_v <= o3b_v; o4_b <= o3b_b; o4_m <= o3b_m;
            o5_v <= o4_v; o5_m <= o4_m;
            o6_v <= o5_v;
            o7_v <= o6_v;
            wr_v <= o7_v;
            if (o7_v) for (k = 0; k < 16; k = k + 1)
                res[k*8 +: 8] <= sat8(o7_q[k] + zp);
            if (wr_v) wr_idx <= wr_idx + 16'd1;

            // ---------- start / end ----------
            if (start && !busy) begin
                if (arg[7:0] == 8'd0 || arg[7:0] > 8'd16 || len > 16'd2048) err <= 1'b1;
                else if (len == 16'd0) done <= 1'b1;
                else begin
                    busy <= 1'b1;
                    n <= arg[4:0]; cc <= {arg[4:0], 4'd0}; sh_s <= arg[20:16]; zp <= arg[31:24];
                    len_q <= len; in_pg <= in_page; w_pg <= w_page; out_pg <= out_page;
                    ld <= arg[8]; pr_idx <= 7'd0; pa_cnt <= 7'd0; pa_sub <= 3'd0; pa_blk <= 4'd0;
                    rd_idx <= 16'd0; fr_cnt <= 16'd0; wa <= 6'd0; ra <= 6'd0; tw <= 5'd0;
                    acc_s <= 17'sd0; acc_q <= 24'd0; sf_wp <= 7'd0; sf_rp <= 7'd0;
                    oh <= 1'b0; wr_idx <= 16'd0;
                end
            end
            if (busy && wr_idx == len_q) begin
                busy <= 1'b0;
                done <= 1'b1;
            end

            if (abort) begin
                busy <= 1'b0; done <= 1'b0; err <= 1'b0; ld <= 1'b0;
                pv <= {RD_LAT{1'b0}}; pd_v <= 1'b0; rv <= {RD_LAT{1'b0}};
                a0_v <= 1'b0; a1_v <= 1'b0; a2_v <= 1'b0;
                t1_v <= 1'b0; t2_v <= 1'b0; t3_v <= 1'b0; t4_v <= 1'b0; t5_v <= 1'b0;
                o1_v <= 1'b0; o2_v <= 1'b0; o3_v <= 1'b0; o3b_v <= 1'b0; o4_v <= 1'b0; o5_v <= 1'b0;
                o6_v <= 1'b0; o7_v <= 1'b0; wr_v <= 1'b0; oh <= 1'b0;
            end
        end
    end

endmodule
