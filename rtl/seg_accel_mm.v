// Matmul unit (ARCHITECTURE.md §5.6, phase 4): 16 x 16 INT8 weight-stationary array.
//
// One tile:   out[t][n] = requant( sum_k in[t][k] * W[n][k] + bias[n] )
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
// scripts/mm_ref.py writes this layout and is the reference model.
//
// Schedule per n-block: read the 6 parameter words; per kb: read 16 weight words
// into the array (wreg), stream the T tokens' kb words through it (one token per
// cycle = 256 MACs per cycle), add to the INT32 accumulator of each token
// (accbuf, BRAM); after the last kb the sum goes through bias + requant and is
// written to the out page. Between passes the pipeline drains (weights and the
// accumulator are not double-buffered yet): ~T / (T + 30) of the peak.
//
// Pipeline of one token word, stage k = k-th cycle from the one that presents
// the read address (stage 1, in_rd); v[k] = stage k holds a token; D = 1 + RD_LAT:
//   D    page data -> d_a                  D+1  256 products     D+2  2 x 8-term sums per n
//   D+3  16 dot products, accbuf read      D+4  acc = psum (+ accbuf)
//   D+5  not last kb: accbuf write | last kb: acc + bias          D+6  x M
//   D+7  round, shift, zp, saturate -> res D+8  write the out word
`timescale 1ns / 1ps

module seg_accel_mm (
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

    localparam [2:0] S_IDLE = 3'd0, S_PARAM = 3'd1, S_WLOAD = 3'd2, S_STREAM = 3'd3, S_DRAIN = 3'd4;
    localparam integer RD_LAT = 4;              // page read latency (router_b registers both ways, phase 4.4)
    localparam integer D = RD_LAT + 1;          // stage with the page data
    localparam integer LAST = D + 8;            // stages 2 .. LAST tracked in v

    reg  [2:0]  state;
    reg  [7:0]  KB, NB, kb, nb;
    reg  [4:0]  S;
    reg  signed [7:0] zp;
    reg  [8:0]  T, t;
    reg  [3:0]  pg_in, pg_w, pg_out;
    reg  [10:0] wbase;                          // first word of n-block nb in the w page
    reg  [10:0] in_ptr, out_ptr;
    reg  [4:0]  ridx;                           // parameter / weight word counter

    // ---------------- w port reads: parameters and weights ----------------
    reg         w_rd;
    reg  [10:0] w_ra;
    reg  [4:0]  w_tag;                          // 0-5 parameter word, 16-31 weight row j = tag-16
    reg  [1:RD_LAT] wv;                        // w read issued k cycles ago
    reg  [4:0]  wt [1:RD_LAT];
    reg  [127:0] wreg [0:15];
    reg  signed [31:0] bias [0:15];
    reg  signed [15:0] mul  [0:15];

    // ---------------- token pipeline ----------------
    reg         in_rd;
    reg  [10:0] in_ra;
    reg  [LAST:2] v;
    reg  [7:0]  tk   [1:LAST];                  // token index
    reg  [10:0] oa   [1:LAST];                  // out word address
    reg  [1:LAST] fst, lst;                     // first / last kb pass
    reg  [127:0] d_a;
    wire signed [15:0] prod [0:255];            // 256 multipliers, one DSP48E2 each (seg_accel_mul8)
    reg  signed [19:0] s8   [0:31];
    reg  signed [31:0] psum [0:15];
    reg  [511:0] acc_rd;
    reg  signed [31:0] acc  [0:15];
    reg  signed [32:0] vb   [0:15];
    reg  signed [47:0] pm   [0:15];
    reg  [127:0] res;

    (* ram_style = "block" *) reg [511:0] accbuf [0:255];

    // the 16 x 16 array: product (n = j, k = i) registered in its DSP (stage 4)
    genvar gj, gi;
    generate
        for (gj = 0; gj < 16; gj = gj + 1) begin : g_n
            for (gi = 0; gi < 16; gi = gi + 1) begin : g_k
                seg_accel_mul8 u_mul (.clk(clk), .a(d_a[gi * 8 +: 8]), .b(wreg[gj][gi * 8 +: 8]),
                                      .p(prod[gj * 16 + gi]));
            end
        end
    endgenerate

    assign in_en   = in_rd;
    assign in_addr = {1'b0, pg_in, in_ra};
    assign w_en    = w_rd;
    assign w_addr  = {1'b0, pg_w, w_ra};
    assign o_en    = v[LAST] && lst[LAST];          // written once, after the last kb pass
    assign o_addr  = {1'b0, pg_out, oa[LAST]};
    assign o_din   = res;

    wire signed [47:0] rnd = (S == 5'd0) ? 48'sd0 : (48'sd1 <<< (S - 5'd1));
    function [7:0] sat8(input signed [47:0] x);
        sat8 = (x > 48'sd127) ? 8'h7F : (x < -48'sd128) ? 8'h80 : x[7:0];
    endfunction

    integer i, j;
    always @(posedge clk) begin
        // ---- datapath (no reset needed; qualified by v) ----
        if (v[D]) d_a <= in_dout;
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
        for (j = 0; j < 16; j = j + 1) vb[j] <= acc[j] + bias[j];
        for (j = 0; j < 16; j = j + 1) pm[j] <= vb[j] * mul[j];
        for (j = 0; j < 16; j = j + 1) res[j * 8 +: 8] <= sat8(((pm[j] + rnd) >>> S) + zp);

        // ---- w port data: 2 cycles after the read ----
        if (wv[RD_LAT]) begin
            if (wt[RD_LAT][4]) wreg[wt[RD_LAT][3:0]] <= w_dout;
            else if (wt[RD_LAT] < 5'd4)
                for (j = 0; j < 4; j = j + 1) bias[wt[RD_LAT][1:0] * 4 + j] <= w_dout[j * 32 +: 32];
            else
                for (j = 0; j < 8; j = j + 1) mul[(wt[RD_LAT] - 5'd4) * 8 + j] <= w_dout[j * 16 +: 16];
        end
    end

    always @(posedge clk) begin
        if (rst) begin
            state <= S_IDLE; busy <= 1'b0; done <= 1'b0; err <= 1'b0;
            KB <= 8'd0; NB <= 8'd0; kb <= 8'd0; nb <= 8'd0; S <= 5'd0; zp <= 8'sd0;
            T <= 9'd0; t <= 9'd0; pg_in <= 4'd0; pg_w <= 4'd0; pg_out <= 4'd0;
            wbase <= 11'd0; in_ptr <= 11'd0; out_ptr <= 11'd0; ridx <= 5'd0;
            w_rd <= 1'b0; w_ra <= 11'd0; w_tag <= 5'd0; wv <= {RD_LAT{1'b0}};
            in_rd <= 1'b0; in_ra <= 11'd0; v <= {(LAST - 1){1'b0}};
        end else begin
            done <= 1'b0;
            err  <= 1'b0;
            w_rd <= 1'b0;
            in_rd <= 1'b0;

            // read data / pipeline valid bits
            wv[1] <= w_rd; wt[1] <= w_tag;
            for (i = 2; i <= RD_LAT; i = i + 1) begin wv[i] <= wv[i - 1]; wt[i] <= wt[i - 1]; end
            v <= {v[LAST-1:2], in_rd};
            for (i = LAST; i > 1; i = i - 1) begin
                tk[i] <= tk[i - 1]; oa[i] <= oa[i - 1]; fst[i] <= fst[i - 1]; lst[i] <= lst[i - 1];
            end

            case (state)
                S_IDLE: if (start) begin
                    if (len == 16'd0 || len > 16'd256 || arg[7:0] == 8'd0 || arg[15:8] == 8'd0) begin
                        err <= 1'b1;
                    end else begin
                        busy <= 1'b1;
                        KB <= arg[7:0]; NB <= arg[15:8]; S <= arg[20:16]; zp <= arg[31:24];
                        T <= len[8:0];
                        pg_in <= in_page; pg_w <= w_page; pg_out <= out_page;
                        nb <= 8'd0; wbase <= 11'd0; ridx <= 5'd0;
                        state <= S_PARAM;
                    end
                end

                // 6 parameter words of n-block nb
                S_PARAM: begin
                    w_rd <= 1'b1; w_ra <= wbase + {6'd0, ridx}; w_tag <= ridx;
                    if (ridx == 5'd5) begin ridx <= 5'd0; kb <= 8'd0; state <= S_WLOAD; end
                    else ridx <= ridx + 5'd1;
                end

                // 16 weight words of (nb, kb)
                S_WLOAD: begin
                    w_rd <= 1'b1; w_ra <= wbase + 11'd6 + {kb[6:0], 4'd0} + {7'd0, ridx[3:0]};
                    w_tag <= {1'b1, ridx[3:0]};
                    if (ridx == 5'd15) begin
                        ridx <= 5'd0; t <= 9'd0;
                        in_ptr <= {3'd0, kb}; out_ptr <= {3'd0, nb};
                        state <= S_STREAM;
                    end else ridx <= ridx + 5'd1;
                end

                // one token word per cycle (starts after the last weight word has arrived)
                S_STREAM: if (wv == {RD_LAT{1'b0}} && !w_rd) begin
                    in_rd <= 1'b1; in_ra <= in_ptr;
                    tk[1] <= t[7:0]; oa[1] <= out_ptr;
                    fst[1] <= (kb == 8'd0); lst[1] <= (kb == KB - 8'd1);
                    in_ptr  <= in_ptr + {3'd0, KB};
                    out_ptr <= out_ptr + {3'd0, NB};
                    if (t + 9'd1 == T) state <= S_DRAIN;
                    t <= t + 9'd1;
                end

                // wait until the last token has left the pipeline, then next kb / nb / done
                S_DRAIN: if (v == {(LAST - 1){1'b0}} && !in_rd) begin
                    if (kb + 8'd1 != KB) begin
                        kb <= kb + 8'd1; state <= S_WLOAD;
                    end else if (nb + 8'd1 != NB) begin
                        nb <= nb + 8'd1; wbase <= wbase + 11'd6 + {KB[6:0], 4'd0};
                        state <= S_PARAM;
                    end else begin
                        busy <= 1'b0; done <= 1'b1; state <= S_IDLE;
                    end
                end

                default: state <= S_IDLE;
            endcase

            if (abort) begin
                state <= S_IDLE; busy <= 1'b0; done <= 1'b0; err <= 1'b0;
                v <= {(LAST - 1){1'b0}}; in_rd <= 1'b0; w_rd <= 1'b0; wv <= {RD_LAT{1'b0}};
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
