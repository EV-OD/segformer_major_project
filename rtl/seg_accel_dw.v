// Depthwise 3 x 3 convolution unit (ARCHITECTURE.md §5.7, phase 4.3), in engine 1.
//
// One tile:  out[y][x][c] = requant( sum_{dy,dx} in[y+dy-1][x+dx-1][c] * w[c][dy][dx] + bias[c] )
//   y = 0..th-1, x = 0..tw-1, c = 0..16*CB-1, zero padding outside the image,
//   requant as the matmul unit: sat8((((acc + bias) * M[c] + round) >>> S) + zp).
//
// The in page holds the tile's frame of (th+2) x (tw+2) pixels (one pixel of
// halo around the tile, loaded by loop_gen; frame rows / columns outside the
// image are left out of the LOAD and enter the window as 0: edge flags).
//
// eng_len: [7:0] tw, [15:8] th (tile size in pixels, tw + 2 <= 256)
// eng_arg: [7:0] CB = C / 16, [8] top, [9] bottom, [10] left, [11] right
//          (frame row / column is padding), [20:16] S, [31:24] zp
//
// Page layouts (128-bit words):
//   in page : frame pixel (fr, fc), channels 16cb.. at word (fr*(tw+2) + fc)*CB + cb
//   w page  : channel block cb at word 15*cb: words 0-8 taps (dy*3+dx; byte i =
//             w[16cb+i][dy][dx]), 9-12 bias[16] INT32, 13-14 M[16] INT16
//   out page: pixel (y, x) at word (y*tw + x)*CB + cb
// scripts/mm_ref.py (dw_ref, pack_dw_weights) is the reference.
//
// Phase 8.2: the channel blocks follow each other without a gap. The parameters of the
// next block are read into a second register set while the current block streams, and
// become active (swap) when the first word of their block reaches stage D+5: the block
// before has then left every stage that uses them, and the first output of the new block
// is at least 8 words behind (the frame has >= 3 x 3 pixels).
//
// Schedule per channel block: read 15 parameter words, then stream the frame in
// raster order, one word per cycle. Two line buffers keep the previous two frame
// rows, so each word is read once; a 3 x 3 window of registers slides along the
// row and gives one output pixel per cycle once it holds 3 x 3 frame pixels.
// 144 multipliers (9 taps x 16 channels) in DSP48E2.
//
// Pipeline of one frame word (stage 1 = read address, D = 1 + RD_LAT):
//   D   page data -> window + line buffers, mask, output address
//   D+1 144 products (masked taps x 0)     D+2 9-term sums     D+3 + bias
//   D+4 .. D+6 x M (3 stages, phase 7.2)    D+7 round    D+8 shift    D+9 zp, saturate
//   D+10 write
`timescale 1ns / 1ps

module seg_accel_dw (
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

    localparam [1:0] S_IDLE = 2'd0, S_STREAM = 2'd2, S_DRAIN = 2'd3;
    localparam integer RD_LAT = 5;              // page read latency (phase 7.2)
    localparam integer D = RD_LAT + 1;          // stage with the page data
    localparam integer LAST = D + 10;

    reg  [1:0]  state;
    reg  [7:0]  CB, cb, tw, th;
    reg  [8:0]  FW, FH;                         // frame size
    reg  [8:0]  fr, fc;                         // frame position of the next read
    reg         top, bot, lft, rgt;
    reg  [4:0]  S;
    reg  signed [7:0] zp;
    reg  [3:0]  pg_in, pg_w, pg_out;
    reg  [11:0] wbase, in_ptr, out_ptr;
    reg  [3:0]  ridx;

    // w port: 15 parameter words per channel block
    reg         w_rd;
    reg  [11:0] w_ra;
    reg  [3:0]  w_tag;
    reg  [1:RD_LAT] wv;                        // w read issued k cycles ago
    reg  [3:0]  wt [1:RD_LAT];
    reg  [127:0] wtap [0:8],  n_wtap [0:8];             // active, next block's
    reg  signed [31:0] bias [0:15], n_bias [0:15];
    reg  signed [15:0] mul  [0:15], n_mul  [0:15];
    reg         ld_on, n_full;                  // parameter read running; next set complete
    reg  [7:0]  lcb;                            // channel block of the parameter read
    reg         in_first;                       // word on the in port is the first of its block
    reg  [D+5:2] first;
    reg  [7:0]  ocb;                            // block of the words at stage D
    wire        swap = first[D+5];

    // frame stream
    reg         in_rd;
    reg  [11:0] in_ra;
    reg  [LAST:2] v;
    reg  [8:0]  tfr [1:D], tfc [1:D];           // frame position of the word in stages 1..D
    reg  [127:0] lb1 [0:255], lb2 [0:255];      // frame rows fr-1 and fr-2, by column
    reg  [127:0] win [0:8];                     // 3 x 3 window, win[r*3+c], r / c = 0 oldest
    reg  [1:D]  tpad;                           // frame pixel outside the image (zero padding), stages 1..D
    reg  [D+1:LAST] emit;                       // an output pixel leaves this stage
    reg  [11:0] oa [D+1:LAST];
    wire signed [15:0] prod [0:143];            // [tap*16 + lane]
    reg  signed [19:0] s9 [0:15];
    reg  signed [32:0] vb [0:15];
    reg  signed [48:0] pm0 [0:15], pm1 [0:15], pm [0:15];
    reg  signed [48:0] pr [0:15];              // rounded
    reg  signed [48:0] shv [0:15];             // shifted
    reg  [127:0] res;

    assign in_en   = in_rd;
    assign in_addr = {pg_in, in_ra};
    assign w_en    = w_rd;
    assign w_addr  = {pg_w, w_ra};
    assign o_en    = v[LAST] && emit[LAST];
    assign o_addr  = {pg_out, oa[LAST]};
    assign o_din   = res;

    // 144 multipliers: tap t, lane i; masked taps multiply by 0
    genvar gt, gi;
    generate
        for (gt = 0; gt < 9; gt = gt + 1) begin : g_t
            for (gi = 0; gi < 16; gi = gi + 1) begin : g_i
                seg_accel_mul8 u_mul (.clk(clk), .a(win[gt][gi * 8 +: 8]),
                                      .b(wtap[gt][gi * 8 +: 8]), .p(prod[gt * 16 + gi]));
            end
        end
    endgenerate

    reg  signed [48:0] rnd;
    always @(posedge clk) rnd <= (S == 5'd0) ? 49'sd0 : (49'sd1 <<< (S - 5'd1));
    function [7:0] sat8(input signed [48:0] x);
        sat8 = (x > 49'sd127) ? 8'h7F : (x < -49'sd128) ? 8'h80 : x[7:0];
    endfunction

    // stage 3: the new word enters the window; frame position of it
    wire [8:0]   f3r = tfr[D], f3c = tfc[D];
    wire [127:0] up1 = lb1[f3c], up2 = lb2[f3c];
    // after this word the window covers frame rows f3r-2..f3r, columns f3c-2..f3c
    wire         out3 = f3r >= 9'd2 && f3c >= 9'd2;
    // a frame pixel outside the image enters the line buffers / window as 0
    // (phase 4.4: replaces a per-tap mask in front of the 144 multipliers)
    wire [127:0] din = tpad[D] ? 128'd0 : in_dout;

    integer i, j;
    always @(posedge clk) begin
        // ---- datapath ----
        if (v[D]) begin
            lb2[f3c] <= up1;
            lb1[f3c] <= din;
            for (i = 0; i < 3; i = i + 1) begin
                win[i * 3 + 0] <= win[i * 3 + 1];
                win[i * 3 + 1] <= win[i * 3 + 2];
            end
            win[2] <= up2; win[5] <= up1; win[8] <= din;
        end
        for (j = 0; j < 16; j = j + 1)
            s9[j] <= prod[0 * 16 + j] + prod[1 * 16 + j] + prod[2 * 16 + j] + prod[3 * 16 + j] + prod[4 * 16 + j] +
                     prod[5 * 16 + j] + prod[6 * 16 + j] + prod[7 * 16 + j] + prod[8 * 16 + j];
        for (j = 0; j < 16; j = j + 1) vb[j] <= s9[j] + bias[j];
        for (j = 0; j < 16; j = j + 1) begin pm0[j] <= vb[j] * mul[j]; pm1[j] <= pm0[j]; pm[j] <= pm1[j]; end
        for (j = 0; j < 16; j = j + 1) pr[j] <= pm[j] + rnd;
        for (j = 0; j < 16; j = j + 1) shv[j] <= pr[j] >>> S;
        for (j = 0; j < 16; j = j + 1) res[j * 8 +: 8] <= sat8(shv[j] + zp);

        if (swap) begin
            for (j = 0; j < 9; j = j + 1) wtap[j] <= n_wtap[j];
            for (j = 0; j < 16; j = j + 1) begin bias[j] <= n_bias[j]; mul[j] <= n_mul[j]; end
        end

        // ---- w port data ----
        if (wv[RD_LAT]) begin
            if (wt[RD_LAT] < 4'd9) n_wtap[wt[RD_LAT]] <= w_dout;
            else if (wt[RD_LAT] < 4'd13)
                for (j = 0; j < 4; j = j + 1) n_bias[(wt[RD_LAT] - 4'd9) * 4 + j] <= w_dout[j * 32 +: 32];
            else
                for (j = 0; j < 8; j = j + 1) n_mul[(wt[RD_LAT] - 4'd13) * 8 + j] <= w_dout[j * 16 +: 16];
        end
    end

    always @(posedge clk) begin
        if (rst) begin
            state <= S_IDLE; busy <= 1'b0; done <= 1'b0; err <= 1'b0;
            CB <= 8'd0; cb <= 8'd0; tw <= 8'd0; th <= 8'd0; FW <= 9'd0; FH <= 9'd0; fr <= 9'd0; fc <= 9'd0;
            top <= 1'b0; bot <= 1'b0; lft <= 1'b0; rgt <= 1'b0; S <= 5'd0; zp <= 8'sd0;
            pg_in <= 4'd0; pg_w <= 4'd0; pg_out <= 4'd0;
            wbase <= 12'd0; in_ptr <= 12'd0; out_ptr <= 12'd0; ridx <= 4'd0;
            w_rd <= 1'b0; w_ra <= 12'd0; w_tag <= 4'd0; wv <= {RD_LAT{1'b0}};
            ld_on <= 1'b0; n_full <= 1'b0; lcb <= 8'd0; ocb <= 8'd0; in_first <= 1'b0; first <= {(D + 4){1'b0}};
            in_rd <= 1'b0; in_ra <= 12'd0; v <= {(LAST - 1){1'b0}}; emit <= {(LAST - D){1'b0}};
        end else begin
            done <= 1'b0;
            err  <= 1'b0;
            w_rd <= 1'b0;
            in_rd <= 1'b0;
            in_first <= 1'b0;
            first <= {first[D+4:2], in_first};

            wv[1] <= w_rd; wt[1] <= w_tag;
            for (i = 2; i <= RD_LAT; i = i + 1) begin wv[i] <= wv[i - 1]; wt[i] <= wt[i - 1]; end
            v <= {v[LAST-1:2], in_rd};
            for (i = 2; i <= D; i = i + 1) begin tfr[i] <= tfr[i - 1]; tfc[i] <= tfc[i - 1]; tpad[i] <= tpad[i - 1]; end
            // stage D -> D+1: does this word complete an output pixel, and where does it go
            emit[D + 1] <= v[D] && out3;
            if (v[D] && out3) begin
                oa[D + 1] <= out_ptr;
                out_ptr <= out_ptr + {4'd0, CB};
            end
            // first word of a block (never an output pixel): output pointer of the block
            if (first[D]) begin out_ptr <= {4'd0, ocb}; ocb <= ocb + 8'd1; end
            for (i = LAST; i > D + 1; i = i - 1) begin emit[i] <= emit[i - 1]; oa[i] <= oa[i - 1]; end

            // parameter reader: 15 words of block lcb into the next set
            if (ld_on) begin
                w_rd <= 1'b1; w_ra <= wbase + {8'd0, ridx}; w_tag <= ridx;
                ridx <= ridx + 4'd1;
                if (ridx == 4'd14) begin
                    ridx <= 4'd0; ld_on <= 1'b0; wbase <= wbase + 12'd15; lcb <= lcb + 8'd1;
                end
            end
            if (wv[RD_LAT] && wt[RD_LAT] == 4'd14) n_full <= 1'b1;
            if (swap) begin
                n_full <= 1'b0;
                ld_on  <= lcb != CB;
            end

            case (state)
                S_IDLE: if (start) begin
                    if (arg[7:0] == 8'd0 || len[7:0] == 8'd0 || len[15:8] == 8'd0 || len[7:0] > 8'd254) begin
                        err <= 1'b1;
                    end else begin
                        busy <= 1'b1;
                        CB <= arg[7:0]; top <= arg[8]; bot <= arg[9]; lft <= arg[10]; rgt <= arg[11];
                        S <= arg[20:16]; zp <= arg[31:24];
                        tw <= len[7:0]; th <= len[15:8];
                        FW <= {1'b0, len[7:0]} + 9'd2; FH <= {1'b0, len[15:8]} + 9'd2;
                        pg_in <= in_page; pg_w <= w_page; pg_out <= out_page;
                        cb <= 8'd0; wbase <= 12'd0; ridx <= 4'd0;
                        ld_on <= 1'b1; n_full <= 1'b0; lcb <= 8'd0; ocb <= 8'd0;
                        fr <= 9'd0; fc <= 9'd0; in_ptr <= 12'd0;
                        state <= S_STREAM;
                    end
                end

                // the frames of all channel blocks, raster order, one word per cycle; a block
                // starts when its parameters are complete
                S_STREAM: if (fr != 9'd0 || fc != 9'd0 ||
                              (n_full && !in_first && first == {(D + 4){1'b0}})) begin   // (not the set of the block before)
                    in_first <= fr == 9'd0 && fc == 9'd0;
                    in_rd <= 1'b1; in_ra <= in_ptr;
                    tfr[1] <= fr; tfc[1] <= fc;
                    tpad[1] <= (top && fr == 9'd0) || (bot && fr == FH - 9'd1) ||
                               (lft && fc == 9'd0) || (rgt && fc == FW - 9'd1);
                    in_ptr <= in_ptr + {4'd0, CB};
                    if (fc + 9'd1 == FW) begin
                        fc <= 9'd0;
                        fr <= fr + 9'd1;
                        if (fr + 9'd1 == FH) begin
                            fr <= 9'd0;
                            cb <= cb + 8'd1;
                            in_ptr <= {4'd0, cb + 8'd1};
                            if (cb + 8'd1 == CB) state <= S_DRAIN;
                        end
                    end else fc <= fc + 9'd1;
                end

                S_DRAIN: if (v == {(LAST - 1){1'b0}} && !in_rd) begin
                    busy <= 1'b0; done <= 1'b1; state <= S_IDLE;
                end

                default: state <= S_IDLE;
            endcase

            if (abort) begin
                state <= S_IDLE; busy <= 1'b0; done <= 1'b0; err <= 1'b0;
                v <= {(LAST - 1){1'b0}}; emit <= {(LAST - D){1'b0}}; in_rd <= 1'b0; w_rd <= 1'b0;
                wv <= {RD_LAT{1'b0}}; ld_on <= 1'b0; n_full <= 1'b0; in_first <= 1'b0; first <= {(D + 4){1'b0}};
            end
        end
    end

endmodule
