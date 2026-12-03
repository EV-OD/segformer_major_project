// Depthwise 3 x 3 convolution unit (ARCHITECTURE.md §5.7, phase 4.3), in engine 1.
//
// One tile:  out[y][x][c] = requant( sum_{dy,dx} in[y+dy-1][x+dx-1][c] * w[c][dy][dx] + bias[c] )
//   y = 0..th-1, x = 0..tw-1, c = 0..16*CB-1, zero padding outside the image,
//   requant as the matmul unit: sat8((((acc + bias) * M[c] + round) >>> S) + zp).
//
// The in page holds the tile's frame of (th+2) x (tw+2) pixels (one pixel of
// halo around the tile, loaded by loop_gen; frame rows / columns outside the
// image are left out of the LOAD and masked here: edge flags).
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
// Schedule per channel block: read 15 parameter words, then stream the frame in
// raster order, one word per cycle. Two line buffers keep the previous two frame
// rows, so each word is read once; a 3 x 3 window of registers slides along the
// row and gives one output pixel per cycle once it holds 3 x 3 frame pixels.
// 144 multipliers (9 taps x 16 channels) in DSP48E2.
//
// Pipeline of one frame word (stage 1 = read address):
//   3 page data -> window + line buffers, mask, output address
//   4 144 products (masked taps x 0)       5 9-term sums      6 + bias
//   7 x M                                   8 round, shift, zp, saturate      9 write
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

    localparam [1:0] S_IDLE = 2'd0, S_PARAM = 2'd1, S_STREAM = 2'd2, S_DRAIN = 2'd3;
    localparam integer LAST = 9;

    reg  [1:0]  state;
    reg  [7:0]  CB, cb, tw, th;
    reg  [8:0]  FW, FH;                         // frame size
    reg  [8:0]  fr, fc;                         // frame position of the next read
    reg         top, bot, lft, rgt;
    reg  [4:0]  S;
    reg  signed [7:0] zp;
    reg  [3:0]  pg_in, pg_w, pg_out;
    reg  [10:0] wbase, in_ptr, out_ptr;
    reg  [3:0]  ridx;

    // w port: 15 parameter words per channel block
    reg         w_rd;
    reg  [10:0] w_ra;
    reg  [3:0]  w_tag;
    reg         wv1, wv2;
    reg  [3:0]  wt1, wt2;
    reg  [127:0] wtap [0:8];
    reg  signed [31:0] bias [0:15];
    reg  signed [15:0] mul  [0:15];

    // frame stream
    reg         in_rd;
    reg  [10:0] in_ra;
    reg  [LAST:2] v;
    reg  [8:0]  tfr [1:3], tfc [1:3];           // frame position of the word in stages 1-3
    reg  [127:0] lb1 [0:255], lb2 [0:255];      // frame rows fr-1 and fr-2, by column
    reg  [127:0] win [0:8];                     // 3 x 3 window, win[r*3+c], r / c = 0 oldest
    reg  [8:0]  wmask;                          // tap inside the image
    reg  [4:LAST] emit;                         // an output pixel leaves this stage
    reg  [10:0] oa [4:LAST];
    wire signed [15:0] prod [0:143];            // [tap*16 + lane]
    reg  signed [19:0] s9 [0:15];
    reg  signed [32:0] vb [0:15];
    reg  signed [48:0] pm [0:15];
    reg  [127:0] res;

    assign in_en   = in_rd;
    assign in_addr = {1'b0, pg_in, in_ra};
    assign w_en    = w_rd;
    assign w_addr  = {1'b0, pg_w, w_ra};
    assign o_en    = v[LAST] && emit[LAST];
    assign o_addr  = {1'b0, pg_out, oa[LAST]};
    assign o_din   = res;

    // 144 multipliers: tap t, lane i; masked taps multiply by 0
    genvar gt, gi;
    generate
        for (gt = 0; gt < 9; gt = gt + 1) begin : g_t
            for (gi = 0; gi < 16; gi = gi + 1) begin : g_i
                seg_accel_mul8 u_mul (.clk(clk), .a(wmask[gt] ? win[gt][gi * 8 +: 8] : 8'd0),
                                      .b(wtap[gt][gi * 8 +: 8]), .p(prod[gt * 16 + gi]));
            end
        end
    endgenerate

    wire signed [48:0] rnd = (S == 5'd0) ? 49'sd0 : (49'sd1 <<< (S - 5'd1));
    function [7:0] sat8(input signed [48:0] x);
        sat8 = (x > 49'sd127) ? 8'h7F : (x < -49'sd128) ? 8'h80 : x[7:0];
    endfunction

    // stage 3: the new word enters the window; frame position of it
    wire [8:0]   f3r = tfr[3], f3c = tfc[3];
    wire [127:0] up1 = lb1[f3c], up2 = lb2[f3c];
    // after this word the window covers frame rows f3r-2..f3r, columns f3c-2..f3c
    wire         out3 = f3r >= 9'd2 && f3c >= 9'd2;
    function [8:0] mask_of(input [8:0] r0, input [8:0] c0);   // r0 / c0 = top-left of the window
        integer a, b;
        begin
            for (a = 0; a < 3; a = a + 1)
                for (b = 0; b < 3; b = b + 1)
                    mask_of[a * 3 + b] = !((top && r0 + a == 0) || (bot && r0 + a == FH - 1) ||
                                           (lft && c0 + b == 0) || (rgt && c0 + b == FW - 1));
        end
    endfunction

    integer i, j;
    always @(posedge clk) begin
        // ---- datapath ----
        if (v[3]) begin
            lb2[f3c] <= up1;
            lb1[f3c] <= in_dout;
            for (i = 0; i < 3; i = i + 1) begin
                win[i * 3 + 0] <= win[i * 3 + 1];
                win[i * 3 + 1] <= win[i * 3 + 2];
            end
            win[2] <= up2; win[5] <= up1; win[8] <= in_dout;
            wmask <= mask_of(f3r - 9'd2, f3c - 9'd2);
        end
        for (j = 0; j < 16; j = j + 1)
            s9[j] <= prod[0 * 16 + j] + prod[1 * 16 + j] + prod[2 * 16 + j] + prod[3 * 16 + j] + prod[4 * 16 + j] +
                     prod[5 * 16 + j] + prod[6 * 16 + j] + prod[7 * 16 + j] + prod[8 * 16 + j];
        for (j = 0; j < 16; j = j + 1) vb[j] <= s9[j] + bias[j];
        for (j = 0; j < 16; j = j + 1) pm[j] <= vb[j] * mul[j];
        for (j = 0; j < 16; j = j + 1) res[j * 8 +: 8] <= sat8(((pm[j] + rnd) >>> S) + zp);

        // ---- w port data, 2 cycles after the read ----
        if (wv2) begin
            if (wt2 < 4'd9) wtap[wt2] <= w_dout;
            else if (wt2 < 4'd13)
                for (j = 0; j < 4; j = j + 1) bias[(wt2 - 4'd9) * 4 + j] <= w_dout[j * 32 +: 32];
            else
                for (j = 0; j < 8; j = j + 1) mul[(wt2 - 4'd13) * 8 + j] <= w_dout[j * 16 +: 16];
        end
    end

    always @(posedge clk) begin
        if (rst) begin
            state <= S_IDLE; busy <= 1'b0; done <= 1'b0; err <= 1'b0;
            CB <= 8'd0; cb <= 8'd0; tw <= 8'd0; th <= 8'd0; FW <= 9'd0; FH <= 9'd0; fr <= 9'd0; fc <= 9'd0;
            top <= 1'b0; bot <= 1'b0; lft <= 1'b0; rgt <= 1'b0; S <= 5'd0; zp <= 8'sd0;
            pg_in <= 4'd0; pg_w <= 4'd0; pg_out <= 4'd0;
            wbase <= 11'd0; in_ptr <= 11'd0; out_ptr <= 11'd0; ridx <= 4'd0;
            w_rd <= 1'b0; w_ra <= 11'd0; w_tag <= 4'd0; wv1 <= 1'b0; wv2 <= 1'b0; wt1 <= 4'd0; wt2 <= 4'd0;
            in_rd <= 1'b0; in_ra <= 11'd0; v <= {(LAST - 1){1'b0}}; emit <= {(LAST - 3){1'b0}};
        end else begin
            done <= 1'b0;
            err  <= 1'b0;
            w_rd <= 1'b0;
            in_rd <= 1'b0;

            wv1 <= w_rd; wt1 <= w_tag; wv2 <= wv1; wt2 <= wt1;
            v <= {v[LAST-1:2], in_rd};
            tfr[2] <= tfr[1]; tfc[2] <= tfc[1]; tfr[3] <= tfr[2]; tfc[3] <= tfc[2];
            // stage 3 -> 4: does this word complete an output pixel, and where does it go
            emit[4] <= v[3] && out3;
            if (v[3] && out3) begin
                oa[4] <= out_ptr;
                out_ptr <= out_ptr + {3'd0, CB};
            end
            for (i = LAST; i > 4; i = i - 1) begin emit[i] <= emit[i - 1]; oa[i] <= oa[i - 1]; end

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
                        cb <= 8'd0; wbase <= 11'd0; ridx <= 4'd0;
                        state <= S_PARAM;
                    end
                end

                // 15 parameter words of channel block cb
                S_PARAM: begin
                    w_rd <= 1'b1; w_ra <= wbase + {7'd0, ridx}; w_tag <= ridx;
                    if (ridx == 4'd14) begin
                        ridx <= 4'd0; fr <= 9'd0; fc <= 9'd0;
                        in_ptr <= {3'd0, cb}; out_ptr <= {3'd0, cb};
                        state <= S_STREAM;
                    end else ridx <= ridx + 4'd1;
                end

                // the frame of channel block cb, raster order, one word per cycle
                S_STREAM: if (!wv1 && !wv2 && !w_rd) begin
                    in_rd <= 1'b1; in_ra <= in_ptr;
                    tfr[1] <= fr; tfc[1] <= fc;
                    in_ptr <= in_ptr + {3'd0, CB};
                    if (fc + 9'd1 == FW) begin
                        fc <= 9'd0;
                        fr <= fr + 9'd1;
                        if (fr + 9'd1 == FH) state <= S_DRAIN;
                    end else fc <= fc + 9'd1;
                end

                // last output of this block written -> next block / done
                S_DRAIN: if (v == {(LAST - 1){1'b0}} && !in_rd) begin
                    if (cb + 8'd1 != CB) begin
                        cb <= cb + 8'd1; wbase <= wbase + 11'd15;
                        state <= S_PARAM;
                    end else begin
                        busy <= 1'b0; done <= 1'b1; state <= S_IDLE;
                    end
                end

                default: state <= S_IDLE;
            endcase

            if (abort) begin
                state <= S_IDLE; busy <= 1'b0; done <= 1'b0; err <= 1'b0;
                v <= {(LAST - 1){1'b0}}; emit <= {(LAST - 3){1'b0}}; in_rd <= 1'b0; w_rd <= 1'b0;
                wv1 <= 1'b0; wv2 <= 1'b0;
            end
        end
    end

endmodule
