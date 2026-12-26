// UPSAMPLE unit (phase 5.4, op 0x18, inside engine 0's seg_accel_engine) and UPADD
// (phase 6.2, op 0x19: x 2 upsample + second input + ReLU, one level of the decoder).
// Bilinear x f (f = 2, 4, 8), align_corners = False, bit-exact with
// scripts/int_ops.py upsample_ref / upadd_ref (ARCHITECTURE.md §5.8 / §5.11):
//   per axis: num = max(2o + 1 - f, 0), i0 = num >> log2(2f), fr = num & (2f - 1),
//             weights (2f - fr, fr) on (i0, min(i0 + 1, n - 1))
//   U = sum_y sum_x wy wx x                       (scale 1 / 4 f^2)
//   UPSAMPLE: y = (U + 2 f^2) >> log2(4 f^2)      (one rounding, no saturation needed)
//   UPADD   : y = sat8((U ma + 16 b mb + round) >> (S + 4)), then max(y, 0) if relu
//
// One tile = eng_len output rows starting at output row oy0, n words (16 channels
// each) per pixel. In page: the input rows the tile needs, from row y0(oy0), pixel
// x of row y at word ((y - y0(oy0)) * W + x) * n + j. Out page: output row r, pixel
// ox at word (r * W * f + ox) * n + j; UPADD's b page has the layout of the out page.
// eng_arg: [1:0] log2 f, [5:2] n - 1, [13:6] W (input width, <= 255),
//          [21:14] H - 1 (input height), [31:22] oy0.
// eng_arg2 (UPADD): [7:0] ma, [15:8] mb (signed), [20:16] S, [21] relu.
//
// Two phases per output row and channel word j, running side by side on two halves
// of the row buffer (phase 6.2; one after the other before):
//   A: two reads per input pixel (rows y0, y1) -> R[x] = wy0 a + wy1 b (16 lanes,
//      13 bits signed) in one 256-entry half
//   B: one output word per cycle from the other half; the pair (R[x0], R[x1])
//      slides with ox (x0 grows by at most 1, so one buffer read per step)
`timescale 1ns / 1ps

module seg_accel_up (
    input  wire         clk,
    input  wire         rst,
    input  wire         abort,
    input  wire         start,
    input  wire         add,                 // with start: UPADD
    input  wire [31:0]  arg,
    input  wire [31:0]  arg2,
    input  wire [3:0]   in_page,
    input  wire [3:0]   in2_page,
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
    localparam integer RD_LAT = 5;
    localparam integer BL = RD_LAT + 5;      // B pipeline: b1 .. b(BL), UPADD writes at stage BL
    localparam [2:0] A_IDLE = 3'd0, A_ROW = 3'd1, A_SET = 3'd2, A_RD = 3'd3, A_WAIT = 3'd4,
                     A_R2 = 3'd5, A_R3 = 3'd6;           // coordinates over three cycles (phase 7.2)
    localparam [1:0] B_IDLE = 2'd0, B_0 = 2'd1, B_1 = 2'd2, B_RUN = 2'd3;
    integer k;
    genvar g;

    reg  [1:0]  lf;
    reg  [4:0]  n;                           // words per pixel
    reg  [7:0]  win, hin1;
    reg  [9:0]  oy0;
    reg  [15:0] rows;
    reg  [3:0]  in_pg, in2_pg, out_pg;
    reg         ua, relu;
    reg  signed [7:0] ma, mb;
    reg  [5:0]  ush;                         // UPADD shift S + 4
    reg  [1:0]  full;                        // half holds a finished row word (A -> B)

    // ---------------- phase A: row buffer fill ----------------
    reg  [2:0]  as;
    reg  [15:0] ar;                          // output row
    reg  [3:0]  aj;                          // channel word
    reg         ah;                          // half of the row buffer
    reg  [15:0] ylo;                         // input row at page row 0
    reg  [12:0] wn;                          // W * n
    // vertical coordinates of output row oy = oy0 + ar
    wire [16:0] oy    = {7'd0, oy0} + {1'b0, ar};
    wire [17:0] numy  = ({oy, 1'b1} > (18'd1 << lf)) ? {oy, 1'b1} - (18'd1 << lf) : 18'd0;
    wire [15:0] y0    = numy >> ({1'b0, lf} + 3'd1);
    wire [4:0]  fry   = numy[4:0] & ((5'd1 << ({1'b0, lf} + 3'd1)) - 5'd1);
    wire [15:0] y1    = (y0 + 16'd1 > {8'd0, hin1}) ? {8'd0, hin1} : y0 + 16'd1;
    reg  [4:0]  wy0, wy1, fryq;
    reg  [15:0] y0q, y1q, dy0, dy1;
    reg  [11:0] ab0, ab1;                    // page word of (row y0, x = 0, j = 0), (row y1, ...)
    reg  [7:0]  ax;                          // pixel
    reg         aph;                         // 0: read row y0, 1: row y1
    reg  [11:0] aa0, aa1;
    reg  [RD_LAT:1] av, ab, al;              // read valid, "b" read, last read of the word
    reg  [7:0]  axs [1:RD_LAT];
    reg  [127:0] a_q;                        // the "a" word of the pair
    wire        a_rd = (as == A_RD);
    reg  [207:0] rbuf [0:511];               // R: 2 halves x 256 pixels, 16 lanes x 13 bits
    reg  [207:0] r_new;
    always @(*) begin
        for (k = 0; k < 16; k = k + 1)
            r_new[k*13 +: 13] = $signed({1'b0, wy0}) * $signed(a_q[k*8 +: 8]) +
                                $signed({1'b0, wy1}) * $signed(in_dout[k*8 +: 8]);
    end

    // ---------------- phase B: sliding pair, outputs ----------------
    reg  [1:0]  bs;
    reg  [15:0] br;                          // output row
    reg  [3:0]  bj;
    reg         bh;
    reg  [12:0] woutn;                       // W * f * n (one output row)
    reg  [11:0] brow;                        // out word of output row br
    reg  [10:0] ox;                          // output pixel
    reg  [7:0]  px0;                         // x0 of the pair
    reg  [207:0] p0, p1;
    wire [11:0] fx    = 12'd1 << lf;
    // horizontal coordinates of the next output pixel, registered with ox (phase 7.2)
    wire [10:0] oxn   = (bs == B_1) ? 11'd0 : ox + 11'd1;
    wire [11:0] numx  = ({oxn, 1'b1} > fx) ? {oxn, 1'b1} - fx : 12'd0;
    wire [7:0]  x0n   = numx >> ({1'b0, lf} + 3'd1);
    wire [4:0]  frxn  = numx[4:0] & ((5'd1 << ({1'b0, lf} + 3'd1)) - 5'd1);
    wire [7:0]  x1n   = (x0n + 8'd1 >= win) ? win - 8'd1 : x0n + 8'd1;   // x1 after the step
    reg  [7:0]  x0, x1;                      // of ox
    reg  [4:0]  frx;
    wire [7:0]  rrd   = (bs == B_0) ? 8'd0 : (bs == B_1) ? ((win > 8'd1) ? 8'd1 : 8'd0) : x1;
    wire [207:0] r_rd = rbuf[{bh, rrd}];      // async read
    wire        ox_last = (ox + 11'd1 == {win, 3'd0} >> (2'd3 - lf));
    reg  [BL:1] bv;
    reg  [4:0]  b1_fr;
    reg  [11:0] ba [1:BL];                   // out page word
    reg  [11:0] oa;                          // out word of ox
    reg  signed [17:0] b2_s [0:15];          // wx0 R0 + wx1 R1
    reg  [127:0] res, ures;
    wire [4:0]  twof = 5'd2 << lf;
    wire [5:0]  osh  = {3'd0, lf, 1'b0} + 6'd2;               // log2(4 f^2)
    wire signed [17:0] ornd = 18'sd1 <<< (osh - 6'd1);

    assign in_en   = a_rd;
    assign in_addr = {in_pg, aph ? aa1 : aa0};
    assign w_en    = bv[1] && ua;                             // b: the word that will be written
    assign w_addr  = {in2_pg, ba[1]};
    assign o_en    = ua ? bv[BL] : bv[3];
    assign o_addr  = {out_pg, ua ? ba[BL] : ba[3]};
    assign o_din   = ua ? ures : res;

    always @(posedge clk) begin
        // R buffer write: the "b" word of a pair has arrived
        if (av[RD_LAT] && ab[RD_LAT]) rbuf[{ah, axs[RD_LAT]}] <= r_new;
        if (av[RD_LAT] && !ab[RD_LAT]) a_q <= in_dout;
        x0 <= x0n; x1 <= x1n; frx <= frxn;
        // output pipeline
        for (k = 0; k < 16; k = k + 1)
            b2_s[k] <= $signed({1'b0, twof - b1_fr}) * $signed(p0[k*13 +: 13]) +
                       $signed({1'b0, b1_fr}) * $signed(p1[k*13 +: 13]);
        for (k = 0; k < 16; k = k + 1)
            res[k*8 +: 8] <= (b2_s[k] + ornd) >>> osh;
    end

    // UPADD lanes: U (stage 2) waits for b (read at stage 1, there at stage 1 + RD_LAT),
    // then multiply, add + round, shift + saturate + ReLU
    reg  signed [25:0] urnd;
    generate
        for (g = 0; g < 16; g = g + 1) begin : g_ua
            reg  signed [12:0] ud [0:RD_LAT - 1];              // stages 3 .. RD_LAT + 2
            reg  signed [7:0]  bq;                             // stage RD_LAT + 2
            (* use_dsp = "yes" *) reg signed [20:0] mu;        // stage RD_LAT + 3
            (* use_dsp = "yes" *) reg signed [19:0] mv;        // 16 b mb: the x 16 is in the operand, see below
            reg  signed [25:0] sm;                             // stage RD_LAT + 4
            wire signed [25:0] sh = sm >>> ush;
            wire        [7:0]  y  = (sh > 26'sd127) ? 8'h7F : (sh < -26'sd128) ? 8'h80 : sh[7:0];
            integer i;
            always @(posedge clk) begin
                ud[0] <= b2_s[g][12:0];                        // f = 2: |U| <= 2^11
                for (i = 1; i < RD_LAT; i = i + 1) ud[i] <= ud[i - 1];
                bq <= w_dout[g*8 +: 8];
                mu <= ud[RD_LAT - 1] * ma;
                // Not "bq * mb" here and "{mv, 4'd0}" in the sum: Vivado 2025.2 packs that into a
                // PCOUT -> PCIN cascade and drops the shift (right in simulation, wrong on the board;
                // sim/tb_up_netlist.v compares the synthesised netlist with this file)
                mv <= $signed({bq, 4'd0}) * mb;
                sm <= mu + mv + urnd;
                ures[g*8 +: 8] <= (relu && y[7]) ? 8'd0 : y;
            end
        end
    endgenerate

    always @(posedge clk) begin
        if (rst) begin
            as <= A_IDLE; bs <= B_IDLE; busy <= 1'b0; done <= 1'b0; err <= 1'b0; full <= 2'b00;
            av <= {RD_LAT{1'b0}}; ab <= {RD_LAT{1'b0}}; al <= {RD_LAT{1'b0}}; bv <= {BL{1'b0}};
            ua <= 1'b0; relu <= 1'b0; ma <= 8'sd0; mb <= 8'sd0; ush <= 6'd0; urnd <= 26'sd0;
        end else begin
            done <= 1'b0;
            err  <= 1'b0;
            av <= {av[RD_LAT-1:1], a_rd};
            ab <= {ab[RD_LAT-1:1], aph};
            al <= {al[RD_LAT-1:1], a_rd && aph && ax + 8'd1 == win};
            axs[1] <= ax;
            for (k = 2; k <= RD_LAT; k = k + 1) axs[k] <= axs[k - 1];
            bv <= {bv[BL-1:1], bs == B_RUN};
            for (k = 2; k <= BL; k = k + 1) ba[k] <= ba[k - 1];

            if (start) begin
                if (arg[13:6] == 8'd0 || arg[1:0] == 2'd0 || len == 16'd0 || (add && arg[1:0] != 2'd1)) err <= 1'b1;
                else begin
                    busy <= 1'b1;
                    lf <= arg[1:0]; n <= {1'b0, arg[5:2]} + 5'd1; win <= arg[13:6]; hin1 <= arg[21:14];
                    oy0 <= arg[31:22]; rows <= len;
                    in_pg <= in_page; in2_pg <= in2_page; out_pg <= out_page;
                    wn <= arg[13:6] * ({1'b0, arg[5:2]} + 5'd1);
                    woutn <= (arg[13:6] * ({1'b0, arg[5:2]} + 5'd1)) << arg[1:0];
                    ua <= add; ma <= arg2[7:0]; mb <= arg2[15:8]; relu <= arg2[21];
                    ush <= {1'b0, arg2[20:16]} + 6'd4;
                    urnd <= 26'sd1 <<< ({1'b0, arg2[20:16]} + 6'd3);
                    full <= 2'b00;
                    as <= A_ROW; ar <= 16'd0; aj <= 4'd0; ah <= 1'b0;
                    bs <= B_0;   br <= 16'd0; bj <= 4'd0; bh <= 1'b0; brow <= 12'd0;
                end
            end else begin
                // ================= A =================
                case (as)
                    // vertical weights and the page rows of output row ar; first row: page base
                    A_ROW: begin y0q <= y0; y1q <= y1; fryq <= fry; as <= A_R2; end
                    A_R2: begin
                        if (ar == 16'd0) ylo <= y0q;
                        wy0 <= twof - fryq; wy1 <= fryq;
                        dy0 <= (ar == 16'd0) ? 16'd0 : y0q - ylo;
                        dy1 <= (ar == 16'd0) ? y1q - y0q : y1q - ylo;
                        as <= A_R3;
                    end
                    A_R3: begin
                        ab0 <= dy0[7:0] * wn[11:0]; ab1 <= dy1[7:0] * wn[11:0];
                        as <= A_SET;
                    end
                    // set the read pointers of word aj once the half is free
                    A_SET: if (!full[ah]) begin
                        aa0 <= ab0 + {8'd0, aj}; aa1 <= ab1 + {8'd0, aj};
                        ax <= 8'd0; aph <= 1'b0;
                        as <= A_RD;
                    end
                    // a (row y0), then b (row y1), for every pixel
                    A_RD: begin
                        if (aph) begin
                            aa0 <= aa0 + {7'd0, n}; aa1 <= aa1 + {7'd0, n};
                            if (ax + 8'd1 == win) as <= A_WAIT;
                            else ax <= ax + 8'd1;
                        end
                        aph <= ~aph;
                    end
                    // the last R is being written: hand the half to B
                    A_WAIT: if (al[RD_LAT]) begin
                        full[ah] <= 1'b1; ah <= ~ah;
                        if ({1'b0, aj} + 5'd1 == n) begin
                            aj <= 4'd0; ar <= ar + 16'd1;
                            as <= (ar + 16'd1 == rows) ? A_IDLE : A_ROW;
                        end else begin
                            aj <= aj + 4'd1; as <= A_SET;
                        end
                    end
                    default: ;
                endcase

                // ================= B =================
                case (bs)
                    // the pair (R[0], R[min(1, W-1)])
                    B_0: if (full[bh]) begin p0 <= r_rd; bs <= B_1; end
                    B_1: begin
                        p1 <= r_rd; px0 <= 8'd0;
                        ox <= 11'd0; oa <= brow + {8'd0, bj};
                        bs <= B_RUN;
                    end
                    // one output word per cycle
                    B_RUN: begin
                        b1_fr <= frx; ba[1] <= oa;
                        if (x0 != px0) begin                 // x0 grew by one: slide the pair
                            p0 <= p1; p1 <= r_rd; px0 <= x0;
                        end
                        oa <= oa + {7'd0, n};
                        ox <= ox + 11'd1;
                        if (ox_last) begin
                            full[bh] <= 1'b0; bh <= ~bh; bs <= B_0;
                            if ({1'b0, bj} + 5'd1 == n) begin
                                bj <= 4'd0; br <= br + 16'd1; brow <= brow + woutn;
                                if (br + 16'd1 == rows) bs <= B_IDLE;
                            end else
                                bj <= bj + 4'd1;
                        end
                    end
                    default: ;
                endcase
            end

            if (busy && as == A_IDLE && bs == B_IDLE && bv == {BL{1'b0}} && !start) begin
                busy <= 1'b0; done <= 1'b1;
            end
            if (abort) begin
                as <= A_IDLE; bs <= B_IDLE; busy <= 1'b0; done <= 1'b0; err <= 1'b0;
                av <= {RD_LAT{1'b0}}; al <= {RD_LAT{1'b0}}; bv <= {BL{1'b0}}; full <= 2'b00;
            end
        end
    end

endmodule
