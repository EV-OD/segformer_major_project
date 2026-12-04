// UPSAMPLE unit (phase 5.4, op 0x18, inside engine 0's seg_accel_engine).
// Bilinear x f (f = 2, 4, 8), align_corners = False, bit-exact with
// scripts/int_ops.py upsample_ref (ARCHITECTURE.md §5.8 / §5.11):
//   per axis: num = max(2o + 1 - f, 0), i0 = num >> log2(2f), fr = num & (2f - 1),
//             weights (2f - fr, fr) on (i0, min(i0 + 1, n - 1))
//   y = (sum_y sum_x wy wx x + 2 f^2) >> log2(4 f^2)   (one rounding, no saturation needed)
//
// One tile = eng_len output rows starting at output row oy0, n words (16 channels
// each) per pixel. In page: the input rows the tile needs, from row y0(oy0), pixel
// x of row y at word ((y - y0(oy0)) * W + x) * n + j. Out page: output row r, pixel
// ox at word (r * W * f + ox) * n + j.
// eng_arg: [1:0] log2 f, [5:2] n - 1, [13:6] W (input width, <= 255),
//          [21:14] H - 1 (input height), [31:22] oy0.
//
// Per output row and channel word j:
//   A: two reads per input pixel (rows y0, y1) -> R[x] = wy0 a + wy1 b (16 lanes,
//      13 bits signed) in a 256-entry row buffer
//   B: one output word per cycle; the pair (R[x0], R[x1]) slides with ox (x0 grows
//      by at most 1, so one buffer read per step) -> (wx0 R0 + wx1 R1 + rnd) >> sh
`timescale 1ns / 1ps

module seg_accel_up (
    input  wire         clk,
    input  wire         rst,
    input  wire         abort,
    input  wire         start,
    input  wire [31:0]  arg,
    input  wire [3:0]   in_page,
    input  wire [3:0]   out_page,
    input  wire [15:0]  len,
    output reg          busy,
    output reg          done,
    output reg          err,

    output wire         in_en,
    output wire [15:0]  in_addr,
    input  wire [127:0] in_dout,
    output wire         o_en,
    output wire [15:0]  o_addr,
    output wire [127:0] o_din
);
    localparam integer RD_LAT = 4;
    localparam [2:0] U_IDLE = 3'd0, U_ROW = 3'd1, U_A = 3'd2, U_AW = 3'd3, U_B0 = 3'd4, U_B1 = 3'd5,
                     U_B = 3'd6, U_BW = 3'd7;
    integer k;
    genvar g;

    reg  [2:0]  st;
    reg  [1:0]  lf;
    reg  [4:0]  n;                           // words per pixel
    reg  [7:0]  win, hin1;
    reg  [9:0]  oy0;
    reg  [15:0] rows, r;
    reg  [3:0]  in_pg, out_pg;
    reg  [3:0]  j;
    reg  [15:0] ylo;                         // input row at page row 0
    reg  [12:0] wn;                          // W * n
    reg  [10:0] woutn;                       // W * f * n (one output row)

    // vertical coordinates of output row oy = oy0 + r
    wire [16:0] oy    = {7'd0, oy0} + {1'b0, r};
    wire [17:0] numy  = ({oy, 1'b1} > (18'd1 << lf)) ? {oy, 1'b1} - (18'd1 << lf) : 18'd0;
    wire [15:0] y0    = numy >> ({1'b0, lf} + 3'd1);
    wire [4:0]  fry   = numy[4:0] & ((5'd1 << ({1'b0, lf} + 3'd1)) - 5'd1);
    wire [15:0] y1    = (y0 + 16'd1 > {8'd0, hin1}) ? {8'd0, hin1} : y0 + 16'd1;
    reg  [4:0]  wy0, wy1;
    reg  [10:0] ab0, ab1;                    // page word of (row y0, x = 0, j), (row y1, ...)

    // ---------------- phase A: reads ----------------
    reg  [7:0]  ax;                          // pixel
    reg         aph;                         // 0: read row y0, 1: row y1
    reg  [10:0] aa0, aa1;
    reg  [RD_LAT:1] av, ab;                  // read valid, "b" read
    reg  [7:0]  axs [1:RD_LAT];
    reg  [127:0] a_q;                        // the "a" word of the pair
    wire        a_rd = (st == U_A);
    reg  [207:0] rbuf [0:255];               // R: 16 lanes x 13 bits
    reg  [207:0] r_new;
    always @(*) begin
        for (k = 0; k < 16; k = k + 1)
            r_new[k*13 +: 13] = $signed({1'b0, wy0}) * $signed(a_q[k*8 +: 8]) +
                                $signed({1'b0, wy1}) * $signed(in_dout[k*8 +: 8]);
    end

    // ---------------- phase B: sliding pair, outputs ----------------
    reg  [10:0] ox;                          // output pixel
    reg  [7:0]  px0;                         // x0 of the pair
    reg  [207:0] p0, p1;
    wire [11:0] fx    = 12'd1 << lf;
    wire [11:0] numx  = ({ox, 1'b1} > fx) ? {ox, 1'b1} - fx : 12'd0;
    wire [7:0]  x0    = numx >> ({1'b0, lf} + 3'd1);
    wire [4:0]  frx   = numx[4:0] & ((5'd1 << ({1'b0, lf} + 3'd1)) - 5'd1);
    wire [7:0]  x1n   = (x0 + 8'd1 >= win) ? win - 8'd1 : x0 + 8'd1;     // x1 after the step
    reg  [7:0]  rrd;                         // rbuf read address (async)
    wire [207:0] r_rd = rbuf[rrd];
    reg         b1_v, b2_v, b3_v;
    reg  [4:0]  b1_fr;
    reg  [10:0] b1_a, b2_a, b3_a;            // out page word
    reg  [10:0] oa;                          // out word of ox
    reg  signed [17:0] b2_s [0:15];          // wx0 R0 + wx1 R1
    reg  [127:0] res;
    wire [4:0]  twof = 5'd2 << lf;
    wire [5:0]  osh  = {3'd0, lf, 1'b0} + 6'd2;               // log2(4 f^2)
    wire signed [17:0] ornd = 18'sd1 <<< (osh - 6'd1);

    assign in_en   = a_rd;
    assign in_addr = {1'b0, in_pg, aph ? aa1 : aa0};
    assign o_en    = b3_v;
    assign o_addr  = {1'b0, out_pg, b3_a};
    assign o_din   = res;

    always @(posedge clk) begin
        // R buffer write: the "b" word of a pair has arrived
        if (av[RD_LAT] && ab[RD_LAT]) rbuf[axs[RD_LAT]] <= r_new;
        if (av[RD_LAT] && !ab[RD_LAT]) a_q <= in_dout;
        // output pipeline
        for (k = 0; k < 16; k = k + 1)
            b2_s[k] <= $signed({1'b0, twof - b1_fr}) * $signed(p0[k*13 +: 13]) +
                       $signed({1'b0, b1_fr}) * $signed(p1[k*13 +: 13]);
        for (k = 0; k < 16; k = k + 1)
            res[k*8 +: 8] <= (b2_s[k] + ornd) >>> osh;
    end

    always @(posedge clk) begin
        if (rst) begin
            st <= U_IDLE; busy <= 1'b0; done <= 1'b0; err <= 1'b0;
            av <= {RD_LAT{1'b0}}; ab <= {RD_LAT{1'b0}}; b1_v <= 1'b0; b2_v <= 1'b0; b3_v <= 1'b0;
        end else begin
            done <= 1'b0;
            err  <= 1'b0;
            av <= {av[RD_LAT-1:1], a_rd};
            ab <= {ab[RD_LAT-1:1], aph};
            axs[1] <= ax;
            for (k = 2; k <= RD_LAT; k = k + 1) axs[k] <= axs[k - 1];
            b1_v <= 1'b0;
            b2_v <= b1_v; b2_a <= b1_a;
            b3_v <= b2_v; b3_a <= b2_a;

            case (st)
                U_IDLE: if (start) begin
                    if (arg[13:6] == 8'd0 || arg[1:0] == 2'd0 || len == 16'd0) err <= 1'b1;
                    else begin
                        busy <= 1'b1;
                        lf <= arg[1:0]; n <= {1'b0, arg[5:2]} + 5'd1; win <= arg[13:6]; hin1 <= arg[21:14];
                        oy0 <= arg[31:22]; rows <= len; r <= 16'd0;
                        in_pg <= in_page; out_pg <= out_page;
                        wn <= arg[13:6] * ({1'b0, arg[5:2]} + 5'd1);
                        woutn <= (arg[13:6] * ({1'b0, arg[5:2]} + 5'd1)) << arg[1:0];
                        st <= U_ROW;
                    end
                end
                // vertical weights and the page rows of output row r; first row: page base
                U_ROW: begin
                    if (r == 16'd0) ylo <= y0;
                    wy0 <= twof - fry; wy1 <= fry;
                    ab0 <= (((r == 16'd0) ? 16'd0 : y0 - ylo) * wn);
                    ab1 <= (((r == 16'd0) ? y1 - y0 : y1 - ylo) * wn);
                    j <= 4'd0;
                    st <= U_AW;
                end
                // set the read pointers of word j
                U_AW: begin
                    aa0 <= ab0 + {7'd0, j}; aa1 <= ab1 + {7'd0, j};
                    ax <= 8'd0; aph <= 1'b0;
                    st <= U_A;
                end
                // A: a (row y0), then b (row y1), for every pixel
                U_A: begin
                    if (aph) begin
                        aa0 <= aa0 + {6'd0, n}; aa1 <= aa1 + {6'd0, n};
                        if (ax + 8'd1 == win) st <= U_B0;
                        else ax <= ax + 8'd1;
                    end
                    aph <= ~aph;
                end
                // wait for the last R write, then load the pair (R[0], R[min(1, W-1)])
                U_B0: if (av == {RD_LAT{1'b0}}) begin
                    rrd <= 8'd0; st <= U_B1;
                end
                U_B1: begin
                    p0 <= r_rd; rrd <= (win > 8'd1) ? 8'd1 : 8'd0; px0 <= 8'd0;
                    ox <= 11'd0; oa <= r * woutn + {7'd0, j};
                    st <= U_BW;
                end
                U_BW: begin p1 <= r_rd; st <= U_B; end
                // B: one output word per cycle
                U_B: begin
                    b1_v <= 1'b1; b1_fr <= frx; b1_a <= oa;
                    if (x0 != px0) begin                 // x0 grew by one: slide the pair
                        p0 <= p1; p1 <= rbuf[x1n]; px0 <= x0;
                    end
                    oa <= oa + {6'd0, n};
                    if (ox + 11'd1 == {win, 3'd0} >> (2'd3 - lf)) begin
                        if ({1'b0, j} + 5'd1 == n) begin
                            if (r + 16'd1 == rows) st <= U_IDLE;
                            else begin r <= r + 16'd1; st <= U_ROW; end
                        end else begin
                            j <= j + 4'd1; st <= U_AW;
                        end
                    end else ox <= ox + 11'd1;
                end
                default: st <= U_IDLE;
            endcase

            if (busy && st == U_IDLE && !b1_v && !b2_v && !b3_v && !start) begin
                busy <= 1'b0; done <= 1'b1;
            end
            if (abort) begin
                st <= U_IDLE; busy <= 1'b0; done <= 1'b0; err <= 1'b0;
                av <= {RD_LAT{1'b0}}; b1_v <= 1'b0; b2_v <= 1'b0; b3_v <= 1'b0;
            end
        end
    end

endmodule
