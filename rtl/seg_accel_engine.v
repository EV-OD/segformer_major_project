// Compute Engine (ARCHITECTURE.md §5.4) -- element-wise vector unit.
// Streams eng_len 128-bit words from the input page (and, for ADD, the same
// number from a second page through the w port) and applies one op to the
// 16 signed INT8 lanes of each word (5-cycle page read latency since phase 7.2, then a
// register stage so the BRAM output and the lane math get a cycle each):
//   0xF0 TEST_COPY  y = x
//   0x10 RELU       y = max(x, 0)                                  (MLP decoder)
//   0x11 GELU       y = gelu_lut(x), Q4.4 in and out                (Mix-FFN)
//   0x12 REQUANT    y = sat8(((x * M + round) >>> S) + zp)          (between layers)
//                   eng_arg: [15:0] M (signed), [20:16] S, [31:24] zp (signed)
//   0x13 ADD        y = sat8(((a * Ma + b * Mb + round) >>> S) + zp) (residual)
//                   a = input page, b = w port (wgt_buf page at eng_w_base)
//                   eng_arg: [7:0] Ma (signed), [15:8] Mb (signed), [20:16] S, [31:24] zp
//   0x14 ARGMAX     per pixel, index of the largest of C = 16 * wpp channels
//                   (first wins on ties); 1 byte per pixel, 16 pixels per output
//                   word. eng_arg: [7:0] wpp = words per pixel (C / 16)
// With HAS_PARAM_OPS (engine 0; phase 5.2), ops with a parameter page (w port):
//   0x16 LAYERNORM  per token of C = 16 n channels (seg_accel_ln.v)
//                   eng_arg: [7:0] n, [8] load parameters, [20:16] S, [31:24] zp
//   0x18 UPSAMPLE   bilinear x 2 / 4 / 8 (seg_accel_up.v, phase 5.4)
//   0x19 UPADD      x 2 upsample of the in page + the w port's page (phase 6.2),
//                   eng_arg as UPSAMPLE, eng_arg2 = {relu [21], S [20:16], mb, ma}
//   0x17 LUT        y = table[x + 128], a 256-entry table per layer (GELU at any
//                   scale): 16 words on the w page, entry e = byte e % 16 of word
//                   e / 16; loaded into the 16 lanes when eng_arg[8] is set (first
//                   tile of the layer, ~350 cycles) and kept for the next tiles
// Any other op raises eng_err.
//
// Engine interface (ARCHITECTURE.md §5.5, every engine follows it): eng_start
// pulse with op, arg, in / in2 / out page and len (128-bit words, <= 4096 = one
// 64 KB page) -> eng_busy while working, then a one-cycle eng_done or eng_err.
// The ports carry {page[3:0], word[11:0]} so router_b (the crossbar) can send
// each access to that page's bank. abort (layer_seq) stops a tile at once.
`timescale 1ns / 1ps

module seg_accel_engine #(
    parameter integer HAS_PARAM_OPS = 1     // LAYERNORM and LUT (engine 0 only)
) (
    (* X_INTERFACE_INFO = "xilinx.com:signal:clock:1.0 clk CLK" *)
    (* X_INTERFACE_PARAMETER = "ASSOCIATED_RESET rst" *)
    input  wire         clk,
    (* X_INTERFACE_INFO = "xilinx.com:signal:reset:1.0 rst RST" *)
    (* X_INTERFACE_PARAMETER = "POLARITY ACTIVE_HIGH" *)
    input  wire         rst,

    input  wire         abort,
    input  wire         eng_start,
    input  wire [7:0]   eng_op,
    input  wire [31:0]  eng_arg,
    input  wire [31:0]  eng_arg2,       // UPADD only (phase 6.2)
    input  wire [3:0]   eng_in_page,
    input  wire [3:0]   eng_in2_page,
    input  wire [3:0]   eng_out_page,
    input  wire [15:0]  eng_len,
    output wire         eng_busy,
    output wire         eng_done,
    output wire         eng_err,

    // through Data Router B (BRAM masters, address = {page, word})
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 in_port CLK" *)
    (* X_INTERFACE_MODE = "master" *)
    (* X_INTERFACE_PARAMETER = "MASTER_TYPE OTHER, READ_LATENCY 5" *)
    output wire         in_clk,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 in_port RST" *)
    output wire         in_rst,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 in_port EN" *)
    output wire         in_en,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 in_port WE" *)
    output wire         in_we,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 in_port ADDR" *)
    output wire [15:0]  in_addr,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 in_port DIN" *)
    output wire [127:0] in_din,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 in_port DOUT" *)
    input  wire [127:0] in_dout,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 w_port CLK" *)
    (* X_INTERFACE_MODE = "master" *)
    (* X_INTERFACE_PARAMETER = "MASTER_TYPE OTHER, READ_LATENCY 5" *)
    output wire         w_clk,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 w_port RST" *)
    output wire         w_rst,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 w_port EN" *)
    output wire         w_en,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 w_port WE" *)
    output wire         w_we,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 w_port ADDR" *)
    output wire [15:0]  w_addr,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 w_port DIN" *)
    output wire [127:0] w_din,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 w_port DOUT" *)
    input  wire [127:0] w_dout,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 out_port CLK" *)
    (* X_INTERFACE_MODE = "master" *)
    (* X_INTERFACE_PARAMETER = "MASTER_TYPE OTHER, READ_LATENCY 5" *)
    output wire         o_clk,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 out_port RST" *)
    output wire         o_rst,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 out_port EN" *)
    output wire         o_en,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 out_port WE" *)
    output wire         o_we,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 out_port ADDR" *)
    output wire [15:0]  o_addr,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 out_port DIN" *)
    output wire [127:0] o_din,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 out_port DOUT" *)
    input  wire [127:0] o_dout
);

    localparam [7:0] OP_TEST_COPY = 8'hF0,
                     OP_RELU      = 8'h10,
                     OP_GELU      = 8'h11,
                     OP_REQUANT   = 8'h12,
                     OP_ADD       = 8'h13,
                     OP_ARGMAX    = 8'h14,
                     OP_LN        = 8'h16,
                     OP_LUT       = 8'h17,
                     OP_UP        = 8'h18,
                     OP_UPADD     = 8'h19;

    wire is_ln = HAS_PARAM_OPS != 0 && eng_op == OP_LN;
    wire is_up = HAS_PARAM_OPS != 0 && (eng_op == OP_UP || eng_op == OP_UPADD);
    wire op_ok = eng_op == OP_TEST_COPY || eng_op == OP_RELU || eng_op == OP_GELU ||
                 eng_op == OP_REQUANT   || eng_op == OP_ADD  || eng_op == OP_ARGMAX ||
                 (HAS_PARAM_OPS != 0 && eng_op == OP_LUT);

    // vector path status; the LayerNorm and UPSAMPLE units have their own
    reg  v_busy, v_done, v_err;
    wire l_busy, l_done, l_err;
    wire u_busy, u_done, u_err;
    assign eng_busy = v_busy | l_busy | u_busy;
    assign eng_done = v_done | l_done | u_done;
    assign eng_err  = v_err  | l_err  | u_err;

    reg  [15:0] len, rd_idx, wr_idx;
    reg  [3:0]  in_pg, in2_pg, out_pg;
    reg  [7:0]  op;
    reg  [31:0] arg;
    // phase 4.4: page reads take RD_LAT cycles (router_b registers both ways), and
    // the lane math is split over two stages (p2: multiply + round / LUT / max tree,
    // p3: shift, zero point, saturate, select)
    localparam integer RD_LAT = 5;
    integer k;
    reg  [RD_LAT:1] rv;            // rv[k]: a read was issued k cycles ago
    reg         p2_v;          // registered read data (d_in / d_w) valid this cycle
    reg         p3_v;          // stage-2 results valid this cycle
    reg  [127:0] d_in, d_w;
    reg  [127:0] d2, gelu_q;
    reg  signed [31:0] sum_q [0:15];
    wire signed [31:0] sum_w [0:15];
    reg  [11:0] word_max_q;
    reg         wr_v;          // result word in res, written this cycle
    reg  [127:0] res;
    // LUT table load (phase 5.2): word tl_word of the w page -> tl_buf -> 16 bytes
    reg         tl_act, tl_rd, tl_wr;
    reg  [3:0]  tl_word, tl_byte;
    reg  [RD_LAT:1] tlv;
    reg  [127:0] tl_buf;
    wire        reading = v_busy && rd_idx != len && !tl_act;
    wire        two_in  = (op == OP_ADD);

    // REQUANT / ADD parameters (shared shift, rounding and zero point)
    wire        [4:0]  rq_s     = arg[20:16];
    wire signed [7:0]  rq_zp    = arg[31:24];
    wire signed [31:0] rq_round = (rq_s == 5'd0) ? 32'sd0 : (32'sd1 <<< (rq_s - 5'd1));
    wire signed [15:0] m_a      = (op == OP_ADD) ? {{8{arg[7]}}, arg[7:0]} : arg[15:0];
    wire signed [15:0] m_b      = {{8{arg[15]}}, arg[15:8]};

    function [7:0] sat8(input signed [31:0] v);
        sat8 = (v > 32'sd127) ? 8'h7F : (v < -32'sd128) ? 8'h80 : v[7:0];
    endfunction

    // element-wise lanes
    wire [127:0] gelu_y, gelu_lut_y;
    wire [127:0] lane_y;
    genvar g;
    generate
        for (g = 0; g < 16; g = g + 1) begin : g_lane
            wire signed [7:0]  x   = d_in[g*8 +: 8];
            wire signed [7:0]  b   = d_w[g*8 +: 8];
            wire signed [31:0] pa  = x * m_a;
            wire signed [31:0] pb  = b * m_b;
            wire signed [31:0] rq  = (sum_q[g] >>> rq_s) + rq_zp;           // stage p3

            seg_accel_gelu_lut u_gelu (.x(d_in[g*8 +: 8]), .y(gelu_lut_y[g*8 +: 8]));
            if (HAS_PARAM_OPS != 0) begin : g_tbl
                reg [7:0] tbl [0:255];               // LUTRAM, one copy per lane
                always @(posedge clk) if (tl_wr) tbl[{tl_word, tl_byte}] <= tl_buf[tl_byte*8 +: 8];
                assign gelu_y[g*8 +: 8] = (op == OP_LUT) ? tbl[{~d_in[g*8+7], d_in[g*8 +: 7]}] : gelu_lut_y[g*8 +: 8];
            end else begin : g_notbl
                assign gelu_y[g*8 +: 8] = gelu_lut_y[g*8 +: 8];
            end

            wire signed [7:0]  x2  = d2[g*8 +: 8];
            assign sum_w[g] = pa + (two_in ? pb : 32'sd0) + rq_round;                  // stage p2

            assign lane_y[g*8 +: 8] = (op == OP_RELU)                      ? (x2[7] ? 8'h00 : x2) :
                                      (op == OP_GELU || op == OP_LUT)      ? gelu_q[g*8 +: 8] :
                                      (op == OP_REQUANT || op == OP_ADD)   ? sat8(rq) :
                                                                             d2[g*8 +: 8];
        end
    endgenerate

    // ARGMAX: largest of the 16 lanes (lower index wins on ties), 4-level tree
    function [11:0] vmax(input [11:0] a, input [11:0] b);   // {idx[3:0], val[7:0]}
        vmax = ($signed(b[7:0]) > $signed(a[7:0])) ? b : a;
    endfunction
    wire [11:0] t0 [0:15];
    wire [11:0] t1 [0:7];
    wire [11:0] t2 [0:3];
    wire [11:0] t3 [0:1];
    generate
        for (g = 0; g < 16; g = g + 1) begin : g_t0 assign t0[g] = {g[3:0], d_in[g*8 +: 8]}; end
        for (g = 0; g < 8;  g = g + 1) begin : g_t1 assign t1[g] = vmax(t0[2*g], t0[2*g+1]); end
        for (g = 0; g < 4;  g = g + 1) begin : g_t2 assign t2[g] = vmax(t1[2*g], t1[2*g+1]); end
        for (g = 0; g < 2;  g = g + 1) begin : g_t3 assign t3[g] = vmax(t2[2*g], t2[2*g+1]); end
    endgenerate
    wire [11:0]       word_max = vmax(t3[0], t3[1]);
    reg  [7:0]        am_wcnt;              // word of the current pixel
    reg  [3:0]        am_lane;              // pixel position in the output word
    reg  signed [7:0] am_best;
    reg  [7:0]        am_best_idx;
    reg  [127:0]      am_acc;
    wire [7:0]        am_wpp     = (arg[7:0] == 8'd0) ? 8'd1 : arg[7:0];
    wire [7:0]        cand_idx   = {am_wcnt[3:0], word_max_q[11:8]};
    wire              cand_wins  = (am_wcnt == 8'd0) || ($signed(word_max_q[7:0]) > am_best);
    wire [7:0]        pix_idx    = cand_wins ? cand_idx : am_best_idx;
    wire signed [7:0] pix_val    = cand_wins ? $signed(word_max_q[7:0]) : am_best;
    wire              pix_last   = (am_wcnt == am_wpp - 8'd1);

    // LayerNorm unit (engine 0)
    wire         l_in_en, l_w_en, l_o_en;
    wire [15:0]  l_in_addr, l_w_addr, l_o_addr;
    wire [127:0] l_o_din;
    wire         u_in_en, u_w_en, u_o_en;
    wire [15:0]  u_in_addr, u_w_addr, u_o_addr;
    wire [127:0] u_o_din;
    generate
        if (HAS_PARAM_OPS != 0) begin : g_ln
            seg_accel_ln u_ln (
                .clk(clk), .rst(rst), .abort(abort),
                .start(eng_start && is_ln && !eng_busy), .arg(eng_arg),
                .in_page(eng_in_page), .w_page(eng_in2_page), .out_page(eng_out_page), .len(eng_len),
                .busy(l_busy), .done(l_done), .err(l_err),
                .in_en(l_in_en), .in_addr(l_in_addr), .in_dout(in_dout),
                .w_en(l_w_en), .w_addr(l_w_addr), .w_dout(w_dout),
                .o_en(l_o_en), .o_addr(l_o_addr), .o_din(l_o_din));
            seg_accel_up u_up (
                .clk(clk), .rst(rst), .abort(abort),
                .start(eng_start && is_up && !eng_busy), .add(eng_op == OP_UPADD), .arg(eng_arg), .arg2(eng_arg2),
                .in_page(eng_in_page), .in2_page(eng_in2_page), .out_page(eng_out_page), .len(eng_len),
                .busy(u_busy), .done(u_done), .err(u_err),
                .in_en(u_in_en), .in_addr(u_in_addr), .in_dout(in_dout),
                .w_en(u_w_en), .w_addr(u_w_addr), .w_dout(w_dout),
                .o_en(u_o_en), .o_addr(u_o_addr), .o_din(u_o_din));
        end else begin : g_noln
            assign l_busy = 1'b0; assign l_done = 1'b0; assign l_err = 1'b0;
            assign l_in_en = 1'b0; assign l_w_en = 1'b0; assign l_o_en = 1'b0;
            assign l_in_addr = 16'd0; assign l_w_addr = 16'd0; assign l_o_addr = 16'd0; assign l_o_din = 128'd0;
            assign u_busy = 1'b0; assign u_done = 1'b0; assign u_err = 1'b0;
            assign u_in_en = 1'b0; assign u_w_en = 1'b0; assign u_o_en = 1'b0; assign u_w_addr = 16'd0;
            assign u_in_addr = 16'd0; assign u_o_addr = 16'd0; assign u_o_din = 128'd0;
        end
    endgenerate

    assign in_clk  = clk;  assign in_rst = rst;
    assign in_en   = reading | l_in_en | u_in_en;
    assign in_we   = 1'b0;
    assign in_addr = l_in_en ? l_in_addr : u_in_en ? u_in_addr : {in_pg, rd_idx[11:0]};
    assign in_din  = 128'd0;
    assign w_clk   = clk;  assign w_rst  = rst;
    assign w_en    = (reading && two_in) | tl_rd | l_w_en | u_w_en;
    assign w_we    = 1'b0;
    assign w_addr  = l_w_en ? l_w_addr : u_w_en ? u_w_addr : tl_rd ? {in2_pg, 8'd0, tl_word} : {in2_pg, rd_idx[11:0]};
    assign w_din   = 128'd0;
    assign o_clk   = clk;  assign o_rst  = rst;
    assign o_en    = wr_v | l_o_en | u_o_en;
    assign o_we    = wr_v | l_o_en | u_o_en;
    assign o_addr  = l_o_en ? l_o_addr : u_o_en ? u_o_addr : {out_pg, wr_idx[11:0]};
    assign o_din   = l_o_en ? l_o_din : u_o_en ? u_o_din : res;

    // pipeline: read (rd_idx) -> RD_LAT cycles -> d_in / d_w registered -> p2: multiply + round, LUT, max tree
    //           -> p3: shift, zero point, saturate, select -> registered result, write
    //           -> registered result, write
    always @(posedge clk) begin
        if (rst) begin
            v_busy <= 1'b0; v_done <= 1'b0; v_err <= 1'b0;
            tl_act <= 1'b0; tl_rd <= 1'b0; tl_wr <= 1'b0; tl_word <= 4'd0; tl_byte <= 4'd0;
            tlv <= {RD_LAT{1'b0}}; tl_buf <= 128'd0;
            len <= 16'd0; rd_idx <= 16'd0; wr_idx <= 16'd0;
            in_pg <= 4'd0; in2_pg <= 4'd0; out_pg <= 4'd0;
            rv <= {RD_LAT{1'b0}}; p2_v <= 1'b0; p3_v <= 1'b0; wr_v <= 1'b0; d_in <= 128'd0; d_w <= 128'd0;
            op <= OP_TEST_COPY; arg <= 32'd0; res <= 128'd0;
            am_wcnt <= 8'd0; am_lane <= 4'd0; am_best <= 8'sd0; am_best_idx <= 8'd0; am_acc <= 128'd0;
        end else begin
            v_done <= 1'b0;
            v_err  <= 1'b0;

            // LUT table load: read word, wait for it, write its 16 bytes, next word
            tl_rd <= 1'b0;
            tlv   <= {tlv[RD_LAT-1:1], tl_rd};
            if (tlv[RD_LAT]) begin tl_buf <= w_dout; tl_wr <= 1'b1; tl_byte <= 4'd0; end
            if (tl_wr) begin
                tl_byte <= tl_byte + 4'd1;
                if (tl_byte == 4'd15) begin
                    tl_wr <= 1'b0;
                    if (tl_word == 4'd15) tl_act <= 1'b0;
                    else begin tl_word <= tl_word + 4'd1; tl_rd <= 1'b1; end
                end
            end
            rv       <= {rv[RD_LAT-1:1], reading};
            p2_v     <= rv[RD_LAT];          // read data is valid RD_LAT cycles after the read
            p3_v     <= p2_v;
            if (rv[RD_LAT]) begin d_in <= in_dout; d_w <= w_dout; end
            if (p2_v) begin
                d2 <= d_in; gelu_q <= gelu_y; word_max_q <= word_max;
                for (k = 0; k < 16; k = k + 1) sum_q[k] <= sum_w[k];
            end
            wr_v     <= 1'b0;

            if (p3_v) begin
                if (op == OP_ARGMAX) begin
                    if (pix_last) begin
                        am_wcnt <= 8'd0;
                        am_lane <= am_lane + 4'd1;
                        am_acc[am_lane*8 +: 8] <= pix_idx;
                        if (am_lane == 4'd15) begin     // 16 pixels: one output word
                            res <= am_acc;
                            res[127:120] <= pix_idx;
                            wr_v <= 1'b1;
                        end
                    end else begin
                        am_wcnt     <= am_wcnt + 8'd1;
                        am_best     <= pix_val;
                        am_best_idx <= pix_idx;
                    end
                end else begin
                    res  <= lane_y;
                    wr_v <= 1'b1;
                end
            end

            if (eng_start && !eng_busy && !is_ln && !is_up) begin
                if (!op_ok) begin
                    v_err <= 1'b1;
                end else if (eng_len > 16'd4096) begin
                    v_err <= 1'b1;                      // more than one page
                end else if (eng_len == 16'd0) begin
                    v_done <= 1'b1;
                end else begin
                    v_busy <= 1'b1;
                    if (eng_op == OP_LUT && eng_arg[8]) begin   // first tile: load the table
                        tl_act <= 1'b1; tl_rd <= 1'b1; tl_word <= 4'd0;
                    end
                    op       <= eng_op;
                    arg      <= eng_arg;
                    len      <= eng_len;
                    in_pg    <= eng_in_page;
                    in2_pg   <= eng_in2_page;
                    out_pg   <= eng_out_page;
                    rd_idx   <= 16'd0;
                    wr_idx   <= 16'd0;
                    am_wcnt  <= 8'd0;
                    am_lane  <= 4'd0;
                end
            end

            if (reading) rd_idx <= rd_idx + 16'd1;
            if (wr_v)    wr_idx <= wr_idx + 16'd1;

            // finished once every word is read and nothing is left in the pipeline
            if (v_busy && !tl_act && !reading && rv == {RD_LAT{1'b0}} && !p2_v && !p3_v && !wr_v && !(eng_start && !eng_busy)) begin
                v_busy <= 1'b0;
                v_done <= 1'b1;
            end

            // abort: drop the tile, nothing more is read or written
            if (abort) begin
                v_busy <= 1'b0; v_done <= 1'b0; v_err <= 1'b0;
                tl_act <= 1'b0; tl_rd <= 1'b0; tl_wr <= 1'b0; tlv <= {RD_LAT{1'b0}};
                rv <= {RD_LAT{1'b0}}; p2_v <= 1'b0; p3_v <= 1'b0; wr_v <= 1'b0;
            end
        end
    end

endmodule
