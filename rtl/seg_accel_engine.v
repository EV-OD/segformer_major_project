// Compute Engine (ARCHITECTURE.md §7.3) -- Phase 1: element-wise vector unit.
// Streams eng_len 128-bit words from the input page to the output page and applies
// one op to each of the 16 signed INT8 lanes (1-cycle buffer read latency):
//   0xF0 TEST_COPY  y = x
//   0x10 RELU       y = max(x, 0)                         (MLP decoder)
//   0x11 GELU       y = gelu_lut(x), Q4.4 in and out       (Mix-FFN)
//   0x12 REQUANT    y = sat8(((x * M + round) >>> S) + zp) (between layers)
//                   eng_arg: [15:0] M (signed), [20:16] S, [31:24] zp (signed)
// Any other op raises eng_err.
// Later: systolic array and DWConv behind the same ports.
`timescale 1ns / 1ps

module seg_accel_engine (
    (* X_INTERFACE_INFO = "xilinx.com:signal:clock:1.0 clk CLK" *)
    (* X_INTERFACE_PARAMETER = "ASSOCIATED_RESET rst" *)
    input  wire         clk,
    (* X_INTERFACE_INFO = "xilinx.com:signal:reset:1.0 rst RST" *)
    (* X_INTERFACE_PARAMETER = "POLARITY ACTIVE_HIGH" *)
    input  wire         rst,

    input  wire         eng_start,
    input  wire [7:0]   eng_op,
    input  wire [31:0]  eng_arg,
    input  wire [3:0]   eng_in_page,
    input  wire [15:0]  eng_w_base,
    input  wire [3:0]   eng_out_page,
    input  wire [15:0]  eng_len,
    output reg          eng_busy,
    output reg          eng_done,
    output reg          eng_err,

    // through Data Router B (BRAM masters, addresses are page-relative)
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 in_port CLK" *)
    (* X_INTERFACE_MODE = "master" *)
    (* X_INTERFACE_PARAMETER = "MASTER_TYPE OTHER, READ_LATENCY 1" *)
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
    (* X_INTERFACE_PARAMETER = "MASTER_TYPE OTHER, READ_LATENCY 1" *)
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
    (* X_INTERFACE_PARAMETER = "MASTER_TYPE OTHER, READ_LATENCY 1" *)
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
                     OP_REQUANT   = 8'h12;

    wire op_ok = eng_op == OP_TEST_COPY || eng_op == OP_RELU ||
                 eng_op == OP_GELU      || eng_op == OP_REQUANT;

    reg  [15:0] len, rd_idx, wr_idx;
    reg  [7:0]  op;
    reg  [31:0] arg;
    reg         p1_v, p2_v;
    reg  [127:0] res;
    wire        reading = eng_busy && rd_idx != len;

    // REQUANT parameters
    wire signed [15:0] rq_m     = arg[15:0];
    wire        [4:0]  rq_s     = arg[20:16];
    wire signed [7:0]  rq_zp    = arg[31:24];
    wire signed [31:0] rq_round = (rq_s == 5'd0) ? 32'sd0 : (32'sd1 <<< (rq_s - 5'd1));

    function [7:0] sat8(input signed [31:0] v);
        sat8 = (v > 32'sd127) ? 8'h7F : (v < -32'sd128) ? 8'h80 : v[7:0];
    endfunction

    // one lane of the element-wise unit
    wire [127:0] gelu_y;
    wire [127:0] lane_y;
    genvar g;
    generate
        for (g = 0; g < 16; g = g + 1) begin : g_lane
            wire signed [7:0]  x   = in_dout[g*8 +: 8];
            wire signed [31:0] prd = x * rq_m;
            wire signed [31:0] rq  = ((prd + rq_round) >>> rq_s) + rq_zp;

            seg_accel_gelu_lut u_gelu (.x(in_dout[g*8 +: 8]), .y(gelu_y[g*8 +: 8]));

            assign lane_y[g*8 +: 8] = (op == OP_RELU)    ? (x[7] ? 8'h00 : x) :
                                      (op == OP_GELU)    ? gelu_y[g*8 +: 8] :
                                      (op == OP_REQUANT) ? sat8(rq) :
                                                           in_dout[g*8 +: 8];
        end
    endgenerate

    assign in_clk  = clk;  assign in_rst = rst;
    assign in_en   = reading;
    assign in_we   = 1'b0;
    assign in_addr = rd_idx;
    assign in_din  = 128'd0;
    assign w_clk   = clk;  assign w_rst  = rst;
    assign w_en    = 1'b0;
    assign w_we    = 1'b0;
    assign w_addr  = 16'd0;
    assign w_din   = 128'd0;
    assign o_clk   = clk;  assign o_rst  = rst;
    assign o_en    = p2_v;
    assign o_we    = p2_v;
    assign o_addr  = wr_idx;
    assign o_din   = res;

    // pipeline: read (rd_idx) -> p1: data from the buffer, compute -> p2: registered result, write
    always @(posedge clk) begin
        if (rst) begin
            eng_busy <= 1'b0; eng_done <= 1'b0; eng_err <= 1'b0;
            len <= 16'd0; rd_idx <= 16'd0; wr_idx <= 16'd0; p1_v <= 1'b0; p2_v <= 1'b0;
            op <= OP_TEST_COPY; arg <= 32'd0; res <= 128'd0;
        end else begin
            eng_done <= 1'b0;
            eng_err  <= 1'b0;
            p1_v     <= reading;     // read data is valid one cycle after the read
            p2_v     <= p1_v;
            if (p1_v) res <= lane_y;

            if (eng_start && !eng_busy) begin
                if (!op_ok) begin
                    eng_err <= 1'b1;
                end else if (eng_len == 16'd0) begin
                    eng_done <= 1'b1;
                end else begin
                    eng_busy <= 1'b1;
                    op       <= eng_op;
                    arg      <= eng_arg;
                    len      <= eng_len;
                    rd_idx   <= 16'd0;
                    wr_idx   <= 16'd0;
                end
            end

            if (reading) rd_idx <= rd_idx + 16'd1;
            if (p2_v) begin
                wr_idx <= wr_idx + 16'd1;
                if (wr_idx + 16'd1 == len) begin
                    eng_busy <= 1'b0;
                    eng_done <= 1'b1;
                end
            end
        end
    end

endmodule
