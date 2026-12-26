// Engine 1 (phase 4): vector unit + matmul unit + depthwise-conv unit behind one
// engine interface.
//
// Same ports as seg_accel_engine, so it sits in lane 1 of the block design
// (cell engine_1) with the same crossbar ports. eng_op 0x20 (MATMUL) starts the
// matmul unit (seg_accel_mm.v), 0x15 (DWCONV, phase 4.3) the depthwise 3 x 3
// unit (seg_accel_dw.v), every other op the vector unit
// (seg_accel_engine.v: COPY, RELU, GELU, REQUANT, ADD, ARGMAX). Only one of
// them runs at a time; the busy one drives the in / w / out ports.
// Phase 7.1: the ports are 256 bits wide. The matmul unit uses whole words; the vector
// and depthwise units still work on 128-bit words: address bit 0 selects the half.
//
// MATMUL: eng_len = tokens in the tile (1..256), eng_arg = {zp, S, NB, KB},
// in page = activations, in2 page (w port) = weight chunk, out page = result.
// CONV is a MATMUL with eng_arg2[31] = 1 (kernel, stride, padding: seg_accel_mm.v).
// ATTN (0x21, phase 5.3): attention in the matmul unit (seg_accel_mm.v), all heads of a
// tile (phase 7.1): eng_len = query tokens, eng_arg = {heads [19:16], load parameters [8],
// MB = keys / 16 [7:0]}, in page = Q, in2 page = K | V (+ 2: parameters), out page = ctx.
`timescale 1ns / 1ps

module seg_accel_engine_mm (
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
    input  wire [31:0]  eng_arg2,       // CONV geometry (phase 7.1)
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
    output wire [255:0] in_din,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 in_port DOUT" *)
    input  wire [255:0] in_dout,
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
    output wire [255:0] w_din,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 w_port DOUT" *)
    input  wire [255:0] w_dout,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 out_port CLK" *)
    (* X_INTERFACE_MODE = "master" *)
    (* X_INTERFACE_PARAMETER = "MASTER_TYPE OTHER, READ_LATENCY 5" *)
    output wire         o_clk,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 out_port RST" *)
    output wire         o_rst,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 out_port EN" *)
    output wire         o_en,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 out_port WE" *)
    output wire [1:0]   o_we,           // per 128-bit half
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 out_port ADDR" *)
    output wire [15:0]  o_addr,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 out_port DIN" *)
    output wire [255:0] o_din,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 out_port DOUT" *)
    input  wire [255:0] o_dout
);

    localparam [7:0] OP_MATMUL = 8'h20, OP_ATTN = 8'h21, OP_DWCONV = 8'h15;
    wire is_mm = (eng_op == OP_MATMUL) || (eng_op == OP_ATTN);     // ATTN runs in the matmul unit
    wire is_dw = (eng_op == OP_DWCONV);

    // 128-bit view of the read ports for the narrow units: the half that was asked for
    localparam integer RD_LAT = 5;
    reg [RD_LAT:1] in_hq, w_hq;
    always @(posedge clk) begin
        in_hq <= {in_hq[RD_LAT-1:1], in_addr[0]};
        w_hq  <= {w_hq[RD_LAT-1:1],  w_addr[0]};
    end
    wire [127:0] in_n = in_hq[RD_LAT] ? in_dout[255:128] : in_dout[127:0];
    wire [127:0] w_n  = w_hq[RD_LAT]  ? w_dout[255:128]  : w_dout[127:0];

    // vector unit
    wire         v_busy, v_done, v_err;
    wire         v_in_en, v_w_en, v_o_en, v_o_we;
    wire [15:0]  v_in_addr, v_w_addr, v_o_addr;
    wire [127:0] v_o_din;
    seg_accel_engine #(.HAS_PARAM_OPS(0)) u_vec (
        .clk(clk), .rst(rst), .abort(abort),
        .eng_start(eng_start && !is_mm && !is_dw), .eng_op(eng_op), .eng_arg(eng_arg), .eng_arg2(32'd0),
        .eng_in_page(eng_in_page), .eng_in2_page(eng_in2_page), .eng_out_page(eng_out_page), .eng_len(eng_len),
        .eng_busy(v_busy), .eng_done(v_done), .eng_err(v_err),
        .in_clk(), .in_rst(), .in_en(v_in_en), .in_we(), .in_addr(v_in_addr), .in_din(), .in_dout(in_n),
        .w_clk(), .w_rst(), .w_en(v_w_en), .w_we(), .w_addr(v_w_addr), .w_din(), .w_dout(w_n),
        .o_clk(), .o_rst(), .o_en(v_o_en), .o_we(v_o_we), .o_addr(v_o_addr), .o_din(v_o_din), .o_dout(128'd0));

    // matmul unit
    wire         m_busy, m_done, m_err;
    wire         m_in_en, m_w_en, m_o_en;
    wire [15:0]  m_in_addr, m_w_addr, m_o_addr;
    wire [255:0] m_o_din;
    seg_accel_mm u_mm (
        .clk(clk), .rst(rst), .abort(abort),
        .start(eng_start && is_mm && !eng_busy), .attn(eng_op == OP_ATTN), .arg(eng_arg), .arg2(eng_arg2),
        .in_page(eng_in_page), .w_page(eng_in2_page), .out_page(eng_out_page), .len(eng_len),
        .busy(m_busy), .done(m_done), .err(m_err),
        .in_en(m_in_en), .in_addr(m_in_addr), .in_dout(in_dout),
        .w_en(m_w_en), .w_addr(m_w_addr), .w_dout(w_dout),
        .o_en(m_o_en), .o_addr(m_o_addr), .o_din(m_o_din));

    // depthwise 3 x 3 unit
    wire         d_busy, d_done, d_err;
    wire         d_in_en, d_w_en, d_o_en;
    wire [15:0]  d_in_addr, d_w_addr, d_o_addr;
    wire [127:0] d_o_din;
    seg_accel_dw u_dw (
        .clk(clk), .rst(rst), .abort(abort),
        .start(eng_start && is_dw && !eng_busy), .arg(eng_arg),
        .in_page(eng_in_page), .w_page(eng_in2_page), .out_page(eng_out_page), .len(eng_len),
        .busy(d_busy), .done(d_done), .err(d_err),
        .in_en(d_in_en), .in_addr(d_in_addr), .in_dout(in_n),
        .w_en(d_w_en), .w_addr(d_w_addr), .w_dout(w_n),
        .o_en(d_o_en), .o_addr(d_o_addr), .o_din(d_o_din));

    assign eng_busy = v_busy | m_busy | d_busy;
    assign eng_done = v_done | m_done | d_done;
    assign eng_err  = v_err  | m_err  | d_err;

    // the unit that is working drives the ports (the other one is idle: enables low)
    assign in_clk  = clk;  assign in_rst = rst;
    assign in_en   = v_in_en | m_in_en | d_in_en;
    assign in_we   = 1'b0;
    assign in_addr = m_in_en ? m_in_addr : d_in_en ? d_in_addr : v_in_addr;
    assign in_din  = 256'd0;
    assign w_clk   = clk;  assign w_rst  = rst;
    assign w_en    = v_w_en | m_w_en | d_w_en;
    assign w_we    = 1'b0;
    assign w_addr  = m_w_en ? m_w_addr : d_w_en ? d_w_addr : v_w_addr;
    assign w_din   = 256'd0;
    assign o_clk   = clk;  assign o_rst  = rst;
    assign o_en    = v_o_en | m_o_en | d_o_en;
    assign o_we    = m_o_en ? 2'b11 : (v_o_we | d_o_en) ? {o_addr[0], ~o_addr[0]} : 2'b00;
    assign o_addr  = m_o_en ? m_o_addr : d_o_en ? d_o_addr : v_o_addr;
    assign o_din   = m_o_en ? m_o_din  : {2{d_o_en ? d_o_din : v_o_din}};

    wire _unused = &{1'b0, o_dout};

endmodule
