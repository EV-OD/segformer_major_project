// Data Router A (ARCHITECTURE.md §7.2): connects the Data Mover's buffer port
// (mover_port) to port A of the bank picked by sel_a, adding page_base_a.
// sel_a must stay stable for the whole transfer (the CU holds it per command).
// All buffer ports are BRAM interfaces so they show up as one wire in the BD.
`timescale 1ns / 1ps

module seg_accel_router_a (
    input  wire [1:0]   sel_a,
    input  wire [15:0]  page_base_a,

    // from the Data Mover (BRAM slave)
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 mover_port CLK" *)
    (* X_INTERFACE_MODE = "slave" *)
    (* X_INTERFACE_PARAMETER = "MASTER_TYPE OTHER, READ_LATENCY 2" *)
    input  wire         m_clk,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 mover_port RST" *)
    input  wire         m_rst,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 mover_port EN" *)
    input  wire         m_en,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 mover_port WE" *)
    input  wire         m_we,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 mover_port ADDR" *)
    input  wire [15:0]  m_addr,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 mover_port DIN" *)
    input  wire [127:0] m_din,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 mover_port DOUT" *)
    output reg  [127:0] m_dout,

    // to activation buffer port A
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 act_port CLK" *)
    (* X_INTERFACE_MODE = "master" *)
    (* X_INTERFACE_PARAMETER = "MASTER_TYPE OTHER, READ_LATENCY 2" *)
    output wire         act_clk,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 act_port RST" *)
    output wire         act_rst,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 act_port EN" *)
    output wire         act_en,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 act_port WE" *)
    output wire         act_we,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 act_port ADDR" *)
    output wire [15:0]  act_addr,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 act_port DIN" *)
    output wire [127:0] act_din,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 act_port DOUT" *)
    input  wire [127:0] act_dout,

    // to weight buffer port A
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 wgt_port CLK" *)
    (* X_INTERFACE_MODE = "master" *)
    (* X_INTERFACE_PARAMETER = "MASTER_TYPE OTHER, READ_LATENCY 2" *)
    output wire         wgt_clk,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 wgt_port RST" *)
    output wire         wgt_rst,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 wgt_port EN" *)
    output wire         wgt_en,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 wgt_port WE" *)
    output wire         wgt_we,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 wgt_port ADDR" *)
    output wire [15:0]  wgt_addr,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 wgt_port DIN" *)
    output wire [127:0] wgt_din,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 wgt_port DOUT" *)
    input  wire [127:0] wgt_dout,

    // to output buffer port A
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 out_port CLK" *)
    (* X_INTERFACE_MODE = "master" *)
    (* X_INTERFACE_PARAMETER = "MASTER_TYPE OTHER, READ_LATENCY 2" *)
    output wire         out_clk,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 out_port RST" *)
    output wire         out_rst,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 out_port EN" *)
    output wire         out_en,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 out_port WE" *)
    output wire         out_we,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 out_port ADDR" *)
    output wire [15:0]  out_addr,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 out_port DIN" *)
    output wire [127:0] out_din,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 out_port DOUT" *)
    input  wire [127:0] out_dout
);

    localparam [1:0] BANK_ACT = 2'd0, BANK_WGT = 2'd1, BANK_OUT = 2'd2;

    wire [15:0] addr = page_base_a + m_addr;

    assign act_clk = m_clk;  assign act_rst = m_rst;
    assign wgt_clk = m_clk;  assign wgt_rst = m_rst;
    assign out_clk = m_clk;  assign out_rst = m_rst;

    assign act_en = m_en && sel_a == BANK_ACT;  assign act_we = m_we && sel_a == BANK_ACT;
    assign wgt_en = m_en && sel_a == BANK_WGT;  assign wgt_we = m_we && sel_a == BANK_WGT;
    assign out_en = m_en && sel_a == BANK_OUT;  assign out_we = m_we && sel_a == BANK_OUT;

    assign act_addr = addr;  assign act_din = m_din;
    assign wgt_addr = addr;  assign wgt_din = m_din;
    assign out_addr = addr;  assign out_din = m_din;

    always @(*) begin
        case (sel_a)
            BANK_WGT: m_dout = wgt_dout;
            BANK_OUT: m_dout = out_dout;
            default:  m_dout = act_dout;
        endcase
    end

endmodule
