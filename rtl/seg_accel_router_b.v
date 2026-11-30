// Data Router B (ARCHITECTURE.md §7.2): connects the engine's ports to port B
// of the banks. The input-read port goes to sel_b_in (act or out, for chaining),
// the output-write port to sel_b_out; the weight-read port is wired to the
// weight bank. If both engine ports pick the same bank, the write port wins.
// All buffer ports are BRAM interfaces so they show up as one wire in the BD.
// Engine side: word addresses. Buffer side: port B of the Block Memory Generators in
// BRAM Controller mode (32-bit byte address, 16 byte write enables, 1-cycle read latency).
`timescale 1ns / 1ps

module seg_accel_router_b (
    input  wire [1:0]   sel_b_in,
    input  wire [1:0]   sel_b_out,
    input  wire [15:0]  page_base_b_in,
    input  wire [15:0]  page_base_b_out,

    // engine input-read port (BRAM slave)
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 eng_in_port CLK" *)
    (* X_INTERFACE_MODE = "slave" *)
    (* X_INTERFACE_PARAMETER = "MASTER_TYPE OTHER, READ_LATENCY 1" *)
    input  wire         in_clk,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 eng_in_port RST" *)
    input  wire         in_rst,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 eng_in_port EN" *)
    input  wire         in_en,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 eng_in_port WE" *)
    input  wire         in_we,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 eng_in_port ADDR" *)
    input  wire [15:0]  in_addr,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 eng_in_port DIN" *)
    input  wire [127:0] in_din,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 eng_in_port DOUT" *)
    output reg  [127:0] in_dout,

    // engine weight-read port (BRAM slave)
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 eng_w_port CLK" *)
    (* X_INTERFACE_MODE = "slave" *)
    (* X_INTERFACE_PARAMETER = "MASTER_TYPE OTHER, READ_LATENCY 1" *)
    input  wire         w_clk,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 eng_w_port RST" *)
    input  wire         w_rst,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 eng_w_port EN" *)
    input  wire         w_en,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 eng_w_port WE" *)
    input  wire         w_we,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 eng_w_port ADDR" *)
    input  wire [15:0]  w_addr,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 eng_w_port DIN" *)
    input  wire [127:0] w_din,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 eng_w_port DOUT" *)
    output wire [127:0] w_dout,

    // engine output-write port (BRAM slave)
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 eng_out_port CLK" *)
    (* X_INTERFACE_MODE = "slave" *)
    (* X_INTERFACE_PARAMETER = "MASTER_TYPE OTHER, READ_LATENCY 1" *)
    input  wire         o_clk,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 eng_out_port RST" *)
    input  wire         o_rst,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 eng_out_port EN" *)
    input  wire         o_en,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 eng_out_port WE" *)
    input  wire         o_we,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 eng_out_port ADDR" *)
    input  wire [15:0]  o_addr,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 eng_out_port DIN" *)
    input  wire [127:0] o_din,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 eng_out_port DOUT" *)
    output wire [127:0] o_dout,

    // to activation buffer port B
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 act_port CLK" *)
    (* X_INTERFACE_MODE = "master" *)
    (* X_INTERFACE_PARAMETER = "MASTER_TYPE BRAM_CTRL, MEM_WIDTH 128, MEM_SIZE 131072, READ_LATENCY 1" *)
    output wire         act_clk,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 act_port RST" *)
    output wire         act_rst,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 act_port EN" *)
    output wire         act_en,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 act_port WE" *)
    output wire [15:0]  act_we,      // byte write enables
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 act_port ADDR" *)
    output wire [31:0]  act_addr,    // byte address
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 act_port DIN" *)
    output wire [127:0] act_din,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 act_port DOUT" *)
    input  wire [127:0] act_dout,

    // to weight buffer port B
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 wgt_port CLK" *)
    (* X_INTERFACE_MODE = "master" *)
    (* X_INTERFACE_PARAMETER = "MASTER_TYPE BRAM_CTRL, MEM_WIDTH 128, MEM_SIZE 131072, READ_LATENCY 1" *)
    output wire         wgt_clk,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 wgt_port RST" *)
    output wire         wgt_rst,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 wgt_port EN" *)
    output wire         wgt_en,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 wgt_port WE" *)
    output wire [15:0]  wgt_we,      // byte write enables
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 wgt_port ADDR" *)
    output wire [31:0]  wgt_addr,    // byte address
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 wgt_port DIN" *)
    output wire [127:0] wgt_din,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 wgt_port DOUT" *)
    input  wire [127:0] wgt_dout,

    // to output buffer port B
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 out_port CLK" *)
    (* X_INTERFACE_MODE = "master" *)
    (* X_INTERFACE_PARAMETER = "MASTER_TYPE BRAM_CTRL, MEM_WIDTH 128, MEM_SIZE 65536, READ_LATENCY 1" *)
    output wire         out_clk,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 out_port RST" *)
    output wire         out_rst,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 out_port EN" *)
    output wire         out_en,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 out_port WE" *)
    output wire [15:0]  out_we,      // byte write enables
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 out_port ADDR" *)
    output wire [31:0]  out_addr,    // byte address
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 out_port DIN" *)
    output wire [127:0] out_din,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 out_port DOUT" *)
    input  wire [127:0] out_dout
);

    localparam [1:0] BANK_ACT = 2'd0, BANK_WGT = 2'd1, BANK_OUT = 2'd2;

    wire [15:0] in_a  = page_base_b_in  + in_addr;     // word addresses
    wire [15:0] out_a = page_base_b_out + o_addr;

    wire act_wr = sel_b_out == BANK_ACT;
    wire out_wr = sel_b_out == BANK_OUT;

    // buffers are in BRAM Controller mode: byte address, one write enable per byte
    function [31:0] byte_addr(input [15:0] word);
        byte_addr = {12'd0, word, 4'd0};
    endfunction

    assign act_clk = in_clk;  assign act_rst = in_rst;
    assign wgt_clk = w_clk;   assign wgt_rst = w_rst;
    assign out_clk = o_clk;   assign out_rst = o_rst;

    assign act_en   = act_wr ? o_en : (in_en && sel_b_in == BANK_ACT);
    assign act_we   = {16{act_wr && o_we}};
    assign act_addr = byte_addr(act_wr ? out_a : in_a);
    assign act_din  = o_din;

    assign out_en   = out_wr ? o_en : (in_en && sel_b_in == BANK_OUT);
    assign out_we   = {16{out_wr && o_we}};
    assign out_addr = byte_addr(out_wr ? out_a : in_a);
    assign out_din  = o_din;

    assign wgt_en   = w_en;
    assign wgt_we   = 16'd0;
    assign wgt_addr = byte_addr(w_addr);
    assign wgt_din  = 128'd0;
    assign w_dout   = wgt_dout;
    assign o_dout   = 128'd0;

    always @(*) begin
        case (sel_b_in)
            BANK_OUT: in_dout = out_dout;
            default:  in_dout = act_dout;
        endcase
    end

endmodule
