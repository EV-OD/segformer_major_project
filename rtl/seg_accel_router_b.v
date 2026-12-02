// Data Router B (ARCHITECTURE.md §5.3): crossbar between the engines' ports and
// port B of the 16 page banks in page_mem.
//
// Every engine has three BRAM ports: in (read), w (read, second input of ADD)
// and out (write). The address on each port is {0, page[3:0], word[10:0]}, so
// the crossbar needs no select signals: page p's port B is driven by whichever
// engine port addresses page p in that cycle. Read data comes back from the
// page that port read two cycles earlier (2-cycle latency: URAM output
// register, phase 3.5).
//
// Conflict-free by construction: the Page Table gives a page to one engine
// port at a time (READY -> IN_USE for a reader, EMPTY -> DIRTY / READY for a
// writer). If two ports still hit one page in the same cycle, the fixed
// priority e0 out > e1 out > e0 in > e0 w > e1 in > e1 w decides and the
// simulation prints an error.
`timescale 1ns / 1ps

module seg_accel_router_b (
    (* X_INTERFACE_INFO = "xilinx.com:signal:clock:1.0 clk CLK" *)
    input  wire          clk,

    // engine 0: input-read, second-input (w) read, output-write

    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 e0_in_port CLK" *)
    (* X_INTERFACE_MODE = "slave" *)
    (* X_INTERFACE_PARAMETER = "MASTER_TYPE OTHER, READ_LATENCY 2" *)
    input  wire         e0i_clk,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 e0_in_port RST" *)
    input  wire         e0i_rst,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 e0_in_port EN" *)
    input  wire         e0i_en,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 e0_in_port WE" *)
    input  wire         e0i_we,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 e0_in_port ADDR" *)
    input  wire [15:0]  e0i_addr,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 e0_in_port DIN" *)
    input  wire [127:0] e0i_din,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 e0_in_port DOUT" *)
    output wire [127:0] e0i_dout,

    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 e0_w_port CLK" *)
    (* X_INTERFACE_MODE = "slave" *)
    (* X_INTERFACE_PARAMETER = "MASTER_TYPE OTHER, READ_LATENCY 2" *)
    input  wire         e0w_clk,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 e0_w_port RST" *)
    input  wire         e0w_rst,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 e0_w_port EN" *)
    input  wire         e0w_en,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 e0_w_port WE" *)
    input  wire         e0w_we,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 e0_w_port ADDR" *)
    input  wire [15:0]  e0w_addr,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 e0_w_port DIN" *)
    input  wire [127:0] e0w_din,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 e0_w_port DOUT" *)
    output wire [127:0] e0w_dout,

    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 e0_out_port CLK" *)
    (* X_INTERFACE_MODE = "slave" *)
    (* X_INTERFACE_PARAMETER = "MASTER_TYPE OTHER, READ_LATENCY 2" *)
    input  wire         e0o_clk,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 e0_out_port RST" *)
    input  wire         e0o_rst,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 e0_out_port EN" *)
    input  wire         e0o_en,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 e0_out_port WE" *)
    input  wire         e0o_we,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 e0_out_port ADDR" *)
    input  wire [15:0]  e0o_addr,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 e0_out_port DIN" *)
    input  wire [127:0] e0o_din,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 e0_out_port DOUT" *)
    output wire [127:0] e0o_dout,

    // engine 1: input-read, second-input (w) read, output-write

    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 e1_in_port CLK" *)
    (* X_INTERFACE_MODE = "slave" *)
    (* X_INTERFACE_PARAMETER = "MASTER_TYPE OTHER, READ_LATENCY 2" *)
    input  wire         e1i_clk,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 e1_in_port RST" *)
    input  wire         e1i_rst,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 e1_in_port EN" *)
    input  wire         e1i_en,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 e1_in_port WE" *)
    input  wire         e1i_we,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 e1_in_port ADDR" *)
    input  wire [15:0]  e1i_addr,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 e1_in_port DIN" *)
    input  wire [127:0] e1i_din,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 e1_in_port DOUT" *)
    output wire [127:0] e1i_dout,

    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 e1_w_port CLK" *)
    (* X_INTERFACE_MODE = "slave" *)
    (* X_INTERFACE_PARAMETER = "MASTER_TYPE OTHER, READ_LATENCY 2" *)
    input  wire         e1w_clk,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 e1_w_port RST" *)
    input  wire         e1w_rst,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 e1_w_port EN" *)
    input  wire         e1w_en,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 e1_w_port WE" *)
    input  wire         e1w_we,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 e1_w_port ADDR" *)
    input  wire [15:0]  e1w_addr,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 e1_w_port DIN" *)
    input  wire [127:0] e1w_din,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 e1_w_port DOUT" *)
    output wire [127:0] e1w_dout,

    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 e1_out_port CLK" *)
    (* X_INTERFACE_MODE = "slave" *)
    (* X_INTERFACE_PARAMETER = "MASTER_TYPE OTHER, READ_LATENCY 2" *)
    input  wire         e1o_clk,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 e1_out_port RST" *)
    input  wire         e1o_rst,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 e1_out_port EN" *)
    input  wire         e1o_en,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 e1_out_port WE" *)
    input  wire         e1o_we,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 e1_out_port ADDR" *)
    input  wire [15:0]  e1o_addr,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 e1_out_port DIN" *)
    input  wire [127:0] e1o_din,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 e1_out_port DOUT" *)
    output wire [127:0] e1o_dout,

    // to page_mem port B
    output reg  [15:0]   pb_en,
    output reg  [15:0]   pb_we,
    output reg  [175:0]  pb_addr,
    output reg  [2047:0] pb_din,
    input  wire [2047:0] pb_dout
);

    // ports in priority order: 0 e0 out, 1 e1 out, 2 e0 in, 3 e0 w, 4 e1 in, 5 e1 w
    wire [5:0]   en   = {e1w_en, e1i_en, e0w_en, e0i_en, e1o_en, e0o_en};
    wire [5:0]   we   = {1'b0,   1'b0,   1'b0,   1'b0,   e1o_we, e0o_we};
    wire [95:0]  addr = {e1w_addr, e1i_addr, e0w_addr, e0i_addr, e1o_addr, e0o_addr};
    wire [255:0] din  = {e1o_din, e0o_din};

    integer p, k;
    reg     hit;
    always @(*) begin
        pb_en = 16'd0; pb_we = 16'd0; pb_addr = 176'd0; pb_din = 2048'd0;
        for (p = 0; p < 16; p = p + 1) begin
            hit = 1'b0;
            for (k = 0; k < 6; k = k + 1)
                if (!hit && en[k] && addr[k*16 + 11 +: 4] == p) begin
                    hit = 1'b1;
                    pb_en[p]              = 1'b1;
                    pb_we[p]              = we[k];
                    pb_addr[p*11 +: 11]   = addr[k*16 +: 11];
                    pb_din[p*128 +: 128]  = (k == 1) ? din[128 +: 128] : din[0 +: 128];
                end
        end
    end

    // read data: page read by each read port in the previous cycle
    reg [3:0] e0i_p1, e0w_p1, e1i_p1, e1w_p1;        // page read last cycle
    reg [3:0] e0i_pg, e0w_pg, e1i_pg, e1w_pg;        // page whose data is on pb_dout now
    always @(posedge clk) begin
        if (e0i_en) e0i_p1 <= e0i_addr[14:11];
        if (e0w_en) e0w_p1 <= e0w_addr[14:11];
        if (e1i_en) e1i_p1 <= e1i_addr[14:11];
        if (e1w_en) e1w_p1 <= e1w_addr[14:11];
        e0i_pg <= e0i_p1; e0w_pg <= e0w_p1; e1i_pg <= e1i_p1; e1w_pg <= e1w_p1;
    end
    assign e0i_dout = pb_dout[e0i_pg*128 +: 128];
    assign e0w_dout = pb_dout[e0w_pg*128 +: 128];
    assign e1i_dout = pb_dout[e1i_pg*128 +: 128];
    assign e1w_dout = pb_dout[e1w_pg*128 +: 128];
    assign e0o_dout = 128'd0;
    assign e1o_dout = 128'd0;

`ifndef SYNTHESIS
    integer c, n;
    always @(posedge clk)
        for (c = 0; c < 16; c = c + 1) begin
            n = 0;
            for (k = 0; k < 6; k = k + 1) if (en[k] && addr[k*16 + 11 +: 4] == c) n = n + 1;
            if (n > 1) $display("ERROR router_b: %0d engine ports on page %0d at %0t", n, c, $time);
        end
`endif

    wire _unused = &{1'b0, e0i_clk, e0i_rst, e0i_we, e0i_din, e0w_clk, e0w_rst, e0w_we, e0w_din,
                     e0o_clk, e0o_rst, e1i_clk, e1i_rst, e1i_we, e1i_din, e1w_clk, e1w_rst, e1w_we, e1w_din,
                     e1o_clk, e1o_rst, e0i_addr[15], e0w_addr[15], e0o_addr[15], e1i_addr[15], e1w_addr[15], e1o_addr[15]};

endmodule
