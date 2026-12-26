// Data Router B (ARCHITECTURE.md §5.3): crossbar between the engines' ports and
// port B of the 16 page banks in page_mem.
//
// Every engine has three BRAM ports: in (read), w (read, second input) and out
// (write). The address on each port is {page[3:0], word[11:0]} in 128-bit words, so
// the crossbar needs no select signals: page p's port B is driven by whichever engine
// port addresses page p in that cycle. Phase 7.1: engine 1's ports are 256 bits wide
// (a pair of words, word[0] ignored for reads; for writes e1o_we enables each half);
// engine 0's stay 128 bits and use the lane word[0].
// Read latency seen by an engine port: 5 cycles (request register, URAM read + output
// register, 4:1 and 4:1 page muxes with a register each; 4 cycles before phase 7.2).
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
    (* X_INTERFACE_PARAMETER = "MASTER_TYPE OTHER, READ_LATENCY 5" *)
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
    (* X_INTERFACE_PARAMETER = "MASTER_TYPE OTHER, READ_LATENCY 5" *)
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
    (* X_INTERFACE_PARAMETER = "MASTER_TYPE OTHER, READ_LATENCY 5" *)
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
    (* X_INTERFACE_PARAMETER = "MASTER_TYPE OTHER, READ_LATENCY 5" *)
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
    input  wire [255:0] e1i_din,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 e1_in_port DOUT" *)
    output wire [255:0] e1i_dout,

    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 e1_w_port CLK" *)
    (* X_INTERFACE_MODE = "slave" *)
    (* X_INTERFACE_PARAMETER = "MASTER_TYPE OTHER, READ_LATENCY 5" *)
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
    input  wire [255:0] e1w_din,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 e1_w_port DOUT" *)
    output wire [255:0] e1w_dout,

    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 e1_out_port CLK" *)
    (* X_INTERFACE_MODE = "slave" *)
    (* X_INTERFACE_PARAMETER = "MASTER_TYPE OTHER, READ_LATENCY 5" *)
    input  wire         e1o_clk,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 e1_out_port RST" *)
    input  wire         e1o_rst,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 e1_out_port EN" *)
    input  wire         e1o_en,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 e1_out_port WE" *)
    input  wire [1:0]   e1o_we,         // per 128-bit half
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 e1_out_port ADDR" *)
    input  wire [15:0]  e1o_addr,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 e1_out_port DIN" *)
    input  wire [255:0] e1o_din,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 e1_out_port DOUT" *)
    output wire [255:0] e1o_dout,

    // to page_mem port B
    output reg  [31:0]   pb_en,                 // registered (phase 4.4); lane l of page p = 2p + l
    output reg  [31:0]   pb_we,
    output reg  [175:0]  pb_addr,
    output reg  [4095:0] pb_din,
    input  wire [4095:0] pb_dout
);

    // ports in priority order: 0 e0 out, 1 e1 out, 2 e0 in, 3 e0 w, 4 e1 in, 5 e1 w
    wire [5:0]   en   = {e1w_en, e1i_en, e0w_en, e0i_en, e1o_en, e0o_en};
    wire [95:0]  addr = {e1w_addr, e1i_addr, e0w_addr, e0i_addr, e1o_addr, e0o_addr};
    // lanes each port touches / writes
    wire [11:0]  len  = {2'b11, 2'b11, {e0w_addr[0], ~e0w_addr[0]}, {e0i_addr[0], ~e0i_addr[0]},
                         e1o_we, {e0o_addr[0], ~e0o_addr[0]}};
    wire [11:0]  lwe  = {8'd0, e1o_we, {2{e0o_we}} & {e0o_addr[0], ~e0o_addr[0]}};

    integer p, k;
    reg     hit;
    reg [31:0]   c_en, c_we;
    reg [175:0]  c_addr;
    reg [15:0]   c_e1;                                // engine 1 writes this page
    always @(*) begin
        c_en = 32'd0; c_we = 32'd0; c_addr = 176'd0; c_e1 = 16'd0;
        for (p = 0; p < 16; p = p + 1) begin
            hit = 1'b0;
            for (k = 0; k < 6; k = k + 1)
                if (!hit && en[k] && addr[k*16 + 12 +: 4] == p) begin
                    hit = 1'b1;
                    c_en[p*2 +: 2]     = len[k*2 +: 2];
                    c_we[p*2 +: 2]     = lwe[k*2 +: 2];
                    c_addr[p*11 +: 11] = addr[k*16 + 1 +: 11];
                    c_e1[p]            = (k == 1);
                end
        end
    end
    always @(posedge clk) begin                      // request register
        pb_en <= c_en; pb_we <= c_we; pb_addr <= c_addr;
        for (p = 0; p < 16; p = p + 1)
            pb_din[p*256 +: 256] <= c_e1[p] ? e1o_din : {2{e0o_din}};
    end

    // read data: the page (and lane) each read port addressed, muxed in two stages
    reg [4:0]   e0i_q [1:4], e0w_q [1:4], e1i_q [1:4], e1w_q [1:4];      // {page, lane}
    reg [511:0]  e0i_m, e0w_m;                        // 4 candidates x 128
    reg [1023:0] e1i_m, e1w_m;                        // 4 candidates x 256
    reg [127:0] e0i_d, e0w_d;
    reg [255:0] e1i_d, e1w_d;
    integer g;
    always @(posedge clk) begin
        e0i_q[1] <= {e0i_addr[15:12], e0i_addr[0]}; e0w_q[1] <= {e0w_addr[15:12], e0w_addr[0]};
        e1i_q[1] <= {e1i_addr[15:12], 1'b0};        e1w_q[1] <= {e1w_addr[15:12], 1'b0};
        for (g = 2; g <= 4; g = g + 1) begin
            e0i_q[g] <= e0i_q[g - 1]; e0w_q[g] <= e0w_q[g - 1]; e1i_q[g] <= e1i_q[g - 1]; e1w_q[g] <= e1w_q[g - 1];
        end
        for (g = 0; g < 4; g = g + 1) begin           // pages 4g .. 4g + 3
            e0i_m[g*128 +: 128] <= pb_dout[{g[1:0], e0i_q[3][2:0]}*128 +: 128];
            e0w_m[g*128 +: 128] <= pb_dout[{g[1:0], e0w_q[3][2:0]}*128 +: 128];
            e1i_m[g*256 +: 256] <= pb_dout[{g[1:0], e1i_q[3][2:1]}*256 +: 256];
            e1w_m[g*256 +: 256] <= pb_dout[{g[1:0], e1w_q[3][2:1]}*256 +: 256];
        end
        e0i_d <= e0i_m[e0i_q[4][4:3]*128 +: 128];
        e0w_d <= e0w_m[e0w_q[4][4:3]*128 +: 128];
        e1i_d <= e1i_m[e1i_q[4][4:3]*256 +: 256];
        e1w_d <= e1w_m[e1w_q[4][4:3]*256 +: 256];
    end
    assign e0i_dout = e0i_d;
    assign e0w_dout = e0w_d;
    assign e1i_dout = e1i_d;
    assign e1w_dout = e1w_d;
    assign e0o_dout = 128'd0;
    assign e1o_dout = 256'd0;

`ifndef SYNTHESIS
    integer c, n;
    always @(posedge clk)
        for (c = 0; c < 16; c = c + 1) begin
            n = 0;
            for (k = 0; k < 6; k = k + 1) if (en[k] && addr[k*16 + 12 +: 4] == c) n = n + 1;
            if (n > 1) $display("ERROR router_b: %0d engine ports on page %0d at %0t", n, c, $time);
        end
`endif

    wire _unused = &{1'b0, e0i_clk, e0i_rst, e0i_we, e0i_din, e0w_clk, e0w_rst, e0w_we, e0w_din,
                     e0o_clk, e0o_rst, e1i_clk, e1i_rst, e1i_we, e1i_din, e1w_clk, e1w_rst, e1w_we, e1w_din,
                     e1o_clk, e1o_rst, e1i_addr[0], e1w_addr[0], e1o_addr[0]};

endmodule
