// Page memory (ARCHITECTURE.md §5.2): the on-chip buffers as 16 separate
// 32 KB pages, each its own bank in UltraRAM (xpm_memory_tdpram, 2 URAM288
// per page), so two engines can use two different pages in the same cycle.
//
// Port A of every page is reached over AXI: the three AXI BRAM Controllers keep
// their address windows and the page is picked from the byte address:
//   s_act  0xA100_0000  256 KB  pages 0-7    page = addr[17:15]
//   s_out  0xA140_0000  128 KB  pages 8-11   page = 8  + addr[16:15]
//   s_wgt  0xA120_0000  128 KB  pages 12-15  page = 12 + addr[16:15]
// word = addr[14:4]. 16 byte write enables, 1-cycle read latency.
//
// Port B of every page goes to router_b (the crossbar) as flat vectors:
// pb_en[p], pb_we[p] (whole word), pb_addr[p*11 +: 11], pb_din / pb_dout[p*128 +: 128].
//
// Block Memory Generator cannot target URAM, hence xpm_memory. Icarus cannot
// run the XPM library, so simulation uses a behavioural model with the same
// ports, latency and write mode (no_change: a write does not update dout).
`timescale 1ns / 1ps

module seg_accel_page_mem (
    (* X_INTERFACE_INFO = "xilinx.com:signal:clock:1.0 clk CLK" *)
    input  wire          clk,

    // AXI BRAM Controller ports (port A of the pages)
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 s_act CLK" *)
    (* X_INTERFACE_MODE = "slave" *)
    (* X_INTERFACE_PARAMETER = "MASTER_TYPE BRAM_CTRL, MEM_WIDTH 128, MEM_SIZE 262144, MEM_ECC NONE, READ_WRITE_MODE READ_WRITE, READ_LATENCY 1" *)
    input  wire          s_act_clk,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 s_act RST" *)
    input  wire          s_act_rst,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 s_act EN" *)
    input  wire          s_act_en,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 s_act WE" *)
    input  wire [15:0]   s_act_we,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 s_act ADDR" *)
    input  wire [31:0]   s_act_addr,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 s_act DIN" *)
    input  wire [127:0]  s_act_din,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 s_act DOUT" *)
    output wire [127:0]  s_act_dout,

    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 s_out CLK" *)
    (* X_INTERFACE_MODE = "slave" *)
    (* X_INTERFACE_PARAMETER = "MASTER_TYPE BRAM_CTRL, MEM_WIDTH 128, MEM_SIZE 131072, MEM_ECC NONE, READ_WRITE_MODE READ_WRITE, READ_LATENCY 1" *)
    input  wire          s_out_clk,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 s_out RST" *)
    input  wire          s_out_rst,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 s_out EN" *)
    input  wire          s_out_en,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 s_out WE" *)
    input  wire [15:0]   s_out_we,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 s_out ADDR" *)
    input  wire [31:0]   s_out_addr,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 s_out DIN" *)
    input  wire [127:0]  s_out_din,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 s_out DOUT" *)
    output wire [127:0]  s_out_dout,

    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 s_wgt CLK" *)
    (* X_INTERFACE_MODE = "slave" *)
    (* X_INTERFACE_PARAMETER = "MASTER_TYPE BRAM_CTRL, MEM_WIDTH 128, MEM_SIZE 131072, MEM_ECC NONE, READ_WRITE_MODE READ_WRITE, READ_LATENCY 1" *)
    input  wire          s_wgt_clk,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 s_wgt RST" *)
    input  wire          s_wgt_rst,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 s_wgt EN" *)
    input  wire          s_wgt_en,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 s_wgt WE" *)
    input  wire [15:0]   s_wgt_we,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 s_wgt ADDR" *)
    input  wire [31:0]   s_wgt_addr,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 s_wgt DIN" *)
    input  wire [127:0]  s_wgt_din,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 s_wgt DOUT" *)
    output wire [127:0]  s_wgt_dout,

    // port B of every page, from router_b
    input  wire [15:0]   pb_en,
    input  wire [15:0]   pb_we,
    input  wire [175:0]  pb_addr,
    input  wire [2047:0] pb_din,
    output wire [2047:0] pb_dout
);

    // ---------------- port A: controller -> page ----------------
    wire [3:0]  act_pg = {1'b0,  s_act_addr[17:15]};
    wire [3:0]  out_pg = {2'b10, s_out_addr[16:15]};
    wire [3:0]  wgt_pg = {2'b11, s_wgt_addr[16:15]};

    wire [15:0]   pa_en;
    wire [255:0]  pa_we;
    wire [175:0]  pa_addr;
    wire [2047:0] pa_din;
    wire [2047:0] pa_dout;

    genvar p;
    generate
        for (p = 0; p < 16; p = p + 1) begin : g_pa
            if (p < 8) begin : g_act
                assign pa_en[p]            = s_act_en && act_pg == p;
                assign pa_we[p*16 +: 16]   = s_act_we;
                assign pa_addr[p*11 +: 11] = s_act_addr[14:4];
                assign pa_din[p*128 +: 128] = s_act_din;
            end else if (p < 12) begin : g_out
                assign pa_en[p]            = s_out_en && out_pg == p;
                assign pa_we[p*16 +: 16]   = s_out_we;
                assign pa_addr[p*11 +: 11] = s_out_addr[14:4];
                assign pa_din[p*128 +: 128] = s_out_din;
            end else begin : g_wgt
                assign pa_en[p]            = s_wgt_en && wgt_pg == p;
                assign pa_we[p*16 +: 16]   = s_wgt_we;
                assign pa_addr[p*11 +: 11] = s_wgt_addr[14:4];
                assign pa_din[p*128 +: 128] = s_wgt_din;
            end
        end
    endgenerate

    // read data: the page that was read in the previous cycle
    reg [3:0] act_pg_q, out_pg_q, wgt_pg_q;
    always @(posedge clk) begin
        if (s_act_en) act_pg_q <= act_pg;
        if (s_out_en) out_pg_q <= out_pg;
        if (s_wgt_en) wgt_pg_q <= wgt_pg;
    end
    assign s_act_dout = pa_dout[act_pg_q*128 +: 128];
    assign s_out_dout = pa_dout[out_pg_q*128 +: 128];
    assign s_wgt_dout = pa_dout[wgt_pg_q*128 +: 128];

    // ---------------- the 16 pages ----------------
`ifdef SYNTHESIS
    generate
        for (p = 0; p < 16; p = p + 1) begin : g_page
            xpm_memory_tdpram #(
                .ADDR_WIDTH_A(11),            .ADDR_WIDTH_B(11),
                .AUTO_SLEEP_TIME(0),
                .BYTE_WRITE_WIDTH_A(8),       .BYTE_WRITE_WIDTH_B(8),
                .CASCADE_HEIGHT(0),
                .CLOCKING_MODE("common_clock"),
                .ECC_MODE("no_ecc"),
                .MEMORY_INIT_FILE("none"),    .MEMORY_INIT_PARAM("0"),
                .MEMORY_OPTIMIZATION("true"),
                .MEMORY_PRIMITIVE("ultra"),
                .MEMORY_SIZE(2048 * 128),
                .MESSAGE_CONTROL(0),
                .READ_DATA_WIDTH_A(128),      .READ_DATA_WIDTH_B(128),
                .READ_LATENCY_A(1),           .READ_LATENCY_B(1),
                .READ_RESET_VALUE_A("0"),     .READ_RESET_VALUE_B("0"),
                .RST_MODE_A("SYNC"),          .RST_MODE_B("SYNC"),
                .SIM_ASSERT_CHK(0),
                .USE_EMBEDDED_CONSTRAINT(0),
                .USE_MEM_INIT(0),
                .WAKEUP_TIME("disable_sleep"),
                .WRITE_DATA_WIDTH_A(128),     .WRITE_DATA_WIDTH_B(128),
                .WRITE_MODE_A("no_change"),   .WRITE_MODE_B("no_change")
            ) u_page (
                .clka(clk), .clkb(clk), .rsta(1'b0), .rstb(1'b0), .sleep(1'b0),
                .ena(pa_en[p]), .wea(pa_we[p*16 +: 16]), .addra(pa_addr[p*11 +: 11]),
                .dina(pa_din[p*128 +: 128]), .douta(pa_dout[p*128 +: 128]),
                .enb(pb_en[p]), .web({16{pb_we[p]}}), .addrb(pb_addr[p*11 +: 11]),
                .dinb(pb_din[p*128 +: 128]), .doutb(pb_dout[p*128 +: 128]),
                .regcea(1'b1), .regceb(1'b1),
                .injectsbiterra(1'b0), .injectdbiterra(1'b0), .injectsbiterrb(1'b0), .injectdbiterrb(1'b0),
                .sbiterra(), .dbiterra(), .sbiterrb(), .dbiterrb());
        end
    endgenerate
`else
    // behavioural model: one array, word index {page, word}; tb models of the
    // DataMover reach it as <inst>.mem[]
    reg [127:0] mem [0:32767];
    reg [127:0] douta_r [0:15];
    reg [127:0] doutb_r [0:15];
    integer q, b;
    always @(posedge clk) begin
        for (q = 0; q < 16; q = q + 1) begin
            if (pa_en[q]) begin
                if (|pa_we[q*16 +: 16]) begin
                    for (b = 0; b < 16; b = b + 1)
                        if (pa_we[q*16 + b]) mem[{q[3:0], pa_addr[q*11 +: 11]}][b*8 +: 8] <= pa_din[q*128 + b*8 +: 8];
                end else
                    douta_r[q] <= mem[{q[3:0], pa_addr[q*11 +: 11]}];
            end
            if (pb_en[q]) begin
                if (pb_we[q]) mem[{q[3:0], pb_addr[q*11 +: 11]}] <= pb_din[q*128 +: 128];
                else          doutb_r[q] <= mem[{q[3:0], pb_addr[q*11 +: 11]}];
            end
        end
    end
    generate
        for (p = 0; p < 16; p = p + 1) begin : g_sim_out
            assign pa_dout[p*128 +: 128] = douta_r[p];
            assign pb_dout[p*128 +: 128] = doutb_r[p];
        end
    endgenerate
`endif

    wire _unused = &{1'b0, s_act_clk, s_act_rst, s_out_clk, s_out_rst, s_wgt_clk, s_wgt_rst,
                     s_act_addr[31:18], s_out_addr[31:17], s_wgt_addr[31:17]};

endmodule
