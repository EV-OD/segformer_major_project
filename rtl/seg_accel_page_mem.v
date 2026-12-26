// Page memory (ARCHITECTURE.md §5.2): the on-chip buffers as 16 separate pages, each
// its own bank in UltraRAM, so two engines can use two different pages in the same cycle.
// Phase 7.1: a page is 64 KB and 256 bits wide: 2048 wide words = two 128-bit lanes
// (xpm_memory_tdpram, 2 URAM288 each; 64 URAM in all). Byte address a of a page:
// wide word a[15:5], lane a[4]. 128-bit ("narrow") word addresses are a[15:4] everywhere,
// so a narrow port sees 4096 consecutive words and a wide port two of them at once.
//
// Port A (128 bits) is shared by dm_cmd's page writer (pw_*, LOAD data), its page reader
// (pr_*, STORE data, 1-cycle read) and the three AXI BRAM Controllers (CPU debug path),
// with priority writer > reader > CPU. Writer and reader always use different pages; the
// CPU should touch a page only while the accelerator is idle. The CPU windows are those
// of phase 3 and show the first 32 KB of each page:
//   s_act  0xA100_0000  256 KB  pages 0-7    page = addr[17:15]
//   s_out  0xA140_0000  128 KB  pages 8-11   page = 8  + addr[16:15]
//   s_wgt  0xA120_0000  128 KB  pages 12-15  page = 12 + addr[16:15]
//
// Port B of every page goes to router_b as flat vectors, lane l of page p at index 2p + l:
// pb_en, pb_we (whole lane), pb_din / pb_dout[(2p+l)*128 +: 128]; pb_addr[p*11 +: 11] is the
// wide word. Port B reads take 2 cycles (URAM output register).
//
// Block Memory Generator cannot target URAM, hence xpm_memory; simulation uses the
// behavioural model below (`SYNTHESIS not defined).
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

    // port A, dm_cmd: page writer (LOAD) and page reader (STORE)
    input  wire          pw_en,
    input  wire [3:0]    pw_page,
    input  wire [11:0]   pw_addr,
    input  wire [127:0]  pw_data,
    input  wire          pr_en,
    input  wire [3:0]    pr_page,
    input  wire [11:0]   pr_addr,
    output wire [127:0]  pr_data,

    // port B of every page, from router_b
    input  wire [31:0]   pb_en,
    input  wire [31:0]   pb_we,
    input  wire [175:0]  pb_addr,
    input  wire [4095:0] pb_din,
    output wire [4095:0] pb_dout
);

    // ---------------- port A: controller -> page ----------------
    wire [3:0]  act_pg = {1'b0,  s_act_addr[17:15]};
    wire [3:0]  out_pg = {2'b10, s_out_addr[16:15]};
    wire [3:0]  wgt_pg = {2'b11, s_wgt_addr[16:15]};

    wire [31:0]   pa_en;                                    // per lane
    wire [255:0]  pa_we;                                    // per page, 16 byte enables
    wire [175:0]  pa_addr;
    wire [2047:0] pa_din;
    wire [4095:0] pa_dout;

    genvar p, l;
    generate
        for (p = 0; p < 16; p = p + 1) begin : g_pa
            // the CPU's controller for this page
            wire         c_en   = (p < 8) ? s_act_en && act_pg == p : (p < 12) ? s_out_en && out_pg == p
                                                                                 : s_wgt_en && wgt_pg == p;
            wire [15:0]  c_we   = (p < 8) ? s_act_we : (p < 12) ? s_out_we : s_wgt_we;
            wire [11:0]  c_addr = {1'b0, (p < 8) ? s_act_addr[14:4] : (p < 12) ? s_out_addr[14:4] : s_wgt_addr[14:4]};
            wire [127:0] c_din  = (p < 8) ? s_act_din : (p < 12) ? s_out_din : s_wgt_din;
            wire         w_hit  = pw_en && pw_page == p;
            wire         r_hit  = pr_en && pr_page == p;
            wire [11:0]  a      = w_hit ? pw_addr : r_hit ? pr_addr : c_addr;
            assign pa_en[2*p]           = (w_hit || r_hit || c_en) && !a[0];
            assign pa_en[2*p + 1]       = (w_hit || r_hit || c_en) &&  a[0];
            assign pa_we[p*16 +: 16]    = w_hit ? 16'hFFFF : r_hit ? 16'h0000 : c_we;
            assign pa_addr[p*11 +: 11]  = a[11:1];
            assign pa_din[p*128 +: 128] = w_hit ? pw_data : c_din;
        end
    endgenerate

    // read data: the lane that was read in the previous cycle
    reg [4:0] act_pg_q, out_pg_q, wgt_pg_q, pr_pg_q;
    always @(posedge clk) begin
        if (pr_en)    pr_pg_q  <= {pr_page, pr_addr[0]};
        if (s_act_en) act_pg_q <= {act_pg, s_act_addr[4]};
        if (s_out_en) out_pg_q <= {out_pg, s_out_addr[4]};
        if (s_wgt_en) wgt_pg_q <= {wgt_pg, s_wgt_addr[4]};
    end
    assign s_act_dout = pa_dout[act_pg_q*128 +: 128];
    assign s_out_dout = pa_dout[out_pg_q*128 +: 128];
    assign s_wgt_dout = pa_dout[wgt_pg_q*128 +: 128];
    assign pr_data    = pa_dout[pr_pg_q*128 +: 128];

    // ---------------- the 16 pages x 2 lanes ----------------
`ifdef SYNTHESIS
    generate
        for (p = 0; p < 16; p = p + 1) begin : g_page
            for (l = 0; l < 2; l = l + 1) begin : g_ln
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
                    .READ_LATENCY_A(1),           .READ_LATENCY_B(2),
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
                    .ena(pa_en[2*p + l]), .wea(pa_we[p*16 +: 16]), .addra(pa_addr[p*11 +: 11]),
                    .dina(pa_din[p*128 +: 128]), .douta(pa_dout[(2*p + l)*128 +: 128]),
                    .enb(pb_en[2*p + l]), .web({16{pb_we[2*p + l]}}), .addrb(pb_addr[p*11 +: 11]),
                    .dinb(pb_din[(2*p + l)*128 +: 128]), .doutb(pb_dout[(2*p + l)*128 +: 128]),
                    .regcea(1'b1), .regceb(1'b1),
                    .injectsbiterra(1'b0), .injectdbiterra(1'b0), .injectsbiterrb(1'b0), .injectdbiterrb(1'b0),
                    .sbiterra(), .dbiterra(), .sbiterrb(), .dbiterrb());
            end
        end
    endgenerate
`else
    // behavioural model, one memory per page lane
    generate
        for (p = 0; p < 16; p = p + 1) begin : g_page
            for (l = 0; l < 2; l = l + 1) begin : g_ln
                reg [127:0] mem [0:2047];
                reg [127:0] douta_r, doutb_r, doutb_q;           // port B: 2-cycle read
                wire [10:0] aa = pa_addr[p*11 +: 11], ab = pb_addr[p*11 +: 11];
                integer b;
                always @(posedge clk) begin
                    if (pa_en[2*p + l]) begin
                        if (|pa_we[p*16 +: 16]) begin
                            for (b = 0; b < 16; b = b + 1)
                                if (pa_we[p*16 + b]) mem[aa][b*8 +: 8] <= pa_din[p*128 + b*8 +: 8];
                        end else
                            douta_r <= mem[aa];
                    end
                    if (pb_en[2*p + l]) begin
                        if (pb_we[2*p + l]) mem[ab] <= pb_din[(2*p + l)*128 +: 128];
                        else                doutb_r <= mem[ab];
                    end
                    doutb_q <= doutb_r;
                end
                assign pa_dout[(2*p + l)*128 +: 128] = douta_r;
                assign pb_dout[(2*p + l)*128 +: 128] = doutb_q;
            end
        end
    endgenerate
`endif

    wire _unused = &{1'b0, s_act_clk, s_act_rst, s_out_clk, s_out_rst, s_wgt_clk, s_wgt_rst,
                     s_act_addr[31:18], s_out_addr[31:17], s_wgt_addr[31:17]};

endmodule
