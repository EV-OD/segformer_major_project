// seg_accel_shell: top level of the SegFormer accelerator outer shell,
// Simulation only: hand-wired equivalent of the BD hierarchy 'seg_accel' (scripts/build_bd.tcl),
// used as the simulation top. Same leaf modules, same connections.
//   s_axi_ctrl : AXI4-Lite slave, 32-bit  (PS HPM0 -> SmartConnect)
//   m_axi_rd   : AXI4 read master, 128-bit (SmartConnect S00 -> HP0)
//   m_axi_wr   : AXI4 write master, 128-bit (SmartConnect S01 -> HP0)
//   irq        : level-high, -> ilconcat In2 -> pl_ps_irq0[2] (GIC ID 123)
`timescale 1ns / 1ps

module seg_accel_shell #(
    parameter integer AXI_ADDR_W    = 40,
    parameter         ROM_INIT_FILE = "desc_rom.mem"
) (
    (* X_INTERFACE_INFO = "xilinx.com:signal:clock:1.0 aclk CLK" *)
    (* X_INTERFACE_PARAMETER = "ASSOCIATED_BUSIF s_axi_ctrl:m_axi_rd:m_axi_wr, ASSOCIATED_RESET aresetn" *)
    input  wire                  aclk,
    (* X_INTERFACE_INFO = "xilinx.com:signal:reset:1.0 aresetn RST" *)
    (* X_INTERFACE_PARAMETER = "POLARITY ACTIVE_LOW" *)
    input  wire                  aresetn,

    (* X_INTERFACE_INFO = "xilinx.com:signal:interrupt:1.0 irq INTERRUPT" *)
    (* X_INTERFACE_PARAMETER = "SENSITIVITY LEVEL_HIGH" *)
    output wire                  irq,

    // AXI4-Lite control slave
    input  wire [5:0]            s_axi_ctrl_awaddr,
    input  wire [2:0]            s_axi_ctrl_awprot,
    input  wire                  s_axi_ctrl_awvalid,
    output wire                  s_axi_ctrl_awready,
    input  wire [31:0]           s_axi_ctrl_wdata,
    input  wire [3:0]            s_axi_ctrl_wstrb,
    input  wire                  s_axi_ctrl_wvalid,
    output wire                  s_axi_ctrl_wready,
    output wire [1:0]            s_axi_ctrl_bresp,
    output wire                  s_axi_ctrl_bvalid,
    input  wire                  s_axi_ctrl_bready,
    input  wire [5:0]            s_axi_ctrl_araddr,
    input  wire [2:0]            s_axi_ctrl_arprot,
    input  wire                  s_axi_ctrl_arvalid,
    output wire                  s_axi_ctrl_arready,
    output wire [31:0]           s_axi_ctrl_rdata,
    output wire [1:0]            s_axi_ctrl_rresp,
    output wire                  s_axi_ctrl_rvalid,
    input  wire                  s_axi_ctrl_rready,

    // AXI4 read master
    output wire [AXI_ADDR_W-1:0] m_axi_rd_araddr,
    output wire [7:0]            m_axi_rd_arlen,
    output wire [2:0]            m_axi_rd_arsize,
    output wire [1:0]            m_axi_rd_arburst,
    output wire [3:0]            m_axi_rd_arcache,
    output wire [2:0]            m_axi_rd_arprot,
    output wire                  m_axi_rd_arvalid,
    input  wire                  m_axi_rd_arready,
    input  wire [127:0]          m_axi_rd_rdata,
    input  wire [1:0]            m_axi_rd_rresp,
    input  wire                  m_axi_rd_rlast,
    input  wire                  m_axi_rd_rvalid,
    output wire                  m_axi_rd_rready,

    // AXI4 write master
    output wire [AXI_ADDR_W-1:0] m_axi_wr_awaddr,
    output wire [7:0]            m_axi_wr_awlen,
    output wire [2:0]            m_axi_wr_awsize,
    output wire [1:0]            m_axi_wr_awburst,
    output wire [3:0]            m_axi_wr_awcache,
    output wire [2:0]            m_axi_wr_awprot,
    output wire                  m_axi_wr_awvalid,
    input  wire                  m_axi_wr_awready,
    output wire [127:0]          m_axi_wr_wdata,
    output wire [15:0]           m_axi_wr_wstrb,
    output wire                  m_axi_wr_wlast,
    output wire                  m_axi_wr_wvalid,
    input  wire                  m_axi_wr_wready,
    input  wire [1:0]            m_axi_wr_bresp,
    input  wire                  m_axi_wr_bvalid,
    output wire                  m_axi_wr_bready
);

    // core reset (aresetn or CTRL.soft_reset) comes from the register file
    wire rst;

    // ---------------- register file <-> CU ----------------
    wire        start_pulse;
    wire [63:0] frame_addr, out_addr, weight_base;
    wire [3:0]  prog_sel;
    wire [15:0] stop_at;
    wire        st_busy, st_done, st_error, st_stopped, done_pulse;
    wire [15:0] cur_layer;
    wire [31:0] cycles, err_info;

    seg_accel_regfile u_regfile (
        .aclk(aclk), .aresetn(aresetn),
        .s_axi_awaddr(s_axi_ctrl_awaddr), .s_axi_awprot(s_axi_ctrl_awprot),
        .s_axi_awvalid(s_axi_ctrl_awvalid), .s_axi_awready(s_axi_ctrl_awready),
        .s_axi_wdata(s_axi_ctrl_wdata), .s_axi_wstrb(s_axi_ctrl_wstrb),
        .s_axi_wvalid(s_axi_ctrl_wvalid), .s_axi_wready(s_axi_ctrl_wready),
        .s_axi_bresp(s_axi_ctrl_bresp), .s_axi_bvalid(s_axi_ctrl_bvalid), .s_axi_bready(s_axi_ctrl_bready),
        .s_axi_araddr(s_axi_ctrl_araddr), .s_axi_arprot(s_axi_ctrl_arprot),
        .s_axi_arvalid(s_axi_ctrl_arvalid), .s_axi_arready(s_axi_ctrl_arready),
        .s_axi_rdata(s_axi_ctrl_rdata), .s_axi_rresp(s_axi_ctrl_rresp),
        .s_axi_rvalid(s_axi_ctrl_rvalid), .s_axi_rready(s_axi_ctrl_rready),
        .irq(irq),
        .core_rst(rst), .start_pulse(start_pulse),
        .frame_addr(frame_addr), .out_addr(out_addr), .weight_base(weight_base),
        .prog_sel(prog_sel), .stop_at(stop_at),
        .st_busy(st_busy), .st_done(st_done), .st_error(st_error), .st_stopped(st_stopped),
        .done_pulse(done_pulse), .cur_layer(cur_layer), .cycles(cycles), .err_info(err_info));

    // ---------------- Control Unit ----------------
    wire         dm_valid, dm_ready, dm_done, dm_err;
    wire [1:0]   dm_op;
    wire [39:0]  dm_ddr_addr;
    wire [3:0]   dm_page, dm_src_page, dm_done_page;
    wire [15:0]  dm_buf_addr, dm_rows, dm_row_len, dm_buf_stride;
    wire [31:0]  dm_ddr_stride;

    wire [1:0]   sel_a, sel_b_in, sel_b_out;
    wire [15:0]  page_base_a, page_base_b_in, page_base_b_out;

    wire         eng_start, eng_busy, eng_done, eng_err;
    wire [7:0]   eng_op;
    wire [31:0]  eng_arg;
    wire [3:0]   eng_in_page, eng_out_page;
    wire [15:0]  eng_w_base, eng_len;

    seg_accel_cu #(.ROM_INIT_FILE(ROM_INIT_FILE)) u_cu (
        .clk(aclk), .rst(rst),
        .start(start_pulse), .prog_sel(prog_sel), .stop_at(stop_at),
        .frame_addr(frame_addr), .out_addr(out_addr), .weight_base(weight_base),
        .busy(st_busy), .done(st_done), .error(st_error), .stopped(st_stopped),
        .done_pulse(done_pulse), .cur_layer(cur_layer), .cycles(cycles), .err_info(err_info),
        .dm_valid(dm_valid), .dm_ready(dm_ready), .dm_op(dm_op), .dm_ddr_addr(dm_ddr_addr),
        .dm_page(dm_page), .dm_buf_addr(dm_buf_addr), .dm_src_page(dm_src_page),
        .dm_rows(dm_rows), .dm_row_len(dm_row_len), .dm_ddr_stride(dm_ddr_stride),
        .dm_buf_stride(dm_buf_stride), .dm_done(dm_done), .dm_done_page(dm_done_page), .dm_err(dm_err),
        .sel_a(sel_a), .page_base_a(page_base_a), .sel_b_in(sel_b_in), .sel_b_out(sel_b_out),
        .page_base_b_in(page_base_b_in), .page_base_b_out(page_base_b_out),
        .eng_start(eng_start), .eng_op(eng_op), .eng_arg(eng_arg), .eng_in_page(eng_in_page),
        .eng_w_base(eng_w_base), .eng_out_page(eng_out_page), .eng_len(eng_len),
        .eng_busy(eng_busy), .eng_done(eng_done), .eng_err(eng_err));

    // ---------------- Data Mover ----------------
    wire         dmb_clk, dmb_rst, dmb_en, dmb_we;
    wire [15:0]  dmb_addr;
    wire [127:0] dmb_din, dmb_dout;

    seg_accel_data_mover #(.AXI_ADDR_W(AXI_ADDR_W)) u_dm (
        .clk(aclk), .rst(rst),
        .dm_valid(dm_valid), .dm_ready(dm_ready), .dm_op(dm_op), .dm_ddr_addr(dm_ddr_addr),
        .dm_page(dm_page), .dm_buf_addr(dm_buf_addr), .dm_src_page(dm_src_page),
        .dm_rows(dm_rows), .dm_row_len(dm_row_len), .dm_ddr_stride(dm_ddr_stride),
        .dm_buf_stride(dm_buf_stride), .dm_done(dm_done), .dm_done_page(dm_done_page), .dm_err(dm_err),
        .buf_clk(dmb_clk), .buf_rst(dmb_rst), .buf_en(dmb_en), .buf_we(dmb_we), .buf_addr(dmb_addr),
        .buf_din(dmb_din), .buf_dout(dmb_dout),
        .m_axi_rd_araddr(m_axi_rd_araddr), .m_axi_rd_arlen(m_axi_rd_arlen), .m_axi_rd_arsize(m_axi_rd_arsize),
        .m_axi_rd_arburst(m_axi_rd_arburst), .m_axi_rd_arcache(m_axi_rd_arcache), .m_axi_rd_arprot(m_axi_rd_arprot),
        .m_axi_rd_arvalid(m_axi_rd_arvalid), .m_axi_rd_arready(m_axi_rd_arready),
        .m_axi_rd_rdata(m_axi_rd_rdata), .m_axi_rd_rresp(m_axi_rd_rresp), .m_axi_rd_rlast(m_axi_rd_rlast),
        .m_axi_rd_rvalid(m_axi_rd_rvalid), .m_axi_rd_rready(m_axi_rd_rready),
        .m_axi_wr_awaddr(m_axi_wr_awaddr), .m_axi_wr_awlen(m_axi_wr_awlen), .m_axi_wr_awsize(m_axi_wr_awsize),
        .m_axi_wr_awburst(m_axi_wr_awburst), .m_axi_wr_awcache(m_axi_wr_awcache), .m_axi_wr_awprot(m_axi_wr_awprot),
        .m_axi_wr_awvalid(m_axi_wr_awvalid), .m_axi_wr_awready(m_axi_wr_awready),
        .m_axi_wr_wdata(m_axi_wr_wdata), .m_axi_wr_wstrb(m_axi_wr_wstrb), .m_axi_wr_wlast(m_axi_wr_wlast),
        .m_axi_wr_wvalid(m_axi_wr_wvalid), .m_axi_wr_wready(m_axi_wr_wready),
        .m_axi_wr_bresp(m_axi_wr_bresp), .m_axi_wr_bvalid(m_axi_wr_bvalid), .m_axi_wr_bready(m_axi_wr_bready));

    // ---------------- routers + buffers ----------------
    // BRAM-port bundles: {clk, rst, en, we, addr[15:0], din[127:0], dout[127:0]}
    // ra_* = Router A -> bank port A, rb_* = Router B -> bank port B
    wire         ra_act_clk, ra_act_rst, ra_act_en, ra_act_we, ra_wgt_clk, ra_wgt_rst, ra_wgt_en, ra_wgt_we, ra_out_clk, ra_out_rst, ra_out_en, ra_out_we;
    wire [15:0]  ra_act_addr, ra_wgt_addr, ra_out_addr;
    wire [127:0] ra_act_din, ra_wgt_din, ra_out_din, ra_act_dout, ra_wgt_dout, ra_out_dout;
    wire         rb_act_clk, rb_act_rst, rb_act_en, rb_act_we, rb_wgt_clk, rb_wgt_rst, rb_wgt_en, rb_wgt_we, rb_out_clk, rb_out_rst, rb_out_en, rb_out_we;
    wire [15:0]  rb_act_addr, rb_wgt_addr, rb_out_addr;
    wire [127:0] rb_act_din, rb_wgt_din, rb_out_din, rb_act_dout, rb_wgt_dout, rb_out_dout;

    seg_accel_router_a u_router_a (
        .sel_a(sel_a), .page_base_a(page_base_a),
        .m_clk(dmb_clk), .m_rst(dmb_rst), .m_en(dmb_en), .m_we(dmb_we), .m_addr(dmb_addr), .m_din(dmb_din), .m_dout(dmb_dout),
        .act_clk(ra_act_clk), .act_rst(ra_act_rst), .act_en(ra_act_en), .act_we(ra_act_we), .act_addr(ra_act_addr), .act_din(ra_act_din), .act_dout(ra_act_dout),
        .wgt_clk(ra_wgt_clk), .wgt_rst(ra_wgt_rst), .wgt_en(ra_wgt_en), .wgt_we(ra_wgt_we), .wgt_addr(ra_wgt_addr), .wgt_din(ra_wgt_din), .wgt_dout(ra_wgt_dout),
        .out_clk(ra_out_clk), .out_rst(ra_out_rst), .out_en(ra_out_en), .out_we(ra_out_we), .out_addr(ra_out_addr), .out_din(ra_out_din), .out_dout(ra_out_dout));

    seg_accel_tdpram #(.AW(14), .PRIM("block")) u_act_buf (
        .a_clk(ra_act_clk), .a_rst(ra_act_rst), .a_en(ra_act_en), .a_we(ra_act_we), .a_addr(ra_act_addr), .a_din(ra_act_din), .a_dout(ra_act_dout),
        .b_clk(rb_act_clk), .b_rst(rb_act_rst), .b_en(rb_act_en), .b_we(rb_act_we), .b_addr(rb_act_addr), .b_din(rb_act_din), .b_dout(rb_act_dout));

    seg_accel_tdpram #(.AW(16), .PRIM("ultra")) u_wgt_buf (
        .a_clk(ra_wgt_clk), .a_rst(ra_wgt_rst), .a_en(ra_wgt_en), .a_we(ra_wgt_we), .a_addr(ra_wgt_addr), .a_din(ra_wgt_din), .a_dout(ra_wgt_dout),
        .b_clk(rb_wgt_clk), .b_rst(rb_wgt_rst), .b_en(rb_wgt_en), .b_we(rb_wgt_we), .b_addr(rb_wgt_addr), .b_din(rb_wgt_din), .b_dout(rb_wgt_dout));

    seg_accel_tdpram #(.AW(13), .PRIM("block")) u_out_buf (
        .a_clk(ra_out_clk), .a_rst(ra_out_rst), .a_en(ra_out_en), .a_we(ra_out_we), .a_addr(ra_out_addr), .a_din(ra_out_din), .a_dout(ra_out_dout),
        .b_clk(rb_out_clk), .b_rst(rb_out_rst), .b_en(rb_out_en), .b_we(rb_out_we), .b_addr(rb_out_addr), .b_din(rb_out_din), .b_dout(rb_out_dout));

    wire         e_in_clk, e_in_rst, e_in_en, e_in_we, e_w_clk, e_w_rst, e_w_en, e_w_we, e_o_clk, e_o_rst, e_o_en, e_o_we;
    wire [15:0]  e_in_addr, e_w_addr, e_o_addr;
    wire [127:0] e_in_din, e_w_din, e_o_din, e_in_dout, e_w_dout, e_o_dout;

    seg_accel_router_b u_router_b (
        .sel_b_in(sel_b_in), .sel_b_out(sel_b_out),
        .page_base_b_in(page_base_b_in), .page_base_b_out(page_base_b_out),
        .in_clk(e_in_clk), .in_rst(e_in_rst), .in_en(e_in_en), .in_we(e_in_we), .in_addr(e_in_addr), .in_din(e_in_din), .in_dout(e_in_dout),
        .w_clk(e_w_clk), .w_rst(e_w_rst), .w_en(e_w_en), .w_we(e_w_we), .w_addr(e_w_addr), .w_din(e_w_din), .w_dout(e_w_dout),
        .o_clk(e_o_clk), .o_rst(e_o_rst), .o_en(e_o_en), .o_we(e_o_we), .o_addr(e_o_addr), .o_din(e_o_din), .o_dout(e_o_dout),
        .act_clk(rb_act_clk), .act_rst(rb_act_rst), .act_en(rb_act_en), .act_we(rb_act_we), .act_addr(rb_act_addr), .act_din(rb_act_din), .act_dout(rb_act_dout),
        .wgt_clk(rb_wgt_clk), .wgt_rst(rb_wgt_rst), .wgt_en(rb_wgt_en), .wgt_we(rb_wgt_we), .wgt_addr(rb_wgt_addr), .wgt_din(rb_wgt_din), .wgt_dout(rb_wgt_dout),
        .out_clk(rb_out_clk), .out_rst(rb_out_rst), .out_en(rb_out_en), .out_we(rb_out_we), .out_addr(rb_out_addr), .out_din(rb_out_din), .out_dout(rb_out_dout));

    // ---------------- Compute Engine (placeholder) ----------------
    seg_accel_engine u_engine (
        .clk(aclk), .rst(rst),
        .eng_start(eng_start), .eng_op(eng_op), .eng_arg(eng_arg),
        .eng_in_page(eng_in_page), .eng_w_base(eng_w_base), .eng_out_page(eng_out_page), .eng_len(eng_len),
        .eng_busy(eng_busy), .eng_done(eng_done), .eng_err(eng_err),
        .in_clk(e_in_clk), .in_rst(e_in_rst), .in_en(e_in_en), .in_we(e_in_we), .in_addr(e_in_addr), .in_din(e_in_din), .in_dout(e_in_dout),
        .w_clk(e_w_clk), .w_rst(e_w_rst), .w_en(e_w_en), .w_we(e_w_we), .w_addr(e_w_addr), .w_din(e_w_din), .w_dout(e_w_dout),
        .o_clk(e_o_clk), .o_rst(e_o_rst), .o_en(e_o_en), .o_we(e_o_we), .o_addr(e_o_addr), .o_din(e_o_din), .o_dout(e_o_dout));

endmodule
