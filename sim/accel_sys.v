`timescale 1ns / 1ps

// Simulation model of the PL side of design_1, phase 3: the real CU RTL
// (layer_seq, two loop_gen lanes, page_table, dm_cmd, router_b, page_mem, two
// engines) wired as in the block design, plus behavioural models of the
// descriptor RAM (2-cycle read), the AXI DataMover with the SmartConnect address
// map, and DDR. Used by tb_step6.v and tb_parallel.v.
//
// Reset as on the board: the CU (and page_table, engines) on
// periph_rst | soft_reset (cu_rst_or); dm_cmd on periph_rst only, with
// soft_reset as a drain request.
module accel_sys #(
    parameter integer DM_LAT = 60          // DataMover latency per command pair (cycles)
) (
    input  wire         clk,
    input  wire         periph_rst,
    input  wire         soft_reset,
    input  wire         start,
    input  wire [31:0]  prog_sel,
    input  wire [31:0]  stop_at,
    input  wire [31:0]  wdt_limit,
    output wire         busy,
    output wire         done_pulse,
    output wire         error,
    output wire [31:0]  err_info,
    output wire [31:0]  cycles,
    output wire [31:0]  cur_layer,
    output wire         eng0_busy,
    output wire         eng1_busy,
    output wire         dm_busy
);
    localparam [63:0] ACT_BASE = 64'hA100_0000, OUT_BASE = 64'hA140_0000, WGT_BASE = 64'hA120_0000;
    localparam [63:0] FRAME = 64'h1000_0000, OUTA = 64'h2000_0000;

    wire cu_rst = periph_rst || soft_reset;

    // ---------------- DDR: FRAME .. +512 KB, OUTA .. +512 KB ----------------
    reg [127:0] ddr [0:65535];
    function integer ddr_idx(input [63:0] a);
        ddr_idx = (a >= OUTA) ? 32768 + ((a - OUTA) >> 4) : ((a - FRAME) >> 4);
    endfunction

    // ---------------- descriptor RAM ----------------
    reg  [255:0] rom [0:255];
    initial $readmemh("../rtl/mem/desc_rom.mem", rom);
    wire         rom_en; wire [7:0] rom_addr; reg [255:0] rom_q1, rom_dout;
    always @(posedge clk) if (rom_en) begin rom_q1 <= rom[rom_addr]; rom_dout <= rom_q1; end

    // ---------------- layer sequencer ----------------
    wire [255:0] desc; wire lg_abort;
    wire lg_start, lg_done, lg_err; wire [7:0] lg_err_code, lg_err_src;
    wire lg1_start, lg1_done, lg1_err; wire [7:0] lg1_err_code, lg1_err_src;
    wire done, stopped;

    seg_accel_seq u_seq (
        .clk(clk), .rst(cu_rst), .start(start), .prog_sel(prog_sel), .stop_at(stop_at),
        .rom_en(rom_en), .rom_addr(rom_addr), .rom_dout(rom_dout),
        .desc(desc), .lg_abort(lg_abort),
        .lg_start(lg_start), .lg_done(lg_done), .lg_err(lg_err), .lg_err_code(lg_err_code), .lg_err_src(lg_err_src),
        .lg1_start(lg1_start), .lg1_done(lg1_done), .lg1_err(lg1_err), .lg1_err_code(lg1_err_code), .lg1_err_src(lg1_err_src),
        .dm_busy(dm_busy),
        .busy(busy), .done(done), .error(error), .stopped(stopped), .done_pulse(done_pulse),
        .cur_layer(cur_layer), .cycles(cycles), .err_info(err_info));

    // ---------------- two lanes (loop_gen per engine) ----------------
    wire        dm_done, dm_err; wire [3:0] dm_done_page;
    wire        dv0, dr0, dv1, dr1;
    wire [1:0]  dop0, dop1; wire [39:0] dad0, dad1; wire [3:0] dpg0, dpg1, dsp0, dsp1;
    wire [15:0] dba0, dba1, drw0, drw1, drl0, drl1, dbs0, dbs1; wire [31:0] dds0, dds1;
    wire        es0, es1, ed0, ed1, ee0, ee1; wire [7:0] eop0, eop1; wire [31:0] earg0, earg1;
    wire [3:0]  eip0, eip1, ei20, ei21, eoq0, eoq1; wire [15:0] elen0, elen1;
    wire        psv0, psv1; wire [3:0] psp0, psp1; wire [2:0] pss0, pss1; wire [47:0] pt_state;

    seg_accel_loopgen u_lg0 (
        .clk(clk), .rst(cu_rst), .start(lg_start), .abort(lg_abort), .desc(desc),
        .frame_addr(FRAME), .out_addr(OUTA), .weight_base(64'd0), .wdt_limit(wdt_limit),
        .done(lg_done), .err(lg_err), .err_code(lg_err_code), .err_src(lg_err_src),
        .dm_valid(dv0), .dm_ready(dr0), .dm_op(dop0), .dm_ddr_addr(dad0), .dm_page(dpg0), .dm_buf_addr(dba0),
        .dm_src_page(dsp0), .dm_rows(drw0), .dm_row_len(drl0), .dm_ddr_stride(dds0), .dm_buf_stride(dbs0),
        .dm_err(dm_err),
        .eng_start(es0), .eng_op(eop0), .eng_arg(earg0), .eng_in_page(eip0), .eng_in2_page(ei20),
        .eng_out_page(eoq0), .eng_len(elen0), .eng_busy(eng0_busy), .eng_done(ed0), .eng_err(ee0),
        .pt_set_valid(psv0), .pt_set_page(psp0), .pt_set_state(pss0), .pt_state(pt_state));

    seg_accel_loopgen u_lg1 (
        .clk(clk), .rst(cu_rst), .start(lg1_start), .abort(lg_abort), .desc(desc),
        .frame_addr(FRAME), .out_addr(OUTA), .weight_base(64'd0), .wdt_limit(wdt_limit),
        .done(lg1_done), .err(lg1_err), .err_code(lg1_err_code), .err_src(lg1_err_src),
        .dm_valid(dv1), .dm_ready(dr1), .dm_op(dop1), .dm_ddr_addr(dad1), .dm_page(dpg1), .dm_buf_addr(dba1),
        .dm_src_page(dsp1), .dm_rows(drw1), .dm_row_len(drl1), .dm_ddr_stride(dds1), .dm_buf_stride(dbs1),
        .dm_err(dm_err),
        .eng_start(es1), .eng_op(eop1), .eng_arg(earg1), .eng_in_page(eip1), .eng_in2_page(ei21),
        .eng_out_page(eoq1), .eng_len(elen1), .eng_busy(eng1_busy), .eng_done(ed1), .eng_err(ee1),
        .pt_set_valid(psv1), .pt_set_page(psp1), .pt_set_state(pss1), .pt_state(pt_state));

    seg_accel_page_table u_pt (
        .clk(clk), .rst(cu_rst), .clear(lg_abort),
        .set_valid(psv0), .set_page(psp0), .set_state(pss0),
        .set1_valid(psv1), .set1_page(psp1), .set1_state(pss1),
        .dm_done(dm_done), .dm_done_page(dm_done_page), .pt_state(pt_state));

    // ---------------- DataMover command generator ----------------
    wire [103:0] mm2s_cmd, s2mm_cmd; wire mm2s_cmd_v, s2mm_cmd_v; reg mm2s_cmd_r = 0, s2mm_cmd_r = 0;
    reg  [7:0] mm2s_sts = 0, s2mm_sts = 0; reg mm2s_sts_v = 0, s2mm_sts_v = 0;

    seg_accel_dm_cmd u_dmc (
        .clk(clk), .rst(periph_rst), .abort(lg_abort), .soft_reset(soft_reset), .dm_busy(dm_busy),
        .dm_valid(dv0), .dm_ready(dr0), .dm_op(dop0), .dm_ddr_addr(dad0), .dm_page(dpg0), .dm_buf_addr(dba0),
        .dm_src_page(dsp0), .dm_rows(drw0), .dm_row_len(drl0), .dm_ddr_stride(dds0), .dm_buf_stride(dbs0),
        .dm1_valid(dv1), .dm1_ready(dr1), .dm1_op(dop1), .dm1_ddr_addr(dad1), .dm1_page(dpg1), .dm1_buf_addr(dba1),
        .dm1_src_page(dsp1), .dm1_rows(drw1), .dm1_row_len(drl1), .dm1_ddr_stride(dds1), .dm1_buf_stride(dbs1),
        .dm_done(dm_done), .dm_done_page(dm_done_page), .dm_err(dm_err),
        .m_axis_mm2s_cmd_tdata(mm2s_cmd), .m_axis_mm2s_cmd_tvalid(mm2s_cmd_v), .m_axis_mm2s_cmd_tready(mm2s_cmd_r),
        .m_axis_s2mm_cmd_tdata(s2mm_cmd), .m_axis_s2mm_cmd_tvalid(s2mm_cmd_v), .m_axis_s2mm_cmd_tready(s2mm_cmd_r),
        .s_axis_mm2s_sts_tdata(mm2s_sts), .s_axis_mm2s_sts_tvalid(mm2s_sts_v), .s_axis_mm2s_sts_tready(),
        .s_axis_s2mm_sts_tdata(s2mm_sts), .s_axis_s2mm_sts_tvalid(s2mm_sts_v), .s_axis_s2mm_sts_tready());

    // ---------------- engines, crossbar, page banks ----------------
    wire e0i_en, e0w_en, e0o_en, e0o_we, e1i_en, e1w_en, e1o_en, e1o_we;
    wire [15:0] e0i_a, e0w_a, e0o_a, e1i_a, e1w_a, e1o_a;
    wire [127:0] e0i_d, e0w_d, e0o_d, e1i_d, e1w_d, e1o_d;
    wire [15:0] pb_en, pb_we; wire [175:0] pb_addr; wire [2047:0] pb_din, pb_dout;

    seg_accel_engine u_eng0 (
        .clk(clk), .rst(cu_rst), .abort(lg_abort), .eng_start(es0), .eng_op(eop0), .eng_arg(earg0),
        .eng_in_page(eip0), .eng_in2_page(ei20), .eng_out_page(eoq0), .eng_len(elen0),
        .eng_busy(eng0_busy), .eng_done(ed0), .eng_err(ee0),
        .in_clk(), .in_rst(), .in_en(e0i_en), .in_we(), .in_addr(e0i_a), .in_din(), .in_dout(e0i_d),
        .w_clk(), .w_rst(), .w_en(e0w_en), .w_we(), .w_addr(e0w_a), .w_din(), .w_dout(e0w_d),
        .o_clk(), .o_rst(), .o_en(e0o_en), .o_we(e0o_we), .o_addr(e0o_a), .o_din(e0o_d), .o_dout(128'd0));

    seg_accel_engine u_eng1 (
        .clk(clk), .rst(cu_rst), .abort(lg_abort), .eng_start(es1), .eng_op(eop1), .eng_arg(earg1),
        .eng_in_page(eip1), .eng_in2_page(ei21), .eng_out_page(eoq1), .eng_len(elen1),
        .eng_busy(eng1_busy), .eng_done(ed1), .eng_err(ee1),
        .in_clk(), .in_rst(), .in_en(e1i_en), .in_we(), .in_addr(e1i_a), .in_din(), .in_dout(e1i_d),
        .w_clk(), .w_rst(), .w_en(e1w_en), .w_we(), .w_addr(e1w_a), .w_din(), .w_dout(e1w_d),
        .o_clk(), .o_rst(), .o_en(e1o_en), .o_we(e1o_we), .o_addr(e1o_a), .o_din(e1o_d), .o_dout(128'd0));

    seg_accel_router_b u_rb (
        .clk(clk),
        .e0i_clk(clk), .e0i_rst(1'b0), .e0i_en(e0i_en), .e0i_we(1'b0), .e0i_addr(e0i_a), .e0i_din(128'd0), .e0i_dout(e0i_d),
        .e0w_clk(clk), .e0w_rst(1'b0), .e0w_en(e0w_en), .e0w_we(1'b0), .e0w_addr(e0w_a), .e0w_din(128'd0), .e0w_dout(e0w_d),
        .e0o_clk(clk), .e0o_rst(1'b0), .e0o_en(e0o_en), .e0o_we(e0o_we), .e0o_addr(e0o_a), .e0o_din(e0o_d), .e0o_dout(),
        .e1i_clk(clk), .e1i_rst(1'b0), .e1i_en(e1i_en), .e1i_we(1'b0), .e1i_addr(e1i_a), .e1i_din(128'd0), .e1i_dout(e1i_d),
        .e1w_clk(clk), .e1w_rst(1'b0), .e1w_en(e1w_en), .e1w_we(1'b0), .e1w_addr(e1w_a), .e1w_din(128'd0), .e1w_dout(e1w_d),
        .e1o_clk(clk), .e1o_rst(1'b0), .e1o_en(e1o_en), .e1o_we(e1o_we), .e1o_addr(e1o_a), .e1o_din(e1o_d), .e1o_dout(),
        .pb_en(pb_en), .pb_we(pb_we), .pb_addr(pb_addr), .pb_din(pb_din), .pb_dout(pb_dout));

    // port A (AXI BRAM Controllers) is idle here: the DataMover model below
    // reaches the pages directly through u_pm.mem[]
    seg_accel_page_mem u_pm (
        .clk(clk),
        .s_act_clk(clk), .s_act_rst(1'b0), .s_act_en(1'b0), .s_act_we(16'd0), .s_act_addr(32'd0), .s_act_din(128'd0), .s_act_dout(),
        .s_out_clk(clk), .s_out_rst(1'b0), .s_out_en(1'b0), .s_out_we(16'd0), .s_out_addr(32'd0), .s_out_din(128'd0), .s_out_dout(),
        .s_wgt_clk(clk), .s_wgt_rst(1'b0), .s_wgt_en(1'b0), .s_wgt_we(16'd0), .s_wgt_addr(32'd0), .s_wgt_din(128'd0), .s_wgt_dout(),
        .pb_en(pb_en), .pb_we(pb_we), .pb_addr(pb_addr), .pb_din(pb_din), .pb_dout(pb_dout));

    // ---------------- address map (SmartConnect) ----------------
    function integer page_word(input [63:0] a);      // -1: not a page
        if (a >= ACT_BASE && a < ACT_BASE + 64'h40000)      page_word = (a - ACT_BASE) >> 4;
        else if (a >= OUT_BASE && a < OUT_BASE + 64'h20000) page_word = 8 * 2048 + ((a - OUT_BASE) >> 4);
        else if (a >= WGT_BASE && a < WGT_BASE + 64'h20000) page_word = 12 * 2048 + ((a - WGT_BASE) >> 4);
        else                                                page_word = -1;
    endfunction
    task mem_rd(input [63:0] a, output [127:0] d);
        integer pw;
        begin pw = page_word(a); if (pw >= 0) d = u_pm.mem[pw]; else d = ddr[ddr_idx(a)]; end
    endtask
    task mem_wr(input [63:0] a, input [127:0] d);
        integer pw;
        begin pw = page_word(a); if (pw >= 0) u_pm.mem[pw] = d; else ddr[ddr_idx(a)] = d; end
    endtask

    // ---------------- AXI DataMover model (MM2S -> FIFO -> S2MM) ----------------
    // One command pair at a time: DM_LAT cycles + one cycle per 16-byte word.
    reg         have_mm2s = 0, have_s2mm = 0;
    reg [103:0] c_mm2s, c_s2mm;
    integer     n, k, dm_wait = -1;
    integer     transfers = 0, fmt_errors = 0;
    reg [127:0] w;
    always @(posedge clk) begin
        mm2s_sts_v <= 0; s2mm_sts_v <= 0;
        mm2s_cmd_r <= !have_mm2s; s2mm_cmd_r <= !have_s2mm;
        if (mm2s_cmd_v && mm2s_cmd_r) begin have_mm2s <= 1; c_mm2s <= mm2s_cmd; mm2s_cmd_r <= 0; end
        if (s2mm_cmd_v && s2mm_cmd_r) begin have_s2mm <= 1; c_s2mm <= s2mm_cmd; s2mm_cmd_r <= 0; end
        if (have_mm2s && have_s2mm && dm_wait < 0) dm_wait = DM_LAT + (c_mm2s[22:0] >> 4);
        else if (dm_wait > 0) dm_wait = dm_wait - 1;
        if (have_mm2s && have_s2mm && dm_wait == 0) begin
            dm_wait = -1;
            if (c_mm2s[22:0] !== c_s2mm[22:0] || c_mm2s[23] !== 1'b1 || c_mm2s[30] !== 1'b1) begin
                $display("FAIL DataMover cmd format mm2s=%h s2mm=%h", c_mm2s, c_s2mm); fmt_errors = fmt_errors + 1;
            end
            n = c_mm2s[22:0] >> 4;
            for (k = 0; k < n; k = k + 1) begin
                mem_rd(c_mm2s[95:32] + 16 * k, w);
                mem_wr(c_s2mm[95:32] + 16 * k, w);
            end
            mm2s_sts <= 8'h80; s2mm_sts <= 8'h80; mm2s_sts_v <= 1; s2mm_sts_v <= 1;
            have_mm2s <= 0; have_s2mm <= 0;
            transfers = transfers + 1;
        end
    end

endmodule
