// Simulation only (used by sim/seg_accel_shell.v); in the BD this is the control_unit hierarchy.
// Control Unit (ARCHITECTURE.md §6): Layer Sequencer + Descriptor ROM +
// Tile / Loop Generator + Page Table. Self-driving: the CPU only writes
// bases / PROG_SEL / STOP_AT and pulses start.
`timescale 1ns / 1ps

module seg_accel_cu #(
    parameter ROM_INIT_FILE = "desc_rom.mem"
) (
    input  wire         clk,
    input  wire         rst,

    // from / to the register file
    input  wire         start,
    input  wire [3:0]   prog_sel,
    input  wire [15:0]  stop_at,
    input  wire [63:0]  frame_addr,
    input  wire [63:0]  out_addr,
    input  wire [63:0]  weight_base,
    output wire         busy,
    output wire         done,
    output wire         error,
    output wire         stopped,
    output wire         done_pulse,
    output wire [15:0]  cur_layer,
    output wire [31:0]  cycles,
    output wire [31:0]  err_info,

    // Data Mover command (§7.1)
    output wire         dm_valid,
    input  wire         dm_ready,
    output wire [1:0]   dm_op,
    output wire [39:0]  dm_ddr_addr,
    output wire [3:0]   dm_page,
    output wire [15:0]  dm_buf_addr,
    output wire [3:0]   dm_src_page,
    output wire [15:0]  dm_rows,
    output wire [15:0]  dm_row_len,
    output wire [31:0]  dm_ddr_stride,
    output wire [15:0]  dm_buf_stride,
    input  wire         dm_done,
    input  wire [3:0]   dm_done_page,
    input  wire         dm_err,

    // Data Routers (§7.2)
    output wire [1:0]   sel_a,
    output wire [15:0]  page_base_a,
    output wire [1:0]   sel_b_in,
    output wire [1:0]   sel_b_out,
    output wire [15:0]  page_base_b_in,
    output wire [15:0]  page_base_b_out,

    // Compute Engine (§7.3)
    output wire         eng_start,
    output wire [7:0]   eng_op,
    output wire [31:0]  eng_arg,
    output wire [3:0]   eng_in_page,
    output wire [15:0]  eng_w_base,
    output wire [3:0]   eng_out_page,
    output wire [15:0]  eng_len,
    input  wire         eng_busy,
    input  wire         eng_done,
    input  wire         eng_err
);

    wire         rom_en;
    wire [7:0]   rom_addr;
    wire [255:0] rom_dout;
    wire [255:0] desc;
    wire         lg_start, lg_done, lg_err;
    wire [7:0]   lg_err_code, lg_err_src;

    wire         pt_set_valid;
    wire [3:0]   pt_set_page;
    wire [2:0]   pt_set_state;
    wire [15:0]  pt_set_tag;
    wire [1:0]   pt_set_bank;
    wire [47:0]  pt_state;

    seg_accel_desc_rom #(.INIT_FILE(ROM_INIT_FILE)) u_rom (
        .clk(clk), .en(rom_en), .addr(rom_addr), .dout(rom_dout));

    seg_accel_seq u_seq (
        .clk(clk), .rst(rst),
        .start(start), .prog_sel(prog_sel), .stop_at(stop_at),
        .rom_en(rom_en), .rom_addr(rom_addr), .rom_dout(rom_dout),
        .desc(desc), .lg_start(lg_start), .lg_done(lg_done), .lg_err(lg_err),
        .lg_err_code(lg_err_code), .lg_err_src(lg_err_src),
        .busy(busy), .done(done), .error(error), .stopped(stopped), .done_pulse(done_pulse),
        .cur_layer(cur_layer), .cycles(cycles), .err_info(err_info));

    seg_accel_loopgen u_loopgen (
        .clk(clk), .rst(rst),
        .start(lg_start), .desc(desc),
        .frame_addr(frame_addr), .out_addr(out_addr), .weight_base(weight_base),
        .done(lg_done), .err(lg_err), .err_code(lg_err_code), .err_src(lg_err_src),
        .dm_valid(dm_valid), .dm_ready(dm_ready), .dm_op(dm_op), .dm_ddr_addr(dm_ddr_addr),
        .dm_page(dm_page), .dm_buf_addr(dm_buf_addr), .dm_src_page(dm_src_page),
        .dm_rows(dm_rows), .dm_row_len(dm_row_len), .dm_ddr_stride(dm_ddr_stride),
        .dm_buf_stride(dm_buf_stride), .dm_done(dm_done), .dm_done_page(dm_done_page), .dm_err(dm_err),
        .sel_a(sel_a), .page_base_a(page_base_a), .sel_b_in(sel_b_in), .sel_b_out(sel_b_out),
        .page_base_b_in(page_base_b_in), .page_base_b_out(page_base_b_out),
        .eng_start(eng_start), .eng_op(eng_op), .eng_arg(eng_arg), .eng_in_page(eng_in_page),
        .eng_w_base(eng_w_base), .eng_out_page(eng_out_page), .eng_len(eng_len),
        .eng_busy(eng_busy), .eng_done(eng_done), .eng_err(eng_err),
        .pt_set_valid(pt_set_valid), .pt_set_page(pt_set_page), .pt_set_state(pt_set_state),
        .pt_set_tag(pt_set_tag), .pt_set_bank(pt_set_bank), .pt_state(pt_state));

    seg_accel_page_table #(.NPAGES(16)) u_pt (
        .clk(clk), .rst(rst),
        .set_valid(pt_set_valid), .set_page(pt_set_page), .set_state(pt_set_state),
        .set_tag(pt_set_tag), .set_bank(pt_set_bank),
        .dm_done(dm_done), .dm_done_page(dm_done_page),
        .pt_state(pt_state), .pt_tag(), .pt_bank());

endmodule
