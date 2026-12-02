`timescale 1ns / 1ps

// Loop Generator error paths: watchdog timeout (Data Mover that never finishes)
// and a bad descriptor (tile height 0, fused flag on a multi-tile layer).
// Run from sim/:
//   iverilog -g2012 -o tb tb_loopgen_err.v ../rtl/seg_accel_loopgen.v ../rtl/seg_accel_page_table.v && vvp tb
module tb_loopgen_err;
    reg clk = 0, rst = 1;
    always #5 clk = ~clk;

    reg          start = 0;
    reg  [255:0] desc = 0;
    wire         done, err;
    wire [7:0]   err_code, err_src;
    wire         dm_valid, pt_set_valid;
    wire [3:0]   pt_set_page;
    wire [2:0]   pt_set_state;
    wire [15:0]  pt_set_tag;
    wire [1:0]   pt_set_bank;
    wire [47:0]  pt_state;

    // a Data Mover that accepts commands but never reports done
    seg_accel_loopgen #(.WDT_CYCLES(500)) dut (
        .clk(clk), .rst(rst), .start(start), .desc(desc),
        .frame_addr(64'h1000_0000), .out_addr(64'h2000_0000), .weight_base(64'd0), .wdt_limit(32'd0),
        .done(done), .err(err), .err_code(err_code), .err_src(err_src),
        .dm_valid(dm_valid), .dm_ready(1'b1), .dm_op(), .dm_ddr_addr(), .dm_page(), .dm_buf_addr(),
        .dm_src_page(), .dm_rows(), .dm_row_len(), .dm_ddr_stride(), .dm_buf_stride(),
        .dm_done(1'b0), .dm_done_page(4'd0), .dm_err(1'b0),
        .sel_a(), .page_base_a(), .sel_b_in(), .sel_b_out(), .page_base_b_in(), .page_base_b_out(),
        .eng_start(), .eng_op(), .eng_arg(), .eng_in_page(), .eng_w_base(), .eng_out_page(), .eng_len(),
        .eng_busy(1'b0), .eng_done(1'b0), .eng_err(1'b0),
        .pt_set_valid(pt_set_valid), .pt_set_page(pt_set_page), .pt_set_state(pt_set_state),
        .pt_set_tag(pt_set_tag), .pt_set_bank(pt_set_bank), .pt_state(pt_state));

    seg_accel_page_table pt (
        .clk(clk), .rst(rst), .set_valid(pt_set_valid), .set_page(pt_set_page), .set_state(pt_set_state),
        .set_tag(pt_set_tag), .set_bank(pt_set_bank), .dm_done(1'b0), .dm_done_page(4'd0),
        .pt_state(pt_state), .pt_tag(), .pt_bank());

    // descriptor: type, flags, H, W, C, tile_h, tile_w, tile_c, in page, out page
    function [255:0] mk(input [7:0] t, input [7:0] f, input [15:0] h, input [15:0] w, input [15:0] c,
                        input [15:0] th, input [15:0] tw, input [3:0] ip, input [3:0] op);
        begin
            mk = 0;
            mk[7:0] = t; mk[15:8] = f; mk[31:16] = h; mk[47:32] = w; mk[63:48] = c; mk[79:64] = c;
            mk[111:96] = th; mk[127:112] = tw; mk[143:128] = c; mk[147:144] = ip; mk[155:152] = op;
        end
    endfunction

    integer errors = 0, t;

    task run_expect(input [255:0] d, input [7:0] src, input [7:0] code, input integer max_cycles, input [8*28-1:0] what);
        begin
            @(negedge clk); desc = d; start = 1;
            @(negedge clk); start = 0;
            t = 0;
            while (!err && !done && t < max_cycles) begin @(negedge clk); t = t + 1; end
            if (err && err_src == src && err_code == code)
                $display("ok   %0s: err src %h code %h after %0d cycles", what, err_src, err_code, t);
            else begin
                $display("FAIL %0s: err=%b done=%b src=%h code=%h after %0d cycles", what, err, done, err_src, err_code, t);
                errors = errors + 1;
            end
            rst = 1; repeat (2) @(negedge clk); rst = 0;      // as soft reset does
        end
    endtask

    initial begin
        repeat (3) @(negedge clk); rst = 0;
        run_expect(mk(8'hF0, 8'h01, 16, 256, 1, 16, 256, 0, 8), 8'h04, 8'h04, 2000, "watchdog (stuck mover)");
        run_expect(mk(8'hF0, 8'h01, 16, 256, 1,  0, 256, 0, 8), 8'h04, 8'h05, 20,   "bad descriptor (tile_h 0)");
        run_expect(mk(8'hF0, 8'h05, 32, 256, 1, 16, 256, 0, 8), 8'h04, 8'h05, 20,   "KEEP_ON_CHIP on 2 tiles");
        if (errors) $display("RESULT: FAIL (%0d errors)", errors);
        else        $display("RESULT: PASS");
        $finish;
    end

    initial begin #100000; $display("RESULT: FAIL (timeout)"); $finish; end
endmodule
