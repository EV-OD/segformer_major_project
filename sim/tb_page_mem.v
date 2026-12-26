`timescale 1ns / 1ps

// page_mem (behavioural model): port A address decode of the three AXI windows
// (act pages 0-7, out 8-11, wgt 12-15), byte write enables, 1-cycle reads, and
// port B of a page seeing what port A wrote (and the other way round), 2-cycle
// port B reads, and dm_cmd's page writer / reader on port A.
// Run from sim/: iverilog -g2012 -o tb tb_page_mem.v ../rtl/seg_accel_page_mem.v && vvp tb
module tb_page_mem;
    reg clk = 0;
    always #5 clk = ~clk;

    reg          a_en = 0, o_en = 0, g_en = 0;
    reg  [15:0]  a_we = 0, o_we = 0, g_we = 0;
    reg  [31:0]  a_addr = 0, o_addr = 0, g_addr = 0;
    reg  [127:0] a_din = 0, o_din = 0, g_din = 0;
    wire [127:0] a_dout, o_dout, g_dout;
    reg  [31:0]  pb_en = 0, pb_we = 0;
    reg  [175:0] pb_addr = 0;
    reg  [4095:0] pb_din = 0;
    wire [4095:0] pb_dout;
    reg          pw_en = 0, pr_en = 0;
    reg  [3:0]   pw_page = 0, pr_page = 0;
    reg  [11:0]  pw_addr = 0, pr_addr = 0;
    reg  [127:0] pw_data = 0, pw1_data = 0;
    reg          pw1_en = 0; reg [3:0] pw1_page = 0; reg [11:0] pw1_addr = 0;
    wire [127:0] pr_data;

    seg_accel_page_mem dut (
        .clk(clk),
        .s_act_clk(clk), .s_act_rst(1'b0), .s_act_en(a_en), .s_act_we(a_we), .s_act_addr(a_addr), .s_act_din(a_din), .s_act_dout(a_dout),
        .s_out_clk(clk), .s_out_rst(1'b0), .s_out_en(o_en), .s_out_we(o_we), .s_out_addr(o_addr), .s_out_din(o_din), .s_out_dout(o_dout),
        .s_wgt_clk(clk), .s_wgt_rst(1'b0), .s_wgt_en(g_en), .s_wgt_we(g_we), .s_wgt_addr(g_addr), .s_wgt_din(g_din), .s_wgt_dout(g_dout),
        .pw_en(pw_en), .pw_page(pw_page), .pw_addr(pw_addr), .pw_data(pw_data),
        .pw1_en(pw1_en), .pw1_page(pw1_page), .pw1_addr(pw1_addr), .pw1_data(pw1_data),
        .pr_en(pr_en), .pr_page(pr_page), .pr_addr(pr_addr), .pr_data(pr_data),
        .pb_en(pb_en), .pb_we(pb_we), .pb_addr(pb_addr), .pb_din(pb_din), .pb_dout(pb_dout));

    integer errors = 0, p;
    reg [127:0] v, w;

    function [127:0] pat(input integer page, input integer word);
        pat = {4{page[7:0], word[15:0], 8'hA5}};
    endfunction

    // port A access on the window that owns `page`, byte address = (page in window) * 32 KB + word * 16
    task pa_write(input integer page, input integer word, input [127:0] d, input [15:0] be);
        begin
            @(negedge clk);
            if (page < 8)       begin a_en = 1; a_we = be; a_addr = page * 32768 + word * 16;        a_din = d; end
            else if (page < 12) begin o_en = 1; o_we = be; o_addr = (page - 8) * 32768 + word * 16;  o_din = d; end
            else                begin g_en = 1; g_we = be; g_addr = (page - 12) * 32768 + word * 16; g_din = d; end
            @(negedge clk); a_en = 0; o_en = 0; g_en = 0; a_we = 0; o_we = 0; g_we = 0;
        end
    endtask
    task pa_read(input integer page, input integer word, output [127:0] d);
        begin
            @(negedge clk);
            if (page < 8)       begin a_en = 1; a_addr = page * 32768 + word * 16;        end
            else if (page < 12) begin o_en = 1; o_addr = (page - 8) * 32768 + word * 16;  end
            else                begin g_en = 1; g_addr = (page - 12) * 32768 + word * 16; end
            @(negedge clk); a_en = 0; o_en = 0; g_en = 0;
            d = (page < 8) ? a_dout : (page < 12) ? o_dout : g_dout;
        end
    endtask
    task pb_rw(input integer page, input integer word, input we, input [127:0] d, output [127:0] q);
        begin
            @(negedge clk);
            pb_en[page*2 + word%2] = 1; pb_we[page*2 + word%2] = we; pb_addr[page*11 +: 11] = word/2; pb_din[(page*2 + word%2)*128 +: 128] = d;
            @(negedge clk); pb_en = 0; pb_we = 0;
            @(negedge clk);                                     // 2-cycle read
            q = pb_dout[(page*2 + word%2)*128 +: 128];
        end
    endtask

    initial begin
        // port A writes to word 5 and word 2047 of every page, read back on port B
        for (p = 0; p < 16; p = p + 1) begin
            pa_write(p, 5, pat(p, 5), 16'hFFFF);
            pa_write(p, 2047, pat(p, 2047), 16'hFFFF);
        end
        for (p = 0; p < 16; p = p + 1) begin
            pb_rw(p, 5, 0, 0, v);
            if (v !== pat(p, 5)) begin $display("FAIL page %0d word 5 on port B: %h", p, v); errors = errors + 1; end
            pb_rw(p, 2047, 0, 0, v);
            if (v !== pat(p, 2047)) begin $display("FAIL page %0d word 2047 on port B: %h", p, v); errors = errors + 1; end
        end
        // byte enables: only byte 0 and byte 15 of page 9 word 5
        pa_write(9, 5, {128{1'b1}}, 16'h8001);
        pa_read(9, 5, v);
        w = pat(9, 5); w[7:0] = 8'hFF; w[127:120] = 8'hFF;
        if (v !== w) begin $display("FAIL byte enables: %h", v); errors = errors + 1; end
        // port B writes, port A reads (engine output -> STORE)
        for (p = 0; p < 16; p = p + 1) pb_rw(p, 100, 1, pat(p + 16, 100), v);
        for (p = 0; p < 16; p = p + 1) begin
            pa_read(p, 100, v);
            if (v !== pat(p + 16, 100)) begin $display("FAIL page %0d word 100 on port A: %h", p, v); errors = errors + 1; end
        end
        // dm_cmd's writer (LOAD) on page 3, reader (STORE) on page 9 in the same cycle
        @(negedge clk);
        pw_en = 1; pw_page = 3; pw_addr = 77; pw_data = pat(99, 77);
        pr_en = 1; pr_page = 9; pr_addr = 100;
        @(negedge clk); pw_en = 0; pr_en = 0;
        if (pr_data !== pat(25, 100)) begin $display("FAIL page reader: %h", pr_data); errors = errors + 1; end
        pb_rw(3, 77, 0, 0, v);
        if (v !== pat(99, 77)) begin $display("FAIL page writer: %h", v); errors = errors + 1; end
        // upper 32 KB of a page (not in the CPU windows): writer -> port B -> reader
        @(negedge clk);
        pw_en = 1; pw_page = 5; pw_addr = 4095; pw_data = pat(5, 4095);
        @(negedge clk); pw_addr = 2048; pw_data = pat(5, 2048);
        @(negedge clk); pw_en = 0;
        pb_rw(5, 4095, 0, 0, v);
        if (v !== pat(5, 4095)) begin $display("FAIL word 4095 on port B: %h", v); errors = errors + 1; end
        @(negedge clk); pr_en = 1; pr_page = 5; pr_addr = 2048;
        @(negedge clk); pr_en = 0;
        if (pr_data !== pat(5, 2048)) begin $display("FAIL word 2048 on the page reader: %h", pr_data); errors = errors + 1; end
        // both writers: same page, one lane each, 64 cycles; then different pages, same lane
        for (p = 0; p < 64; p = p + 1) begin
            @(negedge clk);
            pw_en = 1;  pw_page = 14;  pw_addr = 200 + p;  pw_data = pat(14, 200 + p);
            pw1_en = 1; pw1_page = 14; pw1_addr = 901 + p; pw1_data = pat(14, 901 + p);
        end
        @(negedge clk); pw_page = 2; pw_addr = 300; pw_data = pat(2, 300); pw1_page = 11; pw1_addr = 302; pw1_data = pat(11, 302);
        @(negedge clk); pw_en = 0; pw1_en = 0;
        for (p = 0; p < 128; p = p + 1) begin
            pb_rw(14, p < 64 ? 200 + p : 837 + p, 0, 0, v);
            if (v !== pat(14, p < 64 ? 200 + p : 837 + p)) begin $display("FAIL two writers, word %0d: %h", p, v); errors = errors + 1; end
        end
        pb_rw(2, 300, 0, 0, v);  if (v !== pat(2, 300))  begin $display("FAIL writer a, page 2: %h", v); errors = errors + 1; end
        pb_rw(11, 302, 0, 0, v); if (v !== pat(11, 302)) begin $display("FAIL writer b, page 11: %h", v); errors = errors + 1; end
        if (errors) $display("RESULT: FAIL (%0d errors)", errors);
        else        $display("RESULT: PASS (16 pages x both ports, byte enables, writer + reader)");
        $finish;
    end
endmodule
