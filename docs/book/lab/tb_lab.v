`timescale 1ns / 1ps
// Small experiments for the book (docs/book/lab/lab.py hw). Runs the real program on the real RTL.
//   +stop=N    stop after layer N          +wdt=N   watchdog cycles per layer
//   +dump=1    show a few words of the pages after the run
//   +noconc=N  clear CONCURRENT on layer N +layer=N report the page states during layer N
`define PG(p, l) u_sys.u_pm.g_page[p].g_ln[l].mem
module tb_lab;
    reg clk = 0, rst = 1; always #5 clk = ~clk;
    localparam integer WBASE_W = 524288, OUT_W = 1048576;
    reg start = 0; reg [31:0] stop = 9, wdt = 0, noconc = 0, layer = 0;
    wire busy, done_pulse, error; wire [31:0] err_info, cycles, cur_layer;
    accel_sys #(.WEIGHT_BASE(64'h1080_0000), .DDR_WORDS(OUT_W + 1048576), .OUT_IDX(OUT_W)) u_sys (
        .clk(clk), .periph_rst(rst), .soft_reset(1'b0), .start(start), .prog_sel(32'd16), .stop_at(stop), .wdt_limit(wdt),
        .busy(busy), .done_pulse(done_pulse), .error(error), .err_info(err_info), .cycles(cycles), .cur_layer(cur_layer),
        .eng0_busy(), .eng1_busy(), .dm_busy());
    reg [255:0] vd [0:255]; reg [127:0] vf [0:262143]; reg [127:0] vw [0:524287];
    integer dump = 0; integer nl, nf, nw, na, i, s, f, r, t0 = -1, tot = 0;
    integer h [0:127];
    wire [47:0] pt = u_sys.u_pt.pt_state;
    always @(posedge clk) if (busy && layer != 0 && cur_layer == layer - 1) begin
        if (t0 < 0) t0 = cycles;
        tot = tot + 1;
        for (i = 0; i < 16; i = i + 1) h[i*8 + pt[i*3 +: 3]] = h[i*8 + pt[i*3 +: 3]] + 1;
    end
    task show(input [8*20-1:0] nm, input [127:0] w); integer k; reg [8*48-1:0] t; begin
        t = "";
        for (k = 0; k < 16; k = k + 1) t = {t[8*45-1:0], hx(w[k*8+4 +: 4]), hx(w[k*8 +: 4]), " "};
        $display("DUMP    %0s   %0s", nm, t);
    end endtask
    function [7:0] hx(input [3:0] v); hx = v < 10 ? "0" + v : "a" + v - 10; endfunction
    initial begin
        for (i = 0; i < 128; i = i + 1) h[i] = 0;
        r = $value$plusargs("stop=%d", stop); r = $value$plusargs("wdt=%d", wdt);
        r = $value$plusargs("noconc=%d", noconc); r = $value$plusargs("dump=%d", dump); r = $value$plusargs("layer=%d", layer);
        f = $fopen("frame_vectors/meta.txt", "r"); r = $fscanf(f, "%d %d %d %d", nl, nf, nw, na); $fclose(f);
        $readmemh("frame_vectors/desc.mem", vd); $readmemh("frame_vectors/frame.mem", vf); $readmemh("frame_vectors/wts.mem", vw);
        if (noconc != 0) vd[noconc-1][13] = 1'b0;                        // flags = bits 15:8, CONCURRENT = bit 5
        for (i = 0; i < nl; i = i + 1) u_sys.rom[8'h40 + i] = vd[i];
        u_sys.rom[16] = 8'h40;
        for (i = 0; i < nf; i = i + 1) u_sys.ddr[i] = vf[i];
        for (i = 0; i < nw; i = i + 1) u_sys.ddr[WBASE_W + i] = vw[i];
        repeat (4) @(negedge clk); rst = 0; @(negedge clk) start = 1; @(negedge clk) start = 0;
        while (!done_pulse) @(negedge clk);
        $display("DONE cycles=%0d error=%0d err_info=%h", cycles, error, err_info);
        if (tot > 0) for (i = 0; i < 16; i = i + 1)
            $display("PAGE %0d %0d %0d %0d %0d %0d %0d", i, h[i*8], h[i*8+1], h[i*8+2], h[i*8+3], h[i*8+4], h[i*8+5]);
        if (dump) begin                                                  // byte 0 is on the right in %h: print it on the left
            $display("DUMP page 14 after layer 13, the first 16 bytes of the weights (bias 0-3)");
            show("CPU address A1210000", `PG(14, 0)[0]); show("DDR weight file     ", u_sys.ddr[WBASE_W + vd[12][223:192] / 16]);
            $display("DUMP page 14, byte 192: the first weights");
            show("CPU address A12100C0", `PG(14, 0)[6]); show("DDR weight file     ", u_sys.ddr[WBASE_W + vd[12][223:192] / 16 + 12]);
            $display("DUMP page 8, last tile it held: row 126 of the result");
            show("CPU address A1400000", `PG(8, 0)[0]); show("DDR result          ", u_sys.ddr[OUT_W + vd[12][255:224] / 16 + 126 * 1024]);
            $display("DUMP state of pages 8 and 14 now: %0d and %0d (0 = EMPTY)", pt[8*3 +: 3], pt[14*3 +: 3]);
        end
        $finish;
    end
endmodule
