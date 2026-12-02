`timescale 1ns / 1ps
// Event trace of one program (engine busy, MM2S / S2MM data) for docs/svg/run_sequence.svg.
// Run from sim/:  iverilog -g2012 -o tb tb_trace.v accel_sys.v <the RTL list of tb_parallel.v> && vvp tb +prog=12  -> trace.txt
// (scripts/gen_svg.py reads sim/traces/prog12.txt and prog9.txt)
module tb_trace;
    reg clk = 0, rst = 1; always #5 clk = ~clk;
    reg start = 0; reg [31:0] prog = 12;
    wire busy, dp, er, e0, e1, dmb; wire [31:0] ei, cy, cl;
    accel_sys u_sys (.clk(clk), .periph_rst(rst), .soft_reset(1'b0), .start(start), .prog_sel(prog),
        .stop_at(32'd0), .wdt_limit(32'd0), .busy(busy), .done_pulse(dp), .error(er), .err_info(ei), .cycles(cy),
        .cur_layer(cl), .eng0_busy(e0), .eng1_busy(e1), .dm_busy(dmb));
    integer f, t0 = 0;
    reg pe0 = 0, pe1 = 0, pl = 0, ps = 0;
    wire ldb = u_sys.ld_tvalid && u_sys.ld_tready, stb = u_sys.st_tvalid && u_sys.st_tready;
    always @(posedge clk) if (busy) begin
        if (e0 != pe0) $fdisplay(f, "E0 %0d %0d", e0, cy);
        if (e1 != pe1) $fdisplay(f, "E1 %0d %0d", e1, cy);
        if (ldb != pl) $fdisplay(f, "LD %0d %0d %0d", ldb, cy, u_sys.u_dmc.lq_pg[u_sys.u_dmc.ld_dp[1:0]]);
        if (stb != ps) $fdisplay(f, "ST %0d %0d %0d", stb, cy, u_sys.u_dmc.sq_pg[u_sys.u_dmc.st_dp[1:0]]);
        pe0 <= e0; pe1 <= e1; pl <= ldb; ps <= stb;
    end
    integer i, c;
    reg [127:0] w;
    initial begin
        for (i = 0; i < 16384; i = i + 1) begin for (c = 0; c < 16; c = c + 1) w[c*8 +: 8] = i + c; u_sys.ddr[i] = w; end
        if (!$value$plusargs("prog=%d", prog)) prog = 12;
        f = $fopen("trace.txt", "w");
        repeat (4) @(negedge clk); rst = 0; @(negedge clk) start = 1; @(negedge clk) start = 0;
        while (!dp) @(negedge clk);
        $fdisplay(f, "END %0d", cy); $fclose(f); $finish;
    end
endmodule
