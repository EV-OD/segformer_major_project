// Synthesised netlist of the matmul unit (seg_accel_mm) against the RTL on random tiles:
// MATMUL (extreme values too), CONV addressing and ATTN. scripts/check_mm_netlist.sh
`timescale 1ns / 1ps
module tb_mm_netlist;
    reg clk = 0; always #2.5 clk = ~clk;
    reg rst = 1, start = 0, attn = 0;
    reg [31:0] arg = 0, arg2 = 0; reg [15:0] len = 0;
    reg [255:0] im [0:2047], wm [0:8191];
    wire [1:0] busy, done, err, ie, we, oe;
    wire [15:0] ia [0:1], wa [0:1], oa [0:1];
    wire [255:0] od [0:1];
    reg [255:0] ip [0:1][1:5], wp [0:1][1:5];
    seg_accel_mm_rtl u0 (.clk(clk), .rst(rst), .abort(1'b0), .start(start), .attn(attn), .arg(arg), .arg2(arg2),
        .in_page(4'd0), .w_page(4'd0), .out_page(4'd8), .len(len), .busy(busy[0]), .done(done[0]), .err(err[0]),
        .in_en(ie[0]), .in_addr(ia[0]), .in_dout(ip[0][5]), .w_en(we[0]), .w_addr(wa[0]), .w_dout(wp[0][5]),
        .o_en(oe[0]), .o_addr(oa[0]), .o_din(od[0]));
    seg_accel_mm u1 (.clk(clk), .rst(rst), .abort(1'b0), .start(start), .attn(attn), .arg(arg), .arg2(arg2),
        .in_page(4'd0), .w_page(4'd0), .out_page(4'd8), .len(len), .busy(busy[1]), .done(done[1]), .err(err[1]),
        .in_en(ie[1]), .in_addr(ia[1]), .in_dout(ip[1][5]), .w_en(we[1]), .w_addr(wa[1]), .w_dout(wp[1][5]),
        .o_en(oe[1]), .o_addr(oa[1]), .o_din(od[1]));
    integer i, j, k, t, bad = 0, n = 0, nb;
    always @(posedge clk) for (i = 0; i < 2; i = i + 1) begin
        ip[i][1] <= #0.1 im[ia[i][11:1]]; wp[i][1] <= #0.1 wm[wa[i][13:1]];
        for (k = 2; k < 6; k = k + 1) begin ip[i][k] <= #0.1 ip[i][k-1]; wp[i][k] <= #0.1 wp[i][k-1]; end
    end
    always @(negedge clk) if (!rst) begin
        if (oe[0] !== oe[1] || done[0] !== done[1] || (oe[0] && (oa[0] !== oa[1] || od[0] !== od[1] || ^od[0] === 1'bx))) begin
            if (bad < 6) $display("  differ: case %0d addr %h/%h rtl %h netlist %h", t, oa[0], oa[1], od[0], od[1]);
            bad = bad + 1;
        end
        if (oe[0]) n = n + 1;
    end
    function [255:0] r256(input integer d);
        for (j = 0; j < 8; j = j + 1) r256[j*32 +: 32] = $random;
    endfunction
    task go(input a, input [31:0] x, input [31:0] y, input [15:0] l);
        begin
            attn = a; arg = x; arg2 = y; len = l; nb = n;
            @(negedge clk) start = 1; @(negedge clk) start = 0;
            while (!done[0] && !err[0]) @(negedge clk);
            repeat (4) @(negedge clk);
            $display("case %0d: %0d words, %0d differences so far", t, n - nb, bad); t = t + 1;
        end
    endtask
    // a weight block: bias within +-2^18, M any 16 bits, weights random or all -128
    task weights(input integer kb, input integer blocks, input ext);
        integer b, w;
        for (b = 0; b < blocks; b = b + 1) for (w = 0; w < 6 + 32 * kb; w = w + 1) begin
            wm[b * (6 + 32 * kb) + w] = (ext && w >= 6) ? {32{8'h80}} : r256(0);
            if (w < 4) for (j = 0; j < 8; j = j + 1) wm[b * (6 + 32 * kb) + w][j*32 + 18 +: 14] = {14{wm[b * (6 + 32 * kb) + w][j*32 + 17]}};
        end
    endtask
    initial #400000 begin $display("RESULT: FAIL (timeout)"); $finish; end
    initial begin
        for (i = 0; i < 2048; i = i + 1) im[i] = r256(0);
        for (i = 0; i < 8192; i = i + 1) wm[i] = r256(0);
        t = 0;
        #200 @(negedge clk) rst = 0;
        repeat (4) @(negedge clk);
        weights(2, 2, 0);
        go(0, {8'd5, 3'd0, 5'd24, 8'd4, 8'd4}, 32'd0, 16'd24);          // 64 -> 64, S 24, zp 5
        im[0] = {32{8'h80}}; im[1] = {32{8'h80}}; im[3] = {32{8'h7F}};
        weights(2, 1, 1);
        go(0, {8'd0, 3'd0, 5'd26, 8'd2, 8'd4}, 32'd0, 16'd16);          // all weights -128: the 2^17 corner
        weights(9, 1, 0);
        go(0, {8'd0, 3'd0, 5'd25, 8'd2, 8'd18}, {1'b1, 7'd0, 8'd8, 4'd0, 4'd1, 1'b1, 1'b1, 2'd1, 4'd3}, 16'd16);   // conv 3x3 s2 p1
        // ATTN: 2 heads, 48 keys (odd block count), parameters at page 2
        for (i = 4096; i < 4096 + 32; i = i + 1) for (j = 0; j < 32; j = j + 1) wm[i][j*8 + 7] = 1'b0;   // table 0..127
        wm[4096][127:0]   = {88'd0, 8'd14, 16'd21000, 8'd15, 8'd201};    // word 0: head 0
        wm[4104][255:128] = {88'd0, 8'd13, 16'd30000, 8'd16, 8'd150};    // word 17: head 1
        go(1, {12'd0, 4'd2, 7'd0, 1'b1, 8'd3}, 32'd0, 16'd20);
        go(1, {12'd0, 4'd2, 7'd0, 1'b0, 8'd3}, 32'd0, 16'd9);
        $display("%0d output words compared, %0d differences", n, bad);
        $display("RESULT: %s", (bad == 0 && n > 100) ? "PASS" : "FAIL");
        $finish;
    end
endmodule
