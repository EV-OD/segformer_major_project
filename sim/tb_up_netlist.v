// Synthesised netlist of seg_accel_up against the RTL, same random tiles (UPADD and UPSAMPLE).
// Vivado simulator (UNISIM models): scripts/check_up_netlist.sh
`timescale 1ns / 1ps
module tb_up_netlist;
    reg clk = 0; always #3.5 clk = ~clk;
    reg rst = 1, start = 0, add = 0;
    reg [1:0] lf; reg [31:0] arg = 0, arg2 = 0; reg [15:0] len = 0;
    reg [127:0] mem [0:4095], bm [0:4095];
    wire [1:0] busy, done, err, ie, we, oe;
    wire [15:0] ia [0:1], wa [0:1], oa [0:1];
    wire [127:0] od [0:1];
    reg [127:0] ip [0:1][1:5], wp [0:1][1:5];
    seg_accel_up_rtl u0 (.clk(clk), .rst(rst), .abort(1'b0), .start(start), .add(add), .arg(arg), .arg2(arg2),
        .in_page(4'd0), .in2_page(4'd1), .out_page(4'd2), .len(len), .busy(busy[0]), .done(done[0]), .err(err[0]),
        .in_en(ie[0]), .in_addr(ia[0]), .in_dout(ip[0][5]), .w_en(we[0]), .w_addr(wa[0]), .w_dout(wp[0][5]),
        .o_en(oe[0]), .o_addr(oa[0]), .o_din(od[0]));
    seg_accel_up u1 (.clk(clk), .rst(rst), .abort(1'b0), .start(start), .add(add), .arg(arg), .arg2(arg2),
        .in_page(4'd0), .in2_page(4'd1), .out_page(4'd2), .len(len), .busy(busy[1]), .done(done[1]), .err(err[1]),
        .in_en(ie[1]), .in_addr(ia[1]), .in_dout(ip[1][5]), .w_en(we[1]), .w_addr(wa[1]), .w_dout(wp[1][5]),
        .o_en(oe[1]), .o_addr(oa[1]), .o_din(od[1]));
    integer i, k, t, bad = 0, n = 0;
    always @(posedge clk) for (i = 0; i < 2; i = i + 1) begin
        ip[i][1] <= #0.1 mem[ia[i][11:0]]; wp[i][1] <= #0.1 bm[wa[i][11:0]];
        for (k = 2; k < 6; k = k + 1) begin ip[i][k] <= #0.1 ip[i][k-1]; wp[i][k] <= #0.1 wp[i][k-1]; end
    end
    always @(negedge clk) if (!rst) begin
        if (oe[0] !== oe[1] || done[0] !== done[1] || (oe[0] && (oa[0] !== oa[1] || od[0] !== od[1]))) begin
            if (bad < 5) $display("  differ: t %0d word %0d rtl %h netlist %h", t, oa[0], od[0], od[1]);
            bad = bad + 1;
        end
        if (oe[0]) n = n + 1;
    end
    initial #2000000 begin $display("RESULT: FAIL (timeout)"); $finish; end
    initial begin
        for (i = 0; i < 4096; i = i + 1) begin
            mem[i] = {$random, $random, $random, $random}; bm[i] = {$random, $random, $random, $random};
        end
        #200 @(negedge clk) rst = 0;
        repeat (4) @(negedge clk);
        for (t = 0; t < 24; t = t + 1) begin
            add = (t % 4) != 3;
            // W 8, n 2, H 8, oy0 = 0; f = 2 for UPADD, else 2 / 4 / 8
            lf = add ? 1 : 1 + (t / 4) % 3;
            arg = {10'd0, 8'd7, 8'd8, 4'd1, lf};
            arg2 = {10'd0, t[0], 5'd2 + t[4:0] % 5'd7, 16'd0} | ($random & 32'hFFFF);
            len = 16'd4;
            start = 1; @(negedge clk) start = 0;
            while (!done[0]) @(negedge clk);
            repeat (3) @(negedge clk);
        end
        $display("%0d output words compared, %0d differences", n, bad);
        $display("RESULT: %s", (bad == 0 && n > 1000) ? "PASS" : "FAIL");
        $finish;
    end
endmodule
