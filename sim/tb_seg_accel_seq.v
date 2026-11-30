`timescale 1ns / 1ps

// Self-checking testbench for the Layer Sequencer with a 2-cycle-latency ROM
// (same as the desc_rom Block Memory Generator) and a stub Loop Generator.
// Run from sim/: iverilog -g2012 -o tb tb_seg_accel_seq.v ../rtl/seg_accel_seq.v && vvp tb
module tb_seg_accel_seq;
    reg clk = 0, rst = 1;
    always #5 clk = ~clk;

    reg         start = 0;
    reg  [31:0] prog_sel = 0, stop_at = 0;
    wire        rom_en;
    wire [7:0]  rom_addr;
    wire [255:0] desc;
    wire        lg_start, busy, done, error, stopped, done_pulse;
    wire [31:0] cur_layer, cycles, err_info;

    // ROM model: address and output registered (Primitives Output Register on)
    reg [255:0] mem [0:255];
    reg [255:0] rom_q1, rom_dout;
    initial $readmemh("../rtl/mem/desc_rom.mem", mem);
    always @(posedge clk) if (rom_en) begin rom_q1 <= mem[rom_addr]; rom_dout <= rom_q1; end

    // stub Loop Generator: done 5 cycles after each lg_start
    reg [3:0] lg_cnt = 0;
    reg       lg_done = 0;
    integer   layers_run = 0;
    always @(posedge clk) begin
        lg_done <= 0;
        if (lg_start) begin lg_cnt <= 5; layers_run <= layers_run + 1; end
        else if (lg_cnt != 0) begin lg_cnt <= lg_cnt - 1; if (lg_cnt == 1) lg_done <= 1; end
    end

    seg_accel_seq dut (
        .clk(clk), .rst(rst), .start(start), .prog_sel(prog_sel), .stop_at(stop_at),
        .rom_en(rom_en), .rom_addr(rom_addr), .rom_dout(rom_dout),
        .desc(desc), .lg_start(lg_start), .lg_done(lg_done), .lg_err(1'b0),
        .lg_err_code(8'd0), .lg_err_src(8'd0),
        .busy(busy), .done(done), .error(error), .stopped(stopped), .done_pulse(done_pulse),
        .cur_layer(cur_layer), .cycles(cycles), .err_info(err_info));

    integer errors = 0;

    task run(input [31:0] p, input [31:0] s, input integer exp_layers, input exp_err, input exp_stop);
        begin
            layers_run = 0;
            @(negedge clk); prog_sel = p; stop_at = s; start = 1;
            @(negedge clk); start = 0;
            while (!done_pulse) @(negedge clk);
            if (layers_run !== exp_layers || error !== exp_err || stopped !== exp_stop || busy !== 1'b0) begin
                $display("FAIL prog %0d stop_at %0d: layers=%0d err=%b stopped=%b busy=%b err_info=%h",
                         p, s, layers_run, error, stopped, busy, err_info);
                errors = errors + 1;
            end else
                $display("ok   prog %0d stop_at %0d: layers=%0d err=%b stopped=%b cur_layer=%0d err_info=%h",
                         p, s, layers_run, error, stopped, cur_layer, err_info);
            repeat (3) @(negedge clk);
        end
    endtask

    initial begin
        repeat (3) @(negedge clk); rst = 0;
        run(0, 0, 1, 0, 0);    // program 0: one TEST_COPY layer
        if (desc[7:0] !== 8'hF0) begin $display("FAIL desc type %h", desc[7:0]); errors = errors + 1; end
        run(1, 0, 2, 0, 0);    // program 1: two layers
        run(1, 1, 1, 0, 1);    // STOP_AT = 1 stops after the first layer
        run(14, 0, 0, 1, 0);   // empty program slot 0xE -> empty-descriptor error
        if (errors) $display("RESULT: FAIL (%0d errors)", errors);
        else        $display("RESULT: PASS");
        $finish;
    end

    initial begin #100000; $display("RESULT: FAIL (timeout)"); $finish; end
endmodule
