`timescale 1ns / 1ps

// Self-checking testbench for the Layer Sequencer with a 2-cycle-latency ROM
// (same as the desc_rom Block Memory Generator) and two stub lanes (loop_gen):
// dispatch by the descriptor's engine field, CONCURRENT overlap, barriers.
// Run from sim/: iverilog -g2012 -o tb tb_seg_accel_seq.v ../rtl/seg_accel_seq.v && vvp tb
module tb_seg_accel_seq;
    reg clk = 0, rst = 1;
    always #5 clk = ~clk;

    reg         start = 0;
    reg  [31:0] prog_sel = 0, stop_at = 0;
    wire        rom_en;
    wire [7:0]  rom_addr;
    wire [255:0] desc;
    wire        lg_start, lg1_start, lg_abort, busy, done, error, stopped, done_pulse;
    wire [31:0] cur_layer, cycles, err_info;

    // ROM model: address and output registered (Primitives Output Register on)
    reg [255:0] mem [0:255];
    reg [255:0] rom_q1, rom_dout;
    initial $readmemh("../rtl/mem/desc_rom.mem", mem);
    always @(posedge clk) if (rom_en) begin rom_q1 <= mem[rom_addr]; rom_dout <= rom_q1; end

    // stub lanes: done 20 cycles after each start
    reg [4:0] lg_cnt = 0, lg1_cnt = 0;
    reg       lg_done = 0, lg1_done = 0;
    integer   layers_run = 0, lane1_runs = 0, both_cycles = 0;
    always @(posedge clk) begin
        lg_done <= 0; lg1_done <= 0;
        if (lg_start) begin lg_cnt <= 20; layers_run <= layers_run + 1; end
        else if (lg_cnt != 0) begin lg_cnt <= lg_cnt - 1; if (lg_cnt == 1) lg_done <= 1; end
        if (lg1_start) begin lg1_cnt <= 20; layers_run <= layers_run + 1; lane1_runs <= lane1_runs + 1; end
        else if (lg1_cnt != 0) begin lg1_cnt <= lg1_cnt - 1; if (lg1_cnt == 1) lg1_done <= 1; end
        if (lg_cnt != 0 && lg1_cnt != 0) both_cycles <= both_cycles + 1;
    end

    seg_accel_seq dut (
        .clk(clk), .rst(rst), .start(start), .prog_sel(prog_sel), .stop_at(stop_at),
        .rom_en(rom_en), .rom_addr(rom_addr), .rom_dout(rom_dout),
        .desc(desc), .lg_abort(lg_abort),
        .lg_start(lg_start), .lg_done(lg_done), .lg_err(1'b0), .lg_err_code(8'd0), .lg_err_src(8'd0),
        .lg1_start(lg1_start), .lg1_done(lg1_done), .lg1_err(1'b0), .lg1_err_code(8'd0), .lg1_err_src(8'd0),
        .dm_busy(1'b0),
        .busy(busy), .done(done), .error(error), .stopped(stopped), .done_pulse(done_pulse),
        .cur_layer(cur_layer), .cycles(cycles), .err_info(err_info));

    integer errors = 0;

    task run(input [31:0] p, input [31:0] s, input integer exp_layers, input exp_err, input exp_stop);
        begin
            layers_run = 0; lane1_runs = 0; both_cycles = 0;
            @(negedge clk); prog_sel = p; stop_at = s; start = 1;
            @(negedge clk); start = 0;
            while (!done_pulse) @(negedge clk);
            if (layers_run !== exp_layers || error !== exp_err || stopped !== exp_stop || busy !== 1'b0) begin
                $display("FAIL prog %0d stop_at %0d: layers=%0d err=%b stopped=%b busy=%b err_info=%h",
                         p, s, layers_run, error, stopped, busy, err_info);
                errors = errors + 1;
            end else
                $display("ok   prog %0d stop_at %0d: layers=%0d (lane 1: %0d, both busy %0d cycles) err=%b stopped=%b cur_layer=%0d err_info=%h",
                         p, s, layers_run, lane1_runs, both_cycles, error, stopped, cur_layer, err_info);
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
        if (err_info !== 32'h0100_0001) begin $display("FAIL err_info %h", err_info); errors = errors + 1; end
        // phase 3: program 13 = lanes 0, 1, 0, 1 with CONCURRENT -> lanes overlap
        run(13, 0, 4, 0, 0);
        if (lane1_runs !== 2 || both_cycles < 30) begin $display("FAIL prog 13 dispatch"); errors = errors + 1; end
        // program 9: no CONCURRENT -> one layer at a time, lane 0 only
        run(9, 0, 2, 0, 0);
        if (lane1_runs !== 0 || both_cycles !== 0) begin $display("FAIL prog 9 dispatch"); errors = errors + 1; end
        // program 12 with STOP_AT = 1: stops after layer 1 (lane 0) only
        run(12, 1, 1, 0, 1);
        // slot 0x10: engine 3 does not exist -> source 0x01 code 0x06
        mem[16] = 8'h40; mem[8'h40] = mem[mem[0][7:0]]; mem[8'h40][151:148] = 4'd3;
        run(16, 0, 0, 1, 0);
        if (err_info !== 32'h0100_0006) begin $display("FAIL err_info %h", err_info); errors = errors + 1; end
        if (errors) $display("RESULT: FAIL (%0d errors)", errors);
        else        $display("RESULT: PASS");
        $finish;
    end

    initial begin #100000; $display("RESULT: FAIL (timeout)"); $finish; end
endmodule
