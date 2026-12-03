`timescale 1ns / 1ps

// Phase 3: two engines from one start (accel_sys.v = real CU RTL + DataMover / DDR models).
//  - program 12: REQUANT on engine 0 pipelined into GELU on engine 1, 64 KB in 16 tiles
//  - program 13: two independent 32 KB halves, one per engine, computed at the same time
//  both must equal program 9 (REQUANT -> GELU through DDR) and take fewer cycles;
//  the busy counters (as PERF_* in seg_accel_regs) must show both engines busy at once
//  - errors: engine id without a lane, producer without a consumer (watchdog),
//    a failing lane aborts the other one, soft reset right after an error while
//    the DataMover is still busy (drain), then a good run
//  - two ADDs at once on the two engines (second inputs in pages 12/13 and 6/7):
//    4 LOAD jobs per tile pair fill dm_cmd's queue (found on the board: a
//    queue-full check that failed after the pointers wrapped)
// Run from sim/:
//   iverilog -g2012 -o tb tb_parallel.v accel_sys.v ../rtl/seg_accel_seq.v ../rtl/seg_accel_loopgen.v \
//     ../rtl/seg_accel_page_table.v ../rtl/seg_accel_dm_cmd.v ../rtl/seg_accel_router_b.v \
//     ../rtl/seg_accel_page_mem.v ../rtl/seg_accel_engine.v ../rtl/seg_accel_engine_mm.v ../rtl/seg_accel_mm.v ../rtl/seg_accel_dw.v ../rtl/seg_accel_gelu_lut.v && vvp tb
module tb_parallel;
    reg clk = 0, rst = 1;
    always #5 clk = ~clk;

    localparam [63:0] OUTA = 64'h2000_0000;
    localparam [31:0] RQ1 = 32'hFB020003;          // REQUANT M=3 S=2 zp=-5

    reg         start = 0, soft_reset = 0;
    reg  [31:0] prog_sel = 0, wdt_limit = 0;
    wire        busy, done_pulse, error, e0b, e1b, dmb;
    wire [31:0] err_info, cycles, cur_layer;

    accel_sys u_sys (
        .clk(clk), .periph_rst(rst), .soft_reset(soft_reset), .start(start), .prog_sel(prog_sel),
        .stop_at(32'd0), .wdt_limit(wdt_limit),
        .busy(busy), .done_pulse(done_pulse), .error(error), .err_info(err_info), .cycles(cycles),
        .cur_layer(cur_layer), .eng0_busy(e0b), .eng1_busy(e1b), .dm_busy(dmb));

    // performance counters, as seg_accel_regs v3 counts them (while busy)
    integer pc_e0, pc_e1, pc_both, pc_dm;
    always @(posedge clk) if (busy) begin
        if (e0b) pc_e0 = pc_e0 + 1;
        if (e1b) pc_e1 = pc_e1 + 1;
        if (e0b && e1b) pc_both = pc_both + 1;
        if (dmb) pc_dm = pc_dm + 1;
    end

    integer errors = 0, i, c;
    reg [127:0] w;
    reg [7:0]   got_b, v;

    function [7:0] frame_byte(input integer a); frame_byte = (a * 7 + (a >> 9) * 3) & 8'hFF; endfunction
    function [7:0] ddr_byte(input [63:0] a);
        reg [127:0] q; begin q = u_sys.ddr[u_sys.ddr_idx(a)]; ddr_byte = q[(a & 15) * 8 +: 8]; end
    endfunction

    reg  [7:0] gelu_x; wire [7:0] gelu_ref;
    seg_accel_gelu_lut u_gelu_ref (.x(gelu_x), .y(gelu_ref));
    function [7:0] sat8(input integer x); sat8 = (x > 127) ? 8'h7F : (x < -128) ? 8'h80 : x[7:0]; endfunction
    function [7:0] requant(input [7:0] x);
        integer xs; begin xs = $signed(x); requant = sat8(((xs * 3 + 2) >>> 2) - 5); end
    endfunction

    // start a run, wait for done_pulse
    task start_run(input [31:0] p);
        begin
            pc_e0 = 0; pc_e1 = 0; pc_both = 0; pc_dm = 0; u_sys.transfers = 0;
            @(negedge clk); prog_sel = p; start = 1;
            @(negedge clk); start = 0;
            while (!done_pulse) @(negedge clk);
        end
    endtask

    task run_ok(input [31:0] p);
        begin
            for (i = 0; i < 16384; i = i + 1) u_sys.ddr[32768 + i] = 128'd0;
            start_run(p);
            if (error) begin $display("FAIL prog %0d: error, err_info %h", p, err_info); errors = errors + 1; end
            repeat (5) @(negedge clk);
        end
    endtask

    task run_err(input [31:0] p, input [31:0] exp_info, input [8*48-1:0] what);
        begin
            start_run(p);
            if (!error || err_info !== exp_info) begin
                $display("FAIL %0s: error %b err_info %h, expected %h", what, error, err_info, exp_info); errors = errors + 1;
            end else $display("ok   %0s: ERR_INFO %h after %0d cycles", what, err_info, cycles);
        end
    endtask

    // REQUANT -> GELU of the 64 KB frame at out_off
    task check_rq_gelu(input [31:0] p, input integer out_off, input integer n_xfer);
        integer bad;
        begin
            bad = 0;
            for (i = 0; i < 65536; i = i + 1) begin
                gelu_x = requant(frame_byte(i)); #0.001;
                got_b = ddr_byte(OUTA + out_off + i);
                if (got_b !== gelu_ref) bad = bad + 1;
            end
            if (bad) begin $display("FAIL prog %0d: %0d of 65536 bytes wrong", p, bad); errors = errors + 1; end
            else $display("ok   prog %0d: 64 KB REQUANT -> GELU, %0d cycles, %0d DataMover transfers | eng0 %0d, eng1 %0d, both %0d, DataMover %0d",
                          p, cycles, u_sys.transfers, pc_e0, pc_e1, pc_both, pc_dm);
            if (u_sys.transfers != n_xfer) begin
                $display("FAIL prog %0d: %0d DataMover transfers, expected %0d", p, u_sys.transfers, n_xfer); errors = errors + 1;
            end
        end
    endtask

    // write a program into the descriptor RAM (as seg_load_program does)
    task put(input integer slot, input integer word, input [255:0] d);
        begin u_sys.rom[word] = d; u_sys.rom[slot] = word; end
    endtask
    function [255:0] desc_of(input integer prog, input integer layer);
        desc_of = u_sys.rom[u_sys.rom[prog][7:0] + layer];
    endfunction

    integer cyc9, cyc12, cyc13;
    reg [255:0] d;

    initial begin
        for (i = 0; i < 16384; i = i + 1) begin
            for (c = 0; c < 16; c = c + 1) w[c * 8 +: 8] = frame_byte(i * 16 + c);
            u_sys.ddr[i] = w;
        end
        repeat (4) @(negedge clk); rst = 0;

        // ---- reference: program 9 through DDR, one engine ----
        run_ok(9);  check_rq_gelu(9, 32'h10000, 64); cyc9 = cycles;
        if (pc_both != 0 || pc_e1 != 0) begin $display("FAIL prog 9 used engine 1"); errors = errors + 1; end

        // ---- program 12: engine 0 -> engine 1 pipelined through pages 4 / 5 ----
        run_ok(12); check_rq_gelu(12, 0, 32);   cyc12 = cycles;
        if (pc_e0 == 0 || pc_e1 == 0) begin $display("FAIL prog 12: an engine never ran"); errors = errors + 1; end
        if (cyc12 >= cyc9) begin $display("FAIL prog 12 not faster than prog 9"); errors = errors + 1; end

        // ---- program 13: two halves in parallel ----
        run_ok(13); check_rq_gelu(13, 0, 4);    cyc13 = cycles;
        if (pc_both < 1000) begin $display("FAIL prog 13: engines overlap only %0d cycles", pc_both); errors = errors + 1; end
        if (cyc13 >= pc_e0 + pc_e1 + 2 * 2200) begin $display("FAIL prog 13: no gain from overlap"); errors = errors + 1; end
        $display("     prog 9 (DDR chain) %0d, prog 12 (pipelined) %0d (%0d%%), prog 13 (parallel halves) %0d (%0d%%) cycles",
                 cyc9, cyc12, 100 * cyc12 / cyc9, cyc13, 100 * cyc13 / cyc9);

        // ---- errors ----
        // engine id 2 has no lane -> source 0x01 code 0x06
        d = desc_of(0, 0); d[151:148] = 4'd2;
        put(16, 8'h40, d);
        run_err(16, 32'h0100_0006, "engine id 2 (no lane)");

        // KEEP_ON_CHIP producer with no consumer: stops at tile 2 -> watchdog (layer 0)
        d = desc_of(8, 0); d[15:8] = 8'h05;                // LAST | KEEP_ON_CHIP, 16 tiles
        put(17, 8'h41, d);
        wdt_limit = 20000;
        run_err(17, 32'h0400_0004, "producer without consumer (watchdog)");
        wdt_limit = 0;
        @(negedge clk); soft_reset = 1; @(negedge clk); soft_reset = 0;   // pages 4 / 5 stay READY otherwise
        run_ok(0);
        if (!error) $display("ok   good run after the watchdog + soft reset");

        // lane 1 fails (op 0x77) while lane 0 runs a 64 KB layer: both stop, layer 1 reported
        d = desc_of(8, 0); d[15:8] = 8'h20;                // CONCURRENT, lane 0, 16 tiles
        u_sys.rom[8'h42] = d;
        d = desc_of(0, 0); d[7:0] = 8'h77; d[151:148] = 4'd1; d[147:144] = 4'd2; d[159:152] = 8'd10;
        u_sys.rom[8'h43] = d;
        u_sys.rom[18] = 8'h42;
        run_err(18, 32'h0300_0103, "lane 1 engine error aborts lane 0");
        if (busy || e0b || e1b || dmb) begin $display("FAIL not idle after abort"); errors = errors + 1; end
        run_ok(8);
        c = 0;
        for (i = 0; i < 65536; i = i + 1) begin
            gelu_x = frame_byte(i); #0.001;
            if (ddr_byte(OUTA + i) !== gelu_ref) c = c + 1;
        end
        if (c) begin $display("FAIL prog 8 after abort: %0d bytes wrong", c); errors = errors + 1; end
        else $display("ok   prog 8 bit-exact after the abort");

        // watchdog in the middle of program 8, soft reset at once (DataMover still busy), run again
        wdt_limit = 2000;
        run_err(8, 32'h0400_0004, "watchdog during program 8");
        wdt_limit = 0;
        @(negedge clk); soft_reset = 1; @(negedge clk); soft_reset = 0;
        run_ok(8);
        c = 0;
        for (i = 0; i < 65536; i = i + 1) begin
            gelu_x = frame_byte(i); #0.001;
            if (ddr_byte(OUTA + i) !== gelu_ref) c = c + 1;
        end
        if (c) begin $display("FAIL prog 8 after watchdog + immediate soft reset: %0d bytes wrong", c); errors = errors + 1; end
        else $display("ok   prog 8 bit-exact right after watchdog + soft reset (drain)");

        // two ADDs at once, ADD second inputs in pages 12/13 (lane 0) and 6/7 (lane 1, in2_page)
        d = desc_of(10, 2); d[15:8] = 8'h20; d[147:144] = 4'd0; d[151:148] = 4'd0; d[155:152] = 4'd8;
        d[159:156] = 4'd0; d[95:80] = 16'h10; d[191:160] = 32'h0; d[223:192] = 32'h0401FD02; d[255:224] = 32'h0;
        u_sys.rom[8'h48] = d;
        d[15:8] = 8'h01; d[147:144] = 4'd2; d[151:148] = 4'd1; d[155:152] = 4'd10; d[159:156] = 4'd6;
        d[95:80] = 16'h30; d[191:160] = 32'h20000; d[223:192] = 32'hF70207FB; d[255:224] = 32'h10000;
        u_sys.rom[8'h49] = d;
        u_sys.rom[19] = 8'h48;
        run_ok(19);
        c = 0;
        for (i = 0; i < 65536; i = i + 1) begin
            if (ddr_byte(OUTA + i) !== sat8((($signed(frame_byte(i)) * 2 + $signed(frame_byte(32'h10000 + i)) * -3 + 1) >>> 1) + 4)) c = c + 1;
            if (ddr_byte(OUTA + 32'h10000 + i) !== sat8((($signed(frame_byte(32'h20000 + i)) * -5 + $signed(frame_byte(32'h30000 + i)) * 7 + 2) >>> 2) - 9)) c = c + 1;
        end
        if (c) begin $display("FAIL two concurrent ADDs: %0d bytes wrong", c); errors = errors + 1; end
        else $display("ok   two ADDs at once (in2 pages 12/13 and 6/7): %0d cycles, both engines busy %0d", cycles, pc_both);

        // soft reset in the middle of a run, while the DataMover is moving a tile;
        // start again at once: dm_cmd must drain the old rows first
        @(negedge clk); prog_sel = 8; start = 1;
        @(negedge clk); start = 0;
        repeat (1500) @(negedge clk);
        if (!dmb) begin $display("FAIL DataMover idle at the soft reset"); errors = errors + 1; end
        soft_reset = 1; @(negedge clk); soft_reset = 0;
        run_ok(8);
        c = 0;
        for (i = 0; i < 65536; i = i + 1) begin
            gelu_x = frame_byte(i); #0.001;
            if (ddr_byte(OUTA + i) !== gelu_ref) c = c + 1;
        end
        if (c) begin $display("FAIL prog 8 after soft reset mid-transfer: %0d bytes wrong", c); errors = errors + 1; end
        else $display("ok   prog 8 bit-exact after a soft reset in the middle of a transfer (drain)");

        errors = errors + u_sys.fmt_errors;
        if (errors) $display("RESULT: FAIL (%0d errors)", errors);
        else        $display("RESULT: PASS");
        $finish;
    end

    initial begin #20000000; $display("RESULT: FAIL (timeout) seq=%0d", u_sys.u_seq.state); $finish; end
endmodule
