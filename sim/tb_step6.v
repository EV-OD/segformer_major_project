`timescale 1ns / 1ps

// Integration test of the whole CU (phases 1-2 programs 0-11) on the phase 3
// hardware: accel_sys.v = real RTL (layer_seq, two loop_gen lanes, page_table,
// dm_cmd, router_b crossbar, page_mem, two engines) + DataMover / DDR models.
// Every program here uses engine 0 only and no CONCURRENT flag, so it must
// behave exactly as before phase 3.
// Run from sim/:
//   iverilog -g2012 -o tb tb_step6.v accel_sys.v ../rtl/seg_accel_seq.v ../rtl/seg_accel_loopgen.v \
//     ../rtl/seg_accel_page_table.v ../rtl/seg_accel_dm_cmd.v ../rtl/seg_accel_router_b.v \
//     ../rtl/seg_accel_page_mem.v ../rtl/seg_accel_engine.v ../rtl/seg_accel_engine_mm.v ../rtl/seg_accel_mm.v ../rtl/seg_accel_dw.v ../rtl/seg_accel_gelu_lut.v && vvp tb
module tb_step6;
    reg clk = 0, rst = 1;
    always #5 clk = ~clk;

    localparam [63:0] FRAME = 64'h1000_0000, OUTA = 64'h2000_0000;

    reg         start = 0;
    reg  [31:0] prog_sel = 0;
    wire        busy, done_pulse, error, e0b, e1b, dmb;
    wire [31:0] err_info, cycles, cur_layer;

    accel_sys u_sys (
        .clk(clk), .periph_rst(rst), .soft_reset(1'b0), .start(start), .prog_sel(prog_sel),
        .stop_at(32'd0), .wdt_limit(32'd0),
        .busy(busy), .done_pulse(done_pulse), .error(error), .err_info(err_info), .cycles(cycles),
        .cur_layer(cur_layer), .eng0_busy(e0b), .eng1_busy(e1b), .dm_busy(dmb));

    reg [127:0] w;

    // ---------------- tests ----------------
    integer errors = 0, i, r, c;
    reg [7:0] exp_b, got_b;

    function [7:0] frame_byte(input integer a); frame_byte = (a * 7 + (a >> 9) * 3) & 8'hFF; endfunction
    function [7:0] ddr_byte(input [63:0] a);
        reg [127:0] q; begin q = u_sys.ddr[u_sys.ddr_idx(a)]; ddr_byte = q[(a & 15) * 8 +: 8]; end
    endfunction

    integer done_cnt = 0;
    always @(posedge clk) if (done_pulse) done_cnt = done_cnt + 1;

    task run(input [31:0] p);
        integer d0;
        begin
            u_sys.transfers = 0;
            for (i = 0; i < 16384; i = i + 1) u_sys.ddr[32768 + i] = 128'd0;   // clear output area (256 KB)
            d0 = done_cnt;
            @(negedge clk); prog_sel = p; start = 1;
            @(negedge clk); start = 0;
            while (!done_pulse) @(negedge clk);
            repeat (20) @(negedge clk);
            if (error) begin $display("FAIL prog %0d error err_info=%h", p, err_info); errors = errors + 1; end
            if (done_cnt - d0 != 1) begin $display("FAIL prog %0d: %0d done pulses", p, done_cnt - d0); errors = errors + 1; end
        end
    endtask

    task expect_transfers(input [31:0] p, input integer n_exp);
        begin
            if (u_sys.transfers != n_exp) begin
                $display("FAIL prog %0d: %0d DataMover transfers, expected %0d", p, u_sys.transfers, n_exp); errors = errors + 1;
            end
        end
    endtask

    // reference model of the element-wise engine ops
    reg  [7:0] gelu_x; wire [7:0] gelu_ref;
    seg_accel_gelu_lut u_gelu_ref (.x(gelu_x), .y(gelu_ref));

    function [7:0] sat8(input integer v);
        sat8 = (v > 127) ? 8'h7F : (v < -128) ? 8'h80 : v[7:0];
    endfunction

    task ref_op(input [7:0] op, input [31:0] arg, input [7:0] x, output [7:0] y);
        integer xs, m, sh, zp, rnd;
        begin
            xs = $signed(x);
            m = $signed(arg[15:0]); sh = arg[20:16]; zp = $signed(arg[31:24]);
            rnd = (sh == 0) ? 0 : (1 << (sh - 1));
            case (op)
                8'h10: y = x[7] ? 8'h00 : x;
                8'h11: begin gelu_x = x; #0.001; y = gelu_ref; end
                8'h12: y = sat8(((xs * m + rnd) >>> sh) + zp);
                default: y = x;
            endcase
        end
    endtask

    task check_bytes(input [31:0] p, input integer rows, input integer row_len, input integer in_stride, input integer in_off, input integer out_off);
        begin check_op(p, rows, row_len, in_stride, in_off, out_off, 8'hF0, 32'd0); end
    endtask

    task check_op(input [31:0] p, input integer rows, input integer row_len, input integer in_stride, input integer in_off, input integer out_off,
                  input [7:0] op, input [31:0] arg);
        integer bad;
        begin
            bad = 0;
            for (r = 0; r < rows; r = r + 1)
                for (c = 0; c < row_len; c = c + 1) begin
                    ref_op(op, arg, frame_byte(in_off + r * in_stride + c), exp_b);
                    got_b = ddr_byte(OUTA + out_off + r * row_len + c);
                    if (exp_b !== got_b) bad = bad + 1;
                end
            if (bad) begin $display("FAIL prog %0d op %h: %0d bytes wrong", p, op, bad); errors = errors + 1; end
            else $display("ok   prog %0d op %h: %0d x %0d bytes (in stride %0d), %0d DataMover row transfers, %0d cycles",
                          p, op, rows, row_len, in_stride, u_sys.transfers, cycles);
        end
    endtask

    // output = ops applied in sequence to the input, same byte position (contiguous layouts)
    task check_chain(input [31:0] p, input integer nbytes, input integer out_off, input integer nops,
                     input [7:0] op1, input [31:0] arg1, input [7:0] op2, input [31:0] arg2,
                     input [7:0] op3, input [31:0] arg3);
        integer bad;
        reg [7:0] v;
        begin
            bad = 0;
            for (i = 0; i < nbytes; i = i + 1) begin
                v = frame_byte(i);
                if (nops > 0) ref_op(op1, arg1, v, v);
                if (nops > 1) ref_op(op2, arg2, v, v);
                if (nops > 2) ref_op(op3, arg3, v, v);
                got_b = ddr_byte(OUTA + out_off + i);
                if (v !== got_b) bad = bad + 1;
            end
            if (bad) begin $display("FAIL prog %0d: %0d of %0d bytes wrong", p, bad, nbytes); errors = errors + 1; end
            else $display("ok   prog %0d: %0d bytes, %0d op(s) chained, %0d DataMover transfers, %0d cycles",
                          p, nbytes, nops, u_sys.transfers, cycles);
        end
    endtask

    // program 10: y = sat8(GELU(REQUANT(x)) + x) at OUT + 0x20000
    task check_residual(input [31:0] p);
        integer bad, sum;
        reg [7:0] v, x;
        begin
            bad = 0;
            for (i = 0; i < 65536; i = i + 1) begin
                x = frame_byte(i);
                ref_op(8'h12, RQ1, x, v);
                ref_op(8'h11, 0, v, v);
                sum = $signed(v) + $signed(x);
                v = sat8(sum);
                got_b = ddr_byte(OUTA + 32'h20000 + i);
                if (v !== got_b) bad = bad + 1;
            end
            if (bad) begin $display("FAIL prog %0d residual: %0d of 65536 bytes wrong", p, bad); errors = errors + 1; end
            else $display("ok   prog %0d: residual x + GELU(REQUANT(x)) on 64 KB, %0d DataMover transfers, %0d cycles",
                          p, u_sys.transfers, cycles);
        end
    endtask

    // program 11: class index of the largest channel (first wins on ties), 1 byte per pixel at OUT + 0
    task check_argmax(input [31:0] p, input integer pixels, input integer C);
        integer bad, px, ch, best, bi;
        begin
            bad = 0;
            for (px = 0; px < pixels; px = px + 1) begin
                best = -129; bi = 0;
                for (ch = 0; ch < C; ch = ch + 1)
                    if ($signed(frame_byte(px * C + ch)) > best) begin best = $signed(frame_byte(px * C + ch)); bi = ch; end
                got_b = ddr_byte(OUTA + px);
                if (got_b !== bi[7:0]) begin
                    if (bad < 3) $display("     px %0d: got %0d exp %0d", px, got_b, bi);
                    bad = bad + 1;
                end
            end
            if (bad) begin $display("FAIL prog %0d argmax: %0d of %0d pixels wrong", p, bad, pixels); errors = errors + 1; end
            else $display("ok   prog %0d: ARGMAX over %0d classes, %0d pixels, %0d DataMover transfers, %0d cycles",
                          p, C, pixels, u_sys.transfers, cycles);
        end
    endtask

    localparam [31:0] RQ1 = 32'hFB020003;     // REQUANT M=3 S=2 zp=-5
    localparam [31:0] RQ2 = 32'h03010002;     // REQUANT M=2 S=1 zp=3
    integer cyc4, cyc8;

    initial begin
        // input frame: 512 x 512 bytes of a known pattern at FRAME
        for (i = 0; i < 16384; i = i + 1) begin
            for (c = 0; c < 16; c = c + 1) w[c * 8 +: 8] = frame_byte(i * 16 + c);
            u_sys.ddr[i] = w;
        end
        repeat (4) @(negedge clk); rst = 0;

        run(0); check_bytes(0, 16, 256, 256, 0, 0);                 // one 4 KB page
        expect_transfers(0, 3);                                     // contiguous rows -> 2 LOAD halves (phase 8.1) + 1 STORE command
        run(1); check_bytes(1, 32, 256, 256, 0, 0);                 // two layers, pages 0/1 -> 8/9
        run(2); check_bytes(2, 128, 512, 512, 0, 0);                // 128 x 512 in 16 tiles of 64 x 64
        expect_transfers(2, 2 * 16 * 64);                           // strided: one command pair per 64 B row
        run(3); check_op(3, 16, 256, 256, 0, 0, 8'h10, 32'd0);      // RELU
        run(4); check_op(4, 16, 256, 256, 0, 0, 8'h11, 32'd0);      // GELU (Q4.4 LUT)
        cyc4 = cycles;
        run(5); check_op(5, 16, 256, 256, 0, 0, 8'h12, RQ1);        // REQUANT m=3 s=2 zp=-5
        // phase 1: chaining and multi-tile layers
        run(6); check_chain(6, 4096, 0, 3, 8'h12, RQ1, 8'h11, 0, 8'h12, RQ2);   // fused on-chip
        expect_transfers(6, 3);                                     // 1 LOAD (two halves) + 1 STORE for three ops
        run(7); check_chain(7, 4096, 32'h1000, 2, 8'h10, 0, 8'h11, 0, 8'h00, 0); // RELU -> GELU through DDR
        expect_transfers(7, 6);
        run(8); check_chain(8, 65536, 0, 1, 8'h11, 0, 8'h00, 0, 8'h00, 0);       // 64 KB GELU, 16 tiles
        expect_transfers(8, 48);
        cyc8 = cycles;
        run(9); check_chain(9, 65536, 32'h10000, 2, 8'h12, RQ1, 8'h11, 0, 8'h00, 0); // 64 KB REQUANT -> GELU
        expect_transfers(9, 96);
        // phase 2: residual block and ARGMAX
        run(10); check_residual(10);
        expect_transfers(10, 16 * 3 * 3 + 16 * 2);                  // 3 layers x 16 tiles x (LOAD halves + STORE), + 16 second-input LOADs
        run(11); check_argmax(11, 32 * 32, 32);
        expect_transfers(11, 24);                                   // 8 tiles x (LOAD halves + STORE)
        $display("     overlap: 64 KB GELU in one start = %0d cycles; 16 separate 4 KB runs = %0d cycles (%0d%%)",
                 cyc8, 16 * cyc4, (100 * cyc8) / (16 * cyc4));
        if (cyc8 >= 16 * cyc4) begin $display("FAIL no overlap gain"); errors = errors + 1; end

        errors = errors + u_sys.fmt_errors;
        if (errors) $display("RESULT: FAIL (%0d errors)", errors);
        else        $display("RESULT: PASS");
        $finish;
    end

    initial begin #20000000; $display("RESULT: FAIL (timeout) state seq=%0d", u_sys.u_seq.state); $finish; end
endmodule
