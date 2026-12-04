`timescale 1ns / 1ps

// Phase 5.2: LAYERNORM (op 0x16) and LUT (op 0x17) on engine 0, through the
// whole CU (accel_sys.v), against scripts/int_ops.py (cases in
// scripts/p52_vectors.py: random shapes C = 16 / 32 / 160 / 256, a random
// table, SegFormer-B0 stage-1 ln1 / GELU, and ln2 pipelined into FC1 on engine 1).
// Then: every case again in reverse order (parameters reloaded per layer), a
// LAYERNORM with C = 272 (bad descriptor) and a LAYERNORM sent to engine 1
// (engine error).
// Phase 5.3 runs the same bench on the ATTN cases (scripts/p53_vectors.py --sim):
//   vvp tb +dir=p53_vectors     (then the error cases are ATTN ones: keys = 272, a
//   KEEP_ON_CHIP ATTN, ATTN on engine 0)
// Run from sim/:
//   ../.venv/bin/python ../scripts/p52_vectors.py --sim
//   iverilog -g2012 -o tb tb_p52.v accel_sys.v ../rtl/seg_accel_seq.v ../rtl/seg_accel_loopgen.v \
//     ../rtl/seg_accel_page_table.v ../rtl/seg_accel_dm_cmd.v ../rtl/seg_accel_router_b.v \
//     ../rtl/seg_accel_page_mem.v ../rtl/seg_accel_engine.v ../rtl/seg_accel_engine_mm.v \
//     ../rtl/seg_accel_mm.v ../rtl/seg_accel_dw.v ../rtl/seg_accel_gelu_lut.v \
//     ../rtl/seg_accel_ln.v ../rtl/seg_accel_rsqrt_rom.v && vvp tb
module tb_p52;
    reg clk = 0, rst = 1;
    always #5 clk = ~clk;

    localparam integer WBASE_W = 16384;            // WEIGHT_BASE = FRAME + 256 KB
    localparam integer OUT_W   = 32768;

    reg         start = 0;
    reg  [31:0] prog_sel = 0;
    wire        busy, done_pulse, error, e0b, e1b, dmb;
    wire [31:0] err_info, cycles, cur_layer;

    accel_sys u_sys (
        .clk(clk), .periph_rst(rst), .soft_reset(1'b0), .start(start), .prog_sel(prog_sel),
        .stop_at(32'd0), .wdt_limit(32'd0),
        .busy(busy), .done_pulse(done_pulse), .error(error), .err_info(err_info), .cycles(cycles),
        .cur_layer(cur_layer), .eng0_busy(e0b), .eng1_busy(e1b), .dm_busy(dmb));

    integer pc_e0, pc_both;
    always @(posedge clk) if (busy) begin
        if (e0b) pc_e0 = pc_e0 + 1;
        if (e0b && e1b) pc_both = pc_both + 1;
    end

    reg [127:0] vx [0:16383];
    reg [127:0] vw [0:16383];
    reg [127:0] vy [0:32767];
    reg [255:0] vd [0:3];
    reg [7:0]   names [0:15];
    integer     nx [0:15], nw [0:15], ny [0:15], nd [0:15];
    integer     ncase, errors = 0, i, f, r;
    reg         run_err;
    reg [8*48-1:0] fname;
    reg [8*16-1:0] vdir;
    reg            p53, p54;

    task run(input [31:0] p);
        begin
            pc_e0 = 0; pc_both = 0;
            @(negedge clk); prog_sel = p; start = 1;
            @(negedge clk); start = 0;
            while (!done_pulse) @(negedge clk);
            run_err = error;
            repeat (5) @(negedge clk);
        end
    endtask

    task do_case(input integer c);
        integer bad;
        reg [7:0] nm;
        begin
            nm = names[c];
            for (i = 0; i < 16384; i = i + 1) vx[i] = 128'bx;
            for (i = 0; i < 32768; i = i + 1) vy[i] = 128'bx;
            for (i = 0; i < 16384; i = i + 1) vw[i] = 128'bx;
            $sformat(fname, "%0s/%s_x.mem", vdir, nm); $readmemh(fname, vx);
            $sformat(fname, "%0s/%s_w.mem", vdir, nm); $readmemh(fname, vw);
            $sformat(fname, "%0s/%s_y.mem", vdir, nm); $readmemh(fname, vy);
            $sformat(fname, "%0s/%s_d.mem", vdir, nm); $readmemh(fname, vd);
            for (i = 0; i < 16384; i = i + 1) u_sys.ddr[i] = (i < nx[c]) ? vx[i] : 128'd0;
            for (i = 0; i < 16384; i = i + 1) u_sys.ddr[WBASE_W + i] = (i < nw[c]) ? vw[i] : 128'd0;
            for (i = 0; i < 32768; i = i + 1) u_sys.ddr[OUT_W + i] = {16{8'hA5}};
            for (i = 0; i < nd[c]; i = i + 1) u_sys.rom[8'h40 + i] = vd[i];
            u_sys.rom[16] = 8'h40;
            run(16);
            bad = 0;
            for (i = 0; i < ny[c]; i = i + 1)
                if (u_sys.ddr[OUT_W + i] !== vy[i]) begin
                    if (bad < 3) $display("     word %0d: got %h exp %h", i, u_sys.ddr[OUT_W + i], vy[i]);
                    bad = bad + 1;
                end
            if (ny[c] < 32768 && u_sys.ddr[OUT_W + ny[c]] !== {16{8'hA5}}) begin $display("     wrote past the output"); bad = bad + 1; end
            if (run_err || bad) begin
                $display("FAIL case %s: error %b err_info %h, %0d of %0d words wrong", nm, run_err, err_info, bad, ny[c]);
                $sformat(fname, "%0s/%s_got.mem", vdir, nm); $writememh(fname, u_sys.ddr, OUT_W, OUT_W + ny[c] + 15);
                errors = errors + 1;
            end else
                $display("ok   case %s: %0d words in, %0d out, %0d cycles (%0d.%02d words / cycle), engine 0 busy %0d, both %0d",
                         nm, nx[c], ny[c], cycles, nx[c] / cycles, (nx[c] * 100 / cycles) % 100, pc_e0, pc_both);
        end
    endtask

    reg [255:0] dbad;
    initial begin
        repeat (4) @(negedge clk); rst = 0;
        if (!$value$plusargs("dir=%s", vdir)) vdir = "p52_vectors";
        p53 = (vdir == "p53_vectors");
        p54 = (vdir == "p54_vectors");
        $sformat(fname, "%0s/list.txt", vdir);
        f = $fopen(fname, "r");
        if (f == 0) begin $display("RESULT: FAIL (run scripts/p52_vectors.py / p53_vectors.py --sim first)"); $finish; end
        ncase = 0;
        while (!$feof(f)) begin
            r = $fscanf(f, "%c %d %d %d %d\n", names[ncase], nx[ncase], nw[ncase], ny[ncase], nd[ncase]);
            if (r == 5) ncase = ncase + 1;
        end
        $fclose(f);

        for (r = 0; r < ncase; r = r + 1) do_case(r);
        $display("-- again in reverse order (each layer reloads its parameters)");
        for (r = ncase - 1; r >= 0; r = r - 1) do_case(r);

        if (p54) begin
            // CONV with K != k*k*C, UPSAMPLE with f = 3: bad descriptor; CONV on engine 0: engine error
            $sformat(fname, "%0s/a_d.mem", vdir); $readmemh(fname, vd);
            dbad = vd[0]; dbad[63:48] = 16'd160;
            u_sys.rom[8'h40] = dbad; u_sys.rom[16] = 8'h40;
            run(16);
            if (!run_err || err_info !== 32'h0400_0005) begin $display("FAIL CONV with K != k*k*C: %h", err_info); errors = errors + 1; end
            else $display("ok   CONV with K != k*k*C -> ERR_INFO %h", err_info);
            $sformat(fname, "%0s/u_d.mem", vdir); $readmemh(fname, vd);
            dbad = vd[0]; dbad[87:80] = 8'd3;
            u_sys.rom[8'h40] = dbad;
            run(16);
            if (!run_err || err_info !== 32'h0400_0005) begin $display("FAIL UPSAMPLE x3: %h", err_info); errors = errors + 1; end
            else $display("ok   UPSAMPLE x3 -> ERR_INFO %h", err_info);
            dbad = vd[0]; dbad[151:148] = 4'd1;
            u_sys.rom[8'h40] = dbad;
            run(16);
            if (!run_err || err_info !== 32'h0300_0003) begin $display("FAIL UPSAMPLE on engine 1: %h", err_info); errors = errors + 1; end
            else $display("ok   UPSAMPLE on engine 1 -> ERR_INFO %h", err_info);
        end else if (p53) begin
            // ATTN with 272 keys, ATTN with KEEP_ON_CHIP: bad descriptor; ATTN on engine 0: engine error
            $sformat(fname, "%0s/a_d.mem", vdir); $readmemh(fname, vd);
            dbad = vd[0]; dbad[143:128] = 272;
            u_sys.rom[8'h40] = dbad; u_sys.rom[16] = 8'h40;
            run(16);
            if (!run_err || err_info !== 32'h0400_0005) begin $display("FAIL ATTN with 272 keys: %h", err_info); errors = errors + 1; end
            else $display("ok   ATTN with 272 keys -> ERR_INFO %h", err_info);
            dbad = vd[0]; dbad[10] = 1'b1;
            u_sys.rom[8'h40] = dbad;
            run(16);
            if (!run_err || err_info !== 32'h0400_0005) begin $display("FAIL ATTN KEEP_ON_CHIP: %h", err_info); errors = errors + 1; end
            else $display("ok   ATTN with KEEP_ON_CHIP -> ERR_INFO %h", err_info);
            dbad = vd[0]; dbad[151:148] = 4'd0;
            u_sys.rom[8'h40] = dbad;
            run(16);
            if (!run_err || err_info !== 32'h0300_0003) begin $display("FAIL ATTN on engine 0: %h", err_info); errors = errors + 1; end
            else $display("ok   ATTN on engine 0 -> ERR_INFO %h", err_info);
        end else begin
        // LAYERNORM with C = 272 (> 16 words per token): bad descriptor
        dbad = u_sys.rom[8'h40];
        dbad = 0; dbad[7:0] = 8'h16; dbad[15:8] = 8'h01; dbad[31:16] = 4; dbad[47:32] = 4;
        dbad[63:48] = 272; dbad[79:64] = 272; dbad[111:96] = 1; dbad[127:112] = 4; dbad[143:128] = 272;
        dbad[155:152] = 4;
        u_sys.rom[8'h40] = dbad; u_sys.rom[16] = 8'h40;
        run(16);
        if (!run_err || err_info !== 32'h0400_0005) begin $display("FAIL LAYERNORM C = 272: %h", err_info); errors = errors + 1; end
        else $display("ok   LAYERNORM with C = 272 -> ERR_INFO %h", err_info);

        // LAYERNORM on engine 1 (no LayerNorm unit there): engine error
        dbad[63:48] = 32; dbad[79:64] = 32; dbad[143:128] = 32; dbad[151:148] = 4'd1;
        u_sys.rom[8'h40] = dbad;
        run(16);
        if (!run_err || err_info !== 32'h0300_0003) begin $display("FAIL LAYERNORM on engine 1: %h", err_info); errors = errors + 1; end
        else $display("ok   LAYERNORM on engine 1 -> ERR_INFO %h", err_info);
        end

        errors = errors + u_sys.fmt_errors;
        if (errors) $display("RESULT: FAIL (%0d errors)", errors);
        else        $display("RESULT: PASS");
        $finish;
    end

    initial begin #80000000; $display("RESULT: FAIL (timeout) seq=%0d", u_sys.u_seq.state); $finish; end
endmodule
