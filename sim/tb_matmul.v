`timescale 1ns / 1ps

// Phase 4: MATMUL on engine 1 (rtl/seg_accel_mm.v) through the whole CU
// (accel_sys.v), against the Python reference (scripts/mm_ref.py).
//   a  128 tokens, 64 -> 64, one tile, one weight chunk
//   b  256 tokens, 128 -> 96, 4 tiles of 64 tokens, 3 chunks of 32 channels (strided stores)
//   c  128 tokens, 256 -> 256, a 32 KB token tile, 4 chunks of 16.8 KB
//   d  256 tokens, 32 -> 128 on engine 1, pipelined into GELU on engine 0 (FC1 + GELU)
//   e  4096 tokens (64 x 64), 32 -> 128 + GELU, 16 tiles with 32 KB output tiles (accel_demo G)
//   f  phase 4.2: ROM program 14 (SegFormer-B0 stage-1 FC1, real weights from
//      scripts/export_layer.py) on its first 8 token rows (H patched to 8)
//   + a bad MATMUL descriptor (tile_w != W) -> ERR_INFO 0x04000005
// Run from sim/:
//   python3 ../scripts/mm_ref.py --vectors mm_vectors
//   iverilog -g2012 -o tb tb_matmul.v accel_sys.v ../rtl/seg_accel_seq.v ../rtl/seg_accel_loopgen.v \
//     ../rtl/seg_accel_page_table.v ../rtl/seg_accel_dm_cmd.v ../rtl/seg_accel_router_b.v \
//     ../rtl/seg_accel_page_mem.v ../rtl/seg_accel_engine.v ../rtl/seg_accel_engine_mm.v \
//     ../rtl/seg_accel_mm.v ../rtl/seg_accel_dw.v ../rtl/seg_accel_gelu_lut.v && vvp tb
module tb_matmul;
    reg clk = 0, rst = 1;
    always #5 clk = ~clk;

    localparam [63:0] OUTA = 64'h2000_0000;
    localparam integer WBASE_W = 16384;            // WEIGHT_BASE = FRAME + 256 KB -> DDR model word 16384

    reg         start = 0;
    reg  [31:0] prog_sel = 0;
    wire        busy, done_pulse, error, e0b, e1b, dmb;
    wire [31:0] err_info, cycles, cur_layer;

    accel_sys u_sys (
        .clk(clk), .periph_rst(rst), .soft_reset(1'b0), .start(start), .prog_sel(prog_sel),
        .stop_at(32'd0), .wdt_limit(32'd0),
        .busy(busy), .done_pulse(done_pulse), .error(error), .err_info(err_info), .cycles(cycles),
        .cur_layer(cur_layer), .eng0_busy(e0b), .eng1_busy(e1b), .dm_busy(dmb));

    integer pc_e0, pc_e1, pc_both;
    always @(posedge clk) if (busy) begin
        if (e0b) pc_e0 = pc_e0 + 1;
        if (e1b) pc_e1 = pc_e1 + 1;
        if (e0b && e1b) pc_both = pc_both + 1;
    end

    // ($readmemh warns that the files are shorter than the arrays: expected)
    reg [127:0] vx [0:8191];
    reg [127:0] vw [0:8191];
    reg [127:0] vy [0:32767];
    reg  [7:0]  gelu_x; wire [7:0] gelu_ref;
    seg_accel_gelu_lut u_gelu_ref (.x(gelu_x), .y(gelu_ref));

    integer errors = 0, i, f, r;
    reg     run_err;                               // STATUS.error of the last run (a pulse with done)
    reg [8*4-1:0] nm;
    integer T, CI, CO, TC, S, ZP;

    // MATMUL descriptor (scripts/gen_desc_rom.py mm_layer)
    function [255:0] mmd(input [7:0] flags, input [15:0] H, input [15:0] W, input [15:0] ci, input [15:0] co,
                         input [15:0] th, input [15:0] tc, input [3:0] ip, input [3:0] op_, input [3:0] wp,
                         input [4:0] s, input [7:0] zp, input [31:0] out_off);
        begin
            mmd = 0;
            mmd[7:0] = 8'h20; mmd[15:8] = flags; mmd[31:16] = H; mmd[47:32] = W; mmd[63:48] = ci; mmd[79:64] = co;
            mmd[87:80] = zp; mmd[92:88] = s; mmd[111:96] = th; mmd[127:112] = W; mmd[143:128] = tc;
            mmd[147:144] = ip; mmd[151:148] = 4'd1; mmd[155:152] = op_; mmd[159:156] = wp;
            mmd[255:224] = out_off;
        end
    endfunction

    task load_case(input [8*1-1:0] c);
        begin
            for (i = 0; i < 8192; i = i + 1) begin vx[i] = 128'bx; vw[i] = 128'bx; end
            for (i = 0; i < 32768; i = i + 1) vy[i] = 128'bx;
            case (c)
                "a": begin $readmemh("mm_vectors/a_x.mem", vx); $readmemh("mm_vectors/a_w.mem", vw); $readmemh("mm_vectors/a_y.mem", vy); end
                "b": begin $readmemh("mm_vectors/b_x.mem", vx); $readmemh("mm_vectors/b_w.mem", vw); $readmemh("mm_vectors/b_y.mem", vy); end
                "c": begin $readmemh("mm_vectors/c_x.mem", vx); $readmemh("mm_vectors/c_w.mem", vw); $readmemh("mm_vectors/c_y.mem", vy); end
                "e": begin $readmemh("mm_vectors/e_x.mem", vx); $readmemh("mm_vectors/e_w.mem", vw); $readmemh("mm_vectors/e_y.mem", vy); end
                "f": begin $readmemh("mm_vectors/f_x.mem", vx); $readmemh("mm_vectors/f_w.mem", vw); $readmemh("mm_vectors/f_y.mem", vy); end
                default: begin $readmemh("mm_vectors/d_x.mem", vx); $readmemh("mm_vectors/d_w.mem", vw); $readmemh("mm_vectors/d_y.mem", vy); end
            endcase
            // parameters of the case from params.txt
            f = $fopen("mm_vectors/params.txt", "r");
            nm = 0;
            while (nm[7:0] != c) r = $fscanf(f, "%s %d %d %d %d %d %d\n", nm, T, CI, CO, TC, S, ZP);
            $fclose(f);
            for (i = 0; i < 16384; i = i + 1) u_sys.ddr[i] = (i < T * CI / 16) ? vx[i] : 128'd0;
            for (i = 0; i < 8192; i = i + 1) u_sys.ddr[WBASE_W + i] = (i < CO * (CI + 6) / 16) ? vw[i] : 128'd0;
            for (i = 0; i < 32768; i = i + 1) u_sys.ddr[32768 + i] = {16{8'hA5}};
        end
    endtask

    task run(input [31:0] p);
        begin
            pc_e0 = 0; pc_e1 = 0; pc_both = 0; u_sys.transfers = 0;
            @(negedge clk); prog_sel = p; start = 1;
            @(negedge clk); start = 0;
            while (!done_pulse) @(negedge clk);
            run_err = error;
            repeat (5) @(negedge clk);
        end
    endtask

    task check(input [8*1-1:0] c, input gelu_after);
        integer bad, k, n;
        reg [127:0] got, exp;
        begin
            bad = 0;
            n = T * CO / 16;
            for (i = 0; i < n; i = i + 1) begin
                got = u_sys.ddr[32768 + i];
                exp = vy[i];
                if (gelu_after) for (k = 0; k < 16; k = k + 1) begin gelu_x = exp[k * 8 +: 8]; #0.001; exp[k * 8 +: 8] = gelu_ref; end
                if (got !== exp) begin
                    if (bad < 3) $display("     word %0d: got %h exp %h", i, got, exp);
                    bad = bad + 1;
                end
            end
            if (n < 32768 && u_sys.ddr[32768 + n] !== {16{8'hA5}}) begin $display("     wrote past the output"); bad = bad + 1; end
            if (run_err || bad) begin
                $display("FAIL case %s: error %b err_info %h, %0d of %0d words wrong", c, run_err, err_info, bad, n); errors = errors + 1;
            end else
                $display("ok   case %s: %0d tokens, %0d -> %0d (chunks of %0d), %0d cycles, %0d MACs/cycle, engine 1 busy %0d, both %0d, %0d DataMover cmds",
                         c, T, CI, CO, TC, cycles, T * CI * CO / cycles, pc_e1, pc_both, u_sys.transfers);
        end
    endtask

    initial begin
        repeat (4) @(negedge clk); rst = 0;

        // a: one tile, one chunk
        load_case("a");
        u_sys.rom[8'h40] = mmd(8'h01, 8, 16, CI, CO, 8, TC, 0, 8, 12, S, ZP, 0);
        u_sys.rom[16] = 8'h40;
        run(16); check("a", 0);

        // b: 4 tiles of 4 rows x 16, 3 chunks (weight pages 12 / 13), strided stores
        load_case("b");
        u_sys.rom[8'h40] = mmd(8'h01, 16, 16, CI, CO, 4, TC, 0, 8, 12, S, ZP, 0);
        run(16); check("b", 0);

        // c: a single 32 KB token tile, 4 chunks
        load_case("c");
        u_sys.rom[8'h40] = mmd(8'h01, 8, 16, CI, CO, 8, TC, 0, 8, 12, S, ZP, 0);
        run(16); check("c", 0);

        // d: MATMUL (engine 1) -> pages 4/5 -> GELU (engine 0), 4 tiles of 64 tokens
        load_case("d");
        u_sys.rom[8'h40] = mmd(8'h24, 16, 16, CI, CO, 4, TC, 0, 4, 12, S, ZP, 0);   // KEEP_ON_CHIP | CONCURRENT
        u_sys.rom[8'h41] = 0;
        u_sys.rom[8'h41][7:0] = 8'h11; u_sys.rom[8'h41][15:8] = 8'h09;              // GELU, IN_FROM_PAGE | LAST
        u_sys.rom[8'h41][31:16] = 16; u_sys.rom[8'h41][47:32] = 16; u_sys.rom[8'h41][63:48] = CO;
        u_sys.rom[8'h41][79:64] = CO; u_sys.rom[8'h41][111:96] = 4; u_sys.rom[8'h41][127:112] = 16;
        u_sys.rom[8'h41][143:128] = CO; u_sys.rom[8'h41][147:144] = 4; u_sys.rom[8'h41][155:152] = 8;
        run(16); check("d", 1);
        if (pc_both == 0) begin $display("FAIL case d: engines never overlapped"); errors = errors + 1; end

        // e: accel_demo part G (stage-1 FC1 + GELU, 64 x 64 tokens, 32 KB output tiles)
        load_case("e");
        u_sys.rom[8'h40] = mmd(8'h24, 64, 64, CI, CO, 4, TC, 0, 4, 12, S, ZP, 0);
        u_sys.rom[8'h41][31:16] = 64; u_sys.rom[8'h41][47:32] = 64; u_sys.rom[8'h41][127:112] = 64;
        run(16); check("e", 1);

        // f: ROM program 14 with real SegFormer weights, first 8 token rows
        f = $fopen("mm_vectors/f_x.mem", "r");
        if (f == 0) $display("     case f skipped: run scripts/export_layer.py first");
        else begin
            $fclose(f);
            load_case("f");
            u_sys.rom[8'h40] = u_sys.rom[u_sys.rom[14][7:0]];
            u_sys.rom[8'h40][31:16] = 16'd8;                // H: 8 of the 128 token rows
            u_sys.rom[8'h40][8] = 1'b1;                     // LAST (program 14 continues with a DWCONV)
            run(16); check("f", 0);
        end

        // bad MATMUL descriptor: tile_w != W
        u_sys.rom[8'h40] = mmd(8'h01, 8, 16, 64, 64, 8, 64, 0, 8, 12, 9, 0, 0);
        u_sys.rom[8'h40][127:112] = 8;
        run(16);
        if (!run_err || err_info !== 32'h0400_0005) begin $display("FAIL bad MATMUL descriptor: %h", err_info); errors = errors + 1; end
        else $display("ok   MATMUL with tile_w != W -> ERR_INFO %h", err_info);

        errors = errors + u_sys.fmt_errors;
        if (errors) $display("RESULT: FAIL (%0d errors)", errors);
        else        $display("RESULT: PASS");
        $finish;
    end

    initial begin #20000000; $display("RESULT: FAIL (timeout) seq=%0d", u_sys.u_seq.state); $finish; end
endmodule
