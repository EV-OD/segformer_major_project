`timescale 1ns / 1ps

// Phase 4.3: DWCONV 3 x 3 (engine 1, rtl/seg_accel_dw.v) through the whole CU
// (accel_sys.v), against scripts/mm_ref.py dw_ref.
//   p  8 x 8 x 16, tiles 4 x 4 (every tile at two image edges)
//   q  16 x 32 x 128, tiles 8 x 16 (stage-1 like, 23 KB halo frames)
//   r  12 x 12 x 32, tiles 4 x 3 (middle tiles: halo on all four sides)
//   s  16 x 16 x 1024, tiles 2 x 2 (stage-4 like, 64 tiles)
//   q again, pipelined into GELU on engine 0 (DWCONV KEEP_ON_CHIP -> GELU), as in a Mix-FFN
//   g  phase 4.3: ROM program 14's DWCONV (real SegFormer stage-1 weights, scripts/export_layer.py)
//      on the first 8 rows of the real FC1 result
//   + IN_FROM_PAGE on a DWCONV -> ERR_INFO 0x04000005
// Run from sim/:
//   python3 ../scripts/mm_ref.py --vectors mm_vectors
//   iverilog -g2012 -o tb tb_dwconv.v accel_sys.v ../rtl/seg_accel_seq.v ../rtl/seg_accel_loopgen.v \
//     ../rtl/seg_accel_page_table.v ../rtl/seg_accel_dm_cmd.v ../rtl/seg_accel_router_b.v \
//     ../rtl/seg_accel_page_mem.v ../rtl/seg_accel_engine.v ../rtl/seg_accel_engine_mm.v \
//     ../rtl/seg_accel_mm.v ../rtl/seg_accel_dw.v ../rtl/seg_accel_gelu_lut.v && vvp tb
module tb_dwconv;
    reg clk = 0, rst = 1;
    always #5 clk = ~clk;

    localparam integer WBASE_W = 16384;            // WEIGHT_BASE = FRAME + 256 KB

    reg         start = 0;
    reg  [31:0] prog_sel = 0;
    wire        busy, done_pulse, error, e0b, e1b, dmb;
    wire [31:0] err_info, cycles, cur_layer;

    accel_sys u_sys (
        .clk(clk), .periph_rst(rst), .soft_reset(1'b0), .start(start), .prog_sel(prog_sel),
        .stop_at(32'd0), .wdt_limit(32'd0),
        .busy(busy), .done_pulse(done_pulse), .error(error), .err_info(err_info), .cycles(cycles),
        .cur_layer(cur_layer), .eng0_busy(e0b), .eng1_busy(e1b), .dm_busy(dmb));

    integer pc_e1, pc_both;
    always @(posedge clk) if (busy) begin
        if (e1b) pc_e1 = pc_e1 + 1;
        if (e0b && e1b) pc_both = pc_both + 1;
    end

    // ($readmemh warns that the files are shorter than the arrays: expected)
    reg [127:0] vx [0:16383];
    reg [127:0] vw [0:2047];
    reg [127:0] vy [0:16383];
    reg  [7:0]  gelu_x; wire [7:0] gelu_ref;
    seg_accel_gelu_lut u_gelu_ref (.x(gelu_x), .y(gelu_ref));

    integer errors = 0, i, f, r;
    reg     run_err;
    reg [8*4-1:0] nm;
    integer H, W, C, TH, TW, S, ZP;

    function [255:0] dwd(input [7:0] flags, input [15:0] h, input [15:0] w, input [15:0] c, input [15:0] th,
                         input [15:0] tw, input [3:0] ip, input [3:0] op_, input [3:0] wp, input [4:0] s, input [7:0] zp);
        begin
            dwd = 0;
            dwd[7:0] = 8'h15; dwd[15:8] = flags; dwd[31:16] = h; dwd[47:32] = w; dwd[63:48] = c; dwd[79:64] = c;
            dwd[87:80] = zp; dwd[92:88] = s; dwd[111:96] = th; dwd[127:112] = tw; dwd[143:128] = c;
            dwd[147:144] = ip; dwd[151:148] = 4'd1; dwd[155:152] = op_; dwd[159:156] = wp;
        end
    endfunction

    task load_case(input [8*1-1:0] c);
        begin
            for (i = 0; i < 16384; i = i + 1) begin vx[i] = 128'bx; vy[i] = 128'bx; end
            for (i = 0; i < 2048; i = i + 1) vw[i] = 128'bx;
            case (c)
                "p": begin $readmemh("mm_vectors/p_x.mem", vx); $readmemh("mm_vectors/p_w.mem", vw); $readmemh("mm_vectors/p_y.mem", vy); end
                "q": begin $readmemh("mm_vectors/q_x.mem", vx); $readmemh("mm_vectors/q_w.mem", vw); $readmemh("mm_vectors/q_y.mem", vy); end
                "g": begin $readmemh("mm_vectors/g_x.mem", vx); $readmemh("mm_vectors/g_w.mem", vw); $readmemh("mm_vectors/g_y.mem", vy); end
                "r": begin $readmemh("mm_vectors/r_x.mem", vx); $readmemh("mm_vectors/r_w.mem", vw); $readmemh("mm_vectors/r_y.mem", vy); end
                "t": begin $readmemh("mm_vectors/t_x.mem", vx); $readmemh("mm_vectors/t_w.mem", vw); $readmemh("mm_vectors/t_y.mem", vy); end
                default: begin $readmemh("mm_vectors/s_x.mem", vx); $readmemh("mm_vectors/s_w.mem", vw); $readmemh("mm_vectors/s_y.mem", vy); end
            endcase
            f = $fopen("mm_vectors/dw_params.txt", "r");
            nm = 0;
            while (nm[7:0] != c) r = $fscanf(f, "%s %d %d %d %d %d %d %d\n", nm, H, W, C, TH, TW, S, ZP);
            $fclose(f);
            for (i = 0; i < 16384; i = i + 1) u_sys.ddr[i] = (i < H * W * C / 16) ? vx[i] : 128'd0;
            for (i = 0; i < 2048; i = i + 1) u_sys.ddr[WBASE_W + i] = (i < 15 * C / 16) ? vw[i] : 128'd0;
            for (i = 0; i < 32768; i = i + 1) u_sys.ddr[32768 + i] = {16{8'hA5}};
        end
    endtask

    task run(input [31:0] p);
        begin
            pc_e1 = 0; pc_both = 0; u_sys.transfers = 0;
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
            n = H * W * C / 16;
            for (i = 0; i < n; i = i + 1) begin
                got = u_sys.ddr[32768 + i];
                exp = vy[i];
                if (gelu_after) for (k = 0; k < 16; k = k + 1) begin gelu_x = exp[k * 8 +: 8]; #0.001; exp[k * 8 +: 8] = gelu_ref; end
                if (got !== exp) begin
                    if (bad < 3) $display("     word %0d (pixel %0d, cb %0d): got %h exp %h", i, i / (C / 16), i % (C / 16), got, exp);
                    bad = bad + 1;
                end
            end
            if (u_sys.ddr[32768 + n] !== {16{8'hA5}}) begin $display("     wrote past the output"); bad = bad + 1; end
            if (run_err || bad) begin
                $display("FAIL case %s: error %b err_info %h, %0d of %0d words wrong", c, run_err, err_info, bad, n); errors = errors + 1;
            end else
                $display("ok   case %s: %0d x %0d x %0d, tiles %0d x %0d, %0d cycles, %0d MACs/cycle, engine 1 busy %0d, both %0d, %0d DataMover cmds",
                         c, H, W, C, TH, TW, cycles, H * W * C * 9 / cycles, pc_e1, pc_both, u_sys.transfers);
        end
    endtask

    initial begin
        repeat (4) @(negedge clk); rst = 0;
        load_case("p"); u_sys.rom[8'h40] = dwd(8'h01, H, W, C, TH, TW, 0, 8, 12, S, ZP); u_sys.rom[16] = 8'h40;
        run(16); check("p", 0);
        load_case("q"); u_sys.rom[8'h40] = dwd(8'h01, H, W, C, TH, TW, 0, 8, 12, S, ZP);
        run(16); check("q", 0);
        load_case("r"); u_sys.rom[8'h40] = dwd(8'h01, H, W, C, TH, TW, 0, 8, 12, S, ZP);
        run(16); check("r", 0);
        load_case("s"); u_sys.rom[8'h40] = dwd(8'h01, H, W, C, TH, TW, 0, 8, 12, S, ZP);
        run(16); check("s", 0);
        load_case("t"); u_sys.rom[8'h40] = dwd(8'h01, H, W, C, TH, TW, 0, 8, 12, S, ZP);
        run(16); check("t", 0);

        // DWCONV (engine 1) -> pages 4/5 -> GELU (engine 0), tiles of 8 x 16 x 128
        load_case("q");
        u_sys.rom[8'h40] = dwd(8'h24, H, W, C, TH, TW, 0, 4, 12, S, ZP);           // KEEP_ON_CHIP | CONCURRENT
        u_sys.rom[8'h41] = 0;
        u_sys.rom[8'h41][7:0] = 8'h11; u_sys.rom[8'h41][15:8] = 8'h09;              // GELU, IN_FROM_PAGE | LAST
        u_sys.rom[8'h41][31:16] = H; u_sys.rom[8'h41][47:32] = W; u_sys.rom[8'h41][63:48] = C;
        u_sys.rom[8'h41][79:64] = C; u_sys.rom[8'h41][111:96] = TH; u_sys.rom[8'h41][127:112] = TW;
        u_sys.rom[8'h41][143:128] = C; u_sys.rom[8'h41][147:144] = 4; u_sys.rom[8'h41][155:152] = 8;
        run(16); check("q", 1);
        if (pc_both == 0) begin $display("FAIL DWCONV -> GELU: engines never overlapped"); errors = errors + 1; end

        // g: ROM program 14's second layer (DWCONV), real weights, 8 rows; reads FRAME, not OUT
        f = $fopen("mm_vectors/g_x.mem", "r");
        if (f == 0) $display("     case g skipped: run scripts/export_layer.py first");
        else begin
            $fclose(f);
            load_case("g");
            u_sys.rom[8'h40] = u_sys.rom[u_sys.rom[14][7:0] + 1];
            u_sys.rom[8'h40][31:16] = 16'd8;               // H: 8 of the 128 rows
            u_sys.rom[8'h40][12] = 1'b0;                   // IN_BASE_OUT off: input at FRAME
            u_sys.rom[8'h40][223:192] = 32'd0;             // weights at WEIGHT_BASE + 0 in the model
            u_sys.rom[8'h40][255:224] = 32'd0;             // output at OUT + 0
            run(16); check("g", 0);
        end

        // IN_FROM_PAGE on a DWCONV is refused
        u_sys.rom[8'h40] = dwd(8'h09, 8, 8, 16, 4, 4, 0, 8, 12, 19, 0);
        run(16);
        if (!run_err || err_info !== 32'h0400_0005) begin $display("FAIL DWCONV with IN_FROM_PAGE: %h", err_info); errors = errors + 1; end
        else $display("ok   DWCONV with IN_FROM_PAGE -> ERR_INFO %h", err_info);

        errors = errors + u_sys.fmt_errors;
        if (errors) $display("RESULT: FAIL (%0d errors)", errors);
        else        $display("RESULT: PASS");
        $finish;
    end

    initial begin #40000000; $display("RESULT: FAIL (timeout) seq=%0d", u_sys.u_seq.state); $finish; end
endmodule
