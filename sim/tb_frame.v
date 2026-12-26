`timescale 1ns / 1ps

// Phase 5.5: the whole SegFormer-B0 program (scripts/seg_program.py) from one
// start through the CU model (accel_sys.v), at a small input resolution.
// Every one of the program's output tensors (all layers keep their output in
// the OUT arena) is compared with the INT8 reference; the first wrong layer is
// named. Per-layer cycles from CUR_LAYER.
// Run from sim/:
//   ../.venv/bin/python ../scripts/seg_program.py --sim 128
//   iverilog -g2012 -o tb tb_frame.v accel_sys.v <the RTL list of tb_p52.v> && vvp tb      (~1 h)
//   scripts/sim_verilator.sh tb_frame        (Verilator: about a minute; --sim 512 = the real frame size)
module tb_frame;
    reg clk = 0, rst = 1;
    always #5 clk = ~clk;

    localparam integer WBASE_W = 524288;           // WEIGHT_BASE = FRAME + 8 MB
    localparam integer OUT_W   = 1048576;          // OUT_ADDR = word 1 M (16 MB)
    localparam integer ARENA_W = 6291456;          // up to 96 MB of layer outputs (512 x 512 input)
    localparam integer DDR_W   = OUT_W + ARENA_W;

    reg         start = 0;
    wire        busy, done_pulse, error, e0b, e1b, dmb;
    wire [31:0] err_info, cycles, cur_layer;

    accel_sys #(.WEIGHT_BASE(64'h1080_0000), .DDR_WORDS(DDR_W), .OUT_IDX(OUT_W)) u_sys (
        .clk(clk), .periph_rst(rst), .soft_reset(1'b0), .start(start), .prog_sel(32'd16),
        .stop_at(32'd0), .wdt_limit(32'd0),
        .busy(busy), .done_pulse(done_pulse), .error(error), .err_info(err_info), .cycles(cycles),
        .cur_layer(cur_layer), .eng0_busy(e0b), .eng1_busy(e1b), .dm_busy(dmb));

    reg [255:0] vd [0:255];
    reg [127:0] vf [0:262143];
    reg [127:0] vw [0:524287];
    reg [127:0] va [0:ARENA_W-1];
    integer nl, nf, nw, na, i, f, r, errors = 0, li, toff, twords, bad, first_bad = 0;
    reg [8*24-1:0] tname;
    integer lcyc [0:255];
    reg [31:0] prev_layer;

    // per-layer cycle counts (CUR_LAYER is the 0-based layer in progress)
    always @(posedge clk) if (busy && cur_layer != prev_layer) begin
        lcyc[prev_layer[7:0]] = cycles;
        prev_layer = cur_layer;
    end

    initial begin
        f = $fopen("frame_vectors/meta.txt", "r");
        if (f == 0) begin $display("RESULT: FAIL (run scripts/seg_program.py --sim 128 first)"); $finish; end
        r = $fscanf(f, "%d %d %d %d", nl, nf, nw, na);
        $fclose(f);
        $readmemh("frame_vectors/desc.mem", vd);
        $readmemh("frame_vectors/frame.mem", vf);
        $readmemh("frame_vectors/wts.mem", vw);
        $readmemh("frame_vectors/arena.mem", va);
        for (i = 0; i < nl; i = i + 1) u_sys.rom[8'h40 + i] = vd[i];
        u_sys.rom[16] = 8'h40;
        for (i = 0; i < nf; i = i + 1) u_sys.ddr[i] = vf[i];
        for (i = 0; i < nw; i = i + 1) u_sys.ddr[WBASE_W + i] = vw[i];
        for (i = 0; i < na; i = i + 1) u_sys.ddr[OUT_W + i] = {16{8'hA5}};
        $display("program: %0d layers, frame %0d words, weights %0d words, arena %0d words", nl, nf, nw, na);

        repeat (4) @(negedge clk); rst = 0;
        prev_layer = 0;
        @(negedge clk); start = 1;
        @(negedge clk); start = 0;
        while (!done_pulse) @(negedge clk);
        lcyc[prev_layer[7:0]] = cycles;
        if (error) begin $display("FAIL: error, ERR_INFO %h at layer %0d", err_info, cur_layer); errors = errors + 1; end
        $display("frame done: %0d cycles", cycles);

        f = $fopen("frame_vectors/tensors.txt", "r");
        while (!$feof(f)) begin
            r = $fscanf(f, "%d %s %d %d\n", li, tname, toff, twords);
            if (r == 4) begin
                bad = 0;
                for (i = 0; i < twords; i = i + 1)
                    if (u_sys.ddr[OUT_W + toff + i] !== va[toff + i]) begin
                        if (bad < 2) $display("     %0s word %0d: got %h exp %h", tname, i, u_sys.ddr[OUT_W + toff + i], va[toff + i]);
                        bad = bad + 1;
                    end
                if (bad) begin
                    if (first_bad == 0) first_bad = li;
                    $display("FAIL layer %0d %0s: %0d of %0d words wrong", li, tname, bad, twords);
                    errors = errors + 1;
                end else
                    $display("ok   layer %3d %-14s %6d words  %8d cycles", li, tname, twords,
                             lcyc[li - 1] - (li > 1 ? lcyc[li - 2] : 0));   // (a chained pair: the second layer has the time)
            end
        end
        $fclose(f);
        errors = errors + u_sys.fmt_errors;
        if (errors) $display("RESULT: FAIL (%0d errors, first wrong layer %0d)", errors, first_bad);
        else        $display("RESULT: PASS (%0d layers bit-exact, %0d cycles)", nl, cycles);
        $finish;
    end
endmodule
