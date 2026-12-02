`timescale 1ns / 1ps

// Step 6 integration test: real CU RTL (sequencer, loop generator, page table,
// DataMover command generator, Router B, dummy engine) with behavioural models of
// the AXI DataMover (+ SmartConnect address decode), the buffers' port B and DDR.
// Run from sim/:
//   iverilog -g2012 -o tb tb_step6.v ../rtl/seg_accel_seq.v ../rtl/seg_accel_loopgen.v \
//     ../rtl/seg_accel_page_table.v ../rtl/seg_accel_dm_cmd.v ../rtl/seg_accel_router_b.v \
//     ../rtl/seg_accel_engine.v ../rtl/seg_accel_gelu_lut.v && vvp tb
module tb_step6;
    reg clk = 0, rst = 1;
    always #5 clk = ~clk;

    localparam [63:0] ACT_BASE = 64'hA100_0000, OUT_BASE = 64'hA140_0000, WGT_BASE = 64'hA120_0000;
    localparam [63:0] FRAME = 64'h1000_0000, OUTA = 64'h2000_0000;

    // ---------------- memories ----------------
    reg [127:0] act_mem [0:8191];     // 128 KB
    reg [127:0] out_mem [0:4095];     // 64 KB
    reg [127:0] wgt_mem [0:8191];     // 128 KB
    reg [127:0] ddr     [0:65535];    // 1 MB window: FRAME..  (index (a-FRAME)>>4), OUTA at +0x10000 words

    function integer ddr_idx(input [63:0] a);
        ddr_idx = (a >= OUTA) ? 32768 + ((a - OUTA) >> 4) : ((a - FRAME) >> 4);
    endfunction

    task mem_rd(input [63:0] a, output [127:0] d);
        if (a >= ACT_BASE && a < ACT_BASE + 64'h20000)      d = act_mem[(a - ACT_BASE) >> 4];
        else if (a >= OUT_BASE && a < OUT_BASE + 64'h10000) d = out_mem[(a - OUT_BASE) >> 4];
        else if (a >= WGT_BASE && a < WGT_BASE + 64'h20000) d = wgt_mem[(a - WGT_BASE) >> 4];
        else                                                d = ddr[ddr_idx(a)];
    endtask
    task mem_wr(input [63:0] a, input [127:0] d);
        if (a >= ACT_BASE && a < ACT_BASE + 64'h20000)      act_mem[(a - ACT_BASE) >> 4] = d;
        else if (a >= OUT_BASE && a < OUT_BASE + 64'h10000) out_mem[(a - OUT_BASE) >> 4] = d;
        else if (a >= WGT_BASE && a < WGT_BASE + 64'h20000) wgt_mem[(a - WGT_BASE) >> 4] = d;
        else                                                ddr[ddr_idx(a)] = d;
    endtask

    // ---------------- control unit ----------------
    reg         start = 0;
    reg  [31:0] prog_sel = 0;
    wire        rom_en; wire [7:0] rom_addr; reg [255:0] rom_q1, rom_dout;
    reg  [255:0] rom [0:255];
    initial $readmemh("../rtl/mem/desc_rom.mem", rom);
    always @(posedge clk) if (rom_en) begin rom_q1 <= rom[rom_addr]; rom_dout <= rom_q1; end

    wire [255:0] desc; wire lg_start, lg_done, lg_err; wire [7:0] lg_err_code, lg_err_src;
    wire busy, done, error, stopped, done_pulse; wire [31:0] cur_layer, cycles, err_info;

    seg_accel_seq u_seq (
        .clk(clk), .rst(rst), .start(start), .prog_sel(prog_sel), .stop_at(32'd0),
        .rom_en(rom_en), .rom_addr(rom_addr), .rom_dout(rom_dout),
        .desc(desc), .lg_start(lg_start), .lg_done(lg_done), .lg_err(lg_err),
        .lg_err_code(lg_err_code), .lg_err_src(lg_err_src),
        .busy(busy), .done(done), .error(error), .stopped(stopped), .done_pulse(done_pulse),
        .cur_layer(cur_layer), .cycles(cycles), .err_info(err_info));

    wire dm_valid, dm_ready, dm_done, dm_err; wire [1:0] dm_op; wire [39:0] dm_ddr_addr;
    wire [3:0] dm_page, dm_src_page, dm_done_page; wire [15:0] dm_buf_addr, dm_rows, dm_row_len, dm_buf_stride;
    wire [31:0] dm_ddr_stride;
    wire [1:0] sel_b_in, sel_b_out; wire [15:0] page_base_b_in, page_base_b_out;
    wire eng_start, eng_busy, eng_done, eng_err; wire [7:0] eng_op; wire [31:0] eng_arg;
    wire [3:0] eng_in_page, eng_out_page; wire [15:0] eng_w_base, eng_len;
    wire pt_set_valid; wire [3:0] pt_set_page; wire [2:0] pt_set_state; wire [15:0] pt_set_tag;
    wire [1:0] pt_set_bank; wire [47:0] pt_state;

    seg_accel_loopgen u_lg (
        .clk(clk), .rst(rst), .start(lg_start), .desc(desc),
        .frame_addr(FRAME), .out_addr(OUTA), .weight_base(64'd0), .wdt_limit(32'd0),
        .done(lg_done), .err(lg_err), .err_code(lg_err_code), .err_src(lg_err_src),
        .dm_valid(dm_valid), .dm_ready(dm_ready), .dm_op(dm_op), .dm_ddr_addr(dm_ddr_addr),
        .dm_page(dm_page), .dm_buf_addr(dm_buf_addr), .dm_src_page(dm_src_page), .dm_rows(dm_rows),
        .dm_row_len(dm_row_len), .dm_ddr_stride(dm_ddr_stride), .dm_buf_stride(dm_buf_stride),
        .dm_done(dm_done), .dm_done_page(dm_done_page), .dm_err(dm_err),
        .sel_a(), .page_base_a(),
        .sel_b_in(sel_b_in), .sel_b_out(sel_b_out), .page_base_b_in(page_base_b_in), .page_base_b_out(page_base_b_out),
        .eng_start(eng_start), .eng_op(eng_op), .eng_arg(eng_arg), .eng_in_page(eng_in_page),
        .eng_w_base(eng_w_base), .eng_out_page(eng_out_page), .eng_len(eng_len),
        .eng_busy(eng_busy), .eng_done(eng_done), .eng_err(eng_err),
        .pt_set_valid(pt_set_valid), .pt_set_page(pt_set_page), .pt_set_state(pt_set_state),
        .pt_set_tag(pt_set_tag), .pt_set_bank(pt_set_bank), .pt_state(pt_state));

    seg_accel_page_table u_pt (
        .clk(clk), .rst(rst), .set_valid(pt_set_valid), .set_page(pt_set_page), .set_state(pt_set_state),
        .set_tag(pt_set_tag), .set_bank(pt_set_bank), .dm_done(dm_done), .dm_done_page(dm_done_page),
        .pt_state(pt_state), .pt_tag(), .pt_bank());

    wire [103:0] mm2s_cmd, s2mm_cmd; wire mm2s_cmd_v, s2mm_cmd_v; reg mm2s_cmd_r = 0, s2mm_cmd_r = 0;
    reg  [7:0] mm2s_sts = 0, s2mm_sts = 0; reg mm2s_sts_v = 0, s2mm_sts_v = 0;

    seg_accel_dm_cmd u_dmc (
        .clk(clk), .rst(rst),
        .dm_valid(dm_valid), .dm_ready(dm_ready), .dm_op(dm_op), .dm_ddr_addr(dm_ddr_addr),
        .dm_page(dm_page), .dm_buf_addr(dm_buf_addr), .dm_src_page(dm_src_page), .dm_rows(dm_rows),
        .dm_row_len(dm_row_len), .dm_ddr_stride(dm_ddr_stride), .dm_buf_stride(dm_buf_stride),
        .dm_done(dm_done), .dm_done_page(dm_done_page), .dm_err(dm_err),
        .m_axis_mm2s_cmd_tdata(mm2s_cmd), .m_axis_mm2s_cmd_tvalid(mm2s_cmd_v), .m_axis_mm2s_cmd_tready(mm2s_cmd_r),
        .m_axis_s2mm_cmd_tdata(s2mm_cmd), .m_axis_s2mm_cmd_tvalid(s2mm_cmd_v), .m_axis_s2mm_cmd_tready(s2mm_cmd_r),
        .s_axis_mm2s_sts_tdata(mm2s_sts), .s_axis_mm2s_sts_tvalid(mm2s_sts_v), .s_axis_mm2s_sts_tready(),
        .s_axis_s2mm_sts_tdata(s2mm_sts), .s_axis_s2mm_sts_tvalid(s2mm_sts_v), .s_axis_s2mm_sts_tready());

    // engine <-> router B <-> buffers' port B
    wire ei_clk, ei_rst, ei_en, ei_we, ew_clk, ew_rst, ew_en, ew_we, eo_clk, eo_rst, eo_en, eo_we;
    wire [15:0] ei_addr, ew_addr, eo_addr; wire [127:0] ei_din, ei_dout, ew_din, ew_dout, eo_din, eo_dout;
    wire a_clk, a_rst, a_en, w_clk, w_rst, w_en, o_clk, o_rst, o_en;
    wire [15:0] a_we, w_we, o_we; wire [31:0] a_addr, w_addr, o_addr;
    wire [127:0] a_din, w_din, o_din; reg [127:0] a_dout = 0, w_dout = 0, o_dout = 0;

    seg_accel_engine u_eng (
        .clk(clk), .rst(rst), .eng_start(eng_start), .eng_op(eng_op), .eng_arg(eng_arg),
        .eng_in_page(eng_in_page), .eng_w_base(eng_w_base), .eng_out_page(eng_out_page), .eng_len(eng_len),
        .eng_busy(eng_busy), .eng_done(eng_done), .eng_err(eng_err),
        .in_clk(ei_clk), .in_rst(ei_rst), .in_en(ei_en), .in_we(ei_we), .in_addr(ei_addr), .in_din(ei_din), .in_dout(ei_dout),
        .w_clk(ew_clk), .w_rst(ew_rst), .w_en(ew_en), .w_we(ew_we), .w_addr(ew_addr), .w_din(ew_din), .w_dout(ew_dout),
        .o_clk(eo_clk), .o_rst(eo_rst), .o_en(eo_en), .o_we(eo_we), .o_addr(eo_addr), .o_din(eo_din), .o_dout(eo_dout));

    seg_accel_router_b u_rb (
        .sel_b_in(sel_b_in), .sel_b_out(sel_b_out), .page_base_b_in(page_base_b_in), .page_base_b_out(page_base_b_out),
        .in_clk(ei_clk), .in_rst(ei_rst), .in_en(ei_en), .in_we(ei_we), .in_addr(ei_addr), .in_din(ei_din), .in_dout(ei_dout),
        .w_clk(ew_clk), .w_rst(ew_rst), .w_en(ew_en), .w_we(ew_we), .w_addr(ew_addr), .w_din(ew_din), .w_dout(ew_dout),
        .o_clk(eo_clk), .o_rst(eo_rst), .o_en(eo_en), .o_we(eo_we), .o_addr(eo_addr), .o_din(eo_din), .o_dout(eo_dout),
        .act_clk(a_clk), .act_rst(a_rst), .act_en(a_en), .act_we(a_we), .act_addr(a_addr), .act_din(a_din), .act_dout(a_dout),
        .wgt_clk(w_clk), .wgt_rst(w_rst), .wgt_en(w_en), .wgt_we(w_we), .wgt_addr(w_addr), .wgt_din(w_din), .wgt_dout(w_dout),
        .out_clk(o_clk), .out_rst(o_rst), .out_en(o_en), .out_we(o_we), .out_addr(o_addr), .out_din(o_din), .out_dout(o_dout));

    // port B models: byte address, 16 byte enables (all-or-nothing here), 1-cycle read
    always @(posedge clk) begin
        if (a_en) begin if (|a_we) act_mem[a_addr >> 4] <= a_din; a_dout <= act_mem[a_addr >> 4]; end
        if (o_en) begin if (|o_we) out_mem[o_addr >> 4] <= o_din; o_dout <= out_mem[o_addr >> 4]; end
        if (w_en) w_dout <= wgt_mem[w_addr >> 4];
    end

    // ---------------- AXI DataMover model (MM2S -> FIFO -> S2MM through the address map) ----------------
    // Latency per command pair: DM_LAT cycles + one cycle per 16-byte word (like DDR on the board).
    localparam integer DM_LAT = 60;
    reg         have_mm2s = 0, have_s2mm = 0;
    reg [103:0] c_mm2s, c_s2mm;
    integer     n, k, dm_wait = -1;
    reg [127:0] w;
    always @(posedge clk) begin
        mm2s_sts_v <= 0; s2mm_sts_v <= 0;
        mm2s_cmd_r <= !have_mm2s; s2mm_cmd_r <= !have_s2mm;
        if (mm2s_cmd_v && mm2s_cmd_r) begin have_mm2s <= 1; c_mm2s <= mm2s_cmd; mm2s_cmd_r <= 0; end
        if (s2mm_cmd_v && s2mm_cmd_r) begin have_s2mm <= 1; c_s2mm <= s2mm_cmd; s2mm_cmd_r <= 0; end
        if (have_mm2s && have_s2mm && dm_wait < 0) dm_wait = DM_LAT + (c_mm2s[22:0] >> 4);
        else if (dm_wait > 0) dm_wait = dm_wait - 1;
        if (have_mm2s && have_s2mm && dm_wait == 0) begin
            dm_wait = -1;
            if (c_mm2s[22:0] !== c_s2mm[22:0] || c_mm2s[23] !== 1'b1 || c_mm2s[30] !== 1'b1) begin
                $display("FAIL DataMover cmd format mm2s=%h s2mm=%h", c_mm2s, c_s2mm); errors = errors + 1;
            end
            n = c_mm2s[22:0] >> 4;
            for (k = 0; k < n; k = k + 1) begin
                mem_rd(c_mm2s[95:32] + 16 * k, w);
                mem_wr(c_s2mm[95:32] + 16 * k, w);
            end
            mm2s_sts <= 8'h80; s2mm_sts <= 8'h80; mm2s_sts_v <= 1; s2mm_sts_v <= 1;
            have_mm2s <= 0; have_s2mm <= 0;
            transfers = transfers + 1;
        end
    end

    // ---------------- tests ----------------
    integer errors = 0, transfers = 0, i, r, c;
    reg [7:0] exp_b, got_b;

    function [7:0] frame_byte(input integer a); frame_byte = (a * 7 + (a >> 9) * 3) & 8'hFF; endfunction
    function [7:0] ddr_byte(input [63:0] a);
        reg [127:0] q; begin q = ddr[ddr_idx(a)]; ddr_byte = q[(a & 15) * 8 +: 8]; end
    endfunction

    integer done_cnt = 0;
    always @(posedge clk) if (done_pulse) done_cnt = done_cnt + 1;

    task run(input [31:0] p);
        integer d0;
        begin
            transfers = 0;
            for (i = 0; i < 16384; i = i + 1) ddr[32768 + i] = 128'd0;   // clear output area (256 KB)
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
            if (transfers != n_exp) begin
                $display("FAIL prog %0d: %0d DataMover transfers, expected %0d", p, transfers, n_exp); errors = errors + 1;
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
                          p, op, rows, row_len, in_stride, transfers, cycles);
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
                          p, nbytes, nops, transfers, cycles);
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
                          p, transfers, cycles);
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
                          p, C, pixels, transfers, cycles);
        end
    endtask

    localparam [31:0] RQ1 = 32'hFB020003;     // REQUANT M=3 S=2 zp=-5
    localparam [31:0] RQ2 = 32'h03010002;     // REQUANT M=2 S=1 zp=3
    integer cyc4, cyc8;

    initial begin
        // input frame: 512 x 512 bytes of a known pattern at FRAME
        for (i = 0; i < 16384; i = i + 1) begin
            for (c = 0; c < 16; c = c + 1) w[c * 8 +: 8] = frame_byte(i * 16 + c);
            ddr[i] = w;
        end
        repeat (4) @(negedge clk); rst = 0;

        run(0); check_bytes(0, 16, 256, 256, 0, 0);                 // one 4 KB page
        expect_transfers(0, 2);                                     // contiguous rows -> 1 LOAD + 1 STORE command
        run(1); check_bytes(1, 32, 256, 256, 0, 0);                 // two layers, pages 0/1 -> 8/9
        run(2); check_bytes(2, 128, 512, 512, 0, 0);                // 128 x 512 in 16 tiles of 64 x 64
        expect_transfers(2, 2 * 16 * 64);                           // strided: one command pair per 64 B row
        run(3); check_op(3, 16, 256, 256, 0, 0, 8'h10, 32'd0);      // RELU
        run(4); check_op(4, 16, 256, 256, 0, 0, 8'h11, 32'd0);      // GELU (Q4.4 LUT)
        cyc4 = cycles;
        run(5); check_op(5, 16, 256, 256, 0, 0, 8'h12, RQ1);        // REQUANT m=3 s=2 zp=-5
        // phase 1: chaining and multi-tile layers
        run(6); check_chain(6, 4096, 0, 3, 8'h12, RQ1, 8'h11, 0, 8'h12, RQ2);   // fused on-chip
        expect_transfers(6, 2);                                     // 1 LOAD + 1 STORE for three ops
        run(7); check_chain(7, 4096, 32'h1000, 2, 8'h10, 0, 8'h11, 0, 8'h00, 0); // RELU -> GELU through DDR
        expect_transfers(7, 4);
        run(8); check_chain(8, 65536, 0, 1, 8'h11, 0, 8'h00, 0, 8'h00, 0);       // 64 KB GELU, 16 tiles
        expect_transfers(8, 32);
        cyc8 = cycles;
        run(9); check_chain(9, 65536, 32'h10000, 2, 8'h12, RQ1, 8'h11, 0, 8'h00, 0); // 64 KB REQUANT -> GELU
        expect_transfers(9, 64);
        // phase 2: residual block and ARGMAX
        run(10); check_residual(10);
        expect_transfers(10, 16 * 2 * 3 + 16);                      // 3 layers x 16 tiles x LOAD+STORE, + 16 second-input LOADs
        run(11); check_argmax(11, 32 * 32, 32);
        expect_transfers(11, 16);                                   // 8 tiles x (LOAD + STORE)
        $display("     overlap: 64 KB GELU in one start = %0d cycles; 16 separate 4 KB runs = %0d cycles (%0d%%)",
                 cyc8, 16 * cyc4, (100 * cyc8) / (16 * cyc4));
        if (cyc8 >= 16 * cyc4) begin $display("FAIL no overlap gain"); errors = errors + 1; end

        if (errors) $display("RESULT: FAIL (%0d errors)", errors);
        else        $display("RESULT: PASS");
        $finish;
    end

    initial begin #20000000; $display("RESULT: FAIL (timeout) state seq=%0d", u_seq.state); $finish; end
endmodule
