`timescale 1ns / 1ps

// STATUS regression: seg_accel_regs + layer_seq wired as in design_1 (soft_reset
// ORed into the CU reset), 2-cycle ROM model and a stub Loop Generator.
// Board bug found by simple_test [7]: after an error run, soft reset (and a new
// start) must leave STATUS.error = 0.
// Run from sim/:
//   iverilog -g2012 -o tb tb_status.v ../rtl/seg_accel_seq.v ../ip_repo/seg_accel_regs_1_0/hdl/*.v && vvp tb
module tb_status;
    reg clk = 0, rstn = 0;
    always #5 clk = ~clk;

    // AXI4-Lite master
    reg  [7:0]  awaddr = 0, araddr = 0;
    reg         awvalid = 0, wvalid = 0, bready = 0, arvalid = 0, rready = 0;
    reg  [31:0] wdata = 0;
    wire        awready, wready, bvalid, arready, rvalid;
    wire [1:0]  bresp, rresp;
    wire [31:0] rdata;

    wire        start, soft_reset, irq;
    wire [63:0] frame_addr, out_addr, weight_base;
    wire [31:0] prog_sel, stop_at, cur_layer, cycles, err_info;
    wire        busy, done, error, stopped, done_pulse;
    wire        prog_we; wire [7:0] prog_addr; wire [255:0] prog_wdata;

    seg_accel_regs regs (
        .start(start), .soft_reset(soft_reset), .frame_addr(frame_addr), .out_addr(out_addr),
        .weight_base(weight_base), .prog_sel(prog_sel), .stop_at(stop_at),
        .busy(busy), .done(done_pulse), .error(error), .cur_layer(cur_layer), .err_info(err_info), .irq(irq),
        .wdt_limit(), .perf_eng0_busy(1'b0), .perf_eng1_busy(1'b0), .perf_dm_busy(1'b0), .prog_we(prog_we), .prog_addr(prog_addr), .prog_wdata(prog_wdata),
        .s00_axi_aclk(clk), .s00_axi_aresetn(rstn),
        .s00_axi_awaddr(awaddr), .s00_axi_awprot(3'd0), .s00_axi_awvalid(awvalid), .s00_axi_awready(awready),
        .s00_axi_wdata(wdata), .s00_axi_wstrb(4'hF), .s00_axi_wvalid(wvalid), .s00_axi_wready(wready),
        .s00_axi_bresp(bresp), .s00_axi_bvalid(bvalid), .s00_axi_bready(bready),
        .s00_axi_araddr(araddr), .s00_axi_arprot(3'd0), .s00_axi_arvalid(arvalid), .s00_axi_arready(arready),
        .s00_axi_rdata(rdata), .s00_axi_rresp(rresp), .s00_axi_rvalid(rvalid), .s00_axi_rready(rready));

    // CU reset = peripheral_reset | soft_reset (cu_rst_or)
    wire cu_rst = !rstn || soft_reset;

    wire rom_en; wire [7:0] rom_addr; reg [255:0] rom_q1, rom_dout;
    reg [255:0] rom [0:255];
    initial $readmemh("../rtl/mem/desc_rom.mem", rom);
    // descriptor RAM (desc_rom as a Simple Dual Port RAM): port A written by the registers
    always @(posedge clk) if (rom_en) begin rom_q1 <= rom[rom_addr]; rom_dout <= rom_q1; end
    always @(posedge clk) if (prog_we) rom[prog_addr] <= prog_wdata;

    wire [255:0] desc; wire lg_start, lg1_start, lg_abort; reg lg_done = 0; reg [3:0] lg_cnt = 0;
    always @(posedge clk) begin
        lg_done <= 0;
        if (lg_start) lg_cnt <= 5;
        else if (lg_cnt != 0) begin lg_cnt <= lg_cnt - 1; if (lg_cnt == 1) lg_done <= 1; end
    end

    seg_accel_seq seq (
        .clk(clk), .rst(cu_rst), .start(start), .prog_sel(prog_sel), .stop_at(stop_at),
        .rom_en(rom_en), .rom_addr(rom_addr), .rom_dout(rom_dout),
        .desc(desc), .lg_abort(lg_abort),
        .lg_start(lg_start), .lg_done(lg_done), .lg_err(1'b0), .lg_err_code(8'd0), .lg_err_src(8'd0),
        .lg1_start(lg1_start), .lg1_done(1'b0), .lg1_err(1'b0), .lg1_err_code(8'd0), .lg1_err_src(8'd0),
        .dm_busy(1'b0),
        .busy(busy), .done(done), .error(error), .stopped(stopped), .done_pulse(done_pulse),
        .cur_layer(cur_layer), .cycles(cycles), .err_info(err_info));

    task axi_write(input [7:0] a, input [31:0] d);
        begin
            @(negedge clk); bready = 1;
            fork
                begin awaddr = a; awvalid = 1; @(posedge clk); while (!awready) @(posedge clk); #1 awvalid = 0; end
                begin wdata = d; wvalid = 1;   @(posedge clk); while (!wready)  @(posedge clk); #1 wvalid = 0; end
            join
            while (!bvalid) @(negedge clk);
            @(negedge clk); bready = 0;
        end
    endtask

    task axi_read(input [7:0] a, output [31:0] d);
        begin
            @(negedge clk); araddr = a; arvalid = 1; rready = 1;
            @(posedge clk); while (!arready) @(posedge clk);
            @(negedge clk); arvalid = 0;
            while (!rvalid) @(negedge clk);
            d = rdata;
            @(negedge clk); rready = 0;
        end
    endtask

    integer errors = 0;
    reg [31:0] v;

    task expect_status(input [31:0] exp, input [8*64-1:0] what);
        begin
            axi_read(6'h04, v);
            if (v !== exp) begin $display("FAIL %0s: STATUS=%h exp %h", what, v, exp); errors = errors + 1; end
            else             $display("ok   %0s: STATUS=%h", what, v);
        end
    endtask

    task run(input [31:0] p);
        integer t;
        begin
            axi_write(6'h28, p);
            axi_write(6'h00, 32'h1);
            t = 0;
            v = 1;
            while (v[0] && t < 200) begin axi_read(6'h04, v); t = t + 1; end
        end
    endtask

    initial begin
        repeat (4) @(negedge clk); rstn = 1;
        run(14);  expect_status(32'h6, "error run -> done+error (slot 0xE empty)");
        axi_write(6'h00, 32'h2);
        repeat (4) @(negedge clk);
        expect_status(32'h0, "soft reset clears STATUS");
        run(14);  expect_status(32'h6, "second error run");
        run(0);   expect_status(32'h2, "good run after error, no soft reset");
        run(0);   expect_status(32'h2, "good run again");

        // program RAM: write a new program into the empty slot 0xE at run time
        // (directory word 14 -> descriptor word 250 = program 0's layer), then run it
        begin : prog_ram
            reg [255:0] d;
            integer w;
            d = rom[rom[0][7:0]];                           // program 0: one TEST_COPY layer, LAST
            axi_write(6'h12 << 2, 32'd250);                 // PROG_ADDR = 250
            for (w = 0; w < 8; w = w + 1) axi_write((6'h14 + w) << 2, d[w*32 +: 32]);
            axi_write(6'h13 << 2, 32'h1);                   // PROG_CTRL: write
            axi_write(6'h12 << 2, 32'd14);                  // directory entry for PROG_SEL 14
            axi_write(6'h14 << 2, 32'd250);
            for (w = 1; w < 8; w = w + 1) axi_write((6'h14 + w) << 2, 32'd0);
            axi_write(6'h13 << 2, 32'h1);
        end
        run(14);  expect_status(32'h2, "program written at run time (slot 0xE) runs");
        if (errors) $display("RESULT: FAIL (%0d errors)", errors);
        else        $display("RESULT: PASS");
        $finish;
    end

    initial begin #200000; $display("RESULT: FAIL (timeout)"); $finish; end
endmodule
