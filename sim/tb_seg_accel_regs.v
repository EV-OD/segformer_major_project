`timescale 1 ns / 1 ps

// Self-checking testbench for the seg_accel_regs IP (AXI4-Lite register file).
// Run: iverilog -g2012 -o tb tb_seg_accel_regs.v ../ip_repo/seg_accel_regs_1_0/hdl/*.v && vvp tb
module tb_seg_accel_regs;
	reg clk = 0, rstn = 0;
	always #5 clk = ~clk;

	reg  [7:0]  awaddr = 0, araddr = 0;
	reg         awvalid = 0, wvalid = 0, bready = 0, arvalid = 0, rready = 0;
	reg  [31:0] wdata = 0;
	reg  [3:0]  wstrb = 0;
	wire        awready, wready, bvalid, arready, rvalid;
	wire [1:0]  bresp, rresp;
	wire [31:0] rdata;

	wire        start, soft_reset, irq;
	wire [63:0] frame_addr, out_addr, weight_base;
	wire [31:0] prog_sel, stop_at;
	reg         busy = 0, done = 0, error = 0;
	reg  [31:0] cur_layer = 32'h0000_0007, err_info = 32'hE0E0_0001;
	wire [31:0] wdt_limit;
	wire        prog_we;
	wire [7:0]  prog_addr;
	wire [255:0] prog_wdata;
	reg         pe0 = 0, pe1 = 0, pdm = 0;

	seg_accel_regs dut (
		.start(start), .soft_reset(soft_reset), .frame_addr(frame_addr), .out_addr(out_addr),
		.weight_base(weight_base), .prog_sel(prog_sel), .stop_at(stop_at),
		.busy(busy), .done(done), .error(error), .cur_layer(cur_layer), .err_info(err_info), .irq(irq),
		.wdt_limit(wdt_limit), .perf_eng0_busy(pe0), .perf_eng1_busy(pe1), .perf_dm_busy(pdm), .prog_we(prog_we), .prog_addr(prog_addr), .prog_wdata(prog_wdata),
		.s00_axi_aclk(clk), .s00_axi_aresetn(rstn),
		.s00_axi_awaddr(awaddr), .s00_axi_awprot(3'd0), .s00_axi_awvalid(awvalid), .s00_axi_awready(awready),
		.s00_axi_wdata(wdata), .s00_axi_wstrb(wstrb), .s00_axi_wvalid(wvalid), .s00_axi_wready(wready),
		.s00_axi_bresp(bresp), .s00_axi_bvalid(bvalid), .s00_axi_bready(bready),
		.s00_axi_araddr(araddr), .s00_axi_arprot(3'd0), .s00_axi_arvalid(arvalid), .s00_axi_arready(arready),
		.s00_axi_rdata(rdata), .s00_axi_rresp(rresp), .s00_axi_rvalid(rvalid), .s00_axi_rready(rready));

	integer errors = 0, i;
	integer start_pulses = 0, prog_pulses = 0;
	reg [255:0] prog_seen;
	reg [7:0]   prog_addr_seen;
	always @(posedge clk) if (start) start_pulses = start_pulses + 1;
	always @(posedge clk) if (prog_we) begin prog_pulses = prog_pulses + 1; prog_seen = prog_wdata; prog_addr_seen = prog_addr; end

	// AXI write; data_first=1 sends W two cycles before AW
	task axi_write(input [7:0] a, input [31:0] d, input [3:0] s, input data_first);
		begin
			@(negedge clk);
			bready = 1;
			fork
				begin	// AW channel
					if (data_first) repeat (2) @(negedge clk);
					awaddr = a; awvalid = 1;
					@(posedge clk); while (!awready) @(posedge clk);
					#1 awvalid = 0;
				end
				begin	// W channel
					wdata = d; wstrb = s; wvalid = 1;
					@(posedge clk); while (!wready) @(posedge clk);
					#1 wvalid = 0;
				end
			join
			while (!bvalid) @(negedge clk);
			@(negedge clk); bready = 0;
		end
	endtask

	task axi_read(input [7:0] a, output [31:0] d);
		begin
			@(negedge clk);
			araddr = a; arvalid = 1; rready = 1;
			@(posedge clk); while (!arready) @(posedge clk);
			@(negedge clk); arvalid = 0;
			while (!rvalid) @(negedge clk);
			d = rdata;
			@(negedge clk); rready = 0;
		end
	endtask

	task check(input [7:0] a, input [31:0] exp, input [8*24-1:0] name);
		reg [31:0] v;
		begin
			axi_read(a, v);
			if (v !== exp) begin
				$display("FAIL %0s @0x%02h: got 0x%08h exp 0x%08h", name, a, v, exp);
				errors = errors + 1;
			end else
				$display("ok   %0s @0x%02h = 0x%08h", name, a, v);
		end
	endtask

	initial begin
		repeat (4) @(negedge clk); rstn = 1;

		check(6'h38, 32'h5E6F_0001, "ID");

		// RW registers, one of them with W before AW
		axi_write(6'h10, 32'h0000_1000, 4'hF, 0);
		axi_write(6'h14, 32'h0000_0008, 4'hF, 1);
		axi_write(6'h18, 32'hA140_0000, 4'hF, 0);
		axi_write(6'h20, 32'h1234_5678, 4'hF, 0);
		axi_write(6'h20, 32'hFFFF_FFFF, 4'b0001, 0);	// byte write: only [7:0]
		axi_write(6'h28, 32'h0000_000F, 4'hF, 0);
		axi_write(6'h2C, 32'h0000_0003, 4'hF, 0);
		check(6'h10, 32'h0000_1000, "FRAME_ADDR_LO");
		check(6'h14, 32'h0000_0008, "FRAME_ADDR_HI (W first)");
		check(6'h18, 32'hA140_0000, "OUT_ADDR_LO");
		check(6'h20, 32'h1234_56FF, "WEIGHT_LO (byte strb)");
		check(6'h28, 32'h0000_000F, "PROG_SEL");
		check(6'h2C, 32'h0000_0003, "STOP_AT");
		if (frame_addr !== 64'h0000_0008_0000_1000) begin $display("FAIL frame_addr port"); errors = errors + 1; end

		// RO registers ignore writes
		axi_write(6'h38, 32'hDEAD_BEEF, 4'hF, 0);
		check(6'h38, 32'h5E6F_0001, "ID after write");
		check(6'h30, 32'h0000_0007, "CUR_LAYER");
		check(6'h3C, 32'hE0E0_0001, "ERR_INFO");

		// start is a single pulse; run 10 busy cycles then DONE
		axi_write(6'h08, 32'h1, 4'hF, 0);		// IRQ_EN
		axi_write(6'h00, 32'h1, 4'hF, 0);		// start
		@(negedge clk);
		if (start_pulses !== 1) begin $display("FAIL start pulses = %0d", start_pulses); errors = errors + 1; end
		check(6'h00, 32'h0, "CTRL reads 0");
		busy = 1; repeat (10) @(negedge clk); busy = 0;
		check(6'h04, 32'h0, "STATUS before done");
		done = 1; @(negedge clk); done = 0;
		check(6'h04, 32'h2, "STATUS done sticky");
		check(6'h34, 32'd10, "CYCLES");
		check(6'h0C, 32'h1, "IRQ_STATUS pending");
		if (irq !== 1'b1) begin $display("FAIL irq not high"); errors = errors + 1; end

		// W1C clears the interrupt; writing 0 does not
		axi_write(6'h0C, 32'h0, 4'hF, 0);
		check(6'h0C, 32'h1, "IRQ_STATUS write 0");
		axi_write(6'h0C, 32'h1, 4'hF, 0);
		check(6'h0C, 32'h0, "IRQ_STATUS after W1C");
		if (irq !== 1'b0) begin $display("FAIL irq still high"); errors = errors + 1; end

		// error is sticky, next start clears done/error/cycles
		error = 1; @(negedge clk); error = 0;
		check(6'h04, 32'h6, "STATUS done+error");
		axi_write(6'h00, 32'h1, 4'hF, 0);
		check(6'h04, 32'h0, "STATUS after start");
		check(6'h34, 32'h0, "CYCLES after start");

		// v2 registers
		check(8'h40, 32'h0003_0000, "VERSION");
		axi_write(8'h44, 32'd5000, 4'hF, 0);
		check(8'h44, 32'd5000, "WDT_LIMIT");
		if (wdt_limit !== 32'd5000) begin $display("FAIL wdt_limit port"); errors = errors + 1; end
		axi_write(8'h48, 32'h0000_0023, 4'hF, 0);                      // PROG_ADDR = 0x23
		for (i = 0; i < 8; i = i + 1) axi_write(8'h50 + 4 * i, 32'hD0000000 | i, 4'hF, 0);
		check(8'h5C, 32'hD000_0003, "PROG_DATA3");
		if (prog_pulses !== 0) begin $display("FAIL prog_we before PROG_CTRL"); errors = errors + 1; end
		axi_write(8'h4C, 32'h1, 4'hF, 0);                              // PROG_CTRL: write
		repeat (2) @(negedge clk);
		if (prog_pulses !== 1 || prog_addr_seen !== 8'h23 ||
		    prog_seen !== {32'hD0000007, 32'hD0000006, 32'hD0000005, 32'hD0000004,
		                   32'hD0000003, 32'hD0000002, 32'hD0000001, 32'hD0000000}) begin
			$display("FAIL prog write: pulses %0d addr %h data %h", prog_pulses, prog_addr_seen, prog_seen); errors = errors + 1;
		end else $display("ok   descriptor RAM write: one prog_we pulse, addr 0x23, 256 bits");
		check(8'h4C, 32'h0, "PROG_CTRL reads 0");
		check(8'h38, 32'h5E6F_0001, "ID still at 0x38");

		// v3 performance counters: count while busy, cleared by start
		axi_write(6'h00, 32'h1, 4'hF, 0);
		@(negedge clk); busy = 1;
		pe0 = 1;           repeat (10) @(negedge clk);
		pe1 = 1;           repeat (5)  @(negedge clk);
		pe0 = 0; pdm = 1;  repeat (7)  @(negedge clk);
		busy = 0;          repeat (3)  @(negedge clk);	// not counted
		pe1 = 0; pdm = 0;
		check(8'h70, 32'd15, "PERF_ENG0");
		check(8'h74, 32'd12, "PERF_ENG1");
		check(8'h78, 32'd5,  "PERF_BOTH");
		check(8'h7C, 32'd7,  "PERF_DM");
		axi_write(6'h00, 32'h1, 4'hF, 0);
		check(8'h70, 32'd0,  "PERF_ENG0 after start");

		if (errors) $display("RESULT: FAIL (%0d errors)", errors);
		else        $display("RESULT: PASS");
		$finish;
	end

	initial begin #200000; $display("RESULT: FAIL (timeout)"); $finish; end
endmodule
