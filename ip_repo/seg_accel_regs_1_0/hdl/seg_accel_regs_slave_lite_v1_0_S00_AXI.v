
`timescale 1 ns / 1 ps

// seg_accel_regs: AXI4-Lite control/status registers of the SegFormer accelerator.
//
// Register map (32-bit registers, byte offsets):
//   0x00 CTRL         W   [0] start (pulse), [1] soft_reset (pulse); reads 0
//   0x04 STATUS       RO  [0] busy (live), [1] done (sticky), [2] error (sticky)
//   0x08 IRQ_EN       RW  [0] enable done interrupt
//   0x0C IRQ_STATUS   W1C [0] done pending; irq = IRQ_EN[0] & IRQ_STATUS[0]
//   0x10 FRAME_ADDR_LO  RW    0x14 FRAME_ADDR_HI  RW
//   0x18 OUT_ADDR_LO    RW    0x1C OUT_ADDR_HI    RW
//   0x20 WEIGHT_BASE_LO RW    0x24 WEIGHT_BASE_HI RW
//   0x28 PROG_SEL     RW
//   0x2C STOP_AT      RW  0 = run all layers
//   0x30 CUR_LAYER    RO  from CU
//   0x34 CYCLES       RO  clock cycles counted while busy (cleared on start)
//   0x38 ID           RO  0x5E6F_0001
//   0x3C ERR_INFO     RO  from CU
//
// start clears STATUS.done, STATUS.error and CYCLES; soft_reset clears them and IRQ_STATUS.

	module seg_accel_regs_slave_lite_v1_0_S00_AXI #
	(
		// Users to add parameters here
		parameter [31:0] ID_VALUE = 32'h5E6F_0001,
		// User parameters ends
		// Do not modify the parameters beyond this line

		// Width of S_AXI data bus
		parameter integer C_S_AXI_DATA_WIDTH	= 32,
		// Width of S_AXI address bus
		parameter integer C_S_AXI_ADDR_WIDTH	= 6
	)
	(
		// Users to add ports here
		// to Control Unit
		output wire        START,
		output wire        SOFT_RESET,
		output wire [63:0] FRAME_ADDR,
		output wire [63:0] OUT_ADDR,
		output wire [63:0] WEIGHT_BASE,
		output wire [31:0] PROG_SEL,
		output wire [31:0] STOP_AT,
		// from Control Unit
		input  wire        BUSY,
		input  wire        DONE,		// one-cycle pulse when a run finishes
		input  wire        ERROR,		// one-cycle pulse (or level) on error
		input  wire [31:0] CUR_LAYER,
		input  wire [31:0] ERR_INFO,
		// to PS GIC (level, active high)
		output wire        IRQ,
		// User ports ends
		// Do not modify the ports beyond this line

		// Global Clock Signal
		input wire  S_AXI_ACLK,
		// Global Reset Signal. This Signal is Active LOW
		input wire  S_AXI_ARESETN,
		// Write address (issued by master, acceped by Slave)
		input wire [C_S_AXI_ADDR_WIDTH-1 : 0] S_AXI_AWADDR,
		// Write channel Protection type.
		input wire [2 : 0] S_AXI_AWPROT,
		// Write address valid.
		input wire  S_AXI_AWVALID,
		// Write address ready.
		output wire  S_AXI_AWREADY,
		// Write data (issued by master, acceped by Slave)
		input wire [C_S_AXI_DATA_WIDTH-1 : 0] S_AXI_WDATA,
		// Write strobes: one bit per byte lane of WDATA.
		input wire [(C_S_AXI_DATA_WIDTH/8)-1 : 0] S_AXI_WSTRB,
		// Write valid.
		input wire  S_AXI_WVALID,
		// Write ready.
		output wire  S_AXI_WREADY,
		// Write response.
		output wire [1 : 0] S_AXI_BRESP,
		// Write response valid.
		output wire  S_AXI_BVALID,
		// Response ready.
		input wire  S_AXI_BREADY,
		// Read address (issued by master, acceped by Slave)
		input wire [C_S_AXI_ADDR_WIDTH-1 : 0] S_AXI_ARADDR,
		// Read channel Protection type.
		input wire [2 : 0] S_AXI_ARPROT,
		// Read address valid.
		input wire  S_AXI_ARVALID,
		// Read address ready.
		output wire  S_AXI_ARREADY,
		// Read data (issued by slave)
		output wire [C_S_AXI_DATA_WIDTH-1 : 0] S_AXI_RDATA,
		// Read response.
		output wire [1 : 0] S_AXI_RRESP,
		// Read valid.
		output wire  S_AXI_RVALID,
		// Read ready.
		input wire  S_AXI_RREADY
	);

	// register indices (byte offset / 4)
	localparam [3:0] R_CTRL        = 4'h0,
	                 R_STATUS      = 4'h1,
	                 R_IRQ_EN      = 4'h2,
	                 R_IRQ_STATUS  = 4'h3,
	                 R_FRAME_LO    = 4'h4,
	                 R_FRAME_HI    = 4'h5,
	                 R_OUT_LO      = 4'h6,
	                 R_OUT_HI      = 4'h7,
	                 R_WEIGHT_LO   = 4'h8,
	                 R_WEIGHT_HI   = 4'h9,
	                 R_PROG_SEL    = 4'hA,
	                 R_STOP_AT     = 4'hB,
	                 R_CUR_LAYER   = 4'hC,
	                 R_CYCLES      = 4'hD,
	                 R_ID          = 4'hE,
	                 R_ERR_INFO    = 4'hF;

	localparam integer ADDR_LSB = 2;	// 32-bit registers: address bits [5:2] pick the register

	// byte-lane merge: keep old bytes whose strobe is 0
	function [31:0] apply_wstrb;
		input [31:0] old_val;
		input [31:0] new_val;
		input [3:0]  strb;
		integer b;
		begin
			for (b = 0; b < 4; b = b + 1)
				apply_wstrb[b*8 +: 8] = strb[b] ? new_val[b*8 +: 8] : old_val[b*8 +: 8];
		end
	endfunction

	//------------------------------------------------------------------
	// Write channel: accept AW and W independently (in any order),
	// write the register once both are held, then send B.
	//------------------------------------------------------------------
	reg                          aw_held;
	reg                          w_held;
	reg [C_S_AXI_ADDR_WIDTH-1:0] awaddr_q;
	reg [31:0]                   wdata_q;
	reg [3:0]                    wstrb_q;
	reg                          bvalid_q;

	wire       wr_en  = aw_held & w_held & ~bvalid_q;
	wire [3:0] wr_idx = awaddr_q[ADDR_LSB +: 4];

	assign S_AXI_AWREADY = ~aw_held;
	assign S_AXI_WREADY  = ~w_held;
	assign S_AXI_BVALID  = bvalid_q;
	assign S_AXI_BRESP   = 2'b00;	// OKAY

	always @(posedge S_AXI_ACLK) begin
		if (S_AXI_ARESETN == 1'b0) begin
			aw_held  <= 1'b0;
			w_held   <= 1'b0;
			bvalid_q <= 1'b0;
			awaddr_q <= 0;
			wdata_q  <= 0;
			wstrb_q  <= 0;
		end else begin
			if (S_AXI_AWVALID && !aw_held) begin
				aw_held  <= 1'b1;
				awaddr_q <= S_AXI_AWADDR;
			end
			if (S_AXI_WVALID && !w_held) begin
				w_held  <= 1'b1;
				wdata_q <= S_AXI_WDATA;
				wstrb_q <= S_AXI_WSTRB;
			end
			if (wr_en) begin
				aw_held  <= 1'b0;
				w_held   <= 1'b0;
				bvalid_q <= 1'b1;
			end else if (bvalid_q && S_AXI_BREADY) begin
				bvalid_q <= 1'b0;
			end
		end
	end

	//------------------------------------------------------------------
	// Registers
	//------------------------------------------------------------------
	reg        start_q;
	reg        soft_reset_q;
	reg        irq_en_q;
	reg        irq_pending_q;
	reg        done_q;
	reg        error_q;
	reg [31:0] frame_lo_q,  frame_hi_q;
	reg [31:0] out_lo_q,    out_hi_q;
	reg [31:0] weight_lo_q, weight_hi_q;
	reg [31:0] prog_sel_q;
	reg [31:0] stop_at_q;
	reg [31:0] cycles_q;

	wire wr_start      = wr_en && wr_idx == R_CTRL       && wstrb_q[0] && wdata_q[0];
	wire wr_soft_reset = wr_en && wr_idx == R_CTRL       && wstrb_q[0] && wdata_q[1];
	wire wr_irq_clear  = wr_en && wr_idx == R_IRQ_STATUS && wstrb_q[0] && wdata_q[0];

	always @(posedge S_AXI_ACLK) begin
		if (S_AXI_ARESETN == 1'b0) begin
			start_q       <= 1'b0;
			soft_reset_q  <= 1'b0;
			irq_en_q      <= 1'b0;
			irq_pending_q <= 1'b0;
			done_q        <= 1'b0;
			error_q       <= 1'b0;
			frame_lo_q    <= 0;  frame_hi_q  <= 0;
			out_lo_q      <= 0;  out_hi_q    <= 0;
			weight_lo_q   <= 0;  weight_hi_q <= 0;
			prog_sel_q    <= 0;
			stop_at_q     <= 0;
			cycles_q      <= 0;
		end else begin
			// CTRL bits are one-cycle pulses
			start_q      <= wr_start;
			soft_reset_q <= wr_soft_reset;

			// plain read/write registers
			if (wr_en) begin
				case (wr_idx)
					R_IRQ_EN:    if (wstrb_q[0]) irq_en_q <= wdata_q[0];
					R_FRAME_LO:  frame_lo_q  <= apply_wstrb(frame_lo_q,  wdata_q, wstrb_q);
					R_FRAME_HI:  frame_hi_q  <= apply_wstrb(frame_hi_q,  wdata_q, wstrb_q);
					R_OUT_LO:    out_lo_q    <= apply_wstrb(out_lo_q,    wdata_q, wstrb_q);
					R_OUT_HI:    out_hi_q    <= apply_wstrb(out_hi_q,    wdata_q, wstrb_q);
					R_WEIGHT_LO: weight_lo_q <= apply_wstrb(weight_lo_q, wdata_q, wstrb_q);
					R_WEIGHT_HI: weight_hi_q <= apply_wstrb(weight_hi_q, wdata_q, wstrb_q);
					R_PROG_SEL:  prog_sel_q  <= apply_wstrb(prog_sel_q,  wdata_q, wstrb_q);
					R_STOP_AT:   stop_at_q   <= apply_wstrb(stop_at_q,   wdata_q, wstrb_q);
					default: ;	// CTRL, IRQ_STATUS and RO registers are handled elsewhere
				endcase
			end

			// sticky status: cleared by start / soft_reset, set by the CU
			if (wr_start || wr_soft_reset) begin
				done_q  <= 1'b0;
				error_q <= 1'b0;
			end
			if (DONE)  done_q  <= 1'b1;
			if (ERROR) error_q <= 1'b1;

			// interrupt pending: a DONE in the same cycle wins over the clear
			if (wr_irq_clear || wr_soft_reset) irq_pending_q <= 1'b0;
			if (DONE)                          irq_pending_q <= 1'b1;

			// cycle counter
			if (wr_start || wr_soft_reset) cycles_q <= 0;
			else if (BUSY)                 cycles_q <= cycles_q + 1'b1;
		end
	end

	//------------------------------------------------------------------
	// Read channel: latch the selected register when AR is accepted.
	//------------------------------------------------------------------
	reg        rvalid_q;
	reg [31:0] rdata_q;

	wire [3:0] rd_idx = S_AXI_ARADDR[ADDR_LSB +: 4];

	assign S_AXI_ARREADY = ~rvalid_q;
	assign S_AXI_RVALID  = rvalid_q;
	assign S_AXI_RDATA   = rdata_q;
	assign S_AXI_RRESP   = 2'b00;	// OKAY

	always @(posedge S_AXI_ACLK) begin
		if (S_AXI_ARESETN == 1'b0) begin
			rvalid_q <= 1'b0;
			rdata_q  <= 0;
		end else if (S_AXI_ARVALID && !rvalid_q) begin
			rvalid_q <= 1'b1;
			case (rd_idx)
				R_CTRL:       rdata_q <= 32'd0;
				R_STATUS:     rdata_q <= {29'd0, error_q, done_q, BUSY};
				R_IRQ_EN:     rdata_q <= {31'd0, irq_en_q};
				R_IRQ_STATUS: rdata_q <= {31'd0, irq_pending_q};
				R_FRAME_LO:   rdata_q <= frame_lo_q;
				R_FRAME_HI:   rdata_q <= frame_hi_q;
				R_OUT_LO:     rdata_q <= out_lo_q;
				R_OUT_HI:     rdata_q <= out_hi_q;
				R_WEIGHT_LO:  rdata_q <= weight_lo_q;
				R_WEIGHT_HI:  rdata_q <= weight_hi_q;
				R_PROG_SEL:   rdata_q <= prog_sel_q;
				R_STOP_AT:    rdata_q <= stop_at_q;
				R_CUR_LAYER:  rdata_q <= CUR_LAYER;
				R_CYCLES:     rdata_q <= cycles_q;
				R_ID:         rdata_q <= ID_VALUE;
				R_ERR_INFO:   rdata_q <= ERR_INFO;
			endcase
		end else if (rvalid_q && S_AXI_RREADY) begin
			rvalid_q <= 1'b0;
		end
	end

	//------------------------------------------------------------------
	// Outputs to the Control Unit and the PS
	//------------------------------------------------------------------
	assign START       = start_q;
	assign SOFT_RESET  = soft_reset_q;
	assign FRAME_ADDR  = {frame_hi_q,  frame_lo_q};
	assign OUT_ADDR    = {out_hi_q,    out_lo_q};
	assign WEIGHT_BASE = {weight_hi_q, weight_lo_q};
	assign PROG_SEL    = prog_sel_q;
	assign STOP_AT     = stop_at_q;
	assign IRQ         = irq_en_q & irq_pending_q;

	endmodule
