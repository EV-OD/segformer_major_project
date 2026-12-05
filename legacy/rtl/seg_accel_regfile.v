// AXI4-Lite register file (16 x 32-bit). Register map: docs/ARCHITECTURE.md §4.
// Same handshake style as the Vivado "Create AXI4 Peripheral" template, with
// our edits: self-clearing CTRL.start / soft_reset, W1C IRQ_STATUS, RO status.
`timescale 1ns / 1ps

module seg_accel_regfile #(
    parameter integer ADDR_W = 6,
    parameter [31:0]  ID_VAL = 32'h5E6F_0001
) (
    (* X_INTERFACE_INFO = "xilinx.com:signal:clock:1.0 aclk CLK" *)
    (* X_INTERFACE_PARAMETER = "ASSOCIATED_BUSIF s_axi, ASSOCIATED_RESET aresetn:core_rst" *)
    input  wire              aclk,
    (* X_INTERFACE_INFO = "xilinx.com:signal:reset:1.0 aresetn RST" *)
    (* X_INTERFACE_PARAMETER = "POLARITY ACTIVE_LOW" *)
    input  wire              aresetn,

    input  wire [ADDR_W-1:0] s_axi_awaddr,
    input  wire [2:0]        s_axi_awprot,
    input  wire              s_axi_awvalid,
    output wire              s_axi_awready,
    input  wire [31:0]       s_axi_wdata,
    input  wire [3:0]        s_axi_wstrb,
    input  wire              s_axi_wvalid,
    output wire              s_axi_wready,
    output wire [1:0]        s_axi_bresp,
    output reg               s_axi_bvalid,
    input  wire              s_axi_bready,
    input  wire [ADDR_W-1:0] s_axi_araddr,
    input  wire [2:0]        s_axi_arprot,
    input  wire              s_axi_arvalid,
    output wire              s_axi_arready,
    output reg  [31:0]       s_axi_rdata,
    output wire [1:0]        s_axi_rresp,
    output reg               s_axi_rvalid,
    input  wire              s_axi_rready,

    (* X_INTERFACE_INFO = "xilinx.com:signal:interrupt:1.0 irq INTERRUPT" *)
    (* X_INTERFACE_PARAMETER = "SENSITIVITY LEVEL_HIGH" *)
    output reg               irq,

    // core reset for the CU / mover / engine: aresetn or CTRL.soft_reset
    (* X_INTERFACE_INFO = "xilinx.com:signal:reset:1.0 core_rst RST" *)
    (* X_INTERFACE_PARAMETER = "POLARITY ACTIVE_HIGH" *)
    output reg               core_rst = 1'b1,

    // to the Control Unit
    output reg               start_pulse,
    output wire [63:0]       frame_addr,
    output wire [63:0]       out_addr,
    output wire [63:0]       weight_base,
    output wire [3:0]        prog_sel,
    output wire [15:0]       stop_at,

    // from the Control Unit
    input  wire              st_busy,
    input  wire              st_done,
    input  wire              st_error,
    input  wire              st_stopped,
    input  wire              done_pulse,
    input  wire [15:0]       cur_layer,
    input  wire [31:0]       cycles,
    input  wire [31:0]       err_info
);

    localparam [3:0] R_CTRL = 4'h0, R_STATUS = 4'h1, R_IRQ_EN = 4'h2, R_IRQ_STS = 4'h3,
                     R_FRAME_LO = 4'h4, R_FRAME_HI = 4'h5, R_OUT_LO = 4'h6, R_OUT_HI = 4'h7,
                     R_WB_LO = 4'h8, R_WB_HI = 4'h9, R_PROG_SEL = 4'hA, R_STOP_AT = 4'hB,
                     R_CUR_LAYER = 4'hC, R_CYCLES = 4'hD, R_ID = 4'hE, R_ERR_INFO = 4'hF;

    reg [31:0] irq_en, irq_sts;
    reg        soft_reset_pulse;

    always @(posedge aclk) core_rst <= !aresetn || soft_reset_pulse;
    reg [31:0] frame_lo, frame_hi, out_lo, out_hi, wb_lo, wb_hi, prog_sel_r, stop_at_r;

    assign frame_addr  = {frame_hi, frame_lo};
    assign out_addr    = {out_hi, out_lo};
    assign weight_base = {wb_hi, wb_lo};
    assign prog_sel    = prog_sel_r[3:0];
    assign stop_at     = stop_at_r[15:0];

    // ---------------- write channel ----------------
    reg              aw_got, w_got;
    reg [ADDR_W-1:0] awaddr_q;
    reg [31:0]       wdata_q;
    reg [3:0]        wstrb_q;

    assign s_axi_awready = !aw_got && !s_axi_bvalid;
    assign s_axi_wready  = !w_got  && !s_axi_bvalid;
    assign s_axi_bresp   = 2'b00;

    wire       do_write = aw_got && w_got;
    wire [3:0] wreg     = awaddr_q[5:2];

    function [31:0] apply_strb(input [31:0] old, input [31:0] new, input [3:0] strb);
        integer i;
        begin
            for (i = 0; i < 4; i = i + 1)
                apply_strb[i*8 +: 8] = strb[i] ? new[i*8 +: 8] : old[i*8 +: 8];
        end
    endfunction

    always @(posedge aclk) begin
        if (!aresetn) begin
            aw_got <= 1'b0;  w_got <= 1'b0;  s_axi_bvalid <= 1'b0;
            awaddr_q <= 0;   wdata_q <= 0;   wstrb_q <= 0;
            irq_en <= 0;     irq_sts <= 0;
            frame_lo <= 0;   frame_hi <= 0;  out_lo <= 0; out_hi <= 0;
            wb_lo <= 0;      wb_hi <= 0;     prog_sel_r <= 0; stop_at_r <= 0;
            start_pulse <= 1'b0; soft_reset_pulse <= 1'b0;
            irq <= 1'b0;
        end else begin
            start_pulse      <= 1'b0;
            soft_reset_pulse <= 1'b0;

            if (s_axi_awvalid && s_axi_awready) begin aw_got <= 1'b1; awaddr_q <= s_axi_awaddr; end
            if (s_axi_wvalid  && s_axi_wready)  begin w_got  <= 1'b1; wdata_q <= s_axi_wdata; wstrb_q <= s_axi_wstrb; end
            if (s_axi_bvalid  && s_axi_bready)  s_axi_bvalid <= 1'b0;

            if (do_write) begin
                aw_got <= 1'b0;
                w_got  <= 1'b0;
                s_axi_bvalid <= 1'b1;
                case (wreg)
                    R_CTRL: if (wstrb_q[0]) begin
                        start_pulse      <= wdata_q[0];
                        soft_reset_pulse <= wdata_q[1];
                    end
                    R_IRQ_EN:   irq_en     <= apply_strb(irq_en,     wdata_q, wstrb_q);
                    R_IRQ_STS:  irq_sts    <= irq_sts & ~apply_strb(32'd0, wdata_q, wstrb_q);
                    R_FRAME_LO: frame_lo   <= apply_strb(frame_lo,   wdata_q, wstrb_q);
                    R_FRAME_HI: frame_hi   <= apply_strb(frame_hi,   wdata_q, wstrb_q);
                    R_OUT_LO:   out_lo     <= apply_strb(out_lo,     wdata_q, wstrb_q);
                    R_OUT_HI:   out_hi     <= apply_strb(out_hi,     wdata_q, wstrb_q);
                    R_WB_LO:    wb_lo      <= apply_strb(wb_lo,      wdata_q, wstrb_q);
                    R_WB_HI:    wb_hi      <= apply_strb(wb_hi,      wdata_q, wstrb_q);
                    R_PROG_SEL: prog_sel_r <= apply_strb(prog_sel_r, wdata_q, wstrb_q);
                    R_STOP_AT:  stop_at_r  <= apply_strb(stop_at_r,  wdata_q, wstrb_q);
                    default: ; // read-only registers ignore writes
                endcase
            end

            // done sets IRQ_STATUS[0]; a set in the same cycle as a W1C wins
            if (done_pulse) irq_sts[0] <= 1'b1;

            irq <= irq_en[0] & irq_sts[0];
        end
    end

    // ---------------- read channel ----------------
    assign s_axi_arready = !s_axi_rvalid;
    assign s_axi_rresp   = 2'b00;

    always @(posedge aclk) begin
        if (!aresetn) begin
            s_axi_rvalid <= 1'b0;
            s_axi_rdata  <= 32'd0;
        end else begin
            if (s_axi_rvalid && s_axi_rready) s_axi_rvalid <= 1'b0;
            if (s_axi_arvalid && s_axi_arready) begin
                s_axi_rvalid <= 1'b1;
                case (s_axi_araddr[5:2])
                    R_CTRL:      s_axi_rdata <= 32'd0;
                    R_STATUS:    s_axi_rdata <= {28'd0, st_stopped, st_error, st_done, st_busy};
                    R_IRQ_EN:    s_axi_rdata <= irq_en;
                    R_IRQ_STS:   s_axi_rdata <= irq_sts;
                    R_FRAME_LO:  s_axi_rdata <= frame_lo;
                    R_FRAME_HI:  s_axi_rdata <= frame_hi;
                    R_OUT_LO:    s_axi_rdata <= out_lo;
                    R_OUT_HI:    s_axi_rdata <= out_hi;
                    R_WB_LO:     s_axi_rdata <= wb_lo;
                    R_WB_HI:     s_axi_rdata <= wb_hi;
                    R_PROG_SEL:  s_axi_rdata <= prog_sel_r;
                    R_STOP_AT:   s_axi_rdata <= stop_at_r;
                    R_CUR_LAYER: s_axi_rdata <= {16'd0, cur_layer};
                    R_CYCLES:    s_axi_rdata <= cycles;
                    R_ID:        s_axi_rdata <= ID_VAL;
                    R_ERR_INFO:  s_axi_rdata <= err_info;
                endcase
            end
        end
    end

endmodule
