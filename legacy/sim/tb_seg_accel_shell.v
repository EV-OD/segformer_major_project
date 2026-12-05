// Shell test: AXI-Lite access as the CPU would do it, DDR = axi_mem_model.
// Checks register access, irq + W1C, STOP_AT, error paths, and that LOAD ->
// COMPUTE(copy) -> STORE really moves data DDR -> page -> page -> DDR,
// including 4 KB-split bursts and a 2D strided tile cut-out.
// Needs desc_rom.mem in the run directory.
`timescale 1ns / 1ps

module tb_seg_accel_shell;

    reg clk = 0, aresetn = 0;
    always #2 clk = ~clk;   // 250 MHz

    // memory map of the 1 MB model (word index = addr[19:4])
    localparam [31:0] DDR      = 32'h1000_0000;
    localparam [31:0] FRAME    = DDR + 32'h0000_0000;
    localparam [31:0] OUT0     = DDR + 32'h0008_0000;
    localparam [31:0] OUT1     = DDR + 32'h0009_0000;
    localparam [31:0] OUT2     = DDR + 32'h000A_0000;
    localparam [31:0] OUT3     = DDR + 32'h000B_0000;
    localparam [31:0] ERR_REGN = DDR + 32'h000F_0000;   // model answers SLVERR

    reg  [5:0]  awaddr = 0, araddr = 0;
    reg         awvalid = 0, wvalid = 0, bready = 1, arvalid = 0, rready = 1;
    reg  [31:0] wdata = 0;
    wire        awready, wready, bvalid, arready, rvalid, irq;
    wire [31:0] rdata;
    wire [1:0]  bresp, rresp;

    wire [39:0]  m_araddr, m_awaddr;
    wire [7:0]   m_arlen, m_awlen;
    wire [2:0]   m_arsize, m_awsize;
    wire [1:0]   m_arburst, m_awburst, m_rresp, m_bresp;
    wire         m_arvalid, m_arready, m_rlast, m_rvalid, m_rready;
    wire         m_awvalid, m_awready, m_wlast, m_wvalid, m_wready, m_bvalid, m_bready;
    wire [127:0] m_rdata, m_wdata;
    wire [15:0]  m_wstrb;

    seg_accel_shell dut (
        .aclk(clk), .aresetn(aresetn), .irq(irq),
        .s_axi_ctrl_awaddr(awaddr), .s_axi_ctrl_awprot(3'd0), .s_axi_ctrl_awvalid(awvalid), .s_axi_ctrl_awready(awready),
        .s_axi_ctrl_wdata(wdata), .s_axi_ctrl_wstrb(4'hF), .s_axi_ctrl_wvalid(wvalid), .s_axi_ctrl_wready(wready),
        .s_axi_ctrl_bresp(bresp), .s_axi_ctrl_bvalid(bvalid), .s_axi_ctrl_bready(bready),
        .s_axi_ctrl_araddr(araddr), .s_axi_ctrl_arprot(3'd0), .s_axi_ctrl_arvalid(arvalid), .s_axi_ctrl_arready(arready),
        .s_axi_ctrl_rdata(rdata), .s_axi_ctrl_rresp(rresp), .s_axi_ctrl_rvalid(rvalid), .s_axi_ctrl_rready(rready),
        .m_axi_rd_araddr(m_araddr), .m_axi_rd_arlen(m_arlen), .m_axi_rd_arsize(m_arsize), .m_axi_rd_arburst(m_arburst),
        .m_axi_rd_arcache(), .m_axi_rd_arprot(), .m_axi_rd_arvalid(m_arvalid), .m_axi_rd_arready(m_arready),
        .m_axi_rd_rdata(m_rdata), .m_axi_rd_rresp(m_rresp), .m_axi_rd_rlast(m_rlast), .m_axi_rd_rvalid(m_rvalid),
        .m_axi_rd_rready(m_rready),
        .m_axi_wr_awaddr(m_awaddr), .m_axi_wr_awlen(m_awlen), .m_axi_wr_awsize(m_awsize), .m_axi_wr_awburst(m_awburst),
        .m_axi_wr_awcache(), .m_axi_wr_awprot(), .m_axi_wr_awvalid(m_awvalid), .m_axi_wr_awready(m_awready),
        .m_axi_wr_wdata(m_wdata), .m_axi_wr_wstrb(m_wstrb), .m_axi_wr_wlast(m_wlast), .m_axi_wr_wvalid(m_wvalid),
        .m_axi_wr_wready(m_wready), .m_axi_wr_bresp(m_bresp), .m_axi_wr_bvalid(m_bvalid), .m_axi_wr_bready(m_bready));

    axi_mem_model #(.ADDR_W(40)) ddr (
        .clk(clk), .aresetn(aresetn),
        .araddr(m_araddr), .arlen(m_arlen), .arsize(m_arsize), .arburst(m_arburst), .arvalid(m_arvalid),
        .arready(m_arready), .rdata(m_rdata), .rresp(m_rresp), .rlast(m_rlast), .rvalid(m_rvalid), .rready(m_rready),
        .awaddr(m_awaddr), .awlen(m_awlen), .awsize(m_awsize), .awburst(m_awburst), .awvalid(m_awvalid),
        .awready(m_awready), .wdata(m_wdata), .wstrb(m_wstrb), .wlast(m_wlast), .wvalid(m_wvalid), .wready(m_wready),
        .bresp(m_bresp), .bvalid(m_bvalid), .bready(m_bready));

    integer errors = 0;

    // ---------------- AXI-Lite master tasks ----------------
    task wr(input [5:0] a, input [31:0] d);
        reg aw_done, w_done;
        begin
            @(posedge clk); awaddr <= a; awvalid <= 1; wdata <= d; wvalid <= 1;
            aw_done = 0; w_done = 0;
            while (!(aw_done && w_done)) begin
                @(posedge clk);
                if (!aw_done && awready) begin aw_done = 1; awvalid <= 0; end
                if (!w_done  && wready)  begin w_done  = 1; wvalid  <= 0; end
            end
            while (!bvalid) @(posedge clk);
        end
    endtask

    task rd(input [5:0] a, output [31:0] d);
        begin
            @(posedge clk); araddr <= a; arvalid <= 1;
            @(posedge clk); while (!arready) @(posedge clk);
            arvalid <= 0;
            while (!rvalid) @(posedge clk);
            d = rdata;
        end
    endtask

    task check(input [5:0] a, input [31:0] exp, input [31:0] mask);
        reg [31:0] d;
        begin
            rd(a, d);
            if ((d & mask) !== (exp & mask)) begin
                $display("FAIL reg 0x%02h = 0x%08h, expected 0x%08h (mask 0x%08h)", a, d, exp, mask);
                errors = errors + 1;
            end else
                $display("ok   reg 0x%02h = 0x%08h", a, d);
        end
    endtask

    task wait_not_busy;
        reg [31:0] d;
        integer n;
        begin
            n = 0;
            d = 1;
            repeat (4) @(posedge clk);   // let start reach the CU
            while (d[0] && n < 20000) begin rd(6'h04, d); n = n + 1; end
            if (d[0]) begin $display("FAIL timeout waiting for !busy"); errors = errors + 1; end
        end
    endtask

    task run(input [3:0] prog, input [31:0] frame, input [31:0] out, input [15:0] stop_at);
        begin
            wr(6'h10, frame); wr(6'h14, 32'd0);
            wr(6'h18, out);   wr(6'h1C, 32'd0);
            wr(6'h28, {28'd0, prog});
            wr(6'h2C, {16'd0, stop_at});
            wr(6'h00, 32'd1);
            wait_not_busy;
        end
    endtask

    // ---------------- DDR data helpers ----------------
    function [127:0] pattern(input integer i);
        pattern = {i[31:0], ~i[31:0], 32'hA5A5_0000 | i[15:0], i[31:0] * 32'd3};
    endfunction

    // out word k (contiguous) must equal frame word src_word(k)
    task check_copy(input [31:0] frame, input [31:0] out, input integer nwords,
                    input integer row_words, input integer src_stride_words, input [8*24-1:0] name);
        integer k, bad, src, dst;
        begin
            bad = 0;
            for (k = 0; k < nwords; k = k + 1) begin
                src = frame[19:4] + (k / row_words) * src_stride_words + (k % row_words);
                dst = out[19:4] + k;
                if (ddr.mem[dst] !== ddr.mem[src]) begin
                    if (bad < 4) $display("FAIL %0s: word %0d got %h expected %h", name, k, ddr.mem[dst], ddr.mem[src]);
                    bad = bad + 1;
                end
            end
            if (bad) begin errors = errors + 1; $display("FAIL %0s: %0d / %0d words wrong", name, bad, nwords); end
            else     $display("ok   %0s: %0d words match", name, nwords);
        end
    endtask

    integer i;
    reg [31:0] cyc;

    initial begin
        for (i = 0; i < 32768; i = i + 1) ddr.mem[i] = pattern(i);

        repeat (10) @(posedge clk);
        aresetn = 1;
        repeat (20) @(posedge clk);

        check(6'h38, 32'h5E6F_0001, 32'hFFFF_FFFF);           // ID

        // ---- PROG_SEL 0 with interrupt: 4 KB LOAD -> copy -> STORE ----
        wr(6'h08, 32'd1);                                      // IRQ_EN
        wr(6'h10, FRAME); wr(6'h18, OUT0); wr(6'h28, 32'd0); wr(6'h2C, 32'd0);
        wr(6'h00, 32'd1);
        wait (irq);
        $display("ok   irq asserted at %0t", $time);
        check(6'h04, 32'b0010, 32'hF);                         // done, no error
        rd(6'h34, cyc);
        $display("info PROG 0: %0d cycles for 4 KB in + 4 KB out", cyc);
        check_copy(FRAME, OUT0, 256, 256, 256, "prog0 copy");
        check(6'h0C, 32'd1, 32'hFFFF_FFFF);                    // IRQ_STATUS
        wr(6'h0C, 32'd1);                                      // W1C
        repeat (2) @(posedge clk);
        if (irq) begin $display("FAIL irq still high after W1C"); errors = errors + 1; end
        check(6'h0C, 32'd0, 32'hFFFF_FFFF);
        wr(6'h08, 32'd0);

        // ---- PROG_SEL 0 from a non-4K-aligned frame: bursts split at 4 KB ----
        run(4'd0, FRAME + 32'h880, OUT1, 16'd0);
        check(6'h04, 32'b0010, 32'hF);
        check_copy(FRAME + 32'h880, OUT1, 256, 256, 256, "prog0 4K split");

        // ---- PROG_SEL 1, STOP_AT = 1 -> stops after the first layer ----
        run(4'd1, FRAME, OUT2, 16'd1);
        check(6'h04, 32'b1010, 32'hF);                         // done + stopped
        check(6'h30, 32'd0, 32'hFFFF);

        // ---- PROG_SEL 1 full: two layers, 2 x 4 KB ----
        run(4'd1, FRAME, OUT2, 16'd0);
        check(6'h04, 32'b0010, 32'hF);
        check(6'h30, 32'd1, 32'hFFFF);
        check_copy(FRAME, OUT2, 512, 512, 512, "prog1 two layers");

        // ---- PROG_SEL 2: 64 x 64 B tile out of a 512 B wide map ----
        run(4'd2, FRAME, OUT3, 16'd0);
        check(6'h04, 32'b0010, 32'hF);
        check_copy(FRAME, OUT3, 64 * 4, 4, 32, "prog2 strided tile");

        // ---- PROG_SEL 3 is empty -> error {src 1, layer 0, code 1} ----
        run(4'd3, FRAME, OUT0, 16'd0);
        check(6'h04, 32'b0110, 32'hF);
        check(6'h3C, 32'h0100_0001, 32'hFFFF_FFFF);

        // ---- unaligned frame -> mover rejects the command {src 2, code 2} ----
        run(4'd0, FRAME + 32'h8, OUT0, 16'd0);
        check(6'h04, 32'b0110, 32'hF);
        check(6'h3C, 32'h0200_0002, 32'hFFFF_FFFF);

        // ---- SLVERR on read -> mover error ----
        run(4'd0, ERR_REGN, OUT0, 16'd0);
        check(6'h04, 32'b0110, 32'hF);
        check(6'h3C, 32'h0200_0002, 32'hFFFF_FFFF);

        // ---- soft reset clears status ----
        wr(6'h00, 32'd2);
        repeat (40) @(posedge clk);
        check(6'h04, 32'b0000, 32'hF);

        // ---- still works after soft reset ----
        for (i = 0; i < 256; i = i + 1) ddr.mem[OUT0[19:4] + i] = 128'bx;
        run(4'd0, FRAME, OUT0, 16'd0);
        check(6'h04, 32'b0010, 32'hF);
        check_copy(FRAME, OUT0, 256, 256, 256, "after soft reset");

        if (ddr.violations != 0) begin
            $display("FAIL %0d AXI protocol violations", ddr.violations);
            errors = errors + 1;
        end else
            $display("ok   AXI rules: %0d read / %0d write bursts, no violations", ddr.rd_bursts, ddr.wr_bursts);

        if (errors == 0) $display("TB PASS");
        else             $display("TB FAIL (%0d errors)", errors);
        $finish;
    end

    initial begin #2000000; $display("TB FAIL global timeout"); $finish; end

endmodule
