// Behavioural AXI4 slave standing in for DDR (128-bit, INCR only).
// 1 MB window: word index = addr[19:4]. Addresses with addr[19:16] == 4'hF
// answer SLVERR. Random ready / valid stalls exercise back-pressure.
// Flags burst-rule violations (4 KB crossing, len > 256, wrong size / burst).
`timescale 1ns / 1ps

module axi_mem_model #(
    parameter integer ADDR_W = 40,
    parameter integer STALL  = 1      // 1 = random stalls
) (
    input  wire              clk,
    input  wire              aresetn,

    input  wire [ADDR_W-1:0] araddr,
    input  wire [7:0]        arlen,
    input  wire [2:0]        arsize,
    input  wire [1:0]        arburst,
    input  wire              arvalid,
    output reg               arready,
    output reg  [127:0]      rdata,
    output reg  [1:0]        rresp,
    output reg               rlast,
    output reg               rvalid,
    input  wire              rready,

    input  wire [ADDR_W-1:0] awaddr,
    input  wire [7:0]        awlen,
    input  wire [2:0]        awsize,
    input  wire [1:0]        awburst,
    input  wire              awvalid,
    output reg               awready,
    input  wire [127:0]      wdata,
    input  wire [15:0]       wstrb,
    input  wire              wlast,
    input  wire              wvalid,
    output reg               wready,
    output reg  [1:0]        bresp,
    output reg               bvalid,
    input  wire              bready
);

    reg [127:0] mem [0:65535];
    integer violations = 0;
    integer rd_bursts = 0, wr_bursts = 0;

    function rand_bit(input dummy);
        rand_bit = STALL ? ($random & 3) != 0 : 1'b1;   // ~75 % ready
    endfunction

    task check_burst(input [ADDR_W-1:0] a, input [7:0] len, input [2:0] size, input [1:0] burst, input is_wr);
        begin
            if (size != 3'd4 || burst != 2'b01) begin
                $display("AXI VIOLATION %s: size %0d burst %0d", is_wr ? "AW" : "AR", size, burst);
                violations = violations + 1;
            end
            if (a[3:0] != 4'd0) begin
                $display("AXI VIOLATION %s: unaligned addr 0x%0h", is_wr ? "AW" : "AR", a);
                violations = violations + 1;
            end
            if ({20'd0, a[11:0]} + (len + 1) * 16 > 4096) begin
                $display("AXI VIOLATION %s: 4 KB crossing addr 0x%0h len %0d", is_wr ? "AW" : "AR", a, len);
                violations = violations + 1;
            end
        end
    endtask

    // ---------------- read ----------------
    reg [ADDR_W-1:0] r_addr;
    reg [8:0]        r_left;
    reg              r_err;

    always @(posedge clk) begin
        if (!aresetn) begin
            arready <= 1'b0; rvalid <= 1'b0; rlast <= 1'b0; rresp <= 2'b00; rdata <= 128'd0;
            r_left <= 9'd0;
        end else begin
            if (r_left == 0 && !rvalid) begin
                arready <= rand_bit(0);
                if (arvalid && arready) begin
                    check_burst(araddr, arlen, arsize, arburst, 1'b0);
                    rd_bursts = rd_bursts + 1;
                    r_addr  <= araddr;
                    r_left  <= arlen + 9'd1;
                    r_err   <= araddr[19:16] == 4'hF;
                    arready <= 1'b0;
                end
            end else begin
                arready <= 1'b0;
            end

            if (rvalid && rready) rvalid <= 1'b0;
            if (r_left != 0 && (!rvalid || rready) && rand_bit(0)) begin
                rvalid <= 1'b1;
                rdata  <= mem[r_addr[19:4]];
                rresp  <= r_err ? 2'b10 : 2'b00;
                rlast  <= (r_left == 9'd1);
                r_addr <= r_addr + 16;
                r_left <= r_left - 9'd1;
            end
        end
    end

    // ---------------- write ----------------
    reg [ADDR_W-1:0] w_addr;
    reg              w_active, w_err;
    reg [8:0]        w_cnt, w_len;

    always @(posedge clk) begin
        if (!aresetn) begin
            awready <= 1'b0; wready <= 1'b0; bvalid <= 1'b0; bresp <= 2'b00;
            w_active <= 1'b0;
        end else begin
            if (!w_active && !bvalid) begin
                awready <= rand_bit(0);
                if (awvalid && awready) begin
                    check_burst(awaddr, awlen, awsize, awburst, 1'b1);
                    wr_bursts = wr_bursts + 1;
                    w_addr   <= awaddr;
                    w_err    <= awaddr[19:16] == 4'hF;
                    w_active <= 1'b1;
                    w_cnt    <= 9'd0;
                    w_len    <= awlen + 9'd1;
                    awready  <= 1'b0;
                end
            end else begin
                awready <= 1'b0;
            end

            wready <= w_active && rand_bit(0);
            if (w_active && wvalid && wready) begin
                if (!w_err) mem[w_addr[19:4]] <= wdata;
                w_addr <= w_addr + 16;
                w_cnt  <= w_cnt + 9'd1;
                if (wlast != (w_cnt + 9'd1 == w_len)) begin
                    $display("AXI VIOLATION W: wlast=%b at beat %0d of %0d", wlast, w_cnt + 1, w_len);
                    violations = violations + 1;
                end
                if (wlast) begin
                    w_active <= 1'b0;
                    wready   <= 1'b0;
                    bvalid   <= 1'b1;
                    bresp    <= w_err ? 2'b10 : 2'b00;
                end
            end
            if (bvalid && bready) bvalid <= 1'b0;
        end
    end

endmodule
