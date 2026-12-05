// Data Mover (DMA) (ARCHITECTURE.md §5.1).
//   LOAD  : DDR  -> page   (AXI AR/R -> FIFO -> buffer port)
//   STORE : page -> DDR    (buffer port -> FIFO -> AXI AW/W/B)
//   COPY  : page -> page   (buffer port -> FIFO -> buffer port, same bank)
// All ops are 2D: rows x row_len bytes, DDR stride and buffer stride in bytes.
// AXI: 128-bit beats, INCR bursts <= 256 beats, never across a 4 KB boundary,
// one outstanding burst per direction. A read burst is issued only when the
// FIFO has room for all of it; a write burst only when the FIFO holds all of
// its data (or the reader has finished). RRESP / BRESP != OKAY -> dm_err when
// the command finishes.
// The FIFO entry is {buffer word address, data}; only one op runs at a time,
// so LOAD, STORE and COPY share one xpm_fifo_sync.
`timescale 1ns / 1ps

module seg_accel_data_mover #(
    parameter integer AXI_ADDR_W = 40,
    parameter integer FIFO_DEPTH = 512
) (
    (* X_INTERFACE_INFO = "xilinx.com:signal:clock:1.0 clk CLK" *)
    (* X_INTERFACE_PARAMETER = "ASSOCIATED_BUSIF m_axi_rd:m_axi_wr, ASSOCIATED_RESET rst" *)
    input  wire                  clk,
    (* X_INTERFACE_INFO = "xilinx.com:signal:reset:1.0 rst RST" *)
    (* X_INTERFACE_PARAMETER = "POLARITY ACTIVE_HIGH" *)
    input  wire                  rst,

    // command from the CU (§7.1)
    input  wire                  dm_valid,
    output wire                  dm_ready,
    input  wire [1:0]            dm_op,
    input  wire [39:0]           dm_ddr_addr,
    input  wire [3:0]            dm_page,
    input  wire [15:0]           dm_buf_addr,
    input  wire [3:0]            dm_src_page,
    input  wire [15:0]           dm_rows,
    input  wire [15:0]           dm_row_len,
    input  wire [31:0]           dm_ddr_stride,
    input  wire [15:0]           dm_buf_stride,
    output reg                   dm_done,
    output reg  [3:0]            dm_done_page,
    output reg                   dm_err,

    // buffer port (BRAM master), through Data Router A (word address, page-relative)
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 buf_port CLK" *)
    (* X_INTERFACE_MODE = "master" *)
    (* X_INTERFACE_PARAMETER = "MASTER_TYPE OTHER, READ_LATENCY 2" *)
    output wire                  buf_clk,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 buf_port RST" *)
    output wire                  buf_rst,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 buf_port EN" *)
    output wire                  buf_en,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 buf_port WE" *)
    output wire                  buf_we,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 buf_port ADDR" *)
    output wire [15:0]           buf_addr,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 buf_port DIN" *)
    output wire [127:0]          buf_din,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 buf_port DOUT" *)
    input  wire [127:0]          buf_dout,

    // AXI4 read master (AR / R)
    output wire [AXI_ADDR_W-1:0] m_axi_rd_araddr,
    output wire [7:0]            m_axi_rd_arlen,
    output wire [2:0]            m_axi_rd_arsize,
    output wire [1:0]            m_axi_rd_arburst,
    output wire [3:0]            m_axi_rd_arcache,
    output wire [2:0]            m_axi_rd_arprot,
    output wire                  m_axi_rd_arvalid,
    input  wire                  m_axi_rd_arready,
    input  wire [127:0]          m_axi_rd_rdata,
    input  wire [1:0]            m_axi_rd_rresp,
    input  wire                  m_axi_rd_rlast,
    input  wire                  m_axi_rd_rvalid,
    output wire                  m_axi_rd_rready,

    // AXI4 write master (AW / W / B)
    output wire [AXI_ADDR_W-1:0] m_axi_wr_awaddr,
    output wire [7:0]            m_axi_wr_awlen,
    output wire [2:0]            m_axi_wr_awsize,
    output wire [1:0]            m_axi_wr_awburst,
    output wire [3:0]            m_axi_wr_awcache,
    output wire [2:0]            m_axi_wr_awprot,
    output wire                  m_axi_wr_awvalid,
    input  wire                  m_axi_wr_awready,
    output wire [127:0]          m_axi_wr_wdata,
    output wire [15:0]           m_axi_wr_wstrb,
    output wire                  m_axi_wr_wlast,
    output wire                  m_axi_wr_wvalid,
    input  wire                  m_axi_wr_wready,
    input  wire [1:0]            m_axi_wr_bresp,
    input  wire                  m_axi_wr_bvalid,
    output wire                  m_axi_wr_bready
);

    localparam [1:0] OP_LOAD = 2'd0, OP_STORE = 2'd1, OP_COPY = 2'd2;
    localparam integer PAGE_WORDS_LOG2 = 11;
    localparam integer CNT_W = $clog2(FIFO_DEPTH) + 1;

    localparam [2:0] AX_IDLE = 3'd0, AX_ADDR = 3'd1, AX_DATA = 3'd2, AX_RESP = 3'd3, AX_FIN = 3'd4;

    // ---------------- command ----------------
    reg         busy;
    reg [1:0]   op;
    reg [3:0]   page_q;
    reg [15:0]  rows;
    reg [11:0]  row_beats;
    reg [31:0]  ddr_stride;
    reg [15:0]  buf_stride_w;
    reg [31:0]  total_beats;
    reg         err_q;

    wire        fifo_rst_busy;
    wire        bad_cmd = (dm_ddr_addr[3:0] != 4'd0 && dm_op != OP_COPY) ||
                          (dm_row_len[3:0] != 4'd0) || (dm_row_len == 16'd0) ||
                          (dm_rows == 16'd0) || (dm_op == 2'd3);

    assign dm_ready = !busy && !fifo_rst_busy;
    wire   accept   = dm_valid && dm_ready;

    // ---------------- FIFO ----------------
    wire             fifo_wr_en, fifo_rd_en, fifo_full, fifo_empty;
    wire [143:0]     fifo_din, fifo_dout;
    wire [CNT_W-1:0] fifo_wr_cnt, fifo_rd_cnt;
    wire             wr_rst_busy, rd_rst_busy;
    assign fifo_rst_busy = wr_rst_busy || rd_rst_busy;

    xpm_fifo_sync #(
        .FIFO_MEMORY_TYPE    ("block"),
        .FIFO_WRITE_DEPTH    (FIFO_DEPTH),
        .WRITE_DATA_WIDTH    (144),
        .READ_DATA_WIDTH     (144),
        .READ_MODE           ("fwft"),
        .FIFO_READ_LATENCY   (0),
        .WR_DATA_COUNT_WIDTH (CNT_W),
        .RD_DATA_COUNT_WIDTH (CNT_W),
        .USE_ADV_FEATURES    ("0404"),   // wr_data_count, rd_data_count
        .ECC_MODE            ("no_ecc"),
        .DOUT_RESET_VALUE    ("0"),
        .FULL_RESET_VALUE    (0),
        .WAKEUP_TIME         (0)
    ) u_fifo (
        .wr_clk        (clk),
        .rst           (rst),
        .wr_en         (fifo_wr_en),
        .din           (fifo_din),
        .full          (fifo_full),
        .wr_data_count (fifo_wr_cnt),
        .wr_rst_busy   (wr_rst_busy),
        .rd_en         (fifo_rd_en),
        .dout          (fifo_dout),
        .empty         (fifo_empty),
        .rd_data_count (fifo_rd_cnt),
        .rd_rst_busy   (rd_rst_busy),
        .sleep         (1'b0),
        .injectsbiterr (1'b0),
        .injectdbiterr (1'b0),
        .prog_full     (), .overflow (), .almost_full (), .wr_ack (),
        .prog_empty    (), .underflow (), .almost_empty (), .data_valid (),
        .sbiterr       (), .dbiterr ()
    );

    // ---------------- AXI burst generator (LOAD / STORE) ----------------
    reg [2:0]   ax_state;
    reg [39:0]  g_addr, g_row_addr;
    reg [15:0]  g_row;
    reg [11:0]  g_left;          // beats left in the current row
    reg [15:0]  g_buf, g_buf_row; // buffer word address (LOAD)
    reg         g_done;          // every burst issued

    wire [8:0]  room4k      = 9'd256 - {1'b0, g_addr[11:4]};
    wire [11:0] lim256      = (g_left > 12'd256) ? 12'd256 : g_left;
    wire [8:0]  burst_beats = (lim256 < {3'd0, room4k}) ? lim256[8:0] : room4k;   // 1..256

    reg [15:0]  r_buf;           // buffer address of the next R beat
    reg [8:0]   w_left;          // W beats left in the current burst

    // reader status (STORE / COPY), defined below
    wire        rd_all_done;

    wire load_room  = ({1'b0, fifo_wr_cnt} + {{(CNT_W-8){1'b0}}, burst_beats} + 4) <= FIFO_DEPTH;
    wire store_data = (fifo_rd_cnt >= burst_beats) || rd_all_done;

    assign m_axi_rd_araddr  = g_addr[AXI_ADDR_W-1:0];
    assign m_axi_rd_arlen   = burst_beats - 9'd1;
    assign m_axi_rd_arsize  = 3'd4;      // 16 B beats
    assign m_axi_rd_arburst = 2'b01;     // INCR
    assign m_axi_rd_arcache = 4'b0011;
    assign m_axi_rd_arprot  = 3'b000;
    assign m_axi_rd_arvalid = busy && op == OP_LOAD && ax_state == AX_ADDR && load_room;
    assign m_axi_rd_rready  = busy && op == OP_LOAD && ax_state == AX_DATA && !fifo_full;

    assign m_axi_wr_awaddr  = g_addr[AXI_ADDR_W-1:0];
    assign m_axi_wr_awlen   = burst_beats - 9'd1;
    assign m_axi_wr_awsize  = 3'd4;
    assign m_axi_wr_awburst = 2'b01;
    assign m_axi_wr_awcache = 4'b0011;
    assign m_axi_wr_awprot  = 3'b000;
    assign m_axi_wr_awvalid = busy && op == OP_STORE && ax_state == AX_ADDR && store_data;
    assign m_axi_wr_wdata   = fifo_dout[127:0];
    assign m_axi_wr_wstrb   = 16'hFFFF;
    assign m_axi_wr_wlast   = (w_left == 9'd1);
    assign m_axi_wr_wvalid  = busy && op == OP_STORE && ax_state == AX_DATA && !fifo_empty;
    assign m_axi_wr_bready  = busy && op == OP_STORE && ax_state == AX_RESP;

    wire ar_hs = m_axi_rd_arvalid && m_axi_rd_arready;
    wire aw_hs = m_axi_wr_awvalid && m_axi_wr_awready;
    wire r_hs  = m_axi_rd_rvalid  && m_axi_rd_rready;
    wire w_hs  = m_axi_wr_wvalid  && m_axi_wr_wready;
    wire b_hs  = m_axi_wr_bvalid  && m_axi_wr_bready;

    // ---------------- buffer reader (STORE / COPY) ----------------
    reg         rd_active, rd_done;
    reg [15:0]  rd_row;
    reg [11:0]  rd_col;
    reg [15:0]  rd_addr, rd_row_addr;     // source word address
    reg [15:0]  rd_dst, rd_dst_row;       // destination word address (COPY)
    reg         p1_v, p2_v;
    reg [15:0]  p1_dst, p2_dst;

    // ---------------- buffer writer (LOAD / COPY) ----------------
    wire        pop    = busy && op != OP_STORE && !fifo_empty;
    wire        rd_ok  = ({1'b0, fifo_wr_cnt} + 8) < FIFO_DEPTH;
    wire        rd_issue = rd_active && !rd_done && rd_ok && !pop;
    reg  [31:0] pop_cnt;

    assign rd_all_done = rd_done && !p1_v && !p2_v;

    assign buf_en    = pop || rd_issue;
    assign buf_we    = pop;
    assign buf_addr  = pop ? fifo_dout[143:128] : rd_addr;
    assign buf_din   = fifo_dout[127:0];
    assign buf_clk   = clk;
    assign buf_rst   = rst;

    assign fifo_wr_en = (op == OP_LOAD) ? r_hs : p2_v;
    assign fifo_din   = (op == OP_LOAD) ? {r_buf, m_axi_rd_rdata} : {p2_dst, buf_dout};
    assign fifo_rd_en = (op == OP_STORE) ? w_hs : pop;

    // ---------------- control ----------------
    always @(posedge clk) begin
        if (rst) begin
            busy <= 1'b0; op <= OP_LOAD; page_q <= 4'd0; rows <= 16'd0; row_beats <= 12'd0;
            ddr_stride <= 32'd0; buf_stride_w <= 16'd0; total_beats <= 32'd0; err_q <= 1'b0;
            dm_done <= 1'b0; dm_done_page <= 4'd0; dm_err <= 1'b0;
            ax_state <= AX_IDLE;
            g_addr <= 40'd0; g_row_addr <= 40'd0; g_row <= 16'd0; g_left <= 12'd0;
            g_buf <= 16'd0; g_buf_row <= 16'd0; g_done <= 1'b0;
            r_buf <= 16'd0; w_left <= 9'd0;
            rd_active <= 1'b0; rd_done <= 1'b0; rd_row <= 16'd0; rd_col <= 12'd0;
            rd_addr <= 16'd0; rd_row_addr <= 16'd0; rd_dst <= 16'd0; rd_dst_row <= 16'd0;
            p1_v <= 1'b0; p2_v <= 1'b0; p1_dst <= 16'd0; p2_dst <= 16'd0;
            pop_cnt <= 32'd0;
        end else begin
            dm_done <= 1'b0;
            dm_err  <= 1'b0;

            // ---- accept a command ----
            if (accept) begin
                if (bad_cmd) begin
                    dm_err       <= 1'b1;
                    dm_done_page <= dm_page;
                end else begin
                    busy         <= 1'b1;
                    op           <= dm_op;
                    page_q       <= dm_page;
                    rows         <= dm_rows;
                    row_beats    <= dm_row_len[15:4];
                    ddr_stride   <= dm_ddr_stride;
                    buf_stride_w <= dm_buf_stride[15:4];
                    total_beats  <= dm_rows * dm_row_len[15:4];
                    err_q        <= 1'b0;
                    pop_cnt      <= 32'd0;

                    g_addr <= dm_ddr_addr; g_row_addr <= dm_ddr_addr; g_row <= 16'd0;
                    g_left <= dm_row_len[15:4];
                    g_buf  <= dm_buf_addr; g_buf_row <= dm_buf_addr; g_done <= 1'b0;
                    ax_state <= (dm_op == OP_COPY) ? AX_FIN : AX_ADDR;

                    // reader: STORE reads at buf_addr; COPY reads the source page
                    // (router adds the destination page base, so offset by the page difference)
                    rd_active   <= (dm_op != OP_LOAD);
                    rd_done     <= 1'b0;
                    rd_row      <= 16'd0;
                    rd_col      <= 12'd0;
                    rd_addr     <= (dm_op == OP_COPY) ? dm_buf_addr + ((dm_src_page - dm_page) << PAGE_WORDS_LOG2) : dm_buf_addr;
                    rd_row_addr <= (dm_op == OP_COPY) ? dm_buf_addr + ((dm_src_page - dm_page) << PAGE_WORDS_LOG2) : dm_buf_addr;
                    rd_dst      <= dm_buf_addr;
                    rd_dst_row  <= dm_buf_addr;
                end
            end

            // ---- burst generator: advance on address handshake ----
            if (ar_hs || aw_hs) begin
                r_buf  <= g_buf;
                w_left <= burst_beats;
                if (g_left == {3'd0, burst_beats}) begin
                    if (g_row + 16'd1 == rows) begin
                        g_done <= 1'b1;
                    end else begin
                        g_row      <= g_row + 16'd1;
                        g_row_addr <= g_row_addr + {8'd0, ddr_stride};
                        g_addr     <= g_row_addr + {8'd0, ddr_stride};
                        g_buf_row  <= g_buf_row + buf_stride_w;
                        g_buf      <= g_buf_row + buf_stride_w;
                        g_left     <= row_beats;
                    end
                end else begin
                    g_addr <= g_addr + {burst_beats, 4'd0};
                    g_buf  <= g_buf + burst_beats;
                    g_left <= g_left - burst_beats;
                end
            end

            // ---- AXI phase ----
            case (ax_state)
                AX_ADDR: if (ar_hs || aw_hs) ax_state <= AX_DATA;
                AX_DATA: begin
                    if (r_hs) begin
                        r_buf <= r_buf + 16'd1;
                        if (m_axi_rd_rresp != 2'b00) err_q <= 1'b1;
                        if (m_axi_rd_rlast) ax_state <= g_done ? AX_FIN : AX_ADDR;
                    end
                    if (w_hs) begin
                        w_left <= w_left - 9'd1;
                        if (m_axi_wr_wlast) ax_state <= AX_RESP;
                    end
                end
                AX_RESP: if (b_hs) begin
                    if (m_axi_wr_bresp != 2'b00) err_q <= 1'b1;
                    ax_state <= g_done ? AX_FIN : AX_ADDR;
                end
                AX_FIN: if (op == OP_STORE || pop_cnt == total_beats) begin
                    busy         <= 1'b0;
                    rd_active    <= 1'b0;
                    ax_state     <= AX_IDLE;
                    dm_done      <= !err_q;
                    dm_err       <= err_q;
                    dm_done_page <= page_q;
                end
                default: ;
            endcase

            // ---- buffer writer ----
            if (pop) pop_cnt <= pop_cnt + 32'd1;

            // ---- buffer reader: 2-cycle read latency pipeline ----
            p1_v   <= rd_issue;
            p1_dst <= rd_dst;
            p2_v   <= p1_v;
            p2_dst <= p1_dst;
            if (rd_issue) begin
                if (rd_col + 12'd1 == row_beats) begin
                    rd_col <= 12'd0;
                    if (rd_row + 16'd1 == rows) begin
                        rd_done <= 1'b1;
                    end else begin
                        rd_row      <= rd_row + 16'd1;
                        rd_row_addr <= rd_row_addr + buf_stride_w;
                        rd_addr     <= rd_row_addr + buf_stride_w;
                        rd_dst_row  <= rd_dst_row + buf_stride_w;
                        rd_dst      <= rd_dst_row + buf_stride_w;
                    end
                end else begin
                    rd_col  <= rd_col + 12'd1;
                    rd_addr <= rd_addr + 16'd1;
                    rd_dst  <= rd_dst + 16'd1;
                end
            end
        end
    end

endmodule
