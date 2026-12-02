// DataMover command generator (ARCHITECTURE.md §5.1, §7.1).
// Turns one Data Mover command from the Loop Generator (LOAD / STORE / COPY,
// rows x row_len bytes with strides) into one AXI DataMover MM2S + S2MM command
// pair per row, and collects the status bytes into dm_done / dm_err.
// When both strides equal row_len the rows are contiguous on both sides and the
// whole block goes out as a single command pair (rows x row_len bytes, <= 32 KB),
// which saves the per-command DDR latency.
// The DataMover streams MM2S -> dm_fifo -> S2MM, so every op is "read src, write dst";
// the address map (smartconnect_data) decides whether src/dst is DDR or a buffer.
//
// DataMover command word (64-bit address, 104 bits):
//   [22:0] BTT  [23] TYPE=1 (INCR)  [29:24] DSA=0  [30] EOF=1  [31] DRR=0
//   [95:32] SADDR  [99:96] TAG  [103:100] reserved
// Status byte: [3:0] TAG  [4] INTERR  [5] DECERR  [6] SLVERR  [7] OKAY
//
// Page ids: 0..7 activation window, 8..11 output window, 12..15 weight window.
//
// Phase 3:
//  - two command ports, dm_* from loop_gen (lane 0) and dm1_* from loop_gen_1
//    (lane 1); one command runs at a time, round robin when both wait.
//  - drain: abort (layer_seq, a lane failed) or soft_reset stops issuing rows,
//    waits for the status of every row already sent to the DataMover, then goes
//    idle without dm_done / dm_err. This block is reset by peripheral_reset
//    only (not by soft reset), so it never loses count of rows in flight and a
//    new run cannot start before the DataMover is quiet (dm_busy = 0).
`timescale 1ns / 1ps

module seg_accel_dm_cmd #(
    parameter [63:0]  ACT_BASE        = 64'h0000_0000_A100_0000,
    parameter [63:0]  OUT_BASE        = 64'h0000_0000_A140_0000,
    parameter [63:0]  WGT_BASE        = 64'h0000_0000_A120_0000,
    parameter integer PAGE_BYTES_LOG2 = 15      // 32 KB pages
) (
    (* X_INTERFACE_INFO = "xilinx.com:signal:clock:1.0 clk CLK" *)
    (* X_INTERFACE_PARAMETER = "ASSOCIATED_BUSIF m_axis_mm2s_cmd:m_axis_s2mm_cmd:s_axis_mm2s_sts:s_axis_s2mm_sts, ASSOCIATED_RESET rst" *)
    input  wire         clk,
    (* X_INTERFACE_INFO = "xilinx.com:signal:reset:1.0 rst RST" *)
    (* X_INTERFACE_PARAMETER = "POLARITY ACTIVE_HIGH" *)
    input  wire         rst,
    input  wire         abort,           // layer_seq: stop the run, drain
    input  wire         soft_reset,      // seg_accel_regs: drain
    output wire         dm_busy,         // a command or a drain is in progress

    // command port 0, from loop_gen (lane 0)
    input  wire         dm_valid,
    output wire         dm_ready,
    input  wire [1:0]   dm_op,
    input  wire [39:0]  dm_ddr_addr,
    input  wire [3:0]   dm_page,
    input  wire [15:0]  dm_buf_addr,     // byte offset inside the page
    input  wire [3:0]   dm_src_page,
    input  wire [15:0]  dm_rows,
    input  wire [15:0]  dm_row_len,      // bytes, multiple of 16
    input  wire [31:0]  dm_ddr_stride,
    input  wire [15:0]  dm_buf_stride,

    // command port 1, from loop_gen_1 (lane 1)
    input  wire         dm1_valid,
    output wire         dm1_ready,
    input  wire [1:0]   dm1_op,
    input  wire [39:0]  dm1_ddr_addr,
    input  wire [3:0]   dm1_page,
    input  wire [15:0]  dm1_buf_addr,
    input  wire [3:0]   dm1_src_page,
    input  wire [15:0]  dm1_rows,
    input  wire [15:0]  dm1_row_len,
    input  wire [31:0]  dm1_ddr_stride,
    input  wire [15:0]  dm1_buf_stride,

    // result of the command (to both lanes and the Page Table)
    output reg          dm_done,
    output reg  [3:0]   dm_done_page,
    output reg          dm_err,

    // to axi_datamover_0/S_AXIS_MM2S_CMD
    (* X_INTERFACE_INFO = "xilinx.com:interface:axis:1.0 m_axis_mm2s_cmd TDATA" *)
    output wire [103:0] m_axis_mm2s_cmd_tdata,
    (* X_INTERFACE_INFO = "xilinx.com:interface:axis:1.0 m_axis_mm2s_cmd TVALID" *)
    output reg          m_axis_mm2s_cmd_tvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:axis:1.0 m_axis_mm2s_cmd TREADY" *)
    input  wire         m_axis_mm2s_cmd_tready,

    // to axi_datamover_0/S_AXIS_S2MM_CMD
    (* X_INTERFACE_INFO = "xilinx.com:interface:axis:1.0 m_axis_s2mm_cmd TDATA" *)
    output wire [103:0] m_axis_s2mm_cmd_tdata,
    (* X_INTERFACE_INFO = "xilinx.com:interface:axis:1.0 m_axis_s2mm_cmd TVALID" *)
    output reg          m_axis_s2mm_cmd_tvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:axis:1.0 m_axis_s2mm_cmd TREADY" *)
    input  wire         m_axis_s2mm_cmd_tready,

    // from axi_datamover_0/M_AXIS_MM2S_STS
    (* X_INTERFACE_INFO = "xilinx.com:interface:axis:1.0 s_axis_mm2s_sts TDATA" *)
    input  wire [7:0]   s_axis_mm2s_sts_tdata,
    (* X_INTERFACE_INFO = "xilinx.com:interface:axis:1.0 s_axis_mm2s_sts TVALID" *)
    input  wire         s_axis_mm2s_sts_tvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:axis:1.0 s_axis_mm2s_sts TREADY" *)
    output wire         s_axis_mm2s_sts_tready,

    // from axi_datamover_0/M_AXIS_S2MM_STS
    (* X_INTERFACE_INFO = "xilinx.com:interface:axis:1.0 s_axis_s2mm_sts TDATA" *)
    input  wire [7:0]   s_axis_s2mm_sts_tdata,
    (* X_INTERFACE_INFO = "xilinx.com:interface:axis:1.0 s_axis_s2mm_sts TVALID" *)
    input  wire         s_axis_s2mm_sts_tvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:axis:1.0 s_axis_s2mm_sts TREADY" *)
    output wire         s_axis_s2mm_sts_tready
);

    localparam [1:0] OP_LOAD = 2'd0, OP_STORE = 2'd1, OP_COPY = 2'd2;
    localparam [1:0] S_IDLE = 2'd0, S_ISSUE = 2'd1, S_WAIT = 2'd2, S_DRAIN = 2'd3;

    // byte address of a page in the data address map
    function [63:0] page_addr(input [3:0] page);
        page_addr = (page[3:2] == 2'b11) ? WGT_BASE + ({62'd0, page[1:0]} << PAGE_BYTES_LOG2) :
                    page[3]              ? OUT_BASE + ({62'd0, page[1:0]} << PAGE_BYTES_LOG2) :
                                           ACT_BASE + ({61'd0, page[2:0]} << PAGE_BYTES_LOG2);
    endfunction

    function [103:0] dm_word(input [63:0] addr, input [22:0] btt);
        dm_word = {4'd0, 4'd0, addr, 1'b0, 1'b1, 6'd0, 1'b1, btt};
    endfunction

    reg [1:0]  state;
    reg [63:0] src, dst;
    reg [31:0] src_stride, dst_stride;
    reg [15:0] rows, row_len, rows_issued, mm2s_sts_cnt, s2mm_sts_cnt;
    reg [3:0]  page;
    reg        err_seen;
    reg [63:0] cmd_src, cmd_dst;
    reg        last1;              // port 1 had the last command

    // round robin between the two ports
    wire stop   = abort || soft_reset;
    wire grant0 = state == S_IDLE && !stop && dm_valid  && (!dm1_valid || last1);
    wire grant1 = state == S_IDLE && !stop && dm1_valid && (!dm_valid  || !last1);
    assign dm_ready  = grant0;
    assign dm1_ready = grant1;
    assign dm_busy   = state != S_IDLE;

    // the granted command
    wire [1:0]  c_op         = grant1 ? dm1_op         : dm_op;
    wire [39:0] c_ddr_addr   = grant1 ? dm1_ddr_addr   : dm_ddr_addr;
    wire [3:0]  c_page       = grant1 ? dm1_page       : dm_page;
    wire [15:0] c_buf_addr   = grant1 ? dm1_buf_addr   : dm_buf_addr;
    wire [3:0]  c_src_page   = grant1 ? dm1_src_page   : dm_src_page;
    wire [15:0] c_rows       = grant1 ? dm1_rows       : dm_rows;
    wire [15:0] c_row_len    = grant1 ? dm1_row_len    : dm_row_len;
    wire [31:0] c_ddr_stride = grant1 ? dm1_ddr_stride : dm_ddr_stride;
    wire [15:0] c_buf_stride = grant1 ? dm1_buf_stride : dm_buf_stride;

    assign m_axis_mm2s_cmd_tdata  = dm_word(cmd_src, {7'd0, row_len});
    assign m_axis_s2mm_cmd_tdata  = dm_word(cmd_dst, {7'd0, row_len});
    assign s_axis_mm2s_sts_tready = 1'b1;
    assign s_axis_s2mm_sts_tready = 1'b1;

    // rows contiguous in source and destination -> one command for the whole block
    wire [31:0] src_stride_in = (c_op == OP_LOAD) ? c_ddr_stride : {16'd0, c_buf_stride};
    wire [31:0] dst_stride_in = (c_op == OP_STORE) ? c_ddr_stride : {16'd0, c_buf_stride};
    wire        contiguous    = src_stride_in == {16'd0, c_row_len} &&
                                dst_stride_in == {16'd0, c_row_len} &&
                                (c_rows * c_row_len) <= 32'd32768;

    wire sts_bad_mm2s = !s_axis_mm2s_sts_tdata[7] || |s_axis_mm2s_sts_tdata[6:4];
    wire sts_bad_s2mm = !s_axis_s2mm_sts_tdata[7] || |s_axis_s2mm_sts_tdata[6:4];

    always @(posedge clk) begin
        if (rst) begin
            state <= S_IDLE;
            dm_done <= 1'b0; dm_done_page <= 4'd0; dm_err <= 1'b0;
            m_axis_mm2s_cmd_tvalid <= 1'b0; m_axis_s2mm_cmd_tvalid <= 1'b0;
            src <= 64'd0; dst <= 64'd0; src_stride <= 32'd0; dst_stride <= 32'd0;
            cmd_src <= 64'd0; cmd_dst <= 64'd0;
            rows <= 16'd0; row_len <= 16'd0; rows_issued <= 16'd0;
            mm2s_sts_cnt <= 16'd0; s2mm_sts_cnt <= 16'd0;
            page <= 4'd0; err_seen <= 1'b0; last1 <= 1'b0;
        end else begin
            dm_done <= 1'b0;
            dm_err  <= 1'b0;

            if (m_axis_mm2s_cmd_tvalid && m_axis_mm2s_cmd_tready) m_axis_mm2s_cmd_tvalid <= 1'b0;
            if (m_axis_s2mm_cmd_tvalid && m_axis_s2mm_cmd_tready) m_axis_s2mm_cmd_tvalid <= 1'b0;

            if (s_axis_mm2s_sts_tvalid) begin
                mm2s_sts_cnt <= mm2s_sts_cnt + 16'd1;
                if (sts_bad_mm2s) err_seen <= 1'b1;
            end
            if (s_axis_s2mm_sts_tvalid) begin
                s2mm_sts_cnt <= s2mm_sts_cnt + 16'd1;
                if (sts_bad_s2mm) err_seen <= 1'b1;
            end

            case (state)
                S_IDLE: if (grant0 || grant1) begin
                    last1 <= grant1;
                    if (contiguous) begin
                        rows    <= 16'd1;
                        row_len <= c_rows * c_row_len;
                    end else begin
                        rows    <= c_rows;
                        row_len <= c_row_len;
                    end
                    page         <= c_page;
                    rows_issued  <= 16'd0;
                    mm2s_sts_cnt <= 16'd0;
                    s2mm_sts_cnt <= 16'd0;
                    err_seen     <= 1'b0;
                    case (c_op)
                        OP_STORE: begin
                            src <= page_addr(c_page) + c_buf_addr; src_stride <= {16'd0, c_buf_stride};
                            dst <= {24'd0, c_ddr_addr};            dst_stride <= c_ddr_stride;
                        end
                        OP_COPY: begin
                            src <= page_addr(c_src_page);          src_stride <= {16'd0, c_buf_stride};
                            dst <= page_addr(c_page) + c_buf_addr; dst_stride <= {16'd0, c_buf_stride};
                        end
                        default: begin  // OP_LOAD
                            src <= {24'd0, c_ddr_addr};            src_stride <= c_ddr_stride;
                            dst <= page_addr(c_page) + c_buf_addr; dst_stride <= {16'd0, c_buf_stride};
                        end
                    endcase
                    state <= S_ISSUE;
                end

                // one MM2S + one S2MM command per row; next row once both are accepted
                S_ISSUE: if (stop) begin
                    state <= S_DRAIN;
                end else if (!m_axis_mm2s_cmd_tvalid && !m_axis_s2mm_cmd_tvalid) begin
                    if (rows_issued == rows) begin
                        state <= S_WAIT;
                    end else begin
                        cmd_src <= src;
                        cmd_dst <= dst;
                        m_axis_mm2s_cmd_tvalid <= 1'b1;
                        m_axis_s2mm_cmd_tvalid <= 1'b1;
                        src         <= src + src_stride;
                        dst         <= dst + dst_stride;
                        rows_issued <= rows_issued + 16'd1;
                    end
                end

                // every row reports one MM2S and one S2MM status
                S_WAIT: if (stop) begin
                    state <= S_DRAIN;
                end else if (mm2s_sts_cnt == rows && s2mm_sts_cnt == rows) begin
                    dm_done      <= !err_seen;
                    dm_err       <= err_seen;
                    dm_done_page <= page;
                    state        <= S_IDLE;
                end

                // abort / soft reset: commands already raised stay valid until the
                // DataMover takes them (AXI-Stream rule); wait for every status
                S_DRAIN: if (!m_axis_mm2s_cmd_tvalid && !m_axis_s2mm_cmd_tvalid &&
                             mm2s_sts_cnt == rows_issued && s2mm_sts_cnt == rows_issued) begin
                    state <= S_IDLE;
                end

                default: state <= S_IDLE;
            endcase
        end
    end

endmodule
