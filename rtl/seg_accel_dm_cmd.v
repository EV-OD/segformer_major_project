// DataMover command generator and stream adapters (ARCHITECTURE.md §5.1, §7.3).
//
// Phase 3.5: LOAD and STORE are separate, independent paths, and several
// commands are in flight on each.
//
//   LOAD  : DDR --MM2S--> s_axis_load  --page writer--> page_mem port A (pw_*)
//   STORE : page_mem port A (pr_*) --page reader--> m_axis_store --S2MM--> DDR
//
// MM2S (HP0 read) and S2MM (HP0 write) therefore run at the same time: a LOAD
// of tile t+1 overlaps the STORE of tile t-1. (Until phase 3 every transfer went
// MM2S -> dm_fifo -> S2MM through the AXI address map, so a LOAD and a STORE
// each used both channels and never overlapped.)
//
// Each direction has a queue of 4 jobs (one job = one LOAD or STORE from a
// lane, rows x row_len bytes). A ring with four pointers:
//   wp  accepted          ip  commands sent to the DataMover (row by row; one
//   dp  data moved            command when the rows are contiguous)
//   cp  completed: LOAD when the writer wrote every word and every MM2S status
//       arrived, STORE when every S2MM status arrived -> dm_done / dm_done2.
// The DataMover queues the commands, so DDR latency of the next command hides
// behind the data of the current one.
//
// LOAD page side: rows land dm_buf_stride bytes apart in the page (phase 4.3:
// a DWCONV halo frame clipped at the image edge is narrower than the page row);
// contiguous when the stride equals the row length.
//
// Phase 5.4: dm_op 3 = quiet LOAD, the same as a LOAD but without dm_done, for a
// page filled by several commands (im2col gathers, two-page weight chunks): the
// lane sends every command but the last one quiet; LOADs complete in order, so
// the last one's dm_done means the whole page has landed.
//
// Two command ports, dm_* from loop_gen (lane 0) and dm1_* from loop_gen_1
// (lane 1); a LOAD and a STORE can be accepted in the same cycle, round robin
// when both lanes want the same queue. COPY (page -> page) is not supported in
// this path (dm_err).
//
// Drain: abort (layer_seq) or soft_reset drop the jobs that have not started,
// finish the commands already sent (the writer / reader keep moving their
// data, so the DataMover never stalls), suppress dm_done / dm_done2, and stay
// busy until every pointer has caught up. Reset by peripheral_reset only.
//
// DataMover command word (64-bit address, 104 bits):
//   [22:0] BTT  [23] TYPE=1 (INCR)  [29:24] DSA=0  [30] EOF=1  [31] DRR=0
//   [95:32] SADDR  [99:96] TAG  [103:100] reserved
// Status byte: [3:0] TAG  [4] INTERR  [5] DECERR  [6] SLVERR  [7] OKAY
`timescale 1ns / 1ps

module seg_accel_dm_cmd (
    (* X_INTERFACE_INFO = "xilinx.com:signal:clock:1.0 clk CLK" *)
    (* X_INTERFACE_PARAMETER = "ASSOCIATED_BUSIF m_axis_mm2s_cmd:m_axis_s2mm_cmd:s_axis_mm2s_sts:s_axis_s2mm_sts:s_axis_load:m_axis_store, ASSOCIATED_RESET rst" *)
    input  wire         clk,
    (* X_INTERFACE_INFO = "xilinx.com:signal:reset:1.0 rst RST" *)
    (* X_INTERFACE_PARAMETER = "POLARITY ACTIVE_HIGH" *)
    input  wire         rst,
    input  wire         abort,           // layer_seq: stop the run, drain
    input  wire         soft_reset,      // seg_accel_regs: drain
    output wire         dm_busy,         // a job or a drain is in progress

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

    // results (to both lanes and the Page Table)
    output reg          dm_done,         // a LOAD finished (page now holds the data)
    output reg  [3:0]   dm_done_page,
    output reg          dm_done2,        // a STORE finished (page may be reused)
    output reg  [3:0]   dm_done2_page,
    output reg          dm_err,

    // to axi_datamover_0/S_AXIS_MM2S_CMD
    (* X_INTERFACE_INFO = "xilinx.com:interface:axis:1.0 m_axis_mm2s_cmd TDATA" *)
    output reg  [103:0] m_axis_mm2s_cmd_tdata,
    (* X_INTERFACE_INFO = "xilinx.com:interface:axis:1.0 m_axis_mm2s_cmd TVALID" *)
    output reg          m_axis_mm2s_cmd_tvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:axis:1.0 m_axis_mm2s_cmd TREADY" *)
    input  wire         m_axis_mm2s_cmd_tready,

    // to axi_datamover_0/S_AXIS_S2MM_CMD
    (* X_INTERFACE_INFO = "xilinx.com:interface:axis:1.0 m_axis_s2mm_cmd TDATA" *)
    output reg  [103:0] m_axis_s2mm_cmd_tdata,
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
    output wire         s_axis_s2mm_sts_tready,

    // LOAD data from axi_datamover_0/M_AXIS_MM2S
    (* X_INTERFACE_INFO = "xilinx.com:interface:axis:1.0 s_axis_load TDATA" *)
    input  wire [127:0] s_axis_load_tdata,
    (* X_INTERFACE_INFO = "xilinx.com:interface:axis:1.0 s_axis_load TKEEP" *)
    input  wire [15:0]  s_axis_load_tkeep,
    (* X_INTERFACE_INFO = "xilinx.com:interface:axis:1.0 s_axis_load TLAST" *)
    input  wire         s_axis_load_tlast,
    (* X_INTERFACE_INFO = "xilinx.com:interface:axis:1.0 s_axis_load TVALID" *)
    input  wire         s_axis_load_tvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:axis:1.0 s_axis_load TREADY" *)
    output wire         s_axis_load_tready,

    // STORE data to axi_datamover_0/S_AXIS_S2MM
    (* X_INTERFACE_INFO = "xilinx.com:interface:axis:1.0 m_axis_store TDATA" *)
    output wire [127:0] m_axis_store_tdata,
    (* X_INTERFACE_INFO = "xilinx.com:interface:axis:1.0 m_axis_store TKEEP" *)
    output wire [15:0]  m_axis_store_tkeep,
    (* X_INTERFACE_INFO = "xilinx.com:interface:axis:1.0 m_axis_store TLAST" *)
    output wire         m_axis_store_tlast,
    (* X_INTERFACE_INFO = "xilinx.com:interface:axis:1.0 m_axis_store TVALID" *)
    output wire         m_axis_store_tvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:axis:1.0 m_axis_store TREADY" *)
    input  wire         m_axis_store_tready,

    // page_mem port A: page writer (LOAD) and page reader (STORE, 1-cycle read)
    output reg          pw_en,
    output reg  [3:0]   pw_page,
    output reg  [11:0]  pw_addr,        // 128-bit word of the 64 KB page (phase 7.1)
    output reg  [127:0] pw_data,
    output wire         pr_en,
    output wire [3:0]   pr_page,
    output wire [11:0]  pr_addr,
    input  wire [127:0] pr_data
);

    localparam [1:0] OP_LOAD = 2'd0, OP_STORE = 2'd1, OP_COPY = 2'd2, OP_LOADQ = 2'd3;
    localparam integer Q = 4;                    // jobs per direction

    function [103:0] dm_word(input [39:0] addr, input [22:0] btt);
        dm_word = {4'd0, 4'd0, 24'd0, addr, 1'b0, 1'b1, 6'd0, 1'b1, btt};
    endfunction

    // ---------------- accept (two lanes x two queues) ----------------
    // abort / soft reset, registered (phase 4.4: it fans out to every queue write).
    // A job accepted in the cycle before it takes effect is simply drained.
    reg  stop;
    always @(posedge clk) stop <= !rst && (abort || soft_reset);
    reg  [2:0] ld_wp, ld_ip, ld_dp, ld_cp;       // ring pointers (2-bit index + wrap bit)
    reg  [2:0] st_wp, st_ip, st_dp, st_cp;
    reg        ld_last1, st_last1;                // lane 1 had the last accepted job
    reg        draining;
    wire take = !stop && !draining;              // no new jobs until a drain has finished

    // jobs in a queue, 3-bit difference (in a wider context the pointer wrap
    // gives -4 instead of 4 and the queue would take a fifth job)
    wire [2:0] ld_n = ld_wp - ld_cp;
    wire [2:0] st_n = st_wp - st_cp;
    reg  lj_v, sj_v;                             // accepted job on its way into the queue (phase 7.2)
    wire ld_space = ld_n != 3'd4 && !(ld_n == 3'd3 && lj_v);
    wire st_space = st_n != 3'd4 && !(st_n == 3'd3 && sj_v);

    wire w0_ld = dm_valid  && (dm_op  == OP_LOAD || dm_op  == OP_LOADQ);
    wire w1_ld = dm1_valid && (dm1_op == OP_LOAD || dm1_op == OP_LOADQ);
    wire w0_st = dm_valid  && dm_op  == OP_STORE, w1_st = dm1_valid && dm1_op == OP_STORE;
    wire w0_cp = dm_valid  && dm_op  == OP_COPY,  w1_cp = dm1_valid && dm1_op == OP_COPY;
    wire g0_ld = take && ld_space && w0_ld && (!w1_ld || ld_last1);
    wire g1_ld = take && ld_space && w1_ld && (!w0_ld || !ld_last1);
    wire g0_st = take && st_space && w0_st && (!w1_st || st_last1);
    wire g1_st = take && st_space && w1_st && (!w0_st || !st_last1);
    wire g0_cp = take && w0_cp, g1_cp = take && w1_cp;
    assign dm_ready  = g0_ld || g0_st || g0_cp;
    assign dm1_ready = g1_ld || g1_st || g1_cp;

    // job of each queue, registered from the granted lane; it enters the queue one cycle later
    reg  [39:0] l_ddr,  s_ddr;
    reg  [31:0] l_dstr, s_dstr;
    reg  [15:0] l_rows, l_rlen, l_ba, l_bstr, s_rows, s_rlen, s_ba;
    reg  [3:0]  l_pg,   s_pg;
    reg         l_qt;                                         // quiet LOAD
    always @(posedge clk) begin
        l_ddr  <= g1_ld ? dm1_ddr_addr   : dm_ddr_addr;
        l_dstr <= g1_ld ? dm1_ddr_stride : dm_ddr_stride;
        l_rows <= g1_ld ? dm1_rows       : dm_rows;
        l_rlen <= g1_ld ? dm1_row_len    : dm_row_len;
        l_pg   <= g1_ld ? dm1_page       : dm_page;
        l_ba   <= g1_ld ? dm1_buf_addr   : dm_buf_addr;
        l_bstr <= g1_ld ? dm1_buf_stride : dm_buf_stride;
        l_qt   <= g1_ld ? dm1_op[1]      : dm_op[1];
        s_ddr  <= g1_st ? dm1_ddr_addr   : dm_ddr_addr;
        s_dstr <= g1_st ? dm1_ddr_stride : dm_ddr_stride;
        s_rows <= g1_st ? dm1_rows       : dm_rows;
        s_rlen <= g1_st ? dm1_row_len    : dm_row_len;
        s_pg   <= g1_st ? dm1_page       : dm_page;
        s_ba   <= g1_st ? dm1_buf_addr   : dm_buf_addr;
    end
    // the page side is always contiguous; rows contiguous in DDR too -> one command
    wire [31:0] l_bytes = l_rows * l_rlen, s_bytes = s_rows * s_rlen;
    wire        l_contig = l_dstr == {16'd0, l_rlen} && l_bstr == l_rlen && l_bytes <= 32'd65536;
    wire        l_pdense = l_bstr == l_rlen;            // page side contiguous
    wire        s_contig = s_dstr == {16'd0, s_rlen} && s_bytes <= 32'd65536;

    // job rings
    reg [39:0] lq_ddr  [0:Q-1], sq_ddr  [0:Q-1];
    reg [31:0] lq_dstr [0:Q-1], sq_dstr [0:Q-1];
    reg [15:0] lq_cmds [0:Q-1], sq_cmds [0:Q-1];      // DataMover commands (rows, or 1)
    reg [16:0] lq_btt  [0:Q-1], sq_btt  [0:Q-1];      // bytes per command
    reg [12:0] lq_words[0:Q-1], sq_words[0:Q-1];      // words of the whole job (<= 4096)
    reg [11:0] lq_word0[0:Q-1], sq_word0[0:Q-1];      // first word in the page
    reg [12:0] lq_rowwd[0:Q-1];                       // LOAD: words per page row (all, if dense)
    reg [11:0] lq_pitch[0:Q-1];                       // LOAD: words from one page row to the next
    reg [12:0] sq_wpc  [0:Q-1];                       // STORE: words per command (TLAST)
    reg [3:0]  lq_pg   [0:Q-1], sq_pg   [0:Q-1];
    reg        lq_qt   [0:Q-1];                       // LOAD without dm_done

    // ---------------- LOAD: MM2S commands ----------------
    reg [15:0] ld_irow;          // commands sent of job ld_ip
    reg [39:0] ld_iaddr;
    wire [1:0] lip = ld_ip[1:0];
    wire       ld_issue = ld_ip != ld_wp && (!m_axis_mm2s_cmd_tvalid || m_axis_mm2s_cmd_tready) &&
                          !(stop && ld_irow == 16'd0);           // a drain starts no new job
    wire [39:0] ld_caddr = (ld_irow == 16'd0) ? lq_ddr[lip] : ld_iaddr;

    // ---------------- LOAD: page writer ----------------
    reg [12:0] ld_wcnt, ld_wcol;
    reg [11:0] ld_wrow;                                // page word of the current row's start
    wire [1:0] ldp = ld_dp[1:0];
    assign s_axis_load_tready = ld_dp != ld_ip || (ld_irow != 16'd0);   // data only for issued jobs
    wire       ld_beat = s_axis_load_tvalid && s_axis_load_tready;

    // ---------------- LOAD: completion ----------------
    reg [15:0] ld_sts;           // MM2S statuses not yet matched to a job
    wire [1:0] lcp = ld_cp[1:0];
    wire       ld_fin = ld_cp != ld_dp && ld_sts >= lq_cmds[lcp];

    // ---------------- STORE: S2MM commands ----------------
    reg [15:0] st_irow;
    reg [39:0] st_iaddr;
    wire [1:0] sip = st_ip[1:0];
    wire       st_issue = st_ip != st_wp && (!m_axis_s2mm_cmd_tvalid || m_axis_s2mm_cmd_tready) &&
                          !(stop && st_irow == 16'd0);
    wire [39:0] st_caddr = (st_irow == 16'd0) ? sq_ddr[sip] : st_iaddr;

    // ---------------- STORE: page reader -> 4-entry FIFO -> m_axis_store ----------------
    reg [12:0]  st_rcnt, st_rcmd;            // words read in the job / in the current command
    reg [128:0] rf [0:3];                    // {tlast, data}
    reg [2:0]   rf_wp, rf_rp;
    reg         rd_v, rd_last;               // a read is in flight (data next cycle)
    wire [1:0]  sdp = st_dp[1:0];
    wire [2:0]  rf_cnt = rf_wp - rf_rp;
    wire        st_job = st_dp != st_ip || (st_irow != 16'd0);        // only jobs being issued
    wire        rd_go  = st_job && (rf_cnt + {2'd0, rd_v}) < 3'd3;
    wire        rd_lst = st_rcmd + 13'd1 == sq_wpc[sdp];
    assign pr_en   = rd_go;
    assign pr_page = sq_pg[sdp];
    assign pr_addr = sq_word0[sdp] + st_rcnt[11:0];
    assign m_axis_store_tvalid = rf_cnt != 3'd0;
    assign m_axis_store_tdata  = rf[rf_rp[1:0]][127:0];
    assign m_axis_store_tlast  = rf[rf_rp[1:0]][128];
    assign m_axis_store_tkeep  = 16'hFFFF;

    // ---------------- STORE: completion ----------------
    reg [15:0] st_sts;
    wire [1:0] scp = st_cp[1:0];
    wire       st_fin = st_cp != st_ip && st_sts >= sq_cmds[scp];   // S2MM status = data written

    assign s_axis_mm2s_sts_tready = 1'b1;
    assign s_axis_s2mm_sts_tready = 1'b1;
    wire sts_bad_mm2s = !s_axis_mm2s_sts_tdata[7] || |s_axis_mm2s_sts_tdata[6:4];
    wire sts_bad_s2mm = !s_axis_s2mm_sts_tdata[7] || |s_axis_s2mm_sts_tdata[6:4];

    assign dm_busy = lj_v || sj_v || ld_wp != ld_cp || st_wp != st_cp || m_axis_mm2s_cmd_tvalid ||
                     m_axis_s2mm_cmd_tvalid || rf_cnt != 3'd0 || rd_v;

    always @(posedge clk) begin
        if (rst) begin
            ld_wp <= 3'd0; ld_ip <= 3'd0; ld_dp <= 3'd0; ld_cp <= 3'd0;
            st_wp <= 3'd0; st_ip <= 3'd0; st_dp <= 3'd0; st_cp <= 3'd0;
            ld_last1 <= 1'b0; st_last1 <= 1'b0; draining <= 1'b0; lj_v <= 1'b0; sj_v <= 1'b0;
            ld_irow <= 16'd0; ld_iaddr <= 40'd0; ld_wcnt <= 13'd0; ld_sts <= 16'd0;
            ld_wcol <= 13'd0; ld_wrow <= 12'd0;
            st_irow <= 16'd0; st_iaddr <= 40'd0; st_rcnt <= 13'd0; st_rcmd <= 13'd0; st_sts <= 16'd0;
            rf_wp <= 3'd0; rf_rp <= 3'd0; rd_v <= 1'b0; rd_last <= 1'b0;
            m_axis_mm2s_cmd_tvalid <= 1'b0; m_axis_mm2s_cmd_tdata <= 104'd0;
            m_axis_s2mm_cmd_tvalid <= 1'b0; m_axis_s2mm_cmd_tdata <= 104'd0;
            pw_en <= 1'b0; pw_page <= 4'd0; pw_addr <= 12'd0; pw_data <= 128'd0;
            dm_done <= 1'b0; dm_done_page <= 4'd0; dm_done2 <= 1'b0; dm_done2_page <= 4'd0; dm_err <= 1'b0;
        end else begin
            dm_done  <= 1'b0;
            dm_done2 <= 1'b0;
            dm_err   <= 1'b0;
            pw_en    <= 1'b0;

            // ---- accept ----
            lj_v <= g0_ld || g1_ld;
            sj_v <= g0_st || g1_st;
            if (g0_ld || g1_ld) ld_last1 <= g1_ld;
            if (g0_st || g1_st) st_last1 <= g1_st;
            if (lj_v) begin
                lq_ddr[ld_wp[1:0]]   <= l_ddr;
                lq_dstr[ld_wp[1:0]]  <= l_dstr;
                lq_cmds[ld_wp[1:0]]  <= l_contig ? 16'd1 : l_rows;
                lq_btt[ld_wp[1:0]]   <= l_contig ? l_bytes[16:0] : {1'b0, l_rlen};
                lq_words[ld_wp[1:0]] <= l_bytes[16:4];
                lq_word0[ld_wp[1:0]] <= l_ba[15:4];
                lq_rowwd[ld_wp[1:0]] <= l_pdense ? l_bytes[16:4] : {1'b0, l_rlen[15:4]};
                lq_pitch[ld_wp[1:0]] <= l_bstr[15:4];
                lq_pg[ld_wp[1:0]]    <= l_pg;
                lq_qt[ld_wp[1:0]]    <= l_qt;
                ld_wp <= ld_wp + 3'd1;
            end
            if (sj_v) begin
                sq_ddr[st_wp[1:0]]   <= s_ddr;
                sq_dstr[st_wp[1:0]]  <= s_dstr;
                sq_cmds[st_wp[1:0]]  <= s_contig ? 16'd1 : s_rows;
                sq_btt[st_wp[1:0]]   <= s_contig ? s_bytes[16:0] : {1'b0, s_rlen};
                sq_wpc[st_wp[1:0]]   <= s_contig ? s_bytes[16:4] : {1'b0, s_rlen[15:4]};
                sq_words[st_wp[1:0]] <= s_bytes[16:4];
                sq_word0[st_wp[1:0]] <= s_ba[15:4];
                sq_pg[st_wp[1:0]]    <= s_pg;
                st_wp <= st_wp + 3'd1;
            end
            if (g0_cp || g1_cp) dm_err <= 1'b1;          // COPY: not in this data path

            // ---- LOAD: MM2S commands, row by row ----
            if (m_axis_mm2s_cmd_tvalid && m_axis_mm2s_cmd_tready) m_axis_mm2s_cmd_tvalid <= 1'b0;
            if (ld_issue) begin
                m_axis_mm2s_cmd_tvalid <= 1'b1;
                m_axis_mm2s_cmd_tdata  <= dm_word(ld_caddr, {6'd0, lq_btt[lip]});
                ld_iaddr <= ld_caddr + lq_dstr[lip];
                if (ld_irow + 16'd1 == lq_cmds[lip]) begin ld_irow <= 16'd0; ld_ip <= ld_ip + 3'd1; end
                else                                        ld_irow <= ld_irow + 16'd1;
            end

            // ---- LOAD: write every beat into the page ----
            if (ld_beat) begin
                pw_en   <= 1'b1;
                pw_page <= lq_pg[ldp];
                pw_addr <= (ld_wcnt == 13'd0 ? lq_word0[ldp] : ld_wrow) + ld_wcol[11:0];
                pw_data <= s_axis_load_tdata;
                if (ld_wcnt == 13'd0) ld_wrow <= lq_word0[ldp];
                if (ld_wcol + 13'd1 == lq_rowwd[ldp]) begin          // next page row
                    ld_wcol <= 13'd0;
                    ld_wrow <= (ld_wcnt == 13'd0 ? lq_word0[ldp] : ld_wrow) + lq_pitch[ldp];
                end else ld_wcol <= ld_wcol + 13'd1;
                if (ld_wcnt + 13'd1 == lq_words[ldp]) begin
                    ld_wcnt <= 13'd0; ld_wcol <= 13'd0; ld_dp <= ld_dp + 3'd1;
                end else ld_wcnt <= ld_wcnt + 13'd1;
            end

            // ---- LOAD: statuses and completion ----
            if (s_axis_mm2s_sts_tvalid && sts_bad_mm2s && !draining && !stop) dm_err <= 1'b1;
            ld_sts <= ld_sts + {15'd0, s_axis_mm2s_sts_tvalid} - (ld_fin ? lq_cmds[lcp] : 16'd0);
            if (ld_fin) begin
                ld_cp <= ld_cp + 3'd1;
                if (!draining && !stop && !lq_qt[lcp]) begin dm_done <= 1'b1; dm_done_page <= lq_pg[lcp]; end
            end

            // ---- STORE: S2MM commands ----
            if (m_axis_s2mm_cmd_tvalid && m_axis_s2mm_cmd_tready) m_axis_s2mm_cmd_tvalid <= 1'b0;
            if (st_issue) begin
                m_axis_s2mm_cmd_tvalid <= 1'b1;
                m_axis_s2mm_cmd_tdata  <= dm_word(st_caddr, {6'd0, sq_btt[sip]});
                st_iaddr <= st_caddr + sq_dstr[sip];
                if (st_irow + 16'd1 == sq_cmds[sip]) begin st_irow <= 16'd0; st_ip <= st_ip + 3'd1; end
                else                                        st_irow <= st_irow + 16'd1;
            end

            // ---- STORE: read the page into the FIFO ----
            rd_v <= rd_go;
            rd_last <= rd_lst;
            if (rd_v) begin rf[rf_wp[1:0]] <= {rd_last, pr_data}; rf_wp <= rf_wp + 3'd1; end
            if (m_axis_store_tvalid && m_axis_store_tready) rf_rp <= rf_rp + 3'd1;
            if (rd_go) begin
                st_rcmd <= rd_lst ? 13'd0 : st_rcmd + 13'd1;
                if (st_rcnt + 13'd1 == sq_words[sdp]) begin st_rcnt <= 13'd0; st_dp <= st_dp + 3'd1; end
                else                                         st_rcnt <= st_rcnt + 13'd1;
            end

            // ---- STORE: statuses and completion ----
            if (s_axis_s2mm_sts_tvalid && sts_bad_s2mm && !draining && !stop) dm_err <= 1'b1;
            st_sts <= st_sts + {15'd0, s_axis_s2mm_sts_tvalid} - (st_fin ? sq_cmds[scp] : 16'd0);
            if (st_fin) begin
                st_cp <= st_cp + 3'd1;
                if (!draining && !stop) begin dm_done2 <= 1'b1; dm_done2_page <= sq_pg[scp]; end
            end

            // ---- drain: drop jobs that have not started; finish the rest quietly ----
            if (stop) begin
                draining <= 1'b1;
                ld_wp <= ld_ip + {2'd0, ld_irow != 16'd0};      // keep a job that is half sent
                st_wp <= st_ip + {2'd0, st_irow != 16'd0};
            end else if (draining && !dm_busy) begin
                draining <= 1'b0;
            end
        end
    end

    wire _unused = &{1'b0, dm_src_page, dm1_src_page,
                     s_axis_load_tkeep, s_axis_load_tlast};

endmodule
