// One LOAD path of seg_accel_dm_cmd (phase 8.1): DDR --MM2S--> page writer, with its own
// DataMover. Queue of 4 parts (rows x btt bytes), four ring pointers:
//   wp accepted   ip commands sent   dp data written   cp completed (taken by dm_cmd)
// seg_accel_dm_cmd splits every LOAD over two of these. The caller never has more than 4 parts
// outstanding, so there is no "full" output.
// Writer: pw_* is registered; nx_v / nx_page / nx_lane tell where the beat on offer goes, and
// with hold = 1 it is not taken (the other path writes the same lane of the same page).
// stop: drop the parts that have not started; the ones already sent are finished.
`timescale 1ns / 1ps

module seg_accel_dm_load (
    input  wire         clk,
    input  wire         rst,
    input  wire         stop,
    output wire         busy,

    input  wire         push,
    input  wire [39:0]  p_ddr,           // first row
    input  wire [32:0]  p_dstr,          // DDR bytes from one row to the next
    input  wire [15:0]  p_cmds,          // rows = DataMover commands
    input  wire [16:0]  p_btt,           // bytes per command
    input  wire [12:0]  p_words,         // 128-bit words in all (1 .. 4096)
    input  wire [11:0]  p_word0,         // first page word
    input  wire [12:0]  p_rowwd,         // words per page row
    input  wire [12:0]  p_pitch,         // page words from one row to the next
    input  wire [3:0]   p_page,

    output wire         fin,             // the oldest part is in the page, every status arrived
    input  wire         pop,
    output wire         sts_bad,

    output reg  [103:0] cmd_tdata,
    output reg          cmd_tvalid,
    input  wire         cmd_tready,
    input  wire [7:0]   sts_tdata,
    input  wire         sts_tvalid,
    input  wire [127:0] s_tdata,
    input  wire         s_tvalid,
    output wire         s_tready,

    input  wire         hold,
    output wire         nx_v,
    output wire [3:0]   nx_page,
    output wire         nx_lane,
    output reg          pw_en,
    output reg  [3:0]   pw_page,
    output reg  [11:0]  pw_addr,
    output reg  [127:0] pw_data
);
    reg [2:0]  wp, ip, dp, cp;
    reg [39:0] q_ddr   [0:3];
    reg [32:0] q_dstr  [0:3];
    reg [15:0] q_cmds  [0:3];
    reg [16:0] q_btt   [0:3];
    reg [12:0] q_words [0:3];
    reg [11:0] q_word0 [0:3];
    reg [12:0] q_rowwd [0:3];
    reg [12:0] q_pitch [0:3];
    reg [3:0]  q_page  [0:3];

    // commands
    reg  [15:0] irow;
    reg  [39:0] iaddr;
    wire [1:0]  i = ip[1:0];
    wire        issue = ip != wp && (!cmd_tvalid || cmd_tready) && !(stop && irow == 16'd0);
    wire [39:0] caddr = (irow == 16'd0) ? q_ddr[i] : iaddr;

    // writer
    reg  [12:0] wcnt, wcol;
    reg  [11:0] wrow;
    wire [1:0]  d = dp[1:0];
    wire        job  = dp != ip || irow != 16'd0;            // data only for issued parts
    wire [11:0] base = (wcnt == 13'd0) ? q_word0[d] : wrow;
    assign nx_v     = s_tvalid && job;
    assign nx_page  = q_page[d];
    assign nx_lane  = base[0] ^ wcol[0];
    assign s_tready = job && !hold;
    wire        beat = s_tvalid && s_tready;

    // completion
    reg  [15:0] sts;
    wire [1:0]  c = cp[1:0];
    assign fin     = cp != dp && sts >= q_cmds[c];
    assign sts_bad = sts_tvalid && (!sts_tdata[7] || |sts_tdata[6:4]);
    assign busy    = wp != cp || cmd_tvalid;

    always @(posedge clk) begin
        if (push) begin
            q_ddr[wp[1:0]]   <= p_ddr;   q_dstr[wp[1:0]]  <= p_dstr;  q_cmds[wp[1:0]]  <= p_cmds;
            q_btt[wp[1:0]]   <= p_btt;   q_words[wp[1:0]] <= p_words; q_word0[wp[1:0]] <= p_word0;
            q_rowwd[wp[1:0]] <= p_rowwd; q_pitch[wp[1:0]] <= p_pitch; q_page[wp[1:0]]  <= p_page;
        end
        pw_page <= q_page[d];
        pw_addr <= base + wcol[11:0];
        pw_data <= s_tdata;
        if (rst) begin
            wp <= 3'd0; ip <= 3'd0; dp <= 3'd0; cp <= 3'd0;
            irow <= 16'd0; iaddr <= 40'd0; wcnt <= 13'd0; wcol <= 13'd0; wrow <= 12'd0; sts <= 16'd0;
            cmd_tvalid <= 1'b0; cmd_tdata <= 104'd0; pw_en <= 1'b0;
        end else begin
            pw_en <= beat;
            if (push) wp <= wp + 3'd1;

            if (cmd_tvalid && cmd_tready) cmd_tvalid <= 1'b0;
            if (issue) begin
                cmd_tvalid <= 1'b1;
                cmd_tdata  <= {8'd0, 24'd0, caddr, 1'b0, 1'b1, 6'd0, 1'b1, 6'd0, q_btt[i]};
                iaddr <= caddr + {7'd0, q_dstr[i]};
                if (irow + 16'd1 == q_cmds[i]) begin irow <= 16'd0; ip <= ip + 3'd1; end
                else                                 irow <= irow + 16'd1;
            end

            if (beat) begin
                if (wcnt == 13'd0) wrow <= q_word0[d];
                if (wcol + 13'd1 == q_rowwd[d]) begin
                    wcol <= 13'd0; wrow <= base + q_pitch[d][11:0];
                end else wcol <= wcol + 13'd1;
                if (wcnt + 13'd1 == q_words[d]) begin
                    wcnt <= 13'd0; wcol <= 13'd0; dp <= dp + 3'd1;
                end else wcnt <= wcnt + 13'd1;
            end

            sts <= sts + {15'd0, sts_tvalid} - (pop ? q_cmds[c] : 16'd0);
            if (pop) cp <= cp + 3'd1;

            if (stop) wp <= ip + {2'd0, irow != 16'd0};          // keep a part that is half sent
        end
    end
endmodule
