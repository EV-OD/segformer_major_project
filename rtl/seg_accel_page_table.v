// Page Table / Scoreboard (ARCHITECTURE.md §5.3).
// Global page ids: 0..7 activation bank, 8..11 output bank (12..15 spare).
// The Loop Generator sets states explicitly; dm_done finishes the mover's
// transitions on its own (LOADING -> READY, STORING -> EMPTY).
`timescale 1ns / 1ps

module seg_accel_page_table #(
    parameter integer NPAGES = 16
) (
    (* X_INTERFACE_INFO = "xilinx.com:signal:clock:1.0 clk CLK" *)
    (* X_INTERFACE_PARAMETER = "ASSOCIATED_RESET rst" *)
    input  wire                 clk,
    (* X_INTERFACE_INFO = "xilinx.com:signal:reset:1.0 rst RST" *)
    (* X_INTERFACE_PARAMETER = "POLARITY ACTIVE_HIGH" *)
    input  wire                 rst,

    input  wire                 set_valid,
    input  wire [3:0]           set_page,
    input  wire [2:0]           set_state,
    input  wire [15:0]          set_tag,
    input  wire [1:0]           set_bank,

    input  wire                 dm_done,
    input  wire [3:0]           dm_done_page,

    output wire [NPAGES*3-1:0]  pt_state,
    output wire [NPAGES*16-1:0] pt_tag,
    output wire [NPAGES*2-1:0]  pt_bank
);

    localparam [2:0] PG_EMPTY = 3'd0, PG_LOADING = 3'd1, PG_READY = 3'd2,
                     PG_IN_USE = 3'd3, PG_DIRTY = 3'd4, PG_STORING = 3'd5;

    reg [2:0]  state_r [0:NPAGES-1];
    reg [15:0] tag_r   [0:NPAGES-1];
    reg [1:0]  bank_r  [0:NPAGES-1];

    integer i;
    always @(posedge clk) begin
        if (rst) begin
            for (i = 0; i < NPAGES; i = i + 1) begin
                state_r[i] <= PG_EMPTY;
                tag_r[i]   <= 16'd0;
                bank_r[i]  <= 2'd0;
            end
        end else begin
            if (dm_done) begin
                if (state_r[dm_done_page] == PG_LOADING) state_r[dm_done_page] <= PG_READY;
                if (state_r[dm_done_page] == PG_STORING) state_r[dm_done_page] <= PG_EMPTY;
            end
            if (set_valid) begin
                state_r[set_page] <= set_state;
                tag_r[set_page]   <= set_tag;
                bank_r[set_page]  <= set_bank;
            end
        end
    end

    genvar g;
    generate
        for (g = 0; g < NPAGES; g = g + 1) begin : g_flat
            assign pt_state[g*3  +: 3]  = state_r[g];
            assign pt_tag  [g*16 +: 16] = tag_r[g];
            assign pt_bank [g*2  +: 2]  = bank_r[g];
        end
    endgenerate

endmodule
