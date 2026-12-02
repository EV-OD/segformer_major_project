// Page Table / Scoreboard (ARCHITECTURE.md §5.3).
// 16 page ids, each its own 32 KB bank in page_mem: 0..7 at the act address
// window, 8..11 out, 12..15 wgt. Every lane (loop_gen per engine) sets states
// through its own set port; dm_cmd finishes the mover's transitions on its own:
// dm_done (a LOAD landed) LOADING -> READY, dm_done2 (a STORE landed)
// STORING -> EMPTY. Since phase 3.5 both can come in the same cycle. The lanes only ever change pages they
// own at that moment, so the two set ports never write the same page in one
// cycle (port 1 would win). clear (layer_seq abort) sets every page EMPTY, so a
// run that was stopped half-way leaves no READY / DIRTY page behind.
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
    input  wire                 clear,

    input  wire                 set_valid,      // lane 0 (loop_gen)
    input  wire [3:0]           set_page,
    input  wire [2:0]           set_state,
    input  wire                 set1_valid,     // lane 1 (loop_gen_1)
    input  wire [3:0]           set1_page,
    input  wire [2:0]           set1_state,

    input  wire                 dm_done,
    input  wire [3:0]           dm_done_page,
    input  wire                 dm_done2,
    input  wire [3:0]           dm_done2_page,

    output wire [NPAGES*3-1:0]  pt_state
);

    localparam [2:0] PG_EMPTY = 3'd0, PG_LOADING = 3'd1, PG_READY = 3'd2,
                     PG_IN_USE = 3'd3, PG_DIRTY = 3'd4, PG_STORING = 3'd5;

    reg [2:0] state_r [0:NPAGES-1];

    integer i;
    always @(posedge clk) begin
        if (rst || clear) begin
            for (i = 0; i < NPAGES; i = i + 1) state_r[i] <= PG_EMPTY;
        end else begin
            if (dm_done  && state_r[dm_done_page]  == PG_LOADING) state_r[dm_done_page]  <= PG_READY;
            if (dm_done2 && state_r[dm_done2_page] == PG_STORING) state_r[dm_done2_page] <= PG_EMPTY;
            if (set_valid)  state_r[set_page]  <= set_state;
            if (set1_valid) state_r[set1_page] <= set1_state;
        end
    end

    genvar g;
    generate
        for (g = 0; g < NPAGES; g = g + 1) begin : g_flat
            assign pt_state[g*3 +: 3] = state_r[g];
        end
    endgenerate

endmodule
