// Tile / Loop Generator (ARCHITECTURE.md §6.2) -- ABSTRACT, Phase 1.
// Runs exactly one tile per layer: LOAD in_page -> COMPUTE -> STORE out_page,
// gated by the Page Table. The real version iterates the tile grid, overlaps
// LOAD of tile n+1 with COMPUTE of tile n, and loads weight blocks.
`timescale 1ns / 1ps

module seg_accel_loopgen (
    (* X_INTERFACE_INFO = "xilinx.com:signal:clock:1.0 clk CLK" *)
    (* X_INTERFACE_PARAMETER = "ASSOCIATED_RESET rst" *)
    input  wire         clk,
    (* X_INTERFACE_INFO = "xilinx.com:signal:reset:1.0 rst RST" *)
    (* X_INTERFACE_PARAMETER = "POLARITY ACTIVE_HIGH" *)
    input  wire         rst,

    input  wire         start,
    input  wire [255:0] desc,
    input  wire [63:0]  frame_addr,
    input  wire [63:0]  out_addr,
    input  wire [63:0]  weight_base,
    output reg          done,
    output reg          err,
    output reg  [7:0]   err_code,
    output reg  [7:0]   err_src,

    // Data Mover command (§7.1)
    output reg          dm_valid,
    input  wire         dm_ready,
    output reg  [1:0]   dm_op,
    output reg  [39:0]  dm_ddr_addr,
    output reg  [3:0]   dm_page,
    output reg  [15:0]  dm_buf_addr,
    output reg  [3:0]   dm_src_page,
    output reg  [15:0]  dm_rows,
    output reg  [15:0]  dm_row_len,
    output reg  [31:0]  dm_ddr_stride,
    output reg  [15:0]  dm_buf_stride,
    input  wire         dm_done,
    input  wire [3:0]   dm_done_page,
    input  wire         dm_err,

    // Data Routers (§7.2)
    output reg  [1:0]   sel_a,
    output reg  [15:0]  page_base_a,
    output reg  [1:0]   sel_b_in,
    output reg  [1:0]   sel_b_out,
    output reg  [15:0]  page_base_b_in,
    output reg  [15:0]  page_base_b_out,

    // Compute Engine (§7.3)
    output reg          eng_start,
    output reg  [7:0]   eng_op,
    output reg  [31:0]  eng_arg,
    output reg  [3:0]   eng_in_page,
    output reg  [15:0]  eng_w_base,
    output reg  [3:0]   eng_out_page,
    output reg  [15:0]  eng_len,
    input  wire         eng_busy,
    input  wire         eng_done,
    input  wire         eng_err,

    // Page Table (§7.4)
    output reg          pt_set_valid,
    output reg  [3:0]   pt_set_page,
    output reg  [2:0]   pt_set_state,
    output reg  [15:0]  pt_set_tag,
    output reg  [1:0]   pt_set_bank,
    input  wire [47:0]  pt_state
);

    localparam [1:0] OP_LOAD = 2'd0, OP_STORE = 2'd1, OP_COPY = 2'd2;
    localparam [1:0] BANK_ACT = 2'd0, BANK_WGT = 2'd1, BANK_OUT = 2'd2;
    localparam [2:0] PG_EMPTY = 3'd0, PG_LOADING = 3'd1, PG_READY = 3'd2,
                     PG_IN_USE = 3'd3, PG_DIRTY = 3'd4, PG_STORING = 3'd5;
    localparam [7:0] ERR_DM = 8'h02, ERR_ENG = 8'h03;
    localparam [7:0] SRC_MOVER = 8'h02, SRC_ENGINE = 8'h03;
    localparam integer PAGE_WORDS_LOG2 = 11;   // 32 KB page / 16 B per word

    localparam [3:0] S_IDLE = 4'd0, S_LOAD_REQ = 4'd1, S_LOAD_WAIT = 4'd2,
                     S_CMP_CHECK = 4'd3, S_CMP_WAIT = 4'd4, S_CMP_DONE = 4'd5,
                     S_STORE_REQ = 4'd6, S_STORE_WAIT = 4'd7, S_DONE = 4'd8, S_ERR = 4'd9;

    // descriptor fields (§6.3)
    wire [7:0]  d_type     = desc[7:0];
    wire [15:0] d_W        = desc[47:32];
    wire [15:0] d_C_in     = desc[63:48];
    wire [15:0] d_tile_h   = desc[111:96];
    wire [15:0] d_tile_w   = desc[127:112];
    wire [15:0] d_tile_c   = desc[143:128];
    wire [3:0]  d_in_page  = desc[147:144];
    wire [3:0]  d_out_page = desc[155:152];
    wire [31:0] d_in_off   = desc[191:160];
    wire [31:0] d_w_off    = desc[223:192];
    wire [31:0] d_out_off  = desc[255:224];

    wire [31:0] row_bytes  = d_tile_w * d_tile_c;
    wire [31:0] tile_bytes = d_tile_h * row_bytes[15:0];
    wire [2:0]  in_state   = pt_state[d_in_page*3 +: 3];

    reg [3:0] state;

    always @(posedge clk) begin
        if (rst) begin
            state <= S_IDLE;
            done <= 1'b0; err <= 1'b0; err_code <= 8'd0; err_src <= 8'd0;
            dm_valid <= 1'b0; dm_op <= OP_LOAD; dm_ddr_addr <= 40'd0; dm_page <= 4'd0;
            dm_buf_addr <= 16'd0; dm_src_page <= 4'd0; dm_rows <= 16'd0; dm_row_len <= 16'd0;
            dm_ddr_stride <= 32'd0; dm_buf_stride <= 16'd0;
            sel_a <= BANK_ACT; page_base_a <= 16'd0;
            sel_b_in <= BANK_ACT; sel_b_out <= BANK_OUT; page_base_b_in <= 16'd0; page_base_b_out <= 16'd0;
            eng_start <= 1'b0; eng_op <= 8'd0; eng_arg <= 32'd0; eng_in_page <= 4'd0;
            eng_w_base <= 16'd0; eng_out_page <= 4'd0; eng_len <= 16'd0;
            pt_set_valid <= 1'b0; pt_set_page <= 4'd0; pt_set_state <= PG_EMPTY;
            pt_set_tag <= 16'd0; pt_set_bank <= 2'd0;
        end else begin
            done <= 1'b0;
            err <= 1'b0;
            eng_start <= 1'b0;
            pt_set_valid <= 1'b0;

            case (state)
                S_IDLE: if (start) begin
                    // LOAD the input tile from DDR into in_page
                    dm_valid      <= 1'b1;
                    dm_op         <= OP_LOAD;
                    dm_ddr_addr   <= frame_addr[39:0] + {8'd0, d_in_off};
                    dm_page       <= d_in_page;
                    dm_buf_addr   <= 16'd0;
                    dm_rows       <= d_tile_h;
                    dm_row_len    <= row_bytes[15:0];
                    dm_ddr_stride <= d_W * d_C_in;
                    dm_buf_stride <= row_bytes[15:0];
                    sel_a         <= BANK_ACT;
                    page_base_a   <= {1'b0, d_in_page[2:0], {PAGE_WORDS_LOG2{1'b0}}};
                    pt_set_valid  <= 1'b1;
                    pt_set_page   <= d_in_page;
                    pt_set_state  <= PG_LOADING;
                    pt_set_tag    <= 16'd0;
                    pt_set_bank   <= BANK_ACT;
                    state         <= S_LOAD_REQ;
                end

                S_LOAD_REQ:  if (dm_ready) begin dm_valid <= 1'b0; state <= S_LOAD_WAIT; end
                S_LOAD_WAIT: if (dm_err) begin
                    err_code <= ERR_DM; err_src <= SRC_MOVER; state <= S_ERR;
                end else if (dm_done) begin
                    state <= S_CMP_CHECK;
                end

                // COMPUTE only on a READY page
                S_CMP_CHECK: if (in_state == PG_READY && !eng_busy) begin
                    eng_start       <= 1'b1;
                    eng_op          <= d_type;
                    eng_arg         <= d_w_off;     // element-wise ops: w_off holds the op argument
                    eng_in_page     <= d_in_page;
                    eng_out_page    <= d_out_page;
                    eng_w_base      <= d_w_off[19:4];
                    eng_len         <= tile_bytes[19:4];
                    sel_b_in        <= BANK_ACT;
                    sel_b_out       <= BANK_OUT;
                    page_base_b_in  <= {1'b0, d_in_page[2:0], {PAGE_WORDS_LOG2{1'b0}}};
                    page_base_b_out <= {2'b0, d_out_page[1:0], {PAGE_WORDS_LOG2{1'b0}}};
                    pt_set_valid    <= 1'b1;
                    pt_set_page     <= d_in_page;
                    pt_set_state    <= PG_IN_USE;
                    pt_set_bank     <= BANK_ACT;
                    state           <= S_CMP_WAIT;
                end

                S_CMP_WAIT: if (eng_err) begin
                    err_code <= ERR_ENG; err_src <= SRC_ENGINE; state <= S_ERR;
                end else if (eng_done) begin
                    // release the input page
                    pt_set_valid <= 1'b1;
                    pt_set_page  <= d_in_page;
                    pt_set_state <= PG_EMPTY;
                    pt_set_bank  <= BANK_ACT;
                    state        <= S_CMP_DONE;
                end

                S_CMP_DONE: begin
                    pt_set_valid <= 1'b1;
                    pt_set_page  <= d_out_page;
                    pt_set_state <= PG_DIRTY;
                    pt_set_bank  <= BANK_OUT;
                    state        <= S_STORE_REQ;
                end

                // STORE the result page to DDR
                S_STORE_REQ: begin
                    dm_valid      <= 1'b1;
                    dm_op         <= OP_STORE;
                    dm_ddr_addr   <= out_addr[39:0] + {8'd0, d_out_off};
                    dm_page       <= d_out_page;
                    dm_buf_addr   <= 16'd0;
                    dm_rows       <= d_tile_h;
                    dm_row_len    <= row_bytes[15:0];
                    dm_ddr_stride <= row_bytes;
                    dm_buf_stride <= row_bytes[15:0];
                    sel_a         <= BANK_OUT;
                    page_base_a   <= {2'b0, d_out_page[1:0], {PAGE_WORDS_LOG2{1'b0}}};
                    pt_set_valid  <= 1'b1;
                    pt_set_page   <= d_out_page;
                    pt_set_state  <= PG_STORING;
                    pt_set_bank   <= BANK_OUT;
                    state         <= S_STORE_WAIT;
                end

                S_STORE_WAIT: begin
                    if (dm_valid && dm_ready) dm_valid <= 1'b0;
                    if (dm_err) begin
                        dm_valid <= 1'b0;
                        err_code <= ERR_DM; err_src <= SRC_MOVER; state <= S_ERR;
                    end else if (dm_done) begin
                        state <= S_DONE;
                    end
                end

                S_DONE: begin done <= 1'b1; state <= S_IDLE; end
                S_ERR:  begin err  <= 1'b1; state <= S_IDLE; end
                default: state <= S_IDLE;
            endcase
        end
    end

endmodule
