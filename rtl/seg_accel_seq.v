// Layer Sequencer FSM (ARCHITECTURE.md §6.1).
// IDLE -start-> RD_DIR -> RD_DESC -> RUN_LAYER -layer_done-> NEXT -> RD_DESC ... -> DONE
// STOP_AT is 1-based: N stops after the N-th layer of the program; 0 runs all.
`timescale 1ns / 1ps

module seg_accel_seq (
    (* X_INTERFACE_INFO = "xilinx.com:signal:clock:1.0 clk CLK" *)
    (* X_INTERFACE_PARAMETER = "ASSOCIATED_RESET rst" *)
    input  wire         clk,
    (* X_INTERFACE_INFO = "xilinx.com:signal:reset:1.0 rst RST" *)
    (* X_INTERFACE_PARAMETER = "POLARITY ACTIVE_HIGH" *)
    input  wire         rst,

    // from seg_accel_regs (32-bit to match its registers; only the low bits are used)
    input  wire         start,
    input  wire [31:0]  prog_sel,   // [3:0] used
    input  wire [31:0]  stop_at,    // [15:0] used

    // descriptor ROM (2-cycle latency)
    output reg          rom_en,
    output reg  [7:0]   rom_addr,
    input  wire [255:0] rom_dout,

    // to / from the Tile / Loop Generator
    output reg  [255:0] desc,
    output reg          lg_start,
    input  wire         lg_done,
    input  wire         lg_err,
    input  wire [7:0]   lg_err_code,
    input  wire [7:0]   lg_err_src,

    output reg          busy,
    output reg          done,
    output reg          error,      // one-cycle pulse with done_pulse when the run failed
    output reg          stopped,
    output reg          done_pulse,
    output wire [31:0]  cur_layer,  // [15:0] used, upper bits 0
    output reg  [31:0]  cycles,
    output reg  [31:0]  err_info
);

    localparam [2:0] S_IDLE = 3'd0, S_RD_DIR = 3'd1, S_RD_DESC = 3'd2,
                     S_RUN = 3'd3, S_NEXT = 3'd4, S_DONE = 3'd5;

    localparam [7:0] ERR_EMPTY_DESC = 8'h01;
    localparam [7:0] SRC_DESC       = 8'h01;

    localparam integer FLAG_LAST = 8;   // desc[8] = flags[0]

    reg [2:0]  state;
    reg [1:0]  wait_cnt;
    reg        lg_started;
    reg [7:0]  prog_base;
    reg [15:0] layer_q;
    reg        err_q;       // sticky error of the current run

    wire [3:0]  prog_sel_i = prog_sel[3:0];
    wire [15:0] stop_at_i  = stop_at[15:0];
    assign cur_layer = {16'd0, layer_q};

    wire [7:0] desc_type = rom_dout[7:0];

    always @(posedge clk) begin
        if (rst) begin
            state <= S_IDLE;
            rom_en <= 1'b0; rom_addr <= 8'd0;
            desc <= 256'd0; lg_start <= 1'b0; lg_started <= 1'b0;
            busy <= 1'b0; done <= 1'b0; error <= 1'b0; err_q <= 1'b0; stopped <= 1'b0; done_pulse <= 1'b0;
            layer_q <= 16'd0; cycles <= 32'd0; err_info <= 32'd0;
            wait_cnt <= 2'd0; prog_base <= 8'd0;
        end else begin
            lg_start   <= 1'b0;
            done_pulse <= 1'b0;
            error      <= 1'b0;
            if (busy) cycles <= cycles + 32'd1;

            case (state)
                S_IDLE: if (start) begin
                    busy <= 1'b1; done <= 1'b0; err_q <= 1'b0; stopped <= 1'b0;
                    cycles <= 32'd0; layer_q <= 16'd0; err_info <= 32'd0;
                    rom_en <= 1'b1; rom_addr <= {4'd0, prog_sel_i};
                    wait_cnt <= 2'd0;
                    state <= S_RD_DIR;
                end

                S_RD_DIR: begin
                    wait_cnt <= wait_cnt + 2'd1;
                    if (wait_cnt == 2'd2) begin
                        prog_base <= rom_dout[7:0];
                        rom_addr  <= rom_dout[7:0];
                        wait_cnt  <= 2'd0;
                        state     <= S_RD_DESC;
                    end
                end

                S_RD_DESC: begin
                    wait_cnt <= wait_cnt + 2'd1;
                    if (wait_cnt == 2'd2) begin
                        wait_cnt <= 2'd0;
                        if (desc_type == 8'd0) begin
                            err_q    <= 1'b1;
                            err_info <= {SRC_DESC, layer_q, ERR_EMPTY_DESC};
                            state    <= S_DONE;
                        end else begin
                            desc       <= rom_dout;
                            lg_start   <= 1'b1;
                            lg_started <= 1'b1;
                            state      <= S_RUN;
                        end
                    end
                end

                S_RUN: begin
                    lg_started <= 1'b0;
                    if (!lg_started && lg_err) begin
                        err_q    <= 1'b1;
                        err_info <= {lg_err_src, layer_q, lg_err_code};
                        state    <= S_DONE;
                    end else if (!lg_started && lg_done) begin
                        state <= S_NEXT;
                    end
                end

                S_NEXT: begin
                    if (desc[FLAG_LAST]) begin
                        state <= S_DONE;
                    end else if (stop_at_i != 16'd0 && layer_q + 16'd1 == stop_at_i) begin
                        stopped <= 1'b1;
                        state   <= S_DONE;
                    end else begin
                        layer_q  <= layer_q + 16'd1;
                        rom_addr <= prog_base + layer_q[7:0] + 8'd1;
                        state     <= S_RD_DESC;
                    end
                end

                S_DONE: begin
                    busy <= 1'b0; done <= 1'b1; done_pulse <= 1'b1;
                    error <= err_q;
                    rom_en <= 1'b0;
                    state <= S_IDLE;
                end

                default: state <= S_IDLE;
            endcase
        end
    end

endmodule
