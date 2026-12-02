// Layer Sequencer (ARCHITECTURE.md §6.1), phase 3: dispatches layers to lanes.
//
// A lane is one loop_gen driving one engine; descriptor [151:148] `engine`
// picks the lane (0 or 1). Layers are dispatched in program order:
//
//   IDLE -start-> RD_DIR -> RD_DESC -> DISPATCH (wait until the lane is free, start it) -> NEXT
//   NEXT: LAST or STOP_AT reached     -> BARRIER (all lanes idle) -> DONE
//         flags[5] CONCURRENT          -> RD_DESC of the next layer at once
//         otherwise                    -> BARRIER -> RD_DESC of the next layer
//
// Without CONCURRENT every layer waits for the previous ones (the phase 2
// behaviour). With it, layers on different lanes run at the same time and
// synchronise only through page states (Page Table): e.g. a KEEP_ON_CHIP
// producer on lane 0 and an IN_FROM_PAGE consumer on lane 1 pipeline tile by
// tile. A layer that reads DDR written by an earlier layer needs a barrier
// (no CONCURRENT on the layer before it).
//
// Errors: an empty descriptor (type 0, code 0x01) or an engine id without a
// lane (code 0x06, source 0x01), or lg_err from a lane -> ABORT: lg_abort stops
// both lanes and makes dm_cmd drain the DataMover; DONE once dm_busy is low,
// with ERR_INFO = {source, layer, code} of the failing layer. done_pulse and the
// error pulse come together (see §6.1 on the STATUS.error bug).
//
// Directory: 32 entries (PROG_SEL [4:0]). STOP_AT is 1-based: N stops after
// the N-th layer (and every layer still running) has finished; 0 runs all.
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
    input  wire [31:0]  prog_sel,   // [4:0] used
    input  wire [31:0]  stop_at,    // [15:0] used

    // descriptor RAM (2-cycle latency)
    output reg          rom_en,
    output reg  [7:0]   rom_addr,
    input  wire [255:0] rom_dout,

    // to both lanes: the descriptor (latched by a lane when it starts) and abort
    output reg  [255:0] desc,
    output reg          lg_abort,
    // lane 0 (loop_gen)
    output reg          lg_start,
    input  wire         lg_done,
    input  wire         lg_err,
    input  wire [7:0]   lg_err_code,
    input  wire [7:0]   lg_err_src,
    // lane 1 (loop_gen_1)
    output reg          lg1_start,
    input  wire         lg1_done,
    input  wire         lg1_err,
    input  wire [7:0]   lg1_err_code,
    input  wire [7:0]   lg1_err_src,
    // dm_cmd is busy (a command or a drain)
    input  wire         dm_busy,

    output reg          busy,
    output reg          done,
    output reg          error,      // one-cycle pulse with done_pulse when the run failed
    output reg          stopped,
    output reg          done_pulse,
    output wire [31:0]  cur_layer,  // [15:0] used, upper bits 0
    output reg  [31:0]  cycles,
    output reg  [31:0]  err_info
);

    localparam [2:0] S_IDLE = 3'd0, S_RD_DIR = 3'd1, S_RD_DESC = 3'd2, S_DISPATCH = 3'd3,
                     S_NEXT = 3'd4, S_BARRIER = 3'd5, S_ABORT = 3'd6, S_DONE = 3'd7;

    localparam [7:0] SRC_DESC       = 8'h01;
    localparam [7:0] ERR_EMPTY_DESC = 8'h01, ERR_NO_ENGINE = 8'h06;
    localparam integer NLANES = 2;

    localparam integer FLAG_LAST = 8;    // desc[8]  = flags[0]
    localparam integer FLAG_CONC = 13;   // desc[13] = flags[5]

    reg [2:0]  state;
    reg [1:0]  wait_cnt;
    reg [7:0]  prog_base;
    reg [15:0] layer_q;
    reg        err_q;        // sticky error of the current run
    reg        fin;          // BARRIER ends the run (else: next layer)
    reg [1:0]  lane_busy;
    reg [15:0] lane_layer0, lane_layer1;

    wire [4:0]  prog_sel_i = prog_sel[4:0];
    wire [15:0] stop_at_i  = stop_at[15:0];
    assign cur_layer = {16'd0, layer_q};

    wire [7:0] rom_type   = rom_dout[7:0];
    wire [3:0] rom_engine = rom_dout[151:148];
    wire       lane       = desc[148];

    // a lane failed (only while it runs; loop_gen reports a bad descriptor the cycle after start)
    wire       lane_fail  = (lg_err && lane_busy[0]) || (lg1_err && lane_busy[1]);
    wire [31:0] lane_info = (lg_err && lane_busy[0]) ? {lg_err_src,  lane_layer0, lg_err_code}
                                                     : {lg1_err_src, lane_layer1, lg1_err_code};

    always @(posedge clk) begin
        if (rst) begin
            state <= S_IDLE;
            rom_en <= 1'b0; rom_addr <= 8'd0;
            desc <= 256'd0; lg_abort <= 1'b0; lg_start <= 1'b0; lg1_start <= 1'b0;
            busy <= 1'b0; done <= 1'b0; error <= 1'b0; err_q <= 1'b0; stopped <= 1'b0; done_pulse <= 1'b0;
            layer_q <= 16'd0; cycles <= 32'd0; err_info <= 32'd0;
            wait_cnt <= 2'd0; prog_base <= 8'd0; fin <= 1'b0;
            lane_busy <= 2'b00; lane_layer0 <= 16'd0; lane_layer1 <= 16'd0;
        end else begin
            lg_start   <= 1'b0;
            lg1_start  <= 1'b0;
            done_pulse <= 1'b0;
            error      <= 1'b0;
            if (busy) cycles <= cycles + 32'd1;

            if (lg_done)  lane_busy[0] <= 1'b0;
            if (lg1_done) lane_busy[1] <= 1'b0;

            case (state)
                S_IDLE: if (start) begin
                    busy <= 1'b1; done <= 1'b0; err_q <= 1'b0; stopped <= 1'b0;
                    cycles <= 32'd0; layer_q <= 16'd0; err_info <= 32'd0;
                    lane_busy <= 2'b00;
                    rom_en <= 1'b1; rom_addr <= {3'd0, prog_sel_i};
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
                        if (rom_type == 8'd0) begin
                            err_q    <= 1'b1;
                            err_info <= {SRC_DESC, layer_q, ERR_EMPTY_DESC};
                            state    <= S_ABORT;
                        end else if (rom_engine >= NLANES) begin
                            err_q    <= 1'b1;
                            err_info <= {SRC_DESC, layer_q, ERR_NO_ENGINE};
                            state    <= S_ABORT;
                        end else begin
                            desc  <= rom_dout;
                            state <= S_DISPATCH;
                        end
                    end
                end

                // start the layer on its lane once that lane is free
                S_DISPATCH: if (!lane_busy[lane]) begin
                    if (lane) begin lg1_start <= 1'b1; lane_busy[1] <= 1'b1; lane_layer1 <= layer_q; end
                    else      begin lg_start  <= 1'b1; lane_busy[0] <= 1'b1; lane_layer0 <= layer_q; end
                    state <= S_NEXT;
                end

                S_NEXT: begin
                    if (desc[FLAG_LAST]) begin
                        fin <= 1'b1; state <= S_BARRIER;
                    end else if (stop_at_i != 16'd0 && layer_q + 16'd1 == stop_at_i) begin
                        stopped <= 1'b1; fin <= 1'b1; state <= S_BARRIER;
                    end else if (desc[FLAG_CONC]) begin
                        layer_q  <= layer_q + 16'd1;
                        rom_addr <= prog_base + layer_q[7:0] + 8'd1;
                        state    <= S_RD_DESC;
                    end else begin
                        fin <= 1'b0; state <= S_BARRIER;
                    end
                end

                // wait for every lane to finish
                S_BARRIER: if (lane_busy == 2'b00 && !lg_start && !lg1_start) begin
                    if (fin) state <= S_DONE;
                    else begin
                        layer_q  <= layer_q + 16'd1;
                        rom_addr <= prog_base + layer_q[7:0] + 8'd1;
                        state    <= S_RD_DESC;
                    end
                end

                // stop both lanes, let dm_cmd drain the DataMover
                S_ABORT: begin
                    lg_abort  <= 1'b1;
                    lane_busy <= 2'b00;
                    wait_cnt  <= (wait_cnt == 2'd3) ? wait_cnt : wait_cnt + 2'd1;
                    if (wait_cnt >= 2'd2 && !dm_busy) begin
                        wait_cnt <= 2'd0;
                        state    <= S_DONE;
                    end
                end

                S_DONE: begin
                    busy <= 1'b0; done <= 1'b1; done_pulse <= 1'b1;
                    error <= err_q;
                    rom_en <= 1'b0; lg_abort <= 1'b0;
                    state <= S_IDLE;
                end

                default: state <= S_IDLE;
            endcase

            // a lane failed: record the first error, abort the run
            if (lane_fail && state != S_ABORT && state != S_DONE && state != S_IDLE) begin
                err_q    <= 1'b1;
                err_info <= lane_info;
                wait_cnt <= 2'd0;
                state    <= S_ABORT;
            end
        end
    end

endmodule
