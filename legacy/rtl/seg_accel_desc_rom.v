// Layer Descriptor ROM: xpm_memory_sprom, 256-bit words, 2-cycle read latency.
// Words 0..15 are the program directory: word p [15:0] = first descriptor
// index of program PROG_SEL = p. Descriptors follow (layout: ARCHITECTURE.md §6.3).
// Contents come from scripts/gen_desc_rom.py; swap after implementation with updatemem.
`timescale 1ns / 1ps

module seg_accel_desc_rom #(
    parameter integer DEPTH_LOG2 = 8,
    parameter         INIT_FILE  = "desc_rom.mem"
) (
    (* X_INTERFACE_INFO = "xilinx.com:signal:clock:1.0 clk CLK" *)
    input  wire                  clk,
    input  wire                  en,
    input  wire [DEPTH_LOG2-1:0] addr,
    output wire [255:0]          dout
);

    xpm_memory_sprom #(
        .ADDR_WIDTH_A        (DEPTH_LOG2),
        .MEMORY_SIZE         (256 * (1 << DEPTH_LOG2)),
        .MEMORY_PRIMITIVE    ("block"),
        .MEMORY_INIT_FILE    (INIT_FILE),
        .MEMORY_INIT_PARAM   (""),
        .USE_MEM_INIT        (1),
        .READ_DATA_WIDTH_A   (256),
        .READ_LATENCY_A      (2),
        .READ_RESET_VALUE_A  ("0"),
        .ECC_MODE            ("no_ecc"),
        .MEMORY_OPTIMIZATION ("true"),
        .WAKEUP_TIME         ("disable_sleep")
    ) u_rom (
        .clka           (clk),
        .rsta           (1'b0),
        .ena            (en),
        .regcea         (1'b1),
        .addra          (addr),
        .douta          (dout),
        .injectsbiterra (1'b0),
        .injectdbiterra (1'b0),
        .sleep          (1'b0),
        .sbiterra       (),
        .dbiterra       ()
    );

endmodule
