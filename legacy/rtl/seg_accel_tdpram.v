// One on-chip buffer bank (ARCHITECTURE.md §5.2): xpm_memory_tdpram, 128-bit
// words, common clock, 2-cycle read latency. Port A = Data Mover side
// (Router A), port B = engine side (Router B). Both ports are BRAM slaves;
// the bank runs on port A's clock (both routers forward the same aclk).
//   activation: AW 14, "block" (256 KB)  weight: AW 16, "ultra" (1 MB)
//   output:     AW 13, "block" (128 KB)
`timescale 1ns / 1ps

module seg_accel_tdpram #(
    parameter integer AW   = 14,
    parameter         PRIM = "block"
) (
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 port_a CLK" *)
    (* X_INTERFACE_MODE = "slave" *)
    (* X_INTERFACE_PARAMETER = "MASTER_TYPE OTHER, READ_LATENCY 2" *)
    input  wire          a_clk,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 port_a RST" *)
    input  wire          a_rst,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 port_a EN" *)
    input  wire          a_en,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 port_a WE" *)
    input  wire          a_we,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 port_a ADDR" *)
    input  wire [15:0]   a_addr,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 port_a DIN" *)
    input  wire [127:0]  a_din,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 port_a DOUT" *)
    output wire [127:0]  a_dout,

    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 port_b CLK" *)
    (* X_INTERFACE_MODE = "slave" *)
    (* X_INTERFACE_PARAMETER = "MASTER_TYPE OTHER, READ_LATENCY 2" *)
    input  wire          b_clk,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 port_b RST" *)
    input  wire          b_rst,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 port_b EN" *)
    input  wire          b_en,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 port_b WE" *)
    input  wire          b_we,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 port_b ADDR" *)
    input  wire [15:0]   b_addr,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 port_b DIN" *)
    input  wire [127:0]  b_din,
    (* X_INTERFACE_INFO = "xilinx.com:interface:bram:1.0 port_b DOUT" *)
    output wire [127:0]  b_dout
);

    xpm_memory_tdpram #(
        .ADDR_WIDTH_A        (AW),
        .ADDR_WIDTH_B        (AW),
        .MEMORY_SIZE         (128 * (1 << AW)),
        .MEMORY_PRIMITIVE    (PRIM),
        .CLOCKING_MODE       ("common_clock"),
        .MEMORY_INIT_FILE    ("none"),
        .USE_MEM_INIT        (0),
        .WRITE_DATA_WIDTH_A  (128),
        .READ_DATA_WIDTH_A   (128),
        .BYTE_WRITE_WIDTH_A  (128),
        .READ_LATENCY_A      (2),
        .WRITE_MODE_A        ("no_change"),
        .WRITE_DATA_WIDTH_B  (128),
        .READ_DATA_WIDTH_B   (128),
        .BYTE_WRITE_WIDTH_B  (128),
        .READ_LATENCY_B      (2),
        .WRITE_MODE_B        ("no_change"),
        .ECC_MODE            ("no_ecc"),
        .MEMORY_OPTIMIZATION ("true"),
        .WAKEUP_TIME         ("disable_sleep")
    ) u_ram (
        .clka(a_clk), .rsta(a_rst), .ena(a_en), .regcea(1'b1), .wea(a_we), .addra(a_addr[AW-1:0]), .dina(a_din), .douta(a_dout),
        .clkb(a_clk), .rstb(b_rst), .enb(b_en), .regceb(1'b1), .web(b_we), .addrb(b_addr[AW-1:0]), .dinb(b_din), .doutb(b_dout),
        .injectsbiterra(1'b0), .injectdbiterra(1'b0), .injectsbiterrb(1'b0), .injectdbiterrb(1'b0),
        .sleep(1'b0), .sbiterra(), .dbiterra(), .sbiterrb(), .dbiterrb()
    );

endmodule
