/*
 * seg_accel.h: minimal bare-metal driver for the SegFormer accelerator shell
 * (block design design_1, see docs/ARCHITECTURE.md).
 *
 * The accelerator runs programs stored in its descriptor ROM. The CPU only
 * chooses the program and the DDR base addresses; every descriptor offset is
 * added to FRAME_ADDR (input) and OUT_ADDR (output).
 */
#ifndef SEG_ACCEL_H
#define SEG_ACCEL_H

#include "xil_types.h"

/* seg_accel_regs_0 (not in xparameters.h: template driver is not SDT-aware) */
#define SEG_REGS_BASE       0xA0000000U
#define SEG_IRQ_ID          121U            /* pl_ps_irq0[0] = SPI 89 + 32 */

/* PL clock pl_clk0 in kHz (scripts/set_clock.tcl); CYCLES -> microseconds */
#define SEG_CLK_KHZ         142857U
#define SEG_US(cycles)      ((u32)(((u64)(cycles) * 1000U) / SEG_CLK_KHZ))

/* programs in desc_rom (scripts/gen_desc_rom.py) */
#define SEG_PROG_COPY       0U      /* 4 KB, y = x                       */
#define SEG_PROG_COPY_2L    1U      /* 8 KB, two layers                  */
#define SEG_PROG_TILE64     2U      /* 128x512 copy in 16 tiles of 64x64 */
#define SEG_PROG_RELU       3U      /* 4 KB, y = max(x, 0)               */
#define SEG_PROG_GELU       4U      /* 4 KB, GELU, Q4.4 in and out       */
#define SEG_PROG_REQUANT    5U      /* 4 KB, sat8(((3x + 2) >> 2) - 5)   */
#define SEG_PROG_FUSED3     6U      /* 4 KB, REQUANT -> GELU -> REQUANT fused on-chip */
#define SEG_PROG_RELU_GELU  7U      /* 4 KB, RELU -> GELU via DDR, result at dst + 0x1000 */
#define SEG_PROG_GELU64K    8U      /* 64 KB GELU in 16 tiles, one start */
#define SEG_PROG_RQ_GELU64K 9U      /* 64 KB REQUANT -> GELU, result at dst + 0x10000 */
#define SEG_PROG_RESIDUAL   10U     /* 64 KB y = x + GELU(REQUANT(x)), result at dst + 0x20000 */
#define SEG_PROG_ARGMAX     11U     /* 32 x 32 x 32 class scores -> 1 KB class map at dst */
#define SEG_PROG_PIPE2      12U     /* 64 KB REQUANT (engine 0) -> GELU (engine 1), pipelined per tile, result at dst */
#define SEG_PROG_PAR2       13U     /* same result, two 32 KB halves on the two engines at the same time */
#define SEG_PROG_SLOTS      32U     /* directory entries (PROG_SEL 0..31) */
#define SEG_PROG_USER_FIRST 16U     /* 16..31: free for seg_load_program() */

/* descriptor RAM words free for seg_load_program() (ROM programs end before 0x40,
 * word 0xFF must stay zero: unused directory entries point at it) */
#define SEG_RAM_FIRST       0x40U
#define SEG_RAM_LAST        0xFEU

#define SEG_TILE_BYTES      4096U   /* bytes one element-wise program processes */

/* STATUS bits */
#define SEG_ST_BUSY         0x1U
#define SEG_ST_DONE         0x2U
#define SEG_ST_ERROR        0x4U

/* engine ops (descriptor type) and flags, see scripts/gen_desc_rom.py */
#define SEG_OP_RELU         0x10U
#define SEG_OP_GELU         0x11U
#define SEG_OP_REQUANT      0x12U   /* arg: [15:0] M, [20:16] S, [31:24] zp */
#define SEG_OP_ADD          0x13U   /* arg: [7:0] Ma, [15:8] Mb, [20:16] S, [31:24] zp */
#define SEG_OP_ARGMAX       0x14U   /* arg: C / 16 */
#define SEG_OP_COPY         0xF0U
#define SEG_OP_MATMUL       0x20U   /* engine 1 only; see seg_pack_weights() */

#define SEG_F_LAST          0x01U   /* set by seg_load_program() on the last layer */
#define SEG_F_IN2_BASE_OUT  0x02U
#define SEG_F_KEEP_ON_CHIP  0x04U
#define SEG_F_IN_FROM_PAGE  0x08U
#define SEG_F_IN_BASE_OUT   0x10U
#define SEG_F_CONCURRENT    0x20U   /* start the next layer without waiting for this one */

#define SEG_REQUANT_ARG(m, s, zp) (((u32)(u8)(zp) << 24) | ((u32)(s) << 16) | (u16)(m))
/* MATMUL: requant shift and zero point go in seg_layer_t.in2_4k */
#define SEG_MM_QUANT(s, zp)  ((u16)(((u32)(s) << 8) | (u8)(zp)))
#define SEG_ADD_ARG(ma, mb, s, zp) (((u32)(u8)(zp) << 24) | ((u32)(s) << 16) | \
                                    ((u32)(u8)(mb) << 8) | (u8)(ma))

/* one layer descriptor (256 bits); pages 0-15 (32 KB each), engine 0 or 1 */
typedef struct {
    u8  op, flags, engine;
    u16 H, W, C_in, C_out;      /* C_out 0 = C_in */
    u16 in2_4k;                 /* ADD: second input offset / 4 KB; MATMUL: SEG_MM_QUANT(S, zp) */
    u16 tile_h, tile_w, tile_c; /* MATMUL: tile_w = W, tile_c = output channels per weight chunk */
    u8  in_page, out_page;      /* 0-15 */
    u8  in2_page;               /* ADD's second input page (+1 for multi-tile); 0 = 12;
                                   MATMUL: weight page (+1 when there are several chunks) */
    u32 in_off, arg, out_off;
} seg_layer_t;

typedef struct {
    u32 status;         /* STATUS after the run (SEG_ST_*), 0xFFFFFFFF on timeout */
    u32 cycles;         /* accelerator clock cycles (100 MHz) while busy */
    u32 err_info;       /* [7:0] code, [23:8] layer, [31:24] source */
} seg_result_t;

/* performance counters of the last run (cycles while busy) */
typedef struct {
    u32 eng0, eng1;     /* engine 0 / engine 1 busy */
    u32 both;           /* both engines busy in the same cycle */
    u32 dm;             /* DataMover command generator busy */
} seg_perf_t;

/* Check the ID register and set up interrupt 121. Returns 0 on success. */
int  seg_init(void);

/* Start a program on src -> dst (both DDR, 16-byte aligned) and return at once.
 * Completion is signalled by seg_done() (interrupt-driven). */
void seg_start(u32 prog, UINTPTR src, UINTPTR dst);

/* Non-zero once the started program has finished (set by the ISR). */
int  seg_done(void);

/* Wait for the started program (with timeout) and collect its result. */
seg_result_t seg_wait(void);

/* Blocking helper: start + wait. */
seg_result_t seg_run(u32 prog, UINTPTR src, UINTPTR dst);

/* Soft reset of the accelerator control unit. */
void seg_reset(void);

/* Register-map version (0x00030000 = phase 3). */
u32  seg_version(void);

/* Performance counters of the last run. */
seg_perf_t seg_perf(void);

/* WEIGHT_BASE: MATMUL weights are read from base + descriptor w_off. */
void seg_set_weight_base(UINTPTR base);

/* Per-layer watchdog in cycles; 0 = hardware default (16.7 M cycles). */
void seg_set_watchdog(u32 cycles);

/* MATMUL weights in the engine's blocked layout (scripts/mm_ref.py), at dst:
 * w[C_out][C_in] INT8 row-major, bias[C_out] INT32, m[C_out] INT16 (per-channel
 * requant multiplier). C_in multiple of 16, C_out multiple of 16.
 * Returns the bytes written: C_out * (C_in + 6). */
u32  seg_pack_weights(u8 *dst, const s8 *w, const s32 *bias, const s16 *m, u32 c_in, u32 c_out);

/* Write a program into the descriptor RAM: layers[0..n-1] at words
 * first_word.., directory entry prog -> first_word. The last layer gets
 * SEG_F_LAST. Programs stay until the bitstream is reloaded.
 * Returns 0, or -1 for a bad slot / word range. */
int  seg_load_program(u32 prog, u32 first_word, const seg_layer_t *layers, u32 n);

#endif
