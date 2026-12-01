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

#define SEG_TILE_BYTES      4096U   /* bytes one element-wise program processes */

/* STATUS bits */
#define SEG_ST_BUSY         0x1U
#define SEG_ST_DONE         0x2U
#define SEG_ST_ERROR        0x4U

typedef struct {
    u32 status;         /* STATUS after the run (SEG_ST_*), 0xFFFFFFFF on timeout */
    u32 cycles;         /* accelerator clock cycles (100 MHz) while busy */
    u32 err_info;       /* [7:0] code, [23:8] layer, [31:24] source */
} seg_result_t;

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

#endif
