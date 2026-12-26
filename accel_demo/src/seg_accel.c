/*
 * seg_accel.c: minimal bare-metal driver for the SegFormer accelerator shell.
 * Register map: docs/ARCHITECTURE.md section 4.
 */
#include <string.h>
#include "seg_accel.h"
#include "xil_io.h"
#include "xil_exception.h"
#include "xscugic.h"
#include "xparameters.h"

#define R_CTRL          0x00
#define R_STATUS        0x04
#define R_IRQ_EN        0x08
#define R_IRQ_STATUS    0x0C
#define R_FRAME_LO      0x10
#define R_FRAME_HI      0x14
#define R_OUT_LO        0x18
#define R_OUT_HI        0x1C
#define R_WEIGHT_LO     0x20
#define R_WEIGHT_HI     0x24
#define R_PROG_SEL      0x28
#define R_STOP_AT       0x2C
#define R_CYCLES        0x34
#define R_ID            0x38
#define R_ERR_INFO      0x3C
#define R_VERSION       0x40
#define R_WDT_LIMIT     0x44
#define R_PROG_ADDR     0x48
#define R_PROG_CTRL     0x4C
#define R_PROG_DATA0    0x50
#define R_PERF_ENG0     0x70
#define R_PERF_ENG1     0x74
#define R_PERF_BOTH     0x78
#define R_PERF_DM       0x7C

#define ID_VALUE        0x5E6F0001U
#define TIMEOUT_LOOPS   50000000U

static XScuGic gic;
static volatile u32 done_flag;

static inline u32  rd(u32 off)        { return Xil_In32(SEG_REGS_BASE + off); }
static inline void wr(u32 off, u32 v) { Xil_Out32(SEG_REGS_BASE + off, v); }

static void seg_isr(void *ref)
{
    (void)ref;
    wr(R_IRQ_STATUS, 1);        /* W1C, drops the level interrupt */
    done_flag = 1;
}

int seg_init(void)
{
    XScuGic_Config *cfg;

    if (rd(R_ID) != ID_VALUE)
        return -1;
    seg_reset();

#ifdef SDT
    cfg = XScuGic_LookupConfig(XPAR_XSCUGIC_0_BASEADDR);
#else
    cfg = XScuGic_LookupConfig(XPAR_SCUGIC_SINGLE_DEVICE_ID);
#endif
    if (!cfg || XScuGic_CfgInitialize(&gic, cfg, cfg->CpuBaseAddress) != XST_SUCCESS)
        return -2;
    XScuGic_SetPriorityTriggerType(&gic, SEG_IRQ_ID, 0xA0, 0x1);   /* level-high */
    if (XScuGic_Connect(&gic, SEG_IRQ_ID, (Xil_ExceptionHandler)seg_isr, NULL) != XST_SUCCESS)
        return -3;
    XScuGic_Enable(&gic, SEG_IRQ_ID);
    Xil_ExceptionInit();
    Xil_ExceptionRegisterHandler(XIL_EXCEPTION_ID_INT,
                                 (Xil_ExceptionHandler)XScuGic_InterruptHandler, &gic);
    Xil_ExceptionEnable();
    wr(R_IRQ_EN, 1);
    return 0;
}

void seg_reset(void)
{
    wr(R_CTRL, 0x2);
    wr(R_IRQ_STATUS, 1);
}

void seg_start(u32 prog, UINTPTR src, UINTPTR dst)
{
    wr(R_FRAME_LO, (u32)src);
    wr(R_FRAME_HI, (u32)((u64)src >> 32));
    wr(R_OUT_LO, (u32)dst);
    wr(R_OUT_HI, (u32)((u64)dst >> 32));
    wr(R_PROG_SEL, prog);
    wr(R_STOP_AT, 0);
    done_flag = 0;
    wr(R_CTRL, 0x1);
}

int seg_done(void)
{
    return done_flag != 0;
}

seg_result_t seg_wait(void)
{
    seg_result_t r;
    u32 t;

    for (t = 0; t < TIMEOUT_LOOPS && !done_flag; t++)
        ;
    r.status   = done_flag ? rd(R_STATUS) : 0xFFFFFFFFU;
    r.cycles   = rd(R_CYCLES);
    r.err_info = rd(R_ERR_INFO);
    return r;
}

seg_result_t seg_run(u32 prog, UINTPTR src, UINTPTR dst)
{
    seg_start(prog, src, dst);
    return seg_wait();
}

u32 seg_version(void)
{
    return rd(R_VERSION);
}

seg_perf_t seg_perf(void)
{
    seg_perf_t p;
    p.eng0 = rd(R_PERF_ENG0);
    p.eng1 = rd(R_PERF_ENG1);
    p.both = rd(R_PERF_BOTH);
    p.dm   = rd(R_PERF_DM);
    return p;
}

void seg_set_weight_base(UINTPTR base)
{
    wr(R_WEIGHT_LO, (u32)base);
    wr(R_WEIGHT_HI, (u32)((u64)base >> 32));
}

void seg_set_watchdog(u32 cycles)
{
    wr(R_WDT_LIMIT, cycles);
}

u32 seg_pack_weights(u8 *dst, const s8 *w, const s32 *bias, const s16 *m, u32 c_in, u32 c_out)
{
    u32 n0, k0, j, i;
    u8 *p = dst;
    for (n0 = 0; n0 < c_out; n0 += 32) {
        memcpy(p, &bias[n0], 128); p += 128;      /* 256-bit words 0-3: bias, little-endian */
        memcpy(p, &m[n0], 64);     p += 64;       /* words 4-5: M */
        for (k0 = 0; k0 < c_in; k0 += 32)
            for (j = 0; j < 32; j++)
                for (i = 0; i < 32; i++)
                    *p++ = (u8)w[(n0 + j) * c_in + k0 + i];
    }
    return (u32)(p - dst);
}

/* one 256-bit descriptor RAM word, w[0] = bits 31:0 */
static void ram_write(u32 addr, const u32 w[8])
{
    u32 i;
    wr(R_PROG_ADDR, addr);
    for (i = 0; i < 8; i++)
        wr(R_PROG_DATA0 + 4 * i, w[i]);
    wr(R_PROG_CTRL, 1);
}

int seg_load_program(u32 prog, u32 first_word, const seg_layer_t *layers, u32 n)
{
    u32 w[8], i;

    if (prog >= SEG_PROG_SLOTS || n == 0 || first_word < SEG_RAM_FIRST || first_word + n - 1 > SEG_RAM_LAST)
        return -1;
    for (i = 0; i < n; i++) {
        const seg_layer_t *l = &layers[i];
        u8 flags = l->flags | (i == n - 1 ? SEG_F_LAST : 0);
        w[0] = l->op | ((u32)flags << 8) | ((u32)l->H << 16);
        w[1] = l->W | ((u32)l->C_in << 16);
        w[2] = (l->C_out ? l->C_out : l->C_in) | ((u32)l->in2_4k << 16);
        w[3] = l->tile_h | ((u32)l->tile_w << 16);
        w[4] = l->tile_c | ((u32)(l->in_page & 0xF) << 16) | ((u32)(l->engine & 0xF) << 20) |
               ((u32)(l->out_page & 0xF) << 24) | ((u32)(l->in2_page & 0xF) << 28);
        w[5] = l->in_off;
        w[6] = l->arg;
        w[7] = l->out_off;
        ram_write(first_word + i, w);
    }
    memset(w, 0, sizeof(w));        /* directory last: the program is complete before it is visible */
    w[0] = first_word;
    ram_write(prog, w);
    return 0;
}
