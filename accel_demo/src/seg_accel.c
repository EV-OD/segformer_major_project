/*
 * seg_accel.c: minimal bare-metal driver for the SegFormer accelerator shell.
 * Register map: docs/ARCHITECTURE.md section 4.
 */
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
#define R_PROG_SEL      0x28
#define R_STOP_AT       0x2C
#define R_CYCLES        0x34
#define R_ID            0x38
#define R_ERR_INFO      0x3C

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
