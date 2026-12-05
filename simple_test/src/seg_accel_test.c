/*
 * seg_accel_test.c: bare-metal board test for the SegFormer accelerator shell
 * (block design design_1, docs/ARCHITECTURE.md). Runs on psu_cortexa53_0.
 *
 *   1  ID register
 *   2  register read/write, read-only registers ignore writes
 *   3  CPU debug path into the act / wgt / out buffers
 *   4  PROG_SEL 0 (TEST_COPY), polling STATUS
 *   5  PROG_SEL 0 with interrupt (GIC ID 121, level-high)
 *   6  PROG_SEL 1..5 checked against a CPU reference
 *   7  error path: empty program 0xF, then soft reset
 *   8  throughput from CYCLES
 *   9  phase 1: fused on-chip chain, DDR chain, 64 KB multi-tile layers
 *      from one start (PROG_SEL 6..9), one-start vs 16-run speed
 *  10  phase 2 registers: VERSION, WDT_LIMIT (watchdog error, recovery)
 *  11  phase 2 ops: residual ADD (PROG_SEL 10), ARGMAX (PROG_SEL 11)
 *  12  descriptor RAM: a new program written by the CPU at run time
 *  13  phase 3: two engines (PROG_SEL 12, 13) vs one (9), performance counters,
 *      lane errors, soft reset in the middle of a transfer (DataMover drain)
 *  14-22  more_tests.inc: layer shapes, REQUANT corners, ADD pages, mixed and
 *      deadlocking pipelines, STOP_AT, DDR addresses, stress, tile sweep, errors
 *  23  mm_tests.inc: phase 4 MATMUL on engine 1 (6 shapes up to SegFormer stage-4
 *      FC1, FC1 -> GELU pipelined on two engines, wrong engine)
 *  24  layer_test.inc: real SegFormer-B0 layers (stage 1 FC1 -> DWCONV, ROM program
 *      14) vs PyTorch; needs data/fc1/blob.bin loaded at 0x16000000 (run_board.tcl)
 *  25  dw_tests.inc: phase 4.3 DWCONV 3 x 3 on engine 1 (5 shapes, DWCONV -> GELU)
 *  26  p52_tests.inc: phase 5.2 LAYERNORM and LUT on engine 0 (random shapes, real
 *      SegFormer-B0 ln1 / GELU / ln2 -> FC1); needs data/p52/blob.bin at 0x18000000
 *  27  p53_tests.inc: phase 5.3 ATTN on engine 1 (random heads, extreme rows, real
 *      stage-4 and stage-1 attention); needs data/p53/blob.bin at 0x1A000000
 *  28  p54_tests.inc: phase 5.4 CONV gather and UPSAMPLE (real patch embeddings,
 *      SR convs, decoder maps); needs data/p54/blob.bin at 0x1C000000
 *  29  frame_test.inc: phase 5.5 a whole SegFormer-B0 frame (512 x 512) from one
 *      start: CPU input step, 141 layers, every layer output checked (CRC32),
 *      per-layer cycles; needs data/frame/blob.bin at 0x50000000
 *  30  real_test.inc: phase 5.6 real Cityscapes images (16 tiles of 512 x 512), class
 *      maps vs the INT8 model and saved for read-back; needs data/real/blob.bin at 0x60000000
 *  31  power_test.inc: K26 SOM power (INA260 on I2C1, 5 V supply) idle, during the CPU input
 *      step and during accelerator frames; needs group 30's program
 *
 * With data/demo/mailbox.bin loaded at 0x64000000 the app runs the selfie demo
 * server (demo_server.inc, gui/selfie_app.py) instead of the tests.
 *
 * Output on the PS UART (115200 8N1). The last line is "RESULT: PASS" or
 * "RESULT: FAIL (n)".
 */
#include <string.h>
#include "platform.h"
#include "xil_printf.h"
#include "xil_io.h"
#include "xil_cache.h"
#include "xil_exception.h"
#include "xscugic.h"
#include "xparameters.h"
#include "xiltimer.h"
#include "gelu_ref.h"

/* seg_accel_regs_0: not in xparameters.h (template driver is not SDT-aware) */
#define REGS                0xA0000000U
#define SEG_IRQ_ID          121U        /* pl_ps_irq0[0] = SPI 89, + 32 */

#define R_CTRL              0x00
#define R_STATUS            0x04
#define R_IRQ_EN            0x08
#define R_IRQ_STATUS        0x0C
#define R_FRAME_LO          0x10
#define R_FRAME_HI          0x14
#define R_OUT_LO            0x18
#define R_OUT_HI            0x1C
#define R_WEIGHT_LO         0x20
#define R_WEIGHT_HI         0x24
#define R_PROG_SEL          0x28
#define R_STOP_AT           0x2C
#define R_CUR_LAYER         0x30
#define R_CYCLES            0x34
#define R_ID                0x38
#define R_ERR_INFO          0x3C
#define R_VERSION           0x40
#define R_WDT_LIMIT         0x44
#define R_PROG_ADDR         0x48
#define R_PROG_CTRL         0x4C
#define R_PROG_DATA0        0x50
#define R_PERF_ENG0         0x70
#define R_PERF_ENG1         0x74
#define R_PERF_BOTH         0x78
#define R_PERF_DM           0x7C

/* PL clock (pl_clk0) in kHz: set by scripts/set_clock.tcl; group 23 measures it */
#define CLK_KHZ             142857U
#define US(cyc)             ((u32)(((u64)(cyc) * 1000U) / CLK_KHZ))
#define MBPS(bytes, cyc)    ((cyc) ? (u32)(((u64)(bytes) * CLK_KHZ) / ((u64)(cyc) * 1000U)) : 0)
#define GMAC10(macs, cyc)   ((u32)(((u64)(macs) * CLK_KHZ) / ((u64)(cyc) * 100000U)))   /* GMAC/s x 10 */

#define CTRL_START          0x1U
#define CTRL_SOFT_RESET     0x2U
#define ST_BUSY             0x1U
#define ST_DONE             0x2U
#define ST_ERROR            0x4U
#define ID_VALUE            0x5E6F0001U
#define VERSION_VALUE       0x00030000U

/* page_mem windows (16 URAM pages of 32 KB) */
#define ACT_BUF             XPAR_ACT_BRAM_CTRL_BASEADDR     /* 0xA1000000, 256 KB, pages 0-7   */
#define WGT_BUF             XPAR_WGT_BRAM_CTRL_BASEADDR     /* 0xA1200000, 128 KB, pages 12-15 */
#define OUT_BUF             XPAR_OUT_BRAM_CTRL_BASEADDR     /* 0xA1400000, 128 KB, pages 8-11  */

/* DDR buffers, well away from the program (linked at 0x0) */
#define FRAME               0x10000000UL
#define OUTA                0x20000000UL
#define FRAME_W             512
#define FRAME_BYTES         (FRAME_W * 512)
#define OUT_BYTES           0x30000     /* PROG 10 writes up to OUT + 192 KB */
#define TIMEOUT             20000000

static XScuGic gic;
static volatile u32 irq_count;
static int failures;

static u32  rd(u32 off)          { return Xil_In32(REGS + off); }
static void wr(u32 off, u32 v)   { Xil_Out32(REGS + off, v); }

static void check(int ok, const char *what)
{
    xil_printf("  %s  %s\r\n", ok ? "ok  " : "FAIL", what);
    if (!ok) failures++;
}

/* same pattern as sim/tb_step6.v: covers all 256 byte values */
static u8 frame_byte(u32 a) { return (u8)((a * 7 + (a >> 9) * 3) & 0xFF); }

static s8 sat8(s32 v) { return v > 127 ? 127 : v < -128 ? -128 : (s8)v; }

/* ------------------------------------------------------------------ */
static void seg_isr(void *ref)
{
    (void)ref;
    irq_count++;
    wr(R_IRQ_STATUS, 1);        /* W1C: drops the level interrupt */
}

static int setup_gic(void)
{
    XScuGic_Config *cfg;
#ifdef SDT
    cfg = XScuGic_LookupConfig(XPAR_XSCUGIC_0_BASEADDR);
#else
    cfg = XScuGic_LookupConfig(XPAR_SCUGIC_SINGLE_DEVICE_ID);
#endif
    if (!cfg || XScuGic_CfgInitialize(&gic, cfg, cfg->CpuBaseAddress) != XST_SUCCESS)
        return XST_FAILURE;
    XScuGic_SetPriorityTriggerType(&gic, SEG_IRQ_ID, 0xA0, 0x1);   /* level-high */
    if (XScuGic_Connect(&gic, SEG_IRQ_ID, (Xil_ExceptionHandler)seg_isr, NULL) != XST_SUCCESS)
        return XST_FAILURE;
    XScuGic_Enable(&gic, SEG_IRQ_ID);
    Xil_ExceptionInit();
    Xil_ExceptionRegisterHandler(XIL_EXCEPTION_ID_INT,
                                 (Xil_ExceptionHandler)XScuGic_InterruptHandler, &gic);
    Xil_ExceptionEnable();
    return XST_SUCCESS;
}

/* ------------------------------------------------------------------ */
/* Run one program. Returns STATUS (0xFFFFFFFF on timeout). */
static u32 run_prog(u32 prog, int use_irq)
{
    int t;

    /* poison the output area so stale data cannot pass */
    memset((void *)OUTA, 0xA5, OUT_BYTES);
    Xil_DCacheFlushRange(OUTA, OUT_BYTES);

    wr(R_FRAME_LO, (u32)FRAME); wr(R_FRAME_HI, 0);
    wr(R_OUT_LO, (u32)OUTA);    wr(R_OUT_HI, 0);
    wr(R_WEIGHT_LO, 0);         wr(R_WEIGHT_HI, 0);
    wr(R_PROG_SEL, prog);
    wr(R_STOP_AT, 0);
    wr(R_IRQ_STATUS, 1);
    wr(R_IRQ_EN, use_irq ? 1 : 0);
    irq_count = 0;

    wr(R_CTRL, CTRL_START);

    for (t = 0; t < TIMEOUT; t++) {
        if (use_irq ? (irq_count != 0) : ((rd(R_STATUS) & (ST_DONE | ST_BUSY)) == ST_DONE))
            break;
    }
    Xil_DCacheInvalidateRange(OUTA, OUT_BYTES);
    if (t == TIMEOUT) {
        xil_printf("  timeout: STATUS=0x%08x CUR_LAYER=%d ERR_INFO=0x%08x\r\n",
                   rd(R_STATUS), rd(R_CUR_LAYER), rd(R_ERR_INFO));
        return 0xFFFFFFFFU;
    }
    return rd(R_STATUS);
}

/* compare rows x len output bytes with f(input) */
typedef u8 (*op_fn)(u8 x);
static u8 op_copy(u8 x)    { return x; }
static u8 op_relu(u8 x)    { return (x & 0x80) ? 0 : x; }
static u8 op_gelu(u8 x)    { return gelu_ref[x]; }
static u8 op_requant(u8 x) { /* M=3, S=2, zp=-5 (PROG_SEL 5) */
    s32 v = (s32)(s8)x * 3 + 2;
    return (u8)sat8((v >> 2) - 5);  /* arithmetic shift on aarch64 gcc */
}

static u8 op_requant2(u8 x) { /* M=2, S=1, zp=3 (PROG_SEL 6, third layer) */
    s32 v = (s32)(s8)x * 2 + 1;
    return (u8)sat8((v >> 1) + 3);
}

/* out[out_off + i] == f3(f2(f1(in[i]))) for contiguous layouts (unused stages = op_copy) */
static int compare_chain(u32 nbytes, u32 out_off, op_fn f1, op_fn f2, op_fn f3)
{
    const u8 *out = (const u8 *)(OUTA + out_off);
    int bad = 0;
    u32 i;
    for (i = 0; i < nbytes; i++) {
        u8 exp = f3(f2(f1(frame_byte(i))));
        if (out[i] != exp) {
            if (bad < 4)
                xil_printf("    [%d] got 0x%02x exp 0x%02x\r\n", i, out[i], exp);
            bad++;
        }
    }
    return bad;
}

static int compare(u32 rows, u32 row_len, u32 in_stride, op_fn f)
{
    const u8 *out = (const u8 *)OUTA;
    int bad = 0;
    u32 r, c;
    for (r = 0; r < rows; r++)
        for (c = 0; c < row_len; c++) {
            u8 exp = f(frame_byte(r * in_stride + c));
            u8 got = out[r * row_len + c];
            if (exp != got) {
                if (bad < 4)
                    xil_printf("    [%d,%d] got 0x%02x exp 0x%02x\r\n", r, c, got, exp);
                bad++;
            }
        }
    return bad;
}

static u8 op_requant3(u8 x) { /* M=5, S=3, zp=7 (run-time program, [12]) */
    s32 v = (s32)(s8)x * 5 + 4;
    return (u8)sat8((v >> 3) + 7);
}

/* PROG 10: y = sat8(x + GELU(REQUANT(x))) at OUT + 0x20000 */
static int compare_residual(void)
{
    const u8 *out = (const u8 *)(OUTA + 0x20000);
    int bad = 0;
    u32 i;
    for (i = 0; i < 65536; i++) {
        u8 x = frame_byte(i);
        u8 exp = (u8)sat8((s32)(s8)op_gelu(op_requant(x)) + (s8)x);
        if (out[i] != exp) {
            if (bad < 4)
                xil_printf("    [%d] got 0x%02x exp 0x%02x\r\n", i, out[i], exp);
            bad++;
        }
    }
    return bad;
}

/* PROG 11: class map, out[px] = index of the largest of 32 signed channels (first wins) */
static int compare_argmax(u32 pixels, u32 C)
{
    const u8 *out = (const u8 *)OUTA;
    int bad = 0;
    u32 px, c, bi;
    for (px = 0; px < pixels; px++) {
        s8 best = (s8)frame_byte(px * C);
        bi = 0;
        for (c = 1; c < C; c++)
            if ((s8)frame_byte(px * C + c) > best) { best = (s8)frame_byte(px * C + c); bi = c; }
        if (out[px] != bi) {
            if (bad < 4)
                xil_printf("    pixel %d: got %d exp %d\r\n", px, out[px], bi);
            bad++;
        }
    }
    return bad;
}

/* one 256-bit descriptor RAM word through PROG_ADDR / PROG_DATA0..7 / PROG_CTRL */
static void ram_write(u32 addr, const u32 w[8])
{
    u32 i;
    wr(R_PROG_ADDR, addr);
    for (i = 0; i < 8; i++)
        wr(R_PROG_DATA0 + 4 * i, w[i]);
    wr(R_PROG_CTRL, 1);
}

/* element-wise layer on 16 x 256 x 1 (4 KB), layout of scripts/gen_desc_rom.py */
static void ew_layer(u32 w[8], u8 op, u8 flags, u8 in_page, u8 out_page, u32 arg)
{
    w[0] = op | ((u32)flags << 8) | (16U << 16);    /* type, flags, H */
    w[1] = 256 | (1U << 16);                        /* W, C_in */
    w[2] = 1;                                       /* C_out, in2 offset */
    w[3] = 16 | (256U << 16);                       /* tile_h, tile_w */
    w[4] = 1 | ((u32)in_page << 16) | ((u32)out_page << 24);
    w[5] = 0;                                       /* in_off */
    w[6] = arg;
    w[7] = 0;                                       /* out_off */
}

/* start a program without waiting (output area not touched) */
static void start_prog(u32 prog)
{
    wr(R_FRAME_LO, (u32)FRAME); wr(R_FRAME_HI, 0);
    wr(R_OUT_LO, (u32)OUTA);    wr(R_OUT_HI, 0);
    wr(R_PROG_SEL, prog);
    wr(R_STOP_AT, 0);
    wr(R_IRQ_EN, 0);
    wr(R_CTRL, CTRL_START);
}

/* run a program and print the performance counters */
static u32 run_perf(u32 prog, const char *name)
{
    u32 st = run_prog(prog, 0);
    u32 cyc = rd(R_CYCLES);
    xil_printf("  %s: %d cycles (%d us) | engine 0 %d, engine 1 %d, both %d, DataMover %d\r\n", name,
               cyc, US(cyc), rd(R_PERF_ENG0), rd(R_PERF_ENG1), rd(R_PERF_BOTH), rd(R_PERF_DM));
    return st;
}

static void report_rate(const char *name, u32 bytes)
{
    u32 cyc = rd(R_CYCLES);
    /* MB/s = bytes / (cycles / f_clk) / 1e6 */
    xil_printf("  %s: %d cycles (%d us), %d MB/s of DDR traffic\r\n",
               name, cyc, US(cyc), MBPS(bytes, cyc));
}

#include "more_tests.inc"
#include "mm_tests.inc"
#include "dw_tests.inc"
#include "layer_test.inc"
#include "p52_tests.inc"
#include "p53_tests.inc"
#include "p54_tests.inc"
#include "frame_test.inc"
#include "real_test.inc"
#include "power_test.inc"
#include "demo_server.inc"

/* ------------------------------------------------------------------ */
int main(void)
{
    u32 i, v, st;
    int ok;

    init_platform();
    Xil_DCacheInvalidateRange(SV_MBOX, 64);
    if (*(volatile u32 *)SV_MBOX == SV_MAGIC)         /* loaded by the selfie demo: serve, no tests */
        demo_server();
    xil_printf("\r\n=== SegFormer accelerator board test ===\r\n");

    /* input frame: 512 x 512 bytes */
    for (i = 0; i < FRAME_BYTES; i++)
        ((u8 *)FRAME)[i] = frame_byte(i);
    Xil_DCacheFlushRange(FRAME, FRAME_BYTES);

    /* 1 */
    xil_printf("[1] ID register\r\n");
    v = rd(R_ID);
    xil_printf("  ID = 0x%08x\r\n", v);
    check(v == ID_VALUE, "ID == 0x5E6F0001");
    if (v != ID_VALUE) {
        xil_printf("Accelerator not reachable at 0x%08x, stopping.\r\nRESULT: FAIL (%d)\r\n", REGS, failures);
        cleanup_platform();
        return 1;
    }

    /* 2 */
    xil_printf("[2] registers\r\n");
    wr(R_CTRL, CTRL_SOFT_RESET);
    wr(R_FRAME_LO, 0x12345670); wr(R_FRAME_HI, 0x00000008);
    wr(R_OUT_LO, 0x89ABCDE0);   wr(R_WEIGHT_HI, 0x0000000F);
    wr(R_PROG_SEL, 0x5);        wr(R_STOP_AT, 0x3);
    check(rd(R_FRAME_LO) == 0x12345670 && rd(R_FRAME_HI) == 0x8, "FRAME_ADDR read back");
    check(rd(R_OUT_LO) == 0x89ABCDE0 && rd(R_WEIGHT_HI) == 0xF, "OUT_ADDR / WEIGHT_BASE read back");
    check(rd(R_PROG_SEL) == 0x5 && rd(R_STOP_AT) == 0x3, "PROG_SEL / STOP_AT read back");
    wr(R_ID, 0xDEADBEEF);
    check(rd(R_ID) == ID_VALUE, "ID ignores writes");
    check(rd(R_CTRL) == 0, "CTRL reads 0");
    check((rd(R_STATUS) & (ST_BUSY | ST_ERROR)) == 0, "STATUS idle after soft reset");

    /* 3 */
    xil_printf("[3] buffers through the CPU debug path\r\n");
    {
        const u32 base[3] = { ACT_BUF, WGT_BUF, OUT_BUF };
        const u32 size[3] = { 0x40000, 0x20000, 0x20000 };
        const char *name[3] = { "act window (256 KB)", "wgt window (128 KB)", "out window (128 KB)" };
        int b;
        for (b = 0; b < 3; b++) {
            for (i = 0; i < 64; i++) {
                Xil_Out32(base[b] + 4 * i, 0xC0DE0000 ^ (b << 12) ^ i);
                Xil_Out32(base[b] + size[b] - 256 + 4 * i, 0x5A5A0000 ^ (b << 12) ^ i);
            }
            ok = 1;
            for (i = 0; i < 64; i++)
                if (Xil_In32(base[b] + 4 * i) != (0xC0DE0000 ^ (b << 12) ^ i) ||
                    Xil_In32(base[b] + size[b] - 256 + 4 * i) != (0x5A5A0000 ^ (b << 12) ^ i))
                    ok = 0;
            check(ok, name[b]);
        }
        /* every page is its own URAM bank: one word in each, then read all back */
        for (i = 0; i < 16; i++) {
            u32 a = (i < 8) ? ACT_BUF + i * 0x8000 : (i < 12) ? OUT_BUF + (i - 8) * 0x8000 : WGT_BUF + (i - 12) * 0x8000;
            Xil_Out32(a + 0x4000, 0x9A6E0000 | i);
        }
        ok = 1;
        for (i = 0; i < 16; i++) {
            u32 a = (i < 8) ? ACT_BUF + i * 0x8000 : (i < 12) ? OUT_BUF + (i - 8) * 0x8000 : WGT_BUF + (i - 12) * 0x8000;
            if (Xil_In32(a + 0x4000) != (0x9A6E0000 | i)) ok = 0;
        }
        check(ok, "16 pages, one word each");
    }

    /* 4 */
    xil_printf("[4] PROG_SEL 0 (TEST_COPY, 4 KB), polling\r\n");
    st = run_prog(0, 0);
    check(st == ST_DONE, "STATUS == done, no error");
    check(compare(16, 256, 256, op_copy) == 0, "output == input");
    report_rate("prog 0", 2 * 4096);

    /* 5 */
    xil_printf("[5] PROG_SEL 0 with interrupt %d\r\n", SEG_IRQ_ID);
    if (setup_gic() != XST_SUCCESS) {
        check(0, "GIC setup");
    } else {
        st = run_prog(0, 1);
        check(st != 0xFFFFFFFFU, "interrupt received");
        for (i = 0; i < 100000; i++) ;          /* let a stuck level interrupt re-fire */
        check(irq_count == 1, "exactly one interrupt (W1C cleared it)");
        check(rd(R_IRQ_STATUS) == 0, "IRQ_STATUS cleared");
        check(compare(16, 256, 256, op_copy) == 0, "output == input");
        wr(R_IRQ_EN, 0);
    }

    /* 6 */
    xil_printf("[6] programs 1..5\r\n");
    st = run_prog(1, 0);
    check(st == ST_DONE && compare(32, 256, 256, op_copy) == 0, "PROG 1: two layers, pages 0/1 -> 8/9");
    report_rate("prog 1", 2 * 8192);
    st = run_prog(2, 0);
    check(st == ST_DONE && compare(128, FRAME_W, FRAME_W, op_copy) == 0, "PROG 2: 128x512 in 16 tiles of 64x64");
    report_rate("prog 2", 2 * 65536);   /* 128 x 512 in and out */
    st = run_prog(3, 0);
    check(st == ST_DONE && compare(16, 256, 256, op_relu) == 0, "PROG 3: RELU");
    st = run_prog(4, 0);
    check(st == ST_DONE && compare(16, 256, 256, op_gelu) == 0, "PROG 4: GELU (Q4.4)");
    st = run_prog(5, 0);
    check(st == ST_DONE && compare(16, 256, 256, op_requant) == 0, "PROG 5: REQUANT M=3 S=2 zp=-5");

    /* 7 */
    xil_printf("[7] error path\r\n");
    st = run_prog(0xF, 0);
    v = rd(R_ERR_INFO);
    xil_printf("  STATUS=0x%08x ERR_INFO=0x%08x\r\n", st, v);
    check(st == (ST_DONE | ST_ERROR), "empty program -> STATUS done + error");
    check(v == 0x01000001, "ERR_INFO = descriptor / layer 0 / empty");
    wr(R_CTRL, CTRL_SOFT_RESET);
    check((rd(R_STATUS) & (ST_DONE | ST_ERROR | ST_BUSY)) == 0, "soft reset clears STATUS");
    st = run_prog(0, 0);
    check(st == ST_DONE && compare(16, 256, 256, op_copy) == 0, "runs again after soft reset");

    /* 8 is printed by report_rate() above */
    xil_printf("[8] throughput: see the prog 0/1/2 lines above\r\n");

    /* 9 */
    xil_printf("[9] phase 1: chaining and multi-tile layers, one start each\r\n");
    {
        u32 cyc4, cyc8;
        st = run_prog(4, 0);
        cyc4 = rd(R_CYCLES);
        st = run_prog(6, 0);
        check(st == ST_DONE && compare_chain(4096, 0, op_requant, op_gelu, op_requant2) == 0,
              "PROG 6: REQUANT -> GELU -> REQUANT fused on-chip");
        report_rate("prog 6", 2 * 4096);
        st = run_prog(7, 0);
        check(st == ST_DONE && compare_chain(4096, 0x1000, op_relu, op_gelu, op_copy) == 0,
              "PROG 7: RELU -> GELU chained through DDR");
        st = run_prog(8, 0);
        cyc8 = rd(R_CYCLES);
        check(st == ST_DONE && compare_chain(65536, 0, op_gelu, op_copy, op_copy) == 0,
              "PROG 8: GELU on 64 KB, 16 tiles, one start");
        report_rate("prog 8", 2 * 65536);
        st = run_prog(9, 0);
        check(st == ST_DONE && compare_chain(65536, 0x10000, op_requant, op_gelu, op_copy) == 0,
              "PROG 9: 64 KB REQUANT -> GELU, one start");
        report_rate("prog 9", 4 * 65536);
        xil_printf("  one start for 64 KB: %d cycles; 16 x 4 KB runs: %d cycles (%d%%)\r\n",
                   cyc8, 16 * cyc4, (100 * cyc8) / (16 * cyc4));
    }

    /* 10 */
    xil_printf("[10] phase 2 registers\r\n");
    v = rd(R_VERSION);
    xil_printf("  VERSION = 0x%08x\r\n", v);
    check(v == VERSION_VALUE, "VERSION == 0x00030000");
    wr(R_WDT_LIMIT, 2000);
    check(rd(R_WDT_LIMIT) == 2000, "WDT_LIMIT read back");
    st = run_prog(8, 0);                            /* one 13k-cycle layer > 2000 */
    v = rd(R_ERR_INFO);
    xil_printf("  WDT_LIMIT 2000 on PROG 8: STATUS=0x%08x ERR_INFO=0x%08x\r\n", st, v);
    check(st == (ST_DONE | ST_ERROR) && v == 0x04000004, "watchdog error: loop_gen / layer 0 / timeout");
    wr(R_WDT_LIMIT, 0);
    wr(R_CTRL, CTRL_SOFT_RESET);                    /* no wait: the error waited for the DataMover (phase 3) */
    st = run_prog(8, 0);
    check(st == ST_DONE && compare_chain(65536, 0, op_gelu, op_copy, op_copy) == 0,
          "PROG 8 runs again after soft reset, WDT_LIMIT 0");

    /* 11 */
    xil_printf("[11] phase 2 ops\r\n");
    st = run_prog(10, 0);
    check(st == ST_DONE && compare_residual() == 0, "PROG 10: x + GELU(REQUANT(x)) on 64 KB, one start");
    report_rate("prog 10", 6 * 65536);              /* 3 layers, ADD reads two inputs */
    st = run_prog(11, 0);
    check(st == ST_DONE && compare_argmax(1024, 32) == 0, "PROG 11: ARGMAX 32 classes, 32 x 32 map");
    report_rate("prog 11", 32768 + 1024);

    /* 12 */
    xil_printf("[12] descriptor RAM: program written at run time into slot 0x10\r\n");
    {
        u32 w[8];
        /* REQUANT(5,3,7) -> RELU -> GELU, fused on-chip like PROG 6 */
        ew_layer(w, 0x12, 0x04, 0, 8, (7U << 24) | (3U << 16) | 5);   ram_write(0x40, w);
        ew_layer(w, 0x10, 0x0C, 8, 1, 0);                              ram_write(0x41, w);
        ew_layer(w, 0x11, 0x09, 1, 9, 0);                              ram_write(0x42, w);
        memset(w, 0, sizeof(w));
        w[0] = 0x40;
        ram_write(0x10, w);                                            /* directory entry */
        st = run_prog(0x10, 0);
        check(st == ST_DONE && compare_chain(4096, 0, op_requant3, op_relu, op_gelu) == 0,
              "new program REQUANT(5,3,7) -> RELU -> GELU runs");
        report_rate("prog 0x10", 2 * 4096);
        st = run_prog(0, 0);
        check(st == ST_DONE && compare(16, 256, 256, op_copy) == 0, "ROM programs still intact (PROG 0)");
    }

    /* 13 */
    xil_printf("[13] phase 3: two engines from one start\r\n");
    {
        u32 c9, c12, c13, both13, w[8];
        st = run_perf(9, "PROG 9  REQUANT -> GELU, one engine, through DDR");
        c9 = rd(R_CYCLES);
        check(st == ST_DONE && compare_chain(65536, 0x10000, op_requant, op_gelu, op_copy) == 0 &&
              rd(R_PERF_ENG1) == 0, "PROG 9 on engine 0 only");
        st = run_perf(12, "PROG 12 engine 0 -> engine 1, pipelined per tile");
        c12 = rd(R_CYCLES);
        check(st == ST_DONE && compare_chain(65536, 0, op_requant, op_gelu, op_copy) == 0,
              "PROG 12: same result as PROG 9");
        check(rd(R_PERF_ENG0) != 0 && rd(R_PERF_ENG1) != 0, "PROG 12 used both engines");
        check(c12 < c9, "PROG 12 faster than PROG 9");
        st = run_perf(13, "PROG 13 two 32 KB halves, one per engine");
        c13 = rd(R_CYCLES);
        both13 = rd(R_PERF_BOTH);
        check(st == ST_DONE && compare_chain(65536, 0, op_requant, op_gelu, op_copy) == 0,
              "PROG 13: same result as PROG 9");
        check(both13 > 1000, "PROG 13: engines busy at the same time (PERF_BOTH)");
        xil_printf("  PROG 12 takes %d%%, PROG 13 %d%% of PROG 9's time\r\n", 100 * c12 / c9, 100 * c13 / c9);

        /* engine id 2: no such lane */
        ew_layer(w, 0xF0, 0x01, 0, 8, 0); w[4] |= 2U << 20;          ram_write(0x45, w);
        memset(w, 0, sizeof(w)); w[0] = 0x45;                          ram_write(0x12, w);
        st = run_prog(0x12, 0);
        v = rd(R_ERR_INFO);
        xil_printf("  engine id 2: STATUS=0x%08x ERR_INFO=0x%08x\r\n", st, v);
        check(st == (ST_DONE | ST_ERROR) && v == 0x01000006, "engine id 2 -> descriptor / no engine");

        /* lane 1 fails (op 0x77) while lane 0 runs a 64 KB GELU: both stop, layer 1 reported */
        w[0] = 0x11 | (0x20U << 8) | (16U << 16); w[1] = 16 | (256U << 16); w[2] = 256;
        w[3] = 1 | (16U << 16); w[4] = 256 | (0U << 16) | (8U << 24); w[5] = w[6] = w[7] = 0;
        ram_write(0x43, w);
        ew_layer(w, 0x77, 0x01, 2, 10, 0); w[4] |= 1U << 20;          ram_write(0x44, w);
        memset(w, 0, sizeof(w)); w[0] = 0x43;                          ram_write(0x11, w);
        st = run_prog(0x11, 0);
        v = rd(R_ERR_INFO);
        xil_printf("  lane 1 error: STATUS=0x%08x ERR_INFO=0x%08x\r\n", st, v);
        check(st == (ST_DONE | ST_ERROR) && v == 0x03000103, "lane 1 engine error aborts the run, layer 1");
        check((rd(R_STATUS) & ST_BUSY) == 0 && rd(R_PERF_DM) != 0, "idle after the abort");
        st = run_prog(8, 0);
        check(st == ST_DONE && compare_chain(65536, 0, op_gelu, op_copy, op_copy) == 0,
              "PROG 8 bit-exact after the abort, no soft reset");

        /* soft reset while the DataMover moves data, start again at once */
        memset((void *)OUTA, 0xA5, OUT_BYTES);
        Xil_DCacheFlushRange(OUTA, OUT_BYTES);
        start_prog(9);                                  /* writes REQUANT(x) to OUT + 0 first */
        for (i = 0; i < 2000; i++) ;
        v = rd(R_STATUS);
        wr(R_CTRL, CTRL_SOFT_RESET);
        start_prog(8);                                  /* GELU(x) to OUT + 0 */
        for (i = 0; i < TIMEOUT && (rd(R_STATUS) & (ST_DONE | ST_BUSY)) != ST_DONE; i++) ;
        Xil_DCacheInvalidateRange(OUTA, OUT_BYTES);
        xil_printf("  STATUS before the soft reset 0x%08x (busy = 1 expected)\r\n", v);
        check((v & ST_BUSY) && rd(R_STATUS) == ST_DONE &&
              compare_chain(65536, 0, op_gelu, op_copy, op_copy) == 0,
              "soft reset mid-transfer, restart at once: PROG 8 bit-exact (drain)");
    }

    more_tests();
    mm_tests();
    dw_tests();
    layer_test();
    p52_tests();
    p53_tests();
    p54_tests();
    frame_test();
    real_test();
    power_test();

    if (failures) xil_printf("\r\nRESULT: FAIL (%d)\r\n", failures);
    else          xil_printf("\r\nRESULT: PASS\r\n");

    cleanup_platform();
    return failures ? 1 : 0;
}
