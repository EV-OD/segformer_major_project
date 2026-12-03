/*
 * accel_demo.c: the CPU gives the accelerator real work and collects the data.
 *
 *  A. GELU on a 64 KB activation tensor (16 x 16 x 256, INT8 Q4.4, like the
 *     output of a Mix-FFN FC1). One accelerator program handles 4 KB, so the
 *     CPU walks the tensor tile by tile, moving FRAME_ADDR / OUT_ADDR. Runs are
 *     interrupt-driven: while the accelerator works on tile k, the CPU computes
 *     statistics (sum / min / max) of tile k+1. Every output byte is checked.
 *  B. Two ops chained in DDR with no CPU copy: RELU(X) -> T, then GELU(T) -> Z,
 *     by pointing FRAME_ADDR of the second run at the output of the first.
 *  C. The same GELU done by the CPU (table lookup), for an honest comparison.
 *  D. Phase 1: the same 64 KB GELU from ONE start (the accelerator walks the
 *     16 tiles itself, overlapping LOAD / COMPUTE / STORE), and a fused
 *     REQUANT -> GELU -> REQUANT chain that never leaves the chip.
 *  E. Phase 2: a residual block y = x + GELU(REQUANT(x)) on the 64 KB tensor
 *     from one start (ADD reads two tensors), and a program the CPU writes
 *     into the descriptor RAM at run time (seg_load_program).
 *  F. Phase 3: two engines from one start. REQUANT -> GELU on 64 KB three ways:
 *     one engine through DDR (program 9), engine 0 -> engine 1 pipelined tile by
 *     tile through on-chip pages (program 12), and two halves on the two engines
 *     at the same time (program 13); plus a two-engine program written at run time.
 *     The performance counters show how long each engine was busy and the overlap.
 *  G. Phase 4: the front half of a SegFormer stage-1 Mix-FFN on a 64 x 64 token
 *     map: FC1 (32 -> 128 channels, INT8 matmul on engine 1, per-channel requant)
 *     pipelined into GELU on engine 0, from one start; the same on the CPU.
 *
 * UART: 115200 8N1 on /dev/ttyUSB1.
 */
#include <string.h>
#include "platform.h"
#include "xil_printf.h"
#include "xil_cache.h"
#include "xiltimer.h"
#include "seg_accel.h"
#include "gelu_ref.h"

#define C_CH        256                     /* channels */
#define H_W         16                      /* 16 x 16 tokens */
#define TENSOR      (H_W * H_W * C_CH)      /* 64 KB */
#define N_TILES     (TENSOR / SEG_TILE_BYTES)

#define X_ADDR      0x10000000UL            /* input activations */
#define Y_ADDR      0x20000000UL            /* GELU(X)  (part A) */
#define T_ADDR      0x21000000UL            /* RELU(X)  (part B) */
#define Z_ADDR      0x22000000UL            /* GELU(T)  (part B) */
#define CPU_ADDR    0x23000000UL            /* GELU(X) by the CPU (part C) */
#define D_ADDR      0x24000000UL            /* part D outputs */
#define E_ADDR      0x25000000UL            /* part E outputs (up to + 192 KB) */
#define F_ADDR      0x26000000UL            /* part F outputs (up to + 128 KB) */
#define G_X         0x27000000UL            /* part G: 4096 tokens x 32 channels */
#define G_W         0x27100000UL            /*         packed FC1 weights        */
#define G_Y         0x27200000UL            /*         accelerator output, 512 KB */
#define G_REF       0x27300000UL            /*         CPU output, 512 KB         */

static u32 time_us(XTime t0, XTime t1)
{
    return (u32)(((t1 - t0) * 1000000ULL) / COUNTS_PER_SECOND);
}

/* print an int8 Q4.4 value as a decimal, e.g. -1.25 */
static void print_q44(s8 v)
{
    s32 a = v < 0 ? -v : v;
    xil_printf("%s%d.%02d", v < 0 ? "-" : " ", a >> 4, ((a & 15) * 100) / 16);
}

/* activation-like data: roughly normal around 0, std ~1.2 in real units */
static void make_input(s8 *x, u32 n)
{
    u32 seed = 12345, i, k;
    for (i = 0; i < n; i++) {
        s32 acc = 0;
        for (k = 0; k < 4; k++) {               /* sum of 4 uniforms ~ normal */
            seed = seed * 1664525U + 1013904223U;
            acc += (s32)((seed >> 24) & 0xFF) - 128;
        }
        acc /= 6;                                /* scale to about +-2..3 */
        x[i] = (s8)(acc > 127 ? 127 : acc < -128 ? -128 : acc);
    }
}

typedef struct { s32 sum; s8 min, max; } stats_t;

static void tile_stats(const s8 *p, u32 n, stats_t *s)
{
    u32 i;
    for (i = 0; i < n; i++) {
        s->sum += p[i];
        if (p[i] < s->min) s->min = p[i];
        if (p[i] > s->max) s->max = p[i];
    }
}

static int check(const s8 *in, const s8 *out, u32 n, int relu_first)
{
    u32 i; int bad = 0;
    for (i = 0; i < n; i++) {
        u8 x = (u8)in[i];
        if (relu_first && (x & 0x80)) x = 0;
        if ((u8)out[i] != gelu_ref[x]) bad++;
    }
    return bad;
}

static s8 sat8(s32 v) { return v > 127 ? 127 : v < -128 ? -128 : (s8)v; }

/* y = sat8(((x * m + round) >> s) + zp), as the engine's REQUANT */
static s8 requant(s8 x, s32 m, u32 s, s32 zp)
{
    s32 v = (s32)x * m + (s ? 1 << (s - 1) : 0);
    return sat8((v >> s) + zp);
}

int main(void)
{
    s8 *X = (s8 *)X_ADDR, *Y = (s8 *)Y_ADDR, *Z = (s8 *)Z_ADDR, *C = (s8 *)CPU_ADDR;
    stats_t st = { 0, 127, -128 };
    seg_result_t r;
    XTime t0, t1;
    u32 k, i, acc_cycles = 0, us_acc, us_cpu;
    int bad, failures = 0;

    init_platform();
    xil_printf("\r\n=== SegFormer accelerator demo: CPU offloads real work ===\r\n");

    if (seg_init() != 0) {
        xil_printf("accelerator not found at 0x%08x (bitstream loaded?)\r\n", SEG_REGS_BASE);
        return 1;
    }

    make_input(X, TENSOR);
    memset(Y, 0, TENSOR); memset(Z, 0, TENSOR);
    Xil_DCacheFlushRange(X_ADDR, TENSOR);
    Xil_DCacheFlushRange(Y_ADDR, TENSOR);
    Xil_DCacheFlushRange(Z_ADDR, TENSOR);

    /* ---------------- A: tiled GELU, CPU works in parallel ---------------- */
    xil_printf("\r\n[A] GELU on %d KB (%d x %d x %d) in %d tiles, interrupt-driven\r\n",
               TENSOR / 1024, H_W, H_W, C_CH, N_TILES);
    XTime_GetTime(&t0);
    tile_stats(X, SEG_TILE_BYTES, &st);                  /* stats of tile 0 */
    for (k = 0; k < N_TILES; k++) {
        seg_start(SEG_PROG_GELU, X_ADDR + k * SEG_TILE_BYTES, Y_ADDR + k * SEG_TILE_BYTES);
        if (k + 1 < N_TILES)                             /* CPU: useful work meanwhile */
            tile_stats(X + (k + 1) * SEG_TILE_BYTES, SEG_TILE_BYTES, &st);
        r = seg_wait();
        if (r.status != SEG_ST_DONE) {
            xil_printf("  tile %d failed: STATUS=0x%08x ERR_INFO=0x%08x\r\n", k, r.status, r.err_info);
            failures++;
            seg_reset();
            break;
        }
        acc_cycles += r.cycles;
    }
    XTime_GetTime(&t1);
    us_acc = time_us(t0, t1);
    Xil_DCacheInvalidateRange(Y_ADDR, TENSOR);

    bad = check(X, Y, TENSOR, 0);
    if (bad) failures++;
    xil_printf("  check: %d / %d bytes wrong\r\n", bad, TENSOR);
    xil_printf("  accelerator busy: %d cycles = %d us (%d MHz)\r\n", acc_cycles, SEG_US(acc_cycles), SEG_CLK_KHZ / 1000);
    xil_printf("  wall time incl. CPU driver + stats: %d us\r\n", us_acc);
    xil_printf("  input stats (computed by the CPU meanwhile): mean ");
    print_q44((s8)(st.sum / TENSOR));
    xil_printf("  min "); print_q44(st.min);
    xil_printf("  max "); print_q44(st.max);
    xil_printf("\r\n  sample  x -> GELU(x):\r\n");
    for (i = 0; i < 6; i++) {
        xil_printf("    "); print_q44(X[i * 97]);
        xil_printf("  ->  "); print_q44(Y[i * 97]);
        xil_printf("\r\n");
    }

    /* ---------------- B: RELU then GELU, chained in DDR ---------------- */
    xil_printf("\r\n[B] chain RELU -> GELU on the first 4 KB tile, no CPU copy\r\n");
    r = seg_run(SEG_PROG_RELU, X_ADDR, T_ADDR);           /* T = RELU(X) */
    if (r.status == SEG_ST_DONE)
        r = seg_run(SEG_PROG_GELU, T_ADDR, Z_ADDR);       /* Z = GELU(T), reads T directly */
    Xil_DCacheInvalidateRange(Z_ADDR, SEG_TILE_BYTES);
    bad = (r.status == SEG_ST_DONE) ? check(X, Z, SEG_TILE_BYTES, 1) : -1;
    if (bad) failures++;
    xil_printf("  check GELU(RELU(x)): %d / %d bytes wrong\r\n", bad, SEG_TILE_BYTES);

    /* ---------------- C: the same GELU on the CPU ---------------- */
    xil_printf("\r\n[C] same GELU by the CPU (table lookup, A53 @ ~1.2 GHz, caches on)\r\n");
    XTime_GetTime(&t0);
    for (i = 0; i < TENSOR; i++)
        C[i] = (s8)gelu_ref[(u8)X[i]];
    XTime_GetTime(&t1);
    us_cpu = time_us(t0, t1);
    xil_printf("  CPU: %d us   accelerator (wall): %d us\r\n", us_cpu, us_acc);
    xil_printf("  note: a table lookup is cheap for the CPU; the accelerator's value is\r\n"
               "  that the CPU is free while it runs, and later ops (matmul) are not cheap.\r\n");

    /* ---------------- D: one start for the whole tensor, fused chain ---------------- */
    xil_printf("\r\n[D] phase 1: 64 KB GELU from one start, fused chain\r\n");
    memset((void *)D_ADDR, 0, TENSOR);
    Xil_DCacheFlushRange(D_ADDR, TENSOR);
    XTime_GetTime(&t0);
    r = seg_run(SEG_PROG_GELU64K, X_ADDR, D_ADDR);
    XTime_GetTime(&t1);
    Xil_DCacheInvalidateRange(D_ADDR, TENSOR);
    bad = (r.status == SEG_ST_DONE) ? check(X, (s8 *)D_ADDR, TENSOR, 0) : -1;
    if (bad) failures++;
    xil_printf("  one start: %d / %d bytes wrong, accelerator %d us, wall %d us (16 runs in A: %d us)\r\n",
               bad, TENSOR, SEG_US(r.cycles), time_us(t0, t1), us_acc);

    r = seg_run(SEG_PROG_FUSED3, X_ADDR, D_ADDR);
    Xil_DCacheInvalidateRange(D_ADDR, SEG_TILE_BYTES);
    xil_printf("  fused REQUANT -> GELU -> REQUANT on 4 KB: STATUS 0x%x, %d cycles (1 LOAD + 1 STORE)\r\n",
               r.status, r.cycles);
    if (r.status != SEG_ST_DONE) failures++;

    /* ---------------- E: residual block, run-time program ---------------- */
    xil_printf("\r\n[E] phase 2: residual block from one start, program written at run time\r\n");
    xil_printf("  register map version 0x%08x\r\n", seg_version());
    memset((void *)E_ADDR, 0, 3 * TENSOR);
    Xil_DCacheFlushRange(E_ADDR, 3 * TENSOR);
    r = seg_run(SEG_PROG_RESIDUAL, X_ADDR, E_ADDR);
    Xil_DCacheInvalidateRange(E_ADDR, 3 * TENSOR);
    bad = 0;
    for (i = 0; i < TENSOR; i++) {
        s8 exp = sat8((s32)(s8)gelu_ref[(u8)requant(X[i], 3, 2, -5)] + X[i]);
        if (((s8 *)(E_ADDR + 0x20000))[i] != exp) bad++;
    }
    if (r.status != SEG_ST_DONE) bad = -1;
    if (bad) failures++;
    xil_printf("  x + GELU(REQUANT(x)), 3 layers: %d / %d bytes wrong, %d us\r\n",
               bad, TENSOR, SEG_US(r.cycles));

    {
        /* GELU(x / 2) on the whole tensor: REQUANT(1, 1, 0) -> DDR -> GELU, as a new program 16 */
        const seg_layer_t prog[2] = {
            { .op = SEG_OP_REQUANT, .H = H_W, .W = H_W, .C_in = C_CH, .tile_h = 1, .tile_w = 16,
              .tile_c = C_CH, .in_page = 0, .out_page = 8, .arg = SEG_REQUANT_ARG(1, 1, 0) },
            { .op = SEG_OP_GELU, .flags = SEG_F_IN_BASE_OUT, .H = H_W, .W = H_W, .C_in = C_CH,
              .tile_h = 1, .tile_w = 16, .tile_c = C_CH, .in_page = 0, .out_page = 8,
              .out_off = 0x10000 },
        };
        if (seg_load_program(SEG_PROG_USER_FIRST, SEG_RAM_FIRST, prog, 2) != 0) {
            failures++;
            xil_printf("  seg_load_program failed\r\n");
        } else {
            r = seg_run(SEG_PROG_USER_FIRST, X_ADDR, E_ADDR);
            Xil_DCacheInvalidateRange(E_ADDR, 2 * TENSOR);
            bad = 0;
            for (i = 0; i < TENSOR; i++)
                if (((s8 *)(E_ADDR + 0x10000))[i] != (s8)gelu_ref[(u8)requant(X[i], 1, 1, 0)]) bad++;
            if (r.status != SEG_ST_DONE) bad = -1;
            if (bad) failures++;
            xil_printf("  run-time program 16, GELU(x / 2): %d / %d bytes wrong, %d us\r\n",
                       bad, TENSOR, SEG_US(r.cycles));
        }
    }

    /* ---------------- F: two engines ---------------- */
    xil_printf("\r\n[F] phase 3: two engines from one start, REQUANT -> GELU on 64 KB\r\n");
    {
        static const struct { u32 prog, off; const char *name; } runs[3] = {
            { SEG_PROG_RQ_GELU64K, 0x10000, "one engine, chained through DDR (9) " },
            { SEG_PROG_PIPE2,      0,       "engine 0 -> engine 1 pipelined (12)" },
            { SEG_PROG_PAR2,       0,       "two halves at the same time (13)   " },
        };
        u32 k;
        xil_printf("  program                                   us      eng0      eng1      both     mover  wrong\r\n");
        for (k = 0; k < 3; k++) {
            seg_perf_t pf;
            memset((void *)F_ADDR, 0, 2 * TENSOR);
            Xil_DCacheFlushRange(F_ADDR, 2 * TENSOR);
            r = seg_run(runs[k].prog, X_ADDR, F_ADDR);
            pf = seg_perf();
            Xil_DCacheInvalidateRange(F_ADDR, 2 * TENSOR);
            bad = 0;
            for (i = 0; i < TENSOR; i++)
                if (((s8 *)(F_ADDR + runs[k].off))[i] != (s8)gelu_ref[(u8)requant(X[i], 3, 2, -5)]) bad++;
            if (r.status != SEG_ST_DONE) bad = -1;
            if (bad) failures++;
            xil_printf("  %s  %6d  %8d  %8d  %8d  %8d  %d\r\n", runs[k].name, SEG_US(r.cycles),
                       pf.eng0, pf.eng1, pf.both, pf.dm, bad);
        }
    }
    {
        /* the run-time GELU(x / 2) of part E, now on two engines, pipelined through pages 4 / 5 */
        const seg_layer_t prog[2] = {
            { .op = SEG_OP_REQUANT, .flags = SEG_F_KEEP_ON_CHIP | SEG_F_CONCURRENT, .engine = 0,
              .H = H_W, .W = H_W, .C_in = C_CH, .tile_h = 1, .tile_w = 16, .tile_c = C_CH,
              .in_page = 0, .out_page = 4, .arg = SEG_REQUANT_ARG(1, 1, 0) },
            { .op = SEG_OP_GELU, .flags = SEG_F_IN_FROM_PAGE, .engine = 1,
              .H = H_W, .W = H_W, .C_in = C_CH, .tile_h = 1, .tile_w = 16, .tile_c = C_CH,
              .in_page = 4, .out_page = 8 },
        };
        if (seg_load_program(SEG_PROG_USER_FIRST + 1, SEG_RAM_FIRST + 2, prog, 2) != 0) {
            failures++;
            xil_printf("  seg_load_program failed\r\n");
        } else {
            seg_perf_t pf;
            memset((void *)F_ADDR, 0, TENSOR);
            Xil_DCacheFlushRange(F_ADDR, TENSOR);
            r = seg_run(SEG_PROG_USER_FIRST + 1, X_ADDR, F_ADDR);
            pf = seg_perf();
            Xil_DCacheInvalidateRange(F_ADDR, TENSOR);
            bad = 0;
            for (i = 0; i < TENSOR; i++)
                if (((s8 *)F_ADDR)[i] != (s8)gelu_ref[(u8)requant(X[i], 1, 1, 0)]) bad++;
            if (r.status != SEG_ST_DONE) bad = -1;
            if (bad) failures++;
            xil_printf("  run-time program 17, GELU(x / 2) on two engines: %d / %d bytes wrong, %d us"
                       " (engine 0 %d, engine 1 %d cycles)\r\n", bad, TENSOR, SEG_US(r.cycles), pf.eng0, pf.eng1);
        }
    }

    /* ---------------- G: FC1 + GELU, matmul engine ---------------- */
    xil_printf("\r\n[G] phase 4: Mix-FFN FC1 (32 -> 128) + GELU on 64 x 64 tokens\r\n");
    {
        static s8  w[128 * 32];
        static s32 bias[128];
        static s16 mq[128];
        const u32 T = 64 * 64, CI = 32, CO = 128, S = 20;
        const s32 ZP = 0;
        s8 *x = (s8 *)G_X, *ref = (s8 *)G_REF;
        const s8 *y = (const s8 *)G_Y;
        u32 seed = 777, t, n, k, us_cpu, wb;
        const seg_layer_t prog[2] = {
            { .op = SEG_OP_MATMUL, .flags = SEG_F_KEEP_ON_CHIP | SEG_F_CONCURRENT, .engine = 1,
              .H = 64, .W = 64, .C_in = 32, .C_out = 128, .in2_4k = SEG_MM_QUANT(20, 0),
              .tile_h = 4, .tile_w = 64, .tile_c = 128, .in_page = 0, .out_page = 4, .in2_page = 12 },
            { .op = SEG_OP_GELU, .flags = SEG_F_IN_FROM_PAGE, .engine = 0,
              .H = 64, .W = 64, .C_in = 128, .tile_h = 4, .tile_w = 64, .tile_c = 128,
              .in_page = 4, .out_page = 8 },
        };
        for (k = 0; k < T * CI; k++) { seed = seed * 1103515245 + 12345; x[k] = (s8)(seed >> 16); }
        for (k = 0; k < CO * CI; k++) { seed = seed * 1103515245 + 12345; w[k] = (s8)(seed >> 16); }
        for (n = 0; n < CO; n++) {
            seed = seed * 1103515245 + 12345; bias[n] = (s32)((seed >> 8) % 80000) - 40000;
            seed = seed * 1103515245 + 12345; mq[n] = (s16)((s32)((seed >> 8) % 6000) - 3000);
        }
        wb = seg_pack_weights((u8 *)G_W, w, bias, mq, CI, CO);
        Xil_DCacheFlushRange(G_X, T * CI);
        Xil_DCacheFlushRange(G_W, wb);
        memset((void *)G_Y, 0, T * CO);
        Xil_DCacheFlushRange(G_Y, T * CO);

        XTime_GetTime(&t0);
        for (t = 0; t < T; t++)
            for (n = 0; n < CO; n++) {
                s64 acc = bias[n], p;
                for (k = 0; k < CI; k++) acc += (s32)x[t * CI + k] * (s32)w[n * CI + k];
                p = ((acc * mq[n]) + (1LL << (S - 1))) >> S;
                p += ZP;
                ref[t * CO + n] = (s8)gelu_ref[(u8)(s8)(p > 127 ? 127 : p < -128 ? -128 : p)];
            }
        XTime_GetTime(&t1);
        us_cpu = time_us(t0, t1);

        seg_set_weight_base(G_W);
        if (seg_load_program(SEG_PROG_USER_FIRST + 2, SEG_RAM_FIRST + 4, prog, 2) != 0) {
            failures++;
            xil_printf("  seg_load_program failed\r\n");
        } else {
            seg_perf_t pf;
            XTime_GetTime(&t0);
            r = seg_run(SEG_PROG_USER_FIRST + 2, G_X, G_Y);
            XTime_GetTime(&t1);
            pf = seg_perf();
            Xil_DCacheInvalidateRange(G_Y, T * CO);
            bad = 0;
            for (k = 0; k < T * CO; k++) if (y[k] != ref[k]) bad++;
            if (r.status != SEG_ST_DONE) bad = -1;
            if (bad) failures++;
            xil_printf("  %d tokens, 16.8 M MACs: %d / %d bytes wrong\r\n", T, bad, T * CO);
            xil_printf("  accelerator %d us (wall %d us), CPU %d us -> %d x faster\r\n",
                       SEG_US(r.cycles), time_us(t0, t1), us_cpu, us_cpu / (SEG_US(r.cycles) ? SEG_US(r.cycles) : 1));
            xil_printf("  engine 1 (matmul) busy %d, engine 0 (GELU) busy %d, both %d cycles\r\n",
                       pf.eng1, pf.eng0, pf.both);
        }
    }

    xil_printf(failures ? "\r\nDEMO: FAIL (%d)\r\n" : "\r\nDEMO: PASS\r\n", failures);
    cleanup_platform();
    return failures ? 1 : 0;
}
