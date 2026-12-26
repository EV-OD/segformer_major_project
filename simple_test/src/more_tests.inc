/*
 * more_tests.inc: test groups 14-22 of simple_test, included by seg_accel_test.c
 * (shares its register helpers, references and check()).
 *
 *  14  layer shapes: tile sizes 2-32 KB, strided rows, 16-B (not 4 KB) aligned
 *      offsets, both engines, random data, no write past the output
 *  15  REQUANT corner cases: negative / large M, shifts 0..15, zero-point limits
 *  16  ADD: second input in a non-default page (in2_page), two ADDs at the same
 *      time on the two engines
 *  17  mixed program: pipelined pair -> DDR -> pipelined pair (4 layers); a
 *      3-stage pipeline on 2 engines deadlocks by design -> watchdog, recovery
 *  18  STOP_AT: stop after layer N, later outputs untouched, CUR_LAYER
 *  19  DDR addresses: 16-B aligned bases crossing 4 KB pages, high DDR
 *      (0x8_0000_0000, 64-bit FRAME / OUT addresses)
 *  20  stress: 300 runs of 10 programs with interrupts, output checksums
 *  21  tile-size sweep: 4 / 8 / 16 / 32 KB tiles, one engine and pipelined
 *  22  errors: tile > 32 KB, bad layer after a good one, DataMover DECERR on a
 *      STORE and on a LOAD (unmapped address), recovery
 */

#define RAND        0x11000000UL        /* 512 KB of random input */
#define RAND_BYTES  0x80000
#define SLOT        0x14                /* directory slot for the programs below */
#define WORD0       0x50                /* their first descriptor word */

static u32 lfsr = 0x2545F491;
static u8  rnd8(void) { lfsr ^= lfsr << 13; lfsr ^= lfsr >> 17; lfsr ^= lfsr << 5; return (u8)lfsr; }

/* one layer, packed as scripts/gen_desc_rom.py / seg_load_program() */
typedef struct {
    u8  op, flags, eng, in_pg, out_pg, in2_pg;
    u16 H, W, C, th, tw, in2_4k;
    u32 in_off, arg, out_off;
} lay_t;

static void put_prog(u32 slot, const lay_t *l, u32 n)
{
    u32 w[8], i;
    for (i = 0; i < n; i++, l++) {
        u8 f = l->flags | (i == n - 1 ? 0x01 : 0);
        w[0] = l->op | ((u32)f << 8) | ((u32)l->H << 16);
        w[1] = l->W | ((u32)l->C << 16);
        w[2] = (l->op == 0x14 ? 1 : l->C) | ((u32)l->in2_4k << 16);
        w[3] = l->th | ((u32)l->tw << 16);
        w[4] = l->C | ((u32)(l->in_pg & 0xF) << 16) | ((u32)(l->eng & 0xF) << 20) |
               ((u32)(l->out_pg & 0xF) << 24) | ((u32)(l->in2_pg & 0xF) << 28);
        w[5] = l->in_off; w[6] = l->arg; w[7] = l->out_off;
        ram_write(WORD0 + i, w);
    }
    memset(w, 0, sizeof(w));
    w[0] = WORD0;
    ram_write(slot, w);
}

#define RQ(m, s, zp)       (((u32)(u8)(zp) << 24) | ((u32)(s) << 16) | (u16)(m))
#define ADDA(a, b, s, zp)  (((u32)(u8)(zp) << 24) | ((u32)(s) << 16) | ((u32)(u8)(b) << 8) | (u8)(a))

/* the engine's element-wise ops, in C */
static u8 ref_ew(u8 op, u32 arg, u8 x, u8 b)
{
    s32 s = (arg >> 16) & 31, zp = (s8)(arg >> 24), rnd = s ? 1 << (s - 1) : 0, v;
    switch (op) {
    case 0x10: return (x & 0x80) ? 0 : x;
    case 0x11: return gelu_ref[x];
    case 0x12: v = (s8)x * (s32)(s16)(arg & 0xFFFF); return (u8)sat8(((v + rnd) >> s) + zp);
    case 0x13: v = (s8)x * (s32)(s8)arg + (s8)b * (s32)(s8)(arg >> 8); return (u8)sat8(((v + rnd) >> s) + zp);
    default:   return x;
    }
}

static void poison(u64 a, u32 n) { memset((void *)a, 0xA5, n); Xil_DCacheFlushRange(a, n); }

/* start prog on src -> dst, poll; STATUS, or 0xFFFFFFFF on timeout */
static u32 run_at(u32 prog, u64 src, u64 dst, u32 stop_at)
{
    int t;
    wr(R_FRAME_LO, (u32)src); wr(R_FRAME_HI, (u32)(src >> 32));
    wr(R_OUT_LO, (u32)dst);   wr(R_OUT_HI, (u32)(dst >> 32));
    wr(R_PROG_SEL, prog);     wr(R_STOP_AT, stop_at);
    wr(R_IRQ_STATUS, 1);      wr(R_IRQ_EN, 0);
    wr(R_CTRL, CTRL_START);
    for (t = 0; t < TIMEOUT; t++)
        if ((rd(R_STATUS) & (ST_DONE | ST_BUSY)) == ST_DONE) break;
    if (t == TIMEOUT) {
        xil_printf("  timeout: STATUS=0x%08x CUR_LAYER=%d ERR_INFO=0x%08x\r\n",
                   rd(R_STATUS), rd(R_CUR_LAYER), rd(R_ERR_INFO));
        return 0xFFFFFFFFU;
    }
    return rd(R_STATUS);
}

/* out[i] == f(in[i]) (op chain of up to 3 element-wise ops) for n bytes; then 64 poison bytes */
static int check_ew(const u8 *in, const u8 *out, u32 n, const u8 *op, const u32 *arg, int nops)
{
    int bad = 0, k;
    u32 i;
    for (i = 0; i < n; i++) {
        u8 v = in[i];
        for (k = 0; k < nops; k++) v = ref_ew(op[k], arg[k], v, 0);
        if (out[i] != v) {
            if (bad < 3) xil_printf("    [%d] in 0x%02x got 0x%02x exp 0x%02x\r\n", i, in[i], out[i], v);
            bad++;
        }
    }
    for (i = n; i < n + 64; i++)
        if (out[i] != 0xA5) { if (bad < 3) xil_printf("    wrote past the end at +%d\r\n", i); bad++; break; }
    return bad;
}

static u32 checksum(const u8 *p, u32 n)
{
    u32 s = 0, i;
    for (i = 0; i < n; i++) s = (s << 1 | s >> 31) ^ p[i];
    return s;
}

static void more_tests(void)
{
    u32 i, st, v;
    const u8 *rin = (const u8 *)RAND, *out = (const u8 *)OUTA;

    for (i = 0; i < RAND_BYTES; i++) ((u8 *)RAND)[i] = rnd8();
    Xil_DCacheFlushRange(RAND, RAND_BYTES);

    /* ------------------------------------------------------------------ */
    xil_printf("[14] layer shapes, both engines, random data\r\n");
    {
        static const struct { const char *name; lay_t l; } t[] = {
            { "GELU    8x64x32,  one 16 KB tile, engine 1",
              { 0x11, 0, 1, 2, 10, 0, 8, 64, 32, 8, 64, 0, 0, 0, 0 } },
            { "REQUANT 32x32x64, 32 tiles of 2 KB, 512 B rows, engine 0",
              { 0x12, 0, 0, 0, 8, 0, 32, 32, 64, 4, 8, 0, 0, RQ(-7, 4, 10), 0 } },
            { "RELU    64x128x16, 16 tiles of 8 KB, 512 B rows, engine 1",
              { 0x10, 0, 1, 2, 10, 0, 64, 128, 16, 16, 32, 0, 0, 0, 0 } },
            { "REQUANT 16x16x256, saturating M=127, engine 0",
              { 0x12, 0, 0, 0, 8, 0, 16, 16, 256, 1, 16, 0, 0, RQ(127, 0, 0), 0 } },
            { "COPY    4x512x16, 4 tiles of 32 KB, 2 KB rows, engine 1",
              { 0xF0, 0, 1, 2, 10, 0, 4, 512, 16, 4, 128, 0, 0, 0, 0 } },
            { "GELU    128x16x16, in +0x30 / out +0x1230 (16-B aligned), engine 0",
              { 0x11, 0, 0, 0, 8, 0, 128, 16, 16, 16, 16, 0, 0x30, 0, 0x1230 } },
        };
        u32 k;
        for (k = 0; k < sizeof(t) / sizeof(t[0]); k++) {
            const lay_t *l = &t[k].l;
            u32 n = (u32)l->H * l->W * l->C;
            put_prog(SLOT, l, 1);
            poison(OUTA, n + 0x2000);
            st = run_at(SLOT, RAND, OUTA, 0);
            Xil_DCacheInvalidateRange(OUTA, n + 0x2000);
            xil_printf("  %s: %d cycles\r\n", t[k].name, rd(R_CYCLES));
            check(st == ST_DONE && check_ew(rin + l->in_off, out + l->out_off, n, &l->op, &l->arg, 1) == 0,
                  "bit-exact, nothing written past the tensor");
        }
    }

    /* ------------------------------------------------------------------ */
    xil_printf("[15] REQUANT corner cases (engine 1, 4 KB random)\r\n");
    {
        static const u32 args[] = { RQ(1, 0, 0), RQ(-1, 0, 0), RQ(300, 8, -128), RQ(-32768, 15, 127),
                                    RQ(32767, 15, -128), RQ(5, 1, 0), RQ(-3, 2, -1), RQ(1000, 3, 50) };
        u32 k, bad = 0;
        for (k = 0; k < sizeof(args) / sizeof(args[0]); k++) {
            lay_t l = { 0x12, 0, 1, 3, 11, 0, 16, 256, 1, 16, 256, 0, 0x4000, args[k], 0 };
            put_prog(SLOT, &l, 1);
            poison(OUTA, 4096 + 256);
            st = run_at(SLOT, RAND, OUTA, 0);
            Xil_DCacheInvalidateRange(OUTA, 4096 + 256);
            if (st != ST_DONE || check_ew(rin + 0x4000, out, 4096, &l.op, &l.arg, 1)) {
                xil_printf("    arg 0x%08x wrong\r\n", args[k]);
                bad++;
            }
        }
        check(bad == 0, "8 argument sets bit-exact (M from -32768 to 32767, S 0..15, zp -128..127)");
    }

    /* ------------------------------------------------------------------ */
    xil_printf("[16] ADD: second input in a chosen page, two ADDs at once\r\n");
    {
        const u32 a1 = ADDA(2, -3, 1, 4), a2 = ADDA(-5, 7, 2, -9);
        lay_t l = { 0x13, 0, 1, 2, 10, 6, 16, 16, 256, 1, 16, 0x10, 0, a1, 0 };   /* in2 at RAND + 64 KB, pages 6/7 */
        lay_t p[2] = {
            { 0x13, 0x20, 0, 0, 8,  0, 16, 16, 256, 1, 16, 0x10, 0,       a1, 0 },        /* engine 0, in2 pages 12/13 */
            { 0x13, 0,    1, 2, 10, 6, 16, 16, 256, 1, 16, 0x30, 0x20000, a2, 0x10000 },  /* engine 1, in2 pages 6/7  */
        };
        int bad;
        put_prog(SLOT, &l, 1);
        poison(OUTA, 0x20000);
        st = run_at(SLOT, RAND, OUTA, 0);
        Xil_DCacheInvalidateRange(OUTA, 0x20000);
        for (i = 0, bad = 0; i < 65536; i++)
            if (out[i] != ref_ew(0x13, a1, rin[i], rin[0x10000 + i])) bad++;
        xil_printf("  ADD engine 1, in2 pages 6/7, 64 KB: %d cycles, %d wrong\r\n", rd(R_CYCLES), bad);
        check(st == ST_DONE && bad == 0, "ADD with in2_page = 6");

        put_prog(SLOT, p, 2);
        poison(OUTA, 0x20000);
        st = run_at(SLOT, RAND, OUTA, 0);
        Xil_DCacheInvalidateRange(OUTA, 0x20000);
        for (i = 0, bad = 0; i < 65536; i++) {
            if (out[i] != ref_ew(0x13, a1, rin[i], rin[0x10000 + i])) bad++;
            if (out[0x10000 + i] != ref_ew(0x13, a2, rin[0x20000 + i], rin[0x30000 + i])) bad++;
        }
        xil_printf("  two ADDs at once: %d cycles, both engines busy %d cycles, %d wrong\r\n",
                   rd(R_CYCLES), rd(R_PERF_BOTH), bad);
        check(st == ST_DONE && bad == 0 && rd(R_PERF_BOTH) > 0, "two concurrent ADDs (in2 pages 12/13 and 6/7)");
    }

    /* ------------------------------------------------------------------ */
    xil_printf("[17] mixed program and a pipeline that cannot work\r\n");
    {
        const u32 r1 = RQ(3, 2, -5), r2 = RQ(2, 1, 3);
        lay_t m[4] = {
            { 0x12, 0x24, 0, 0, 4,  0, 16, 16, 256, 1, 16, 0, 0,       r1, 0 },        /* KEEP | CONC        */
            { 0x11, 0x08, 1, 4, 8,  0, 16, 16, 256, 1, 16, 0, 0,       0,  0x10000 },  /* IN_FROM_PAGE -> DDR */
            { 0x10, 0x34, 0, 0, 6,  0, 16, 16, 256, 1, 16, 0, 0x10000, 0,  0 },        /* IN_BASE_OUT, KEEP | CONC */
            { 0x12, 0x08, 1, 6, 10, 0, 16, 16, 256, 1, 16, 0, 0,       r2, 0x20000 },  /* IN_FROM_PAGE       */
        };
        lay_t d[3] = {
            { 0x12, 0x24, 0, 0, 4, 0, 16, 16, 256, 1, 16, 0, 0, r1, 0 },               /* engine 0 -> pages 4/5 */
            { 0x11, 0x2C, 1, 4, 6, 0, 16, 16, 256, 1, 16, 0, 0, 0,  0 },               /* engine 1 -> pages 6/7 */
            { 0x10, 0x08, 0, 6, 8, 0, 16, 16, 256, 1, 16, 0, 0, 0,  0 },               /* engine 0 again        */
        };
        const u8 op2[2] = { 0x12, 0x11 };
        const u32 ar2[2] = { r1, 0 };
        int bad = 0;
        put_prog(SLOT, m, 4);
        poison(OUTA, 0x30000);
        st = run_at(SLOT, RAND, OUTA, 0);
        Xil_DCacheInvalidateRange(OUTA, 0x30000);
        for (i = 0; i < 65536; i++)            /* layer 1 output (layer 3's output follows it directly) */
            if (out[0x10000 + i] != ref_ew(op2[1], ar2[1], ref_ew(op2[0], ar2[0], rin[i], 0), 0)) bad++;
        for (i = 0; i < 65536; i++)
            if (out[0x20000 + i] != ref_ew(0x12, r2, ref_ew(0x10, 0, ref_ew(0x11, 0, ref_ew(0x12, r1, rin[i], 0), 0), 0), 0))
                bad++;
        xil_printf("  REQUANT>GELU (pipelined) -> DDR -> RELU>REQUANT (pipelined): %d cycles\r\n", rd(R_CYCLES));
        check(st == ST_DONE && bad == 0, "4-layer program, two pipelined pairs chained through DDR");

        put_prog(SLOT, d, 3);
        wr(R_WDT_LIMIT, 200000);
        st = run_at(SLOT, RAND, OUTA, 0);
        v = rd(R_ERR_INFO);
        wr(R_WDT_LIMIT, 0);
        xil_printf("  engine 0 -> 1 -> 0 pipeline: STATUS=0x%08x ERR_INFO=0x%08x\r\n", st, v);
        check(st == (ST_DONE | ST_ERROR) && (v & 0xFF0000FF) == 0x04000004,
              "3-stage pipeline on 2 engines deadlocks (in-order dispatch) -> watchdog");
        wr(R_CTRL, CTRL_SOFT_RESET);
        st = run_prog(8, 0);
        check(st == ST_DONE && compare_chain(65536, 0, op_gelu, op_copy, op_copy) == 0, "PROG 8 right after it");
    }

    /* ------------------------------------------------------------------ */
    xil_printf("[18] STOP_AT\r\n");
    {
        int bad = 0;
        poison(OUTA, 0x30000);
        st = run_at(9, FRAME, OUTA, 1);
        Xil_DCacheInvalidateRange(OUTA, 0x30000);
        for (i = 0; i < 65536; i++) {
            if (out[i] != op_requant(frame_byte(i))) bad++;
            if (out[0x10000 + i] != 0xA5) bad++;
        }
        xil_printf("  PROG 9, STOP_AT 1: STATUS=0x%08x CUR_LAYER=%d\r\n", st, rd(R_CUR_LAYER));
        check(st == ST_DONE && rd(R_CUR_LAYER) == 0 && bad == 0, "only layer 0 ran, layer 1's output untouched");
        poison(OUTA, 0x30000);
        st = run_at(10, FRAME, OUTA, 2);
        Xil_DCacheInvalidateRange(OUTA, 0x30000);
        for (i = 0, bad = 0; i < 65536; i++) {
            if (out[0x10000 + i] != op_gelu(op_requant(frame_byte(i)))) bad++;
            if (out[0x20000 + i] != 0xA5) bad++;
        }
        check(st == ST_DONE && rd(R_CUR_LAYER) == 1 && bad == 0, "PROG 10, STOP_AT 2: two layers, no ADD output");
    }

    /* ------------------------------------------------------------------ */
    xil_printf("[19] DDR addresses\r\n");
    {
        static const struct { u64 src, dst; const char *name; } a[] = {
            { 0x30000FF0ULL, 0x40000010ULL, "src 0x3000_0FF0, dst 0x4000_0010 (cross 4 KB pages)" },
            { 0x800000100ULL, 0x801000000ULL, "src 0x8_0000_0100, dst 0x8_0100_0000 (high DDR)" },
            { 0x7FE00000ULL, 0x800200000ULL, "src 0x7FE0_0000 (top of low DDR), dst high DDR" },
        };
        const u8 gop = 0x11;
        const u32 garg = 0;
        u32 k;
        for (k = 0; k < 3; k++) {
            int bad;
            memcpy((void *)a[k].src, (const void *)RAND, 65536);
            Xil_DCacheFlushRange(a[k].src, 65536);
            poison(a[k].dst, 65536 + 64);
            st = run_at(8, a[k].src, a[k].dst, 0);
            Xil_DCacheInvalidateRange(a[k].dst, 65536 + 64);
            bad = check_ew(rin, (const u8 *)a[k].dst, 65536, &gop, &garg, 1);
            xil_printf("  %s: %d cycles\r\n", a[k].name, rd(R_CYCLES));
            check(st == ST_DONE && bad == 0, "PROG 8 bit-exact");
        }
    }

    /* ------------------------------------------------------------------ */
    xil_printf("[20] stress: 300 runs, interrupts, checksums\r\n");
    {
        static const u32 progs[10] = { 0, 3, 4, 5, 6, 8, 9, 10, 12, 13 };
        u32 gold[10], k, n, bad = 0, tmo = 0, irqs = 0;
        for (k = 0; k < 10; k++) {                      /* golden: one checked run each */
            run_prog(progs[k], 0);
            gold[k] = checksum(out, OUT_BYTES);
        }
        for (n = 0; n < 300; n++) {
            k = (n * 7) % 10;
            st = run_prog(progs[k], 1);
            if (st == 0xFFFFFFFFU) { tmo++; continue; }
            irqs += irq_count;
            if (st != ST_DONE || checksum(out, OUT_BYTES) != gold[k]) {
                if (bad < 3) xil_printf("    run %d (PROG %d): STATUS 0x%08x\r\n", n, progs[k], st);
                bad++;
            }
        }
        wr(R_IRQ_EN, 0);
        xil_printf("  300 runs: %d wrong, %d timeouts, %d interrupts\r\n", bad, tmo, irqs);
        check(bad == 0 && tmo == 0 && irqs == 300, "every run correct, one interrupt each");
    }

    /* ------------------------------------------------------------------ */
    xil_printf("[21] tile-size sweep, 64 KB (16 x 16 x 256)\r\n");
    xil_printf("  tile     GELU 1 engine         REQUANT>GELU 2 engines\r\n");
    {
        static const u16 th[4] = { 1, 2, 4, 8 };
        const u32 r1 = RQ(3, 2, -5);
        const u8 op2[2] = { 0x12, 0x11 };
        const u32 ar2[2] = { r1, 0 };
        u32 k;
        for (k = 0; k < 4; k++) {
            lay_t g = { 0x11, 0, 0, 0, 8, 0, 16, 16, 256, th[k], 16, 0, 0, 0, 0 };
            lay_t p[2] = {
                { 0x12, 0x24, 0, 0, 4, 0, 16, 16, 256, th[k], 16, 0, 0, r1, 0 },
                { 0x11, 0x08, 1, 4, 8, 0, 16, 16, 256, th[k], 16, 0, 0, 0,  0 },
            };
            u32 c1, c2;
            int ok;
            put_prog(SLOT, &g, 1);
            poison(OUTA, 65536 + 64);
            st = run_at(SLOT, RAND, OUTA, 0);
            Xil_DCacheInvalidateRange(OUTA, 65536 + 64);
            c1 = rd(R_CYCLES);
            ok = st == ST_DONE && check_ew(rin, out, 65536, &g.op, &g.arg, 1) == 0;
            put_prog(SLOT, p, 2);
            poison(OUTA, 65536 + 64);
            st = run_at(SLOT, RAND, OUTA, 0);
            Xil_DCacheInvalidateRange(OUTA, 65536 + 64);
            c2 = rd(R_CYCLES);
            ok = ok && st == ST_DONE && check_ew(rin, out, 65536, op2, ar2, 2) == 0;
            xil_printf("  %2d KB   %5d cyc %4d MB/s     %5d cyc %4d MB/s\r\n", 4 * th[k],
                       c1, MBPS(2 * 65536, c1), c2, MBPS(2 * 65536, c2));
            check(ok, "bit-exact");
        }
    }

    /* ------------------------------------------------------------------ */
    xil_printf("[22] errors\r\n");
    {
        lay_t big = { 0x11, 0, 0, 0, 8, 0, 16, 32, 256, 16, 32, 0, 0, 0, 0 };          /* 128 KB tile */
        lay_t two[2] = {
            { 0x11, 0, 0, 0, 8, 0, 16, 256, 1, 16, 256, 0, 0, 0, 0 },                  /* good 4 KB */
            { 0x11, 0, 1, 2, 10, 0, 16, 256, 1, 0, 256, 0, 0, 0, 0 },                  /* tile_h 0 */
        };
        put_prog(SLOT, &big, 1);
        st = run_at(SLOT, RAND, OUTA, 0);
        v = rd(R_ERR_INFO);
        xil_printf("  128 KB tile: STATUS=0x%08x ERR_INFO=0x%08x\r\n", st, v);
        check(st == (ST_DONE | ST_ERROR) && v == 0x04000005, "tile larger than a page -> bad descriptor");
        put_prog(SLOT, two, 2);
        st = run_at(SLOT, RAND, OUTA, 0);
        v = rd(R_ERR_INFO);
        xil_printf("  good layer, then tile_h 0: STATUS=0x%08x ERR_INFO=0x%08x\r\n", st, v);
        check(st == (ST_DONE | ST_ERROR) && v == 0x04000105, "bad descriptor reported for layer 1");

        /* an unmapped address: refused by dm_cmd since phase 8.1 (before: DECERR from SmartConnect) */
        st = run_at(8, FRAME, 0x90000000ULL, 0);
        v = rd(R_ERR_INFO);
        xil_printf("  STORE to 0x9000_0000: STATUS=0x%08x ERR_INFO=0x%08x\r\n", st, v);
        check(st == (ST_DONE | ST_ERROR) && v == 0x02000002, "STORE outside the DDR -> DataMover error, run ends");
        if (st != 0xFFFFFFFFU) {
            wr(R_CTRL, CTRL_SOFT_RESET);
            st = run_prog(0, 0);
            check(st == ST_DONE && compare(16, 256, 256, op_copy) == 0, "runs again after the STORE error");
            st = run_at(8, 0x90000000ULL, OUTA, 0);
            v = rd(R_ERR_INFO);
            xil_printf("  LOAD from 0x9000_0000: STATUS=0x%08x ERR_INFO=0x%08x\r\n", st, v);
            check(st == (ST_DONE | ST_ERROR) && v == 0x02000002, "LOAD outside the DDR -> DataMover error, run ends");
            if (st != 0xFFFFFFFFU) {
                wr(R_CTRL, CTRL_SOFT_RESET);
                st = run_prog(0, 0);
                check(st == ST_DONE && compare(16, 256, 256, op_copy) == 0, "runs again after the LOAD error");
            }
        }
    }
}
