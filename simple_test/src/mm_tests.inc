/*
 * mm_tests.inc: test group 23 of simple_test (phase 4, MATMUL on engine 1),
 * included by seg_accel_test.c after more_tests.inc.
 *
 * Random INT8 activations and weights, per-channel INT32 bias and INT16
 * multiplier, packed in the engine's blocked weight layout (scripts/mm_ref.py)
 * and checked byte for byte against the C model below (same integer math as
 * the RTL and the Python reference).
 */

#define MM_X     0x13000000UL       /* activations, up to 256 KB */
#define MM_W     0x12000000UL       /* WEIGHT_BASE: packed weights */
#define MM_WRAW  0x14000000UL       /* w[C_out][C_in] */
#define MM_BIAS  0x14400000UL
#define MM_M     0x14410000UL
#define MM_YREF  0x15000000UL       /* expected output */

/* y = sat8((((x . w + bias) * m + round) >> s) + zp), as rtl/seg_accel_mm.v */
static void mm_ref(const s8 *x, const s8 *w, const s32 *b, const s16 *m, u32 T, u32 ci, u32 co,
                   u32 s, s32 zp, s8 *y)
{
    u32 t, n, k;
    for (t = 0; t < T; t++)
        for (n = 0; n < co; n++) {
            s64 acc = b[n], p;
            for (k = 0; k < ci; k++) acc += (s32)x[t * ci + k] * (s32)w[n * ci + k];
            p = acc * m[n];
            if (s) p = (p + ((s64)1 << (s - 1))) >> s;
            p += zp;
            y[t * co + n] = (s8)(p > 127 ? 127 : p < -128 ? -128 : p);
        }
}

/* the engine's blocked weight layout */
static u32 mm_pack(u8 *dst, const s8 *w, const s32 *b, const s16 *m, u32 ci, u32 co)
{
    u32 n0, k0, j, i;
    u8 *p = dst;
    for (n0 = 0; n0 < co; n0 += 32) {               /* phase 7: 32 x 32 array */
        memcpy(p, &b[n0], 128); p += 128;
        memcpy(p, &m[n0], 64); p += 64;
        for (k0 = 0; k0 < ci; k0 += 32)
            for (j = 0; j < 32; j++)
                for (i = 0; i < 32; i++) *p++ = (u8)w[(n0 + j) * ci + k0 + i];
    }
    return (u32)(p - dst);
}

/* MATMUL descriptor (scripts/gen_desc_rom.py mm_layer) */
static void mm_desc(u32 wd[8], u8 flags, u8 eng, u16 H, u16 W, u16 ci, u16 co, u16 th, u16 tc,
                    u8 in_pg, u8 out_pg, u8 w_pg, u32 s, s32 zp)
{
    wd[0] = 0x20 | ((u32)flags << 8) | ((u32)H << 16);
    wd[1] = W | ((u32)ci << 16);
    wd[2] = co | (((u32)(u8)zp | (s << 8)) << 16);
    wd[3] = th | ((u32)W << 16);
    wd[4] = tc | ((u32)in_pg << 16) | ((u32)eng << 20) | ((u32)out_pg << 24) | ((u32)w_pg << 28);
    wd[5] = 0; wd[6] = 0; wd[7] = 0;                /* in_off, w_off, out_off */
}

/* shift that spreads the outputs over about +-40 (as mm_ref.py pick_shift) */
static u32 mm_shift(u32 ci)
{
    u32 r = 1, v, s = 0;
    while ((r + 1) * (r + 1) <= ci) r++;
    v = r * 236500;                                 /* sqrt(C_in) * std(x.w) * std(m) / 40 */
    while ((2u << s) <= v) s++;
    return s + ((v >> (s - 1)) & 1);
}

static void mm_tests(void)
{
    static const struct {
        const char *name;
        u16 H, W, ci, co, th, tc;
        s32 zp;
        int gelu;                                   /* pipelined into GELU on engine 0 */
    } c[] = {
        { "128 tokens, 64 -> 64, one tile, one weight chunk",                 8, 16,  64,   64, 8,  64,   3, 0 },
        { "256 tokens, 128 -> 96, 4 tiles x 3 chunks (strided stores)",      16, 16, 128,   96, 4,  32,  -7, 0 },
        { "128 tokens, 256 -> 256, 32 KB token tile, 4 chunks",               8, 16, 256,  256, 8,  64,   0, 0 },
        { "1024 tokens, 32 -> 128 (SegFormer stage-1 FC1), 4 tiles",         32, 32,  32,  128, 8, 128, -20, 0 },
        { "256 tokens, 256 -> 1024 (stage-4 FC1), 2 tiles x 16 chunks",     16, 16, 256, 1024, 8,  64,   5, 0 },
        { "FC1 32 -> 128 on engine 1 pipelined into GELU on engine 0",       16, 16,  32,  128, 4, 128, -20, 1 },
    };
    s8  *x = (s8 *)MM_X, *w = (s8 *)MM_WRAW, *yref = (s8 *)MM_YREF;
    s32 *b = (s32 *)MM_BIAS;
    s16 *m = (s16 *)MM_M;
    const s8 *y = (const s8 *)OUTA;
    u32 k, i, st, v, best_cyc = 0, best_ns = 1;
    XTime t0, t1;

    xil_printf("[23] phase 4: MATMUL on engine 1 (random data, C reference)\r\n");
    wr(R_WEIGHT_LO, (u32)MM_W); wr(R_WEIGHT_HI, 0);
    for (k = 0; k < sizeof(c) / sizeof(c[0]); k++) {
        u32 T = (u32)c[k].H * c[k].W, s = mm_shift(c[k].ci), wd[8], nbytes = T * c[k].co, wb;
        u64 macs = (u64)T * c[k].ci * c[k].co;
        int bad = 0;
        for (i = 0; i < T * c[k].ci; i++) x[i] = (s8)rnd8();
        for (i = 0; i < (u32)c[k].co * c[k].ci; i++) w[i] = (s8)rnd8();
        for (i = 0; i < c[k].co; i++) {
            b[i] = (s32)(((u32)rnd8() << 8 | rnd8()) % 80000) - 40000;
            m[i] = (s16)((s32)(((u32)rnd8() << 8 | rnd8()) % 6000) - 3000);
        }
        wb = mm_pack((u8 *)MM_W, w, b, m, c[k].ci, c[k].co);
        Xil_DCacheFlushRange(MM_X, T * c[k].ci);
        Xil_DCacheFlushRange(MM_W, wb);
        mm_ref(x, w, b, m, T, c[k].ci, c[k].co, s, c[k].zp, yref);
        if (c[k].gelu)
            for (i = 0; i < nbytes; i++) yref[i] = (s8)gelu_ref[(u8)yref[i]];

        mm_desc(wd, c[k].gelu ? 0x24 : 0x01, 1, c[k].H, c[k].W, c[k].ci, c[k].co, c[k].th, c[k].tc,
                0, c[k].gelu ? 4 : 8, 12, s, c[k].zp);
        ram_write(0x58, wd);
        if (c[k].gelu) {                            /* GELU, IN_FROM_PAGE | LAST, engine 0, pages 4/5 -> 8/9 */
            wd[0] = 0x11 | (0x09U << 8) | ((u32)c[k].H << 16);
            wd[1] = c[k].W | ((u32)c[k].co << 16);
            wd[2] = c[k].co;
            wd[3] = c[k].th | ((u32)c[k].W << 16);
            wd[4] = c[k].co | (4U << 16) | (0U << 20) | (8U << 24);
            wd[5] = wd[6] = wd[7] = 0;
            ram_write(0x59, wd);
        }
        memset(wd, 0, sizeof(wd)); wd[0] = 0x58;
        ram_write(0x15, wd);

        poison(OUTA, nbytes + 64);
        XTime_GetTime(&t0);
        st = run_at(0x15, MM_X, OUTA, 0);
        XTime_GetTime(&t1);
        Xil_DCacheInvalidateRange(OUTA, nbytes + 64);
        for (i = 0; i < nbytes; i++)
            if (y[i] != yref[i]) { if (bad < 3) xil_printf("    [%d] got %d exp %d\r\n", i, y[i], yref[i]); bad++; }
        if (((const u8 *)OUTA)[nbytes] != 0xA5) bad++;
        v = rd(R_CYCLES);
        xil_printf("  %s: %d cycles, %d MACs/cycle (%d.%d GMAC/s), engine 1 busy %d, both %d\r\n",
                   c[k].name, v, (u32)(macs / v), GMAC10(macs, v) / 10, GMAC10(macs, v) % 10,
                   rd(R_PERF_ENG1), rd(R_PERF_BOTH));
        check(st == ST_DONE && bad == 0, "bit-exact vs the C reference");
        if (v > best_cyc) {                         /* longest run: PL clock vs the ARM timer */
            best_cyc = v;
            best_ns = (u32)(((t1 - t0) * 1000000000ULL) / COUNTS_PER_SECOND);
        }
    }
    {
        u32 khz = (u32)(((u64)best_cyc * 1000000ULL) / best_ns);
        xil_printf("  PL clock measured: %d kHz over %d cycles (CLK_KHZ %d)\r\n", khz, best_cyc, CLK_KHZ);
        check(khz > CLK_KHZ * 98 / 100 && khz < CLK_KHZ * 102 / 100, "PL clock = CLK_KHZ within 2 %");
    }

    /* MATMUL is engine 1's op: on engine 0 the vector unit rejects it */
    {
        u32 wd[8];
        mm_desc(wd, 0x01, 0, 8, 16, 64, 64, 8, 64, 0, 8, 12, 20, 0);
        ram_write(0x58, wd);
        st = run_at(0x15, MM_X, OUTA, 0);
        v = rd(R_ERR_INFO);
        xil_printf("  MATMUL on engine 0: STATUS=0x%08x ERR_INFO=0x%08x\r\n", st, v);
        check(st == (ST_DONE | ST_ERROR) && v == 0x03000003, "engine 0 -> unsupported op");
        wr(R_CTRL, CTRL_SOFT_RESET);
        st = run_prog(0, 0);
        check(st == ST_DONE && compare(16, 256, 256, op_copy) == 0, "runs again after it");
    }
}
