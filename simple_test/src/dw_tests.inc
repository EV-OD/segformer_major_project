/*
 * dw_tests.inc: test group 25 of simple_test (phase 4.3, DWCONV 3 x 3 on
 * engine 1), included by seg_accel_test.c after mm_tests.inc. Random data,
 * checked against the C model below (same integer math as rtl/seg_accel_dw.v
 * and scripts/mm_ref.py dw_ref).
 */

#define DW_X     0x13000000UL
#define DW_W     0x12000000UL       /* WEIGHT_BASE */
#define DW_WRAW  0x14000000UL       /* w[C][9] */
#define DW_YREF  0x15000000UL

static void dw_ref_c(const s8 *x, const s8 *w, const s32 *b, const s16 *m, u32 H, u32 W, u32 C,
                     u32 s, s32 zp, s8 *y)
{
    u32 r, c, ch;
    int dy, dx;
    for (r = 0; r < H; r++)
        for (c = 0; c < W; c++)
            for (ch = 0; ch < C; ch++) {
                s64 acc = b[ch], p;
                for (dy = -1; dy <= 1; dy++)
                    for (dx = -1; dx <= 1; dx++) {
                        int rr = (int)r + dy, cc = (int)c + dx;
                        if (rr < 0 || cc < 0 || rr >= (int)H || cc >= (int)W) continue;
                        acc += (s32)x[(rr * W + cc) * C + ch] * (s32)w[ch * 9 + (dy + 1) * 3 + (dx + 1)];
                    }
                p = acc * m[ch];
                if (s) p = (p + ((s64)1 << (s - 1))) >> s;
                p += zp;
                y[(r * W + c) * C + ch] = (s8)(p > 127 ? 127 : p < -128 ? -128 : p);
            }
}

/* per 16-channel block: 9 tap words, 4 bias words, 2 M words */
static u32 dw_pack(u8 *dst, const s8 *w, const s32 *b, const s16 *m, u32 C)
{
    u32 c0, t, i;
    u8 *p = dst;
    for (c0 = 0; c0 < C; c0 += 16) {
        for (t = 0; t < 9; t++)
            for (i = 0; i < 16; i++) *p++ = (u8)w[(c0 + i) * 9 + t];
        memcpy(p, &b[c0], 64); p += 64;
        memcpy(p, &m[c0], 32); p += 32;
    }
    return (u32)(p - dst);
}

static void dw_desc(u32 wd[8], u8 flags, u16 H, u16 W, u16 C, u16 th, u16 tw, u8 in_pg, u8 out_pg, u8 w_pg,
                    u32 s, s32 zp)
{
    wd[0] = 0x15 | ((u32)flags << 8) | ((u32)H << 16);
    wd[1] = W | ((u32)C << 16);
    wd[2] = C | (((u32)(u8)zp | (s << 8)) << 16);
    wd[3] = th | ((u32)tw << 16);
    wd[4] = C | ((u32)in_pg << 16) | (1U << 20) | ((u32)out_pg << 24) | ((u32)w_pg << 28);
    wd[5] = wd[6] = wd[7] = 0;
}

static void dw_tests(void)
{
    static const struct { const char *name; u16 H, W, C, th, tw; s32 zp; int gelu; } c[] = {
        { "8 x 8 x 16, tiles 4 x 4 (every tile at an image edge)",          8,  8,   16, 4,  4,  5, 0 },
        { "16 x 32 x 128, tiles 8 x 16 (stage-1 like)",                     16, 32,  128, 8, 16, -3, 0 },
        { "12 x 12 x 32, tiles 4 x 3 (halo on all sides)",                  12, 12,   32, 4,  3,  0, 0 },
        { "16 x 16 x 1024, tiles 2 x 2 (stage-4 like)",                     16, 16, 1024, 2,  2,  7, 0 },
        { "64 x 64 x 256, tiles 8 x 8 (stage-2 size)",                      64, 64,  256, 8,  8,  0, 0 },
        { "16 x 32 x 128 pipelined into GELU on engine 0",                  16, 32,  128, 8, 16, -3, 1 },
    };
    s8  *x = (s8 *)DW_X, *w = (s8 *)DW_WRAW, *yref = (s8 *)DW_YREF;
    s32 *b = (s32 *)MM_BIAS;
    s16 *m = (s16 *)MM_M;
    const s8 *y = (const s8 *)OUTA;
    u32 k, i, st, v, wd[8];

    xil_printf("[25] phase 4.3: DWCONV 3 x 3 on engine 1 (random data, C reference)\r\n");
    wr(R_WEIGHT_LO, (u32)DW_W); wr(R_WEIGHT_HI, 0);
    for (k = 0; k < sizeof(c) / sizeof(c[0]); k++) {
        u32 n = (u32)c[k].H * c[k].W * c[k].C, s = 19, wb;
        u64 macs = (u64)n * 9;
        int bad = 0;
        for (i = 0; i < n; i++) x[i] = (s8)rnd8();
        for (i = 0; i < (u32)c[k].C * 9; i++) w[i] = (s8)rnd8();
        for (i = 0; i < c[k].C; i++) {
            b[i] = (s32)(((u32)rnd8() << 8 | rnd8()) % 40000) - 20000;
            m[i] = (s16)((s32)(((u32)rnd8() << 8 | rnd8()) % 6000) - 3000);
        }
        wb = dw_pack((u8 *)DW_W, w, b, m, c[k].C);
        Xil_DCacheFlushRange(DW_X, n);
        Xil_DCacheFlushRange(DW_W, wb);
        dw_ref_c(x, w, b, m, c[k].H, c[k].W, c[k].C, s, c[k].zp, yref);
        if (c[k].gelu)
            for (i = 0; i < n; i++) yref[i] = (s8)gelu_ref[(u8)yref[i]];

        dw_desc(wd, c[k].gelu ? 0x24 : 0x01, c[k].H, c[k].W, c[k].C, c[k].th, c[k].tw, 0, c[k].gelu ? 4 : 8, 12,
                s, c[k].zp);
        ram_write(0x5A, wd);
        if (c[k].gelu) {                            /* GELU, IN_FROM_PAGE | LAST, engine 0, pages 4/5 -> 8/9 */
            wd[0] = 0x11 | (0x09U << 8) | ((u32)c[k].H << 16);
            wd[1] = c[k].W | ((u32)c[k].C << 16);
            wd[2] = c[k].C;
            wd[3] = c[k].th | ((u32)c[k].tw << 16);
            wd[4] = c[k].C | (4U << 16) | (0U << 20) | (8U << 24);
            wd[5] = wd[6] = wd[7] = 0;
            ram_write(0x5B, wd);
        }
        memset(wd, 0, sizeof(wd)); wd[0] = 0x5A;
        ram_write(0x16, wd);

        poison(OUTA, n + 64);
        st = run_at(0x16, DW_X, OUTA, 0);
        Xil_DCacheInvalidateRange(OUTA, n + 64);
        for (i = 0; i < n; i++)
            if (y[i] != yref[i]) { if (bad < 3) xil_printf("    [%d] got %d exp %d\r\n", i, y[i], yref[i]); bad++; }
        if (((const u8 *)OUTA)[n] != 0xA5) bad++;
        v = rd(R_CYCLES);
        xil_printf("  %s: %d cycles (%d us), %d MACs/cycle, engine 1 busy %d, both %d\r\n",
                   c[k].name, v, v / 100, (u32)(macs / v), rd(R_PERF_ENG1), rd(R_PERF_BOTH));
        check(st == ST_DONE && bad == 0, "bit-exact vs the C reference");
    }
}
