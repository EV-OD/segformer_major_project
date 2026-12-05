/*
 * frame_test.inc: test group 29 of simple_test (phase 5.5), included by
 * seg_accel_test.c: a whole SegFormer-B0 frame (512 x 512) from one start.
 *
 * data/frame/blob.bin (scripts/seg_program.py --board, loaded to FR_BLOB by
 * run_board.tcl) holds the program (141 descriptors), the weights, the RGB test
 * image, the CPU input table, a CRC32 per layer output and the expected class map.
 *   1  CPU input step: x = qtab[c][rgb], im2col 7 x 7 / 4, padding 3 (K = 147 + 13)
 *      into FR_IN; must equal the program's input byte for byte
 *   2  descriptors into the descriptor RAM (words 0x40.., directory 0x18), one start,
 *      FRAME = FR_IN, OUT = FR_ARENA (every layer output at its own offset)
 *   3  CRC32 of every layer output vs the INT8 reference; class map vs reference
 *   4  per-layer cycles: the program again with STOP_AT = 1 .. layers
 * Without the blob the group is skipped.
 */

#define FR_BLOB   0x50000000UL           /* clear of group 19 (0x3000_0FF0, 0x4000_0010) */
#define FR_IN     0x51000000UL           /* im2col'd input, 2.5 MB */
#define FR_ARENA  0x54000000UL           /* layer outputs, ~80 MB */
#define FR_MAGIC  0x4D525046U            /* "FPRM" */

static u32 crc_tab[256];

static u32 crc32(const u8 *p, u32 n)
{
    u32 c = 0xFFFFFFFFU, i;
    for (i = 0; i < n; i++) c = crc_tab[(c ^ p[i]) & 0xFF] ^ (c >> 8);
    return c ^ 0xFFFFFFFFU;
}

static void crc_init(void)
{
    u32 i, k, c;
    for (i = 0; i < 256; i++) {
        for (c = i, k = 0; k < 8; k++) c = (c & 1) ? 0xEDB88320U ^ (c >> 1) : c >> 1;
        crc_tab[i] = c;
    }
}

/* CPU input step of the program (scripts/seg_program.py cpu_frame), output rows oy0 .. oy1-1 */
static void prepare_rows(const u8 *rgb, const s8 *qtab, u32 H, u32 W, s8 *out, u32 oy0, u32 oy1)
{
    u32 oy, ox, ky, kx, c, Wo = W / 4;
    for (oy = oy0; oy < oy1; oy++)
        for (ox = 0; ox < Wo; ox++) {
            s8 *t = out + (oy * Wo + ox) * 160;
            for (ky = 0; ky < 7; ky++) {
                s32 iy = (s32)(4 * oy + ky) - 3;
                for (kx = 0; kx < 7; kx++) {
                    s32 ix = (s32)(4 * ox + kx) - 3;
                    int in = iy >= 0 && iy < (s32)H && ix >= 0 && ix < (s32)W;
                    for (c = 0; c < 3; c++)
                        *t++ = in ? qtab[c * 256 + rgb[((u32)iy * W + (u32)ix) * 3 + c]] : 0;
                }
            }
            memset(t, 0, 13);
        }
}

static void prepare_frame(const u8 *rgb, const s8 *qtab, u32 H, u32 W, s8 *out)
{
    prepare_rows(rgb, qtab, H, W, out, 0, H / 4);
}

static u32 frame_run(u32 stop_at)
{
    return run_at(0x18, FR_IN, FR_ARENA, stop_at);
}

static void frame_test(void)
{
    const u32 *h = (const u32 *)FR_BLOB;
    u32 L, i, st, cyc, bad = 0, first = 0, nfr, H, W, prev;
    const u32 *tab;
    const u8 *cmap_exp, *cmap;
    u32 hist[32];
    XTime t0, t1;

    xil_printf("[29] phase 5.5: a whole SegFormer-B0 frame from one start (data/frame/blob.bin)\r\n");
    Xil_DCacheInvalidateRange(FR_BLOB, 4096);
    if (h[0] != FR_MAGIC) {
        xil_printf("  skipped: no data at 0x%08x (run_board.tcl ... data/frame/blob.bin 0x50000000)\r\n", (u32)FR_BLOB);
        return;
    }
    L = h[2]; nfr = h[7]; H = h[11]; W = h[12];
    Xil_DCacheInvalidateRange(FR_BLOB, h[15] + 65536);
    crc_init();

    /* 1: CPU input step */
    XTime_GetTime(&t0);
    prepare_frame((const u8 *)(FR_BLOB + h[10]), (const s8 *)(FR_BLOB + h[13]), H, W, (s8 *)FR_IN);
    XTime_GetTime(&t1);
    xil_printf("  CPU input step (quantise + im2col 7x7/4) on %d x %d RGB: %d us\r\n", H, W,
               (u32)((t1 - t0) / (COUNTS_PER_SECOND / 1000000)));
    check(memcmp((const void *)FR_IN, (const void *)(FR_BLOB + h[5]), nfr) == 0,
          "CPU input = the program's input (byte for byte)");
    Xil_DCacheFlushRange(FR_IN, nfr);

    /* 2: program into the descriptor RAM, one start */
    for (i = 0; i < L; i++) ram_write(0x40 + i, (const u32 *)(FR_BLOB + h[4]) + 8 * i);
    {
        u32 wd[8] = {0x40, 0, 0, 0, 0, 0, 0, 0};
        ram_write(0x18, wd);
    }
    wr(R_WEIGHT_LO, (u32)(FR_BLOB + h[6])); wr(R_WEIGHT_HI, 0);
    Xil_DCacheInvalidateRange(FR_ARENA, h[9]);
    st = frame_run(0);
    cyc = rd(R_CYCLES);
    xil_printf("  frame: %d layers, STATUS 0x%08x, %d cycles = %d us (%d.%d FPS), engine 0 %d, engine 1 %d, both %d\r\n",
               L, st, cyc, US(cyc), 1000000 / US(cyc), (10000000 / US(cyc)) % 10,
               rd(R_PERF_ENG0), rd(R_PERF_ENG1), rd(R_PERF_BOTH));
    if (st != ST_DONE) xil_printf("  ERR_INFO 0x%08x, CUR_LAYER %d\r\n", rd(R_ERR_INFO), rd(R_CUR_LAYER));
    check(st == ST_DONE, "frame done, no error");

    /* 3: every layer output vs the reference */
    Xil_DCacheInvalidateRange(FR_ARENA, h[9]);
    tab = (const u32 *)(FR_BLOB + h[14]);
    for (i = 0; i < L; i++) {
        u32 c = crc32((const u8 *)(FR_ARENA + tab[4 * i]), tab[4 * i + 1]);
        if (c != tab[4 * i + 2]) {
            if (!first) first = tab[4 * i + 3];
            if (bad < 5) xil_printf("    layer %d: CRC 0x%08x, expected 0x%08x\r\n", tab[4 * i + 3], c, tab[4 * i + 2]);
            bad++;
        }
    }
    xil_printf("  layer outputs: %d of %d match the INT8 reference%s", L - bad, L, bad ? "" : "\r\n");
    if (bad) xil_printf(" (first wrong: layer %d)\r\n", first);
    check(bad == 0, "every layer bit-exact (CRC32)");
    cmap = (const u8 *)(FR_ARENA + tab[4 * (L - 1)]);
    cmap_exp = (const u8 *)(FR_BLOB + h[15]);
    memset(hist, 0, sizeof(hist));
    for (i = 0, bad = 0; i < (H / 4) * (W / 4); i++) {
        if (cmap[i] != cmap_exp[i]) bad++;
        hist[cmap[i] & 31]++;
    }
    xil_printf("  class map %d x %d: %d pixels differ; classes:", H / 4, W / 4, bad);
    for (i = 0; i < 19; i++) if (hist[i]) xil_printf(" %d:%d", i, hist[i]);
    xil_printf("\r\n");
    check(bad == 0, "class map = INT8 reference");

    /* 4: per-layer cycles (STOP_AT n stops after layer n) */
    xil_printf("  per-layer cycles (layer cycles):\r\n");
    for (i = 1, prev = 0; i <= L; i++) {
        st = frame_run(i);
        cyc = rd(R_CYCLES);
        xil_printf("  L %d %d\r\n", i, cyc - prev);
        prev = cyc;
    }
}
