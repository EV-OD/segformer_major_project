/*
 * p52_tests.inc: test group 26 of simple_test (phase 5.2), included by
 * seg_accel_test.c: LAYERNORM (op 0x16) and LUT (op 0x17) on engine 0.
 *
 * Cases come from scripts/p52_vectors.py --board (data/p52/blob.bin, loaded to
 * P52_BLOB by run_board.tcl): LayerNorm on random data with C = 32 / 160 / 256 /
 * 16, a random table, SegFormer-B0 stage-1 block-0 ln1 and GELU on all
 * 128 x 128 tokens, and ln2 (engine 0) pipelined into FC1 (engine 1). Each case's
 * descriptors are written into the descriptor RAM (words 0x70.., program 0x18)
 * and its output is compared byte for byte with scripts/int_ops.py. Then a
 * LAYERNORM sent to engine 1 must fail with an engine error.
 * Without the blob the group is skipped.
 */

#define P52_BLOB  0x18000000UL
#define P52_OUT   0x19000000UL
#define P52_MAGIC 0x32355053U           /* "SP52" */

static u32 p52_run(const u32 *e, u32 *bad_out)
{
    const u32 *d = (const u32 *)(P52_BLOB + e[2]);
    const u8 *y = (const u8 *)(P52_OUT), *ye = (const u8 *)(P52_BLOB + e[5]);
    u32 k, i, ny = e[8], bad = 0, st, wd[8] = {0x70, 0, 0, 0, 0, 0, 0, 0};

    for (k = 0; k < e[1]; k++) ram_write(0x70 + k, d + 8 * k);
    ram_write(0x18, wd);
    wr(R_WEIGHT_LO, (u32)(P52_BLOB + e[4])); wr(R_WEIGHT_HI, 0);
    poison(P52_OUT, ny + 64);
    st = run_at(0x18, P52_BLOB + e[3], P52_OUT, 0);
    Xil_DCacheInvalidateRange(P52_OUT, ny + 64);
    for (i = 0; i < ny; i++)
        if (y[i] != ye[i]) {
            if (bad < 3) xil_printf("    byte %d: got %d exp %d\r\n", i, (s8)y[i], (s8)ye[i]);
            bad++;
        }
    for (i = ny; i < ny + 64; i++) if (y[i] != 0xA5) bad++;
    *bad_out = bad;
    return st;
}

static void p52_tests(void)
{
    const u32 *h = (const u32 *)P52_BLOB;
    u32 c, st, bad, cyc, v;

    xil_printf("[26] phase 5.2: LAYERNORM and LUT on engine 0 (data/p52/blob.bin)\r\n");
    Xil_DCacheInvalidateRange(P52_BLOB, 8 * 1024 * 1024 + 4096);
    if (h[0] != P52_MAGIC) {
        xil_printf("  skipped: no data at 0x%08x (run_board.tcl ... data/p52/blob.bin 0x18000000)\r\n",
                   (u32)P52_BLOB);
        return;
    }
    for (c = 0; c < h[2]; c++) {
        const u32 *e = h + 4 + 16 * c;    /* letter, n_desc, off_d, off_x, off_w, off_y, bytes x / w / y */
        st = p52_run(e, &bad);
        cyc = rd(R_CYCLES);
        xil_printf("  case %c: %d KB in, %d KB out, %d cycles (%d us, %d MB/s in), engine 0 %d, engine 1 %d, both %d\r\n",
                   (char)e[0], e[6] / 1024, e[8] / 1024, cyc, US(cyc), MBPS(e[6], cyc),
                   rd(R_PERF_ENG0), rd(R_PERF_ENG1), rd(R_PERF_BOTH));
        if (bad) xil_printf("    %d bytes wrong, STATUS 0x%08x ERR_INFO 0x%08x\r\n", bad, st, rd(R_ERR_INFO));
        check(st == ST_DONE && bad == 0, "bit-exact vs scripts/int_ops.py");
    }

    /* case a's LAYERNORM sent to engine 1 (no LayerNorm unit there) */
    {
        const u32 *e = h + 4;
        u32 wd[8], k;
        for (k = 0; k < 8; k++) wd[k] = ((const u32 *)(P52_BLOB + e[2]))[k];
        wd[4] |= 1U << 20;                                  /* engine field [151:148] = 1 */
        ram_write(0x70, wd);
        memset(wd, 0, sizeof(wd)); wd[0] = 0x70;
        ram_write(0x18, wd);
        st = run_at(0x18, P52_BLOB + e[3], P52_OUT, 0);
        v = rd(R_ERR_INFO);
        xil_printf("  LAYERNORM on engine 1: STATUS=0x%08x ERR_INFO=0x%08x\r\n", st, v);
        check(st == (ST_DONE | ST_ERROR) && v == 0x03000003, "engine 1 -> unsupported op");
        wr(R_CTRL, CTRL_SOFT_RESET);
        st = p52_run(e, &bad);
        check(st == ST_DONE && bad == 0, "case a again after it, bit-exact");
    }
}
