/*
 * layer_test.inc: test group 24 of simple_test (phases 4.2, 4.3), included by
 * seg_accel_test.c: real SegFormer-B0 layers on the accelerator.
 *
 * scripts/export_layer.py quantises stage 1, block 0, Mix-FFN FC1 (32 -> 128,
 * 128 x 128 tokens) of nvidia/segformer-b0-finetuned-cityscapes-512-1024 and
 * the depthwise 3 x 3 conv after it (blob version 2, phase 4.3), and writes
 * data/fc1/blob.bin: a header, the INT8 input, the packed weights, the engine's
 * integer results and PyTorch's own outputs (quantised). run_board.tcl loads the
 * blob to LAYER_BLOB; this group runs ROM program 14 (FC1, then DWCONV through
 * DDR) and compares both outputs with the integer model and with PyTorch.
 * Without a blob the group is skipped.
 */

#define LAYER_BLOB  0x16000000UL
#define LAYER_OUT   0x17000000UL       /* FC1 result; DWCONV result at + 2 MB */
#define LAYER_OUT2  (LAYER_OUT + 0x200000UL)
#define LAYER_MAGIC 0x53464331U         /* "SFC1" */

/* board output vs the integer model (must be equal) and vs PyTorch (histogram) */
static void layer_cmp(const char *name, const s8 *y, const s8 *yint, const s8 *ytorch, u32 n, u32 max_lsb)
{
    u32 i, eq = 0, d1 = 0, d2 = 0, dmore = 0, bad = 0;
    for (i = 0; i < n; i++) {
        s32 d = (s32)y[i] - ytorch[i];
        if (y[i] != yint[i]) { if (bad < 3) xil_printf("    [%d] got %d exp %d\r\n", i, y[i], yint[i]); bad++; }
        if (d < 0) d = -d;
        if (d == 0) eq++; else if (d == 1) d1++; else if (d == 2) d2++; else dmore++;
    }
    xil_printf("  %s vs the integer reference: %d of %d bytes differ\r\n", name, bad, n);
    xil_printf("  %s vs PyTorch (quantised): %d equal, %d off by 1, %d off by 2, %d off by more\r\n",
               name, eq, d1, d2, dmore);
    check(bad == 0, "bit-exact vs the integer reference (scripts/mm_ref.py)");
    check(dmore == 0 && (max_lsb >= 2 || d2 == 0),
          max_lsb >= 2 ? "within 2 LSB of PyTorch everywhere" : "within 1 LSB of PyTorch everywhere");
}

static void layer_test(void)
{
    const u32 *h = (const u32 *)LAYER_BLOB;
    u32 H, W, ci, co, n, st, cyc, cyc_fc1 = 0;
    int dw;
    u64 macs;

    xil_printf("[24] phase 4.2 / 4.3: real SegFormer-B0 layers (stage 1 FC1 -> DWCONV), ROM program 14\r\n");
    Xil_DCacheInvalidateRange(LAYER_BLOB, 128);
    if (h[0] != LAYER_MAGIC) {
        xil_printf("  skipped: no layer data at 0x%08x (run_board.tcl ... data/fc1/blob.bin 0x16000000)\r\n",
                   (u32)LAYER_BLOB);
        return;
    }
    H = h[2]; W = h[3]; ci = h[4]; co = h[5];
    n = H * W * co;
    macs = (u64)H * W * ci * co;
    dw = h[1] >= 2;                                 /* blob version 2: with the DWCONV layer */
    xil_printf("  %d x %d tokens, FC1 %d -> %d channels, S %d\r\n", H, W, ci, co, h[8]);
    check(H == 128 && W == 128 && ci == 32 && co == 128 && h[8] == 23, "blob matches program 14's shape and shift");
    if (dw) {
        xil_printf("  + DWCONV 3 x 3 on %d channels, S %d, weights at WEIGHT_BASE + %d\r\n", co, h[15], h[18]);
        check(h[15] == 21 && h[18] == 0x2000, "blob matches program 14's DWCONV (S 21, w_off 8 KB)");
    }
    wr(R_WEIGHT_LO, (u32)(LAYER_BLOB + h[11])); wr(R_WEIGHT_HI, 0);

    if (dw) {                                       /* FC1 alone (STOP_AT 1), for its time */
        run_at(14, LAYER_BLOB + h[10], LAYER_OUT, 1);
        cyc_fc1 = rd(R_CYCLES);
    }
    poison(LAYER_OUT, n + 64);
    if (dw) poison(LAYER_OUT2, n + 64);
    st = run_at(14, LAYER_BLOB + h[10], LAYER_OUT, 0);
    cyc = rd(R_CYCLES);
    Xil_DCacheInvalidateRange(LAYER_OUT, n + 64);
    Xil_DCacheInvalidateRange(LAYER_OUT2, n + 64);
    Xil_DCacheInvalidateRange(LAYER_BLOB + h[12], n);
    Xil_DCacheInvalidateRange(LAYER_BLOB + h[13], n);
    check(st == ST_DONE, "program 14 done, no error");
    if (!dw) cyc_fc1 = cyc;
    xil_printf("  FC1: %d cycles (%d us), %d MACs/cycle (%d.%d GMAC/s)\r\n", cyc_fc1, cyc_fc1 / 100,
               (u32)(macs / cyc_fc1), (u32)(macs / cyc_fc1 / 10), (u32)(macs / cyc_fc1 % 10));
    layer_cmp("FC1", (const s8 *)LAYER_OUT, (const s8 *)(LAYER_BLOB + h[12]), (const s8 *)(LAYER_BLOB + h[13]), n, 1);
    if (dw) {
        u32 c2 = cyc - cyc_fc1;
        u64 m2 = (u64)H * W * co * 9;
        Xil_DCacheInvalidateRange(LAYER_BLOB + h[16], n);
        Xil_DCacheInvalidateRange(LAYER_BLOB + h[17], n);
        xil_printf("  DWCONV: %d cycles (%d us), %d MACs/cycle; both layers %d cycles (%d us)\r\n",
                   c2, c2 / 100, (u32)(m2 / c2), cyc, cyc / 100);
        layer_cmp("DWCONV", (const s8 *)LAYER_OUT2, (const s8 *)(LAYER_BLOB + h[16]),
                  (const s8 *)(LAYER_BLOB + h[17]), n, 2);
    }
}
