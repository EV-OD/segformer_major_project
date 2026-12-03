/*
 * layer_test.inc: test group 24 of simple_test (phase 4.2), included by
 * seg_accel_test.c: one real SegFormer-B0 layer on the accelerator.
 *
 * scripts/export_layer.py quantises stage 1, block 0, Mix-FFN FC1 (32 -> 128,
 * 128 x 128 tokens) of nvidia/segformer-b0-finetuned-cityscapes-512-1024 and
 * writes data/fc1/blob.bin: a header, the INT8 input, the packed weights, the
 * engine's integer result and PyTorch's own output (quantised). run_board.tcl
 * loads the blob to LAYER_BLOB; this group runs ROM program 14 on it and
 * compares the output with both. Without a blob the group is skipped.
 */

#define LAYER_BLOB  0x16000000UL
#define LAYER_OUT   0x17000000UL
#define LAYER_MAGIC 0x53464331U         /* "SFC1" */

static void layer_test(void)
{
    const u32 *h = (const u32 *)LAYER_BLOB;
    u32 H, W, ci, co, n, i, st, cyc, eq = 0, d1 = 0, dmore = 0, bad = 0;
    const s8 *y, *yint, *ytorch;
    u64 macs;

    xil_printf("[24] phase 4.2: real SegFormer-B0 layer (stage 1 FC1), ROM program 14\r\n");
    Xil_DCacheInvalidateRange(LAYER_BLOB, 64);
    if (h[0] != LAYER_MAGIC) {
        xil_printf("  skipped: no layer data at 0x%08x (run_board.tcl ... data/fc1/blob.bin 0x16000000)\r\n",
                   (u32)LAYER_BLOB);
        return;
    }
    H = h[2]; W = h[3]; ci = h[4]; co = h[5];
    n = H * W * co;
    macs = (u64)H * W * ci * co;
    xil_printf("  %d x %d tokens, %d -> %d channels, S %d, %d bytes of weights\r\n", H, W, ci, co, h[8], h[14]);
    check(H == 128 && W == 128 && ci == 32 && co == 128 && h[8] == 23, "blob matches program 14's shape and shift");

    wr(R_WEIGHT_LO, (u32)(LAYER_BLOB + h[11])); wr(R_WEIGHT_HI, 0);
    poison(LAYER_OUT, n + 64);
    st = run_at(14, LAYER_BLOB + h[10], LAYER_OUT, 0);
    cyc = rd(R_CYCLES);
    Xil_DCacheInvalidateRange(LAYER_OUT, n + 64);
    Xil_DCacheInvalidateRange(LAYER_BLOB + h[12], n);
    Xil_DCacheInvalidateRange(LAYER_BLOB + h[13], n);
    y = (const s8 *)LAYER_OUT;
    yint = (const s8 *)(LAYER_BLOB + h[12]);
    ytorch = (const s8 *)(LAYER_BLOB + h[13]);
    for (i = 0; i < n; i++) {
        s32 d = (s32)y[i] - ytorch[i];
        if (y[i] != yint[i]) { if (bad < 3) xil_printf("    [%d] got %d exp %d\r\n", i, y[i], yint[i]); bad++; }
        if (d == 0) eq++; else if (d == 1 || d == -1) d1++; else dmore++;
    }
    xil_printf("  %d cycles (%d us), %d MACs/cycle (%d.%d GMAC/s), STATUS 0x%x\r\n", cyc, cyc / 100,
               (u32)(macs / cyc), (u32)(macs / cyc / 10), (u32)(macs / cyc % 10), st);
    xil_printf("  vs the integer reference: %d of %d bytes differ\r\n", bad, n);
    xil_printf("  vs PyTorch (float output, quantised): %d equal, %d off by 1 LSB, %d off by more\r\n", eq, d1, dmore);
    check(st == ST_DONE && bad == 0, "bit-exact vs the integer reference (scripts/mm_ref.py)");
    check(st == ST_DONE && dmore == 0, "within 1 LSB of PyTorch everywhere");
}
