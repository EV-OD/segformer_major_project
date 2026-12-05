/*
 * real_test.inc: test group 30 of simple_test (phase 5.6), included by
 * seg_accel_test.c after frame_test.inc: SegFormer-B0 on real Cityscapes images.
 *
 * data/real/blob.bin (scripts/eval_real.py --prepare, loaded to RL_BLOB by
 * run_board.tcl): the 141-layer program calibrated on real images, its weights,
 * the CPU input table, 16 RGB tiles (8 images x 2 halves, 512 x 512) and the INT8
 * model's class map of each tile. Per tile: the CPU input step, one start, the
 * class map compared with the INT8 model, then copied to RL_RES (16 KB per tile),
 * which scripts/read_results.tcl reads back for scripts/eval_real.py --evaluate.
 * Without the blob the group is skipped.
 */

#define RL_BLOB   0x60000000UL
#define RL_IN     0x62000000UL           /* im2col'd input of the current tile */
#define RL_RES    0x63000000UL           /* class maps, 16 KB per tile */
#define RL_MAGIC  0x324C5246U            /* "FRL2" */

static void real_test(void)
{
    const u32 *h = (const u32 *)RL_BLOB;
    u32 L, n, i, k, st, cyc, bad, tot_bad = 0, tot_cyc = 0, npx = 128 * 128;
    XTime t0, t1;

    xil_printf("[30] phase 5.6: real Cityscapes images (data/real/blob.bin)\r\n");
    Xil_DCacheInvalidateRange(RL_BLOB, 4096);
    if (h[0] != RL_MAGIC) {
        xil_printf("  skipped: no data at 0x%08x (run_board.tcl ... data/real/blob.bin 0x60000000)\r\n", (u32)RL_BLOB);
        return;
    }
    L = h[2]; n = h[3];
    Xil_DCacheInvalidateRange(RL_BLOB, h[13] + h[14] + 4096);
    for (i = 0; i < L; i++) ram_write(0x40 + i, (const u32 *)(RL_BLOB + h[4]) + 8 * i);
    {
        u32 wd[8] = {0x40, 0, 0, 0, 0, 0, 0, 0};
        ram_write(0x18, wd);
    }
    wr(R_WEIGHT_LO, (u32)(RL_BLOB + h[5])); wr(R_WEIGHT_HI, 0);

    for (i = 0; i < n; i++) {
        const u8 *rgb = (const u8 *)(RL_BLOB + h[9] + i * 512 * 512 * 3);
        const u8 *exp = (const u8 *)(RL_BLOB + h[12] + i * npx);
        const u8 *cm = (const u8 *)(FR_ARENA + h[15]);
        XTime_GetTime(&t0);
        prepare_frame(rgb, (const s8 *)(RL_BLOB + h[8]), 512, 512, (s8 *)RL_IN);
        XTime_GetTime(&t1);
        if (i == 0)
            check(memcmp((const void *)RL_IN, (const void *)(RL_BLOB + h[13]), h[14]) == 0,
                  "tile 0: CPU input = the program's input");
        Xil_DCacheFlushRange(RL_IN, h[14]);
        Xil_DCacheInvalidateRange(FR_ARENA, h[7]);
        st = run_at(0x18, RL_IN, FR_ARENA, 0);
        cyc = rd(R_CYCLES);
        Xil_DCacheInvalidateRange(FR_ARENA + h[15], npx);
        for (k = 0, bad = 0; k < npx; k++) if (cm[k] != exp[k]) bad++;
        memcpy((void *)(RL_RES + i * npx), cm, npx);
        xil_printf("  tile %d (image %d %s): input %d us, frame %d us, STATUS 0x%x, %d of %d pixels differ from the INT8 model\r\n",
                   i, i / 2, (i & 1) ? "right" : "left", (u32)((t1 - t0) / (COUNTS_PER_SECOND / 1000000)),
                   US(cyc), st, bad, npx);
        tot_bad += bad + (st != ST_DONE);
        tot_cyc += US(cyc);
    }
    Xil_DCacheFlushRange(RL_RES, n * npx);
    xil_printf("  %d tiles, mean %d us per 512 x 512 frame; class maps at 0x%08x\r\n", n, tot_cyc / n, (u32)RL_RES);
    check(tot_bad == 0, "every real tile's class map = INT8 model (bit-exact)");
}
