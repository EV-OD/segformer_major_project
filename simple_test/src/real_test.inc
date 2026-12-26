/*
 * real_test.inc: test group 30 of simple_test (phase 5.6), included by
 * seg_accel_test.c after frame_test.inc: SegFormer-B0 on real Cityscapes images.
 *
 * data/real/blob.bin (scripts/eval_real.py --prepare, loaded to RL_BLOB by
 * run_board.tcl): the frame program calibrated on real images, its weights,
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

    /* phase 6.4: streaming. Two input buffers: the CPU prepares tile i + 1 while the
     * accelerator runs tile i; wall time from the first pixel to the last class map */
    {
        u32 us, wait_us = 0, prep_us = 0, reps = 2, N = n * reps;
        XTime a, b;
        tot_bad = 0;
        XTime_GetTime(&t0);
        for (i = 0; i <= N; i++) {
            s8 *in = (s8 *)(RL_IN + (i & 1) * 0x400000UL);
            if (i < N) {                                    /* input of tile i */
                XTime_GetTime(&a);
                prepare_frame((const u8 *)(RL_BLOB + h[9] + (i % n) * 512 * 512 * 3),
                              (const s8 *)(RL_BLOB + h[8]), 512, 512, in);
                Xil_DCacheFlushRange((UINTPTR)in, h[14]);
                XTime_GetTime(&b);
                prep_us += (u32)((b - a) / (COUNTS_PER_SECOND / 1000000));
            }
            if (i > 0) {                                    /* wait for tile i - 1 */
                XTime_GetTime(&a);
                while (rd(R_STATUS) & ST_BUSY) ;
                XTime_GetTime(&b);
                wait_us += (u32)((b - a) / (COUNTS_PER_SECOND / 1000000));
                if (rd(R_STATUS) != ST_DONE) tot_bad++;
            }
            if (i < N) {
                wr(R_FRAME_LO, (u32)(UINTPTR)in); wr(R_FRAME_HI, 0);
                wr(R_OUT_LO, (u32)FR_ARENA); wr(R_OUT_HI, 0);
                wr(R_PROG_SEL, 0x18); wr(R_STOP_AT, 0); wr(R_IRQ_EN, 0);
                wr(R_CTRL, CTRL_START);
                while (!(rd(R_STATUS) & (ST_BUSY | ST_DONE))) ;
            }
            if (i > 0) {                                    /* class map of tile i - 1: read while tile i runs, */
                const u8 *cm = (const u8 *)(FR_ARENA + h[15]);   /* whose last layer overwrites it (phase 8.3) */
                Xil_DCacheInvalidateRange((UINTPTR)cm, npx);
                memcpy((void *)(RL_RES + ((i - 1) % n) * npx), cm, npx);
            }
        }
        XTime_GetTime(&t1);
        us = (u32)((t1 - t0) / (COUNTS_PER_SECOND / 1000000));
        for (i = 0; i < n; i++)
            if (memcmp((const void *)(RL_RES + i * npx), (const void *)(RL_BLOB + h[12] + i * npx), npx)) tot_bad++;
        Xil_DCacheFlushRange(RL_RES, n * npx);
        xil_printf("  streaming: %d frames in %d us = %d us per frame, %d.%d FPS end to end (CPU input %d us, waiting %d us per frame)\r\n",
                   N, us, us / N, (u32)((u64)N * 1000000 / us), (u32)((u64)N * 10000000 / us) % 10,
                   prep_us / N, wait_us / N);
        check(tot_bad == 0, "streaming class maps = INT8 model (bit-exact)");
    }
}
