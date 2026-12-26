/*
 * demo_server.inc: the board side of the selfie demo (gui/selfie_app.py), included
 * by seg_accel_test.c after power_test.inc. Not a test group.
 *
 * When run_board.tcl loads data/demo/mailbox.bin (magic "SRVR") to SV_MBOX, main()
 * runs demo_server() instead of the tests. It loads the program of data/demo/blob.bin
 * (data/real/blob.bin without its tiles: descriptors, weights, CPU input table) from
 * RL_BLOB once, then serves images that the PC posts over JTAG (scripts/demo_board.tcl):
 *   PC:    512 x 512 RGB to SV_RGB, then the request number to word 1
 *   board: CPU input step, one start, the 128 x 128 class map to SV_CMAP, the numbers
 *          below into words 16.., then the request number to word 17
 * The PC writes only the first cache line of the mailbox, the board only the second,
 * so a cache-line flush on one side never overwrites the other side's words.
 * Power: INA260 on the K26 SOM's 5 V supply (power_test.inc), sampled while waiting
 * (idle), between the rows of the input step and while the accelerator runs.
 */

#define SV_MBOX   0x64000000UL
#define SV_RGB    0x64100000UL           /* 512 x 512 x 3 bytes from the PC */
#define SV_CMAP   0x64200000UL           /* 128 x 128 class map for the PC */
#define SV_MAGIC  0x52565253U            /* "SRVR" */

/* mailbox words written by the board */
enum { SV_STATE = 16, SV_DONE, SV_PREP_US, SV_CYC, SV_ST, SV_IDLE_MW, SV_PREP_MW, SV_RUN_MW,
       SV_NSAMP, SV_INA, SV_SERVED, SV_LAYERS, SV_END };

static volatile u32 *const sv = (volatile u32 *)SV_MBOX;

static void sv_flush(void) { Xil_DCacheFlushRange(SV_MBOX + 64, 64); }

static void demo_server(void)
{
    const u32 *h = (const u32 *)RL_BLOB;
    const u8 *cm = (const u8 *)(FR_ARENA + h[15]);
    u32 L, i, r, n, have_ina, served = 0, idle_n = 0;
    u64 sum, idle_sum = 0, t_prep;
    XTime a, b;

    xil_printf("\r\n=== SegFormer accelerator: selfie demo server ===\r\n");
    for (i = SV_STATE; i < SV_END; i++) sv[i] = 0;
    sv_flush();
    Xil_DCacheInvalidateRange(RL_BLOB, 4096);
    if (h[0] != RL_MAGIC) {
        xil_printf("  no program at 0x%08x (data/demo/blob.bin)\r\n", (u32)RL_BLOB);
        sv[SV_STATE] = 3;
        sv_flush();
        for (;;) ;
    }
    L = h[2];
    Xil_DCacheInvalidateRange(RL_BLOB, h[8] + 768 + 4096);
    for (i = 0; i < L; i++) ram_write(0x40 + i, (const u32 *)(RL_BLOB + h[4]) + 8 * i);
    {
        u32 wd[8] = {0x40, 0, 0, 0, 0, 0, 0, 0};
        ram_write(0x18, wd);
    }
    wr(R_WEIGHT_LO, (u32)(RL_BLOB + h[5])); wr(R_WEIGHT_HI, 0);

    have_ina = 0;
    {
        XIicPs_Config *cfg = XIicPs_LookupConfig(XPAR_XIICPS_0_BASEADDR);
        if (cfg && XIicPs_CfgInitialize(&iic, cfg, cfg->BaseAddress) == XST_SUCCESS) {
            XIicPs_SetSClk(&iic, 100000);
            have_ina = find_ina();
        }
    }
    sv[SV_INA] = have_ina;
    sv[SV_IDLE_MW] = have_ina ? power_idle(2000) : 0;
    sv[SV_LAYERS] = L;
    sv[SV_STATE] = 1;
    sv_flush();
    xil_printf("  %d layers loaded, INA260 %s, idle %d mW; waiting for images\r\n",
               L, have_ina ? "found" : "not found", sv[SV_IDLE_MW]);

    for (;;) {
        Xil_DCacheInvalidateRange(SV_MBOX, 64);
        if (sv[0] != SV_MAGIC || sv[1] == sv[SV_DONE]) {
            if (have_ina) { idle_sum += ina_mw(); idle_n++; }
            else for (i = 0; i < 100000; i++) ;
            continue;
        }
        sv[SV_STATE] = 2;
        if (idle_n >= 50) sv[SV_IDLE_MW] = (u32)(idle_sum / idle_n);
        idle_sum = 0; idle_n = 0;
        sv_flush();

        /* CPU input step, a power sample after every 8 output rows (not in the time) */
        Xil_DCacheInvalidateRange(SV_RGB, 512 * 512 * 3);
        sum = 0; n = 0; t_prep = 0;
        for (r = 0; r < 128; r += 8) {
            XTime_GetTime(&a);
            prepare_rows((const u8 *)SV_RGB, (const s8 *)(RL_BLOB + h[8]), 512, 512, (s8 *)RL_IN, r, r + 8);
            XTime_GetTime(&b);
            t_prep += b - a;
            if (have_ina) { sum += ina_mw(); n++; }
        }
        sv[SV_PREP_US] = (u32)(t_prep / (COUNTS_PER_SECOND / 1000000));
        sv[SV_PREP_MW] = n ? (u32)(sum / n) : 0;
        Xil_DCacheFlushRange(RL_IN, h[14]);

        /* one start; power sampled while STATUS says busy */
        Xil_DCacheInvalidateRange(FR_ARENA, h[7]);
        wr(R_FRAME_LO, (u32)RL_IN); wr(R_FRAME_HI, 0);
        wr(R_OUT_LO, (u32)FR_ARENA); wr(R_OUT_HI, 0);
        wr(R_PROG_SEL, 0x18); wr(R_STOP_AT, 0);
        wr(R_IRQ_STATUS, 1); wr(R_IRQ_EN, 0);
        wr(R_CTRL, CTRL_START);
        while (!(rd(R_STATUS) & (ST_BUSY | ST_DONE))) ;
        sum = 0; n = 0;
        for (i = 0; i < TIMEOUT && (rd(R_STATUS) & ST_BUSY); i++)
            if (have_ina) { sum += ina_mw(); n++; }
        sv[SV_ST] = rd(R_STATUS);
        sv[SV_CYC] = rd(R_CYCLES);
        sv[SV_RUN_MW] = n ? (u32)(sum / n) : 0;
        sv[SV_NSAMP] = n;

        Xil_DCacheInvalidateRange(FR_ARENA + h[15], 128 * 128);
        memcpy((void *)SV_CMAP, cm, 128 * 128);
        Xil_DCacheFlushRange(SV_CMAP, 128 * 128);
        served++;
        sv[SV_SERVED] = served;
        sv[SV_STATE] = 1;
        sv[SV_DONE] = sv[1];
        sv_flush();
        xil_printf("  image %d: input step %d us, accelerator %d us, STATUS 0x%x, SOM %d / %d / %d mW (idle / input / run)\r\n",
                   served, sv[SV_PREP_US], US(sv[SV_CYC]), sv[SV_ST], sv[SV_IDLE_MW], sv[SV_PREP_MW], sv[SV_RUN_MW]);
    }
}
