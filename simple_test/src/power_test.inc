/*
 * power_test.inc: test group 31 of simple_test (phase 5.7), included by
 * seg_accel_test.c after real_test.inc: board power while idle, during the CPU
 * input step and during accelerator frames.
 *
 * A TI INA260 on PS I2C1 (address 0x40 on the KR260) monitors the K26 SOM's 5 V
 * supply (PS, PL and DDR; measured 5.07 V). It is found by scanning PS I2C1 (MIO 24/25)
 * with one-byte reads (harmless for any device; a TCA9548 mux, if present, gets
 * each channel tried). INA260 registers: 0x01 current (1.25 mA / LSB), 0x02 bus
 * voltage (1.25 mV / LSB), 0x03 power (10 mW / LSB), 0xFE manufacturer 0x5449,
 * 0xFF die 0x2270. Needs the program of group 30 (data/real/blob.bin) in place.
 */

#include "xiicps.h"

static XIicPs iic;
static u8 ina_addr;

static int i2c_read(u8 addr, u8 *b, int n)
{
    while (XIicPs_BusIsBusy(&iic)) ;
    return XIicPs_MasterRecvPolled(&iic, b, n, addr);
}

static int i2c_write(u8 addr, u8 *b, int n)
{
    while (XIicPs_BusIsBusy(&iic)) ;
    return XIicPs_MasterSendPolled(&iic, b, n, addr);
}

static int ina_reg(u8 reg, u16 *v)
{
    u8 b[2];
    if (i2c_write(ina_addr, &reg, 1) != XST_SUCCESS) return -1;
    if (i2c_read(ina_addr, b, 2) != XST_SUCCESS) return -1;
    *v = ((u16)b[0] << 8) | b[1];
    return 0;
}

static u32 ina_mw(void)                   /* board input power, mW */
{
    u16 v = 0;
    return ina_reg(0x03, &v) ? 0 : (u32)v * 10;
}

static int ina_probe(u8 a)
{
    u16 m = 0, d = 0;
    ina_addr = a;
    return ina_reg(0xFE, &m) == 0 && ina_reg(0xFF, &d) == 0 && m == 0x5449 && (d >> 4) == 0x227;
}

static int find_ina(void)
{
    u8 a, b, found[16], nf = 0, ch;
    for (a = 0x08; a < 0x78; a++)
        if (i2c_read(a, &b, 1) == XST_SUCCESS && nf < 16) found[nf++] = a;
    xil_printf("  I2C1 devices:");
    for (b = 0; b < nf; b++) xil_printf(" 0x%02x", found[b]);
    xil_printf("\r\n");
    for (b = 0; b < nf; b++) if (ina_probe(found[b])) return 1;
    for (b = 0; b < nf; b++)                              /* behind a TCA9548 mux? */
        if (found[b] >= 0x70 && found[b] <= 0x77)
            for (ch = 0; ch < 8; ch++) {
                u8 m = 1U << ch;
                if (i2c_write(found[b], &m, 1) != XST_SUCCESS) continue;
                for (a = 0x40; a <= 0x4F; a++)
                    if (i2c_read(a, &m, 1) == XST_SUCCESS && ina_probe(a)) {
                        xil_printf("  INA260 at 0x%02x behind mux 0x%02x channel %d\r\n", a, found[b], ch);
                        return 1;
                    }
            }
    return 0;
}

/* average power over ms milliseconds of CPU polling */
static u32 power_idle(u32 ms)
{
    XTime t0, t;
    u64 sum = 0;
    u32 n = 0;
    XTime_GetTime(&t0);
    do { sum += ina_mw(); n++; XTime_GetTime(&t); } while ((t - t0) < (XTime)ms * (COUNTS_PER_SECOND / 1000));
    return n ? (u32)(sum / n) : 0;
}

static void power_test(void)
{
    const u32 *h = (const u32 *)RL_BLOB;
    XIicPs_Config *cfg;
    u32 p_idle, p_cpu, p_acc, i, k, n, busy_us = 0;
    u64 sum;
    XTime t0, t1;

    xil_printf("[31] phase 5.7: SOM power (INA260 on the K26 5 V supply)\r\n");
    if (h[0] != RL_MAGIC) { xil_printf("  skipped: needs data/real/blob.bin (group 30)\r\n"); return; }
    cfg = XIicPs_LookupConfig(XPAR_XIICPS_0_BASEADDR);
    if (!cfg || XIicPs_CfgInitialize(&iic, cfg, cfg->BaseAddress) != XST_SUCCESS) {
        xil_printf("  skipped: I2C1 init failed\r\n");
        return;
    }
    XIicPs_SetSClk(&iic, 100000);
    if (!find_ina()) { xil_printf("  skipped: no INA260 found\r\n"); return; }
    {
        u16 v = 0, c = 0;
        ina_reg(0x02, &v); ina_reg(0x01, &c);
        xil_printf("  INA260 at 0x%02x: %d mV, %d mA, %d mW\r\n", ina_addr, (u32)v * 125 / 100, (u32)c * 125 / 100, ina_mw());
    }

    /* 1: idle (PL configured, accelerator idle, A53 polling the sensor) */
    p_idle = power_idle(3000);

    /* 2: CPU input step (quantise + im2col), a power sample between output rows */
    sum = 0; n = 0;
    XTime_GetTime(&t0);
    for (k = 0; k < 3; k++)
        for (i = 0; i < 128; i += 8) {
            prepare_rows((const u8 *)(RL_BLOB + h[9]), (const s8 *)(RL_BLOB + h[8]), 512, 512,
                         (s8 *)(RL_IN + 0x400000), i, i + 8);
            sum += ina_mw(); n++;
        }
    XTime_GetTime(&t1);
    p_cpu = (u32)(sum / n);

    /* 3: accelerator frames back to back (A53 polls STATUS and the sensor) */
    sum = 0; n = 0;
    for (k = 0; k < 10; k++) {
        wr(R_FRAME_LO, (u32)RL_IN); wr(R_FRAME_HI, 0);
        wr(R_OUT_LO, (u32)FR_ARENA); wr(R_OUT_HI, 0);
        wr(R_PROG_SEL, 0x18); wr(R_STOP_AT, 0); wr(R_IRQ_EN, 0);
        wr(R_CTRL, CTRL_START);
        while (!(rd(R_STATUS) & ST_BUSY) && !(rd(R_STATUS) & ST_DONE)) ;
        while (rd(R_STATUS) & ST_BUSY) { sum += ina_mw(); n++; }
        busy_us += US(rd(R_CYCLES));
    }
    p_acc = n ? (u32)(sum / n) : 0;

    xil_printf("  idle (PL loaded, accelerator idle):        %d mW\r\n", p_idle);
    xil_printf("  CPU input step (A53, %d us per run with the sensor reads):  %d mW  (+%d over idle)\r\n",
               (u32)((t1 - t0) / (COUNTS_PER_SECOND / 1000000)) / 3, p_cpu, p_cpu - p_idle);
    xil_printf("  accelerator frames (%d samples, %d us each): %d mW  (+%d over idle)\r\n",
               n, busy_us / 10, p_acc, p_acc - p_idle);
    xil_printf("  energy per frame: %d mJ SOM, %d mJ above idle\r\n",
               p_acc * (busy_us / 10) / 1000000, (p_acc - p_idle) * (busy_us / 10) / 1000000);
    check(p_idle > 1000 && p_acc > p_idle, "power readings plausible");
}
