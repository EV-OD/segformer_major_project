/*
 * p53_tests.inc: test group 27 of simple_test (phase 5.3), included by
 * seg_accel_test.c after p52_tests.inc: ATTN (op 0x21), one attention head per
 * chunk in engine 1's matmul unit.
 *
 * Cases from scripts/p53_vectors.py --board (data/p53/blob.bin, loaded to P53_BLOB
 * by run_board.tcl): random shapes (1-3 heads, 16-256 keys, tiles of 16-256
 * queries), extreme rows (saturated scores, one dominant key, flat rows), and the
 * real SegFormer-B0 attention of stage 4 block 0 (8 heads, 256 x 256) and stage 1
 * block 0 (16,384 queries x 256 keys); compared byte for byte with
 * scripts/int_ops.py attention_ref. Then an ATTN sent to engine 0 must fail.
 */

#define P53_BLOB  0x1A000000UL
#define P53_OUT   0x1B000000UL
#define P53_MAGIC 0x33355053U           /* "SP53" */

static void p53_tests(void)
{
    const u32 *h = (const u32 *)P53_BLOB;
    u32 st, bad, v, wd[8], k;

    xil_printf("[27] phase 5.3: ATTN on engine 1 (data/p53/blob.bin)\r\n");
    if (!blob_cases(P53_BLOB, P53_OUT, P53_MAGIC, 2 * 1024 * 1024, "data/p53/blob.bin")) return;

    /* case a's ATTN sent to engine 0 (no matmul unit there) */
    for (k = 0; k < 8; k++) wd[k] = ((const u32 *)(P53_BLOB + h[4 + 2]))[k];
    wd[4] &= ~(0xFU << 20);                             /* engine field [151:148] = 0 */
    ram_write(0x70, wd);
    memset(wd, 0, sizeof(wd)); wd[0] = 0x70;
    ram_write(0x18, wd);
    st = run_at(0x18, P53_BLOB + h[4 + 3], P53_OUT, 0);
    v = rd(R_ERR_INFO);
    xil_printf("  ATTN on engine 0: STATUS=0x%08x ERR_INFO=0x%08x\r\n", st, v);
    check(st == (ST_DONE | ST_ERROR) && v == 0x03000003, "engine 0 -> unsupported op");
    wr(R_CTRL, CTRL_SOFT_RESET);
    st = blob_run(P53_BLOB, P53_OUT, h + 4, &bad);
    check(st == ST_DONE && bad == 0, "case a again after it, bit-exact");
}
