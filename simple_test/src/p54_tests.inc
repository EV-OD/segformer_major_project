/*
 * p54_tests.inc: test group 28 of simple_test (phase 5.4), included by
 * seg_accel_test.c after p53_tests.inc: CONV (type 0x22, MATMUL on an im2col
 * gather, engine 1) and UPSAMPLE (op 0x18, engine 0).
 *
 * Cases from scripts/p54_vectors.py --board (data/p54/blob.bin, loaded to P54_BLOB
 * by run_board.tcl): random 3x3 s2 p1 / 4x4 s4 / 8x8 s8 convolutions (K = 2048:
 * two-page weight chunks), the real SegFormer-B0 stage-2 and stage-4 patch
 * embeddings and stage-1 / stage-3 SR convolutions, random x2 / x4 / x8
 * upsamples and the real decoder maps dec.f3 (x8) and dec.f1 (x2), 4 MB each;
 * compared byte for byte with scripts/mm_ref.py / int_ops.py.
 */

#define P54_BLOB  0x1C000000UL
#define P54_OUT   0x1E000000UL
#define P54_MAGIC 0x34355053U           /* "SP54" */

static void p54_tests(void)
{
    xil_printf("[28] phase 5.4: CONV gather (engine 1) and UPSAMPLE (engine 0) (data/p54/blob.bin)\r\n");
    blob_cases(P54_BLOB, P54_OUT, P54_MAGIC, 24 * 1024 * 1024, "data/p54/blob.bin");
}
