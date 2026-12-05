#!/bin/bash
# Every self-checking testbench (and the phase 5.3 / 5.4 case sets), one RESULT line each.
# Run from sim/ after the vector generators:
#   python3 ../scripts/mm_ref.py --vectors mm_vectors
#   ../.venv/bin/python ../scripts/p52_vectors.py --sim   (and p53_vectors.py, p54_vectors.py)
# tb_frame.v (the whole program, ~1 h) is run on its own.
R="../rtl/seg_accel_seq.v ../rtl/seg_accel_loopgen.v ../rtl/seg_accel_page_table.v ../rtl/seg_accel_dm_cmd.v ../rtl/seg_accel_router_b.v ../rtl/seg_accel_page_mem.v ../rtl/seg_accel_engine.v ../rtl/seg_accel_engine_mm.v ../rtl/seg_accel_mm.v ../rtl/seg_accel_dw.v ../rtl/seg_accel_gelu_lut.v ../rtl/seg_accel_ln.v ../rtl/seg_accel_rsqrt_rom.v ../rtl/seg_accel_recip_rom.v ../rtl/seg_accel_up.v"
for t in "tb_seg_accel_regs.v ../ip_repo/seg_accel_regs_1_0/hdl/*.v" "tb_seg_accel_seq.v ../rtl/seg_accel_seq.v" \
         "tb_status.v ../rtl/seg_accel_seq.v ../ip_repo/seg_accel_regs_1_0/hdl/*.v" \
         "tb_loopgen_err.v ../rtl/seg_accel_loopgen.v ../rtl/seg_accel_page_table.v" "tb_page_mem.v ../rtl/seg_accel_page_mem.v" \
         "tb_step6.v accel_sys.v $R" "tb_parallel.v accel_sys.v $R" "tb_matmul.v accel_sys.v $R" \
         "tb_dwconv.v accel_sys.v $R" "tb_p52.v accel_sys.v $R"; do
  n=${t%% *}
  iverilog -g2012 -o tbr_all $t 2>&1 | grep -iv "warn\|readmem" | head -3
  printf "%-22s " $n; timeout 3000 vvp tbr_all 2>/dev/null | grep -a "RESULT" | tail -1
done
for d in p53_vectors p54_vectors; do printf "%-22s " "tb_p52 +dir=$d"; timeout 3000 vvp tbr_all +dir=$d 2>/dev/null | grep -a "RESULT" | tail -1; done
rm -f tbr_all
