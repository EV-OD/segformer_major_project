#!/bin/bash
# All RTL testbenches with Verilator, builds and runs in parallel: scripts/run_sims.sh [name ...]
# Names: p52 p53 p54 (tb_p52 on that vector set), a tb_* of sim/, or frame (tb_frame, sim/frame_vectors).
# Default: everything. Logs in build/sims. Vectors: scripts/p5x_vectors.py --sim, mm_ref.py --vectors and
# export_layer.py, seg_program.py --sim 512.
cd "$(dirname "$0")/../sim" || exit 1
O=../build/sims; mkdir -p $O; JOBS=${JOBS:-5}
[ $# = 0 ] && set -- p52 p53 p54 tb_matmul tb_dwconv tb_parallel tb_step6 tb_loopgen_err tb_page_mem tb_status \
    tb_seg_accel_regs tb_seg_accel_seq frame
one() {
    n=$1; tb=$n; arg=; th=; opt=-O1; t=100
    case $n in p5?) tb=tb_p52; arg=+dir=${n}_vectors ;; frame) tb=tb_frame; th="--threads 4"; opt=-O2; t=400 ;; esac
    rm -rf $O/v_$n; rm -f $O/$n.log
    verilator --binary --timing -O3 -Wno-fatal -Wno-lint -Wno-style -Wno-TIMESCALEMOD --output-split 4000 \
        --output-split-cfuncs 400 --top-module $tb -Mdir $O/v_$n -j 3 -CFLAGS $opt $th $tb.v accel_sys.v \
        ../rtl/seg_accel_*.v ../ip_repo/seg_accel_regs_1_0/hdl/*.v > $O/b_$n.log 2>&1 &&
        timeout $t $O/v_$n/V$tb $arg > $O/$n.log 2>&1
    r=$(grep -a RESULT $O/$n.log 2>/dev/null); echo "$n: ${r:-no result (build log $O/b_$n.log)}"
    grep -a FAIL $O/$n.log 2>/dev/null | grep -v RESULT | cut -c1-160 | head -4; grep "%Error" $O/b_$n.log | head -3
}
export -f one; export O
printf '%s\n' "$@" | xargs -P $JOBS -I{} bash -c 'one {}'
