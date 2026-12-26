#!/bin/bash
# Build and run one testbench with Verilator (much faster than Icarus; same self-checks):
#   scripts/sim_verilator.sh tb_frame            sim/tb_frame.v on sim/frame_vectors
#   scripts/sim_verilator.sh tb_p52 +dir=p54_vectors
# The build goes to build/verilator/<tb>.
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root/sim" || exit 1
t=$1; shift
out=$root/build/verilator/$t
mkdir -p "$out"; rm -f "$out/V$t"
th=""; [ "$t" = tb_frame ] && th="--threads 4"
verilator --binary --timing -O3 -Wno-fatal -Wno-lint -Wno-style -Wno-TIMESCALEMOD --top-module "$t" -Mdir "$out" -j 4 \
    -CFLAGS "-O3 -march=native" $th "$t.v" accel_sys.v ../rtl/seg_accel_*.v ../ip_repo/seg_accel_regs_1_0/hdl/*.v > "$out/build.log" 2>&1 ||
    { grep "%Error" "$out/build.log" | head; exit 1; }
"$out/V$t" "$@"
