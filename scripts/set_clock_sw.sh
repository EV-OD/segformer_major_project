#!/bin/bash
# Set the PL clock (kHz) the software uses for cycles -> time, after scripts/set_clock.tcl:
#   scripts/set_clock_sw.sh 199998
cd "$(dirname "$0")/.." || exit 1
k=$1; [[ $k =~ ^[0-9]{6}$ ]] || { echo "usage: $0 <kHz, 6 digits>"; exit 1; }
m=$(awk "BEGIN{printf \"%.3f\", $k / 1000}")
sed -i -E "s/^(#define CLK_KHZ +)[0-9]+U/\1${k}U/" simple_test/src/seg_accel_test.c
sed -i -E "s/^(#define SEG_CLK_KHZ +)[0-9]+U/\1${k}U/" accel_demo/src/seg_accel.h
sed -i -E "s/^CLK_MHZ = .*/CLK_MHZ = $m/" gui/board.py
sed -i -E "s/^MHZ = [0-9.]+/MHZ = $m/" scripts/perf_model.py
grep -n "^#define.*CLK_KHZ  " simple_test/src/seg_accel_test.c accel_demo/src/seg_accel.h; grep -n "^CLK_MHZ" gui/board.py; grep -n "^MHZ" scripts/perf_model.py
