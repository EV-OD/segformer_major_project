#!/bin/bash
# scripts/ooc_timing.sh <module> [period ns]: scripts/ooc_timing.tcl in a memory-capped process
cd "$(dirname "$0")/.." && mkdir -p build/ooc/run_$1 && cd build/ooc/run_$1 || exit 1
export XILINX_LOCAL_USER_DATA=no
systemd-run --user --scope -q -p MemoryMax=${MEM:-3500M} -p MemorySwapMax=1G /tools/Xilinx/2025.2/Vivado/bin/vivado -mode batch -nojournal \
    -source ../../../scripts/ooc_timing.tcl -tclargs $1 ${2:-5.0} > ../$1.log 2>&1
grep -a "^OOC\|^ERROR\|CRITICAL" ../$1.log | head -5
grep -E "^\| (CLB LUTs|CLB Registers|DSPs|URAM|Block RAM Tile)" ../$1_util.rpt | awk -F'|' '{printf "%s=%s ", $2, $3}'; echo
