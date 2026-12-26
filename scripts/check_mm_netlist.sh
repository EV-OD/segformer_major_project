#!/bin/bash
# Compare the synthesised netlist of seg_accel_mm (checkpoint of scripts/ooc_timing.sh) with the RTL
# in the Vivado simulator (sim/tb_mm_netlist.v): scripts/check_mm_netlist.sh
cd "$(dirname "$0")/.." || exit 1
X=/tools/Xilinx/2025.2/Vivado; d=build/ooc/mmnl; mkdir -p $d
[ -f build/ooc/seg_accel_mm.dcp ] || MEM=6000M scripts/ooc_timing.sh seg_accel_mm
echo 'open_checkpoint build/ooc/seg_accel_mm.dcp; write_verilog -force -mode funcsim build/ooc/mmnl/mm_netlist.v; puts "NL DONE"' > $d/nl.tcl
$X/bin/vivado -mode batch -nojournal -log $d/nl.log -source $d/nl.tcl > /dev/null 2>&1
grep -q "^NL DONE" $d/nl.log || { grep "^ERROR" $d/nl.log; exit 1; }
sed 's/^module seg_accel_\([a-z0-9_]*\) /module seg_accel_\1_rtl /; s/^    seg_accel_recip_rom /    seg_accel_recip_rom_rtl /; s/seg_accel_dot8x2 u_dot/seg_accel_dot8x2_rtl u_dot/; s/^\( *\)seg_accel_mul8 /\1seg_accel_mul8_rtl /' \
    rtl/seg_accel_mm.v rtl/seg_accel_recip_rom.v > $d/mm_rtl.v
cd $d && $X/bin/xvlog -sv mm_rtl.v mm_netlist.v ../../../sim/tb_mm_netlist.v $X/data/verilog/src/glbl.v > xsim.txt 2>&1 &&
$X/bin/xelab -L unisims_ver tb_mm_netlist glbl -s mm_sim >> xsim.txt 2>&1 && $X/bin/xsim mm_sim -R 2>&1 | grep -E "differ|RESULT|compared|ERROR|case" || { grep ERROR xsim.txt | head; exit 1; }
