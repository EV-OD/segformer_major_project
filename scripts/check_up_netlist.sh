#!/bin/bash
# Synthesise seg_accel_up alone and simulate the netlist against the RTL (sim/tb_up_netlist.v), ~2 min
cd "$(dirname "$0")/.." || exit 1
SRC=${SRC:-rtl/seg_accel_up.v}   # file under test
X=/tools/Xilinx/2025.2/Vivado; d=build/ooc/up; mkdir -p $d
cat > $d/up.tcl <<T
set_param general.maxThreads 2
read_verilog $SRC
synth_design -mode out_of_context -top seg_accel_up -part xck26-sfvc784-2LV-c
write_verilog -force -mode funcsim build/ooc/up/up_netlist.v
puts "UP DONE"
T
[ "$1" = nosynth ] || $X/bin/vivado -mode batch -nojournal -log $d/up.log -source $d/up.tcl > /dev/null 2>&1
grep -q "^UP DONE" $d/up.log || { grep "^ERROR" $d/up.log; exit 1; }
sed 's/^module seg_accel_up /module seg_accel_up_rtl /' $SRC > $d/up_rtl.v
cd $d && $X/bin/xvlog -sv up_rtl.v up_netlist.v ../../../sim/tb_up_netlist.v $X/data/verilog/src/glbl.v > xsim.txt 2>&1 &&
$X/bin/xelab -L unisims_ver tb_up_netlist glbl -s up_sim >> xsim.txt 2>&1 && $X/bin/xsim up_sim -R 2>&1 | grep -E "differ|RESULT|compared|ERROR" || { grep ERROR xsim.txt | head; exit 1; }
