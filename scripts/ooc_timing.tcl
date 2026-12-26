# Out-of-context synthesis of one RTL module, timing and area estimate (no place and route):
#   vivado -mode batch -source scripts/ooc_timing.tcl -tclargs <module> <period ns>
set m [lindex $argv 0]; set p [lindex $argv 1]
set_param general.maxThreads 2
set root [file normalize [file dirname [info script]]/..]
read_verilog [glob $root/rtl/seg_accel_*.v]
synth_design -top $m -part xck26-sfvc784-2LV-c -mode out_of_context -verilog_define SYNTHESIS=1
create_clock -name clk -period $p [get_ports clk]
set o $root/build/ooc/$m
report_utilization -file ${o}_util.rpt
report_timing -max_paths 40 -nworst 1 -unique_pins -sort_by group -file ${o}_timing.rpt
write_checkpoint -force ${o}.dcp
set s [get_property SLACK [get_timing_paths]]
puts "OOC $m: WNS $s ns at $p ns"
