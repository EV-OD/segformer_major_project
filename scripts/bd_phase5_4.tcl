# Phase 5.4 block design update (run once, Vivado closed):
#   vivado -mode batch -nojournal -log build/bd_phase5_4.log -source scripts/bd_phase5_4.tcl
# engine (engine 0) gains the UPSAMPLE unit rtl/seg_accel_up.v -> add the file and
# refresh the module references (dm_cmd, loop_gen, matmul unit changed too);
# no new cells or nets.
set root [file normalize [file dirname [info script]]/..]
open_project $root/segformer_major_project.xpr
foreach f {seg_accel_up.v} {
    if {[get_files -quiet $root/rtl/$f] eq ""} { add_files -norecurse $root/rtl/$f }
}
update_compile_order -fileset sources_1
open_bd_design [get_files design_1.bd]
update_module_reference [get_ips -filter {IPDEF =~ "xilinx.com:module_ref:*"}]
validate_bd_design
save_bd_design
close_project
puts "PHASE54: DONE"
